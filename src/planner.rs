use std::sync::Arc;

use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::common::Result;
use datafusion::execution::context::QueryPlanner;
use datafusion::execution::{SessionState, SessionStateBuilder};
use datafusion::logical_expr::LogicalPlan;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_planner::{DefaultPhysicalPlanner, PhysicalPlanner};

use crate::compat::{is_recoverable_transfer_error, is_resource_exhausted};
use crate::config::BloomConfig;
use crate::transfer::{BloomTransferEngine, ParquetLayoutCache, PreparedSampleCache, TransferPlan};

/// DataFusion query planner that inserts Bloom's transfer phase between P0 and P1.
#[derive(Debug, Clone)]
pub struct BloomQueryPlanner {
    config: BloomConfig,
    samples: Arc<PreparedSampleCache>,
    parquet_layouts: Arc<ParquetLayoutCache>,
}

impl BloomQueryPlanner {
    /// Create a session-scoped planner. Prepared source data is intentionally
    /// shared across queries, while every transfer graph remains query-scoped.
    pub fn new(config: BloomConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            samples: Arc::new(PreparedSampleCache::default()),
            parquet_layouts: Arc::new(ParquetLayoutCache::default()),
        })
    }

    pub fn config(&self) -> &BloomConfig {
        &self.config
    }
}

/// Return a copy of `state` whose query planner runs Bloom transfer.
pub fn install_bloom(state: SessionState, config: BloomConfig) -> Result<SessionState> {
    let planner = Arc::new(BloomQueryPlanner::new(config)?);
    Ok(SessionStateBuilder::new_from_existing(state)
        .with_query_planner(planner)
        .build())
}

#[async_trait]
impl QueryPlanner for BloomQueryPlanner {
    /// Plan P0 and the formal query separately, run transfer between them, and
    /// replace only table-operator leaves for which transfer produced a safe
    /// handoff. Recoverable transfer failures abandon the whole rewrite so the
    /// untouched native DataFusion plan remains the correctness fallback.
    async fn create_physical_plan(
        &self,
        logical_plan: &LogicalPlan,
        session: &dyn Session,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let default_planner = DefaultPhysicalPlanner::default();

        let formal_plan = default_planner
            .create_physical_plan(logical_plan, session)
            .await?;
        if !self.config.enabled
            || !crate::graph::contains_hash_join(&formal_plan)
            || crate::transfer::contains_scalar_subquery(&formal_plan)
        {
            return Ok(formal_plan);
        }

        // A threshold above one explicitly requests transfer on unchanged inputs.
        if self.config.excitation_threshold <= 1.0 && crate::graph::native_single_join(&formal_plan)
        {
            return Ok(formal_plan);
        }

        let Some(session_state) = session.as_any().downcast_ref::<SessionState>() else {
            return datafusion::common::not_impl_err!(
                "BloomQueryPlanner requires DataFusion SessionState"
            );
        };

        // A table-operator child must be independently executable during
        // transfer. Runtime state produced by a surrounding join cannot be part
        // of P0, so build a separate P0 with dynamic-filter mechanisms disabled.
        let mut p0_state = session_state.clone();
        let optimizer = &mut p0_state.config_mut().options_mut().optimizer;
        optimizer.enable_dynamic_filter_pushdown = false;
        optimizer.enable_join_dynamic_filter_pushdown = false;
        optimizer.enable_topk_dynamic_filter_pushdown = false;
        optimizer.enable_aggregate_dynamic_filter_pushdown = false;

        let p0 = default_planner
            .create_physical_plan(logical_plan, &p0_state)
            .await?;
        let transfer = BloomTransferEngine::new(
            self.config.clone(),
            Arc::clone(&self.samples),
            Arc::clone(&self.parquet_layouts),
        );
        let outcome = match transfer
            .rewrite(p0, Arc::clone(&formal_plan), session_state.task_ctx())
            .await
        {
            Ok(rewritten) => rewritten,
            Err(error) if is_recoverable_transfer_error(&error) => {
                if is_resource_exhausted(&error) {
                    self.samples.clear()?;
                }
                if self.config.log_transfer_steps {
                    eprintln!("[Bloom] fallback=native reason={error}");
                }
                return Ok(formal_plan);
            }
            Err(error) => return Err(error),
        };
        let (rewritten, changed, has_handoff) = match outcome {
            TransferPlan::Native => (formal_plan, false, false),
            TransferPlan::Reduced(plan) => (plan, false, true),
            TransferPlan::Reordered(plan) => (plan, true, true),
        };
        let finalized = if changed {
            // Restore distributions and dynamic filters after SafeSubjoin.
            let rules = session_state
                .physical_optimizers()
                .iter()
                .filter(|rule| rule.name() != "join_selection")
                .cloned()
                .collect();
            let state = SessionStateBuilder::new_from_existing(session_state.clone())
                .with_physical_optimizer_rules(rules)
                .build();
            default_planner.optimize_physical_plan(rewritten, &state, |_, _| {})
        } else if self.config.reoptimize {
            default_planner.optimize_physical_plan(rewritten, session_state, |_, _| {})
        } else {
            Ok(rewritten)
        }?;
        if !has_handoff {
            return Ok(finalized);
        }
        crate::transfer::balance_join_probes(
            finalized,
            session_state
                .config()
                .options()
                .optimizer
                .hash_join_single_partition_threshold,
        )
    }
}
