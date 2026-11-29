//! Repair unsafe inner subjoins and select efficient hash-join inputs.
use super::{Arc, ExecutionPlan, Result};

mod safe_join;

pub(super) fn has_join_chain(root: &Arc<dyn ExecutionPlan>) -> Result<bool> {
    use datafusion::common::tree_node::TreeNode;
    root.exists(|plan| Ok(safe_join::has_join_chain(plan)))
}

pub(super) fn optimize_join_orders(
    root: Arc<dyn ExecutionPlan>,
    limit: usize,
    use_key_domains: bool,
) -> Result<datafusion::common::tree_node::Transformed<Arc<dyn ExecutionPlan>>> {
    use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};

    let ordering = root.transform_down(|plan| {
        if !safe_join::has_join_chain(&plan) {
            return Ok(Transformed::no(plan));
        }
        let repaired = safe_join::repair(&plan)?;
        let changed = repaired.is_some();
        Ok(Transformed::new(
            repaired.unwrap_or(plan),
            changed,
            TreeNodeRecursion::Jump,
        ))
    })?;
    if !use_key_domains {
        return Ok(ordering);
    }
    let mut selection = select_build_sides(ordering.data, limit)?;
    selection.transformed |= ordering.transformed;
    Ok(selection)
}

/// Distribute batches after operators that can amplify or filter probe rows.
/// Retain hash/key partitioning, ordering, and existing probe exchanges.
pub(crate) fn balance_join_probes(
    root: Arc<dyn ExecutionPlan>,
    max_build_bytes: usize,
) -> Result<Arc<dyn ExecutionPlan>> {
    use crate::collection::BloomCollectionSource;
    use datafusion::common::tree_node::{Transformed, TreeNode};
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::logical_expr::JoinType;
    use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
    use datafusion::physical_plan::repartition::RepartitionExec;
    use datafusion::physical_plan::{ExecutionPlanProperties, Partitioning};

    Ok(root
        .transform_up(|plan| {
            if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
                let probe = join.right();
                if *join.partition_mode() == PartitionMode::CollectLeft
                    && join.fetch().is_none()
                    && probe.output_ordering().is_none()
                    && (probe.downcast_ref::<HashJoinExec>().is_some()
                        || probe.downcast_ref::<super::FilterExec>().is_some())
                    && let Partitioning::UnknownPartitioning(n) | Partitioning::RoundRobinBatch(n) =
                        probe.output_partitioning()
                    && *n > 1
                {
                    let exchange = RepartitionExec::try_new(
                        Arc::clone(probe),
                        Partitioning::RoundRobinBatch(*n),
                    )?;
                    // Keep the build input and its dynamic filter connected to its consumers.
                    let children = vec![Arc::clone(join.left()), Arc::new(exchange)];
                    return Ok(Transformed::yes(super::replace_children_if_necessary(
                        plan, children,
                    )?));
                }
                return Ok(Transformed::no(plan));
            }

            // A count-only join may also swap its newly materialized small input
            // to the build side. Balance the new probe as part of that swap.
            let Some(agg) = plan.downcast_ref::<AggregateExec>() else {
                return Ok(Transformed::no(plan));
            };
            if agg.mode() != &AggregateMode::Partial
                || !agg.group_expr().is_empty()
                || agg
                    .aggr_expr()
                    .iter()
                    .any(|expr| expr.fun().name() != "count")
                || agg.required_input_ordering()[0].is_some()
            {
                return Ok(Transformed::no(plan));
            }
            let Some(join) = agg.input().downcast_ref::<HashJoinExec>() else {
                return Ok(Transformed::no(plan));
            };
            if join.join_type() != &JoinType::Inner
                || *join.partition_mode() != PartitionMode::CollectLeft
                || !join.schema().fields().is_empty()
                || join.filter().is_some()
                || join.fetch().is_some()
            {
                return Ok(Transformed::no(plan));
            }
            let (Some(build), Some(scan)) = (
                join.left().downcast_ref::<CoalescePartitionsExec>(),
                join.right().downcast_ref::<DataSourceExec>(),
            ) else {
                return Ok(Transformed::no(plan));
            };
            let probe = build.input();
            let partitions = join.right().output_partitioning().partition_count();
            if build.fetch().is_some()
                || probe.downcast_ref::<HashJoinExec>().is_none()
                || partitions < 2
                || probe.output_partitioning().partition_count() != partitions
                || scan
                    .data_source()
                    .downcast_ref::<BloomCollectionSource>()
                    .is_none()
            {
                return Ok(Transformed::no(plan));
            }
            let bytes = scan
                .data_source()
                .partition_statistics(None)?
                .total_byte_size;
            if bytes.is_exact() != Some(true)
                || bytes.get_value().is_none_or(|n| *n > max_build_bytes)
            {
                return Ok(Transformed::no(plan));
            }

            // CollectLeft requires one build partition. Preserve the number of probe
            // partitions consumed by the partial aggregate, distributing whole batches.
            let balanced = RepartitionExec::try_new(
                Arc::clone(probe),
                Partitioning::RoundRobinBatch(partitions),
            )?;
            let small = CoalescePartitionsExec::new(Arc::clone(join.right()));
            let swapped = join
                .builder()
                .reset_state()
                .with_new_children(vec![Arc::new(balanced), Arc::new(small)])?
                .recompute_properties()
                .build()?
                .swap_inputs(PartitionMode::CollectLeft)?;
            Ok(Transformed::yes(super::replace_children_if_necessary(
                plan,
                vec![swapped],
            )?))
        })?
        .data)
}

fn contains_join(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.downcast_ref::<datafusion::physical_plan::joins::HashJoinExec>()
        .is_some()
        || plan.children().iter().any(|p| contains_join(p))
}

fn select_build_sides(
    root: Arc<dyn ExecutionPlan>,
    limit: usize,
) -> Result<datafusion::common::tree_node::Transformed<Arc<dyn ExecutionPlan>>> {
    use datafusion::common::tree_node::{Transformed, TreeNode};
    use datafusion::logical_expr::JoinType;
    use datafusion::physical_plan::joins::HashJoinExec;
    use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};

    let stats = StatisticsContext::new();
    let args = StatisticsArgs::new();
    root.transform_up(|plan| {
        if let Some(join) = plan.downcast_ref::<HashJoinExec>()
            && join.join_type() == &JoinType::Inner
            && contains_join(join.left())
        {
            let build = stats.compute(join.left().as_ref(), &args)?;
            let probe = stats.compute(join.right().as_ref(), &args)?;
            if let (Some(build), Some(probe)) =
                (build.num_rows.get_value(), probe.num_rows.get_value())
                && build.saturating_sub(*probe) > limit
            {
                return Ok(Transformed::yes(join.swap_inputs(*join.partition_mode())?));
            }
        }
        Ok(Transformed::no(plan))
    })
}
