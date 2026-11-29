//! Build and install transfer handoffs selected by the propagation scheduler.

use super::*;

mod full_rows;
use full_rows::collect_full_rows_handoff;
mod locations;
use locations::{collect_two_pass_row_location_handoff, row_location_transfer_plan};
mod predicate;
use predicate::{BloomScanBoundaryExec, CascadePredicate};
mod scan;
#[cfg(test)]
pub(super) use scan::predicate_is_small_integer_set;
use scan::{
    materialization_widths, strip_parquet_source_predicates, strip_verified_local_filters,
    transfer_filter_plan,
};
pub(super) use scan::{required_join_columns, transfer_scan_plan};

/// Commit a propagation source exactly once, then catch its handoff up with
/// any restrictions learned since that first materialization.
pub(super) async fn ensure_transfer_handoff(
    table: &BloomTable,
    runtime: &mut TableRuntime,
    required_columns: &[usize],
    services: &HandoffServices,
    random_state: &RandomState,
) -> Result<()> {
    if runtime.handoff.is_none() {
        let handoff = collect_table_handoff(table, runtime, required_columns, services).await?;
        runtime.commit_handoff(handoff);
    }
    compact_handoff(runtime, random_state, &services.context, services.log_steps).await
}

/// Materialize the selected table independently of the scheduler that chose it.
/// RowLocations is speculative. Unsupported plans or poor observed locality
/// fall back to FullRows.
pub(super) async fn collect_table_handoff(
    table: &BloomTable,
    runtime: &TableRuntime,
    required_columns: &[usize],
    services: &HandoffServices,
) -> Result<TransferHandoff> {
    let (full_row_width, transfer_row_width) = materialization_widths(
        services.policy,
        runtime
            .sample
            .as_ref()
            .map(|sample| sample.partitions.as_slice()),
        table.plan.schema().as_ref(),
        required_columns,
    );
    let filters = &runtime.pending_filters;
    let locally_filtered_rows = runtime.initial_estimate.ceil() as usize;
    let input_row_hint = locally_filtered_rows;
    let expected_rows = runtime.estimated_rows.ceil() as usize;
    let source_rows = source_rows(&table.plan)?.unwrap_or(locally_filtered_rows);
    let facts = MaterializationFacts {
        source_rows,
        locally_filtered_rows,
        expected_rows,
        full_row_width,
        transfer_row_width,
        has_local_filter: contains_filter_exec(&table.plan),
    };
    let decision = choose_materialization(services.policy, facts);
    if services.log_steps {
        eprintln!(
            "  [handoff-policy] choice={:?} reason={} source_rows={} local_rows={} expected_rows={} full_width={} transfer_width={}",
            decision.strategy,
            decision.reason,
            facts.source_rows,
            facts.locally_filtered_rows,
            facts.expected_rows,
            facts.full_row_width,
            facts.transfer_row_width,
        );
    }

    if decision.strategy == MaterializationStrategy::TwoPassRowLocations
        && let Some(handoff) = collect_two_pass_row_location_handoff(
            table,
            filters,
            required_columns,
            input_row_hint,
            services.log_steps,
            services.parquet_layouts.as_ref(),
            Arc::clone(&services.context),
        )
        .await?
    {
        return Ok(handoff);
    }
    if decision.strategy == MaterializationStrategy::RowLocations {
        let prepare_started = Instant::now();
        if let Some((plan, original_columns, layout)) = row_location_transfer_plan(
            table,
            filters,
            required_columns,
            services.log_steps,
            services.parquet_layouts.as_ref(),
            services.context.as_ref(),
        )? {
            let prepare_elapsed = prepare_started.elapsed();
            let collect_started = Instant::now();
            let partitions =
                collect_partitioned(Arc::clone(&plan), Arc::clone(&services.context)).await?;
            let locality = layout.locality(&partitions)?;
            if services.log_steps {
                eprintln!(
                    "  [materialize-phase] mode=row-locations prepare_ms={:.3} collect_ms={:.3}",
                    prepare_elapsed.as_secs_f64() * 1000.0,
                    collect_started.elapsed().as_secs_f64() * 1000.0
                );
                eprintln!(
                    "  [materialize-metrics]\n{}",
                    DisplayableExecutionPlan::with_metrics(plan.as_ref()).indent(true)
                );
                eprintln!(
                    "  [row-location-locality] selected_rows={} runs={} touched_row_groups={}/{} touched_row_group_rows={}",
                    locality.selected_rows,
                    locality.contiguous_runs,
                    locality.touched_row_groups,
                    locality.total_row_groups,
                    locality.touched_row_group_rows,
                );
            }
            if locality.selected_rows == 0 || row_locations_are_concentrated(locality) {
                return Ok(TransferHandoff::row_locations(
                    partitions,
                    input_row_hint,
                    !filters.is_empty(),
                    original_columns,
                    layout,
                ));
            }
            if services.log_steps {
                eprintln!("  [handoff-policy] fallback=FullRows reason=scattered_row_locations");
            }
        }
    }
    if decision.strategy != MaterializationStrategy::FullRows && services.log_steps {
        eprintln!("  [handoff-policy] fallback=FullRows reason=row_location_plan_unsupported");
    }

    collect_full_rows_handoff(
        FullRowsRequest {
            table,
            filters,
            input_row_hint,
            expected_rows,
            full_row_width,
            parquet_membership_placement: services
                .parquet_membership_placement
                .for_estimated_rows(expected_rows as f64, source_rows as f64),
            log_transfer_steps: services.log_steps,
        },
        Arc::clone(&services.context),
    )
    .await
}

struct FullRowsRequest<'a> {
    table: &'a BloomTable,
    filters: &'a [CascadeFilter],
    input_row_hint: usize,
    expected_rows: usize,
    full_row_width: usize,
    parquet_membership_placement: ParquetMembershipPlacement,
    log_transfer_steps: bool,
}

/// Convert an exact handoff into its replacement for the formal plan.
pub(super) fn publish_handoff(
    handoff: TransferHandoff,
    table: &BloomTable,
    id: TableId,
    services: &HandoffServices,
) -> Result<Arc<dyn ExecutionPlan>> {
    match handoff {
        TransferHandoff::FullRows(mut data) => {
            let reservation = data.reservation.take().ok_or_else(|| {
                DataFusionError::Internal(
                    "Bloom FullRows handoff lost its memory reservation".to_string(),
                )
            })?;
            let collection = BloomCollection::try_new(
                data.partitions,
                table.plan.schema(),
                data.input_row_count,
                data.generation,
                &format!("table-{id}"),
                &services.context,
                Some(reservation),
            )?;
            collection.into_exec(format!("table-{id}"), data.properties)
        }
        TransferHandoff::RowLocations { data, layout, .. } => {
            // The transfer handoff is the materialized table-operator
            // result: these locations have already passed P0's local
            // predicates and every applied transfer predicate. The
            // formal scan only fetches query payload for those exact
            // positions. Re-evaluating local predicates would both
            // violate that lifecycle and decode filter-only columns a
            // second time.
            let formal = strip_verified_local_filters(reset_plan_states(Arc::clone(&table.plan))?)?;
            let options = services.context.session_config().options();
            let formal = ProjectionPushdown::new().optimize(formal, options.as_ref())?;
            layout.rewrite_formal_plan(formal, &data.partitions)
        }
    }
}
