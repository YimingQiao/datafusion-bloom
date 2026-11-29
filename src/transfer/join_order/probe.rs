//! Rebalance probe batches after joins or filters have skewed a handoff.

use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::datasource::source::DataSourceExec;
use datafusion::logical_expr::JoinType;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::{
    ExecutionPlanProperties, Partitioning, replace_children_if_necessary,
};

use super::{Arc, ExecutionPlan, Result};
use crate::collection::BloomCollectionSource;

type Plan = Arc<dyn ExecutionPlan>;

pub(crate) fn balance_join_probes(root: Plan, max_build_bytes: usize) -> Result<Plan> {
    Ok(root
        .transform_up(|plan| {
            if let Some(join) = plan.downcast_ref::<HashJoinExec>()
                && *join.partition_mode() == PartitionMode::CollectLeft
                && join.fetch().is_none()
                && let Some(probe) = redistribute_probe(join.right())?
            {
                // Keep the build side and its dynamic filter state connected.
                let children = vec![Arc::clone(join.left()), probe];
                return Ok(Transformed::yes(replace_children_if_necessary(
                    plan, children,
                )?));
            }
            if let Some(agg) = plan.downcast_ref::<AggregateExec>()
                && let Some(join) = swap_count_join(agg, max_build_bytes)?
            {
                return Ok(Transformed::yes(replace_children_if_necessary(
                    plan,
                    vec![join],
                )?));
            }
            Ok(Transformed::no(plan))
        })?
        .data)
}

fn redistribute_probe(probe: &Plan) -> Result<Option<Plan>> {
    // FullRows already balances a lone populated collection partition.
    // Repartition only above an operator that can filter or amplify rows.
    if probe.output_ordering().is_some()
        || (probe.downcast_ref::<HashJoinExec>().is_none()
            && probe.downcast_ref::<FilterExec>().is_none())
    {
        return Ok(None);
    }
    let (Partitioning::UnknownPartitioning(count) | Partitioning::RoundRobinBatch(count)) =
        probe.output_partitioning()
    else {
        return Ok(None);
    };
    if *count < 2 {
        return Ok(None);
    }
    let exchange =
        RepartitionExec::try_new(Arc::clone(probe), Partitioning::RoundRobinBatch(*count))?;
    Ok(Some(Arc::new(exchange)))
}

/// A count-only join can build on a small collection and balance the newly
/// exposed probe, preserving the number of partial aggregate partitions.
fn swap_count_join(agg: &AggregateExec, max_build_bytes: usize) -> Result<Option<Plan>> {
    if agg.mode() != &AggregateMode::Partial
        || !agg.group_expr().is_empty()
        || agg
            .aggr_expr()
            .iter()
            .any(|expr| expr.fun().name() != "count")
        || agg.required_input_ordering()[0].is_some()
    {
        return Ok(None);
    }
    let Some(join) = agg.input().downcast_ref::<HashJoinExec>() else {
        return Ok(None);
    };
    if join.join_type() != &JoinType::Inner
        || *join.partition_mode() != PartitionMode::CollectLeft
        || !join.schema().fields().is_empty()
        || join.filter().is_some()
        || join.fetch().is_some()
    {
        return Ok(None);
    }
    let (Some(build), Some(scan)) = (
        join.left().downcast_ref::<CoalescePartitionsExec>(),
        join.right().downcast_ref::<DataSourceExec>(),
    ) else {
        return Ok(None);
    };
    let probe = build.input();
    if build.fetch().is_some()
        || probe.downcast_ref::<HashJoinExec>().is_none()
        || probe.output_partitioning().partition_count()
            != join.right().output_partitioning().partition_count()
        || scan
            .data_source()
            .downcast_ref::<BloomCollectionSource>()
            .is_none()
    {
        return Ok(None);
    }
    let bytes = scan
        .data_source()
        .partition_statistics(None)?
        .total_byte_size;
    if bytes.is_exact() != Some(true) || bytes.get_value().is_none_or(|n| *n > max_build_bytes) {
        return Ok(None);
    }
    let Some(probe) = redistribute_probe(probe)? else {
        return Ok(None);
    };
    let small = CoalescePartitionsExec::new(Arc::clone(join.right()));
    let swapped = join
        .builder()
        .reset_state()
        .with_new_children(vec![probe, Arc::new(small)])?
        .recompute_properties()
        .build()?
        .swap_inputs(PartitionMode::CollectLeft)?;
    Ok(Some(swapped))
}
