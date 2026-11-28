//! Use observed key domains to avoid materializing a high-fanout inner join.
use super::{Arc, ExecutionPlan, Result, estimated_rows};
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::repartition::RepartitionExec;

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
    use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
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

pub(super) fn reduce_oversized_builds(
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
                if let Some(rotated) = rotate_fanout(join, *build, limit)? {
                    return Ok(Transformed::yes(rotated));
                }
                return Ok(Transformed::yes(join.swap_inputs(*join.partition_mode())?));
            }
        }
        Ok(Transformed::no(plan))
    })
}

/// Reassociate (A join B) join C when B and C have their own equijoin and
/// constructing A join B would produce a substantially larger intermediate.
fn rotate_fanout(
    outer: &datafusion::physical_plan::joins::HashJoinExec,
    old_rows: usize,
    limit: usize,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    use datafusion::logical_expr::JoinType;
    use datafusion::physical_expr::{PhysicalExpr, expressions::Column};
    use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
    type Plan = Arc<dyn ExecutionPlan>;
    type Expr = Arc<dyn PhysicalExpr>;

    fn column(plan: &Plan, i: usize) -> Expr {
        Arc::new(Column::new(plan.schema().field(i).name(), i))
    }
    fn output_indices(j: &HashJoinExec) -> Vec<usize> {
        j.projection
            .as_ref()
            .map(|p| p.to_vec())
            .unwrap_or_else(|| (0..j.join_schema().fields().len()).collect())
    }
    fn keys(j: &HashJoinExec) -> Option<Vec<(usize, usize)>> {
        j.on()
            .iter()
            .map(|(l, r)| {
                Some((
                    l.downcast_ref::<Column>()?.index(),
                    r.downcast_ref::<Column>()?.index(),
                ))
            })
            .collect()
    }

    let mut nested = outer.left();
    loop {
        if let Some(r) = nested.downcast_ref::<RepartitionExec>() {
            nested = r.input();
        } else if let Some(c) = nested.downcast_ref::<CoalescePartitionsExec>() {
            if c.fetch().is_some() {
                return Ok(None);
            }
            nested = c.input();
        } else {
            break;
        }
    }
    let Some(inner) = nested.downcast_ref::<HashJoinExec>() else {
        return Ok(None);
    };
    if outer.fetch().is_some()
        || inner.fetch().is_some()
        || inner.join_type() != &JoinType::Inner
        || inner.null_equality() != outer.null_equality()
        || inner.filter().is_some()
        || outer.filter().is_some()
        || inner.null_aware
        || outer.null_aware
    {
        return Ok(None);
    }
    let (Some(ab), Some(ac_bc)) = (keys(inner), keys(outer)) else {
        return Ok(None);
    };
    let (a, b, c) = (inner.left(), inner.right(), outer.right());
    let (na, nb) = (a.schema().fields().len(), b.schema().fields().len());
    let inner_output = output_indices(inner);
    let mut bc = Vec::new();
    let mut remaining = ab.clone();
    for (i, k) in ac_bc {
        let left = inner_output[i];
        if left >= na {
            bc.push((left - na, k));
        } else {
            remaining.push((left, nb + k));
        }
    }
    if bc.is_empty() {
        return Ok(None);
    }
    // A.x = B.y and A.x = C.z imply B.y = C.z under the same null semantics.
    for &(i, j) in &ab {
        for &(x, k) in &remaining {
            if x == i && k >= nb && !bc.contains(&(j, k - nb)) {
                bc.push((j, k - nb));
            }
        }
    }
    let join_bc: Plan = Arc::new(HashJoinExec::try_new(
        Arc::clone(b),
        Arc::clone(c),
        bc.iter()
            .map(|&(j, k)| (column(b, j), column(c, k)))
            .collect(),
        None,
        &JoinType::Inner,
        None,
        PartitionMode::Partitioned,
        outer.null_equality(),
        false,
    )?);
    let Some(new_rows) = estimated_rows(&join_bc)? else {
        return Ok(None);
    };
    if old_rows.saturating_sub(new_rows) <= limit || new_rows >= old_rows / 2 {
        return Ok(None);
    }
    let projection = output_indices(outer)
        .into_iter()
        .map(|i| {
            if i < inner_output.len() {
                inner_output[i]
            } else {
                na + nb + i - inner_output.len()
            }
        })
        .collect();
    let result: Plan = Arc::new(HashJoinExec::try_new(
        Arc::clone(a),
        Arc::clone(&join_bc),
        remaining
            .iter()
            .map(|&(i, k)| (column(a, i), column(&join_bc, k)))
            .collect(),
        None,
        &JoinType::Inner,
        Some(projection),
        PartitionMode::Partitioned,
        outer.null_equality(),
        false,
    )?);
    Ok((result.schema() == outer.schema()).then_some(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::{array::Int32Array, record_batch::RecordBatch};
    use datafusion::common::{NullEquality, test_util::batches_to_sort_string};
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::logical_expr::JoinType;
    use datafusion::physical_expr::{PhysicalExpr, expressions::Column};
    use datafusion::physical_plan::{
        collect,
        joins::{HashJoinExec, PartitionMode},
    };
    use datafusion::prelude::SessionContext;

    #[tokio::test]
    async fn rotation_preserves_projected_keys_duplicates_and_nulls() -> Result<()> {
        fn input(prefix: &str, ids: Vec<Option<i32>>) -> Result<Arc<dyn ExecutionPlan>> {
            let batch = RecordBatch::try_from_iter([
                (
                    format!("{prefix}_site"),
                    Arc::new(Int32Array::from(vec![1; ids.len()])) as _,
                ),
                (format!("{prefix}_id"), Arc::new(Int32Array::from(ids)) as _),
            ])?;
            Ok(MemorySourceConfig::try_new_exec(
                &[vec![batch.clone()]],
                batch.schema(),
                None,
            )?)
        }
        fn key(name: &str, index: usize) -> Arc<dyn PhysicalExpr> {
            Arc::new(Column::new(name, index))
        }
        let ctx = SessionContext::new();
        for equality in [
            NullEquality::NullEqualsNull,
            NullEquality::NullEqualsNothing,
        ] {
            let ab = HashJoinExec::try_new(
                input("a", vec![Some(7), Some(8)])?,
                input("b", vec![Some(2), Some(2), None])?,
                vec![(key("a_site", 0), key("b_site", 0))],
                None,
                &JoinType::Inner,
                Some(vec![3, 0, 1]),
                PartitionMode::Partitioned,
                equality,
                false,
            )?;
            let outer = HashJoinExec::try_new(
                Arc::new(ab),
                input("c", vec![Some(2), None])?,
                vec![
                    (key("b_id", 0), key("c_id", 1)),
                    (key("a_site", 1), key("c_site", 0)),
                ],
                None,
                &JoinType::Inner,
                Some(vec![4, 2, 0]),
                PartitionMode::Partitioned,
                equality,
                false,
            )?;
            let rotated =
                rotate_fanout(&outer, 1_000_000, 100)?.expect("eligible two-join rotation");
            assert_eq!(rotated.schema(), outer.schema());
            let actual = collect(rotated, ctx.task_ctx()).await?;
            let expected = collect(Arc::new(outer), ctx.task_ctx()).await?;
            assert_eq!(
                batches_to_sort_string(&expected),
                batches_to_sort_string(&actual)
            );
        }
        Ok(())
    }
}
