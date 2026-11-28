//! Read-only physical-plan inspection used by transfer admission and rewrite.

use super::*;

pub(super) fn estimated_rows(plan: &Arc<dyn ExecutionPlan>) -> Result<Option<usize>> {
    Ok(
        datafusion::physical_plan::statistics::StatisticsContext::new()
            .compute(
                plan.as_ref(),
                &datafusion::physical_plan::statistics::StatisticsArgs::new(),
            )?
            .num_rows
            .get_value()
            .copied(),
    )
}

/// Recover the population entering a table-operator subtree rather than its
/// possibly filtered output statistics. This is the denominator for local
/// selectivity and never an exact formal-result claim.
pub(super) fn source_rows(plan: &Arc<dyn ExecutionPlan>) -> Result<Option<usize>> {
    let children = plan.children();
    if children.is_empty() {
        return estimated_rows(plan);
    }
    let mut total = 0usize;
    for child in children {
        let Some(rows) = source_rows(child)? else {
            return Ok(None);
        };
        total = total.saturating_add(rows);
    }
    Ok(Some(total))
}

pub(super) fn contains_scalar_subquery(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.downcast_ref::<ScalarSubqueryExec>().is_some()
        || plan.children().into_iter().any(contains_scalar_subquery)
}

pub(super) fn contains_local_filter(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if plan.downcast_ref::<FilterExec>().is_some() {
        return true;
    }
    if let Some(source) = plan.downcast_ref::<DataSourceExec>()
        && let Some(config) = source.data_source().downcast_ref::<FileScanConfig>()
        && config.file_source().filter().is_some()
    {
        return true;
    }
    plan.children().into_iter().any(contains_local_filter)
}

pub(super) fn contains_filter_exec(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.downcast_ref::<FilterExec>().is_some()
        || plan.children().into_iter().any(contains_filter_exec)
}

pub(super) fn contains_parquet_source(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if let Some(source) = plan.downcast_ref::<DataSourceExec>()
        && let Some(config) = source.data_source().downcast_ref::<FileScanConfig>()
        && config
            .file_source()
            .downcast_ref::<ParquetSource>()
            .is_some()
    {
        return true;
    }
    plan.children().into_iter().any(contains_parquet_source)
}

/// Replace one analyzed table-operator leaf while preserving every operator in
/// the separately planned native join tree.
pub(super) fn replace_at_path(
    plan: Arc<dyn ExecutionPlan>,
    path: &[usize],
    replacement: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let Some((&index, rest)) = path.split_first() else {
        return Ok(replacement);
    };
    let mut children: Vec<_> = plan.children().into_iter().cloned().collect();
    if index >= children.len() {
        return internal_err!("Bloom plan path contains invalid child index {index}");
    }
    children[index] = replace_at_path(Arc::clone(&children[index]), rest, replacement)?;
    replace_children_if_necessary(plan, children)
}

/// Find the highest subtree proved empty by an exact, empty handoff.
/// Aggregates and unknown operators keep their original empty-input semantics.
pub(super) fn collapse_empty_join(
    plan: &Arc<dyn ExecutionPlan>,
    path: &[usize],
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    use datafusion::logical_expr::JoinType;
    use datafusion::physical_plan::{
        coalesce_partitions::CoalescePartitionsExec, empty::EmptyExec, joins::HashJoinExec,
        projection::ProjectionExec, repartition::RepartitionExec,
    };
    let mut ancestors = Vec::with_capacity(path.len());
    let mut node = plan;
    for &child in path {
        ancestors.push(node);
        let Some(next) = node.children().get(child).copied() else {
            return internal_err!("Bloom empty handoff has invalid child index {child}");
        };
        node = next;
    }
    let mut root = path.len();
    let mut crosses_join = false;
    for (depth, parent) in ancestors.iter().enumerate().rev() {
        if let Some(join) = parent.downcast_ref::<HashJoinExec>() {
            if !matches!(
                join.join_type(),
                JoinType::Inner | JoinType::LeftSemi | JoinType::RightSemi
            ) {
                break;
            }
            crosses_join = true;
        } else if parent.downcast_ref::<ProjectionExec>().is_none()
            && parent.downcast_ref::<FilterExec>().is_none()
            && parent.downcast_ref::<RepartitionExec>().is_none()
            && parent.downcast_ref::<CoalescePartitionsExec>().is_none()
        {
            break;
        }
        root = depth;
    }
    if !crosses_join {
        return Ok(None);
    }
    let empty = Arc::new(EmptyExec::new(ancestors[root].schema()));
    replace_at_path(Arc::clone(plan), &path[..root], empty).map(Some)
}
