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

pub(crate) fn contains_scalar_subquery(plan: &Arc<dyn ExecutionPlan>) -> bool {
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

/// Fold the highest join proved empty by an exact handoff, preserving the
/// schema and partitioning required by the remaining native plan.
pub(super) fn collapse_empty_join(
    root: &Arc<dyn ExecutionPlan>,
    path: &[usize],
    context: &TaskContext,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    use datafusion::logical_expr::JoinType;
    use datafusion::physical_plan::joins::HashJoinExec;

    let mut ancestors = Vec::with_capacity(path.len());
    let mut node = root;
    for &index in path {
        let Some(child) = node.children().get(index).copied() else {
            return Ok(None);
        };
        ancestors.push(node);
        node = child;
    }

    let mut highest = None;
    for (depth, plan) in ancestors.into_iter().enumerate().rev() {
        if let Some(join) = plan.downcast_ref::<HashJoinExec>()
            && matches!(
                join.join_type(),
                JoinType::Inner | JoinType::LeftSemi | JoinType::RightSemi
            )
        {
            highest = Some((depth, plan));
        } else if plan.children().len() != 1
            || !(crate::graph::is_identity_wrapper(plan.name())
                || plan.downcast_ref::<ProjectionExec>().is_some())
        {
            break;
        }
    }

    let Some((depth, join)) = highest else {
        return Ok(None);
    };
    let partitions = vec![vec![]; join.output_partitioning().partition_count()];
    let empty =
        BloomCollection::try_new(partitions, join.schema(), 0, 0, "empty-join", context, None)?
            .into_exec("empty-join", Some(Arc::clone(join.properties())))?;
    replace_at_path(Arc::clone(root), &path[..depth], empty).map(Some)
}
