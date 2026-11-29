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
