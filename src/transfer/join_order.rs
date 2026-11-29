//! Repair unsafe inner subjoins after predicate transfer.
use super::{Arc, ExecutionPlan, Result};

mod probe;
mod safe_join;

pub(crate) use probe::balance_join_probes;

pub(super) fn has_join_chain(root: &Arc<dyn ExecutionPlan>) -> Result<bool> {
    use datafusion::common::tree_node::TreeNode;
    root.exists(|plan| Ok(safe_join::has_join_chain(plan)))
}

pub(super) fn optimize_join_orders(
    root: Arc<dyn ExecutionPlan>,
) -> Result<datafusion::common::tree_node::Transformed<Arc<dyn ExecutionPlan>>> {
    use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};

    root.transform_down(|plan| {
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
    })
}
