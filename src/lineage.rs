//! DataFusion join-key binding for transfer lineage.
use crate::graph::{BloomGraph, TableId};
mod state;
use datafusion::{
    common::{DataFusionError, Result, internal_err},
    physical_expr::{PhysicalExpr, expressions::Column},
};
pub(crate) use state::LineageSnapshot;
pub(crate) use state::LineageState;
use std::{collections::BTreeSet, sync::Arc};

#[derive(Debug)]
pub(crate) struct LineageTracker(LineageState);
impl LineageTracker {
    pub(crate) fn try_new(graph: &BloomGraph) -> Result<Self> {
        let mut columns = vec![BTreeSet::new(); graph.tables.len()];
        for edge in &graph.edges {
            columns[edge.left].extend(indices(&edge.left_keys)?);
            columns[edge.right].extend(indices(&edge.right_keys)?);
        }
        Ok(Self(LineageState::new(columns)))
    }
    pub(crate) fn edge_carries_new_info(
        &self,
        source: TableId,
        destination: TableId,
        source_keys: &[Arc<dyn PhysicalExpr>],
        destination_keys: &[Arc<dyn PhysicalExpr>],
    ) -> Result<bool> {
        self.0
            .edge_carries_new_info(
                source,
                destination,
                &indices(source_keys)?,
                &indices(destination_keys)?,
            )
            .map_err(DataFusionError::Internal)
    }
    pub(crate) fn propagate(
        &mut self,
        source: TableId,
        destination: TableId,
        keys: &[Arc<dyn PhysicalExpr>],
    ) -> Result<()> {
        self.0
            .propagate(source, destination, &indices(keys)?)
            .map_err(DataFusionError::Internal)
    }
    pub(crate) fn snapshot(
        &self,
        source: TableId,
        keys: &[Arc<dyn PhysicalExpr>],
    ) -> Result<LineageSnapshot> {
        self.0
            .snapshot(source, &indices(keys)?)
            .map_err(DataFusionError::Internal)
    }
}
fn indices(keys: &[Arc<dyn PhysicalExpr>]) -> Result<Vec<usize>> {
    keys.iter()
        .map(|key| {
            let Some(column) = key.downcast_ref::<Column>() else {
                return internal_err!("Bloom lineage requires column join keys");
            };
            Ok(column.index())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::Column;

    use super::{LineageState, LineageTracker};

    fn key(name: &str, index: usize) -> Arc<dyn PhysicalExpr> {
        Arc::new(Column::new(name, index))
    }

    fn tracker() -> LineageTracker {
        LineageTracker(LineageState::new(vec![
            [0].into_iter().collect(),
            [0, 1].into_iter().collect(),
            [0].into_iter().collect(),
        ]))
    }

    #[test]
    fn transfer_marks_every_destination_join_key() {
        let mut tracker = tracker();
        tracker.propagate(0, 1, &[key("a", 0)]).unwrap();

        assert!(
            tracker
                .edge_carries_new_info(1, 2, &[key("b_other", 1)], &[key("c", 0)])
                .unwrap()
        );
        let snapshot = tracker.snapshot(1, &[key("b_other", 1)]).unwrap();
        assert!(snapshot.contains_column(0, 0));
        assert!(snapshot.contains_column(1, 1));
    }

    #[test]
    fn snapshot_subsumption_is_column_granular() {
        let mut tracker = tracker();
        let before = tracker.snapshot(1, &[key("b", 1)]).unwrap();
        tracker.propagate(0, 1, &[key("a", 0)]).unwrap();
        let after = tracker.snapshot(1, &[key("b", 1)]).unwrap();
        assert!(before.is_subset_of(&after));
        assert!(!after.is_subset_of(&before));
    }
}
