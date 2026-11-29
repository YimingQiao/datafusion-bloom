//! Column-granular transfer lineage state.
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ColumnId {
    table: usize,
    column: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct LineageSnapshot {
    columns: BTreeSet<ColumnId>,
    lineages: BTreeSet<usize>,
    key_columns: Vec<ColumnId>,
}

impl LineageSnapshot {
    pub fn is_subset_of(&self, other: &Self) -> bool {
        self.columns.is_subset(&other.columns)
    }

    #[cfg(test)]
    pub(crate) fn contains_column(&self, table: usize, column: usize) -> bool {
        self.columns.contains(&ColumnId { table, column })
    }
}

#[derive(Debug)]
pub(crate) struct LineageState {
    per_table: Vec<BTreeSet<usize>>,
    join_columns: Vec<BTreeSet<usize>>,
    per_column: BTreeMap<ColumnId, BTreeSet<ColumnId>>,
}

impl LineageState {
    pub fn new(join_columns: Vec<BTreeSet<usize>>) -> Self {
        let mut per_column = BTreeMap::new();
        for (table, columns) in join_columns.iter().enumerate() {
            for &column in columns {
                let id = ColumnId { table, column };
                per_column.insert(id, BTreeSet::from([id]));
            }
        }
        Self {
            per_table: (0..join_columns.len())
                .map(|table| BTreeSet::from([table]))
                .collect(),
            join_columns,
            per_column,
        }
    }

    pub fn edge_carries_new_info(
        &self,
        source: usize,
        destination: usize,
        source_keys: &[usize],
        destination_keys: &[usize],
    ) -> Result<bool, String> {
        if source_keys.is_empty() || source_keys.len() != destination_keys.len() {
            return Err("lineage key vectors must be nonempty and paired".into());
        }
        for (&source_key, &destination_key) in source_keys.iter().zip(destination_keys) {
            if !self
                .columns(source, source_key)?
                .is_subset(self.columns(destination, destination_key)?)
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Membership restricts whole rows, so every destination join key receives
    /// source-key provenance. This suppresses echoes and redundant cycle edges.
    /// Suppressing a transfer can retain extra rows, never remove valid rows.
    pub fn propagate(
        &mut self,
        source: usize,
        destination: usize,
        keys: &[usize],
    ) -> Result<(), String> {
        let source_columns = self.union(source, keys)?;
        let source_tables = self
            .per_table
            .get(source)
            .ok_or("unknown lineage source")?
            .clone();
        self.per_table
            .get_mut(destination)
            .ok_or("unknown lineage destination")?
            .extend(source_tables);
        for &column in &self.join_columns[destination] {
            self.per_column
                .get_mut(&ColumnId {
                    table: destination,
                    column,
                })
                .ok_or("unknown lineage column")?
                .extend(source_columns.iter().copied());
        }
        Ok(())
    }

    pub fn snapshot(&self, source: usize, keys: &[usize]) -> Result<LineageSnapshot, String> {
        Ok(LineageSnapshot {
            columns: self.union(source, keys)?,
            lineages: self
                .per_table
                .get(source)
                .ok_or("unknown lineage source")?
                .clone(),
            key_columns: keys
                .iter()
                .map(|&column| ColumnId {
                    table: source,
                    column,
                })
                .collect(),
        })
    }

    fn columns(&self, table: usize, column: usize) -> Result<&BTreeSet<ColumnId>, String> {
        self.per_column
            .get(&ColumnId { table, column })
            .ok_or_else(|| "unknown lineage column".into())
    }

    fn union(&self, table: usize, keys: &[usize]) -> Result<BTreeSet<ColumnId>, String> {
        let mut out = BTreeSet::new();
        for &column in keys {
            out.extend(self.columns(table, column)?.iter().copied());
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppresses_echoes_but_preserves_other_column_provenance() {
        let mut lineage = LineageState::new(vec![
            BTreeSet::from([0]),
            BTreeSet::from([0, 1]),
            BTreeSet::from([0]),
        ]);
        lineage.propagate(0, 1, &[0]).unwrap();
        assert!(lineage.edge_carries_new_info(1, 2, &[1], &[0]).unwrap());
        assert!(!lineage.edge_carries_new_info(0, 1, &[0], &[1]).unwrap());
        let snapshot = lineage.snapshot(1, &[1]).unwrap();
        assert!(snapshot.contains_column(0, 0));
        assert!(snapshot.contains_column(1, 1));
        assert_ne!(snapshot, lineage.snapshot(1, &[0]).unwrap());
        assert!(lineage.propagate(3, 0, &[0]).is_err());
    }
}
