//! Materialized sample evidence and cardinality estimators.

use super::super::*;

/// Materialized rows plus the physical population they represent.
///
/// The rowset is used only for estimates. Formal execution always scans or
/// materializes exact rows after propagation decisions have been made.
#[derive(Debug)]
pub(in crate::transfer) struct SampledTable {
    pub(in crate::transfer) partitions: Vec<Vec<RecordBatch>>,
    pub(in crate::transfer) input_rows: usize,
    pub(in crate::transfer) output_rows: usize,
    // Local predicate work on sample rows; source acquisition and I/O are excluded.
    pub(in crate::transfer) filter_compute_ms: f64,
    /// Rows that can still match after conservative metadata pruning. `None`
    /// means the sampler did not establish a narrower source population.
    estimation_population_rows: Option<usize>,
    sampled_row_groups: usize,
    exact: bool,
    // Replacement invalidates these masks; appended filters extend them.
    applied_filters: usize,
    survivor_masks: Vec<BooleanArray>,
    pub(super) local_profile: Option<super::profile::LocalFilterProfile>,
}

impl SampledTable {
    pub(in crate::transfer) fn from_source_sample(
        partitions: Vec<Vec<RecordBatch>>,
        input_rows: usize,
        output_rows: usize,
    ) -> Self {
        Self {
            partitions,
            input_rows,
            output_rows,
            filter_compute_ms: 0.0,
            estimation_population_rows: None,
            sampled_row_groups: 0,
            exact: false,
            applied_filters: 0,
            survivor_masks: vec![],
            local_profile: None,
        }
    }

    pub(in crate::transfer) fn from_output_partitions(partitions: Vec<Vec<RecordBatch>>) -> Self {
        let rows = count_rows(&partitions);
        Self {
            partitions,
            input_rows: rows,
            output_rows: rows,
            filter_compute_ms: 0.0,
            estimation_population_rows: None,
            sampled_row_groups: 0,
            exact: false,
            applied_filters: 0,
            survivor_masks: vec![],
            local_profile: None,
        }
    }

    pub(super) fn from_candidate_sample(
        partitions: Vec<Vec<RecordBatch>>,
        input_rows: usize,
        output_rows: usize,
        population_rows: usize,
        sampled_row_groups: usize,
        exact: bool,
    ) -> Self {
        Self {
            partitions,
            input_rows,
            output_rows,
            filter_compute_ms: 0.0,
            estimation_population_rows: Some(population_rows),
            sampled_row_groups,
            exact,
            applied_filters: 0,
            survivor_masks: vec![],
            local_profile: None,
        }
    }

    pub(in crate::transfer) fn invalidate_filter_results(&mut self) {
        self.applied_filters = 0;
        self.survivor_masks.clear();
        if let Some(profile) = &mut self.local_profile {
            profile.reset_runtime();
        }
    }

    /// Reuse the joint result of previous probes when a new filter arrives.
    /// The original sample and its cardinality denominator remain unchanged.
    pub(in crate::transfer) fn count_survivors(
        &mut self,
        filters: &[CascadeFilter],
        random_state: &RandomState,
    ) -> Result<usize> {
        if filters.len() < self.applied_filters {
            return Err(DataFusionError::Internal(
                "Bloom sample filters must be append-only".to_string(),
            ));
        }
        let new_filters = &filters[self.applied_filters..];
        if let Some(profile) = &mut self.local_profile {
            let (survivors, filter_ns) = profile.apply(new_filters, random_state)?;
            self.filter_compute_ms = filter_ns / 1_000_000.0;
            self.applied_filters = filters.len();
            return Ok(survivors);
        }
        if self.survivor_masks.is_empty() {
            self.survivor_masks = self
                .partitions
                .iter()
                .flatten()
                .map(|batch| BooleanArray::from(vec![true; batch.num_rows()]))
                .collect();
        }
        let mut survivors = 0;
        for (batch, retained) in self
            .partitions
            .iter()
            .flatten()
            .zip(&mut self.survivor_masks)
        {
            for cascade in new_filters {
                if retained.true_count() == 0 {
                    break;
                }
                let mask =
                    evaluate_membership(batch, &cascade.keys, &cascade.filter, random_state)?;
                *retained = datafusion::arrow::compute::and(retained, &mask)?;
            }
            survivors += retained.true_count();
        }
        self.applied_filters = filters.len();
        Ok(survivors)
    }

    pub(in crate::transfer) fn profiled_local_ms(&self, population_rows: f64) -> Option<f64> {
        self.local_profile
            .as_ref()
            .map(|_| self.filter_compute_ms * population_rows / self.input_rows.max(1) as f64)
    }

    pub(in crate::transfer) fn estimate_local_rows(&self, base_rows: f64) -> f64 {
        if self.exact {
            return self.output_rows as f64;
        }
        if self.input_rows == 0 {
            return base_rows;
        }
        let population = self
            .estimation_population_rows
            .map_or(base_rows, |rows| rows as f64);
        (population * self.output_rows as f64 / self.input_rows as f64).clamp(0.0, base_rows)
    }

    pub(in crate::transfer) fn estimate_transfer_survivors(
        &self,
        survivors: usize,
        initial_rows: f64,
    ) -> f64 {
        if self.exact {
            return survivors as f64;
        }
        if self.output_rows == 0 {
            return initial_rows;
        }
        (initial_rows * survivors as f64 / self.output_rows as f64).clamp(0.0, initial_rows)
    }

    pub(in crate::transfer) fn sampled_row_groups(&self) -> usize {
        self.sampled_row_groups
    }

    pub(in crate::transfer) fn is_exact(&self) -> bool {
        self.exact
    }

    pub(in crate::transfer) fn one_observation_estimate(&self, base_rows: usize) -> f64 {
        let population = self
            .estimation_population_rows
            .unwrap_or(base_rows)
            .min(base_rows);
        (population as f64 / self.input_rows.max(1) as f64).max(1.0)
    }

    pub(in crate::transfer) fn estimation_population_rows(&self) -> Option<usize> {
        self.estimation_population_rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_estimate_uses_the_candidate_population() {
        let sample = SampledTable::from_candidate_sample(vec![], 10_000, 100, 20_000, 4, false);
        assert_eq!(sample.estimate_local_rows(1_000_000.0), 200.0);
        assert_eq!(sample.one_observation_estimate(1_000_000), 2.0);
    }

    #[test]
    fn fully_pruned_population_is_an_exact_empty_sample() {
        let sample = SampledTable::from_candidate_sample(vec![], 0, 0, 0, 0, true);
        assert_eq!(sample.estimate_local_rows(1_000_000.0), 0.0);
    }
    #[test]
    fn incremental_probes_match_full_rechecks() {
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use std::collections::BTreeSet;

        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
        let values = Arc::new(Int64Array::from(vec![
            Some(99),
            None,
            Some(1),
            Some(2),
            Some(2),
            Some(3),
            Some(4),
        ])) as ArrayRef;
        let batch = RecordBatch::try_new(schema, vec![values]).unwrap();
        let partitions = vec![vec![batch.slice(1, 3)], vec![batch.slice(4, 3)]];
        let mut sample = SampledTable::from_output_partitions(partitions.clone());
        let random_state = RandomState::with_seed(42);
        let keys = vec![Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>];
        let lineage = crate::lineage::LineageState::new(vec![BTreeSet::from([0])])
            .snapshot(0, &[0])
            .unwrap();
        let mut dense = TransferBloomFilter::dense_integer(1, 4, 64).unwrap();
        for value in [1, 2, 3] {
            dense.insert_integer(value);
        }
        let mut hashed = TransferBloomFilter::with_capacity(10, 0.001);
        let hashes = evaluate_hashes(&batch.slice(4, 1), &keys, &random_state).unwrap();
        hashed.insert(hashes[0]);
        let mut filters = vec![];
        assert_eq!(sample.count_survivors(&filters, &random_state).unwrap(), 6);
        for filter in [
            dense,
            hashed,
            TransferBloomFilter::dense_integer(1, 4, 64).unwrap(),
        ] {
            filters.push(CascadeFilter {
                keys: keys.clone(),
                filter: Arc::new(filter),
                lineage: lineage.clone(),
            });
            let expected = [4, 2, 0][filters.len() - 1];
            assert_eq!(
                count_survivors(&partitions, &filters, &random_state).unwrap(),
                expected
            );
            assert_eq!(
                sample.count_survivors(&filters, &random_state).unwrap(),
                expected
            );
            // Repeating an estimate must retain both the evidence and timings.
            assert_eq!(
                sample.count_survivors(&filters, &random_state).unwrap(),
                expected
            );
            assert_eq!(sample.output_rows, 6);
            assert_eq!(sample.applied_filters, filters.len());
        }
        assert_eq!(sample.count_survivors(&filters, &random_state).unwrap(), 0);
        // Replacing a filter invalidates joint masks, including a zero mask.
        sample.invalidate_filter_results();
        filters.pop();
        assert_eq!(
            sample.count_survivors(&filters, &random_state).unwrap(),
            count_survivors(&partitions, &filters, &random_state).unwrap()
        );
        // A fresh materialization/sample must not inherit an old mask.
        let mut fresh = SampledTable::from_output_partitions(partitions);
        assert_eq!(fresh.count_survivors(&[], &random_state).unwrap(), 6);
    }
    #[test]
    fn replacing_an_earlier_filter_reopens_that_position() {
        use std::collections::BTreeSet;
        let mut lineage =
            crate::lineage::LineageState::new(vec![BTreeSet::from([0, 1]), BTreeSet::from([0])]);
        let filter = Arc::new(TransferBloomFilter::dense_integer(0, 10, 64).unwrap());
        let first = CascadeFilter {
            keys: vec![Arc::new(Column::new("a", 0))],
            filter: Arc::clone(&filter),
            lineage: lineage.snapshot(0, &[0]).unwrap(),
        };
        let second = CascadeFilter {
            keys: vec![Arc::new(Column::new("b", 1))],
            filter: Arc::clone(&filter),
            lineage: lineage.snapshot(0, &[1]).unwrap(),
        };
        let mut sample = SampledTable::from_output_partitions(vec![]);
        sample.applied_filters = 2;
        let mut runtime = TableRuntime {
            initial_estimate: 100.0,
            estimated_rows: 100.0,
            baseline_rows: 100.0,
            local_filter_ms: 0.0,
            pending_filters: vec![first.clone(), second],
            applied_filter_count: 2,
            sample: Some(sample),
            handoff: None,
        };
        lineage.propagate(1, 0, &[0]).unwrap();
        let incoming = CascadeFilter {
            lineage: lineage.snapshot(0, &[0]).unwrap(),
            ..first
        };
        assert!(install_cascade_filter(&mut runtime, incoming));
        assert_eq!(runtime.pending_filters.len(), 2);
        assert_eq!(runtime.applied_filter_count, 0);
        assert_eq!(runtime.sample.unwrap().applied_filters, 0);
    }
}
