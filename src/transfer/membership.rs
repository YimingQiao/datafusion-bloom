//! Evaluate transfer membership over samples and materialized handoffs.

use super::*;

pub(super) fn same_probe_columns(a: &[Arc<dyn PhysicalExpr>], b: &[Arc<dyn PhysicalExpr>]) -> bool {
    !a.is_empty()
        && a.len() == b.len()
        && a.iter().zip(b).all(|(a, b)| {
            matches!((a.downcast_ref::<Column>(), b.downcast_ref::<Column>()),
                 (Some(a), Some(b)) if a.index() == b.index())
        })
}

/// Combine only physical probes. Logical filters retain their separate
/// lineage, sample masks, and applied-prefix positions.
pub(super) fn combine_receiver_probes(
    filters: &[CascadeFilter],
) -> std::borrow::Cow<'_, [CascadeFilter]> {
    let mut result = std::borrow::Cow::Borrowed(filters);
    let mut i = 1;
    while i < result.len() {
        let incoming = &result[i];
        let matched = result[..i].iter().enumerate().find_map(|(j, prior)| {
            if !same_probe_columns(&prior.keys, &incoming.keys) {
                return None;
            }
            if Arc::ptr_eq(&prior.filter, &incoming.filter) {
                return Some((j, Arc::clone(&prior.filter)));
            }
            prior
                .filter
                .probe_intersection(&incoming.filter)
                .map(|f| (j, Arc::new(f)))
        });
        if let Some((j, combined)) = matched {
            let result = result.to_mut();
            result[j].filter = combined;
            result.remove(i);
        } else {
            i += 1;
        }
    }
    result
}

/// Evaluate transfer membership for an estimate without mutating or
/// re-owning the sampled/materialized batches.
pub(super) fn count_survivors(
    partitions: &[Vec<RecordBatch>],
    filters: &[CascadeFilter],
    random_state: &RandomState,
) -> Result<usize> {
    if filters.is_empty() {
        return Ok(count_rows(partitions));
    }
    partitions.iter().flatten().try_fold(0, |total, batch| {
        Ok(total + membership_mask(batch, filters, random_state)?.true_count())
    })
}

/// Combine masks word-wise, stopping as soon as a batch has no survivors.
fn membership_mask(
    batch: &RecordBatch,
    filters: &[CascadeFilter],
    random_state: &RandomState,
) -> Result<BooleanArray> {
    let Some((first, rest)) = filters.split_first() else {
        return Ok(BooleanArray::from(vec![true; batch.num_rows()]));
    };
    let mut retained = evaluate_membership(batch, &first.keys, &first.filter, random_state)?;
    for cascade in rest {
        if retained.true_count() == 0 {
            break;
        }
        let mask = evaluate_membership(batch, &cascade.keys, &cascade.filter, random_state)?;
        retained = datafusion::arrow::compute::and(&retained, &mask)?;
    }
    Ok(retained)
}

/// Physically apply newly arrived transfer restrictions and immediately reset
/// batch ownership, preventing filtered views from retaining their old input.
pub(super) fn apply_filters(
    partitions: Vec<Vec<RecordBatch>>,
    filters: &[CascadeFilter],
    random_state: &RandomState,
    target_batch_rows: usize,
) -> Result<Vec<Vec<RecordBatch>>> {
    partitions
        .into_iter()
        .map(|partition| filter_partition(partition, filters, random_state, target_batch_rows))
        .collect()
}

fn filter_partition(
    partition: Vec<RecordBatch>,
    filters: &[CascadeFilter],
    random_state: &RandomState,
    target_batch_rows: usize,
) -> Result<Vec<RecordBatch>> {
    let mut output = Vec::with_capacity(partition.len());
    let mut changed = false;
    for batch in partition {
        let mask = membership_mask(&batch, filters, random_state)?;
        let survivor_count = mask.true_count();
        if survivor_count == batch.num_rows() {
            output.push(batch);
        } else {
            changed = true;
            if survivor_count > 0 {
                output.push(filter_record_batch(&batch, &mask)?);
            }
        }
    }
    if changed {
        compact_materialized_partition(output, target_batch_rows.max(1))
    } else {
        // Handoff partitions already own compact buffers. A no-op filter does
        // not create sparse views or require another ownership/compaction pass.
        Ok(output)
    }
}

/// Parallelize existing Arrow partitions on the query's runtime. Bound active
/// tasks by the same worker budget as membership construction, retain physical
/// partition order, and keep the old-plus-new memory reservation alive even if
/// the parent is cancelled while a worker is finishing CPU work.
pub(super) async fn apply_filters_parallel(
    partitions: Vec<Vec<RecordBatch>>,
    filters: Vec<CascadeFilter>,
    random_state: RandomState,
    target_batch_rows: usize,
    workers: usize,
    reservation: Option<Arc<MemoryReservation>>,
) -> Result<Vec<Vec<RecordBatch>>> {
    let mut output = vec![Vec::new(); partitions.len()];
    let mut pending = partitions.into_iter().enumerate();
    let filters = Arc::new(filters);
    let mut tasks = tokio::task::JoinSet::new();
    let spawn = |tasks: &mut tokio::task::JoinSet<Result<(usize, Vec<RecordBatch>)>>,
                 (index, partition)| {
        let filters = Arc::clone(&filters);
        let random_state = random_state.clone();
        let reservation = reservation.clone();
        tasks.spawn(async move {
            let _reservation = reservation;
            filter_partition(partition, &filters, &random_state, target_batch_rows)
                .map(|partition| (index, partition))
        });
    };
    for item in pending.by_ref().take(workers.max(1)) {
        spawn(&mut tasks, item);
    }
    while let Some(task) = tasks.join_next().await {
        let (index, partition) =
            task.map_err(|error| DataFusionError::ExecutionJoin(Box::new(error)))??;
        output[index] = partition;
        if let Some(item) = pending.next() {
            spawn(&mut tasks, item);
        }
    }
    Ok(output)
}

/// Use exact bitmap membership when possible, otherwise hash the complete
/// composite key into the probabilistic structure built by the source.
pub(super) fn evaluate_membership(
    batch: &RecordBatch,
    keys: &[Arc<dyn PhysicalExpr>],
    filter: &TransferBloomFilter,
    random_state: &RandomState,
) -> Result<BooleanArray> {
    if filter.is_dense_integer() && keys.len() == 1 {
        let array = keys[0].evaluate(batch)?.into_array(batch.num_rows())?;
        if let Some(mask) = filter.integer_mask(&array) {
            return Ok(mask);
        }
    }

    let hashes = evaluate_hashes(batch, keys, random_state)?;
    let mask = datafusion::arrow::buffer::BooleanBuffer::collect_bool(hashes.len(), |row| {
        filter.might_contain(hashes[row])
    });
    Ok(BooleanArray::new(mask, None))
}

#[cfg(test)]
pub(super) fn visit_integer_values(array: &ArrayRef, mut visitor: impl FnMut(i128)) -> bool {
    macro_rules! visit {
        ($array_type:ty) => {{
            let Some(values) = array.as_any().downcast_ref::<$array_type>() else {
                return false;
            };
            for value in values.iter().flatten() {
                visitor(value as i128);
            }
            true
        }};
    }
    match array.data_type() {
        DataType::Int8 => visit!(Int8Array),
        DataType::Int16 => visit!(Int16Array),
        DataType::Int32 => visit!(Int32Array),
        DataType::Int64 => visit!(Int64Array),
        DataType::UInt8 => visit!(UInt8Array),
        DataType::UInt16 => visit!(UInt16Array),
        DataType::UInt32 => visit!(UInt32Array),
        DataType::UInt64 => visit!(UInt64Array),
        _ => false,
    }
}

/// Reduce in the Arrow column's native integer width, widening only the two
/// resulting bounds. The outer Option distinguishes unsupported types from
/// a supported column with no non-null values.
pub(super) fn integer_array_bounds(array: &ArrayRef) -> Option<Option<(i128, i128)>> {
    use datafusion::arrow::compute::{max, min};
    macro_rules! bounds {
        ($array_type:ty) => {{
            let values = array.as_any().downcast_ref::<$array_type>()?;
            Some(
                min(values)
                    .zip(max(values))
                    .map(|(lo, hi)| (lo as i128, hi as i128)),
            )
        }};
    }
    match array.data_type() {
        DataType::Int8 => bounds!(Int8Array),
        DataType::Int16 => bounds!(Int16Array),
        DataType::Int32 => bounds!(Int32Array),
        DataType::Int64 => bounds!(Int64Array),
        DataType::UInt8 => bounds!(UInt8Array),
        DataType::UInt16 => bounds!(UInt16Array),
        DataType::UInt32 => bounds!(UInt32Array),
        DataType::UInt64 => bounds!(UInt64Array),
        _ => None,
    }
}

pub(super) fn evaluate_hashes(
    batch: &RecordBatch,
    key_exprs: &[Arc<dyn PhysicalExpr>],
    random_state: &RandomState,
) -> Result<Vec<u64>> {
    let arrays: Vec<ArrayRef> = key_exprs
        .iter()
        .map(|expr| expr.evaluate(batch)?.into_array(batch.num_rows()))
        .collect::<Result<_>>()?;
    let mut hashes = vec![0; batch.num_rows()];
    create_hashes(arrays.iter(), random_state, &mut hashes)?;
    Ok(hashes)
}

pub(super) fn key_signature(keys: &[Arc<dyn PhysicalExpr>]) -> Vec<usize> {
    keys.iter()
        .filter_map(|key| key.downcast_ref::<Column>().map(Column::index))
        .collect()
}

pub(super) fn count_rows(partitions: &[Vec<RecordBatch>]) -> usize {
    partitions.iter().flatten().map(RecordBatch::num_rows).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_bounds_match_scalar_values_and_preserve_empty_semantics() {
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(Int8Array::from(vec![
                Some(i8::MIN),
                None,
                Some(i8::MAX),
                Some(0),
            ])),
            Arc::new(Int32Array::from(vec![
                Some(i32::MIN),
                Some(i32::MAX),
                None,
                Some(-1),
            ])),
            Arc::new(Int64Array::from(vec![
                None,
                Some(i64::MIN),
                Some(i64::MAX),
                None,
            ])),
            Arc::new(UInt64Array::from(vec![None, Some(u64::MAX), Some(0), None])),
            Arc::new(Int64Array::from(vec![None, None])),
        ];
        for array in arrays {
            for offset in 0..=array.len() {
                let slice = array.slice(offset, array.len() - offset);
                let mut values = Vec::new();
                assert!(visit_integer_values(&slice, |value| values.push(value)));
                let expected = values
                    .iter()
                    .min()
                    .copied()
                    .zip(values.iter().max().copied());
                assert_eq!(integer_array_bounds(&slice), Some(expected));
            }
        }
        let strings: ArrayRef = Arc::new(datafusion::arrow::array::StringArray::from(vec!["1"]));
        assert_eq!(integer_array_bounds(&strings), None);
    }
}
