//! Session-scoped storage for reusable prepared samples.

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::sync::{Arc, Mutex};

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use tokio::sync::OnceCell;

/// Keep the planner cache useful for long-lived sessions without allowing a
/// stream of unrelated table snapshots to retain memory forever.
const MAX_PREPARED_SAMPLES: usize = 128;

type SampleCell = Arc<OnceCell<Arc<PreparedSourceSample>>>;

/// Query-planner-owned cache of raw, query-independent table samples.
///
/// A cell is installed before asynchronous preparation begins, so concurrent
/// queries share one build instead of scanning the same immutable source in
/// parallel. Completed entries are bounded by a small LRU and their Arrow
/// buffers remain registered with DataFusion's memory pool.
#[derive(Debug, Default)]
pub(crate) struct PreparedSampleCache {
    entries: Mutex<CacheEntries>,
}

#[derive(Debug, Default)]
struct CacheEntries {
    samples: HashMap<String, SampleCell>,
    lru: VecDeque<String>,
}

#[derive(Debug)]
pub(crate) struct PreparedSourceSample {
    pub(crate) partitions: Vec<Vec<RecordBatch>>,
    pub(crate) schema: SchemaRef,
    pub(crate) input_rows: usize,
    _reservation: MemoryReservation,
}

impl PreparedSourceSample {
    /// Bind cached Arrow buffers to DataFusion's memory pool for the lifetime
    /// of the reusable, query-independent sample.
    pub(crate) fn try_new(
        mut partitions: Vec<Vec<RecordBatch>>,
        schema: SchemaRef,
        input_rows: usize,
        context: &TaskContext,
    ) -> Result<Self> {
        let byte_size = partitions
            .iter()
            .flatten()
            .flat_map(|batch| batch.columns())
            .map(|array| array.get_array_memory_size())
            .sum();
        let reservation =
            MemoryConsumer::new("BloomPreparedSample").register(context.memory_pool());
        reservation.try_grow(byte_size)?;
        // Scattered reads produce many tiny batches. Pay the concatenation
        // cost once at the cache boundary, rather than invoking every query's
        // local predicates once per fragment. Sampling rows and order stay
        // unchanged. The optimization is optional under memory pressure.
        if partitions.iter().map(Vec::len).sum::<usize>() > 1
            && reservation.try_grow(byte_size).is_ok()
        {
            let batches = partitions.iter().flatten().collect::<Vec<_>>();
            let rows = batches.iter().map(|batch| batch.num_rows()).sum::<usize>();
            // Amortize fragment setup without serializing every source sample.
            // Bound parallelism by the worker budget and roughly one partition
            // per 2K sample rows. Selected rows and their order stay unchanged.
            let groups = (rows / 2048)
                .max(1)
                .min(context.session_config().target_partitions().max(1))
                .min(batches.len());
            let compact = batches
                .chunks(batches.len().div_ceil(groups))
                .map(|chunk| {
                    datafusion::arrow::compute::concat_batches(&schema, chunk.iter().copied())
                        .map(|batch| vec![batch])
                })
                .collect::<std::result::Result<Vec<_>, _>>();
            if let Ok(compact) = compact {
                let compact_bytes = compact
                    .iter()
                    .flatten()
                    .flat_map(|batch| batch.columns())
                    .map(|array| array.get_array_memory_size())
                    .sum();
                if reservation
                    .try_resize(byte_size.saturating_add(compact_bytes))
                    .is_ok()
                {
                    partitions = compact;
                    reservation.try_resize(compact_bytes)?;
                } else {
                    drop(compact);
                    reservation.try_resize(byte_size)?;
                }
            } else {
                reservation.try_resize(byte_size)?;
            }
        }
        Ok(Self {
            partitions,
            schema,
            input_rows,
            _reservation: reservation,
        })
    }
}

impl PreparedSampleCache {
    /// Return one prepared source snapshot per cache key. The installed
    /// `OnceCell` makes concurrent cache misses single-flight, so a long-lived
    /// session never scans the same immutable source twice in parallel.
    pub(crate) async fn get_or_try_init<F, Fut>(
        &self,
        key: String,
        initialize: F,
    ) -> Result<Arc<PreparedSourceSample>>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<PreparedSourceSample>>,
    {
        let cell = self.cell(key)?;
        let prepared = cell
            .get_or_try_init(|| async { initialize().await.map(Arc::new) })
            .await?;
        Ok(Arc::clone(prepared))
    }

    /// Release reusable samples before falling back after resource exhaustion;
    /// query-local materializations are owned elsewhere and are unaffected.
    pub(crate) fn clear(&self) -> Result<()> {
        let mut entries = self.entries.lock().map_err(|_| poisoned())?;
        entries.samples.clear();
        entries.lru.clear();
        Ok(())
    }

    /// Admit a build before it starts and evict completed entries only. An
    /// in-flight entry may temporarily exceed the bound to preserve
    /// single-flight behavior.
    fn cell(&self, key: String) -> Result<SampleCell> {
        let mut entries = self.entries.lock().map_err(|_| poisoned())?;
        if let Some(cell) = entries.samples.get(&key).cloned() {
            touch(&mut entries.lru, &key);
            return Ok(cell);
        }

        // Do not evict an in-flight build. A brief capacity overshoot is safer
        // than allowing another query to start a duplicate source scan.
        while entries.samples.len() >= MAX_PREPARED_SAMPLES {
            let Some(candidate) = entries.lru.pop_front() else {
                break;
            };
            let initialized = entries
                .samples
                .get(&candidate)
                .is_some_and(|cell| cell.get().is_some());
            if initialized {
                entries.samples.remove(&candidate);
                break;
            }
            entries.lru.push_back(candidate);
            if entries.lru.iter().all(|candidate| {
                entries
                    .samples
                    .get(candidate)
                    .is_some_and(|cell| cell.get().is_none())
            }) {
                break;
            }
        }

        let cell = Arc::new(OnceCell::new());
        entries.samples.insert(key.clone(), Arc::clone(&cell));
        touch(&mut entries.lru, &key);
        Ok(cell)
    }
}

fn touch(lru: &mut VecDeque<String>, key: &str) {
    if let Some(index) = lru.iter().position(|candidate| candidate == key) {
        lru.remove(index);
    }
    lru.push_back(key.to_string());
}

fn poisoned() -> DataFusionError {
    DataFusionError::Internal("Bloom prepared-sample cache lock was poisoned".to_string())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use datafusion::arrow::datatypes::Schema;
    use datafusion::execution::TaskContext;
    use futures::future::join_all;

    use super::*;

    #[test]
    fn prepared_sample_coalesces_without_changing_rows_or_nulls() -> Result<()> {
        use datafusion::arrow::array::{Int64Array, StringArray};
        use datafusion::arrow::datatypes::{DataType, Field};
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("value", DataType::Utf8, true),
        ]));
        let original = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![Some(1), None, Some(2), Some(3)])),
                Arc::new(StringArray::from(vec![
                    Some("one"),
                    Some("unknown"),
                    None,
                    Some("three"),
                ])),
            ],
        )?;
        let sample = PreparedSourceSample::try_new(
            vec![
                vec![original.slice(0, 2)],
                vec![],
                vec![original.slice(2, 2)],
            ],
            schema,
            4,
            &TaskContext::default(),
        )?;
        assert_eq!(sample.input_rows, 4);
        assert_eq!(sample.partitions.len(), 1);
        assert_eq!(sample.partitions[0], vec![original]);
        Ok(())
    }

    #[test]
    fn prepared_sample_keeps_fragments_when_peak_memory_does_not_fit() -> Result<()> {
        use datafusion::arrow::array::Int64Array;
        use datafusion::arrow::datatypes::{DataType, Field};
        use datafusion::execution::context::SessionContext;
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from_iter_values(0..1024))],
        )?;
        let bytes = 2 * batch.column(0).get_array_memory_size();
        let pool = Arc::new(GreedyMemoryPool::new(bytes));
        let context = SessionContext::new_with_config_rt(
            Default::default(),
            RuntimeEnvBuilder::new()
                .with_memory_pool(pool.clone())
                .build_arc()?,
        )
        .task_ctx();
        let sample = PreparedSourceSample::try_new(
            vec![vec![batch.clone()], vec![batch]],
            schema,
            2048,
            &context,
        )?;
        assert_eq!(sample.partitions.len(), 2);
        assert_eq!(pool.reserved(), bytes);
        drop(sample);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[test]
    fn coalescing_preserves_rows_with_bounded_parallelism() -> Result<()> {
        use datafusion::arrow::array::Int64Array;
        use datafusion::arrow::datatypes::{DataType, Field};
        use datafusion::prelude::{SessionConfig, SessionContext};
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let original = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from_iter(
                (0..10240).map(|i| (i % 17 != 0).then_some(i)),
            ))],
        )?;
        for workers in [1, 4, 64] {
            let context = SessionContext::new_with_config(
                SessionConfig::new().with_target_partitions(workers),
            )
            .task_ctx();
            let fragments = (0..10240)
                .step_by(128)
                .map(|offset| vec![original.slice(offset, 128)])
                .collect();
            let sample =
                PreparedSourceSample::try_new(fragments, Arc::clone(&schema), 10240, &context)?;
            assert_eq!(sample.partitions.len(), workers.min(5));
            assert!(sample.partitions.iter().all(|batches| batches.len() == 1));
            assert_eq!(sample.input_rows, 10240);
            let combined = datafusion::arrow::compute::concat_batches(
                &schema,
                sample.partitions.iter().flatten(),
            )?;
            assert_eq!(combined, original);
        }
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_misses_build_one_sample() -> Result<()> {
        let cache = Arc::new(PreparedSampleCache::default());
        let builds = Arc::new(AtomicUsize::new(0));
        let context = Arc::new(TaskContext::default());
        let jobs = (0..16).map(|_| {
            let cache = Arc::clone(&cache);
            let builds = Arc::clone(&builds);
            let context = Arc::clone(&context);
            tokio::spawn(async move {
                cache
                    .get_or_try_init("same-source".to_string(), || async move {
                        builds.fetch_add(1, Ordering::SeqCst);
                        tokio::task::yield_now().await;
                        PreparedSourceSample::try_new(
                            vec![vec![]],
                            Arc::new(Schema::empty()),
                            0,
                            &context,
                        )
                    })
                    .await
            })
        });
        for result in join_all(jobs).await {
            result.expect("cache task")?;
        }
        assert_eq!(builds.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[tokio::test]
    async fn completed_cache_is_bounded() -> Result<()> {
        let cache = PreparedSampleCache::default();
        let context = TaskContext::default();
        for index in 0..(MAX_PREPARED_SAMPLES + 8) {
            cache
                .get_or_try_init(format!("source-{index}"), || async {
                    PreparedSourceSample::try_new(
                        vec![vec![]],
                        Arc::new(Schema::empty()),
                        0,
                        &context,
                    )
                })
                .await?;
        }
        let entries = cache.entries.lock().map_err(|_| poisoned())?;
        assert_eq!(entries.samples.len(), MAX_PREPARED_SAMPLES);
        assert_eq!(entries.lru.len(), MAX_PREPARED_SAMPLES);
        Ok(())
    }
}
