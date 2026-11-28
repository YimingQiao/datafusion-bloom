use std::fmt;
use std::sync::Arc;

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::Result;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::source::{DataSource, DataSourceExec};
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::physical_expr::projection::ProjectionExprs;
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::execution_plan::SchedulingType;
use datafusion::physical_plan::{
    DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream, Statistics,
};

/// Query-scoped, immutable materialized data produced by Bloom transfer.
pub struct BloomCollection {
    schema: SchemaRef,
    partitions: Vec<Vec<RecordBatch>>,
    input_row_count: usize,
    row_count: usize,
    byte_size: usize,
    generation: u64,
    _reservation: MemoryReservation,
}

impl fmt::Debug for BloomCollection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BloomCollection")
            .field("partitions", &self.partitions.len())
            .field("input_row_count", &self.input_row_count)
            .field("row_count", &self.row_count)
            .field("byte_size", &self.byte_size)
            .field("generation", &self.generation)
            .finish()
    }
}

impl BloomCollection {
    /// Establish the ownership and accounting boundary of a FullRows handoff.
    ///
    /// Materialization must never introduce rows or retain unaccounted Arrow
    /// buffers. Once constructed, the collection is immutable and can safely
    /// replace its table-operator leaf in the formal plan.
    pub(crate) fn try_new(
        mut partitions: Vec<Vec<RecordBatch>>,
        schema: SchemaRef,
        input_row_count: usize,
        generation: u64,
        label: &str,
        context: &TaskContext,
        reservation: Option<MemoryReservation>,
    ) -> Result<Arc<Self>> {
        if partitions.is_empty() {
            partitions.push(vec![]);
        }

        for batch in partitions.iter().flatten() {
            if batch.schema() != schema {
                return datafusion::common::plan_err!(
                    "Bloom materialization schema mismatch: expected {}, got {}",
                    schema,
                    batch.schema()
                );
            }
        }

        let row_count = partitions.iter().flatten().map(RecordBatch::num_rows).sum();
        if row_count > input_row_count {
            return datafusion::common::internal_err!(
                "Bloom materialization grew from {input_row_count} to {row_count} rows"
            );
        }
        let byte_size = partitions
            .iter()
            .flatten()
            .flat_map(|batch| batch.columns())
            .map(|array| array.get_array_memory_size())
            .sum();

        let reservation = if let Some(reservation) = reservation {
            reservation.try_resize(byte_size)?;
            reservation
        } else {
            let reservation = MemoryConsumer::new(format!("BloomCollection[{label}]"))
                .register(context.memory_pool());
            reservation.try_grow(byte_size)?;
            reservation
        };

        Ok(Arc::new(Self {
            schema,
            partitions,
            input_row_count,
            row_count,
            byte_size,
            generation,
            _reservation: reservation,
        }))
    }

    /// Schema of the materialized table operator.
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// Partitioned Arrow batches retained by this collection.
    pub fn partitions(&self) -> &[Vec<RecordBatch>] {
        &self.partitions
    }

    /// Exact number of materialized rows.
    pub fn row_count(&self) -> usize {
        self.row_count
    }

    /// Exact row count before transfer filters were applied.
    pub fn input_row_count(&self) -> usize {
        self.input_row_count
    }

    /// Accounted Arrow array memory in bytes.
    pub fn byte_size(&self) -> usize {
        self.byte_size
    }

    /// Transfer generation represented by this materialization.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Expose the handoff as a DataFusion source backed by the retained Arrow buffers.
    pub(crate) fn into_exec(
        self: Arc<Self>,
        label: impl Into<String>,
        properties: Option<Arc<PlanProperties>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // Filtering and per-partition compaction preserve partition membership
        // and ordering. Only accept properties from this materialization's
        // actual scan plan with matching schema and partition count.
        let properties = properties.filter(|properties| {
            properties.output_partitioning().partition_count() == self.partitions.len()
                && properties.equivalence_properties().schema() == &self.schema
        });
        let movable = properties.as_ref().is_none_or(|p| {
            p.output_ordering().is_none()
                && matches!(
                    p.output_partitioning(),
                    Partitioning::UnknownPartitioning(_) | Partitioning::RoundRobinBatch(_)
                )
        });
        let balanced = movable.then(|| self.split_lone_partition()).flatten();
        let memory = MemorySourceConfig::try_new(
            balanced.as_deref().unwrap_or(&self.partitions),
            Arc::clone(&self.schema),
            None,
        )?;
        let properties = properties.filter(|_| balanced.is_none());
        let source = BloomCollectionSource {
            collection: self,
            memory,
            properties,
            key_domains: Arc::default(),
            label: label.into(),
        };
        Ok(Arc::new(DataSourceExec::new(Arc::new(source))))
    }

    // An empty probe partition contributes no parallelism, even when the remaining
    // few keys have high join fanout. Arrow slices share the collection's buffers.
    fn split_lone_partition(&self) -> Option<Vec<Vec<RecordBatch>>> {
        let count = self.partitions.len();
        if count < 2 || self.row_count < count {
            return None;
        }
        let mut populated = self
            .partitions
            .iter()
            .filter(|p| p.iter().any(|b| b.num_rows() > 0));
        let batches = populated.next()?;
        if populated.next().is_some() {
            return None;
        }

        let mut batches = batches.iter().filter(|batch| batch.num_rows() > 0);
        let mut batch = batches.next()?;
        let mut offset = 0;
        let mut partitions = Vec::with_capacity(count);
        for index in 0..count {
            let mut remaining =
                self.row_count / count + usize::from(index < self.row_count % count);
            let mut part = Vec::new();
            while remaining > 0 {
                if offset == batch.num_rows() {
                    batch = batches.next()?;
                    offset = 0;
                }
                let len = remaining.min(batch.num_rows() - offset);
                part.push(batch.slice(offset, len));
                remaining -= len;
                offset += len;
            }
            partitions.push(part);
        }
        Some(partitions)
    }
}

#[derive(Clone)]
pub(crate) struct BloomCollectionSource {
    collection: Arc<BloomCollection>,
    memory: MemorySourceConfig,
    properties: Option<Arc<PlanProperties>>,
    label: String,
    key_domains: Arc<[(usize, usize)]>,
}

impl BloomCollectionSource {
    pub(crate) fn with_key_domains(
        plan: &Arc<dyn ExecutionPlan>,
        domains: &[(usize, usize)],
    ) -> Arc<dyn ExecutionPlan> {
        if domains.is_empty() {
            return Arc::clone(plan);
        }
        let Some(source) = plan
            .downcast_ref::<DataSourceExec>()
            .and_then(|scan| scan.data_source().downcast_ref::<Self>())
        else {
            return Arc::clone(plan);
        };
        let source = Self {
            key_domains: domains.into(),
            ..source.clone()
        };
        Arc::new(DataSourceExec::new(Arc::new(source)))
    }
}

impl fmt::Debug for BloomCollectionSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BloomCollectionSource")
            .field("label", &self.label)
            .field("collection", &self.collection)
            .finish()
    }
}

impl DataSource for BloomCollectionSource {
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn open(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        self.memory.open(partition, context)
    }

    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => write!(
                f,
                "BloomCollection: label={}, partitions={}, input_rows={}, rows={}, bytes={}, generation={}",
                self.label,
                self.collection.partitions.len(),
                self.collection.input_row_count,
                self.collection.row_count,
                self.collection.byte_size,
                self.collection.generation
            ),
            DisplayFormatType::TreeRender => {
                writeln!(f, "format=BloomCollection")?;
                writeln!(f, "label={}", self.label)?;
                writeln!(f, "input_rows={}", self.collection.input_row_count)?;
                writeln!(f, "rows={}", self.collection.row_count)?;
                writeln!(f, "bytes={}", self.collection.byte_size)
            }
        }
    }

    fn output_partitioning(&self) -> Partitioning {
        self.properties.as_ref().map_or_else(
            || self.memory.output_partitioning(),
            |properties| properties.output_partitioning().clone(),
        )
    }

    fn eq_properties(&self) -> EquivalenceProperties {
        self.properties.as_ref().map_or_else(
            || self.memory.eq_properties(),
            |properties| properties.equivalence_properties().clone(),
        )
    }

    fn scheduling_type(&self) -> SchedulingType {
        self.memory.scheduling_type()
    }

    fn partition_statistics(&self, partition: Option<usize>) -> Result<Arc<Statistics>> {
        let mut stats = self.memory.partition_statistics(partition)?;
        if partition.is_none() && self.fetch().is_none() && !self.key_domains.is_empty() {
            let stats = Arc::make_mut(&mut stats);
            for &(index, bound) in self.key_domains.iter() {
                let col = &mut stats.column_statistics[index];
                let estimate = bound.min(self.collection.row_count);
                if col.distinct_count.get_value().is_none_or(|v| estimate < *v) {
                    col.distinct_count = datafusion::common::stats::Precision::Inexact(estimate);
                }
            }
        }
        Ok(stats)
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn DataSource>> {
        Some(Arc::new(Self {
            collection: Arc::clone(&self.collection),
            memory: self.memory.clone().with_limit(limit),
            properties: self.properties.clone(),
            key_domains: Arc::clone(&self.key_domains),
            label: self.label.clone(),
        }))
    }

    fn fetch(&self) -> Option<usize> {
        self.memory.fetch()
    }

    fn try_swapping_with_projection(
        &self,
        _projection: &ProjectionExprs,
    ) -> Result<Option<Arc<dyn DataSource>>> {
        // Keeping ProjectionExec above this source is always correct. Projection
        // pushdown can be added once collection ownership and accounting can be
        // preserved through source rewrites.
        Ok(None)
    }
}
