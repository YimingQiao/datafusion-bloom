//! Local predicate work remaining after received filters, measured on common
//! sample rows. Profiling never changes the predicates or their native order.

use super::*;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatchOptions;
use datafusion::common::cast::as_boolean_array;

enum SampleStep {
    Filter(Arc<dyn PhysicalExpr>),
    Project(Vec<usize>, SchemaRef),
}

#[derive(Debug)]
struct LocalStage {
    input_masks: Vec<BooleanArray>,
    input_rows: usize,
    evaluation_ns: f64,
}

#[derive(Debug)]
pub(super) struct LocalFilterProfile {
    // Schema matches the table's output, but rows precede its local filters.
    // Column-only projections retain Arrow buffers without copying payloads.
    batches: Vec<RecordBatch>,
    local_passes: Vec<BooleanArray>,
    runtime_passes: Vec<BooleanArray>,
    stages: Vec<LocalStage>,
    // Coalescing owns a new raw sample, independent of the prepared cache.
    _reservation: MemoryReservation,
}

impl LocalFilterProfile {
    pub(super) fn reset_runtime(&mut self) {
        self.runtime_passes = self
            .batches
            .iter()
            .map(|batch| BooleanArray::from(vec![true; batch.num_rows()]))
            .collect();
    }

    pub(super) fn apply(
        &mut self,
        filters: &[CascadeFilter],
        random_state: &RandomState,
    ) -> Result<(usize, f64)> {
        let mut survivors = 0;
        for ((batch, runtime), local) in self
            .batches
            .iter()
            .zip(&mut self.runtime_passes)
            .zip(&self.local_passes)
        {
            for filter in filters {
                if runtime.true_count() == 0 {
                    break;
                }
                let passes =
                    evaluate_membership(batch, &filter.keys, &filter.filter, random_state)?;
                *runtime = datafusion::arrow::compute::and(runtime, &passes)?;
            }
            survivors += datafusion::arrow::compute::and(runtime, local)?.true_count();
        }
        let mut cost_ns = 0.0;
        for stage in &self.stages {
            if stage.input_rows == 0 {
                continue;
            }
            let mut input_rows = 0;
            for (local_input, runtime) in stage.input_masks.iter().zip(&self.runtime_passes) {
                input_rows += datafusion::arrow::compute::and(local_input, runtime)?.true_count();
            }
            cost_ns += stage.evaluation_ns * input_rows as f64 / stage.input_rows as f64;
        }
        Ok((survivors, cost_ns))
    }
}

/// Evaluate the normal filter/projection sample pipeline once, retaining row
/// correspondence for later cheap runtime probes. Unknown operators or computed
/// projections keep the existing native execution path; do not evaluate a
/// projection on rows that its preceding filter would have removed.
pub(super) fn profile_sample(
    plan: &Arc<dyn ExecutionPlan>,
    context: &TaskContext,
    log_steps: bool,
) -> Result<Option<SampledTable>> {
    let mut steps = vec![];
    let Some(source) = sample_steps(plan, &mut steps) else {
        return Ok(None);
    };
    if !steps
        .iter()
        .any(|step| matches!(step, SampleStep::Filter(_)))
    {
        return Ok(None);
    }
    let mut profile = LocalFilterProfile {
        batches: vec![],
        local_passes: vec![],
        runtime_passes: vec![],
        _reservation: MemoryConsumer::new("BloomFilterProfile").register(context.memory_pool()),
        stages: steps
            .iter()
            .filter(|step| matches!(step, SampleStep::Filter(_)))
            .map(|_| LocalStage {
                input_masks: vec![],
                input_rows: 0,
                evaluation_ns: 0.0,
            })
            .collect(),
    };
    // Physical sample access points can produce tiny batches. Normalize them
    // before timing predicates so per-batch setup is amortized as in execution,
    // rather than extrapolated once per small sample fragment to the full table.
    // This preparation is outside the predicate timer and preserves every row.
    let input = datafusion::arrow::compute::concat_batches(
        &source.original_schema(),
        source.partitions().iter().flatten(),
    )?;
    let input_rows = input.num_rows();
    profile
        ._reservation
        .try_grow(batch_physical_bytes(&input))?;
    let batch_rows = context.session_config().batch_size().max(1);
    let mut output = Vec::with_capacity(input_rows.div_ceil(batch_rows));
    for offset in (0..input_rows).step_by(batch_rows) {
        let batch = input.slice(offset, batch_rows.min(input_rows - offset));
        let mut raw = batch.clone();
        let mut selected = batch.clone();
        let mut retained = BooleanArray::from(vec![true; batch.num_rows()]);
        let mut stage_index = 0;
        for step in &steps {
            match step {
                SampleStep::Project(columns, schema) => {
                    raw = project(&raw, columns, schema)?;
                    selected = project(&selected, columns, schema)?;
                }
                SampleStep::Filter(predicate) => {
                    let stage = &mut profile.stages[stage_index];
                    stage_index += 1;
                    stage.input_masks.push(retained.clone());
                    stage.input_rows += selected.num_rows();
                    if selected.num_rows() == 0 {
                        continue;
                    }
                    let started = Instant::now();
                    let values = predicate
                        .evaluate(&selected)?
                        .into_array(selected.num_rows())?;
                    stage.evaluation_ns += started.elapsed().as_nanos() as f64;
                    let passes = as_boolean_array(&values)?;
                    let mut next = passes.iter();
                    // SQL NULL is not a passing row. Expand the result into
                    // the original sample coordinates before the next step.
                    retained = BooleanArray::from_iter(retained.iter().map(|present| {
                        Some(present == Some(true) && next.next().flatten() == Some(true))
                    }));
                    selected = filter_record_batch(&selected, passes)?;
                }
            }
        }
        profile.batches.push(raw);
        profile.local_passes.push(retained);
        if selected.num_rows() != 0 {
            output.push(selected);
        }
    }
    let partitions = vec![output];
    let output_rows = count_rows(&partitions);
    let mut sample = SampledTable::from_source_sample(partitions, input_rows, output_rows);
    sample.filter_compute_ms = profile
        .stages
        .iter()
        .map(|stage| stage.evaluation_ns)
        .sum::<f64>()
        / 1_000_000.0;
    if log_steps {
        let predicates = steps.iter().filter_map(|step| match step {
            SampleStep::Filter(predicate) => Some(predicate),
            _ => None,
        });
        for (predicate, stage) in predicates.zip(&profile.stages) {
            eprintln!(
                "  [local-filter-profile] input_rows={} batches={} eval_us={:.3} ns_per_row={:.3} expression={}",
                stage.input_rows,
                stage.input_masks.len(),
                stage.evaluation_ns / 1000.0,
                stage.evaluation_ns / stage.input_rows.max(1) as f64,
                predicate,
            );
        }
    }
    profile.reset_runtime();
    sample.local_profile = Some(profile);
    Ok(Some(sample))
}

fn project(batch: &RecordBatch, columns: &[usize], schema: &SchemaRef) -> Result<RecordBatch> {
    Ok(RecordBatch::try_new_with_options(
        Arc::clone(schema),
        columns
            .iter()
            .map(|&column| Arc::clone(batch.column(column)))
            .collect(),
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
}

/// Validate the whole pipeline before profiling anything. Filter expressions
/// are evaluated only on the rows reaching them in their original order.
fn sample_steps<'a>(
    plan: &'a Arc<dyn ExecutionPlan>,
    steps: &mut Vec<SampleStep>,
) -> Option<&'a MemorySourceConfig> {
    if plan.fetch().is_some() {
        return None;
    }
    if let Some(scan) = plan.downcast_ref::<DataSourceExec>() {
        let source = scan.data_source().downcast_ref::<MemorySourceConfig>()?;
        if let Some(columns) = source.projection() {
            steps.push(SampleStep::Project(columns.clone(), plan.schema()));
        }
        return Some(source);
    }
    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        let source = sample_steps(filter.input(), steps)?;
        steps.push(SampleStep::Filter(Arc::clone(filter.predicate())));
        if let Some(columns) = filter.projection() {
            steps.push(SampleStep::Project(columns.to_vec(), filter.schema()));
        }
        return Some(source);
    }
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let columns = projection
            .expr()
            .iter()
            .map(|expression| expression.expr.downcast_ref::<Column>().map(Column::index))
            .collect::<Option<Vec<_>>>()?;
        let source = sample_steps(projection.input(), steps)?;
        steps.push(SampleStep::Project(columns, projection.schema()));
        return Some(source);
    }
    // These nodes affect scheduling and batch sizes, not sampled row values.
    if matches!(
        plan.name(),
        "CoalesceBatchesExec" | "CoalescePartitionsExec" | "RepartitionExec"
    ) {
        let children = plan.children();
        if let [child] = children.as_slice() {
            return sample_steps(child, steps);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::datatypes::Field;
    use datafusion::execution::context::SessionContext;

    #[tokio::test]
    async fn correlated_filters_keep_raw_rows_and_native_results() {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![
                Some(0),
                Some(1),
                Some(2),
                Some(3),
                None,
            ]))],
        )
        .unwrap();
        let mut plan: Arc<dyn ExecutionPlan> = MemorySourceConfig::try_new_exec(
            &[vec![batch.slice(0, 2)], vec![batch.slice(2, 3)]],
            schema,
            None,
        )
        .unwrap();
        for bound in [3_i64, 2] {
            let predicate = Arc::new(BinaryExpr::new(
                Arc::new(Column::new("k", 0)),
                Operator::Lt,
                Arc::new(Literal::new(ScalarValue::Int64(Some(bound)))),
            ));
            plan = Arc::new(FilterExec::try_new(predicate, plan).unwrap());
        }
        plan = Arc::new(
            ProjectionExec::try_new(
                [(
                    Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>,
                    "renamed".to_string(),
                )],
                plan,
            )
            .unwrap(),
        );
        let native = collect_partitioned(Arc::clone(&plan), SessionContext::new().task_ctx())
            .await
            .unwrap();
        let mut sample = profile_sample(&plan, SessionContext::new().task_ctx().as_ref(), false)
            .unwrap()
            .unwrap();
        assert_eq!(sample.input_rows, 5);
        assert_eq!(sample.output_rows, count_rows(&native));
        assert_eq!(sample.partitions[0][0].column(0), native[0][0].column(0));
        assert_eq!(sample.partitions[0][0].schema(), native[0][0].schema());
        let profile = sample.local_profile.as_mut().unwrap();
        assert_eq!(profile.batches.len(), 1);
        profile.stages[0].evaluation_ns = 500.0;
        profile.stages[1].evaluation_ns = 300.0;

        let mut filter = TransferBloomFilter::dense_integer(0, 3, 64).unwrap();
        filter.insert_integer(2);
        filter.insert_integer(3);
        let lineage = crate::lineage::LineageState::new(vec![BTreeSet::from([0])])
            .snapshot(0, &[0])
            .unwrap();
        let filters = vec![CascadeFilter {
            keys: vec![Arc::new(Column::new("renamed", 0))],
            filter: Arc::new(filter),
            lineage,
        }];
        let random = RandomState::with_seed(HASH_SEED);
        assert_eq!(sample.count_survivors(&filters, &random).unwrap(), 0);
        // No final survivors does NOT mean no local evaluation: the first
        // predicate receives two raw rows, and the second receives one.
        assert!((sample.filter_compute_ms - 0.0003).abs() < 1e-12);
        assert_eq!(sample.count_survivors(&filters, &random).unwrap(), 0);
        assert!((sample.filter_compute_ms - 0.0003).abs() < 1e-12);
        sample.invalidate_filter_results();
        assert_eq!(sample.count_survivors(&[], &random).unwrap(), 2);
        assert!((sample.filter_compute_ms - 0.0008).abs() < 1e-12);
    }

    #[test]
    fn computed_projections_keep_native_execution() {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
        let source = MemorySourceConfig::try_new_exec(&[vec![]], schema, None).unwrap();
        let expression = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("k", 0)),
            Operator::Plus,
            Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
        )) as Arc<dyn PhysicalExpr>;
        let plan =
            Arc::new(ProjectionExec::try_new([(expression, "k".to_string())], source).unwrap())
                as Arc<dyn ExecutionPlan>;
        assert!(
            profile_sample(&plan, SessionContext::new().task_ctx().as_ref(), false)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn coalesced_sample_obeys_query_memory_budget() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;

        let pool = Arc::new(GreedyMemoryPool::new(0));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(pool.clone())
            .build_arc()
            .unwrap();
        let context = SessionContext::new_with_config_rt(
            datafusion::execution::context::SessionConfig::new(),
            runtime,
        );
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![1, 2]))],
        )
        .unwrap();
        let source = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
        let predicate = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("k", 0)),
            Operator::Lt,
            Arc::new(Literal::new(ScalarValue::Int64(Some(2)))),
        ));
        let plan =
            Arc::new(FilterExec::try_new(predicate, source).unwrap()) as Arc<dyn ExecutionPlan>;
        let error = profile_sample(&plan, context.task_ctx().as_ref(), false).unwrap_err();
        assert!(crate::compat::is_resource_exhausted(&error));
        assert_eq!(pool.reserved(), 0);
    }
}
