//! Representative source sampling for transfer estimates.
//!
//! Samples influence excitation and handoff cost estimates only. Bloom still
//! executes every committed source exactly, and formal query results never
//! depend on a sampled rowset.

use super::*;
use datafusion::physical_expr::utils::{collect_columns, reassign_expr_columns};

mod evidence;
mod instant;
mod profile;
pub(super) use evidence::SampledTable;
use instant::instant_parquet_sample;

#[derive(Clone, Copy)]
pub(in crate::transfer) struct SamplingOptions {
    pub(in crate::transfer) mode: SamplingMode,
    pub(in crate::transfer) profile_filters: bool,
    pub(in crate::transfer) instant_parquet_row_groups: usize,
    pub(in crate::transfer) log_steps: bool,
}

/// Sample the sole source of a table operator, then execute the same local
/// operator subtree over those rows. This preserves the semantics whose
/// selectivity is being estimated without materializing the full table.
pub(super) async fn sample_table(
    table: &BloomTable,
    target_rows: usize,
    options: SamplingOptions,
    samples: &PreparedSampleCache,
    parquet_layouts: &ParquetLayoutCache,
    context: Arc<TaskContext>,
) -> Result<Option<SampledTable>> {
    let mut sources = vec![];
    let mut path = vec![];
    collect_data_sources(&table.plan, &mut path, &mut sources);
    let [(source_path, source_plan)] = sources.as_slice() else {
        return Ok(None);
    };

    let (sampled_source, input_rows) = if let Some(source_exec) =
        source_plan.downcast_ref::<DataSourceExec>()
        && let Some(source) = source_exec
            .data_source()
            .downcast_ref::<MemorySourceConfig>()
    {
        let raw_partitions = stratified_sample(source.partitions(), target_rows);
        let input_rows = count_rows(&raw_partitions);
        let sampled_source = MemorySourceConfig::try_new_exec(
            &raw_partitions,
            source.original_schema(),
            source.projection().clone(),
        )? as Arc<dyn ExecutionPlan>;
        (sampled_source, input_rows)
    } else if options.mode == SamplingMode::Instant
        && let Some(sampled) = instant_parquet_sample(
            table,
            source_path,
            source_plan,
            target_rows,
            options.instant_parquet_row_groups,
            parquet_layouts,
            Arc::clone(&context),
        )
        .await?
    {
        if options.log_steps {
            eprintln!(
                "  [instant-sample] row_groups={} candidate_rows={:?} input_rows={} output_rows={}",
                sampled.sampled_row_groups(),
                sampled.estimation_population_rows(),
                sampled.input_rows,
                sampled.output_rows,
            );
        }
        return Ok(Some(sampled));
    } else if let Some(parquet) = match options.mode {
        SamplingMode::Prepared => {
            prepared_parquet_sample(
                source_plan,
                target_rows,
                samples,
                parquet_layouts,
                Arc::clone(&context),
            )
            .await?
        }
        SamplingMode::Instant => None,
    } {
        parquet
    } else {
        let partitions = source_plan.output_partitioning().partition_count().max(1);
        let per_partition = target_rows.div_ceil(partitions).max(1);
        let Some(limited_source) = source_plan.with_fetch(Some(per_partition)) else {
            return Ok(None);
        };
        let sampled =
            collect_partitioned(reset_plan_states(limited_source)?, Arc::clone(&context)).await?;
        let input_rows = count_rows(&sampled);
        let sampled_source = MemorySourceConfig::try_new_exec(&sampled, source_plan.schema(), None)?
            as Arc<dyn ExecutionPlan>;
        (sampled_source, input_rows)
    };
    let sampled_plan = replace_at_path(Arc::clone(&table.plan), source_path, sampled_source)?;
    if options.profile_filters
        && let Some(sample) =
            profile::profile_sample(&sampled_plan, context.as_ref(), options.log_steps)?
    {
        return Ok(Some(sample));
    }
    let (partitions, output_rows, filter_compute_ms) =
        collect_sample(sampled_plan, context).await?;
    let mut sample = SampledTable::from_source_sample(partitions, input_rows, output_rows);
    sample.filter_compute_ms = filter_compute_ms;
    Ok(Some(sample))
}

async fn collect_sample(
    plan: Arc<dyn ExecutionPlan>,
    context: Arc<TaskContext>,
) -> Result<(Vec<Vec<RecordBatch>>, usize, f64)> {
    let plan = reset_plan_states(plan)?;
    let partitions = collect_partitioned(Arc::clone(&plan), context).await?;
    let output_rows = count_rows(&partitions);
    let filter_compute_ms = sampled_filter_compute_ns(&plan) as f64 / 1_000_000.0;
    Ok((partitions, output_rows, filter_compute_ms))
}

fn local_parquet_source(
    plan: &Arc<dyn ExecutionPlan>,
) -> Option<(&FileScanConfig, &ParquetSource)> {
    let exec = plan.downcast_ref::<DataSourceExec>()?;
    let config = exec.data_source().downcast_ref::<FileScanConfig>()?;
    if !config.object_store_url.as_str().starts_with("file:") {
        return None;
    }
    let parquet = config.file_source().downcast_ref::<ParquetSource>()?;
    Some((config, parquet))
}

fn sample_parquet_reader(source: &ParquetSource) -> ParquetSource {
    let mut reader = ParquetSource::new(source.table_schema().clone())
        .with_table_parquet_options(source.table_parquet_options().clone());
    if let Some(factory) = source.parquet_file_reader_factory() {
        reader = reader.with_parquet_file_reader_factory(Arc::clone(factory));
    }
    reader
}

fn sample_parquet_scan(
    original: &FileScanConfig,
    reader: Arc<dyn FileSource>,
    files: Vec<datafusion_datasource::PartitionedFile>,
) -> FileScanConfigBuilder {
    FileScanConfigBuilder::from(original.clone())
        .with_source(reader)
        .with_file_groups(
            files
                .into_iter()
                .map(|file| FileGroup::new(vec![file]))
                .collect(),
        )
        .with_limit(None)
        .with_preserve_order(true)
}

/// Native FilterExec timers exclude input polling, and therefore sample I/O.
/// They include Arrow selection/coalescing as part of physical filtering work.
/// Do not sum parent operator timers: that would double-count child execution.
fn sampled_filter_compute_ns(plan: &Arc<dyn ExecutionPlan>) -> usize {
    let local = if plan.downcast_ref::<FilterExec>().is_some() {
        plan.metrics()
            .and_then(|metrics| metrics.elapsed_compute())
            .unwrap_or(0)
    } else if plan.downcast_ref::<DataSourceExec>().is_some() {
        // Parquet exposes expression evaluation separately from page reads and
        // decoding. Never charge the entire source elapsed time as filter CPU.
        plan.metrics()
            .and_then(|metrics| metrics.sum_by_name("row_pushdown_eval_time"))
            .map_or(0, |metric| metric.as_usize())
    } else {
        0
    };
    local
        + plan
            .children()
            .iter()
            .map(|child| sampled_filter_compute_ns(child))
            .sum::<usize>()
}

/// Cache raw sampled values for the columns used by the scan. Filters and
/// output expressions are evaluated after lookup, so different predicates
/// can share a sample when their source and column set agree.
async fn prepared_parquet_sample(
    source_plan: &Arc<dyn ExecutionPlan>,
    target_rows: usize,
    samples: &PreparedSampleCache,
    parquet_layouts: &ParquetLayoutCache,
    context: Arc<TaskContext>,
) -> Result<Option<(Arc<dyn ExecutionPlan>, usize)>> {
    let Some((base, parquet_source)) = local_parquet_source(source_plan) else {
        return Ok(None);
    };

    let source_schema = parquet_source.table_schema().table_schema();
    let predicate = parquet_source.filter();
    let projection = parquet_source.projection();
    let columns = projection.as_ref().and_then(|projection| {
        let exprs = projection
            .as_ref()
            .iter()
            .map(|expr| &expr.expr)
            .chain(predicate.iter());
        let mut indices = BTreeSet::new();
        for expr in exprs {
            for column in collect_columns(expr) {
                if source_schema.index_of(column.name()).ok() != Some(column.index()) {
                    return None;
                }
                indices.insert(column.index());
            }
        }
        (!indices.is_empty() && indices.len() < source_schema.fields().len())
            .then(|| indices.into_iter().collect::<Vec<_>>())
    });
    let mut key = prepared_parquet_sample_key(base, target_rows);
    if let Some(indices) = &columns {
        key.push_str(&format!("|columns={indices:?}"));
    }
    let prepared = samples
        .get_or_try_init(key, || async {
            let (files, _, _) = scattered_sample_files(base, target_rows, 256, parquet_layouts)?;
            if files.is_empty() {
                return Err(DataFusionError::Internal(
                    "Bloom prepared sample has no source files".to_string(),
                ));
            }
            let reader = Arc::new(sample_parquet_reader(parquet_source));
            let full_config = sample_parquet_scan(base, reader, files)
                .with_projection_indices(columns.clone())?
                .build();
            let full_plan = DataSourceExec::from_data_source(full_config);
            let schema = full_plan.schema();
            let partitions = collect_partitioned(full_plan, Arc::clone(&context)).await?;
            let input_rows = count_rows(&partitions);
            PreparedSourceSample::try_new(partitions, schema, input_rows, context.as_ref())
        })
        .await?;

    let memory =
        MemorySourceConfig::try_new_exec(&prepared.partitions, Arc::clone(&prepared.schema), None)?
            as Arc<dyn ExecutionPlan>;
    let bind = |expr: Arc<dyn PhysicalExpr>| {
        if columns.is_some() {
            reassign_expr_columns(expr, prepared.schema.as_ref())
        } else {
            Ok(expr)
        }
    };
    let sampled = if let Some(predicate) = predicate {
        Arc::new(FilterExec::try_new(bind(predicate)?, memory)?) as Arc<dyn ExecutionPlan>
    } else {
        memory
    };
    let Some(projection) = projection else {
        return Ok(Some((sampled, prepared.input_rows)));
    };
    let expressions = projection
        .as_ref()
        .iter()
        .map(|expression| {
            Ok((
                bind(Arc::clone(&expression.expr))?,
                expression.alias.clone(),
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let projected =
        Arc::new(ProjectionExec::try_new(expressions, sampled)?) as Arc<dyn ExecutionPlan>;
    Ok(Some((projected, prepared.input_rows)))
}

/// Bind a reusable sample to source snapshot identity, schema, and sampling
/// target so detectable file replacement or schema evolution cannot reuse
/// stale rows.
fn prepared_parquet_sample_key(config: &FileScanConfig, target_rows: usize) -> String {
    let mut files = config
        .file_groups
        .iter()
        .flat_map(FileGroup::iter)
        .map(|file| {
            format!(
                "{}:{}:{:?}:{:?}:{:?}:{}:{}",
                file.object_meta.location,
                file.object_meta.size,
                file.object_meta.last_modified,
                file.range,
                file.partition_values,
                file.object_meta.e_tag.as_deref().unwrap_or_default(),
                file.object_meta.version.as_deref().unwrap_or_default(),
            )
        })
        .collect::<Vec<_>>();
    files.sort();
    let schema = config
        .file_source()
        .table_schema()
        .table_schema()
        .fields()
        .iter()
        .map(|field| {
            format!(
                "{}:{:?}:{}",
                field.name(),
                field.data_type(),
                field.is_nullable()
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "bloom-prepared-sample-v1|{}|n={target_rows}|schema={schema}|files={}",
        config.object_store_url,
        files.join(";")
    )
}

/// Spread a bounded number of short selections across the global table order.
/// This avoids prefix bias while capping the number of Parquet access points.
pub(super) fn scattered_sample_files(
    config: &FileScanConfig,
    target_rows: usize,
    target_access_points: usize,
    parquet_layouts: &ParquetLayoutCache,
) -> Result<(Vec<datafusion_datasource::PartitionedFile>, usize, usize)> {
    let files = canonical_files(config)?;
    let mut row_groups = Vec::with_capacity(files.len());
    let mut total_rows = 0usize;
    for file in &files {
        let groups = parquet_layouts.row_group_rows(file)?.as_ref().clone();
        total_rows = total_rows.saturating_add(groups.iter().sum::<usize>());
        row_groups.push(groups);
    }
    if total_rows == 0 {
        return Ok((files, 0, 0));
    }
    if total_rows <= target_rows {
        return Ok((files, total_rows, total_rows));
    }

    let wanted = target_rows.min(total_rows);
    let access_points = wanted.min(target_access_points).max(1);
    let rows_per_access = wanted.div_ceil(access_points);
    let mut global_ranges = Vec::with_capacity(access_points);
    for point in 0..access_points {
        let center =
            ((2 * point + 1) as u128 * total_rows as u128 / (2 * access_points) as u128) as usize;
        let start = center
            .saturating_sub(rows_per_access / 2)
            .min(total_rows.saturating_sub(rows_per_access));
        global_ranges.push(start..(start + rows_per_access).min(total_rows));
    }
    let global_ranges = merge_ranges(global_ranges);

    let mut file_start = 0usize;
    let mut output = Vec::with_capacity(files.len());
    for (file, groups) in files.into_iter().zip(row_groups) {
        let file_rows = groups.iter().sum::<usize>();
        let file_end = file_start + file_rows;
        let mut plan = ParquetAccessPlan::new_all(groups.len());
        let mut group_start = file_start;
        for (group_index, group_rows) in groups.into_iter().enumerate() {
            let group_end = group_start + group_rows;
            let ranges = global_ranges
                .iter()
                .filter_map(|range| localize_range(range, group_start, group_end))
                .collect::<Vec<_>>();
            let selected = ranges
                .iter()
                .map(|range| range.end - range.start)
                .sum::<usize>();
            if selected == group_rows {
                plan.scan(group_index);
            } else if selected == 0 {
                plan.skip(group_index);
            } else {
                plan.scan_selection(
                    group_index,
                    RowSelection::from_consecutive_ranges(ranges.into_iter(), group_rows),
                );
            }
            group_start = group_end;
        }
        debug_assert_eq!(group_start, file_end);
        output.push(file.with_extension(plan));
        file_start = file_end;
    }
    let sampled_rows = global_ranges
        .iter()
        .map(|range| range.end - range.start)
        .sum();
    Ok((output, sampled_rows, total_rows))
}

pub(super) fn localize_range(
    range: &Range<usize>,
    group_start: usize,
    group_end: usize,
) -> Option<Range<usize>> {
    let start = range.start.max(group_start);
    let end = range.end.min(group_end);
    (start < end).then(|| (start - group_start)..(end - group_start))
}

fn merge_ranges(mut ranges: Vec<Range<usize>>) -> Vec<Range<usize>> {
    ranges.sort_unstable_by_key(|range| range.start);
    let mut merged: Vec<Range<usize>> = vec![];
    for range in ranges {
        if let Some(last) = merged.last_mut()
            && range.start <= last.end
        {
            last.end = last.end.max(range.end);
        } else {
            merged.push(range);
        }
    }
    merged
}

fn collect_data_sources(
    plan: &Arc<dyn ExecutionPlan>,
    path: &mut Vec<usize>,
    output: &mut Vec<(Vec<usize>, Arc<dyn ExecutionPlan>)>,
) {
    if plan.downcast_ref::<DataSourceExec>().is_some() {
        output.push((path.clone(), Arc::clone(plan)));
        return;
    }
    for (index, child) in plan.children().into_iter().enumerate() {
        path.push(index);
        collect_data_sources(child, path, output);
        path.pop();
    }
}

/// Allocate sample capacity proportionally across in-memory partitions so one
/// large or early partition cannot dominate the estimate.
pub(super) fn stratified_sample(
    partitions: &[Vec<RecordBatch>],
    target_rows: usize,
) -> Vec<Vec<RecordBatch>> {
    let partition_rows = partitions
        .iter()
        .map(|partition| partition.iter().map(RecordBatch::num_rows).sum::<usize>())
        .collect::<Vec<_>>();
    let total_rows = partition_rows.iter().sum::<usize>();
    if total_rows <= target_rows {
        return partitions.to_vec();
    }

    let mut quotas = partition_rows
        .iter()
        .map(|&rows| ((target_rows as u128 * rows as u128) / total_rows as u128) as usize)
        .collect::<Vec<_>>();
    let mut assigned = quotas.iter().sum::<usize>();
    while assigned < target_rows {
        let mut progressed = false;
        for (quota, &rows) in quotas.iter_mut().zip(&partition_rows) {
            if *quota < rows {
                *quota += 1;
                assigned += 1;
                progressed = true;
                if assigned == target_rows {
                    break;
                }
            }
        }
        if !progressed {
            break;
        }
    }

    partitions
        .iter()
        .zip(quotas)
        .map(|(partition, quota)| sample_partition(partition, quota))
        .collect()
}

/// Take small windows across a partition rather than a single prefix, retaining
/// coarse coverage without paying for per-row random sampling.
fn sample_partition(partition: &[RecordBatch], quota: usize) -> Vec<RecordBatch> {
    const WINDOW_ROWS: usize = 32;
    let total_rows = partition.iter().map(RecordBatch::num_rows).sum::<usize>();
    if quota == 0 {
        return vec![];
    }
    if quota >= total_rows {
        return partition.to_vec();
    }

    let window_count = quota.div_ceil(WINDOW_ROWS);
    let mut output = Vec::with_capacity(window_count + 1);
    let mut remaining = quota;
    let mut batch_index = 0;
    let mut batch_start = 0;
    for window in 0..window_count {
        let width = remaining.min(WINDOW_ROWS);
        let max_start = total_rows - width;
        let start = if window_count == 1 {
            max_start / 2
        } else {
            window * max_start / (window_count - 1)
        };
        // Windows advance monotonically. Locate each batch once rather than
        // restarting a scan of the partition for every sample window.
        while start >= batch_start + partition[batch_index].num_rows() {
            batch_start += partition[batch_index].num_rows();
            batch_index += 1;
        }
        // Near a full sample, existing windows can overlap. Keep the shared
        // cursor at the window's start, not at the end of its last slice.
        let mut index = batch_index;
        let mut offset_base = batch_start;
        let mut position = start;
        let end = start + width;
        while position < end {
            while position >= offset_base + partition[index].num_rows() {
                offset_base += partition[index].num_rows();
                index += 1;
            }
            let batch = &partition[index];
            let offset = position - offset_base;
            let take = (end - position).min(batch.num_rows() - offset);
            output.push(batch.slice(offset, take));
            position += take;
        }
        remaining -= width;
    }
    output
}

#[cfg(test)]
mod sampling_layout_tests {
    use super::*;

    #[test]
    fn windows_preserve_positions_across_empty_and_uneven_batches() {
        let schema = Arc::new(Schema::new(vec![datafusion::arrow::datatypes::Field::new(
            "k",
            DataType::Int64,
            false,
        )]));
        for sizes in [vec![0, 7, 0, 97, 2, 0, 509, 0], vec![1; 617]] {
            let mut next = 0_i64;
            let batches = sizes
                .iter()
                .map(|&size| {
                    let values = Int64Array::from_iter_values(next..next + size as i64);
                    next += size as i64;
                    RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(values)]).unwrap()
                })
                .collect::<Vec<_>>();
            for quota in [0, 1, 31, 32, 33, 65, 256, 614, 615, 616, 617, 1000] {
                let sampled = sample_partition(&batches, quota);
                let actual = sampled
                    .iter()
                    .flat_map(|batch| {
                        batch
                            .column(0)
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .unwrap()
                            .values()
                            .iter()
                            .copied()
                    })
                    .collect::<Vec<_>>();
                let rows = next as usize;
                let expected = if quota >= rows {
                    (0..next).collect::<Vec<_>>()
                } else {
                    let count = quota.div_ceil(32);
                    (0..count)
                        .flat_map(|window| {
                            let width = (quota - window * 32).min(32);
                            let max_start = rows - width;
                            let start = if count == 1 {
                                max_start / 2
                            } else {
                                window * max_start / (count - 1)
                            };
                            (start..start + width).map(|row| row as i64)
                        })
                        .collect()
                };
                assert_eq!(actual, expected, "quota={quota}, sizes={sizes:?}");
            }
        }
    }
}
