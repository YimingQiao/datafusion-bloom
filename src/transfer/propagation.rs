//! Fixed-point propagation helpers used by the engine's main scheduling loop.

use super::*;
use crate::compat::is_resource_exhausted;

/// Local filters remove write contention, but each worker temporarily owns a
/// complete copy. Bound that tradeoff independently of propagation policy.
const MAX_PARALLEL_MEMBERSHIP_BYTES: usize = 64 * 1024 * 1024;
const MIN_ROWS_PER_MEMBERSHIP_WORKER: usize = 32 * 1024;
const MAX_SMALL_COMPOSITE_ROWS: usize = 2048;

struct IntegerBounds {
    integral: Vec<bool>,
    bounds: Vec<Option<(i128, i128)>>,
}

pub(super) fn initial_active_tables(
    tables: &[TableRuntime],
    config: &BloomConfig,
) -> BTreeSet<TableId> {
    tables
        .iter()
        .enumerate()
        .filter_map(|(id, table)| {
            let reduced = table.estimated_rows < table.baseline_rows * config.excitation_threshold;
            reduced.then_some(id)
        })
        .collect()
}

/// Add sampled filtering work to the materialization score. Zero weight
/// retains cardinality-only ordering, including its stable table-ID ties.
pub(super) fn pop_smallest_active(
    active: &mut BTreeSet<TableId>,
    tables: &[TableRuntime],
    filter_cost_rows_per_ms: f64,
) -> Option<TableId> {
    let score = |id: TableId| tables[id].scheduling_score(filter_cost_rows_per_ms);
    let best = active
        .iter()
        .copied()
        .min_by(|a, b| score(*a).total_cmp(&score(*b)).then(a.cmp(b)))?;
    active.remove(&best);
    Some(best)
}

/// Retain only adjacent directions that can carry lineage not already known at
/// the destination. This is what lets cyclic join graphs reach a fixed point.
pub(super) fn collect_outgoing_edges(
    source: TableId,
    graph: &BloomGraph,
    tables: &[TableRuntime],
    lineage: &LineageTracker,
) -> Result<Vec<DirectedEdge>> {
    graph.edges.iter().try_fold(Vec::new(), |mut output, edge| {
        if let Some(directed) = direct_edge(edge, source) {
            let destination = &tables[directed.destination];
            if destination.estimated_rows <= 0.0
                || !lineage.edge_carries_new_info(
                    source,
                    directed.destination,
                    &directed.source_keys,
                    &directed.destination_keys,
                )?
            {
                return Ok(output);
            }
            output.push(canonicalize_directed_edge(directed)?);
        }
        Ok(output)
    })
}

fn direct_edge(edge: &BloomEdge, source: TableId) -> Option<DirectedEdge> {
    if edge.left == source {
        Some(DirectedEdge {
            destination: edge.right,
            source_keys: edge.left_keys.clone(),
            destination_keys: edge.right_keys.clone(),
        })
    } else if edge.right == source {
        Some(DirectedEdge {
            destination: edge.left,
            source_keys: edge.right_keys.clone(),
            destination_keys: edge.left_keys.clone(),
        })
    } else {
        None
    }
}

/// Give a composite edge a stable key order. Equivalent transfers can then
/// share one filter build and hash the same tuple layout in both directions.
fn canonicalize_directed_edge(mut edge: DirectedEdge) -> Result<DirectedEdge> {
    if edge.source_keys.len() != edge.destination_keys.len() {
        return internal_err!(
            "Bloom edge has {} source keys and {} destination keys",
            edge.source_keys.len(),
            edge.destination_keys.len()
        );
    }
    let mut order = (0..edge.source_keys.len()).collect::<Vec<_>>();
    order.sort_unstable_by_key(|&index| {
        edge.source_keys[index]
            .downcast_ref::<Column>()
            .map(Column::index)
            .unwrap_or(usize::MAX)
    });
    edge.source_keys = order
        .iter()
        .map(|&index| Arc::clone(&edge.source_keys[index]))
        .collect();
    edge.destination_keys = order
        .iter()
        .map(|&index| Arc::clone(&edge.destination_keys[index]))
        .collect();
    Ok(edge)
}

/// Apply propagation received after a source was first materialized, then
/// restore the handoff's ownership invariant. FullRows reserves the temporary
/// old-plus-new peak before compaction so memory pressure triggers fallback.
pub(super) async fn compact_handoff(
    runtime: &mut TableRuntime,
    random_state: &RandomState,
    context: &TaskContext,
    log_steps: bool,
) -> Result<()> {
    if runtime.applied_filter_count == runtime.pending_filters.len() {
        return Ok(());
    }
    let started = Instant::now();
    let filters = runtime.pending_filters[runtime.applied_filter_count..].to_vec();
    // Drop slices of the old handoff before compaction. Even a no-op filter
    // advances the applied-filter prefix used by cached sample masks.
    runtime.sample = None;
    let handoff = runtime
        .handoff
        .as_mut()
        .ok_or_else(|| DataFusionError::Internal("Bloom compaction without data".to_string()))?;
    let original_rows = handoff.row_count();
    let workers = membership_worker_count(handoff, context);
    let target_batch_rows = context.session_config().batch_size();
    let remapped = handoff.remap_filters(&filters)?;
    let filters = match combine_receiver_probes(&remapped) {
        std::borrow::Cow::Borrowed(_) => remapped,
        std::borrow::Cow::Owned(filters) => filters,
    };
    let data = handoff.data_mut();
    if let Some(reservation) = &data.reservation {
        reservation.try_grow(partition_physical_bytes(&data.partitions))?;
    }
    data.partitions = if workers == 1 {
        apply_filters(
            std::mem::take(&mut data.partitions),
            &filters,
            random_state,
            target_batch_rows,
        )?
    } else {
        let reservation = data.reservation.take().map(Arc::new);
        let partitions = apply_filters_parallel(
            std::mem::take(&mut data.partitions),
            filters,
            random_state.clone(),
            target_batch_rows,
            workers,
            reservation.clone(),
        )
        .await?;
        data.reservation = reservation
            .map(|reservation| {
                Arc::try_unwrap(reservation).map_err(|_| {
                    DataFusionError::Internal(
                        "Bloom compaction workers retained their memory reservation".to_string(),
                    )
                })
            })
            .transpose()?;
        partitions
    };
    data.row_count = count_rows(&data.partitions);
    if let Some(reservation) = &data.reservation {
        reservation.try_resize(partition_physical_bytes(&data.partitions))?;
    }
    if data.row_count < original_rows {
        data.generation += 1;
    }
    runtime.applied_filter_count = runtime.pending_filters.len();
    if log_steps {
        eprintln!(
            "  [compact] input_rows={} output_rows={} workers={} elapsed_ms={:.3}",
            original_rows,
            data.row_count,
            workers,
            started.elapsed().as_secs_f64() * 1000.0,
        );
    }
    Ok(())
}

/// Keep at most the strongest known lineage restriction for a given key
/// vector. Replacing an applied restriction reopens the handoff for compaction.
pub(super) fn install_cascade_filter(runtime: &mut TableRuntime, incoming: CascadeFilter) -> bool {
    for (index, existing) in runtime.pending_filters.iter_mut().enumerate() {
        if !same_probe_columns(&existing.keys, &incoming.keys) {
            continue;
        }
        if incoming.lineage.is_subset_of(&existing.lineage) {
            return false;
        }
        if let Some(key) = incoming.filter.exact_singleton()
            && existing.filter.exact_singleton() == Some(key)
        {
            if existing.lineage.is_subset_of(&incoming.lineage) {
                existing.lineage = incoming.lineage;
            }
            // Propagate new provenance without reopening an identical probe.
            return true;
        }
        if existing.lineage.is_subset_of(&incoming.lineage) {
            *existing = incoming;
            // Replacing an already-applied filter adds a stronger pending step.
            runtime.applied_filter_count = runtime.applied_filter_count.min(index);
            // Rebuilt Bloom filters can have different false positives, so
            // a replacement cannot reuse the previous joint sample mask.
            if let Some(sample) = runtime.sample.as_mut() {
                sample.invalidate_filter_results();
            }
            return true;
        }
    }
    runtime.pending_filters.push(incoming);
    true
}

/// A previous filter on the identical ordered key vector covers all current
/// handoff keys: later compactions only remove rows. A membership certificate
/// can therefore prove a new filter is a physical no-op. Conservatively require
/// NULL-free keys, since exact integer bitmaps do not contain NULLs.
pub(super) fn filter_accepts_handoff(
    runtime: &TableRuntime,
    incoming: &CascadeFilter,
    previous: &TransferBloomFilter,
) -> bool {
    if incoming.keys.is_empty() || (incoming.filter.is_dense_integer() && incoming.keys.len() != 1)
    {
        return false;
    }
    let Some(columns) = incoming
        .keys
        .iter()
        .map(|key| key.downcast_ref::<Column>().map(Column::index))
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    let Some(TransferHandoff::FullRows(data)) = &runtime.handoff else {
        return false;
    };
    data.partitions.iter().flatten().all(|batch| {
        columns.iter().all(|&index| {
            batch
                .columns()
                .get(index)
                .is_some_and(|array| array.null_count() == 0)
        })
    }) && incoming.filter.covers_inserted_keys(previous)
}

/// Resolve outgoing transfers against the lineage-aware cache and coalesce
/// equal key vectors into one physical filter build over the source handoff.
pub(super) fn prepare_activations(
    source: TableId,
    edges: &[DirectedEdge],
    lineage: &LineageTracker,
    cache: &TransferFilterCache,
) -> Result<PreparedActivations> {
    let mut activations = Vec::with_capacity(edges.len());
    let mut build_specs: Vec<JoinKeySpec> = vec![];
    for edge in edges {
        let snapshot = lineage.snapshot(source, &edge.source_keys)?;
        let filter = cache.get(&(source, snapshot.clone())).cloned();
        let build_index = if filter.is_none() {
            let signature = key_signature(&edge.source_keys);
            Some(
                build_specs
                    .iter()
                    .position(|keys| key_signature(keys) == signature)
                    .unwrap_or_else(|| {
                        build_specs.push(edge.source_keys.clone());
                        build_specs.len() - 1
                    }),
            )
        } else {
            None
        };
        activations.push(PreparedActivation {
            edge: edge.clone(),
            snapshot,
            filter,
            build_index,
        });
    }
    Ok((activations, build_specs))
}

/// Reuse exact scalar bounds from the same sender and build round to prune
/// storage on individual columns of a composite edge.
pub(super) fn attach_component_constants(
    specs: &[JoinKeySpec],
    filters: &mut [Arc<TransferBloomFilter>],
) {
    if !specs.iter().any(|keys| keys.len() > 1) {
        return;
    }
    let constants: HashMap<_, _> = specs
        .iter()
        .zip(filters.iter())
        .filter_map(|(keys, filter)| {
            let [key] = keys.as_slice() else {
                return None;
            };
            let column = key.downcast_ref::<Column>()?;
            let (lower, upper) = filter.integer_bounds()?;
            (lower == upper).then_some((column.index(), lower))
        })
        .collect();
    if constants.is_empty() {
        return;
    }
    for (keys, filter) in specs.iter().zip(filters) {
        if keys.len() > 1
            && let Some(filter) = Arc::get_mut(filter)
        {
            filter.component_constants = keys
                .iter()
                .enumerate()
                .filter_map(|(position, key)| {
                    let column = key.downcast_ref::<Column>()?;
                    constants
                        .get(&column.index())
                        .map(|&value| (position, value))
                })
                .collect();
        }
    }
}

/// Build every distinct outgoing structure in two shared passes over the
/// materialized source: one for integer min/max and one for insertion.
/// Physical source partitions are assigned to a bounded number of Tokio tasks,
/// so CPU work uses DataFusion's existing runtime rather than private threads.
pub(super) async fn build_transfer_filters(
    source: &TransferHandoff,
    specs: &[Vec<Arc<dyn PhysicalExpr>>],
    random_state: &RandomState,
    false_positive_rate: f64,
    context: &TaskContext,
) -> Result<(Vec<Arc<TransferBloomFilter>>, usize)> {
    if specs.is_empty() {
        return Ok((vec![], 0));
    }

    let keys = specs
        .iter()
        .map(|keys| source.remap_keys(keys))
        .collect::<Result<Vec<_>>>()?;
    // A singleton composite key only needs one fingerprint. Keep the native
    // integer representation for single-column edges in the same handoff.
    if source.row_count() == 1 && keys.iter().any(|key| key.len() > 1) {
        let batch = source
            .partitions()
            .iter()
            .flatten()
            .find(|b| b.num_rows() == 1)
            .ok_or_else(|| DataFusionError::Internal("singleton handoff has no row".into()))?;
        let mut filters = Vec::with_capacity(keys.len());
        for key in &keys {
            if key.len() == 1 {
                let value = key[0].evaluate(batch)?.into_array(1)?;
                if let Some(Some((min, max))) = integer_array_bounds(&value)
                    && let Some(mut filter) =
                        TransferBloomFilter::try_dense_integer(min, max, 1, context)?
                {
                    filter.insert_integer_array(&value);
                    filters.push(Arc::new(filter));
                    continue;
                }
            }
            let hash = evaluate_hashes(batch, key, random_state)?[0];
            filters.push(Arc::new(TransferBloomFilter::single_hash(hash)));
        }
        return Ok((filters, 1));
    }
    let keys = Arc::new(keys);
    let max_workers = membership_worker_count(source, context);
    let IntegerBounds { integral, bounds } = if keys.iter().any(|keys| keys.len() == 1) {
        let bounds_groups = membership_work_groups(source.partitions(), max_workers);
        let partial_bounds = run_bounds_workers(bounds_groups, Arc::clone(&keys)).await?;
        merge_integer_bounds(partial_bounds, keys.len())
    } else {
        IntegerBounds {
            integral: vec![false; keys.len()],
            bounds: vec![None; keys.len()],
        }
    };

    let small_keys = (max_workers == 1
        && (2..=MAX_SMALL_COMPOSITE_ROWS).contains(&source.row_count()))
    .then_some(keys.as_slice());
    let mut filters = allocate_transfer_filters(
        small_keys,
        &integral,
        &bounds,
        source.row_count(),
        false_positive_rate,
        context,
    )?;
    let bytes_per_worker = filters
        .iter()
        .map(TransferBloomFilter::allocated_bytes)
        .sum::<usize>();
    let worker_count = max_workers.min(
        MAX_PARALLEL_MEMBERSHIP_BYTES
            .checked_div(bytes_per_worker.max(1))
            .unwrap_or(1)
            .max(1),
    );

    // Large filters can exceed the worker-local replication budget. Share
    // their sectors while inserting and publish only after every worker joins.
    if worker_count == 1
        && max_workers > 1
        && filters
            .iter()
            .all(TransferBloomFilter::supports_shared_build)
    {
        let shared: Vec<_> = filters.into_iter().map(Arc::new).collect();
        let mut tasks = tokio::task::JoinSet::new();
        for group in membership_work_groups(source.partitions(), max_workers) {
            let filters = shared.clone();
            let keys = Arc::clone(&keys);
            let random = random_state.clone();
            tasks.spawn(async move {
                for batch in group {
                    for (spec, filter) in keys.iter().zip(&filters) {
                        for hash in evaluate_hashes(&batch, spec, &random)? {
                            filter.insert_shared_sector(hash);
                        }
                    }
                }
                Ok::<_, DataFusionError>(())
            });
        }
        let workers = tasks.len();
        while let Some(result) = tasks.join_next().await {
            result.map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))??;
        }
        return Ok((shared, workers));
    }
    if worker_count == 1 {
        insert_membership_rows(
            source.partitions().iter().flatten(),
            keys.as_ref(),
            &mut filters,
            random_state,
            &integral,
        )?;
        return Ok((filters.into_iter().map(Arc::new).collect(), 1));
    }

    // The first set becomes the merged result. If query memory cannot support
    // worker-local copies, release any completed copies and use it serially.
    let mut worker_filters = vec![filters];
    for _ in 1..worker_count {
        match allocate_transfer_filters(
            None,
            &integral,
            &bounds,
            source.row_count(),
            false_positive_rate,
            context,
        ) {
            Ok(filters) => worker_filters.push(filters),
            Err(error) if is_resource_exhausted(&error) => {
                worker_filters.truncate(1);
                let mut filters = worker_filters.pop().expect("first filter set exists");
                insert_membership_rows(
                    source.partitions().iter().flatten(),
                    keys.as_ref(),
                    &mut filters,
                    random_state,
                    &integral,
                )?;
                return Ok((filters.into_iter().map(Arc::new).collect(), 1));
            }
            Err(error) => return Err(error),
        }
    }

    let work_groups = membership_work_groups(source.partitions(), worker_filters.len());
    let actual_workers = worker_filters.len();
    let mut tasks = tokio::task::JoinSet::new();
    for (partitions, mut filters) in work_groups.into_iter().zip(worker_filters) {
        let keys = Arc::clone(&keys);
        let random_state = random_state.clone();
        let integral = integral.clone();
        tasks.spawn(async move {
            insert_membership_rows(
                partitions.iter(),
                keys.as_ref(),
                &mut filters,
                &random_state,
                &integral,
            )?;
            Ok::<_, DataFusionError>(filters)
        });
    }
    let mut completed = Vec::with_capacity(actual_workers);
    while let Some(task) = tasks.join_next().await {
        completed.push(task.map_err(|error| DataFusionError::ExecutionJoin(Box::new(error)))??);
    }
    let mut filters = completed.remove(0);
    for worker_filters in completed {
        for (filter, worker_filter) in filters.iter_mut().zip(&worker_filters) {
            filter.merge_from(worker_filter)?;
        }
    }
    Ok((filters.into_iter().map(Arc::new).collect(), actual_workers))
}

fn allocate_transfer_filters(
    small_keys: Option<&[JoinKeySpec]>,
    integral: &[bool],
    bounds: &[Option<(i128, i128)>],
    row_count: usize,
    false_positive_rate: f64,
    context: &TaskContext,
) -> Result<Vec<TransferBloomFilter>> {
    let mut filters = Vec::with_capacity(bounds.len());
    for (index, bounds) in bounds.iter().enumerate() {
        if small_keys.is_some_and(|keys| keys[index].len() > 1) {
            match TransferBloomFilter::try_small_fingerprints(row_count, context) {
                Ok(filter) => {
                    filters.push(filter);
                    continue;
                }
                Err(error) if is_resource_exhausted(&error) => {}
                Err(error) => return Err(error),
            }
        }
        let dense = if integral[index]
            && let Some((minimum, maximum)) = bounds
            && let Some(max_bits) = dense_integer_bits(*minimum, *maximum, row_count)
        {
            TransferBloomFilter::try_dense_integer(*minimum, *maximum, max_bits, context)?
        } else {
            None
        };
        filters.push(match dense {
            Some(filter) => filter,
            None => {
                TransferBloomFilter::try_with_capacity(row_count, false_positive_rate, context)?
            }
        });
    }
    Ok(filters)
}

fn insert_membership_rows<'a>(
    batches: impl Iterator<Item = &'a RecordBatch>,
    keys: &[JoinKeySpec],
    filters: &mut [TransferBloomFilter],
    random_state: &RandomState,
    integral: &[bool],
) -> Result<()> {
    for batch in batches {
        for (index, (key, filter)) in keys.iter().zip(filters.iter_mut()).enumerate() {
            if filter.is_dense_integer() {
                let array = key[0].evaluate(batch)?.into_array(batch.num_rows())?;
                let supported = filter.insert_integer_array(&array);
                debug_assert!(supported && integral[index]);
            } else {
                for hash in evaluate_hashes(batch, key, random_state)? {
                    filter.insert(hash);
                }
            }
        }
    }
    Ok(())
}

fn inspect_integer_bounds(
    partitions: &[RecordBatch],
    keys: &[JoinKeySpec],
) -> Result<IntegerBounds> {
    let mut result = IntegerBounds {
        integral: keys.iter().map(|keys| keys.len() == 1).collect(),
        bounds: vec![None; keys.len()],
    };
    for batch in partitions {
        for (index, key) in keys.iter().enumerate() {
            if !result.integral[index] {
                continue;
            }
            let array = key[0].evaluate(batch)?.into_array(batch.num_rows())?;
            match integer_array_bounds(&array) {
                Some(Some((minimum, maximum))) => {
                    result.bounds[index] = Some(match result.bounds[index] {
                        Some((previous_minimum, previous_maximum)) => {
                            (previous_minimum.min(minimum), previous_maximum.max(maximum))
                        }
                        None => (minimum, maximum),
                    });
                }
                Some(None) => {}
                None => {
                    result.integral[index] = false;
                    result.bounds[index] = None;
                }
            }
        }
    }
    Ok(result)
}

async fn run_bounds_workers(
    groups: Vec<Vec<RecordBatch>>,
    keys: Arc<Vec<JoinKeySpec>>,
) -> Result<Vec<IntegerBounds>> {
    if groups.len() == 1 {
        return Ok(vec![inspect_integer_bounds(&groups[0], keys.as_ref())?]);
    }
    let worker_count = groups.len();
    let mut tasks = tokio::task::JoinSet::new();
    for partitions in groups {
        let keys = Arc::clone(&keys);
        tasks.spawn(async move { inspect_integer_bounds(&partitions, keys.as_ref()) });
    }
    let mut completed = Vec::with_capacity(worker_count);
    while let Some(task) = tasks.join_next().await {
        completed.push(task.map_err(|error| DataFusionError::ExecutionJoin(Box::new(error)))??);
    }
    Ok(completed)
}

fn merge_integer_bounds(partials: Vec<IntegerBounds>, key_count: usize) -> IntegerBounds {
    let mut merged = IntegerBounds {
        integral: vec![true; key_count],
        bounds: vec![None; key_count],
    };
    for partial in partials {
        for index in 0..key_count {
            merged.integral[index] &= partial.integral[index];
            if !merged.integral[index] {
                merged.bounds[index] = None;
                continue;
            }
            if let Some((minimum, maximum)) = partial.bounds[index] {
                merged.bounds[index] = Some(match merged.bounds[index] {
                    Some((merged_minimum, merged_maximum)) => {
                        (merged_minimum.min(minimum), merged_maximum.max(maximum))
                    }
                    None => (minimum, maximum),
                });
            }
        }
    }
    merged
}

fn membership_worker_count(source: &TransferHandoff, context: &TaskContext) -> usize {
    if !tokio::runtime::Handle::try_current()
        .is_ok_and(|handle| handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
    {
        return 1;
    }
    let non_empty_partitions = source
        .partitions()
        .iter()
        .filter(|partition| !partition.is_empty())
        .count();
    let row_workers = (source.row_count() / MIN_ROWS_PER_MEMBERSHIP_WORKER).max(1);
    context
        .session_config()
        .target_partitions()
        .min(non_empty_partitions)
        .min(row_workers)
        .max(1)
}

/// Greedily assign complete execution partitions by row count. RecordBatch
/// clones only retain Arrow buffers; membership workers never mutate handoff
/// data and do not duplicate its materialized payload.
fn membership_work_groups(
    partitions: &[Vec<RecordBatch>],
    worker_count: usize,
) -> Vec<Vec<RecordBatch>> {
    let mut indexed = partitions
        .iter()
        .filter(|partition| !partition.is_empty())
        .map(|partition| {
            (
                partition.iter().map(RecordBatch::num_rows).sum::<usize>(),
                partition,
            )
        })
        .collect::<Vec<_>>();
    indexed.sort_unstable_by_key(|item| std::cmp::Reverse(item.0));

    let worker_count = worker_count.min(indexed.len()).max(1);
    let mut groups = vec![Vec::new(); worker_count];
    let mut group_rows = vec![0_usize; worker_count];
    for (rows, partition) in indexed {
        let target = group_rows
            .iter()
            .enumerate()
            .min_by_key(|(_, rows)| **rows)
            .map(|(index, _)| index)
            .expect("at least one membership worker");
        groups[target].extend(partition.iter().cloned());
        group_rows[target] = group_rows[target].saturating_add(rows);
    }
    groups
}

/// Admit exact integer membership only for a bounded or sufficiently dense
/// domain; sparse wide domains stay on the fixed-size probabilistic path.
fn dense_integer_bits(minimum: i128, maximum: i128, rows: usize) -> Option<usize> {
    let range = maximum.checked_sub(minimum)?;
    let span = range.checked_add(1)?;
    let density_limit = (rows as i128).saturating_mul(128);
    if range > 8_000_000 && range > density_limit {
        return None;
    }
    usize::try_from(span).ok()
}

/// Estimate the cardinality after all current transfers without changing the
/// formal handoff policy. Small handoffs yield exact survivor counts; larger
/// handoffs and unmaterialized sources use bounded samples for scheduling.
pub(super) async fn estimate_destination(
    table: &BloomTable,
    runtime: &mut TableRuntime,
    required_columns: &[usize],
    services: &HandoffServices,
    random_state: &RandomState,
    sample_rows: usize,
    samples: &PreparedSampleCache,
) -> Result<f64> {
    if runtime.handoff.is_some() {
        return estimate_handoff_rows(runtime, sample_rows, random_state);
    }

    if runtime.sample.is_none() {
        if let Some(sampled) = sample_table(
            table,
            sample_rows,
            SamplingOptions {
                mode: services.sampling_mode,
                profile_filters: services.profile_filters,
                instant_parquet_row_groups: services.instant_parquet_row_groups,
                log_steps: services.log_steps,
            },
            samples,
            &services.parquet_layouts,
            Arc::clone(&services.context),
        )
        .await?
        {
            runtime.sample = Some(sampled);
        } else if table.repeatable {
            let partitions = table.plan.output_partitioning().partition_count().max(1);
            let per_partition = sample_rows.div_ceil(partitions).max(1);
            let limited = Arc::new(LocalLimitExec::new(Arc::clone(&table.plan), per_partition));
            runtime.sample = Some(SampledTable::from_output_partitions(
                collect_partitioned(limited, Arc::clone(&services.context)).await?,
            ));
        } else {
            // An unusual bounded source without a clonable fetch path cannot
            // be sampled safely. Execute it once and retain the exact result.
            ensure_transfer_handoff(table, runtime, required_columns, services, random_state)
                .await?;
            return Ok(runtime
                .handoff
                .as_ref()
                .map_or(0.0, |handoff| handoff.row_count() as f64));
        }
    }
    let sample = runtime.sample.as_mut().ok_or_else(|| {
        DataFusionError::Internal("Bloom destination sample was not initialized".to_string())
    })?;
    let survivors = sample.count_survivors(&runtime.pending_filters, random_state)?;
    if let Some(cost) = sample.profiled_local_ms(runtime.baseline_rows) {
        runtime.local_filter_ms = cost;
    }
    if sample.output_rows == 0 {
        return Ok(runtime.initial_estimate);
    }
    if survivors == 0
        && !sample.is_exact()
        && sample.output_rows as f64 + f64::EPSILON < runtime.initial_estimate
    {
        // Acquisition is complete before propagation. A transfer zero means
        // "smaller than one observed row", not a reason to perform more I/O.
        return Ok((runtime.initial_estimate / sample.output_rows as f64).max(1.0));
    }
    Ok(sample.estimate_transfer_survivors(survivors, runtime.initial_estimate))
}

/// Estimate pending filters over the current handoff without filtering the
/// entire in-memory table twice. Small inputs still use exact counts; larger
/// inputs reuse a bounded sample until compaction changes its population.
fn estimate_handoff_rows(
    runtime: &mut TableRuntime,
    sample_rows: usize,
    random_state: &RandomState,
) -> Result<f64> {
    let handoff = runtime.handoff.as_ref().ok_or_else(|| {
        DataFusionError::Internal("Bloom handoff estimate without data".to_string())
    })?;
    let rows = handoff.row_count();
    let filters = &runtime.pending_filters[runtime.applied_filter_count..];
    if filters.is_empty() {
        return Ok(rows as f64);
    }
    let filters = handoff.remap_filters(filters)?;
    if rows <= sample_rows {
        return Ok(count_survivors(handoff.partitions(), &filters, random_state)? as f64);
    }
    let sample = runtime.sample.get_or_insert_with(|| {
        SampledTable::from_output_partitions(super::sampling::stratified_sample(
            handoff.partitions(),
            sample_rows,
        ))
    });
    if sample.output_rows == 0 {
        return Ok(rows as f64);
    }
    let survivors = sample.count_survivors(&filters, random_state)?;
    // A sampled zero is not proof that the materialized table is empty.
    Ok(sample.estimate_transfer_survivors(survivors.max(1), rows as f64))
}

#[cfg(test)]
mod handoff_estimate_tests {
    use super::*;

    #[test]
    fn filter_cost_changes_order_without_changing_eligibility() {
        let mut expensive = table(1);
        expensive.handoff = None;
        expensive.local_filter_ms = 2.0;
        let cheap = table(100);
        let mut tables = vec![expensive, cheap];
        let active = BTreeSet::from([0, 1]);
        assert_eq!(
            pop_smallest_active(&mut active.clone(), &tables, 0.0),
            Some(0)
        );
        assert_eq!(
            pop_smallest_active(&mut active.clone(), &tables, 1000.0),
            Some(1)
        );
        tables[0].local_filter_ms = 0.0;
        assert_eq!(
            pop_smallest_active(&mut active.clone(), &tables, 1000.0),
            Some(0)
        );
    }

    fn table(rows: usize) -> TableRuntime {
        let schema = Arc::new(Schema::new(vec![datafusion::arrow::datatypes::Field::new(
            "id",
            DataType::Int64,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int64Array::from_iter_values(0..rows as i64))],
        )
        .unwrap();
        TableRuntime {
            initial_estimate: rows as f64,
            estimated_rows: rows as f64,
            baseline_rows: rows as f64,
            local_filter_ms: 0.0,
            pending_filters: vec![],
            applied_filter_count: 0,
            sample: None,
            handoff: Some(TransferHandoff::FullRows(HandoffData {
                partitions: vec![vec![batch]],
                input_row_count: rows,
                row_count: rows,
                generation: 0,
                reservation: None,
                properties: None,
            })),
        }
    }

    fn filter(passing: usize) -> CascadeFilter {
        let domain = passing.max(1024);
        let mut filter =
            TransferBloomFilter::dense_integer(0, (domain - 1) as i128, domain).unwrap();
        for value in 0..passing {
            filter.insert_integer(value as i128);
        }
        CascadeFilter {
            keys: vec![Arc::new(Column::new("id", 0))],
            filter: Arc::new(filter),
            lineage: crate::lineage::LineageState::new(vec![BTreeSet::from([0])])
                .snapshot(0, &[0])
                .unwrap(),
        }
    }

    #[test]
    fn coverage_certificate_requires_null_free_current_keys() {
        let mut runtime = table(8);
        let previous = filter(8);
        let incoming = filter(16);
        assert!(filter_accepts_handoff(
            &runtime,
            &incoming,
            &previous.filter
        ));
        let random = RandomState::with_seed(1);
        assert_eq!(
            count_survivors(
                runtime.handoff.as_ref().unwrap().partitions(),
                std::slice::from_ref(&incoming),
                &random
            )
            .unwrap(),
            8
        );
        assert!(!filter_accepts_handoff(
            &runtime,
            &filter(7),
            &previous.filter
        ));

        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![datafusion::arrow::datatypes::Field::new(
                "id",
                DataType::Int64,
                true,
            )])),
            vec![Arc::new(Int64Array::from(vec![Some(0), None]))],
        )
        .unwrap();
        let data = runtime.handoff.as_mut().unwrap().data_mut();
        data.partitions = vec![vec![batch]];
        data.row_count = 2;
        // The exact bitmap is covered, but NULL would still be removed.
        assert!(incoming.filter.covers_integer_keys(&previous.filter));
        assert!(!filter_accepts_handoff(
            &runtime,
            &incoming,
            &previous.filter
        ));
        assert_eq!(
            count_survivors(
                runtime.handoff.as_ref().unwrap().partitions(),
                std::slice::from_ref(&incoming),
                &random
            )
            .unwrap(),
            1
        );

        runtime.handoff = None;
        assert!(!filter_accepts_handoff(
            &runtime,
            &incoming,
            &previous.filter
        ));
    }

    #[test]
    fn coverage_certificate_remains_sound_after_rows_are_removed() {
        let mut runtime = table(8);
        let previous = filter(16);
        let incoming = filter(32);
        assert!(filter_accepts_handoff(
            &runtime,
            &incoming,
            &previous.filter
        ));
        let data = runtime.handoff.as_mut().unwrap().data_mut();
        data.partitions[0][0] = data.partitions[0][0].slice(3, 2);
        data.row_count = 2;
        assert!(filter_accepts_handoff(
            &runtime,
            &incoming,
            &previous.filter
        ));
        let mut composite = incoming;
        composite.keys.push(Arc::new(Column::new("id", 0)));
        assert!(!filter_accepts_handoff(
            &runtime,
            &composite,
            &previous.filter
        ));
    }

    #[tokio::test]
    async fn singleton_source_keeps_the_full_composite_fingerprint() {
        let source = table(1).handoff.unwrap();
        let random = RandomState::with_seed(1);
        let id: Arc<dyn PhysicalExpr> = Arc::new(Column::new("id", 0));
        let composite = vec![id.clone(), id.clone()];
        let (filters, _) = build_transfer_filters(
            &source,
            &[vec![id], composite.clone()],
            &random,
            0.01,
            &TaskContext::default(),
        )
        .await
        .unwrap();
        assert_eq!(filters[0].exact_singleton(), Some(0));
        let probe = table(16384).handoff.unwrap();
        let hashes = evaluate_hashes(&probe.partitions()[0][0], &composite, &random).unwrap();
        assert!(
            hashes
                .iter()
                .all(|&h| filters[1].might_contain(h) == (h == hashes[0]))
        );
    }

    #[test]
    fn composite_coverage_requires_matching_key_order_and_null_free_columns() {
        let mut runtime = table(8);
        let mut previous = TransferBloomFilter::with_capacity(8, 0.01);
        let random = RandomState::with_seed(1);
        let batch = &runtime.handoff.as_ref().unwrap().partitions()[0][0];
        let keys: Vec<Arc<dyn PhysicalExpr>> = vec![
            Arc::new(Column::new("id", 0)),
            Arc::new(Column::new("id", 0)),
        ];
        let hashes = evaluate_hashes(batch, &keys, &random).unwrap();
        for hash in hashes {
            previous.insert(hash);
        }
        let incoming = CascadeFilter {
            keys,
            filter: Arc::new(previous),
            lineage: filter(8).lineage,
        };
        assert!(filter_accepts_handoff(
            &runtime,
            &incoming,
            &incoming.filter
        ));
        assert_eq!(
            count_survivors(
                runtime.handoff.as_ref().unwrap().partitions(),
                std::slice::from_ref(&incoming),
                &random
            )
            .unwrap(),
            8
        );
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![datafusion::arrow::datatypes::Field::new(
                "id",
                DataType::Int64,
                true,
            )])),
            vec![Arc::new(Int64Array::from(vec![Some(1), None]))],
        )
        .unwrap();
        runtime.handoff.as_mut().unwrap().data_mut().partitions = vec![vec![batch]];
        assert!(!filter_accepts_handoff(
            &runtime,
            &incoming,
            &incoming.filter
        ));
        let forward: Vec<Arc<dyn PhysicalExpr>> =
            vec![Arc::new(Column::new("a", 0)), Arc::new(Column::new("b", 1))];
        let reverse: Vec<Arc<dyn PhysicalExpr>> =
            vec![Arc::new(Column::new("b", 1)), Arc::new(Column::new("a", 0))];
        assert_ne!(key_signature(&forward), key_signature(&reverse));
    }

    #[test]
    fn small_handoff_still_counts_exactly() {
        let mut runtime = table(8);
        runtime.pending_filters.push(filter(2));
        assert_eq!(
            estimate_handoff_rows(&mut runtime, 64, &RandomState::with_seed(1)).unwrap(),
            2.0
        );
        assert!(runtime.sample.is_none());
    }

    #[tokio::test]
    async fn handoff_sample_is_bounded_reused_and_invalidated_after_noop_compaction() {
        let mut runtime = table(1024);
        let random = RandomState::with_seed(1);
        runtime.pending_filters.push(filter(1024));
        assert_eq!(
            estimate_handoff_rows(&mut runtime, 64, &random).unwrap(),
            1024.0
        );
        let sample = runtime.sample.as_ref().unwrap();
        assert_eq!(sample.output_rows, 64);
        let column = Arc::clone(sample.partitions[0][0].column(0));
        estimate_handoff_rows(&mut runtime, 64, &random).unwrap();
        assert!(Arc::ptr_eq(
            &column,
            runtime.sample.as_ref().unwrap().partitions[0][0].column(0)
        ));

        let context = datafusion::execution::context::SessionContext::new().task_ctx();
        let materialized_column =
            Arc::clone(runtime.handoff.as_ref().unwrap().partitions()[0][0].column(0));
        compact_handoff(&mut runtime, &random, &context, false)
            .await
            .unwrap();
        assert!(Arc::ptr_eq(
            &materialized_column,
            runtime.handoff.as_ref().unwrap().partitions()[0][0].column(0),
        ));
        assert!(runtime.sample.is_none());
        assert_eq!(runtime.applied_filter_count, 1);
        runtime.pending_filters.push(filter(0));
        // No sample matches, but only executing the filter can prove empty.
        assert_eq!(
            estimate_handoff_rows(&mut runtime, 64, &random).unwrap(),
            16.0
        );
        compact_handoff(&mut runtime, &random, &context, false)
            .await
            .unwrap();
        assert!(runtime.sample.is_none());
        assert_eq!(
            estimate_handoff_rows(&mut runtime, 64, &random).unwrap(),
            0.0
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn parallel_compaction_preserves_partition_order_and_memory_ownership() {
        use datafusion::execution::context::{SessionConfig, SessionContext};
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use datafusion::execution::runtime_env::RuntimeEnvBuilder;

        let pool = Arc::new(GreedyMemoryPool::new(32 * 1024 * 1024));
        let context = SessionContext::new_with_config_rt(
            SessionConfig::new().with_target_partitions(2),
            RuntimeEnvBuilder::new()
                .with_memory_pool(pool.clone())
                .build_arc()
                .unwrap(),
        )
        .task_ctx();
        let mut runtime = table(131072);
        let handoff = runtime.handoff.as_mut().unwrap();
        let data = handoff.data_mut();
        let batch = data.partitions[0][0].clone();
        data.partitions = (0..4)
            .map(|index| vec![batch.slice(index * 32768, 32768)])
            .collect();
        let reservation = MemoryConsumer::new("compaction-test").register(context.memory_pool());
        reservation
            .try_grow(partition_physical_bytes(&data.partitions))
            .unwrap();
        data.reservation = Some(reservation);
        assert_eq!(membership_worker_count(handoff, &context), 2);
        runtime.pending_filters.push(filter(65536));
        compact_handoff(&mut runtime, &RandomState::with_seed(1), &context, false)
            .await
            .unwrap();
        let handoff = runtime.handoff.as_ref().unwrap();
        assert_eq!(handoff.row_count(), 65536);
        let partitions = handoff.partitions();
        assert_eq!(partitions.len(), 4);
        for (index, partition) in partitions[..2].iter().enumerate() {
            let values = partition[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            assert_eq!(values.value(0), (index * 32768) as i64);
            assert_eq!(
                partition.iter().map(RecordBatch::num_rows).sum::<usize>(),
                32768
            );
        }
        assert!(partitions[2..].iter().all(Vec::is_empty));
        assert_eq!(pool.reserved(), partition_physical_bytes(partitions));
        drop(runtime);
        assert_eq!(pool.reserved(), 0);
    }
}
