//! Place transfer membership into table scans without disturbing P0 predicates.

use super::*;

// Keep small exact domains visible to native Parquet page/row-group pruning.
// Match DataFusion's default max_in_list_size for statistics pruning.
const NATIVE_INTEGER_SET_LIMIT: usize = 20;

/// Remove local predicates only after retained locations prove those rows have
/// already passed P0. Projections are reconstructed so the table-operator
/// schema remains unchanged for the subsequent selected re-read.
pub(in crate::transfer) fn strip_verified_local_filters(
    plan: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        let child = strip_verified_local_filters(Arc::clone(filter.input()))?;
        let Some(projection) = filter.projection() else {
            return Ok(child);
        };
        let output_schema = filter.schema();
        let input_schema = child.schema();
        let expressions = projection
            .iter()
            .enumerate()
            .map(|(output_index, &input_index)| {
                let input_field = input_schema.field(input_index);
                (
                    Arc::new(Column::new(input_field.name(), input_index)) as Arc<dyn PhysicalExpr>,
                    output_schema.field(output_index).name().clone(),
                )
            })
            .collect::<Vec<_>>();
        return Ok(Arc::new(ProjectionExec::try_new(expressions, child)?));
    }

    if let Some(source_exec) = plan.downcast_ref::<DataSourceExec>()
        && let Some(base) = source_exec.data_source().downcast_ref::<FileScanConfig>()
        && let Some(parquet_source) = base.file_source().downcast_ref::<ParquetSource>()
    {
        let mut clean_parquet = ParquetSource::new(parquet_source.table_schema().clone())
            .with_table_parquet_options(parquet_source.table_parquet_options().clone());
        if let Some(factory) = parquet_source.parquet_file_reader_factory() {
            clean_parquet = clean_parquet.with_parquet_file_reader_factory(Arc::clone(factory));
        }
        let mut clean_source: Arc<dyn FileSource> = Arc::new(clean_parquet);
        if let Some(projection) = parquet_source.projection() {
            let Some(projected) = clean_source.try_pushdown_projection(projection)? else {
                return internal_err!("Bloom could not recreate a selected Parquet projection");
            };
            clean_source = projected;
        }
        let clean_config = FileScanConfigBuilder::from(base.clone())
            .with_source(clean_source)
            .build();
        return Ok(DataSourceExec::from_data_source(clean_config));
    }

    let children = plan.children();
    if children.is_empty() {
        return Ok(plan);
    }
    let rewritten = children
        .into_iter()
        .map(|child| strip_verified_local_filters(Arc::clone(child)))
        .collect::<Result<Vec<_>>>()?;
    replace_children_if_necessary(plan, rewritten)
}

pub(super) fn strip_parquet_source_predicates(
    plan: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    if let Some(source_exec) = plan.downcast_ref::<DataSourceExec>()
        && let Some(base) = source_exec.data_source().downcast_ref::<FileScanConfig>()
        && let Some(parquet_source) = base.file_source().downcast_ref::<ParquetSource>()
    {
        let mut clean_parquet = ParquetSource::new(parquet_source.table_schema().clone())
            .with_table_parquet_options(parquet_source.table_parquet_options().clone());
        if let Some(factory) = parquet_source.parquet_file_reader_factory() {
            clean_parquet = clean_parquet.with_parquet_file_reader_factory(Arc::clone(factory));
        }
        let mut clean_source: Arc<dyn FileSource> = Arc::new(clean_parquet);
        if let Some(projection) = parquet_source.projection() {
            let Some(projected) = clean_source.try_pushdown_projection(projection)? else {
                return internal_err!("Bloom could not recreate a Parquet projection");
            };
            clean_source = projected;
        }
        let clean_config = FileScanConfigBuilder::from(base.clone())
            .with_source(clean_source)
            .build();
        return Ok(DataSourceExec::from_data_source(clean_config));
    }

    let children = plan.children();
    if children.is_empty() {
        return Ok(plan);
    }
    let rewritten = children
        .into_iter()
        .map(|child| strip_parquet_source_predicates(Arc::clone(child)))
        .collect::<Result<Vec<_>>>()?;
    replace_children_if_necessary(plan, rewritten)
}

/// Keep independently built transfer predicates as sequential stages so cheap
/// membership can reduce rows before expensive local/string expressions.
pub(super) fn transfer_filter_plan(
    plan: Arc<dyn ExecutionPlan>,
    filters: &[CascadeFilter],
) -> Result<Arc<dyn ExecutionPlan>> {
    if filters.is_empty() {
        return Ok(plan);
    }
    let predicates = cascade_predicates(filters, plan.schema().as_ref())?;
    sequential_filter_plan(plan, predicates)
}

fn sequential_filter_plan(
    mut plan: Arc<dyn ExecutionPlan>,
    predicates: impl IntoIterator<Item = Arc<dyn PhysicalExpr>>,
) -> Result<Arc<dyn ExecutionPlan>> {
    for predicate in predicates {
        plan = Arc::new(FilterExec::try_new(predicate, plan)?) as Arc<dyn ExecutionPlan>;
    }
    Ok(plan)
}

fn cascade_predicates(
    filters: &[CascadeFilter],
    schema: &Schema,
) -> Result<Vec<Arc<dyn PhysicalExpr>>> {
    let filters = combine_receiver_probes(filters);
    let mut predicates = Vec::with_capacity(filters.len());
    for cascade in filters.iter() {
        if let [key] = cascade.keys.as_slice()
            && let Some(values) = cascade
                .filter
                .small_integer_values(NATIVE_INTEGER_SET_LIMIT)
        {
            let data_type = key.data_type(schema)?;
            if let Some(values) = values
                .into_iter()
                .map(|value| integer_scalar(value, &data_type))
                .collect::<Option<Vec<_>>>()
            {
                let native: Arc<dyn PhysicalExpr> = match values.as_slice() {
                    [] => Arc::new(Literal::new(ScalarValue::Boolean(Some(false)))),
                    [value] => Arc::new(BinaryExpr::new(
                        Arc::clone(key),
                        Operator::Eq,
                        Arc::new(Literal::new(value.clone())),
                    )),
                    _ => datafusion::physical_expr::expressions::in_list(
                        Arc::clone(key),
                        values
                            .into_iter()
                            .map(|value| Arc::new(Literal::new(value)) as Arc<dyn PhysicalExpr>)
                            .collect(),
                        &false,
                        schema,
                    )?,
                };
                predicates.push(native);
                continue;
            }
        }
        // Dense integer membership already performs its own bounds check.
        // Emitting separate >= and <= expressions at an Arrow FilterExec made
        // every fact row traverse three boolean kernels for the same key,
        // without gaining Parquet statistics pruning at this scan boundary.
        predicates.push(Arc::new(CascadePredicate {
            keys: cascade.keys.clone(),
            filter: Arc::clone(&cascade.filter),
        }) as Arc<dyn PhysicalExpr>);
    }
    Ok(predicates)
}

/// Collect all keys a row-location handoff may need in later propagation
/// rounds. Omitting one would make the physical representation non-transitive.
pub(in crate::transfer) fn required_join_columns(
    graph: &BloomGraph,
    table: TableId,
) -> Result<Vec<usize>> {
    let mut columns = BTreeSet::new();
    for edge in &graph.edges {
        let keys = if edge.left == table {
            Some(&edge.left_keys)
        } else if edge.right == table {
            Some(&edge.right_keys)
        } else {
            None
        };
        for key in keys.into_iter().flatten() {
            let column = key.downcast_ref::<Column>().ok_or_else(|| {
                DataFusionError::Internal(
                    "Bloom graph contains a non-column table join key".to_string(),
                )
            })?;
            columns.insert(column.index());
        }
    }
    Ok(columns.into_iter().collect())
}

/// Measure widths only when cost-based late materialization is enabled;
/// FullRows does not require sampling to establish its semantics.
pub(in crate::transfer) fn materialization_widths(
    policy: HandoffPolicy,
    sample: Option<&[Vec<RecordBatch>]>,
    schema: &Schema,
    required_columns: &[usize],
) -> (usize, usize) {
    match policy {
        HandoffPolicy::FullRows => (
            estimated_schema_width(schema),
            estimated_projection_width(schema, required_columns),
        ),
        HandoffPolicy::CostBasedRowLocations => {
            observed_handoff_widths(sample, schema, required_columns)
        }
    }
}

/// Native equality and small IN lists are the representation used for tiny
/// transferred integer sets. Prioritize these without assuming that every
/// numeric predicate is more selective or cheaper than a string predicate.
pub(in crate::transfer) fn predicate_is_small_integer_set(
    predicate: &Arc<dyn PhysicalExpr>,
    schema: &Schema,
) -> bool {
    let integer_column = |expr: &Arc<dyn PhysicalExpr>| {
        expr.downcast_ref::<Column>().is_some_and(|column| {
            schema
                .fields()
                .get(column.index())
                .is_some_and(|field| field.data_type().is_integer())
        })
    };
    if let Some(binary) = predicate.downcast_ref::<BinaryExpr>() {
        return *binary.op() == Operator::Eq
            && ((integer_column(binary.left())
                && binary.right().downcast_ref::<Literal>().is_some())
                || (integer_column(binary.right())
                    && binary.left().downcast_ref::<Literal>().is_some()));
    }
    if let Some(list) =
        predicate.downcast_ref::<datafusion::physical_expr::expressions::InListExpr>()
    {
        return !list.negated()
            && list.list().len() <= NATIVE_INTEGER_SET_LIMIT
            && integer_column(list.expr())
            && list
                .list()
                .iter()
                .all(|value| value.downcast_ref::<Literal>().is_some());
    }
    false
}

pub(super) fn transfer_scan_plan(
    plan: Arc<dyn ExecutionPlan>,
    filters: &[CascadeFilter],
    context: &TaskContext,
    parquet_membership_placement: ParquetMembershipPlacement,
) -> Result<Arc<dyn ExecutionPlan>> {
    transfer_scan_plan_impl(plan, filters, context, parquet_membership_placement)
}

pub(in crate::transfer) fn formal_transfer_scan_plan(
    plan: Arc<dyn ExecutionPlan>,
    filters: &[CascadeFilter],
    context: &TaskContext,
    parquet_membership_placement: ParquetMembershipPlacement,
) -> Result<Arc<dyn ExecutionPlan>> {
    transfer_scan_plan_impl(plan, filters, context, parquet_membership_placement)
}

/// Add only Bloom's incremental predicates to an already optimized P0 tree.
/// Existing local predicates retain their meaning and placement; the configured
/// membership placement controls whether new predicates enter the Parquet reader.
fn transfer_scan_plan_impl(
    plan: Arc<dyn ExecutionPlan>,
    filters: &[CascadeFilter],
    context: &TaskContext,
    parquet_membership_placement: ParquetMembershipPlacement,
) -> Result<Arc<dyn ExecutionPlan>> {
    let plan = reset_plan_states(plan)?;
    if filters.is_empty() {
        return Ok(plan);
    }
    let has_parquet_source = contains_parquet_source(&plan);

    let predicates = cascade_predicates(filters, plan.schema().as_ref())?;
    let mut options = context.session_config().options().as_ref().clone();
    options.execution.parquet.pushdown_filters = match parquet_membership_placement {
        ParquetMembershipPlacement::Reader => true,
        ParquetMembershipPlacement::PostScan => false,
        ParquetMembershipPlacement::Adaptive => !prefer_post_scan_membership(&plan, &predicates),
    };
    options.execution.parquet.reorder_filters = false;

    // P0 already contains the query's local FilterExec nodes and Parquet
    // pruning predicates. Running DataFusion's complete FilterPushdown rule a
    // second time would inject those local predicates into the source again.
    // Push only the newly built transfer predicates through the existing tree;
    // self-provided filters stay where P0 put them. This is the physical-plan
    // equivalent of DuckDB Bloom attaching only new table filters to a scan.
    let pushed = push_incremental_filters(&plan, predicates.clone(), &options)?;
    let rewritten = pushed.updated_node.unwrap_or(plan);
    let residual = predicates
        .into_iter()
        .zip(pushed.filters)
        .filter_map(|(predicate, result)| matches!(result, PushedDown::No).then_some(predicate))
        .collect::<Vec<_>>();
    let rewritten = if residual.is_empty() {
        rewritten
    } else {
        sequential_filter_plan(rewritten, residual)?
    };
    // The boundary keeps post-scan membership outside the reader, while the
    // optimizer can still move independent integer pruning hints into the
    // source. Reader placement has no boundary and pushes membership too.
    // Only Parquet needs a second, general optimizer pass to convert the
    // staged filters into a reader RowFilter. On other bounded sources that
    // pass would merge Bloom membership back into P0's local FilterExec,
    // forcing expensive local expressions to run over every input row. Keep
    // the two FilterExec stages emitted above: membership first, P0 predicate
    // second over only the survivors.
    let rewritten = if has_parquet_source {
        FilterPushdownRule::new().optimize(rewritten, &options)?
    } else {
        rewritten
    };
    let rewritten = if has_parquet_source && options.execution.parquet.pushdown_filters {
        prioritize_parquet_membership(rewritten)?
    } else {
        rewritten
    };
    ProjectionPushdown::new().optimize(rewritten, &options)
}

/// Random, moderately selective masks can cost more to decode than an Arrow
/// batch of fixed-width values. Keep native tiny-set pruning and scans with
/// local predicates in the reader, where early rejection can avoid payload
/// decoding. Estimated selectivity supplies an additional guard at the caller.
fn prefer_post_scan_membership(
    plan: &Arc<dyn ExecutionPlan>,
    predicates: &[Arc<dyn PhysicalExpr>],
) -> bool {
    if predicates.len() != 1 {
        return false;
    }
    let Some(cascade) = predicates[0].downcast_ref::<CascadePredicate>() else {
        return false;
    };
    if cascade.keys.len() != 1 || cascade.filter.integer_bounds().is_none() {
        return false;
    }
    if !plan.schema().fields().iter().all(|field| {
        field.data_type().is_primitive() || matches!(field.data_type(), DataType::Boolean)
    }) {
        return false;
    }
    contains_parquet_source(plan) && !contains_local_filter(plan)
}

/// Apply simple string equality before composite membership so rejected rows
/// avoid composite key decoding and hashing. Otherwise membership runs early.
fn prioritize_parquet_membership(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    if let Some(source_exec) = plan.downcast_ref::<DataSourceExec>()
        && let Some(base) = source_exec.data_source().downcast_ref::<FileScanConfig>()
        && let Some(parquet_source) = base.file_source().downcast_ref::<ParquetSource>()
        && let Some(predicate) = parquet_source.filter()
    {
        let mut conjuncts = Vec::new();
        for predicate in split_conjunction(&predicate).into_iter().cloned() {
            if !conjuncts
                .iter()
                .any(|existing: &Arc<dyn PhysicalExpr>| existing.eq(&predicate))
            {
                conjuncts.push(predicate);
            }
        }
        // Source predicates use unprojected table-column indexes. The scan's
        // output schema may omit (or reorder) filter-only payload columns.
        let source_schema = parquet_source.table_schema().table_schema();
        let pruning_bounds = integer_pruning_predicates(&conjuncts, source_schema.as_ref())?;
        let has_composite_probe = conjuncts.iter().any(|expr| {
            expr.downcast_ref::<CascadePredicate>()
                .is_some_and(|probe| probe.keys.len() > 1)
        });
        conjuncts.sort_by_key(|predicate| {
            if has_composite_probe && is_string_literal_equality(predicate, source_schema.as_ref())
            {
                -1
            } else if contains_cascade_predicate(predicate) {
                0
            } else if pruning_bounds.iter().any(|bound| bound.eq(predicate)) {
                // Exact membership has already established these bounds.
                // Retain them for metadata pruning, but let selective local
                // predicates reduce the rows revisiting the decoder cache.
                3
            } else if predicate_is_small_integer_set(predicate, source_schema.as_ref()) {
                // A tiny transfer set lowered to native equality/IN is still
                // membership. Preserve its relative position against the
                // generic representation instead of moving it behind one.
                0
            } else {
                // Stable sorting preserves P0 order for ordinary predicates.
                // Broad numeric ranges can be less selective than strings.
                2
            }
        });
        let predicate = conjunction(conjuncts);
        let reordered = parquet_source
            .with_predicate(predicate)
            .with_pushdown_filters(true)
            .with_reorder_filters(false);
        let config = FileScanConfigBuilder::from(base.clone())
            .with_source(Arc::new(reordered))
            .build();
        return Ok(DataSourceExec::from_data_source(config));
    }

    let children = plan.children();
    if children.is_empty() {
        return Ok(plan);
    }
    let children = children
        .into_iter()
        .map(|child| prioritize_parquet_membership(Arc::clone(child)))
        .collect::<Result<Vec<_>>>()?;
    replace_children_if_necessary(plan, children)
}

fn is_string_literal_equality(expr: &Arc<dyn PhysicalExpr>, schema: &Schema) -> bool {
    let Some(binary) = expr.downcast_ref::<BinaryExpr>() else {
        return false;
    };
    if *binary.op() != Operator::Eq {
        return false;
    }
    let column = if binary.right().downcast_ref::<Literal>().is_some() {
        binary.left()
    } else if binary.left().downcast_ref::<Literal>().is_some() {
        binary.right()
    } else {
        return false;
    };
    column
        .downcast_ref::<Column>()
        .and_then(|col| schema.fields().get(col.index()))
        .is_some_and(|field| {
            matches!(
                field.data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            )
        })
}

fn contains_cascade_predicate(predicate: &Arc<dyn PhysicalExpr>) -> bool {
    predicate.downcast_ref::<CascadePredicate>().is_some()
        || predicate
            .children()
            .iter()
            .any(|child| contains_cascade_predicate(child))
}

/// Derive redundant Parquet pruning bounds from exact integer membership.
/// These bounds may discard storage regions, but membership remains the
/// semantic predicate that decides which rows survive transfer.
fn integer_pruning_predicates(
    predicates: &[Arc<dyn PhysicalExpr>],
    schema: &Schema,
) -> Result<Vec<Arc<dyn PhysicalExpr>>> {
    let mut bounds = vec![];
    for predicate in predicates {
        let Some(cascade) = predicate.downcast_ref::<CascadePredicate>() else {
            continue;
        };
        for &(index, value) in &cascade.filter.component_constants {
            if let Some(key) = cascade.keys.get(index)
                && let Some(value) = integer_scalar(value, &key.data_type(schema)?)
            {
                bounds.push(Arc::new(BinaryExpr::new(
                    Arc::clone(key),
                    Operator::Eq,
                    Arc::new(Literal::new(value)),
                )) as Arc<dyn PhysicalExpr>);
            }
        }
        let [key] = cascade.keys.as_slice() else {
            continue;
        };
        let Some((minimum, maximum)) = cascade.filter.integer_bounds() else {
            continue;
        };
        let data_type = key.data_type(schema)?;
        let Some(minimum) = integer_scalar(minimum, &data_type) else {
            continue;
        };
        let Some(maximum) = integer_scalar(maximum, &data_type) else {
            continue;
        };
        if minimum == maximum {
            bounds.push(Arc::new(BinaryExpr::new(
                Arc::clone(key),
                Operator::Eq,
                Arc::new(Literal::new(minimum)),
            )) as Arc<dyn PhysicalExpr>);
        } else {
            bounds.push(Arc::new(BinaryExpr::new(
                Arc::clone(key),
                Operator::GtEq,
                Arc::new(Literal::new(minimum)),
            )) as Arc<dyn PhysicalExpr>);
            bounds.push(Arc::new(BinaryExpr::new(
                Arc::clone(key),
                Operator::LtEq,
                Arc::new(Literal::new(maximum)),
            )) as Arc<dyn PhysicalExpr>);
        }
    }
    Ok(bounds)
}

fn integer_scalar(value: i128, data_type: &DataType) -> Option<ScalarValue> {
    match data_type {
        DataType::Int8 => i8::try_from(value)
            .ok()
            .map(|value| ScalarValue::Int8(Some(value))),
        DataType::Int16 => i16::try_from(value)
            .ok()
            .map(|value| ScalarValue::Int16(Some(value))),
        DataType::Int32 => i32::try_from(value)
            .ok()
            .map(|value| ScalarValue::Int32(Some(value))),
        DataType::Int64 => i64::try_from(value)
            .ok()
            .map(|value| ScalarValue::Int64(Some(value))),
        DataType::UInt8 => u8::try_from(value)
            .ok()
            .map(|value| ScalarValue::UInt8(Some(value))),
        DataType::UInt16 => u16::try_from(value)
            .ok()
            .map(|value| ScalarValue::UInt16(Some(value))),
        DataType::UInt32 => u32::try_from(value)
            .ok()
            .map(|value| ScalarValue::UInt32(Some(value))),
        DataType::UInt64 => u64::try_from(value)
            .ok()
            .map(|value| ScalarValue::UInt64(Some(value))),
        _ => None,
    }
}

/// Native equality/IN replaces CascadePredicate for tiny domains. Keep its
/// storage hints when membership is protected by the post-scan boundary too.
/// This is deliberately separate from the redundant-bound detector used to
/// order reader predicates: native membership itself must not be sorted last.
fn post_scan_pruning_predicates(
    predicates: &[Arc<dyn PhysicalExpr>],
    schema: &Schema,
) -> Result<Vec<Arc<dyn PhysicalExpr>>> {
    let mut bounds = integer_pruning_predicates(predicates, schema)?;
    for predicate in predicates {
        if !predicate_is_small_integer_set(predicate, schema) {
            continue;
        }
        if predicate.downcast_ref::<BinaryExpr>().is_some() {
            bounds.push(Arc::clone(predicate));
            continue;
        }
        let Some(list) =
            predicate.downcast_ref::<datafusion::physical_expr::expressions::InListExpr>()
        else {
            continue;
        };
        let values: Vec<_> = list
            .list()
            .iter()
            .filter_map(|value| value.downcast_ref::<Literal>())
            .map(Literal::value)
            .filter(|value| !value.is_null())
            .collect();
        let Some(&first) = values.first() else {
            continue;
        };
        let minimum = values
            .iter()
            .copied()
            .fold(first, |a, b| if b < a { b } else { a });
        let maximum = values
            .iter()
            .copied()
            .fold(first, |a, b| if b > a { b } else { a });
        for (operator, value) in [(Operator::GtEq, minimum), (Operator::LtEq, maximum)] {
            bounds.push(Arc::new(BinaryExpr::new(
                Arc::clone(list.expr()),
                operator,
                Arc::new(Literal::new(value.clone())),
            )));
        }
    }
    Ok(bounds)
}

/// Push predicates supplied by Bloom through an already optimized P0 plan
/// without re-pushing predicates owned by existing operators.
fn push_incremental_filters(
    node: &Arc<dyn ExecutionPlan>,
    parent_predicates: Vec<Arc<dyn PhysicalExpr>>,
    config: &ConfigOptions,
) -> Result<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
    // This is the only storage boundary at which placement is decided. Reader
    // mode lets DataFusion turn these nodes into a Parquet RowFilter; PostScan
    // mode protects them with BloomScanBoundaryExec and evaluates them over
    // decoded Arrow batches. Existing P0 predicates remain untouched in both
    // modes. Predicates can still be routed through projections and grouping
    // aggregates before reaching this boundary.
    if node.downcast_ref::<DataSourceExec>().is_some() && !parent_predicates.is_empty() {
        if config.execution.parquet.pushdown_filters {
            // Put Bloom's predicates immediately above the source, below P0's
            // local FilterExec nodes. DataFusion preserves this conjunction
            // order when building a Parquet RowFilter, so cheap membership is
            // evaluated before filter-only string columns are decoded.
            // Exact integer bounds are a separate storage hint: membership is
            // the semantic row filter, while equality can prune Parquet pages
            // and row groups before either predicate is evaluated.
            let pruning_predicates =
                integer_pruning_predicates(&parent_predicates, node.schema().as_ref())?;
            let bounded = sequential_filter_plan(Arc::clone(node), pruning_predicates)?;
            let filter = sequential_filter_plan(bounded, parent_predicates.iter().cloned())?;
            return Ok(FilterPushdownPropagation {
                filters: vec![PushedDown::Yes; parent_predicates.len()],
                updated_node: Some(filter),
            });
        }
        let pruning_predicates =
            post_scan_pruning_predicates(&parent_predicates, node.schema().as_ref())?;
        let bounded = sequential_filter_plan(Arc::clone(node), pruning_predicates)?;
        let input = Arc::new(BloomScanBoundaryExec::new(bounded)) as Arc<dyn ExecutionPlan>;
        let filter = sequential_filter_plan(input, parent_predicates.iter().cloned())?;
        return Ok(FilterPushdownPropagation {
            filters: vec![PushedDown::Yes; parent_predicates.len()],
            updated_node: Some(filter),
        });
    }

    let children = node.children();
    let description = node.gather_filters_for_pushdown(
        FilterPushdownPhase::Pre,
        parent_predicates.clone(),
        config,
    )?;
    let routed_parent_filters = description.parent_filters();
    let existing_self_filters = description.self_filters();
    if routed_parent_filters.len() != children.len()
        || existing_self_filters.len() != children.len()
    {
        return internal_err!(
            "incremental Bloom filter pushdown received an invalid description from {}",
            node.name()
        );
    }

    let mut parent_results = vec![vec![PushedDown::No; children.len()]; parent_predicates.len()];
    let mut self_results = Vec::with_capacity(children.len());
    let mut new_children = Vec::with_capacity(children.len());

    for (child_index, child) in children.iter().enumerate() {
        let routed = &routed_parent_filters[child_index];
        if routed.len() != parent_predicates.len() {
            return internal_err!(
                "incremental Bloom filter pushdown received {} parent filters from {}, expected {}",
                routed.len(),
                node.name(),
                parent_predicates.len()
            );
        }

        let mut child_predicates = Vec::new();
        let mut parent_indices = Vec::new();
        for (parent_index, predicate) in routed.iter().enumerate() {
            if matches!(predicate.discriminant, PushedDown::Yes) {
                parent_indices.push(parent_index);
                child_predicates.push(Arc::clone(&predicate.predicate));
            }
        }

        let child_result = push_incremental_filters(child, child_predicates, config)?;
        if child_result.filters.len() != parent_indices.len() {
            return internal_err!(
                "incremental Bloom filter pushdown received {} child results from {}, expected {}",
                child_result.filters.len(),
                child.name(),
                parent_indices.len()
            );
        }
        for (parent_index, result) in parent_indices.into_iter().zip(child_result.filters) {
            parent_results[parent_index][child_index] = result;
        }
        new_children.push(
            child_result
                .updated_node
                .unwrap_or_else(|| Arc::clone(child)),
        );

        // Existing FilterExec/dynamic filters belong to P0. Reporting them as
        // unsupported keeps their current nodes intact while the parent Bloom
        // predicates continue independently.
        self_results.push(
            existing_self_filters[child_index]
                .iter()
                .cloned()
                .map(|predicate| PushedDown::No.wrap_expression(predicate))
                .collect(),
        );
    }

    let updated_node = replace_children_if_necessary(Arc::clone(node), new_children)?;
    let mut result = updated_node.handle_child_pushdown_result(
        FilterPushdownPhase::Pre,
        ChildPushdownResult {
            parent_filters: parent_predicates
                .into_iter()
                .enumerate()
                .map(|(index, filter)| ChildFilterPushdownResult {
                    filter,
                    child_results: parent_results[index].clone(),
                })
                .collect(),
            self_filters: self_results,
        },
        config,
    )?;
    if result.updated_node.is_none() && !Arc::ptr_eq(&updated_node, node) {
        result.updated_node = Some(updated_node);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::datatypes::Field;
    use datafusion::execution::object_store::ObjectStoreUrl;

    #[test]
    fn implied_pruning_bounds_follow_selective_local_filters() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("payload", DataType::Utf8, false),
        ]));
        let mut filter = TransferBloomFilter::dense_integer(10, 100, 128).unwrap();
        for value in (10..=100).step_by(10) {
            filter.insert_integer(value);
        }
        let membership: Arc<dyn PhysicalExpr> = Arc::new(CascadePredicate {
            keys: vec![Arc::new(Column::new("id", 0))],
            filter: Arc::new(filter),
        });
        let bounds = integer_pruning_predicates(&[Arc::clone(&membership)], schema.as_ref())?;
        let local: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("payload", 1)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Utf8(Some("keep".into())))),
        ));
        let range: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::Gt,
            Arc::new(Literal::new(ScalarValue::Int64(Some(20)))),
        ));
        let small: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Int64(Some(30)))),
        ));
        let predicate = conjunction([
            Arc::clone(&bounds[0]),
            Arc::clone(&local),
            Arc::clone(&range),
            Arc::clone(&bounds[1]),
            Arc::clone(&small),
            Arc::clone(&membership),
        ]);
        let source = ParquetSource::new(schema).with_predicate(predicate);
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .build();
        let ordered = prioritize_parquet_membership(DataSourceExec::from_data_source(config))?;
        let source = ordered.downcast_ref::<DataSourceExec>().unwrap();
        let config = source
            .data_source()
            .downcast_ref::<FileScanConfig>()
            .unwrap();
        let parquet = config
            .file_source()
            .downcast_ref::<ParquetSource>()
            .unwrap();
        let predicate = parquet.filter().unwrap();
        let conjuncts = split_conjunction(&predicate);
        assert_eq!(conjuncts.len(), 6);
        assert!(conjuncts[0].eq(&small));
        assert!(conjuncts[1].eq(&membership));
        assert!(conjuncts[2].eq(&local));
        assert!(conjuncts[3].eq(&range));
        assert!(conjuncts[4].eq(&bounds[0]));
        assert!(conjuncts[5].eq(&bounds[1]));
        Ok(())
    }

    #[test]
    fn parquet_filter_order_uses_unprojected_column_types() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("payload", DataType::Utf8, false),
            Field::new("flag", DataType::Int64, false),
        ]));
        let string: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("payload", 1)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Utf8(Some("keep".into())))),
        ));
        let numeric: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("flag", 2)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
        ));
        let source = ParquetSource::new(schema)
            .with_predicate(conjunction([Arc::clone(&string), Arc::clone(&numeric)]));
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), Arc::new(source))
                .with_projection_indices(Some(vec![0]))?
                .build();
        let ordered = prioritize_parquet_membership(DataSourceExec::from_data_source(config))?;
        assert_eq!(ordered.schema().fields().len(), 1);
        let source = ordered.downcast_ref::<DataSourceExec>().unwrap();
        let config = source
            .data_source()
            .downcast_ref::<FileScanConfig>()
            .unwrap();
        let parquet = config
            .file_source()
            .downcast_ref::<ParquetSource>()
            .unwrap();
        let predicate = parquet.filter().unwrap();
        let conjuncts = split_conjunction(&predicate);
        assert!(conjuncts[0].eq(&numeric));
        assert!(conjuncts[1].eq(&string));
        Ok(())
    }

    #[test]
    fn native_small_set_predicates_preserve_null_and_sparse_membership() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let input = Int64Array::from(vec![
            None,
            Some(-100),
            Some(-1),
            Some(0),
            Some(7),
            Some(100),
            Some(101),
        ]);
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(input)])?;
        for keys in [
            vec![],
            vec![7],
            vec![-100, 7, 100],
            (0..9).collect(),
            (0..20).collect(),
            (0..21).collect(),
        ] {
            let mut filter = TransferBloomFilter::dense_integer(-100, 100, 256).unwrap();
            for &key in &keys {
                filter.insert_integer(key);
            }
            let cascade = CascadeFilter {
                keys: vec![Arc::new(Column::new("id", 0))],
                filter: Arc::new(filter),
                lineage: crate::lineage::LineageState::new(vec![BTreeSet::from([0])])
                    .snapshot(0, &[0])
                    .unwrap(),
            };
            let expected_mask = evaluate_membership(
                &batch,
                &cascade.keys,
                &cascade.filter,
                &RandomState::with_seed(HASH_SEED),
            )?;
            let native = cascade_predicates(&[cascade], schema.as_ref())?.remove(0);
            let actual_mask = native.evaluate(&batch)?.into_array(batch.num_rows())?;
            let actual_mask = actual_mask.as_any().downcast_ref::<BooleanArray>().unwrap();
            // Native comparisons may produce NULL rather than false; both
            // must retain precisely the same rows at the filtering boundary.
            assert_eq!(
                filter_record_batch(&batch, actual_mask)?,
                filter_record_batch(&batch, &expected_mask)?
            );
        }
        Ok(())
    }

    #[test]
    fn post_scan_native_membership_keeps_conservative_storage_bounds() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![
                None,
                Some(-101),
                Some(-100),
                Some(0),
                Some(7),
                Some(100),
                Some(101),
            ]))],
        )?;
        for keys in [vec![7], vec![100, -100, 7]] {
            let mut filter = TransferBloomFilter::dense_integer(-100, 100, 256).unwrap();
            for &key in &keys {
                filter.insert_integer(key);
            }
            let cascade = CascadeFilter {
                keys: vec![Arc::new(Column::new("id", 0))],
                filter: Arc::new(filter),
                lineage: crate::lineage::LineageState::new(vec![BTreeSet::from([0])])
                    .snapshot(0, &[0])
                    .unwrap(),
            };
            let membership = cascade_predicates(&[cascade], schema.as_ref())?;
            // The reader's ordering detector must not classify native IN as
            // a redundant bound and move it after expensive local filters.
            assert!(integer_pruning_predicates(&membership, schema.as_ref())?.is_empty());
            let bounds = post_scan_pruning_predicates(&membership, schema.as_ref())?;
            assert_eq!(bounds.len(), if keys.len() == 1 { 1 } else { 2 });
            let bound_mask = conjunction(bounds)
                .evaluate(&batch)?
                .into_array(batch.num_rows())?;
            let bounded = filter_record_batch(
                &batch,
                bound_mask.as_any().downcast_ref::<BooleanArray>().unwrap(),
            )?;
            let predicate = &membership[0];
            let direct_mask = predicate.evaluate(&batch)?.into_array(batch.num_rows())?;
            let bounded_mask = predicate
                .evaluate(&bounded)?
                .into_array(bounded.num_rows())?;
            assert_eq!(
                filter_record_batch(
                    &batch,
                    direct_mask.as_any().downcast_ref::<BooleanArray>().unwrap()
                )?,
                filter_record_batch(
                    &bounded,
                    bounded_mask
                        .as_any()
                        .downcast_ref::<BooleanArray>()
                        .unwrap()
                )?,
            );
            assert_eq!(bounded.num_rows(), if keys.len() == 1 { 1 } else { 4 });
        }
        Ok(())
    }
}
