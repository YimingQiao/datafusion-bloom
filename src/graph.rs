use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use datafusion::common::{NullEquality, Result};
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::physical_plan::{FileScanConfig, FileSource, ParquetSource};
use datafusion::datasource::source::DataSourceExec;
use datafusion::logical_expr::JoinType;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::execution_plan::Boundedness;
use datafusion::physical_plan::joins::HashJoinExec;
use datafusion::physical_plan::projection::ProjectionExec;

use petgraph::unionfind::UnionFind;

use crate::collection::BloomCollectionSource;
use crate::config::BloomConfig;

pub(crate) type TableId = usize;

#[derive(Debug, Clone)]
pub(crate) struct BloomTable {
    pub(crate) path: Vec<usize>,
    pub(crate) plan: Arc<dyn ExecutionPlan>,
    pub(crate) repeatable: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct BloomEdge {
    pub(crate) left: TableId,
    pub(crate) right: TableId,
    pub(crate) left_keys: Vec<Arc<dyn PhysicalExpr>>,
    pub(crate) right_keys: Vec<Arc<dyn PhysicalExpr>>,
}

#[derive(Debug)]
pub(crate) struct BloomGraph {
    pub(crate) tables: Vec<BloomTable>,
    pub(crate) edges: Vec<BloomEdge>,
}

impl BloomGraph {
    /// Extract Bloom's transfer topology from the optimized physical plan.
    ///
    /// Bloom treats each maximal join-free subtree as one table operator and
    /// connects those operators through traceable inner equi-joins. If no such
    /// connection exists, there is no useful transfer phase to schedule.
    pub(crate) fn build(
        plan: &Arc<dyn ExecutionPlan>,
        config: &BloomConfig,
    ) -> Result<Option<Self>> {
        if !contains_hash_join(plan) {
            return Ok(None);
        }

        let mut builder = GraphBuilder::new(config);
        let mut path = vec![];
        builder.analyze(plan, &mut path)?;
        if builder.edges.is_empty() {
            return Ok(None);
        }

        let edges = builder.completed_edges();
        Ok(Some(Self {
            tables: builder.tables,
            edges,
        }))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Origin {
    table: TableId,
    column: usize,
}

struct GraphBuilder<'a> {
    config: &'a BloomConfig,
    tables: Vec<BloomTable>,
    table_by_path: HashMap<Vec<usize>, TableId>,
    edges: Vec<Vec<(Origin, Origin)>>,
}

impl<'a> GraphBuilder<'a> {
    fn new(config: &'a BloomConfig) -> Self {
        Self {
            config,
            tables: vec![],
            table_by_path: HashMap::new(),
            edges: vec![],
        }
    }

    /// Discover table operators and join relationships while carrying column
    /// lineage toward parent joins.
    ///
    /// A table operator is a unit of transfer, not necessarily a base scan: it
    /// may include local filtering, projection, or aggregation as long as it
    /// contains no join. Lineage crosses only operators that preserve column
    /// identity. Operators such as aggregation remain in the formal plan and
    /// form a conservative boundary when they sit above a join; joins below
    /// the boundary are still discovered, but transfer is not inferred across
    /// it.
    fn analyze(
        &mut self,
        plan: &Arc<dyn ExecutionPlan>,
        path: &mut Vec<usize>,
    ) -> Result<Vec<Option<Origin>>> {
        // A maximal join-free subtree is one independently materializable
        // table operator in Bloom's transfer phase.
        if !contains_any_join(plan) {
            return Ok(self.register_table(plan, path));
        }

        // A supported join connects table operators through their key lineage.
        if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
            return self.analyze_hash_join(join, path);
        }

        // Renaming or selecting a column preserves its identity; computing a
        // new value does not.
        if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
            path.push(0);
            let input_lineage = self.analyze(projection.input(), path)?;
            path.pop();

            return Ok(projection
                .expr()
                .iter()
                .map(|projection_expr| {
                    projection_expr
                        .expr
                        .downcast_ref::<Column>()
                        .and_then(|column| input_lineage.get(column.index()).copied().flatten())
                })
                .collect());
        }

        let children = plan.children();
        // Physical wrappers that leave column identity unchanged are
        // transparent to transfer analysis.
        // A transfer below a limit or bounded sort could change the surviving rows.
        if children.len() == 1 && plan.fetch().is_none() && is_identity_wrapper(plan.name()) {
            path.push(0);
            let lineage = self.analyze(children[0], path)?;
            path.pop();
            if lineage.len() == plan.schema().fields().len() {
                return Ok(lineage);
            }
        } else {
            // A semantic boundary blocks outward lineage, not discovery of
            // transfer opportunities inside the boundary.
            for (index, child) in children.into_iter().enumerate() {
                path.push(index);
                self.analyze(child, path)?;
                path.pop();
            }
        }

        // Unknown lineage is safer than propagating through an operator whose
        // output no longer denotes the same input values.
        Ok(vec![None; plan.schema().fields().len()])
    }

    /// Connect the table operators participating in an inner hash join.
    ///
    /// All equality keys between the same pair remain one composite edge; they
    /// must travel together to preserve tuple membership. Outer joins and keys
    /// without trustworthy lineage remain native and contribute no edge.
    fn analyze_hash_join(
        &mut self,
        join: &HashJoinExec,
        path: &mut Vec<usize>,
    ) -> Result<Vec<Option<Origin>>> {
        path.push(0);
        let left_lineage = self.analyze(join.left(), path)?;
        path.pop();

        path.push(1);
        let right_lineage = self.analyze(join.right(), path)?;
        path.pop();

        // Membership filters discard NULLs. A null-safe equality can match
        // two NULL keys, so keep this join outside the transfer graph.
        if !matches!(
            join.join_type(),
            JoinType::Inner | JoinType::LeftSemi | JoinType::RightSemi
        ) || join.null_equality() != NullEquality::NullEqualsNothing
        {
            return Ok(vec![None; join.schema().fields().len()]);
        }

        // A physical join may contain key pairs from different originating
        // table pairs. Group pairs so composite keys remain composite.
        let mut grouped = BTreeMap::<_, Vec<_>>::new();
        for (left_expr, right_expr) in join.on() {
            let Some(left) = resolve_column(left_expr, &left_lineage) else {
                continue;
            };
            let Some(right) = resolve_column(right_expr, &right_lineage) else {
                continue;
            };
            if left.table != right.table {
                grouped
                    .entry((left.table, right.table))
                    .or_default()
                    .push((left, right));
            }
        }
        self.edges.extend(grouped.into_values());

        let mut output_lineage = match join.join_type() {
            JoinType::LeftSemi => left_lineage,
            JoinType::RightSemi => right_lineage,
            JoinType::Inner => {
                let mut columns = left_lineage;
                columns.extend(right_lineage);
                columns
            }
            _ => unreachable!("only equality-matched joins are admitted above"),
        };
        if let Some(projection) = join.projection.as_deref() {
            output_lineage = projection
                .iter()
                .map(|&index| output_lineage.get(index).copied().flatten())
                .collect();
        }
        if output_lineage.len() != join.schema().fields().len() {
            output_lineage.resize(join.schema().fields().len(), None);
        }
        Ok(output_lineage)
    }

    /// Recover shared keys implied by equalities on other edges, e.g. the
    /// site component of a user key when both endpoints join the site table.
    fn completed_edges(&self) -> Vec<BloomEdge> {
        let mut offsets = Vec::with_capacity(self.tables.len());
        let mut width = 0;
        for table in &self.tables {
            offsets.push(width);
            width += table.plan.schema().fields().len();
        }
        let index = |o: Origin| offsets[o.table] + o.column;
        let mut classes = UnionFind::new(width);
        for &(a, b) in self.edges.iter().flatten() {
            classes.union(index(a), index(b));
        }

        // One representative per table and equality class suffices for an
        // inferred key. Preserve all explicit predicates, including aliases.
        let mut by_table = vec![BTreeMap::new(); self.tables.len()];
        for &(a, b) in self.edges.iter().flatten() {
            let class = classes.find(index(a));
            for origin in [a, b] {
                by_table[origin.table].entry(class).or_insert(origin);
            }
        }
        let column = |o: Origin| -> Arc<dyn PhysicalExpr> {
            Arc::new(Column::new(
                self.tables[o.table].plan.schema().field(o.column).name(),
                o.column,
            ))
        };
        self.edges
            .iter()
            .map(|pairs| {
                let (a, b) = pairs[0];
                let inferred = by_table[a.table].iter().filter_map(|(class, left)| {
                    let right = by_table[b.table].get(class)?;
                    if pairs
                        .iter()
                        .any(|(key, _)| classes.find(index(*key)) == *class)
                    {
                        return None;
                    }
                    Some((*left, *right))
                });
                let (left_keys, right_keys) = pairs
                    .iter()
                    .copied()
                    .chain(inferred)
                    .map(|(l, r)| (column(l), column(r)))
                    .unzip();
                BloomEdge {
                    left: a.table,
                    right: b.table,
                    left_keys,
                    right_keys,
                }
            })
            .collect()
    }

    /// Admit one join-free subtree as a table operator.
    ///
    /// Transfer requires a finite input and, under the conservative default,
    /// a repeatable source. The operator retains its identity in the formal
    /// plan so its execution can later be replaced by the selected handoff.
    fn register_table(
        &mut self,
        plan: &Arc<dyn ExecutionPlan>,
        path: &[usize],
    ) -> Vec<Option<Origin>> {
        if plan.properties().boundedness != Boundedness::Bounded {
            return vec![None; plan.schema().fields().len()];
        }
        if self.config.memory_sources_only && !is_repeatable_memory_subtree(plan) {
            return vec![None; plan.schema().fields().len()];
        }

        let id = if let Some(id) = self.table_by_path.get(path) {
            *id
        } else {
            let id = self.tables.len();
            self.tables.push(BloomTable {
                path: path.to_vec(),
                plan: Arc::clone(plan),
                repeatable: is_repeatable_memory_subtree(plan),
            });
            self.table_by_path.insert(path.to_vec(), id);
            id
        };

        (0..plan.schema().fields().len())
            .map(|column| Some(Origin { table: id, column }))
            .collect()
    }
}

/// Accept a join key only when it still denotes one table-operator column.
/// Computed keys require expression lineage that Bloom does not currently
/// claim to understand.
fn resolve_column(expr: &Arc<dyn PhysicalExpr>, lineage: &[Option<Origin>]) -> Option<Origin> {
    let column = expr.downcast_ref::<Column>()?;
    lineage.get(column.index()).copied().flatten()
}

/// Test whether the plan contains the join implementation from which Bloom can
/// extract transfer edges.
pub(crate) fn contains_hash_join(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.downcast_ref::<HashJoinExec>().is_some()
        || plan.children().into_iter().any(contains_hash_join)
}

/// A single hash join with its own filter installed in the probe scan can
/// perform the build-to-probe reduction during native execution.
pub(crate) fn native_single_join(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        if join.join_type() != &JoinType::Inner
            || join.filter().is_some()
            || single_scan(join.left()).is_none()
        {
            return false;
        }
        let predicate = single_scan(join.right())
            .and_then(|scan| scan.data_source().downcast_ref::<FileScanConfig>())
            .and_then(|scan| scan.file_source().downcast_ref::<ParquetSource>())
            .and_then(FileSource::filter);
        return predicate.is_some_and(|probe| {
            join.dynamic_expressions_produced()
                .iter()
                .filter_map(|expr| expr.expression_id())
                .any(|id| contains_expression_id(&probe, id))
        });
    }
    matches!(plan.children().as_slice(), [child] if native_single_join(child))
}

fn contains_expression_id(expr: &Arc<dyn PhysicalExpr>, id: u64) -> bool {
    expr.expression_id() == Some(id)
        || expr
            .children()
            .iter()
            .any(|child| contains_expression_id(child, id))
}

fn single_scan(plan: &Arc<dyn ExecutionPlan>) -> Option<&DataSourceExec> {
    if let Some(scan) = plan.downcast_ref::<DataSourceExec>() {
        return Some(scan);
    }
    match plan.children().as_slice() {
        [child]
            if plan.fetch().is_none()
                && (is_identity_wrapper(plan.name())
                    || plan.downcast_ref::<ProjectionExec>().is_some()) =>
        {
            single_scan(child)
        }
        _ => None,
    }
}

/// Test whether a subtree crosses a join boundary. A subtree that does not is
/// one atomic table operator, regardless of its internal local operations.
fn contains_any_join(plan: &Arc<dyn ExecutionPlan>) -> bool {
    plan.name().contains("JoinExec") || plan.children().into_iter().any(contains_any_join)
}

/// Identify physical wrappers that may change rows or ordering but not column
/// identity.
pub(crate) fn is_identity_wrapper(name: &str) -> bool {
    matches!(
        name,
        "BufferExec"
            | "CoalesceBatchesExec"
            | "CoalescePartitionsExec"
            | "CooperativeExec"
            | "FilterExec"
            | "OutputRequirementExec"
            | "RepartitionExec"
            | "SortExec"
            | "SortPreservingMergeExec"
    )
}

/// Establish the conservative repeatability guarantee used by default.
///
/// A tree composed only of immutable in-memory leaves can be sampled and later
/// executed again without observing a different relation. Other bounded
/// sources require the caller's explicit repeatability promise.
fn is_repeatable_memory_subtree(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if let Some(source) = plan.downcast_ref::<DataSourceExec>() {
        return source
            .data_source()
            .downcast_ref::<MemorySourceConfig>()
            .is_some()
            || source
                .data_source()
                .downcast_ref::<BloomCollectionSource>()
                .is_some();
    }

    let children = plan.children();
    if children.is_empty() {
        return plan.name() == "EmptyExec";
    }
    children.into_iter().all(is_repeatable_memory_subtree)
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::physical_plan::empty::EmptyExec;

    #[test]
    fn shared_site_completes_the_existing_user_key() {
        let config = BloomConfig::default();
        let mut graph = GraphBuilder::new(&config);
        for (id, names) in [["site", "unused"], ["site", "user"], ["owner", "site"]]
            .into_iter()
            .enumerate()
        {
            let schema = Schema::new(
                names
                    .map(|name| Field::new(name, DataType::Int32, false))
                    .to_vec(),
            );
            let plan: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::new(schema)));
            graph.tables.push(BloomTable {
                path: vec![id],
                plan,
                repeatable: true,
            });
        }
        let col = |table, column| Origin { table, column };
        graph.edges = vec![
            vec![(col(0, 0), col(1, 0))],
            vec![(col(0, 0), col(2, 1))],
            vec![(col(1, 1), col(2, 0))],
        ];
        let edges = graph.completed_edges();
        assert_eq!(edges.len(), 3);
        let keys: Vec<_> = edges[2]
            .left_keys
            .iter()
            .zip(&edges[2].right_keys)
            .map(|(l, r)| {
                (
                    l.downcast_ref::<Column>().unwrap().index(),
                    r.downcast_ref::<Column>().unwrap().index(),
                )
            })
            .collect();
        assert_eq!(keys, [(1, 0), (0, 1)]);
    }
}
