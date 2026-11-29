//! Structural SafeSubjoin checks for a maximal inner-equijoin scope.

use datafusion::common::{NullEquality, exec_err};
use datafusion::logical_expr::JoinType;
use datafusion::physical_expr::{PhysicalExpr, expressions::Column};
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::statistics::{StatisticsArgs, StatisticsContext};

use super::{Arc, ExecutionPlan, Result};

type Plan = Arc<dyn ExecutionPlan>;
type Tables = u64;

struct ComponentSet(Vec<usize>);

impl ComponentSet {
    fn new(size: usize) -> Self {
        Self((0..size).collect())
    }

    fn root(&mut self, item: usize) -> usize {
        let parent = self.0[item];
        if parent == item {
            return item;
        }
        let root = self.root(parent);
        self.0[item] = root;
        root
    }

    fn join(&mut self, a: usize, b: usize) -> bool {
        let (a, b) = (self.root(a), self.root(b));
        self.0[b] = a;
        a != b
    }
}

struct Output {
    tables: Tables,
    columns: Vec<usize>,
}

#[derive(Default)]
struct Inputs {
    leaves: Vec<Plan>,
    // A slot identifies an original input column, even when two columns have the same name.
    slot_tables: Vec<usize>,
    equalities: Vec<(usize, usize)>,
    joins: Vec<(Tables, Tables, std::ops::Range<usize>)>,
    null_equality: Option<NullEquality>,
}

fn exchange_input(mut plan: &Plan) -> &Plan {
    while plan.fetch().is_none() {
        if let Some(exchange) = plan.downcast_ref::<RepartitionExec>() {
            plan = exchange.input();
        } else if let Some(exchange) = plan.downcast_ref::<CoalescePartitionsExec>() {
            plan = exchange.input();
        } else {
            break;
        }
    }
    plan
}

fn eligible(plan: &Plan) -> Option<&HashJoinExec> {
    plan.downcast_ref::<HashJoinExec>().filter(|join| {
        join.join_type() == &JoinType::Inner
            && join.fetch().is_none()
            && join.filter().is_none()
            && !join.null_aware
            && !join.on().is_empty()
            && join.on().iter().all(|(a, b)| {
                a.downcast_ref::<Column>().is_some() && b.downcast_ref::<Column>().is_some()
            })
    })
}

/// Skip the scope analysis for isolated binary joins.
pub(super) fn has_join_chain(plan: &Plan) -> bool {
    eligible(plan).is_some_and(|join| {
        eligible(exchange_input(join.left())).is_some()
            || eligible(exchange_input(join.right())).is_some()
    })
}

impl Inputs {
    fn extract(&mut self, plan: &Plan) -> Option<Output> {
        let node = exchange_input(plan);
        if let Some(join) = eligible(node) {
            if self
                .null_equality
                .replace(join.null_equality())
                .is_some_and(|mode| mode != join.null_equality())
            {
                return None;
            }
            let left = self.extract(join.left())?;
            let right = self.extract(join.right())?;
            let first_key = self.equalities.len();
            for (a, b) in join.on() {
                let a = a.downcast_ref::<Column>()?.index();
                let b = b.downcast_ref::<Column>()?.index();
                self.equalities
                    .push((*left.columns.get(a)?, *right.columns.get(b)?));
            }
            self.joins
                .push((left.tables, right.tables, first_key..self.equalities.len()));
            let mut columns = left.columns;
            columns.extend(right.columns);
            if let Some(projection) = &join.projection {
                columns = projection
                    .iter()
                    .map(|i| columns.get(*i).copied())
                    .collect::<Option<_>>()?;
            }
            return Some(Output {
                tables: left.tables | right.tables,
                columns,
            });
        }
        let table = self.leaves.len();
        if table == Tables::BITS as usize {
            return None;
        }
        self.leaves.push(Arc::clone(node));
        let end = self.slot_tables.len() + node.schema().fields().len();
        let columns = (self.slot_tables.len()..end).collect();
        self.slot_tables.resize(end, table);
        Some(Output {
            tables: 1 << table,
            columns,
        })
    }
}

#[derive(Clone, Copy)]
struct Edge {
    a: usize,
    b: usize,
    weight: usize,
    tables: Tables,
}

struct Safety {
    classes: Vec<Tables>,
    slot_class: Vec<Option<usize>>,
    edges: Vec<Edge>,
    num_tables: usize,
    join_tree_weight: usize,
    join_tree: Vec<Edge>,
}

impl Safety {
    fn new(inputs: &Inputs) -> Option<Self> {
        let mut equalities = ComponentSet::new(inputs.slot_tables.len());
        for &(a, b) in &inputs.equalities {
            equalities.join(a, b);
        }
        let mut by_root = vec![0; inputs.slot_tables.len()];
        for (slot, table) in inputs.slot_tables.iter().enumerate() {
            let root = equalities.root(slot);
            let bit = 1 << table;
            // A class must not imply a new within-input predicate.
            if by_root[root] & bit != 0 {
                return None;
            }
            by_root[root] |= bit;
        }
        let mut classes = Vec::new();
        let class_ids: Vec<_> = by_root
            .into_iter()
            .map(|tables: Tables| {
                (tables.count_ones() > 1).then(|| {
                    classes.push(tables);
                    classes.len() - 1
                })
            })
            .collect();
        let slot_class = (0..inputs.slot_tables.len())
            .map(|slot| class_ids[equalities.root(slot)])
            .collect();
        let num_tables = inputs.leaves.len();
        let mut keys_per_table = vec![Vec::new(); num_tables];
        for (index, tables) in classes.iter().enumerate() {
            for table in tables_in(*tables) {
                keys_per_table[table].push(index);
            }
        }
        let mut edges = Vec::new();
        for (a, keys) in keys_per_table.iter().enumerate() {
            for b in a + 1..num_tables {
                let weight = keys.iter().filter(|&&i| classes[i] & (1 << b) != 0).count();
                if weight > 0 {
                    edges.push(Edge {
                        a,
                        b,
                        weight,
                        tables: (1 << a) | (1 << b),
                    });
                }
            }
        }
        edges.sort_unstable_by(|a, b| {
            b.weight
                .cmp(&a.weight)
                .then_with(|| (a.a, a.b).cmp(&(b.a, b.b)))
        });
        let join_tree_weight = classes
            .iter()
            .map(|keys| keys.count_ones() as usize - 1)
            .sum();
        let mut components = ComponentSet::new(num_tables);
        let join_tree: Vec<_> = edges
            .iter()
            .copied()
            .filter(|edge| components.join(edge.a, edge.b))
            .collect();
        if join_tree.len() + 1 != num_tables
            || join_tree.iter().map(|edge| edge.weight).sum::<usize>() != join_tree_weight
        {
            return None;
        }
        Some(Self {
            classes,
            slot_class,
            edges,
            num_tables,
            join_tree_weight,
            join_tree,
        })
    }

    // Kruskal with the subjoin's internal edges first. A join tree of the entire
    // query can contain the subjoin iff this constraint retains maximum weight.
    fn spanning_weight(&self, subjoin: Tables) -> (usize, usize) {
        let mut components = ComponentSet::new(self.num_tables);
        let mut weight = 0;
        let mut joined = 0;
        let mut inside = 0;
        for internal in [true, false] {
            for edge in &self.edges {
                if (edge.tables & subjoin == edge.tables) == internal
                    && components.join(edge.a, edge.b)
                {
                    weight += edge.weight;
                    joined += 1;
                    inside += usize::from(internal);
                    if joined + 1 == self.num_tables {
                        break;
                    }
                }
            }
            if internal && subjoin != 0 && inside + 1 != subjoin.count_ones() as usize {
                return (0, 0);
            }
        }
        (weight, joined)
    }

    fn safe(&self, tables: Tables) -> bool {
        // A connected subset of the existing join tree already has a witness.
        let internal_edges = self
            .join_tree
            .iter()
            .filter(|edge| edge.tables & tables == edge.tables)
            .count();
        if internal_edges + 1 == tables.count_ones() as usize {
            return true;
        }
        let (weight, joined) = self.spanning_weight(tables);
        weight == self.join_tree_weight && joined + 1 == self.num_tables
    }

    fn safe_order(&self, inputs: &Inputs) -> bool {
        inputs
            .joins
            .iter()
            .all(|(left, right, _)| self.safe(left | right))
    }

    fn has_all_join_keys(&self, inputs: &Inputs) -> bool {
        let mut used = vec![0; self.classes.len()];
        for (index, (left, right, keys)) in inputs.joins.iter().enumerate() {
            let marker = index + 1;
            for &(slot, _) in &inputs.equalities[keys.clone()] {
                if let Some(class) = self.slot_class[slot] {
                    used[class] = marker;
                }
            }
            if self.classes.iter().enumerate().any(|(class, &tables)| {
                tables & left != 0 && tables & right != 0 && used[class] != marker
            }) {
                return false;
            }
        }
        true
    }
}

fn tables_in(mut tables: Tables) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if tables == 0 {
            return None;
        }
        let next = tables.trailing_zeros() as usize;
        tables &= tables - 1;
        Some(next)
    })
}

struct Fragment {
    plan: Plan,
    tables: Tables,
    columns: Vec<usize>,
}

struct Build<'a> {
    inputs: &'a Inputs,
    safety: &'a Safety,
    root_output: &'a [usize],
    root_tables: Tables,
    output_requested: Vec<bool>,
    stats: StatisticsContext,
}

impl Build<'_> {
    fn rows(&self, plan: &Plan) -> Result<usize> {
        Ok(self
            .stats
            .compute(plan.as_ref(), &StatisticsArgs::new())?
            .num_rows
            .get_value()
            .copied()
            .unwrap_or(usize::MAX))
    }

    fn join(&self, mut left: Fragment, mut right: Fragment) -> Result<Fragment> {
        let tables = left.tables | right.tables;
        if self.rows(&left.plan)? > self.rows(&right.plan)? {
            std::mem::swap(&mut left, &mut right);
        }
        let key_count = self.safety.classes.len();
        let mut right_keys = vec![None; key_count];
        for (i, &slot) in right.columns.iter().enumerate() {
            if let Some(class) = self.safety.slot_class[slot] {
                right_keys[class].get_or_insert(i);
            }
        }
        let (left_schema, right_schema) = (left.plan.schema(), right.plan.schema());
        let mut keys = Vec::new();
        for (i, &slot) in left.columns.iter().enumerate() {
            if let Some(class) = self.safety.slot_class[slot]
                && let Some(j) = right_keys[class].take()
            {
                keys.push((
                    Arc::new(Column::new(left_schema.field(i).name(), i)) as Arc<dyn PhysicalExpr>,
                    Arc::new(Column::new(right_schema.field(j).name(), j)) as Arc<dyn PhysicalExpr>,
                ));
            }
        }
        if keys.is_empty() {
            return exec_err!("Safe join reconstruction requires a shared key");
        }
        let mut joined = left.columns;
        joined.extend(right.columns);
        let projection = if tables == self.root_tables {
            let mut positions = vec![0; self.inputs.slot_tables.len()];
            for (i, &slot) in joined.iter().enumerate() {
                positions[slot] = i;
            }
            self.root_output
                .iter()
                .map(|&slot| positions[slot])
                .collect::<Vec<_>>()
        } else {
            joined
                .iter()
                .enumerate()
                .filter_map(|(i, &slot)| {
                    (self.output_requested[slot]
                        || self.safety.slot_class[slot]
                            .is_some_and(|class| self.safety.classes[class] & !tables != 0))
                    .then_some(i)
                })
                .collect()
        };
        let columns = projection.iter().map(|&i| joined[i]).collect();
        let plan = Arc::new(HashJoinExec::try_new(
            left.plan,
            right.plan,
            keys,
            None,
            &JoinType::Inner,
            Some(projection),
            PartitionMode::Partitioned,
            self.inputs.null_equality.unwrap(),
            false,
        )?);
        Ok(Fragment {
            plan,
            tables,
            columns,
        })
    }
}

/// Rebuild an unsafe inner-equijoin scope by contracting edges of a legal join tree.
pub(super) fn repair(plan: &Plan) -> Result<Option<Plan>> {
    let mut inputs = Inputs::default();
    let Some(output) = inputs.extract(plan) else {
        return Ok(None);
    };
    let Some(mut safety) = Safety::new(&inputs) else {
        return Ok(None);
    };
    if safety.safe_order(&inputs) && safety.has_all_join_keys(&inputs) {
        return Ok(None);
    }

    let mut offset = 0;
    let mut fragments: Vec<_> = inputs
        .leaves
        .iter()
        .enumerate()
        .map(|(i, leaf)| {
            let start = offset;
            offset += leaf.schema().fields().len();
            Some(Fragment {
                plan: Arc::clone(leaf),
                tables: 1 << i,
                columns: (start..offset).collect(),
            })
        })
        .collect();
    let mut output_requested = vec![false; offset];
    for &slot in &output.columns {
        output_requested[slot] = true;
    }
    let mut tree = std::mem::take(&mut safety.join_tree);
    let build = Build {
        inputs: &inputs,
        safety: &safety,
        root_tables: output.tables,
        root_output: &output.columns,
        output_requested,
        stats: StatisticsContext::new(),
    };
    let rows = inputs
        .leaves
        .iter()
        .map(|leaf| build.rows(leaf))
        .collect::<Result<Vec<_>>>()?;
    // Every contraction combines connected subtrees of this join tree.
    tree.sort_unstable_by_key(|edge| (rows[edge.a].max(rows[edge.b]), edge.a, edge.b));
    let mut components = ComponentSet::new(inputs.leaves.len());
    for edge in tree {
        let (a, b) = (components.root(edge.a), components.root(edge.b));
        let left = fragments[a].take().expect("join tree component");
        let right = fragments[b].take().expect("join tree component");
        let joined = build.join(left, right)?;
        components.join(a, b);
        fragments[a] = Some(joined);
    }
    let rewritten = fragments
        .into_iter()
        .flatten()
        .next()
        .expect("nonempty join tree")
        .plan;
    Ok((rewritten.schema() == plan.schema()).then_some(rewritten))
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{ArrayRef, Int32Array};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::common::test_util::batches_to_sort_string;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::physical_plan::collect;
    use datafusion::prelude::SessionContext;

    use super::*;

    fn input(columns: &[(&str, Vec<Option<i32>>)]) -> Result<Plan> {
        let batch = RecordBatch::try_from_iter(columns.iter().map(|(name, values)| {
            (
                *name,
                Arc::new(Int32Array::from(values.clone())) as ArrayRef,
            )
        }))?;
        Ok(MemorySourceConfig::try_new_exec(
            &[vec![batch.clone()]],
            batch.schema(),
            None,
        )?)
    }

    fn join(
        left: Plan,
        right: Plan,
        keys: &[(usize, usize)],
        projection: Option<Vec<usize>>,
        null_equality: NullEquality,
    ) -> Result<Plan> {
        let (ls, rs) = (left.schema(), right.schema());
        let on = keys
            .iter()
            .map(|&(l, r)| {
                (
                    Arc::new(Column::new(ls.field(l).name(), l)) as Arc<dyn PhysicalExpr>,
                    Arc::new(Column::new(rs.field(r).name(), r)) as Arc<dyn PhysicalExpr>,
                )
            })
            .collect();
        Ok(Arc::new(HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::Inner,
            projection,
            PartitionMode::CollectLeft,
            null_equality,
            false,
        )?))
    }

    fn assert_safe(plan: &Plan, expected: bool) {
        let mut inputs = Inputs::default();
        inputs.extract(plan).unwrap();
        let safety = Safety::new(&inputs).unwrap();
        assert_eq!(safety.safe_order(&inputs), expected);
        assert!(safety.has_all_join_keys(&inputs));
    }

    #[tokio::test]
    async fn repairs_unsafe_subjoins_below_the_legacy_size_threshold() -> Result<()> {
        let ctx = SessionContext::new();
        for nulls in [
            NullEquality::NullEqualsNothing,
            NullEquality::NullEqualsNull,
        ] {
            let values = vec![Some(5), Some(5), None];
            let a = input(&[("site", vec![Some(1); 3]), ("a", values.clone())])?;
            let b = input(&[("site", vec![Some(1); 3]), ("b", values.clone())])?;
            let c = input(&[("site", vec![Some(1); 3]), ("c", values.clone())])?;
            let d = input(&[
                ("site", vec![Some(1); 3]),
                ("d_a", values.clone()),
                ("d_b", values.clone()),
                ("d_c", values),
            ])?;

            let ab = join(a, b, &[(0, 0)], None, nulls)?;
            let abc = join(ab, c, &[(0, 0)], None, nulls)?;
            let original = join(
                abc,
                d,
                &[(0, 0), (1, 1), (3, 2), (5, 3)],
                Some(vec![5, 1, 3, 2]),
                nulls,
            )?;
            assert_safe(&original, false);

            // D must precede the site-only subjoins to constrain their matching keys.
            let decision =
                super::super::optimize_join_orders(Arc::clone(&original), 131_072, false)?;
            assert!(decision.transformed);
            let repaired = decision.data;
            assert_safe(&repaired, true);
            assert_eq!(repaired.schema(), original.schema());
            assert_eq!(
                batches_to_sort_string(&collect(original, ctx.task_ctx()).await?),
                batches_to_sort_string(&collect(Arc::clone(&repaired), ctx.task_ctx()).await?),
            );
            // Already safe plans should retain their original physical operators.
            assert!(repair(&repaired)?.is_none());
        }
        Ok(())
    }
}
