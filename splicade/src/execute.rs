use std::collections::{HashMap, HashSet};

use crate::fused::{Fused, Stages};
use crate::{Aggregate, AggregateOp, Batch, DataType, Error, Expr, Plan, Result, Scalar, SortKey};

type NodeId = usize;
type Index = HashMap<Vec<Scalar>, Vec<usize>>;

enum Node {
    Scan(usize),
    Unit,
    Empty,
    Values(Batch),
    Fused(NodeId, Box<Fused>),
    HashBuild(NodeId, Vec<usize>),
    HashProbe(NodeId, NodeId, Vec<usize>),
    Aggregate(NodeId, Vec<usize>, Vec<Aggregate>),
    Sort(NodeId, Vec<SortKey>),
    Distinct(NodeId),
    Limit(NodeId, usize, usize),
    UnionAll(NodeId, NodeId),
}

enum State {
    Rows(Batch),
    Hash(Batch, Index),
}

/// A validated plan with compiled kernels, reusable with new input batches.
pub struct Query {
    nodes: Vec<(Node, Vec<DataType>)>,
    sources: Vec<Vec<DataType>>,
}

impl Query {
    pub fn compile(plan: &Plan) -> Result<Self> {
        let mut query = Self {
            nodes: Vec::new(),
            sources: Vec::new(),
        };
        let mut sources = HashMap::new();
        query.lower(plan, &mut sources)?;
        query.sources = (0..sources.len())
            .map(|id| {
                sources.remove(&id).ok_or_else(|| {
                    Error::Plan("scan source IDs must be contiguous from zero".into())
                })
            })
            .collect::<Result<_>>()?;
        Ok(query)
    }

    pub fn input_schema(&self) -> &[Vec<DataType>] {
        &self.sources
    }

    pub fn output_schema(&self) -> &[DataType] {
        &self.nodes.last().unwrap().1
    }

    /// Number of generated Splice kernels in the plan.
    pub fn fused_kernels(&self) -> usize {
        self.nodes
            .iter()
            .filter(|(node, _)| matches!(node, Node::Fused(..)))
            .count()
    }

    fn column(&self, node: NodeId, index: usize) -> Result<DataType> {
        self.nodes[node]
            .1
            .get(index)
            .copied()
            .ok_or_else(|| Error::Plan(format!("unknown input column {index}")))
    }

    fn lower(
        &mut self,
        plan: &Plan,
        sources: &mut HashMap<usize, Vec<DataType>>,
    ) -> Result<NodeId> {
        let (node, schema) = match plan {
            Plan::Scan { source, schema } => {
                if let Some(old) = sources.insert(*source, schema.clone())
                    && old != *schema
                {
                    return Err(Error::Plan(format!(
                        "inconsistent schema for scan {source}"
                    )));
                }
                (Node::Scan(*source), schema.clone())
            }
            Plan::Unit => (Node::Unit, Vec::new()),
            Plan::Empty { schema } => (Node::Empty, schema.clone()),
            Plan::Values { schema, rows } => {
                if rows.iter().any(|row| row.len() != schema.len()) {
                    return Err(Error::Plan(
                        "VALUES row width differs from its schema".into(),
                    ));
                }
                let columns = schema
                    .iter()
                    .enumerate()
                    .map(|(col, &ty)| {
                        crate::Column::new(
                            ty,
                            rows.iter().map(|row| row[col].map(i128::from)).collect(),
                        )
                    })
                    .collect::<Result<_>>()?;
                (
                    Node::Values(Batch::new(rows.len(), columns)?),
                    schema.clone(),
                )
            }
            Plan::Filter { .. } | Plan::Project { .. } => {
                enum Stage<'a> {
                    Filter(&'a Expr),
                    Project(&'a [Expr]),
                }
                let mut cursor = plan;
                let mut stages = Vec::new();
                loop {
                    match cursor {
                        Plan::Filter { input, predicate } => {
                            stages.push(Stage::Filter(predicate));
                            cursor = input;
                        }
                        Plan::Project { input, expressions } => {
                            stages.push(Stage::Project(expressions));
                            cursor = input;
                        }
                        _ => break,
                    }
                }
                let input = self.lower(cursor, sources)?;
                let mut fused = Stages::new(&self.nodes[input].1);
                for stage in stages.into_iter().rev() {
                    match stage {
                        Stage::Filter(expr) => fused.filter(expr)?,
                        Stage::Project(exprs) => fused.project(exprs)?,
                    }
                }
                let fused = fused.build()?;
                let schema = fused.output_schema();
                (Node::Fused(input, Box::new(fused)), schema)
            }
            Plan::InnerJoin { left, right, keys } => {
                if keys.is_empty() {
                    return Err(Error::Unsupported("non-equality joins and cross products"));
                }
                let right = self.lower(right, sources)?;
                let build = self.nodes.len();
                let right_schema = self.nodes[right].1.clone();
                self.nodes.push((
                    Node::HashBuild(right, keys.iter().map(|key| key[1]).collect()),
                    right_schema.clone(),
                ));
                let left = self.lower(left, sources)?;
                for &[a, b] in keys {
                    if self.column(left, a)? != self.column(right, b)? {
                        return Err(Error::Plan("join key types differ".into()));
                    }
                }
                let schema = self.nodes[left]
                    .1
                    .iter()
                    .chain(&right_schema)
                    .copied()
                    .collect();
                (
                    Node::HashProbe(left, build, keys.iter().map(|key| key[0]).collect()),
                    schema,
                )
            }
            Plan::Aggregate {
                input,
                groups,
                aggregates,
            } => {
                let input = self.lower(input, sources)?;
                let mut schema = groups
                    .iter()
                    .map(|&col| self.column(input, col))
                    .collect::<Result<Vec<_>>>()?;
                for aggregate in aggregates {
                    let column = aggregate
                        .column
                        .map(|col| self.column(input, col))
                        .transpose()?;
                    let ty = match (aggregate.op, column) {
                        (AggregateOp::Count, _) => DataType::I64,
                        (AggregateOp::Sum, Some(ty)) if ty != DataType::Bool => DataType::I128,
                        (AggregateOp::Min | AggregateOp::Max, Some(ty)) => ty,
                        _ => {
                            return Err(Error::Plan(
                                "aggregate requires an integer input column".into(),
                            ));
                        }
                    };
                    schema.push(ty);
                }
                (
                    Node::Aggregate(input, groups.clone(), aggregates.clone()),
                    schema,
                )
            }
            Plan::Sort { input, keys } => {
                let input = self.lower(input, sources)?;
                for key in keys {
                    self.column(input, key.column)?;
                }
                (Node::Sort(input, keys.clone()), self.nodes[input].1.clone())
            }
            Plan::Distinct { input } => {
                let input = self.lower(input, sources)?;
                (Node::Distinct(input), self.nodes[input].1.clone())
            }
            Plan::Limit {
                input,
                offset,
                count,
            } => {
                let input = self.lower(input, sources)?;
                (
                    Node::Limit(input, *offset, *count),
                    self.nodes[input].1.clone(),
                )
            }
            Plan::UnionAll { left, right } => {
                let left = self.lower(left, sources)?;
                let right = self.lower(right, sources)?;
                if self.nodes[left].1 != self.nodes[right].1 {
                    return Err(Error::Plan("UNION ALL input schemas differ".into()));
                }
                (Node::UnionAll(left, right), self.nodes[left].1.clone())
            }
        };
        let id = self.nodes.len();
        self.nodes.push((node, schema));
        Ok(id)
    }

    pub fn execute(&self, inputs: &[Batch]) -> Result<Batch> {
        if inputs.len() != self.sources.len() {
            return Err(Error::Input(format!(
                "expected {} inputs, got {}",
                self.sources.len(),
                inputs.len()
            )));
        }
        for (id, (input, schema)) in inputs.iter().zip(&self.sources).enumerate() {
            if input
                .columns
                .iter()
                .map(|col| col.ty)
                .ne(schema.iter().copied())
            {
                return Err(Error::Input(format!("schema differs for input {id}")));
            }
        }
        let mut states: Vec<Option<State>> = Vec::with_capacity(self.nodes.len());
        for (node, schema) in &self.nodes {
            let mut pop = |id: NodeId| states[id].take().unwrap();
            let rows = match node {
                Node::Scan(id) => inputs[*id].clone(),
                Node::Unit => Batch::new(1, Vec::new())?,
                Node::Empty => Batch::empty(schema),
                Node::Values(batch) => batch.clone(),
                Node::Fused(input, kernel) => kernel.execute(&pop(*input).rows())?,
                Node::HashBuild(input, keys) => {
                    let batch = pop(*input).rows();
                    let mut index = Index::new();
                    for row in 0..batch.len {
                        let key = batch.key(row, keys);
                        if key.iter().all(Option::is_some) {
                            index.entry(key).or_default().push(row);
                        }
                    }
                    states.push(Some(State::Hash(batch, index)));
                    continue;
                }
                Node::HashProbe(left, build, keys) => {
                    let left = pop(*left).rows();
                    let State::Hash(right, index) = pop(*build) else {
                        unreachable!()
                    };
                    probe(&left, &right, &index, keys, schema)
                }
                Node::Aggregate(input, groups, aggregates) => {
                    aggregate(&pop(*input).rows(), groups, aggregates, schema)?
                }
                Node::Sort(input, keys) => sort(&pop(*input).rows(), keys),
                Node::Distinct(input) => {
                    let batch = pop(*input).rows();
                    let columns = (0..batch.columns.len()).collect::<Vec<_>>();
                    let mut seen = HashSet::new();
                    let keep = (0..batch.len)
                        .filter(|&row| seen.insert(batch.key(row, &columns)))
                        .collect::<Vec<_>>();
                    batch.take(&keep)
                }
                Node::Limit(input, offset, count) => {
                    let mut batch = pop(*input).rows();
                    let from = (*offset).min(batch.len);
                    let to = from.saturating_add(*count).min(batch.len);
                    for col in &mut batch.columns {
                        col.values.truncate(to);
                        col.values.drain(..from);
                    }
                    batch.len = to - from;
                    batch
                }
                Node::UnionAll(left, right) => {
                    let mut batch = pop(*left).rows();
                    batch.append(pop(*right).rows())?;
                    batch
                }
            };
            states.push(Some(State::Rows(rows)));
        }
        Ok(states.pop().unwrap().unwrap().rows())
    }
}

impl State {
    fn rows(self) -> Batch {
        match self {
            Self::Rows(batch) => batch,
            Self::Hash(..) => unreachable!(),
        }
    }
}

fn probe(left: &Batch, right: &Batch, index: &Index, keys: &[usize], schema: &[DataType]) -> Batch {
    let mut out = Batch::empty(schema);
    for row in 0..left.len {
        let key = left.key(row, keys);
        if let Some(matches) = index.get(&key) {
            for &matched in matches {
                let values = left
                    .columns
                    .iter()
                    .map(|col| col.values[row])
                    .chain(right.columns.iter().map(|col| col.values[matched]));
                for (column, value) in out.columns.iter_mut().zip(values) {
                    column.values.push(value);
                }
                out.len += 1;
            }
        }
    }
    out
}

fn aggregate(
    input: &Batch,
    groups: &[usize],
    aggregates: &[Aggregate],
    schema: &[DataType],
) -> Result<Batch> {
    let initial = aggregates
        .iter()
        .map(|aggregate| match aggregate.op {
            AggregateOp::Count => Some(0),
            _ => None,
        })
        .collect::<Vec<_>>();
    let mut table = HashMap::new();
    if groups.is_empty() {
        table.insert(Vec::new(), initial.clone());
    }
    for row in 0..input.len {
        let key = input.key(row, groups);
        let state = table.entry(key).or_insert_with(|| initial.clone());
        for (aggregate, cell) in aggregates.iter().zip(state) {
            let value = aggregate
                .column
                .map_or(Some(1), |col| input.columns[col].values[row]);
            if let Some(value) = value {
                *cell = Some(match aggregate.op {
                    AggregateOp::Count => {
                        let next = cell.unwrap() + 1;
                        if next > i128::from(i64::MAX) {
                            return Err(Error::Overflow);
                        }
                        next
                    }
                    AggregateOp::Sum => cell
                        .unwrap_or(0)
                        .checked_add(value)
                        .ok_or(Error::Overflow)?,
                    AggregateOp::Min => cell.map_or(value, |current| current.min(value)),
                    AggregateOp::Max => cell.map_or(value, |current| current.max(value)),
                });
            }
        }
    }
    let mut result = Batch::empty(schema);
    result.len = table.len();
    for (key, state) in table {
        for (column, value) in result.columns.iter_mut().zip(key.into_iter().chain(state)) {
            column.values.push(value);
        }
    }
    Ok(result)
}

fn sort(batch: &Batch, keys: &[SortKey]) -> Batch {
    use std::cmp::Ordering::*;
    let mut indices = (0..batch.len).collect::<Vec<_>>();
    indices.sort_by(|&left, &right| {
        for key in keys {
            let values = &batch.columns[key.column].values;
            let ordering = match (values[left], values[right]) {
                (Some(a), Some(b)) if key.descending => b.cmp(&a),
                (Some(a), Some(b)) => a.cmp(&b),
                (None, None) => Equal,
                (None, Some(_)) if key.nulls_first => Less,
                (Some(_), None) if key.nulls_first => Greater,
                (None, Some(_)) => Greater,
                (Some(_), None) => Less,
            };
            if ordering != Equal {
                return ordering;
            }
        }
        Equal
    });
    batch.take(&indices)
}
