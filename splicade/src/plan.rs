use serde::{Deserialize, Serialize};

use crate::DataType;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, splice::ComptimeKey)]
#[serde(rename_all = "snake_case")]
pub enum BinaryOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    And,
    Or,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Expr {
    Column {
        index: usize,
    },
    Literal {
        ty: DataType,
        value: Option<i64>,
    },
    Binary {
        kind: BinaryOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Cast {
        ty: DataType,
        input: Box<Expr>,
    },
    IsNull {
        input: Box<Expr>,
        invert: bool,
    },
    Not {
        input: Box<Expr>,
    },
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AggregateOp {
    Count,
    Sum,
    Min,
    Max,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Aggregate {
    pub op: AggregateOp,
    pub column: Option<usize>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SortKey {
    pub column: usize,
    pub descending: bool,
    pub nulls_first: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Plan {
    Scan {
        source: usize,
        schema: Vec<DataType>,
    },
    Unit,
    Empty {
        schema: Vec<DataType>,
    },
    Values {
        schema: Vec<DataType>,
        rows: Vec<Vec<Option<i64>>>,
    },
    Filter {
        input: Box<Plan>,
        predicate: Expr,
    },
    Project {
        input: Box<Plan>,
        expressions: Vec<Expr>,
    },
    InnerJoin {
        left: Box<Plan>,
        right: Box<Plan>,
        keys: Vec<[usize; 2]>,
    },
    Aggregate {
        input: Box<Plan>,
        groups: Vec<usize>,
        aggregates: Vec<Aggregate>,
    },
    Sort {
        input: Box<Plan>,
        keys: Vec<SortKey>,
    },
    Distinct {
        input: Box<Plan>,
    },
    Limit {
        input: Box<Plan>,
        offset: usize,
        count: usize,
    },
    UnionAll {
        left: Box<Plan>,
        right: Box<Plan>,
    },
}
