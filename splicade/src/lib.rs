//! Columnar query plans, staged pipelines, and materializing relational operators.

mod data;
mod execute;
mod fused;
mod plan;

pub use data::{Batch, Column, DataType, Scalar};
pub use execute::Query;
pub use plan::{Aggregate, AggregateOp, BinaryOp, Expr, Plan, SortKey};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid plan: {0}")]
    Plan(String),
    #[error("not supported: {0}")]
    Unsupported(&'static str),
    #[error("invalid input: {0}")]
    Input(String),
    #[error("integer overflow")]
    Overflow,
    #[error("kernel build failed: {0}")]
    Build(#[from] splice::BuildError),
    #[error("kernel call failed: {0}")]
    Call(#[from] splice::CallError),
}

pub type Result<T> = std::result::Result<T, Error>;
