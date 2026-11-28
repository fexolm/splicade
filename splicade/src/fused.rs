use splice::{
    BuildOptions, CallError, Mode, Trap, TypedKernel, kernel,
    lancy::{Lancy, LancyKernel},
};

use crate::{Batch, BinaryOp, Column, DataType, Error, Expr, Result};

#[derive(Clone, Copy, splice::ComptimeKey)]
enum Step {
    Load(usize, usize),
    Constant(usize, i64, i64),
    Binary(usize, BinaryOp, usize, usize, i64, i64),
    Cast(usize, usize, i64, i64),
    IsNull(usize, usize, bool),
    Not(usize, usize),
    Filter(usize),
}

#[derive(splice::KernelType)]
struct Program {
    steps: Vec<Step>,
    outputs: Vec<usize>,
}

#[kernel]
fn run(
    #[comptime] program: &Program,
    rows: usize,
    input: &[i64],
    scratch: &mut [i64],
    output: &mut [i64],
    selected: &mut [usize],
) -> usize {
    let mut count = 0usize;
    for row in 0..rows {
        let mut keep = true;
        for step in &program.steps {
            if keep {
                match step {
                    Step::Load(dst, col) => {
                        scratch[*dst] = input[*col * rows + row];
                        scratch[*dst + 1] = input[(*col + 1) * rows + row];
                    }
                    Step::Constant(dst, value, valid) => {
                        scratch[*dst] = *value;
                        scratch[*dst + 1] = *valid;
                    }
                    Step::Binary(dst, op, left, right, min, max) => {
                        let a = scratch[*left];
                        let b = scratch[*right];
                        let av = scratch[*left + 1] != 0;
                        let bv = scratch[*right + 1] != 0;
                        let mut value = 0i64;
                        let mut valid = av && bv;
                        match op {
                            BinaryOp::And => {
                                valid = valid || (av && a == 0) || (bv && b == 0);
                                value = (a != 0 && b != 0) as i64;
                            }
                            BinaryOp::Or => {
                                valid = valid || (av && a != 0) || (bv && b != 0);
                                value = ((av && a != 0) || (bv && b != 0)) as i64;
                            }
                            _ => {
                                if valid {
                                    value = match op {
                                        BinaryOp::Eq => (a == b) as i64,
                                        BinaryOp::Ne => (a != b) as i64,
                                        BinaryOp::Lt => (a < b) as i64,
                                        BinaryOp::Le => (a <= b) as i64,
                                        BinaryOp::Gt => (a > b) as i64,
                                        BinaryOp::Ge => (a >= b) as i64,
                                        BinaryOp::Add => a + b,
                                        BinaryOp::Sub => a - b,
                                        BinaryOp::Mul => a * b,
                                        _ => 0,
                                    };
                                    if value < *min || value > *max {
                                        return usize::MAX;
                                    }
                                }
                            }
                        }
                        scratch[*dst] = value;
                        scratch[*dst + 1] = valid as i64;
                    }
                    Step::Cast(dst, src, min, max) => {
                        let value = scratch[*src];
                        let valid = scratch[*src + 1];
                        if valid != 0 && (value < *min || value > *max) {
                            return usize::MAX;
                        }
                        scratch[*dst] = value;
                        scratch[*dst + 1] = valid;
                    }
                    Step::IsNull(dst, src, invert) => {
                        scratch[*dst] = ((scratch[*src + 1] == 0) != *invert) as i64;
                        scratch[*dst + 1] = 1;
                    }
                    Step::Not(dst, src) => {
                        scratch[*dst] = (scratch[*src] == 0) as i64;
                        scratch[*dst + 1] = scratch[*src + 1];
                    }
                    Step::Filter(src) => {
                        keep = scratch[*src + 1] != 0 && scratch[*src] != 0;
                    }
                }
            }
        }
        if keep {
            selected[count] = row;
            for (col, src) in program.outputs.iter().enumerate() {
                output[(col * 2) * rows + count] = scratch[*src];
                output[(col * 2 + 1) * rows + count] = scratch[*src + 1];
            }
            count += 1;
        }
    }
    count
}

#[derive(Clone, Copy)]
enum Value {
    Slot(usize, DataType),
    Wide(usize),
}

impl Value {
    fn ty(self) -> DataType {
        match self {
            Self::Slot(_, ty) => ty,
            Self::Wide(_) => DataType::I128,
        }
    }

    fn slot(self) -> Result<usize> {
        match self {
            Self::Slot(index, _) => Ok(index),
            Self::Wide(_) => Err(Error::Unsupported("expressions on 128-bit integers")),
        }
    }
}

pub(crate) struct Stages {
    columns: Vec<Value>,
    steps: Vec<Step>,
    size: usize,
}

impl Stages {
    pub(crate) fn new(schema: &[DataType]) -> Self {
        let mut stages = Self {
            columns: Vec::new(),
            steps: Vec::new(),
            size: 0,
        };
        let mut input = 0;
        for (index, &ty) in schema.iter().enumerate() {
            let value = if ty == DataType::I128 {
                Value::Wide(index)
            } else {
                let value = stages.assign(ty, |dst| Step::Load(dst, input));
                input += 2;
                value
            };
            stages.columns.push(value);
        }
        stages
    }

    fn assign(&mut self, ty: DataType, step: impl FnOnce(usize) -> Step) -> Value {
        let slot = self.size;
        self.size += 2;
        self.steps.push(step(slot));
        Value::Slot(slot, ty)
    }

    fn expression(&mut self, expr: &Expr) -> Result<Value> {
        use BinaryOp::*;
        use DataType::Bool;
        match expr {
            Expr::Column { index } => self
                .columns
                .get(*index)
                .copied()
                .ok_or_else(|| Error::Plan(format!("unknown expression column {index}"))),
            Expr::Literal { ty, value } => {
                if *ty == DataType::I128 {
                    return Err(Error::Unsupported("128-bit literals"));
                }
                Column::new(*ty, vec![value.map(i128::from)])?;
                Ok(self.assign(*ty, |dst| {
                    Step::Constant(dst, value.unwrap_or(0), i64::from(value.is_some()))
                }))
            }
            Expr::Binary { kind, left, right } => {
                let left = self.expression(left)?;
                let right = self.expression(right)?;
                if left.ty() != right.ty() {
                    return Err(Error::Plan("binary operand types differ".into()));
                }
                let ty = match kind {
                    And | Or if left.ty() == Bool => Bool,
                    And | Or => return Err(Error::Plan("expected boolean operands".into())),
                    Add | Sub | Mul if left.ty() != Bool => left.ty(),
                    Add | Sub | Mul => return Err(Error::Plan("expected integer operands".into())),
                    _ => Bool,
                };
                let a = left.slot()?;
                let b = right.slot()?;
                let (min, max) = ty.range();
                Ok(self.assign(ty, |dst| {
                    Step::Binary(dst, *kind, a, b, min as i64, max as i64)
                }))
            }
            Expr::Cast { ty, input } => {
                let value = self.expression(input)?;
                if value.ty() == *ty {
                    return Ok(value);
                }
                if matches!(ty, Bool | DataType::I128) || value.ty() == Bool {
                    return Err(Error::Unsupported(
                        "cast involving boolean or 128-bit integer",
                    ));
                }
                let src = value.slot()?;
                let (min, max) = ty.range();
                Ok(self.assign(*ty, |dst| Step::Cast(dst, src, min as i64, max as i64)))
            }
            Expr::IsNull { input, invert } => {
                let src = self.expression(input)?.slot()?;
                Ok(self.assign(Bool, |dst| Step::IsNull(dst, src, *invert)))
            }
            Expr::Not { input } => {
                let value = self.expression(input)?;
                if value.ty() != Bool {
                    return Err(Error::Plan("NOT requires a boolean operand".into()));
                }
                Ok(self.assign(Bool, |dst| Step::Not(dst, value.slot().unwrap())))
            }
        }
    }

    pub(crate) fn filter(&mut self, expr: &Expr) -> Result<()> {
        let value = self.expression(expr)?;
        if value.ty() != DataType::Bool {
            return Err(Error::Plan("filter requires a boolean predicate".into()));
        }
        self.steps.push(Step::Filter(value.slot()?));
        Ok(())
    }

    pub(crate) fn project(&mut self, expressions: &[Expr]) -> Result<()> {
        self.columns = expressions
            .iter()
            .map(|expr| self.expression(expr))
            .collect::<Result<_>>()?;
        Ok(())
    }

    pub(crate) fn build(self) -> Result<Fused> {
        let outputs = self
            .columns
            .iter()
            .filter_map(|value| value.slot().ok())
            .collect();
        let program = Program {
            steps: self.steps,
            outputs,
        };
        let options = BuildOptions::host(Mode::Release)
            .map_err(splice::BuildError::from)?
            .with_overflow_checks(true);
        let code = run::build_with_options::<Lancy>(options, run::BuildArgs { program: &program })?;
        Ok(Fused {
            code,
            columns: self.columns,
            scratch: self.size,
        })
    }
}

pub(crate) struct Fused {
    code: TypedKernel<run::Signature, LancyKernel>,
    columns: Vec<Value>,
    scratch: usize,
}

impl Fused {
    pub(crate) fn output_schema(&self) -> Vec<DataType> {
        self.columns.iter().map(|value| value.ty()).collect()
    }

    pub(crate) fn execute(&self, batch: &Batch) -> Result<Batch> {
        let mut result = Batch::empty(&self.output_schema());
        let mut scratch = vec![0; self.scratch];
        let mut input = Vec::new();
        let mut output = Vec::new();
        let mut selected = Vec::new();
        let narrow = self
            .columns
            .iter()
            .filter(|value| matches!(value, Value::Slot(..)))
            .count();
        for start in (0..batch.len).step_by(1024) {
            let end = batch.len.min(start + 1024);
            let rows = end - start;
            input.clear();
            for column in batch.columns.iter().filter(|c| c.ty != DataType::I128) {
                input.extend(
                    column.values[start..end]
                        .iter()
                        .map(|value| value.unwrap_or(0) as i64),
                );
                input.extend(
                    column.values[start..end]
                        .iter()
                        .map(|value| i64::from(value.is_some())),
                );
            }
            output.resize(narrow * 2 * rows, 0);
            selected.resize(rows, 0);
            let count = self
                .code
                .call(run::CallArgs {
                    rows,
                    input: &input,
                    scratch: &mut scratch,
                    output: &mut output,
                    selected: &mut selected,
                })
                .map_err(|error| match error {
                    CallError::Trap(Trap::Overflow) => Error::Overflow,
                    error => Error::Call(error),
                })?;
            if count == usize::MAX {
                return Err(Error::Overflow);
            }
            let mut next = 0;
            for (dst, value) in result.columns.iter_mut().zip(&self.columns) {
                match value {
                    Value::Slot(..) => {
                        let values = &output[next..next + count];
                        let valid = &output[next + rows..next + rows + count];
                        dst.values.extend(
                            values
                                .iter()
                                .zip(valid)
                                .map(|(&value, &valid)| (valid != 0).then_some(i128::from(value))),
                        );
                        next += 2 * rows;
                    }
                    Value::Wide(index) => {
                        dst.values.extend(
                            selected[..count]
                                .iter()
                                .map(|row| batch.columns[*index].values[start + row]),
                        );
                    }
                }
            }
            result.len += count;
        }
        Ok(result)
    }
}
