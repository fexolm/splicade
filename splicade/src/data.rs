use serde::{Deserialize, Serialize};

use crate::{Error, Result};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DataType {
    Bool,
    I8,
    I16,
    I32,
    I64,
    I128,
    U8,
    U16,
    U32,
}

pub type Scalar = Option<i128>;

impl DataType {
    pub(crate) fn range(self) -> (i128, i128) {
        match self {
            Self::Bool => (0, 1),
            Self::I8 => (i8::MIN.into(), i8::MAX.into()),
            Self::I16 => (i16::MIN.into(), i16::MAX.into()),
            Self::I32 => (i32::MIN.into(), i32::MAX.into()),
            Self::I64 => (i64::MIN.into(), i64::MAX.into()),
            Self::I128 => (i128::MIN, i128::MAX),
            Self::U8 => (0, u8::MAX.into()),
            Self::U16 => (0, u16::MAX.into()),
            Self::U32 => (0, u32::MAX.into()),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Column {
    pub(crate) ty: DataType,
    pub(crate) values: Vec<Scalar>,
}

impl Column {
    pub fn new(ty: DataType, values: Vec<Scalar>) -> Result<Self> {
        let (min, max) = ty.range();
        if values
            .iter()
            .flatten()
            .any(|value| !(min..=max).contains(value))
        {
            return Err(Error::Input(format!("value outside {ty:?} range")));
        }
        Ok(Self { ty, values })
    }

    pub fn ty(&self) -> DataType {
        self.ty
    }

    pub fn values(&self) -> &[Scalar] {
        &self.values
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Batch {
    pub(crate) columns: Vec<Column>,
    pub(crate) len: usize,
}

impl Batch {
    pub fn new(len: usize, columns: Vec<Column>) -> Result<Self> {
        if columns.iter().any(|column| column.values.len() != len) {
            return Err(Error::Input("column length differs from row count".into()));
        }
        Ok(Self { columns, len })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn columns(&self) -> &[Column] {
        &self.columns
    }

    pub(crate) fn empty(schema: &[DataType]) -> Self {
        Self {
            len: 0,
            columns: schema
                .iter()
                .map(|&ty| Column {
                    ty,
                    values: Vec::new(),
                })
                .collect(),
        }
    }

    pub fn append(&mut self, other: Self) -> Result<()> {
        if self
            .columns
            .iter()
            .map(|c| c.ty)
            .ne(other.columns.iter().map(|c| c.ty))
        {
            return Err(Error::Input("batch schemas differ".into()));
        }
        self.len = self.len.checked_add(other.len).ok_or(Error::Overflow)?;
        for (dst, src) in self.columns.iter_mut().zip(other.columns) {
            dst.values.extend(src.values);
        }
        Ok(())
    }

    pub(crate) fn take(&self, indices: &[usize]) -> Self {
        Self {
            len: indices.len(),
            columns: self
                .columns
                .iter()
                .map(|column| Column {
                    ty: column.ty,
                    values: indices.iter().map(|&row| column.values[row]).collect(),
                })
                .collect(),
        }
    }

    pub(crate) fn key(&self, row: usize, columns: &[usize]) -> Vec<Scalar> {
        columns
            .iter()
            .map(|&col| self.columns[col].values[row])
            .collect()
    }
}
