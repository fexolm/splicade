//! C ABI for Splicade. The public pointer and ownership contract is in splicade.h.
//! Each fallible entry point checks ranges and catches unwinding before returning to C.

use std::{
    ffi::{CString, c_char},
    panic::{AssertUnwindSafe, catch_unwind},
    ptr, slice,
};

use splicade::{Batch, Column, DataType, Plan, Query};

pub struct SplicadeQuery(Query);
pub struct SplicadeInputs(Vec<Batch>);
pub struct SplicadeResult(Batch);

#[derive(Clone, Copy)]
#[repr(C)]
pub struct SplicadeInt {
    pub low: u64,
    pub high: i64,
}

impl From<SplicadeInt> for i128 {
    fn from(value: SplicadeInt) -> Self {
        (i128::from(value.high) << 64) | i128::from(value.low)
    }
}

impl From<i128> for SplicadeInt {
    fn from(value: i128) -> Self {
        Self {
            low: value as u64,
            high: (value >> 64) as i64,
        }
    }
}

#[repr(C)]
pub struct SplicadeColumnView {
    pub values: *const SplicadeInt,
    pub valid: *const u8,
}

fn call<T: Copy>(error: *mut *mut c_char, failure: T, f: impl FnOnce() -> Result<T, String>) -> T {
    let outcome =
        catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| Err("Splicade panicked".into()));
    let (value, message) = match outcome {
        Ok(value) => (value, ptr::null_mut()),
        Err(message) if !error.is_null() => {
            let clean = message.replace(char::from(0), " ");
            (failure, CString::new(clean).unwrap().into_raw())
        }
        Err(_) => (failure, ptr::null_mut()),
    };
    if !error.is_null() {
        // SAFETY: The C caller provides writable storage for the error pointer.
        unsafe { error.write(message) };
    }
    value
}

unsafe fn buffer<'a, T>(data: *const T, len: usize) -> Result<&'a [T], String> {
    if len == 0 {
        return Ok(&[]);
    }
    if data.is_null() || len > isize::MAX as usize / size_of::<T>() {
        return Err("invalid buffer".into());
    }
    // SAFETY: The caller guarantees a live, aligned array for len elements.
    Ok(unsafe { slice::from_raw_parts(data, len) })
}

unsafe fn handle<'a, T>(value: *const T) -> Result<&'a T, String> {
    // SAFETY: The C caller passes a live handle of the indicated type or null.
    unsafe { value.as_ref() }.ok_or_else(|| "null handle".into())
}

/// # Safety
/// See the buffer and error pointer contract in splicade.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn splicade_query_compile(
    plan: *const u8,
    length: usize,
    error: *mut *mut c_char,
) -> *mut SplicadeQuery {
    call(error, ptr::null_mut(), || {
        // SAFETY: The C caller owns an immutable plan buffer during compilation.
        let plan: Plan = serde_json::from_slice(unsafe { buffer(plan, length)? })
            .map_err(|error| error.to_string())?;
        let query = Query::compile(&plan).map_err(|error| error.to_string())?;
        Ok(Box::into_raw(Box::new(SplicadeQuery(query))))
    })
}

macro_rules! free_handle {
    ($name:ident, $ty:ty) => {
        /// # Safety
        /// The pointer must be null or a live, uniquely owned handle from this ABI.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(value: *mut $ty) {
            if !value.is_null() {
                // SAFETY: The caller transfers ownership of the original Box exactly once.
                drop(unsafe { Box::from_raw(value) });
            }
        }
    };
}

free_handle!(splicade_query_free, SplicadeQuery);
free_handle!(splicade_inputs_free, SplicadeInputs);
free_handle!(splicade_result_free, SplicadeResult);

/// # Safety
/// The argument must be null or an error string returned by this ABI, freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn splicade_error_free(error: *mut c_char) {
    if !error.is_null() {
        // SAFETY: The caller returns the owned CString allocation to Rust.
        drop(unsafe { CString::from_raw(error) });
    }
}

/// # Safety
/// The caller must supply a live query handle or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn splicade_query_columns(query: *const SplicadeQuery) -> usize {
    // SAFETY: This getter borrows a handle that stays live for the call.
    unsafe { handle(query) }.map_or(0, |query| query.0.output_schema().len())
}

/// # Safety
/// The caller must supply a live query handle or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn splicade_query_column_type(
    query: *const SplicadeQuery,
    column: usize,
) -> i32 {
    // SAFETY: This getter borrows a handle that stays live for the call.
    let Ok(query) = (unsafe { handle(query) }) else {
        return 0;
    };
    match query.0.output_schema().get(column) {
        Some(DataType::Bool) => 1,
        Some(DataType::I8) => 2,
        Some(DataType::I16) => 3,
        Some(DataType::I32) => 4,
        Some(DataType::I64) => 5,
        Some(DataType::I128) => 6,
        Some(DataType::U8) => 7,
        Some(DataType::U16) => 8,
        Some(DataType::U32) => 9,
        None => 0,
    }
}

/// # Safety
/// The caller must supply a live query handle or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn splicade_query_fused_kernels(query: *const SplicadeQuery) -> usize {
    // SAFETY: This getter borrows a handle that stays live for the call.
    unsafe { handle(query) }.map_or(0, |query| query.0.fused_kernels())
}

/// # Safety
/// See the handle and error pointer contract in splicade.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn splicade_inputs_new(
    query: *const SplicadeQuery,
    error: *mut *mut c_char,
) -> *mut SplicadeInputs {
    call(error, ptr::null_mut(), || {
        // SAFETY: The caller keeps the query live while its input schema is copied.
        let schema = unsafe { handle(query)? }.0.input_schema();
        let empty = schema
            .iter()
            .map(|types| {
                let columns = types
                    .iter()
                    .map(|&ty| Column::new(ty, Vec::new()))
                    .collect::<splicade::Result<_>>()?;
                Batch::new(0, columns)
            })
            .collect::<splicade::Result<_>>()
            .map_err(|error| error.to_string())?;
        Ok(Box::into_raw(Box::new(SplicadeInputs(empty))))
    })
}

/// # Safety
/// See the mutable handle, column buffers, and error pointer contract in splicade.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn splicade_inputs_append(
    inputs: *mut SplicadeInputs,
    source: usize,
    columns: *const SplicadeColumnView,
    width: usize,
    rows: usize,
    error: *mut *mut c_char,
) -> i32 {
    call(error, 0, || {
        // SAFETY: The caller supplies an exclusive, live input handle or null.
        let inputs = unsafe { inputs.as_mut() }.ok_or("null inputs")?;
        let target = inputs.0.get_mut(source).ok_or("unknown input source")?;
        if target.columns().len() != width {
            return Err("wrong input column count".into());
        }
        // SAFETY: The C caller owns the column descriptors and their arrays.
        let columns = unsafe { buffer(columns, width)? }
            .iter()
            .zip(target.columns())
            .map(|(view, column)| {
                // SAFETY: Each column view has rows elements in each non-null array.
                let values = unsafe { buffer(view.values, rows)? };
                // SAFETY: A non-null validity array has rows elements.
                let valid =
                    unsafe { buffer(view.valid, if view.valid.is_null() { 0 } else { rows })? };
                let values = values
                    .iter()
                    .enumerate()
                    .map(|(row, &value)| {
                        (valid.is_empty() || valid[row] != 0).then(|| value.into())
                    })
                    .collect();
                Column::new(column.ty(), values).map_err(|error| error.to_string())
            })
            .collect::<Result<_, _>>()?;
        let batch = Batch::new(rows, columns).map_err(|error| error.to_string())?;
        target.append(batch).map_err(|error| error.to_string())?;
        Ok(1)
    })
}

/// # Safety
/// See the handle and error pointer contract in splicade.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn splicade_query_execute(
    query: *const SplicadeQuery,
    inputs: *const SplicadeInputs,
    error: *mut *mut c_char,
) -> *mut SplicadeResult {
    call(error, ptr::null_mut(), || {
        // SAFETY: Both handles may be borrowed while the query runs synchronously.
        let (query, inputs) = unsafe { (handle(query)?, handle(inputs)?) };
        let result = query
            .0
            .execute(&inputs.0)
            .map_err(|error| error.to_string())?;
        Ok(Box::into_raw(Box::new(SplicadeResult(result))))
    })
}

/// # Safety
/// The caller must supply a live result handle or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn splicade_result_rows(result: *const SplicadeResult) -> usize {
    // SAFETY: This getter borrows a handle that stays live for the call.
    unsafe { handle(result) }.map_or(0, |result| result.0.len())
}

/// # Safety
/// See the handle, output buffers, and error pointer contract in splicade.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn splicade_result_read(
    result: *const SplicadeResult,
    column: usize,
    start: usize,
    rows: usize,
    values: *mut SplicadeInt,
    valid: *mut u8,
    error: *mut *mut c_char,
) -> i32 {
    call(error, 0, || {
        // SAFETY: The result handle is live and distinct from both output buffers.
        let result = unsafe { handle(result)? };
        let column = result
            .0
            .columns()
            .get(column)
            .ok_or("unknown result column")?;
        let end = start.checked_add(rows).ok_or("result range overflow")?;
        let source = column
            .values()
            .get(start..end)
            .ok_or("result range out of bounds")?;
        if rows != 0 && (values.is_null() || valid.is_null()) {
            return Err("null output buffer".into());
        }
        for (row, &value) in source.iter().enumerate() {
            // SAFETY: The caller provides two disjoint writable arrays of rows elements.
            unsafe {
                values.add(row).write(value.unwrap_or(0).into());
                valid.add(row).write(u8::from(value.is_some()));
            }
        }
        Ok(1)
    })
}
