use std::{ffi::CStr, ptr};

use splicade_ffi::*;

#[test]
fn batches_nullable_wide_values_and_reports_invalid_ranges() {
    let plan = br#"{"op":"scan","source":0,"schema":["i128"]}"#;
    let mut error = ptr::null_mut();
    // SAFETY: These calls exclusively borrow the live ABI handles and use
    // initialized arrays of the lengths passed to the ABI. Owned handles
    // and the returned error are released once.
    unsafe {
        let query = splicade_query_compile(plan.as_ptr(), plan.len(), &mut error);
        assert!(!query.is_null());
        assert!(error.is_null());
        assert_eq!(splicade_query_column_type(query, 0), 6);
        let inputs = splicade_inputs_new(query, &mut error);
        let source = [
            SplicadeInt { low: 1, high: 1 },
            SplicadeInt { low: 11, high: -2 },
            SplicadeInt { low: 0, high: 0 },
        ];
        let valid = [1, 1, 0];
        let view = SplicadeColumnView {
            values: source.as_ptr(),
            valid: valid.as_ptr(),
        };
        assert_eq!(
            splicade_inputs_append(inputs, 0, &view, 1, 3, &mut error),
            1
        );
        let result = splicade_query_execute(query, inputs, &mut error);
        assert!(!result.is_null());
        assert_eq!(splicade_result_rows(result), 3);
        let mut out = [SplicadeInt { low: 0, high: 0 }; 2];
        let mut out_valid = [0; 2];
        assert_eq!(
            splicade_result_read(
                result,
                0,
                1,
                2,
                out.as_mut_ptr(),
                out_valid.as_mut_ptr(),
                &mut error
            ),
            1
        );
        assert_eq!((out[0].high, out[0].low), (-2, 11));
        assert_eq!(out_valid, [1, 0]);
        assert_eq!(
            splicade_result_read(
                result,
                0,
                2,
                2,
                out.as_mut_ptr(),
                out_valid.as_mut_ptr(),
                &mut error
            ),
            0
        );
        assert_eq!(
            CStr::from_ptr(error).to_str().unwrap(),
            "result range out of bounds"
        );
        splicade_error_free(error);
        splicade_result_free(result);
        splicade_inputs_free(inputs);
        splicade_query_free(query);
    }
}
