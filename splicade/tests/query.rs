use splicade::{
    Aggregate, AggregateOp, Batch, BinaryOp, Column, DataType, Error, Expr, Plan, Query, SortKey,
};

fn scan(source: usize, schema: &[DataType]) -> Box<Plan> {
    Box::new(Plan::Scan {
        source,
        schema: schema.to_vec(),
    })
}

fn col(index: usize) -> Expr {
    Expr::Column { index }
}

fn literal(ty: DataType, value: i64) -> Expr {
    Expr::Literal {
        ty,
        value: Some(value),
    }
}

fn binary(kind: BinaryOp, left: Expr, right: Expr) -> Expr {
    Expr::Binary {
        kind,
        left: Box::new(left),
        right: Box::new(right),
    }
}

fn batch(columns: &[(DataType, &[Option<i128>])]) -> Batch {
    Batch::new(
        columns[0].1.len(),
        columns
            .iter()
            .map(|(ty, values)| Column::new(*ty, values.to_vec()).unwrap())
            .collect(),
    )
    .unwrap()
}

#[test]
fn fuses_filter_project_and_nested_filter_in_evaluation_order() {
    use DataType::I32;
    let plan = Plan::Filter {
        input: Box::new(Plan::Project {
            input: Box::new(Plan::Filter {
                input: scan(0, &[I32, I32]),
                predicate: binary(BinaryOp::Lt, col(1), literal(I32, i32::MAX.into())),
            }),
            expressions: vec![col(0), binary(BinaryOp::Add, col(1), literal(I32, 1))],
        }),
        predicate: binary(BinaryOp::Gt, col(1), literal(I32, 0)),
    };
    let query = Query::compile(&plan).unwrap();
    assert_eq!(query.fused_kernels(), 1);
    let input = batch(&[
        (I32, &[Some(1), Some(2), Some(3), Some(4)]),
        (I32, &[Some(i32::MAX.into()), None, Some(41), Some(-2)]),
    ]);
    let expected = batch(&[(I32, &[Some(3)]), (I32, &[Some(42)])]);
    for _ in 0..2 {
        assert_eq!(
            query.execute(std::slice::from_ref(&input)).unwrap(),
            expected
        );
    }
}

#[test]
fn catches_wide_overflow_and_narrow_cast_without_evaluating_null_arithmetic() {
    use DataType::{I8, I64};
    let plan = Plan::Project {
        input: scan(0, &[I64, I64]),
        expressions: vec![binary(BinaryOp::Mul, col(0), col(1))],
    };
    let query = Query::compile(&plan).unwrap();
    let overflowing = batch(&[
        (I64, &[Some(4_611_686_018_427_387_904)]),
        (I64, &[Some(-6)]),
    ]);
    assert!(matches!(
        query.execute(&[overflowing]),
        Err(Error::Overflow)
    ));
    let nullable = batch(&[(I64, &[Some(4_611_686_018_427_387_904)]), (I64, &[None])]);
    assert_eq!(
        query.execute(&[nullable]).unwrap(),
        batch(&[(I64, &[None])])
    );

    let cast = Query::compile(&Plan::Project {
        input: scan(0, &[I64]),
        expressions: vec![Expr::Cast {
            ty: I8,
            input: Box::new(col(0)),
        }],
    })
    .unwrap();
    assert!(matches!(
        cast.execute(&[batch(&[(I64, &[Some(128)])])]),
        Err(Error::Overflow)
    ));
}

#[test]
fn joins_composite_keys_and_materializes_groups_before_wide_projection() {
    use DataType::{I32, I64, I128};
    let plan = Plan::Project {
        input: Box::new(Plan::Sort {
            input: Box::new(Plan::Aggregate {
                input: Box::new(Plan::InnerJoin {
                    left: scan(0, &[I32, I32, I32]),
                    right: scan(1, &[I32, I32, I32]),
                    keys: vec![[0, 0], [1, 1]],
                }),
                groups: vec![2],
                aggregates: vec![
                    Aggregate {
                        op: AggregateOp::Count,
                        column: None,
                    },
                    Aggregate {
                        op: AggregateOp::Sum,
                        column: Some(5),
                    },
                ],
            }),
            keys: vec![SortKey {
                column: 0,
                descending: false,
                nulls_first: false,
            }],
        }),
        expressions: vec![col(2), col(0), col(1)],
    };
    let left = batch(&[
        (I32, &[Some(7), Some(7), Some(7), None]),
        (I32, &[Some(1), Some(1), Some(2), Some(1)]),
        (I32, &[Some(8), None, Some(9), Some(10)]),
    ]);
    let right = batch(&[
        (I32, &[Some(7), Some(7), Some(7), None]),
        (I32, &[Some(1), Some(1), Some(2), Some(1)]),
        (I32, &[Some(-7), Some(2), None, Some(100)]),
    ]);
    let expected = batch(&[
        (I128, &[Some(-5), None, Some(-5)]),
        (I32, &[Some(8), Some(9), None]),
        (I64, &[Some(2), Some(1), Some(2)]),
    ]);
    assert_eq!(
        Query::compile(&plan)
            .unwrap()
            .execute(&[left, right])
            .unwrap(),
        expected
    );
}

#[test]
fn global_aggregate_produces_one_row_on_empty_input() {
    use DataType::{I32, I64, I128};
    let query = Query::compile(&Plan::Aggregate {
        input: scan(0, &[I32]),
        groups: vec![],
        aggregates: vec![
            Aggregate {
                op: AggregateOp::Count,
                column: None,
            },
            Aggregate {
                op: AggregateOp::Count,
                column: Some(0),
            },
            Aggregate {
                op: AggregateOp::Sum,
                column: Some(0),
            },
        ],
    })
    .unwrap();
    assert_eq!(
        query.execute(&[batch(&[(I32, &[])])]).unwrap(),
        batch(&[(I64, &[Some(0)]), (I64, &[Some(0)]), (I128, &[None])]),
    );
}

#[test]
fn filters_and_compacts_across_chunk_boundaries() {
    use DataType::I64;
    let query = Query::compile(&Plan::Filter {
        input: scan(0, &[I64]),
        predicate: binary(BinaryOp::Ge, col(0), literal(I64, 1023)),
    })
    .unwrap();
    let values = (0..4099).map(Some).collect::<Vec<_>>();
    assert_eq!(
        query.execute(&[batch(&[(I64, &values)])]).unwrap(),
        batch(&[(I64, &values[1023..])]),
    );
}
