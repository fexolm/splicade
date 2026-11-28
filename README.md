# Splicade

Splicade runs columnar query plans using [Splice](https://github.com/fexolm/splice). It includes a Rust engine, a C ABI, and a DuckDB extension.

| Crate | Role |
| --- | --- |
| `splicade` | Typed plans, columnar batches, pipeline compilation, and execution |
| `splicade-ffi` | C static and dynamic libraries with the public header at `splicade-ffi/include/splicade.h` |
| `splicade-duckdb` | C++ optimizer extension for DuckDB v1.4.4, built through Cargo |

`Query::compile` lowers a plan into a dependency graph. Consecutive filters and projections become one Splice/Lancy JIT kernel, specialized at query compilation time using a `#[comptime]` program. A compiled query can run against new input batches without recompiling. Hash build produces the index used by hash probe. Hash aggregation, sorting, and distinct also materialize state before producing output. Hash build, probe, and aggregation currently use the Rust executor. This implementation materializes source and intermediate batches in memory.

The engine supports nullable booleans and integers, column and constant expressions, comparisons, boolean operators, narrow integer casts and checked addition, subtraction, and multiplication. Plans include scans, filters, projections, composite inner equijoins, grouping, `COUNT`, `SUM`, `MIN`, `MAX`, sort, limits, distinct and unions. `SUM` produces a 128-bit integer. Operations on 128-bit expressions are currently limited to passing through columns and using them in stateful operators.

## DuckDB

Install Rust 1.94 or later, Git, CMake, and a C++ toolchain. Use the same DuckDB v1.4.4 release for the source checkout and the host that loads the extension. The build supports x86-64 Linux with GNU tooling and Windows with MSVC.

```sh
git clone --branch v1.4.4 --depth 1 https://github.com/duckdb/duckdb.git duckdb
SPLICADE_DUCKDB_SOURCE="$PWD/duckdb" cargo build -p splicade-duckdb --release
```

In PowerShell set `$env:SPLICADE_DUCKDB_SOURCE = (Resolve-Path duckdb).Path` before running Cargo. The Cargo artifact is under `target/release/build/splicade-duckdb-*/out/duckdb/extension/splicade/splicade.duckdb_extension`. The Rust crate exports the full path as `splicade_duckdb::EXTENSION_PATH`.

Start DuckDB with `duckdb -unsigned` and load the file from its built path.

```sql
LOAD '/absolute/path/to/splicade.duckdb_extension';
SET splicade_mode = 'strict';

EXPLAIN SELECT i + 2 FROM range(5000) AS r(i) WHERE i >= 1023;
SELECT i + 2 FROM range(5000) AS r(i) WHERE i >= 1023 ORDER BY i DESC LIMIT 3;
```

After binding and optimization, the extension replaces a supported SELECT with one Splicade physical operator. DuckDB supplies columnar chunks from native tables or supported range functions in the active transaction, including DuckDB's pushed scan filters. Splicade executes the remaining relational operators and returns DuckDB chunks. `EXPLAIN` shows a `SPLICADE` physical operator and the number of generated kernels.

| `splicade_mode` | Behavior |
| --- | --- |
| `auto` | Splicade handles supported SELECT plans and DuckDB handles unsupported plans. This is the default. |
| `strict` | Unsupported SELECT plans produce a diagnostic. |
| `off` | DuckDB executes all queries. |

The first slice covers integer analytical queries. Floating-point, DECIMAL, string and temporal expressions, outer and non-equality joins, window functions, grouping sets, and external scans are outside the current scope.

## C ABI

Build with `cargo build -p splicade-ffi --release`. Compile a UTF-8 JSON plan using `splicade_query_compile`, append columnar batches using `splicade_inputs_append`, execute, then read the result columns. The public Rust `Plan` and `Expr` types define the JSON structure.

```json
{
  "op": "filter",
  "input": {"op": "scan", "source": 0, "schema": ["i32"]},
  "predicate": {
    "op": "binary",
    "kind": "gt",
    "left": {"op": "column", "index": 0},
    "right": {"op": "literal", "ty": "i32", "value": 10}
  }
}
```

`cargo test --release` runs the engine and C ABI tests. With `SPLICADE_DUCKDB_SOURCE` set, run `cargo test -p splicade-duckdb --features integration-tests --release` to build the matching DuckDB CLI, load the plugin, compare strict-mode results against DuckDB, and verify the replacement in `EXPLAIN`.
