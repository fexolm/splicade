use std::{
    io::Write,
    process::{Command, Output, Stdio},
};

const CLI: &str = env!("SPLICADE_DUCKDB_CLI");

fn run(mode: &str, query: &str) -> Output {
    let extension = splicade_duckdb::EXTENSION_PATH
        .replace('\\', "/")
        .replace('\'', "''");
    let sql = format!(
        ".bail on\n.mode csv\n.headers off\n\
         CREATE TABLE left_rows AS SELECT (i % 4 - 2)::INTEGER AS k, i::INTEGER AS payload, \
           (i % 7)::INTEGER AS cutoff FROM range(5000) AS r(i);\n\
         CREATE TABLE right_rows (k INTEGER, amount INTEGER);\n\
         INSERT INTO right_rows VALUES (-2, -8), (-2, 1), (-1, NULL), (0, 9), (NULL, 100);\n\
         LOAD '{extension}';\nSET splicade_mode = '{mode}';\n{query}\n"
    );
    let mut child = Command::new(CLI)
        .args(["-unsigned", "-batch"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start DuckDB");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(sql.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn success(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .unwrap()
        .replace("\r\n", "\n")
}

#[test]
fn replaces_the_entire_select_and_matches_duckdb() {
    let query = "SELECT l.k, count(*) AS n, sum(r.amount + 1) AS total, \
                 min(l.payload), max(l.payload) \
                 FROM left_rows l JOIN right_rows r USING(k) \
                 WHERE l.payload > l.cutoff GROUP BY l.k ORDER BY l.k;";
    let native = success(run("off", query));
    let splicade = success(run("strict", query));
    assert_eq!(splicade, native);
    assert!(splicade.contains("-2,"));
    let explain = success(run("strict", &format!("EXPLAIN {query}")));
    assert!(
        explain.contains("SPLICADE (") && explain.contains(" kernels)"),
        "{explain}"
    );
}

#[test]
fn handles_multiple_source_and_result_chunks() {
    let query = "SELECT i + 2 FROM range(5000) AS r(i) WHERE i >= 1023 ORDER BY i DESC;";
    let expected = success(run("off", query));
    let actual = success(run("strict", query));
    assert_eq!(actual, expected);
    assert_eq!(actual.lines().count(), 3977);
}

#[test]
fn diagnoses_unsupported_queries_in_strict_mode_and_uses_duckdb_in_auto() {
    let query = "SELECT 'duckdb';";
    let output = run("strict", query);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("not supported"));
    assert_eq!(success(run("auto", query)), "duckdb\n");
}

#[test]
fn preserves_empty_aggregation_and_projected_constants() {
    let query = "SELECT count(amount), sum(amount) FROM right_rows WHERE false; SELECT 42;";
    assert_eq!(success(run("strict", query)), success(run("off", query)));
}
