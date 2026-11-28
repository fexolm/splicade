use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

fn run(command: &mut Command) {
    let status = command
        .status()
        .unwrap_or_else(|error| panic!("failed to start {command:?}: {error}"));
    assert!(status.success(), "{command:?} failed with {status}");
}

fn cmake_option(name: &str, value: &Path) -> std::ffi::OsString {
    let mut option = std::ffi::OsString::from(format!("-D{name}="));
    option.push(value);
    option
}

fn duckdb_commit(source: &Path, revision: &str) -> Vec<u8> {
    let result = Command::new("git")
        .arg("-C")
        .arg(source)
        .args(["rev-parse", "--verify", revision])
        .output()
        .expect("run Git to verify the DuckDB source version");
    assert!(
        result.status.success(),
        "could not resolve {revision} in the DuckDB checkout"
    );
    result.stdout
}

fn main() {
    for input in [
        "CMakeLists.txt",
        "extension_config.cmake",
        "src",
        "../Cargo.toml",
        "../splicade",
        "../splicade-ffi",
    ] {
        println!("cargo:rerun-if-changed={input}");
    }
    for variable in [
        "SPLICADE_DUCKDB_SOURCE",
        "CMAKE_GENERATOR",
        "CMAKE_BUILD_PARALLEL_LEVEL",
    ] {
        println!("cargo:rerun-if-env-changed={variable}");
    }
    let source = PathBuf::from(
        env::var_os("SPLICADE_DUCKDB_SOURCE")
            .expect("set SPLICADE_DUCKDB_SOURCE to a DuckDB v1.4.4 source checkout"),
    )
    .canonicalize()
    .expect("find DuckDB source");
    // CMake on Windows requires ordinary drive paths.
    let source = PathBuf::from(source.to_string_lossy().trim_start_matches(r"\\?\"));
    assert!(
        source.join("src/include/duckdb.hpp").is_file(),
        "expected a full DuckDB v1.4.4 checkout"
    );
    println!(
        "cargo:rerun-if-changed={}",
        source.join(".git/HEAD").display()
    );
    assert_eq!(
        duckdb_commit(&source, "HEAD"),
        duckdb_commit(&source, "refs/tags/v1.4.4^{commit}"),
        "the DuckDB source must be checked out at v1.4.4"
    );
    let target = env::var("TARGET").unwrap();
    let host = env::var("HOST").unwrap();
    assert!(
        target == host,
        "cross-compiling the DuckDB extension is not supported"
    );
    let windows = target == "x86_64-pc-windows-msvc";
    assert!(
        windows || target == "x86_64-unknown-linux-gnu",
        "unsupported DuckDB extension target {target}"
    );

    let extension = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let rust = out.join("rust");
    let build = out.join("duckdb");
    let cli = cfg!(feature = "integration-tests");

    // An independent target directory keeps the nested build separate from
    // the outer Cargo invocation. Compile one release static library for CMake.
    run(Command::new(env::var_os("CARGO").unwrap())
        .current_dir(extension.parent().unwrap())
        .args([
            "build",
            "-p",
            "splicade-ffi",
            "--release",
            "--lib",
            "--target",
        ])
        .arg(&target)
        .arg("--target-dir")
        .arg(&rust));
    let staticlib = rust.join(&target).join("release").join(if windows {
        "splicade_ffi.lib"
    } else {
        "libsplicade_ffi.a"
    });
    run(Command::new("cmake")
        .arg("-S")
        .arg(&source)
        .arg("-B")
        .arg(&build)
        .args([
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_UNITTESTS=OFF",
            "-DEXTENSION_STATIC_BUILD=ON",
            "-DOVERRIDE_GIT_DESCRIBE=v1.4.4",
        ])
        .arg(if cli {
            "-DBUILD_SHELL=ON"
        } else {
            "-DBUILD_SHELL=OFF"
        })
        .arg(cmake_option(
            "DUCKDB_EXTENSION_CONFIGS",
            &extension.join("extension_config.cmake"),
        ))
        .arg(cmake_option("SPLICADE_RUST_LIBRARY", &staticlib)));
    let mut command = Command::new("cmake");
    command.arg("--build").arg(&build).args([
        "--config",
        "Release",
        "--target",
        "splicade_loadable_extension",
    ]);
    if env::var_os("CMAKE_BUILD_PARALLEL_LEVEL").is_none() {
        command.env("CMAKE_BUILD_PARALLEL_LEVEL", "2");
    }
    if cli {
        command.arg("shell");
    }
    run(&mut command);

    let artifact = build.join("extension/splicade/splicade.duckdb_extension");
    assert!(
        artifact.is_file(),
        "missing DuckDB extension at {}",
        artifact.display()
    );
    println!(
        "cargo:rustc-env=SPLICADE_DUCKDB_EXTENSION={}",
        artifact.display()
    );
    if cli {
        let executable = if windows { "duckdb.exe" } else { "duckdb" };
        let cli = [
            build.join(executable),
            build.join("Release").join(executable),
            build.join("tools/shell").join(executable),
            build.join("tools/shell/Release").join(executable),
        ]
        .into_iter()
        .find(|path| path.is_file())
        .expect("could not find the DuckDB CLI");
        println!("cargo:rustc-env=SPLICADE_DUCKDB_CLI={}", cli.display());
    }
}
