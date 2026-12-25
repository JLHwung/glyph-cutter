//! Checks and link options the native libraries need.

use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CFLAGS");
    keep_the_jpeg_libraries_apart();
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        link_the_clang_runtime();
    }
}

/// Refuses a build in which MuPDF's libjpeg and libjpeg-turbo would share their function names. Such a
/// program links on macOS, and then fails on every JPEG.
fn keep_the_jpeg_libraries_apart() {
    const SWITCH: &str = "FZ_HIDE_INTERNAL_JPEG";
    let pdf = std::env::var_os("CARGO_FEATURE_PDF").is_some();
    if pdf && !std::env::var("CFLAGS").unwrap_or_default().contains(SWITCH) {
        println!(
            "cargo:error=CFLAGS lacks -D{SWITCH}, which keeps MuPDF's libjpeg apart from libjpeg-turbo. Build \
             in this crate's directory, set CFLAGS=-D{SWITCH}, or leave PDF input out: --no-default-features"
        );
        std::process::exit(1);
    }
}

/// ONNX Runtime asks clang's runtime for the version of macOS, and rustc does not link that library.
fn link_the_clang_runtime() {
    let Ok(found) = Command::new("clang").arg("--print-resource-dir").output() else {
        return;
    };
    let directory = Path::new(String::from_utf8_lossy(&found.stdout).trim()).join("lib/darwin");
    if directory.join("libclang_rt.osx.a").is_file() {
        println!("cargo:rustc-link-search=native={}", directory.display());
        println!("cargo:rustc-link-lib=static=clang_rt.osx");
    }
}
