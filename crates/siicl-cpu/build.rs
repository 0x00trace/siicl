//! Builds siicl's C interface to dynarmic (native/) as a static library with CMake, and links it
//! into the crate with dynarmic and the libraries that dynarmic bundles.
//!
//! The build needs the submodule native/dynarmic (`git submodule update --init native/dynarmic`),
//! CMake, a C++ compiler and Boost's headers (pacman packages cmake and boost); Ninja is used when
//! it is installed. For x86_64-pc-windows-gnu on Linux it cross-compiles with MinGW-w64, as
//! native/cmake/mingw-w64.cmake says. dynarmic is always built optimized: its debug build runs
//! guest code many times slower.

use std::env;
use std::path::PathBuf;
use std::process::Command;

/// The static libraries, in the order the linker needs them: each before the ones it uses.
const LIBRARIES: [(&str, &str); 6] = [
    ("", "siicl_dynarmic"),
    ("dynarmic/src/dynarmic", "dynarmic"),
    ("dynarmic/externals/mcl/src", "mcl"),
    ("dynarmic/externals/fmt", "fmt"),
    ("dynarmic/externals/zydis", "Zydis"),
    ("dynarmic/externals/zydis/zycore", "Zycore"),
];

fn main() {
    let manifest =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let native = manifest.join("../../native");
    for name in [
        "CMakeLists.txt",
        "siicl_dynarmic.cpp",
        "siicl_dynarmic.h",
        "cmake",
        "dynarmic",
    ] {
        println!("cargo:rerun-if-changed={}", native.join(name).display());
    }
    if !native.join("dynarmic/CMakeLists.txt").is_file() {
        panic!("native/dynarmic is empty: run `git submodule update --init native/dynarmic`");
    }

    let target = env::var("TARGET").expect("cargo sets TARGET");
    let host = env::var("HOST").expect("cargo sets HOST");
    let mut config = cmake::Config::new(&native);
    config
        .profile("Release")
        .define("SIICL_STATIC", "ON")
        .build_target("siicl_dynarmic");
    if target.ends_with("-windows-gnu") && !host.contains("windows") {
        config.define("CMAKE_TOOLCHAIN_FILE", native.join("cmake/mingw-w64.cmake"));
    }
    if has_ninja() {
        config.generator("Ninja");
    }
    let build = config.build().join("build");

    for (folder, name) in LIBRARIES {
        let folder = build.join(folder);
        if !folder.join(format!("lib{name}.a")).is_file()
            && !folder.join(format!("{name}.lib")).is_file()
        {
            panic!(
                "the CMake build made no library {name} in {}",
                folder.display()
            );
        }
        println!("cargo:rustc-link-search=native={}", folder.display());
        println!("cargo:rustc-link-lib=static={name}");
    }
    link_cpp_runtime(&target);
}

/// The C++ runtime and the atomics library that dynarmic needs. On Windows they are linked in
/// statically, so that siicl.exe needs no MinGW DLL beside it.
fn link_cpp_runtime(target: &str) {
    if target.ends_with("-windows-gnu") {
        println!("cargo:rustc-link-lib=static:-bundle,+verbatim=libstdc++.a");
        println!("cargo:rustc-link-lib=static:-bundle,+verbatim=libatomic.a");
    } else if target.contains("-linux-") {
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=atomic");
    } else {
        panic!("siicl-cpu builds for Linux and for Windows with MinGW, not for {target}");
    }
}

fn has_ninja() -> bool {
    Command::new("ninja")
        .arg("--version")
        .output()
        .is_ok_and(|out| out.status.success())
}
