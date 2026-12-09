//! Build script for gzippy.
//!
//! gzippy uses only statically-linked dependencies for safe distribution:
//! - libdeflate (via libdeflater crate) - statically linked, highly optimized
//! - zlib-ng (via flate2 with zlib-ng feature) - statically linked
//!
//! Zopfli was previously linked as a vendored C library; since the
//! pure-Rust port at `src/compress/deflate/parse/ultra` reached parity
//! the C build is gone for production.
//!
//! The `oracle` cargo feature opts back into compiling
//! `vendor/zopfli/src/zopfli/*.c` (gated to test builds only) so the
//! Phase 11.2 corpus oracle can compare the `parse/ultra` port's output
//! to the C reference byte-for-byte. See
//! `src/compress/deflate/parse/ultra/oracle_tests.rs`.
//!
//! Note: ISA-L FFI was attempted but the complex struct layout (200KB+ with
//! nested Huffman tables) makes Rust FFI difficult. Since ISA-L uses pure C
//! fallback on ARM anyway, libdeflate is the pragmatic choice.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=scripts/pre-commit");
    println!("cargo:rerun-if-changed=scripts/pre-push");
    println!("cargo:rerun-if-changed=scripts/commit-msg");
    install_git_hooks();

    emit_parallel_sm_cfgs();

    if std::env::var("CARGO_FEATURE_ORACLE").is_ok() {
        build_zopfli_oracle();
    }

    if std::env::var("CARGO_FEATURE_FFI_ANCHOR").is_ok() {
        build_ffi_anchor();
    }
}

/// CONFIDENCE-AUDIT bench anchor (2026-12-08). cc-builds the external C
/// competitors — zlib 1.3.1 and miniz 3.0.2 (the depth-1 submodules under
/// `external/`) — as one static library that ONLY
/// `examples/confidence_grid.rs` (gated `required-features = ["ffi-anchor"]`)
/// links. isa-l is compiled by the vendored isal-sys under the same feature
/// (`vendor/isal-rs/isal-sys`); libdeflate arrives via `libdeflater`.
///
/// BENCH-ONLY guarantee: no `src/**` file references symbols from these
/// libraries, the feature changes no production cfg, and the default / lint
/// builds never compile these files. The audit receipt
/// (`study/confidence-audit-gzippy.md`) is the only consumer.
fn build_ffi_anchor() {
    for (dir, file) in [("external/zlib", "zlib.h"), ("external/miniz", "miniz.h")] {
        if !std::path::Path::new(&format!("{dir}/{file}")).exists() {
            panic!(
                "[ffi-anchor] {dir} is not initialized — run \
                 `git submodule update --init external/zlib external/miniz` \
                 before `cargo build --features ffi-anchor`"
            );
        }
    }
    println!("cargo:rerun-if-changed=external/zlib");
    println!("cargo:rerun-if-changed=external/miniz");
    // miniz 3.0.2 generates miniz_export.h via CMake's
    // GenerateExportHeader; for a static, non-visibility build MINIZ_EXPORT
    // is empty. Emit the equivalent header into OUT_DIR (NOT into the
    // submodule — vendor trails stay clean).
    let out_dir = std::env::var("OUT_DIR").unwrap();
    std::fs::write(
        format!("{out_dir}/miniz_export.h"),
        "#ifndef MINIZ_EXPORT_H\n#define MINIZ_EXPORT_H\n/* static build: default visibility */\n#ifndef MINIZ_EXPORT\n#define MINIZ_EXPORT\n#endif\n#endif\n",
    )
    .unwrap();
    let mut build = cc::Build::new();
    if cfg!(target_os = "macos") && std::path::Path::new("/usr/bin/ar").exists() {
        build.archiver("/usr/bin/ar");
    }
    build
        .include("external/zlib")
        .include(out_dir)
        // zlib 1.3.1 lib sources (its own Makefile list, minus the libz that
        // tests build): all 15 files, so gz* the competitors' gzread-style
        // paths also link if a later grid needs them.
        .opt_level(3)
        .warnings(false)
        .file("external/zlib/adler32.c")
        .file("external/zlib/compress.c")
        .file("external/zlib/crc32.c")
        .file("external/zlib/deflate.c")
        .file("external/zlib/gzclose.c")
        .file("external/zlib/gzlib.c")
        .file("external/zlib/gzread.c")
        .file("external/zlib/gzwrite.c")
        .file("external/zlib/infback.c")
        .file("external/zlib/inffast.c")
        .file("external/zlib/inflate.c")
        .file("external/zlib/inftrees.c")
        .file("external/zlib/trees.c")
        .file("external/zlib/uncompr.c")
        .file("external/zlib/zutil.c")
        // deflate64 (method 9) decode reference: zlib contrib infback9. The
        // ONLY audited vendor shipping any deflate64 decoder.
        .file("external/zlib/contrib/infback9/infback9.c")
        .file("external/zlib/contrib/infback9/inftree9.c")
        // miniz compiles as its own namespace: without this define it emits
        // `deflate`/`inflate`/`crc32`/... names that collide with zlib 1.3.1
        // in the same static lib. With it, every symbol is `mz_*`.
        .define("MINIZ_NO_ZLIB_COMPATIBLE_NAMES", "1")
        .file("external/miniz/miniz.c")
        // miniz 3.0.2 is multi-file: the tdef (deflate) and tinfl (inflate)
        // one-shot engines are their own translation units.
        .file("external/miniz/miniz_tdef.c")
        .file("external/miniz/miniz_tinfl.c")
        .compile("ffi_anchor");
    // isa-l (aarch64 .S) and zlib-ng (its own NEON source) both export a
    // global `adler32_neon` with an identical ABI and the same standardized
    // adler32 semantics; keeping one definition at link resolves the
    // duplicate without patching either vendor. Bench-only: the flag is
    // only ever emitted under this feature, never on a production build.
    println!("cargo:rustc-link-arg=-Wl,--allow-multiple-definition");
}

/// Emit the compile-time `cfg` aliases that gate the parallel single-member
/// decode pipeline. Centralizing the predicate here (instead of repeating a
/// multi-clause `all(...)` at ~140 call sites) makes the architecture/feature
/// matrix auditable in ONE place — the exact concern raised in the arm64
/// enablement task ("the cfg generalization must not silently drop a needed
/// gate or mis-route").
///
/// Two aliases:
///
/// * `parallel_sm` — the whole chunked parallel-SM orchestration
///   (chunk_fetcher / chunk_decode / inflate_wrapper / sm_driver / …) is
///   compiled in. True when EITHER:
///     - `x86_64` with `isal-compression` OR `pure-rust-inflate`
///       (x86 historically ran ISA-L; `pure-rust-inflate` is the
///       C-FFI-free path), OR
///     - `aarch64` with `pure-rust-inflate` (NEW: the pure-Rust inner
///       decoder compiles + runs natively on arm64; ISA-L's C library is
///       x86-only and is intentionally NOT required here).
///
/// * `pure_inflate_decode` — the pure-Rust inner decode wrapper
///   (`Inflate<Clean, Generic, Streaming>`) is the active decoder. True on
///   `x86_64` or `aarch64` when `pure-rust-inflate` is enabled. This is the
///   subset of `parallel_sm` that previously read
///   `all(target_arch = "x86_64", feature = "pure-rust-inflate")`.
///
/// Anything that genuinely needs the ISA-L **C** library stays gated on
/// `all(feature = "isal-compression", target_arch = "x86_64")` and is NOT
/// covered by these aliases.
fn emit_parallel_sm_cfgs() {
    // Declare the custom cfgs so `--cfg`/`cfg!()` uses don't trip the
    // `unexpected_cfgs` lint (required since Rust 1.80).
    println!("cargo::rustc-check-cfg=cfg(parallel_sm)");
    println!("cargo::rustc-check-cfg=cfg(pure_inflate_decode)");
    println!("cargo::rustc-check-cfg=cfg(asm_kernel)");

    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let is_x86_64 = arch == "x86_64";
    let is_aarch64 = arch == "aarch64";

    // Cargo exposes enabled features as CARGO_FEATURE_<NAME> (uppercased,
    // `-` → `_`).
    let has_pure_rust_inflate = std::env::var_os("CARGO_FEATURE_PURE_RUST_INFLATE").is_some();

    // The single-member parallel decode (the rapidgzip-shaped path) exists in
    // EXACTLY ONE config: pure-Rust. `isal-compression` only keeps the ISA-L
    // *compression* backend; it does NOT enable any production decode. So the
    // parallel decode is always the pure-Rust decoder, and
    // `pure_inflate_decode == parallel_sm`.
    let parallel_sm = (is_x86_64 || is_aarch64) && has_pure_rust_inflate;
    let pure_inflate_decode = parallel_sm;

    if parallel_sm {
        println!("cargo::rustc-cfg=parallel_sm");
    }
    if pure_inflate_decode {
        println!("cargo::rustc-cfg=pure_inflate_decode");
    }

    // `asm_kernel` — the whole-fast-loop x86_64 `asm!` region in
    // `parallel/asm_kernel.rs` is compiled in and dispatched to. Requires the
    // `asm-kernel` feature AND x86_64 AND **Linux**: the asm region names 15
    // general-purpose registers, which allocates on Linux (rbp is available)
    // but NOT on Darwin, where the frame pointer is reserved — an
    // x86_64-apple-darwin build dies with "inline assembly requires more
    // registers than available". Linux x86_64 is also the only platform the
    // kernel was ever measured/shipped on; every other target takes the
    // byte-identical pure-Rust fast loop.
    let has_asm_kernel_feature = std::env::var_os("CARGO_FEATURE_ASM_KERNEL").is_some();
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let asm_kernel = has_asm_kernel_feature && is_x86_64 && target_os == "linux";
    if asm_kernel {
        println!("cargo::rustc-cfg=asm_kernel");
    }

    // BUILD_FLAVOR: compile-time &'static str consumed by `env!("BUILD_FLAVOR")`.
    //   "parallel-sm+pure"  — parallel_sm (gzippy-native / pure-rust-inflate, the
    //                         pure-Rust DEFLATE engine, x86_64 + aarch64). The product.
    //   "legacy-serial"     — no parallel_sm (a bare no-feature build). NOT the
    //                         product and no longer a working decode build (the
    //                         legacy C-FFI one-shot decode path was removed); a
    //                         `cargo::warning` is emitted below.
    let base = if parallel_sm {
        "parallel-sm+pure"
    } else {
        "legacy-serial"
    };

    // INSTRUMENTATION MUST BE VISIBLE IN THE BINARY'S OWN IDENTITY.
    //
    // CLAUDE.md: "a tuned/instrumented build is 1.17x slower — never quote one against a
    // rival", and hard stop #7: "a measurement from an unidentified binary is not a
    // measurement." Both were enforced only by PROSE — BUILD_FLAVOR distinguished
    // parallel-sm from legacy-serial and said NOTHING about instrumentation, so
    // `gzippy --version` was byte-identical between a vanilla build and one carrying
    // anatomy counters. Nothing downstream could tell them apart, and the campaign's
    // wall wrapper cannot guard what the binary will not admit.
    //
    // These four features compile counters and timers into the hot loops. Any of them
    // makes a wall number un-quotable against a rival, so the binary now names them and
    // `scripts/campaign/board-wall.sh` refuses to measure when the marker is present.
    let instrumented: Vec<&str> = [
        ("CARGO_FEATURE_ANATOMY_COUNTERS", "anatomy-counters"),
        ("CARGO_FEATURE_ANATOMY_WALL", "anatomy-wall"),
        ("CARGO_FEATURE_L1_TUNE", "l1-tune"),
        ("CARGO_FEATURE_L3_TUNE", "l3-tune"),
        ("CARGO_FEATURE_LADDER_TUNE", "ladder-tune"),
        ("CARGO_FEATURE_EXACT_HUFFMAN", "exact-huffman"),
    ]
    .iter()
    .filter(|(var, _)| std::env::var_os(var).is_some())
    .map(|(_, name)| *name)
    .collect();

    // The literal `INSTRUMENTED` is the token consumers grep for. Keep it in sync with
    // scripts/campaign/board-wall.sh, which names this file as its counterpart.
    let flavor = if instrumented.is_empty() {
        base.to_string()
    } else {
        format!("{base}+INSTRUMENTED({})", instrumented.join(","))
    };
    println!("cargo::rustc-env=BUILD_FLAVOR={flavor}");

    if !parallel_sm {
        println!(
            "cargo::warning=building without the pure-Rust parallel decoder (no parallel_sm) — \
             this build has NO working decode path. \
             Use the default build or `--no-default-features --features gzippy-native`."
        );
    }
}

fn build_zopfli_oracle() {
    let dir = "vendor/zopfli/src/zopfli";
    if !std::path::Path::new(&format!("{}/zopfli.h", dir)).exists() {
        panic!(
            "[oracle] vendor/zopfli is not initialized — run `git submodule \
             update --init vendor/zopfli` before `cargo test --features oracle`"
        );
    }
    println!("cargo:rerun-if-changed={}", dir);
    let mut build = cc::Build::new();
    // macOS: force the system `ar` so `cc` doesn't pick up GNU `ar` from
    // Homebrew, which emits archives the system linker can't read
    // ("ld: archive member '/' not a mach-o file").
    if cfg!(target_os = "macos") && std::path::Path::new("/usr/bin/ar").exists() {
        build.archiver("/usr/bin/ar");
    }
    build
        .include(dir)
        .file(format!("{}/blocksplitter.c", dir))
        .file(format!("{}/cache.c", dir))
        .file(format!("{}/deflate.c", dir))
        .file(format!("{}/gzip_container.c", dir))
        .file(format!("{}/hash.c", dir))
        .file(format!("{}/katajainen.c", dir))
        .file(format!("{}/lz77.c", dir))
        .file(format!("{}/squeeze.c", dir))
        .file(format!("{}/tree.c", dir))
        .file(format!("{}/util.c", dir))
        .file(format!("{}/zlib_container.c", dir))
        .file(format!("{}/zopfli_lib.c", dir))
        .opt_level(2)
        .warnings(false)
        .compile("zopfli_oracle");
}

fn install_git_hooks() {
    // Install only into gzippy's OWN checkout. A build script runs for every
    // consumer — a copied/vendored source tree inside another repository, a
    // path dependency, a build run from another repo's hook (GIT_DIR
    // exported) — and `git rev-parse` there resolves to the ENCLOSING repo,
    // whose pre-commit/pre-push/commit-msg this used to overwrite (external
    // report against 1.0.0, reproduced). Three conditions, all required:
    //   * cargo is building gzippy itself (CARGO_PRIMARY_PACKAGE), not as a dep;
    //   * no GIT_DIR/GIT_WORK_TREE override is in effect;
    //   * the repo's top level IS this package directory, and the effective
    //     hooks dir lies inside that repo's git dir — so a global/system
    //     `core.hooksPath` shared by every repo is never written.
    // Resolved via git itself, which also works from a linked worktree
    // (where `.git` is a file) — the old literal `.git/hooks` installed
    // nothing there.
    if std::env::var_os("CARGO_PRIMARY_PACKAGE").is_none()
        || std::env::var_os("GIT_DIR").is_some()
        || std::env::var_os("GIT_WORK_TREE").is_some()
    {
        return;
    }
    let git = |args: &[&str]| -> Option<std::path::PathBuf> {
        let o = std::process::Command::new("git").args(args).output().ok()?;
        if !o.status.success() {
            return None;
        }
        let p = std::path::PathBuf::from(String::from_utf8_lossy(&o.stdout).trim().to_string());
        std::fs::canonicalize(p).ok()
    };
    let Some(manifest_dir) =
        std::env::var_os("CARGO_MANIFEST_DIR").and_then(|d| std::fs::canonicalize(d).ok())
    else {
        return;
    };
    let (Some(top), Some(common)) = (
        git(&["rev-parse", "--show-toplevel"]),
        git(&["rev-parse", "--git-common-dir"]),
    ) else {
        return; // not a git checkout, or git unavailable
    };
    if top != manifest_dir {
        return;
    }
    // `--git-path hooks` may name a directory that does not exist yet, so
    // canonicalize its parent (always present: the git dir, or the
    // core.hooksPath parent) and re-attach the last component.
    let Some(hooks_dir) = std::process::Command::new("git")
        .args(["rev-parse", "--git-path", "hooks"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| {
            let p = std::path::PathBuf::from(String::from_utf8_lossy(&o.stdout).trim().to_string());
            Some(
                std::fs::canonicalize(p.parent()?)
                    .ok()?
                    .join(p.file_name()?),
            )
        })
    else {
        return;
    };
    if !hooks_dir.starts_with(&common) {
        return; // core.hooksPath points outside this repo
    }
    if std::fs::create_dir_all(&hooks_dir).is_err() {
        return;
    }
    install_hook("scripts/pre-commit", &hooks_dir.join("pre-commit"));
    install_hook("scripts/pre-push", &hooks_dir.join("pre-push"));
    install_hook("scripts/commit-msg", &hooks_dir.join("commit-msg"));
}

fn install_hook(src: &str, dst: &std::path::Path) {
    let src = std::path::Path::new(src);

    if !src.exists() {
        return;
    }

    // Compare content, not mtime: a worktree checkout gives tracked
    // files arbitrary timestamps, so an mtime heuristic can leave a
    // stale hook installed. Rewrite whenever the bytes differ.
    let Ok(content) = std::fs::read(src) else {
        return;
    };
    if std::fs::read(dst).map(|d| d == content).unwrap_or(false) {
        return;
    }
    if std::fs::write(dst, &content).is_err() {
        println!("cargo:warning=could not install git hook {}", dst.display());
        return;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(dst, std::fs::Permissions::from_mode(0o755));
    }
}
