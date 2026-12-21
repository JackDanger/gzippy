# gzippy in Danger

On this branch the [Danger CLI](https://github.com/JackDanger/danger) can build
gzippy with Cargo and rustc, then explore the worker schedules in four
models. Cargo reads the checked-in `.dg` files through explicit module paths.
The separate Rattle port uses the same source files with the `danger` feature.

- **`src/`** keeps gzippy's own code. Where Danger can't yet express something, the code has a
  second form behind the `danger` feature. Only the Rattle port enables that feature.
- **`danger/crates`** replaces the nine crates gzippy depends on, covering only what gzippy calls:
  `memchr`, `memmap2`, `num_cpus`, `core_affinity`, `filetime`, `walkdir`, `libc`,
  `rpmalloc_sys` and `allocator_api2`.
- **`danger/stubs/flate2`** supplies the zlib API used by the compressed-window code.
  Its compressed modes return an unsupported error.
- **`danger/diff`** holds one driver per replaced crate. `scripts/diff.sh` runs each driver on the
  real crate and on the replacement and compares the two.
- **`danger/scripts`** holds the builds, the byte gate and the benchmark.

## Local build and checks

Run these commands at the repository root with Danger and Rust installed.

```sh
danger build --release --locked --bin gzippy
python3 danger/scripts/roundtrip.py target/release/gzippy
danger check
danger test
```

The round-trip check compares both directions with Python gzip using one
and four workers. The model suite includes
deliberately broken variants and checks each module in isolation. Native
memory ordering, the full compression algorithm and I/O remain outside
these models. Use Danger 0.1.19 or newer so `#[path]` loads the same
ordinary Rust helpers as the production build. The [scheduling proofs](../proofs/README.md)
cover arbitrary ring widths, queue order, completion notifications and
predecessor lookup.

## Building with Rattle on Linux

Fetch the dependencies once with `cargo fetch`. The scripts read `cfg-if`, `crc32fast` and the real
crates from Cargo's registry, at the versions `Cargo.lock` pins.

- `RATTLE` names a Rattle compiler.
- `RATTLE_SOURCES` names the Rattle checkout it was built from. The LLVM build also needs that
  checkout's `bazel-bin/library`.

```sh
python3 danger/scripts/port.py --archless target/danger/port
RELEASE=1 danger/scripts/build-rattle.sh target/danger/port target/danger/gzippy-o3
danger/scripts/build-llvm.sh target/danger/port target/danger/gzippy-llvm
cargo build --release --manifest-path target/danger/port/Cargo.toml --features parallel_sm,pure_inflate_decode
```

- **`port.py`** writes the source Danger compiles. `build.dg`'s cfgs (`parallel_sm`,
  `pure_inflate_decode`, `asm_kernel`) become features, because Rattle takes `--feature` but not
  `--cfg`. With `--archless`, every `target_arch` test is false. That drops the
  `core::arch`, `#[target_feature]` and `asm!` code, about 1.5% of gzippy, for its portable
  fallbacks. The generated tree gives Rattle a `main.rs` entry point and
  Rust filenames for the replacement crate roots. Sibling modules keep their
  `.dg` names so each resolves to exactly one file. Use a fork with
  `std::fs::map_file` and `std::os::linux::advise_file` support.
- **The four builds:**
  - `build-rattle.sh` builds with Rattle's own back end. Leave out `RELEASE=1` for a fast,
    checked build.
  - `build-llvm.sh` builds through `mir-llvm` and clang `-O3` for `x86-64-v3`.
  - The `cargo build` line builds the same arch-less source with rustc. That is the speed a Danger
    release build must match.
  - Plain `cargo build --release` at the root is gzippy itself, with its SIMD and `asm!` kernels.

## Checking

```sh
danger/scripts/diff.sh                      # every replaced crate against the real one
danger/scripts/diff.sh memchr walkdir       # some of them
OURS=target/danger/gzippy-o3 danger/scripts/m1-gate.sh
THREADS=16 OURS=target/danger/gzippy-o3 danger/scripts/m1-gate.sh
danger/scripts/bench.sh 5 FILE target/release/gzippy target/danger/gzippy-llvm
```

- **`diff.sh`** builds `danger/diff/CRATE.dg` with rustc against the real crate, and with Rattle
  against `danger/crates/CRATE`. It runs both on the same fixtures and compares their output line
  by line. A crate passes when the outputs are identical, or differ by exactly
  `danger/diff/expected/CRATE.diff`.
  - The fixtures cover edge cases: empty, page-sized and odd files, pipes, directories, links,
    unreadable directories, times before 1970, every `strerror` code, and aligned allocations.
  - No crate has an expected difference.
- **`m1-gate.sh`** is the byte gate for `gzippy -d`, at `-p1` or at `-p$THREADS`. It makes its cases once from
  `test_data`, `corpus/silesia_blocks` and `benchmark_data/silesia.tar.xz`:
  - each file compressed by gzip at `-1`, `-6` and `-9`, and by gzippy at `-6 -p4` and `-1 -p1`;
  - plus two members, trailing garbage, trailing zeros, truncations, a bad CRC, a flipped byte, a
    bare magic, one byte, an empty file, a file that isn't gzip, and a Deflate64 stream.

  For every case it compares `REF` (default `target/release/gzippy`) with `OURS`:
  - what `-d -c -p1` writes, by sha256, with its exit status and stderr;
  - what `-d -p1 -k` leaves on disk, with its mtime and mode.
- **`bench.sh`** interleaves the binaries over `d1`, `d4`, `c1` and `c6`, checks every output in
  round 1, and prints the medians. `FILE.gz` must sit beside `FILE`.

## Source models

List the cases without compiling, or focus on a single model. The JSON
plan contains an argument array named `replay` for each check.

```sh
danger check
danger test --list --json
danger check
danger test --module infra::reorder_window
danger check
danger test --module decompress::parallel::priority_dispatch
danger check
danger test --module decompress::parallel::window_handoff
```

The compression ring model checks slot reuse, ordered writes, cancellation and
termination in a bounded sequentially consistent instance. It includes a
TLA+-style specification and a P-style lifecycle monitor. The decode thread
pool model checks priority order, FIFO within a priority, and exactly-once
completion for a fixed queue. The pool model starts with all tasks queued
and leaves submission, worker parking and shutdown outside its scope. The
window handoff model checks that one marker is resolved from the window at the
actual decode start before the writer can read the output.

## Limits of the Linux port

- When a mapping extends into the unused tail of the last 4 KiB page, the
  replacement `memmap2` copies the file into a zero-padded buffer. It
  refuses longer mappings. Ordinary mappings still borrow the file bytes.
- A thread waits for SIGINT, SIGTERM and SIGHUP and attempts to remove
  the partial output. On interruption the process exits with status
  128 plus the signal number. A parent process sees a normal exit.
- **`writev`, `vmsplice`:** both run as a series of `write` calls.
- **Unsized types:** `Allocator::allocate` returns `NonNull<u8>` rather than `NonNull<[u8]>`;
  `rpmalloc_alloc.rs` has both forms. `dyn` casts and `Error::source` are left out.
- **`io::Error::last_os_error`:** under `danger`, the output writer's errors carry no errno.
