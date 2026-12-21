# gzippy in Danger

On this branch the [Danger CLI](https://github.com/JackDanger/danger) can build
gzippy with Cargo and rustc, then explore the worker schedules in five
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

With Rust and Danger 0.1.20 or newer installed, start at the repository root.

```sh
danger
danger check
danger test
danger build --release --locked --bin gzippy
python3 danger/scripts/roundtrip.py target/release/gzippy
```

`danger` lists the models and offers a failure to replay. On a fresh
install, `danger check` explores their default schedules locally.
`danger test` checks each expected outcome, including deliberate bugs.
If you configured Rattle or a build host, the default switches to the
MIR explorer inside the package. For the same isolated checks as a fresh
install, run `danger check --explorer local` and `danger test --explorer local`.

Use `danger check --cargo` for Cargo's type checker or `danger test --cargo` for
the Rust tests. The round-trip test checks both directions against Python
gzip with one and four workers.

On eight AMD cores, median level-6 compression fell from 994 to 891 ms
after the scheduling changes. Decode stayed near 264 ms. Results varied
on Intel. The [measurements](measurements/scheduler/README.md) separate
these source changes from the comparison of three compiler backends.

In [direct CLI builds](measurements/scheduler/README.md#direct-cli-builds),
Danger LLVM took 3.9% less time than rustc at level 1 and 2.3% more at
level 6. It decoded one gzip stream in 184 ms against rustc's 257 ms.
A second encoding of that input took 172 and 177 ms respectively.

With gzippy's source fixed, a [compiler change](measurements/scheduler/README.md#isolating-the-compiler-change)
reduced the time to decode one gzip stream from 399 to 189 ms. A second
encoding of exactly the same input took about 171 ms either way.

## Build directly with Danger on Linux

With a Danger checkout that supports `package.metadata.danger.rattle`
and the [Linux toolchain](https://github.com/JackDanger/danger/blob/main/docs/backends.md),
run these commands at the repository root on an x86-64-v3 machine.

```sh
danger build --release --backend rattle-o3 --locked -o target/gzippy-rattle
danger build --release --backend llvm --locked -o target/gzippy-llvm
python3 danger/scripts/roundtrip.py target/gzippy-rattle
python3 danger/scripts/roundtrip.py target/gzippy-llvm
```

The [manifest](../Cargo.toml) selects the local implementations above.
Cargo still runs build scripts, including the one that enables the x86
assembly kernel on Linux. Both alternate builds here are unproved.
Use `danger build --release` for the usual rustc build with the original
libraries. The standalone port scripts below are for isolating compiler
performance and reproducing the earlier comparisons.

## Building with Rattle on Linux

Fetch the dependencies once with `cargo fetch`. The scripts read `cfg-if`, `crc32fast` and the real
crates from Cargo's registry, at the versions `Cargo.lock` pins.

- `RATTLE` names a compiler built from the Rattle sources in Danger.
- `RATTLE_SOURCES` names `rattle/rattle` in the Danger checkout. The LLVM build
  uses that tree's standard library, Cargo, clang 19 and LLD. It can start
  from a clean source tree without Bazel artifacts.

```sh
python3 danger/scripts/port.py target/danger/port
RELEASE=1 danger/scripts/build-rattle.sh target/danger/port target/danger/gzippy-o3
danger/scripts/build-llvm.sh target/danger/port target/danger/gzippy-llvm
cargo build --release --locked --bin gzippy --manifest-path target/danger/port/Cargo.toml \
  --features parallel_sm,pure_inflate_decode
python3 danger/scripts/roundtrip.py target/danger/gzippy-o3
python3 danger/scripts/roundtrip.py target/danger/gzippy-llvm
```

- **`port.py`** writes a new tree. It exposes the build script's choices as
  features so all three compilers can select the same code. The commands
  above keep x86-64 intrinsics, enable `parallel_sm` and `pure_inflate_decode`,
  and leave `asm_kernel` off. The native Rattle backend reports no optional
  CPUID features, so runtime dispatch can still choose portable paths.
  To benchmark the portable implementation, use `--archless` with an empty
  destination and rebuild each binary. This also disables CPU vendor detection,
  which can change how the decoder splits work.
  The generated tree gives Rattle a `main.rs` entry point and
  Rust filenames for the replacement crate roots. Sibling modules keep their
  `.dg` names so each resolves to exactly one file. Use a fork with
  `std::fs::map_file` and `std::os::linux::advise_file` support.
- **Build settings**
  - `build-rattle.sh` builds with Rattle's own back end. Leave out `RELEASE=1` for a fast,
    checked build.
  - `build-llvm.sh` builds through `mir-llvm` and clang `-O3` for `x86-64-v3`.
    Its library cache tracks both the compiler and the library sources.
    Set `WORK` to reuse that cache across output names.
  - The `cargo build` line builds the generated tree with rustc and the
    original dependencies. Use `RUSTFLAGS=-Ctarget-cpu=x86-64-v3` and a
    separate target directory for the matching CPU comparison.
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

| Module | Checks | What can go wrong |
|---|---:|---|
| [`infra::reorder_window`](../src/infra/reorder_window.dg) | 9 | A worker overwrites a slot early or misses cancellation |
| [`infra::writer_wake`](../src/infra/writer_wake.dg) | 10 | A missed or stale wake lets the writer stall or read too early |
| [`decompress::parallel::priority_dispatch`](../src/decompress/parallel/priority_dispatch.dg) | 6 | A queued job runs twice or out of priority order |
| [`decompress::parallel::window_handoff`](../src/decompress/parallel/window_handoff.dg) | 6 | The writer sees an unresolved marker or the wrong decode window |
| [`decompress::parallel::completion`](../src/decompress/parallel/completion.dg) | 8 | A consumer sleeps through a publication or returns before the result |

Try a broken variant. Both commands intentionally exit with status 1 and
show the schedule. The first deadlocks. The second violates `priority_order`.

```sh
danger check --variant skip_recheck
danger check --variant reverse_priority
```

To run only one model or list all replay commands without compiling, use

```sh
danger test --module infra::reorder_window
danger test --list --json
```

The JSON plan includes a `replay` argument array for each check. The models
explore bounded, sequentially consistent executions in isolation. The ring
also has a TLA+-style specification and a P-style lifecycle monitor. The
[AnTT proofs](../proofs/README.md) cover scheduling rules beyond those
bounds, including reuse across arbitrary ring widths. Native memory
ordering, the full codec and file I/O remain outside these arguments.

## Limits of the Linux port

- When a mapping extends into the unused tail of the last 4 KiB page, the
  replacement `memmap2` copies the file into a zero-padded buffer. It
  refuses longer mappings. Ordinary mappings still borrow the file bytes.
- A thread waits for SIGINT, SIGTERM and SIGHUP and attempts to remove
  the partial output. On interruption the process exits with status
  128 plus the signal number. A parent process sees a normal exit.
- `writev` submits each batch in one Linux system call. The `vmsplice`
  fallback uses `writev` to copy bytes into the pipe without lending pages.
- **Unsized types:** `Allocator::allocate` returns `NonNull<u8>` rather than `NonNull<[u8]>`;
  `rpmalloc_alloc.rs` has both forms. `dyn` casts and `Error::source` are left out.
- **`io::Error::last_os_error`:** under `danger`, the output writer's errors carry no errno.
