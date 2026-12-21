# Scheduling measurements on 21 December 2026

The strongest result on the AMD machine was the ordered handoff. The same
96,000 blocks passed through the real compressor scheduler in 54.11 ms,
down from 86.16 ms. Compression also improved. Decompression was essentially
unchanged. The effect varied by machine and by workload.

## What changed in gzippy

The [production scheduler](../../../src/infra/scheduler.dg) limits workers
to useful jobs, uses one release counter per ring slot and parks the writer
after brief polling. The [proofs](../../../proofs/README.md) explain why a
worker can check its own slot and why an old wake token cannot authorize a
read. The decoder uses shared rules for priority selection, completion and
dictionary handoff. The proof checker runs separately. It adds no checks to
the gzip stream.

[Native results](native.csv) are median wall times in ms. Each binary used
the normal Cargo release profile. Danger's default build uses Cargo and
rustc. The check here measures the algorithm changes in the port. Invoking
Cargo directly on the same updated source also produced identical machine
code in the tested build.

| Workload | main | Before | Updated | Paired change vs before | Faster rounds |
|---|---:|---:|---:|---:|---:|
| 1 MiB, two 512 KiB blocks, level 1 | 12.47 | 12.69 | 12.99 | −1.8% | 7/12 |
| 32 MiB, 32 KiB blocks, level 1 | 91.92 | 98.83 | 94.73 | −4.8% | 8/12 |
| Full input, level 1 | 401.01 | 434.70 | 410.98 | −6.6% | 9/12 |
| Full input, level 6 | 1,024.39 | 994.45 | 891.21 | −8.1% | 12/12 |
| Decode gzip level 6 | 271.02 | 263.84 | 264.54 | +0.1% | 6/12 |

The paired change is the median of the ratios within each round. The
ratio of two separate medians can differ, including in sign. The small
two-block and decode differences were inconsistent. Compare against
[the pre-port branch](https://github.com/JackDanger/gzippy/commit/3f25e0ce7e5d)
to isolate these changes. [Main](https://github.com/JackDanger/gzippy/commit/afa6e76e92b4)
is a different version, 1.1.2. The measured [updated branch](https://github.com/JackDanger/gzippy/commit/eb3c6174f53f)
is based on 1.1.1. The additional `park` column records an intermediate
build at `5518ee3e`. It was faster on some compression cases but performed
poorly on very short handoffs.

The [scheduler probes](scheduler.csv) use the same
[driver](../../scripts/scheduler_probe.dg) against each release library.
The ring case copies and verifies 96,000 blocks of 64 bytes through the real
ordered writer. The queue submits 24,000 jobs across nine priorities and
checks every returned ticket. The queue went from 105.56 to 103.70 ms
(10/16 paired wins). The ring won 15/16. The `initial` build uses the
scheduling code at `a2628cc4` and `slots` uses `83456f5e` before the final
change to how often threads yield.

### Why the decode cap stayed

A [separate trial](chunks.csv) kept 4 MiB chunks on AMD whenever at least
two complete chunks per worker fit. At eight workers, that cut the median
from 271.61 to 196.45 ms on our gzip reference. A second gzip encoding of
the **same uncompressed bytes** went from 188.12 to 195.09 ms. Each number
is the median of ten interleaved runs. The alternative also slowed other
inputs, so the shipped build retains the original cap.

## How the compilers compare

[Portable results](portable.csv) use the same `--archless` tree with
architecture-specific paths disabled. This is a separate comparison.
Rattle means the [Danger fork at fbafec771](https://github.com/JackDanger/danger-rattle/commit/fbafec771)
with its native optimizing backend. This code now lives [inside
Danger](https://github.com/JackDanger/danger/tree/6f094a9a/rattle).
The last column uses the same fork
through `mir-llvm` and Clang 19 at `-O3` for x86-64-v3. The Linux scripts
use replacement crates and stubs described in the [port guide](../../README.md).
The upstream Rattle build could not compile these sources. The Rattle and
LLVM binary builds use the unproved compilation path.

| AMD EPYC 7282, median ms | rustc | Rattle fork | Danger LLVM |
|---|---:|---:|---:|
| Two blocks | 13.49 | 13.37 | 13.37 |
| Many small blocks | 105.92 | 104.36 | 120.83 |
| Full input, level 1 | 413.82 | 399.90 | 454.70 |
| Full input, level 6 | 893.06 | 1,160.44 | 962.48 |
| Decode | 186.59 | 219.69 | 192.23 |

The portable LLVM build was slowest on small blocks and level 1. A separate
`perf stat` pass on level 1 counted 12.78 billion user instructions versus
11.78 billion for rustc. About 81% of LLVM's sampled cycles were in
`deflate::parse::fast::run`. Turning off architecture detection also
changes decode scheduling. For the same gzip file, the AMD native build
requested 2.5 MiB chunks (27 estimated) and the portable build requested
4 MiB (17 estimated).

An [Intel Core i9-14900K repeat](intel.csv) used the same executables,
identical file hashes and 11 rounds of Danger's `scripts/bench-quiet.sh`.
Each round required a quiet sample on CPUs 0–15 before launching the six
binaries in a fixed order. The ranges overlap and the ranking changed with
the CPU. For example, the level-1 LLVM times ranged from 267 to 373 ms.

| Intel median ms | Native before | Native updated | Portable rustc | Rattle fork | Danger LLVM |
|---|---:|---:|---:|---:|---:|
| Level 1 | 328.39 | 283.22 | 306.19 | 264.37 | 288.93 |
| Level 6 | 658.91 | 667.53 | 692.93 | 717.98 | 691.21 |
| Decode | 101.51 | 103.29 | 100.94 | 106.75 | 94.94 |

## Reproduce the comparison

Run `python3 danger/measurements/scheduler/summarize.py` to check the sample
counts, output hashes and medians in these files. For new measurements use
Linux, rustc 1.100.1, GNU gzip 1.12, the release binaries at the revisions
above, and a 211,968,000-byte Silesia tar file. The raw SHA-256 is
`028bd002c89c9a909ccdbc2af0a223de285348edb014ccc8e27d297f52cb410f`.
The `gzip -n -6` reference SHA-256 is
`9e439362410f115fef11cfbd09bd5a046dfe3c9158462c262618897c87f3eeb3`.

From this branch, with `BASE` pointing to a checkout of the pre-port revision,
`MAIN` pointing to the main revision and `INPUT` pointing to that tar file,
run the following. The second checkout needs the same pinned submodules.
The two-binary probe below omits intermediate builds.

```sh
(cd "$BASE" && cargo build --release --locked --bin gzippy)
(cd "$MAIN" && cargo build --release --locked --bin gzippy)
danger build --release --locked --bin gzippy
python3 danger/scripts/build-probe.py "$BASE" /tmp/gzippy-before-probe
python3 danger/scripts/build-probe.py . /tmp/gzippy-updated-probe
taskset -c 4-11 python3 danger/scripts/schedule-bench.py --rounds 16 --workers 8 \
  --csv probe-run.csv before=/tmp/gzippy-before-probe danger=/tmp/gzippy-updated-probe
taskset -c 4-11 python3 danger/scripts/schedule-bench.py --rounds 12 --workers 8 \
  --source "$INPUT" --cases two-blocks,many-blocks,compress-1,compress-6,decompress \
  --csv native-run.csv main="$MAIN/target/release/gzippy" \
  before="$BASE/target/release/gzippy" danger=target/release/gzippy
```

The AMD runs used eight physical cores across two L3 caches. The harness
rotates the process order and shuffles each group of rotations. Before
timing it verifies decompression against the raw input, decompresses each
compressor's stream using Python gzip and records the output digest.
All streams in each comparison matched byte for byte. Timed processes
write to `/dev/null`. CPU time is recorded separately. The Intel harness
records wall time and exit status. These are warm-file, fresh-process
measurements on shared machines.
