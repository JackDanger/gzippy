# Scheduling measurements on 21 December 2026

## End to end

On eight AMD EPYC 7282 cores the port built with Danger LLVM took **11.1%
less time to compress at level 1**, **11.6% less at level 6** and **29.3%
less to decode** the reference gzip than the same branch before the
scheduler changes. That is 1.13×, 1.13× and 1.41× the original throughput.
The fastest level 6 build used the new scheduler with rustc.

| [24 rounds](combined-run.csv), median ms | Before | Port with rustc | Port with rustc x86-64-v3 | Port with Rattle O3 | Port with Danger LLVM | Main |
|---|---:|---:|---:|---:|---:|---:|
| Level 1 | 447.72 | 411.06 | 418.50 | 423.88 | **397.93** | 432.71 |
| Level 6 | 1,009.82 | **870.43** | 880.77 | 1,167.57 | 892.34 | 940.81 |
| Decode gzip level 6 | 263.73 | 267.74 | 221.10 | 217.47 | **186.54** | 269.10 |

Each round ran all six binaries on the same 211,968,000 bytes of Silesia.
Each binary ran in each position four times. All six produced identical
bytes for each workload. Danger LLVM beat [the earlier branch](https://github.com/JackDanger/gzippy/commit/3f25e0ce7e5d)
in 21, 19 and 24 rounds respectively. The percentages above compare the
column medians. Median within-round changes were −9.0%, −10.0% and −30.1%.
The [main branch](https://github.com/JackDanger/gzippy/commit/afa6e76e92b4)
also includes a version change from 1.1.1 to 1.1.2.

* **Scheduler changes alone.** Compare the first two columns. Both use rustc.
  The updated scheduler cut compression time by 8.2% and 13.8%. Decode
  took 1.5% longer. The default `danger build --release` produced the
  same executable as Cargo on the updated source.
* **Switching the backend on the port.** Against default rustc, LLVM took
  3.2% less time at level 1, 2.5% more at level 6 and 30.3% less to decode.
  Both non-Cargo backends use local replacement libraries and `--unproved`.
  The table below shows how much the result depends on the input.

### Five more gzip streams

The 29.3% improvement was specific to the reference gzip. A second
encoding of the same Silesia bytes took 3.1% **longer** to decode than
before the port. The largest gain among these five was 9.2% on mixed files.
The last column compares Danger LLVM with the pre-port build within rounds.

| [12 rounds each](combined-streams.csv), median ms | Before | Port with rustc | Port with rustc x86-64-v3 | Port with Rattle O3 | Port with Danger LLVM | Main | LLVM wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Other Silesia encoding | 160.36 | 166.32 | 167.68 | 204.99 | 165.39 | 168.95 | 2/12 |
| NASA HTTP logs | 199.46 | 202.29 | 197.15 | 450.75 | 197.76 | 202.36 | 12/12 |
| Mixed files | 281.30 | 268.49 | 251.57 | 363.90 | 255.32 | 275.37 | 10/12 |
| Model weights | 76.91 | 79.44 | 78.69 | 131.70 | 77.60 | 76.64 | 6/12 |
| Airline data, Parquet | 601.66 | 593.74 | 603.39 | 711.60 | 613.18 | 618.69 | 5/12 |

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
ordered writer. The median dropped from 86.16 to 54.11 ms.
The queue submits 24,000 jobs across nine priorities and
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

### Tuning for the test CPU

We repeated the comparison with both rustc and the Danger LLVM backend
targeting the EPYC's Zen 2 cores. This reduced the level 6 gap to 1.5%
in this run. Tuned LLVM beat tuned rustc in 9 of 20 rounds at that level.
The same setting made LLVM take 10.9% longer to decode than its default
x86-64-v3 build. The default stays portable across x86-64-v3 processors.

| [20 rounds](zen-cli.csv), median ms | rustc | rustc znver2 | Rattle O3 | Danger LLVM | Danger LLVM znver2 |
|---|---:|---:|---:|---:|---:|
| Level 1 | 406.86 | 391.08 | 424.56 | 396.85 | 399.12 |
| Level 6 | 897.05 | 888.88 | 1,196.34 | 924.20 | 901.83 |
| Decode gzip level 6 | 268.60 | 222.02 | 219.66 | 189.93 | 210.70 |

### Direct CLI builds

On eight AMD EPYC 7282 cores, the [Linux CLI build](../../README.md#build-directly-with-danger-on-linux)
with Danger LLVM took **3.9% less time at level 1**, **2.3% more at
level 6** and **28.5% less to decode the reference gzip** than default
rustc. These percentages compare column medians. Within rounds the median
changes were −2.9%, +2.7% and −29.8%. LLVM won 20, 5 and 24 of the 24
rounds respectively. The second encoding of the same input reduced the
decode advantage to 2.8%.

| [24 rounds](reuse-run.csv), median ms | rustc | rustc x86-64-v3 | Rattle O3 | Danger LLVM | Previous LLVM | LLVM with only writev |
|---|---:|---:|---:|---:|---:|---:|
| Two blocks, level 1 | 13.51 | 14.32 | 12.73 | 12.03 | 11.94 | 12.01 |
| Many small blocks, level 1 | 96.15 | 96.63 | 95.82 | 95.22 | 95.91 | 90.48 |
| Full input, level 1 | 412.62 | 427.41 | 407.35 | 396.57 | 391.13 | 404.31 |
| Full input, level 6 | 871.79 | 865.58 | 1,152.78 | 892.10 | 901.25 | 891.28 |
| Decode gzip level 6 | 257.08 | 211.31 | 219.18 | 183.75 | 180.86 | 182.30 |

| [12 rounds per decode](reuse-streams.csv), median ms | rustc | rustc x86-64-v3 | Rattle O3 | Danger LLVM | Previous LLVM | LLVM with only writev |
|---|---:|---:|---:|---:|---:|---:|
| Other Silesia encoding | 176.62 | 173.67 | 225.02 | 171.74 | 181.59 | 174.01 |
| NASA HTTP logs | 203.07 | 196.81 | 452.14 | 197.51 | 199.81 | 197.64 |
| Mixed files | 262.24 | 259.65 | 336.45 | 242.92 | 256.37 | 256.30 |
| Model weights | 72.14 | 71.65 | 127.56 | 76.43 | 71.13 | 72.29 |
| Airline data, Parquet | 593.65 | 593.89 | 690.95 | 599.31 | 678.10 | 686.11 |

The short weights run was sensitive to timing. A [48-round repeat](weights-streams.csv)
measured 70.76 ms for rustc, 74.43 for tuned rustc, 126.46 for Rattle
and 71.67 for Danger LLVM. LLVM beat default rustc in 22 of 48 rounds.
Every comparison rotated the order and verified identical output bytes.
The Rattle and LLVM builds use the port's local libraries on the unproved
path. They include runtime and dependency differences from Cargo.

### Why the Parquet gap shrank

The [port's writev fix](https://github.com/JackDanger/gzippy/commit/35b17e9b)
replaced the loop of individual writes with a single system call per
batch. A trace of the LLVM executable showed 196 vectored calls in place
of 9,015 writes. The middle build with this fix alone still trailed rustc.
The [allocator change](https://github.com/JackDanger/danger/commit/f02ec774)
then let the runtime reuse empty two-megabyte segments across bursts
instead of repeatedly unmapping and faulting them back in. Both the
Rattle and LLVM columns use that change. The limit on shared empty
segments stayed at 64.

Against the build with just `writev`, this reduced Parquet decode from
686.11 to 599.31 ms, a win in 12 of 12 rounds. Across [five separate
memory measurements](reuse-memory.csv), median minor faults fell from
234,084 to 75,381 and kernel CPU time from 0.78 to 0.28 seconds. Median
peak RSS rose from 196,464 to 220,124 KiB. Rustc used 229,584 KiB.
The decoder was still about 1% behind rustc. No one build led every case.

### Before vectored writes and segment reuse

On eight AMD EPYC 7282 cores, Danger LLVM took **6.5% less time at
level 1**, **3.1% more at level 6** and **27.6% less to decode** the
reference file than default rustc. Those are ratios of column medians.
Level 1 won 14 of 20 paired rounds. The median within-round change was
−3.5%. The reference decode won every round, including against CPU-tuned
rustc. A second encoding of the same input split its wins evenly against
default rustc.

| [20 rotating rounds](direct-run.csv), median ms | rustc | rustc x86-64-v3 | Rattle O3 | Danger LLVM | LLVM without assembly kernel |
|---|---:|---:|---:|---:|---:|
| Two blocks, level 1 | 13.12 | 13.95 | 12.83 | 12.22 | 12.01 |
| Many small blocks, level 1 | 108.78 | 108.44 | 106.49 | 110.60 | 109.82 |
| Full input, level 1 | 425.38 | 416.90 | 410.89 | 397.88 | 406.73 |
| Full input, level 6 | 874.68 | 877.44 | 1,155.68 | 901.75 | 904.09 |
| Decode gzip level 6 | 260.64 | 215.12 | 209.93 | 188.82 | 183.00 |

| [10 rotating rounds](direct-streams.csv) per decode, median ms | rustc | rustc x86-64-v3 | Rattle O3 | Danger LLVM | LLVM without assembly kernel |
|---|---:|---:|---:|---:|---:|
| Other Silesia encoding | 165.67 | 164.11 | 204.77 | 164.01 | 170.55 |
| NASA HTTP logs | 204.84 | 198.90 | 453.89 | 202.13 | 218.68 |
| Mixed files | 255.85 | 259.16 | 335.86 | 273.30 | 243.84 |
| Model weights | 75.21 | 79.56 | 125.50 | 78.77 | 72.67 |
| Airline data, Parquet | 593.38 | 594.41 | 711.85 | 671.23 | 678.53 |

The first four builds used the same gzippy source and the project's
build scripts. The [Danger CLI](https://github.com/JackDanger/danger/commit/e88bc9d9)
read the [port configuration](../../../Cargo.toml) for Rattle and LLVM.
Those two builds use local substitutes for some dependencies and run
unproved. Rustc uses the original dependencies. The Rattle runtime
can choose portable paths at CPU feature checks. The last column uses
the earlier generated tree with the same LLVM emitter and `asm_kernel`
disabled. Every build produced the same output bytes per workload.

### Isolating the compiler change

One change in [Danger LLVM](https://github.com/JackDanger/danger/commit/5c9657ef)
cut the median time to decode the reference stream from **399.28 to 189.23 ms**.
That is 52.6% less time comparing medians, or 2.11 times the throughput.
The input, gzippy source, dependencies and scheduling policy were unchanged.
The build won all 20 pairs against both the previous LLVM compiler and
default rustc, and 19 of 20 against Rattle.

| [Eight AMD cores](narrow.csv), median ms | rustc | rustc x86-64-v3 | Rattle O3 | Previous LLVM | Updated LLVM |
|---|---:|---:|---:|---:|---:|
| Two blocks | 14.28 | 13.94 | 13.23 | 12.63 | 12.62 |
| Many small blocks | 100.72 | 107.49 | 103.23 | 105.85 | 106.58 |
| Full input, level 1 | 421.01 | 434.79 | 425.77 | 393.88 | 398.36 |
| Full input, level 6 | 893.47 | 881.28 | 1,160.71 | 900.77 | 927.39 |
| Decode | 269.98 | 218.62 | 216.70 | 399.28 | 189.23 |

The compiler can use 16-bit additions to initialize markers while keeping
the full array index. The [proof](https://github.com/JackDanger/danger/blob/5c9657ef/proofs/src/NarrowOffset.antt)
shows the low bits agree even if the wide sum wraps. The [hardware counters](narrow-perf.csv)
show decode instructions falling from 5.938 billion to 4.806 billion.
The wall-time reduction was much larger than the change in total CPU
time (−17.1% paired). One thread had been taking much longer than the
rest. In a [per-thread profile](decode-workers.csv) the busiest thread
spent an estimated 721 million cycles in `marker_decode_step` before the
change and 85 million after. Across all threads the function fell from
25.4% to 4.2% of sampled cycles. It was under 0.4% in both builds on
the second Silesia encoding.

Level 1 took 5.4% less time than default rustc in this batch, level 6
took 3.8% more and small blocks took 5.8% more. The new rule only affected
the decoder in gzippy. Relative to the previous LLVM compiler, level 6
split 10 wins and 10 losses with a median paired change of −0.2%.
Both versions executed about 33.94 billion instructions there.

### Why the decode result varies

A [second set of streams](streams.csv) used ten rounds per input. An
alternative gzip file containing the **same Silesia tar bytes** took
roughly 171 ms either way. At the parallel decoder's starting points,
different compressed bytes lead to different amounts of work finding
block boundaries and initializing markers. The 2.11× result applies
to one encoding. It does not predict a speedup on arbitrary gzip files.

| Decode, median ms | rustc | rustc x86-64-v3 | Rattle O3 | Previous LLVM | Updated LLVM |
|---|---:|---:|---:|---:|---:|
| Other Silesia encoding | 171.62 | 162.23 | 188.55 | 170.92 | 171.19 |
| NASA HTTP logs | 220.54 | 205.63 | 354.48 | 215.60 | 219.36 |
| Mixed files | 266.28 | 264.38 | 338.17 | 262.75 | 259.61 |
| Model weights | 65.86 | 71.38 | 82.85 | 68.64 | 65.47 |
| Airline data, Parquet | 598.64 | 592.44 | 682.87 | 694.54 | 671.65 |

### Before narrowing the offset

We built gzippy's [updated source](https://github.com/JackDanger/gzippy/commit/eb3c6174f53f)
with the [Linux port scripts](../../README.md#building-with-rattle-on-linux).
Each cell is the median of 20 fresh processes on the same eight AMD cores.
The programs produced identical bytes for each workload.

| [AMD EPYC 7282](arch-release.csv), ms | rustc | rustc x86-64-v3 | Rattle O3 | Danger LLVM |
|---|---:|---:|---:|---:|
| Two blocks | 13.34 | 13.91 | 12.92 | 12.30 |
| Many small blocks | 103.00 | 100.65 | 94.44 | 101.73 |
| Full input, level 1 | 415.13 | 424.12 | 407.31 | 392.24 |
| Full input, level 6 | 869.73 | 871.19 | 1,167.51 | 892.40 |
| Decode | 269.18 | 223.39 | 214.08 | 393.14 |

At level 1, LLVM beat default rustc and Rattle in 17/20 rounds each.
At level 6 it trailed default rustc in 18/20. Decode was slower in every
round. The debug trace shows that both rustc builds and LLVM detected AMD
and requested 2.5 MiB chunks. Native Rattle used the 4 MiB fallback.
In a separate profile, a loop initializing 32,768 marker entries inside
`marker_decode_step` accounted for about a quarter of LLVM's sampled cycles.

The [first run](simd-enabled.csv) used the previous Rattle build script.
The [updated script](https://github.com/JackDanger/gzippy/commit/09d4f083)
also disables debug assertions in Rattle's standard library for release.
The second batch kept the first Rattle binary as `previous-rattle`.
The earlier portable comparisons below used the original setting.

### What the compiler alone saved

With gzippy's source held fixed, Danger LLVM's level-1 time fell from
448.99 to 399.09 ms on AMD. That's **11.1% less time** comparing medians,
or 10.4% less using the median of paired changes. The new compiler won
19 of 20 rounds. This is a separate experiment from the scheduler change
above. The percentages cannot be added together.

[Danger's array optimization](https://github.com/JackDanger/danger/commit/5759e5b7)
uses the known length of a freshly created two-element array iterator
to request loop unrolling. The [proof](https://github.com/JackDanger/danger/blob/5759e5b7/proofs/src/ArrayPairs.antt)
covers the two guarded visits, including early exits. LLVM still checks
that it can unroll the loop. No gzippy-specific rule was added.

| [AMD, portable tree](pairs.csv), median ms | rustc | Rattle | Previous LLVM | Updated LLVM | Updated vs previous, paired |
|---|---:|---:|---:|---:|---:|
| Two blocks | 13.75 | 12.65 | 12.91 | 12.34 | −4.8% |
| Many small blocks | 106.68 | 102.36 | 119.72 | 108.61 | −8.7% |
| Full input, level 1 | 417.62 | 417.17 | 448.99 | 399.09 | −10.4% |
| Full input, level 6 | 869.66 | 1,155.24 | 904.76 | 893.87 | −0.7% |
| Decode | 187.40 | 215.03 | 190.11 | 190.98 | +3.5% |

[Hardware counters](pair-perf.csv) from five separate runs per build
show where the gain came from. Median user instructions at level 1 fell
from 12.775 billion to 11.277 billion. Cycles fell from 6.793 billion to
5.968 billion. The level-6 and decode instruction counts barely changed.
On [eight Intel efficiency cores](pairs-intel.csv), the same level-1
comparison went from 389.18 to 351.64 ms, winning 16 of 16 rounds.
Other jobs were running, particularly during level 6. Those times cannot
be compared to the quiet Intel measurements below.

The result against rustc was less consistent. Updated LLVM beat rustc
in 15 of 20 level-1 runs above. In a [second AMD batch](pairs-matched.csv)
the median was 420.46 ms against 411.39 for default rustc, 429.49 for
rustc targeting x86-64-v3 and 426.05 for Rattle. At level 6 the four
times were 898.02, 890.23, 900.24 and 1,157.91 ms respectively.

### Earlier portable binaries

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

For `combined-run.csv` and `combined-streams.csv` use the four current
binaries described below and the two original Cargo builds for `before`
and `main`. Set `BASE` and `MAIN` to the two checkout directories,
`DATA` to the input directory and `V3` to the gzippy executable built
with `RUSTFLAGS=-Ctarget-cpu=x86-64-v3`. The [file hashes](combined-streams.sha256) identify the
compressed inputs. The CSV records the decoded hashes.

```bash
bins=(rustc=target/release/gzippy rattle=target/gzippy-rattle
      before="$BASE/target/release/gzippy" rustc-v3="$V3"
      main="$MAIN/target/release/gzippy" danger-llvm=target/gzippy-llvm)
taskset -c 4-11 python3 danger/scripts/schedule-bench.py --rounds 24 --workers 8 \
  --source "$DATA/silesia.tar" --cases compress-1,compress-6,decompress \
  --csv my-run.csv "${bins[@]}"
taskset -c 4-11 python3 danger/scripts/schedule-bench.py --rounds 12 --workers 8 \
  --gzip silesia-alt "$DATA/silesia.gz" \
  --gzip logs "$DATA/nasa-http-jul-aug-1995.log.gz" \
  --gzip mixed "$DATA/squishy_combined.gz" \
  --gzip floats "$DATA/weights.gz" \
  --gzip columnar "$DATA/bts-ontime-2022-2024.parquet.gz" \
  --csv my-streams.csv "${bins[@]}"
```

For `zen-cli.csv` repeat with `--rounds 20` and use `rustc`, `rattle`,
`rustc-zen`, `llvm-zen`, `danger-llvm` in that order. For `rustc-zen` set
`RUSTFLAGS=-Ctarget-cpu=znver2` when building with Cargo. For `llvm-zen`
add `--target-cpu znver2` to `danger build --release --backend llvm`.

For `reuse-run.csv` and `reuse-streams.csv`, build at
[gzippy 35b17e9b](https://github.com/JackDanger/gzippy/commit/35b17e9b)
with the Danger CLI at `c7c339ba` and the in-tree Rattle sources described
below, including the heap change at `f02ec774`. Use the
[direct build commands](../../README.md#build-directly-with-danger-on-linux)
and the original Cargo dependencies for both rustc controls. As additional
LLVM controls build `writev` with the earlier heap and `previous-llvm`
with both the earlier heap and the previous port. For `weights-streams.csv`
run only `--gzip floats weights.gz` for 48 rounds. For `reuse-memory.csv`
run the same commands five times with GNU time's
`%e %U %S %M %R %F %w %c` format and include Rattle with the earlier heap.

For `direct-run.csv` and `direct-streams.csv`, follow the
[direct build commands](../../README.md#build-directly-with-danger-on-linux)
at [761d2b26](https://github.com/JackDanger/gzippy/commit/761d2b26).
Use `cargo build --release --locked --bin gzippy` for each rustc control.
Keep each executable under a separate name. Pass the extra control as
`no-asm=...` to the harness, using the generated LLVM build below.

For the other compiler tests, use the [Linux build commands](../../README.md#building-with-rattle-on-linux).
Those x86-64 builds retain architecture-specific Rust but leave `asm_kernel` off.
For the portable tests, add `--archless` to `port.py` for every compiler.
The generated Cargo tree uses the original crates. Rattle and LLVM use
the port's replacements, with the `danger` feature enabled and `--unproved`.
The compiler comparison therefore includes dependency and runtime differences.
The LLVM-only comparison holds those fixed.

The newer runs used the in-tree Rattle sources at
[377d0039](https://github.com/JackDanger/danger/tree/377d0039/rattle)
with the ARM changes at `9b268cfe` and `b59e0ad5`. The LLVM emitter uses
Clang and LLD 19 at `-O3` for x86-64-v3. Compare the emitter before and
after `5759e5b7`. The x86-64 builds also include `f5c20143`. The second
rustc control sets `RUSTFLAGS=-Ctarget-cpu=x86-64-v3`. Run the harness
below with `--rounds 20` and pass the four binaries as `rustc=...`,
`rustc-v3=...`, `rattle=...`, `danger-llvm=...`. For the before/after
test on portable arrays, replace `rustc-v3` with `previous-llvm`. For
`narrow.csv`, keep all five executables, with `previous-llvm` built
before `5c9657ef` and `danger-llvm` built with that emitter.
To test existing encodings, replace `--source` and `--cases` with
`--gzip silesia-alt silesia.gz --gzip logs nasa-http-jul-aug-1995.log.gz`
and any additional `--gzip NAME FILE` arguments. The harness streams
each file through Python gzip as an independent reference, then verifies
every program's output before timing. Hardware counters were
collected separately with `perf stat -x, -e instructions:u,cycles:u,branches:u,branch-misses:u,cache-misses:u,context-switches`.
For the thread breakdown, record a decode with `perf record -e cycles:u -F 3700`,
sum the periods in `perf script -F tid,period,ip,sym` by thread and rank them
by total cycles for each run. Each profile represents one extra process.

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
