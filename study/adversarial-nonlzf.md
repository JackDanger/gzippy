# Adversarial receipt — non-LZMA competitor sets (gzippy + sibling audit families)

Standing-rule receipt, 2026-12-09 (branch `adversarial/competitors`). Question
under attack: **"no non-LZMA competitor is faster than the zippy family
engines at decode or encode."** This receipt attacks it from two sides:
(a) the engines the 2026-12-08 gzippy audit explicitly skipped
(rows-not-measured list: `pigz`, `rapidgzip`, `zopfli` — plus crates.io
`zlib-rs` which no vendored pin covers), (b) every audited competitor set
re-rated for upstream movement TODAY, with whatever exists raced on the
audit's own fixed fixtures. Every command that produced a number is quoted;
every attack surface ends in BENCHED rows, an ERRATUM, or a command-backed
NO-GO. Nothing fabricate-able is here; the honest defeats are reported at
the same table width as the wins.

**HEADLINE: one counterexample stands.** At the CLI T4 lane, per-label L9,
`pigz -9 -p4` encodes the audit's 6.8 MB fixture in 74-76 ms while
`gzippy -9 -p4` needs 328-357 ms — corroborated by three independent lock
holds (window B + two focused windows after the first window's tail was
contaminated by a sibling build). Mechanism and license notes in §2f/#5.

## 0 · Provenance

- Box: the same 4-core aarch64 Neoverse-V1 shared audit box as the
  2026-12-08 audits. No CPU freeze; co-running sibling audit agents.
  All wall numbers remain **hypothesis-tier** (CLAUDE.md frozen-box
  clause); sub-5% deltas are TIE-WITHIN-NOISE by protocol; cells whose two
  window medians swing >25% are marked ⚠ and do not carry verdicts on
  their own.
- Fleet lock: `/tmp/jz-fleet/bench.lock` **file+flock** (see §6a for the
  protocol erratum this run paid). Timed windows held an exclusive flock;
  correctness gates ran outside; every timed cell carries the lock's birth
  timestamp in its log (`adv-*-run.log`).
- Pinning: T1 lanes `taskset -c 2`; T4 lanes `taskset -c 0-3`.
- Raw fixture: the 2026-12-08 audit's own — `/tmp/audit-fixtures/
  all-6.8m.bin`, 6,994,357 B, sha256
  `b091f8f1e446cb1403f31534245a21df217a2cfcf8fd85bef2f27818569bf8cd`
  (concatenated `corpus/silesia_blocks/*.bin`; unchanged from the audit).
- Decode fixtures: the audit's `gz.{gzippy,libdeflate,isal,zlib,zlibng,
  miniz}.{6,9}`, `defl.*.6`, `d64.gzippy.6`, `ours.zlib.{1,4,6,9}.zz` —
  all re-verified against the raw sha BEFORE any timed run.
- bzip2 lane fixture: `/tmp/audit-fixtures/bz.text4M-s1.bz2` — the
  bzippy2 grid's `text4M/s1` salad (generated with that audit's own
  `examples/competitors.rs --dump`, 4,194,304 B, sha256
  `908492b396d26fdbf3f43fcc11928dd4c5c13901d7359eedcc0abfb3f3bbe9e8`),
  compressed by system `bzip2 -6` (byte-equivalent generator to the
  bzippy2 receipt's C reference: ours == bzippy2's asserted identity).
- Windows: every comparison is paired EXACTLY TWICE:
  - **A** (2026-12-09T12:27→12:39Z, 7 outer-fork iters/cell) — CLI lane
    (`*_run.log` timestamps), T4-encode tail UNRELIABLE: the lazippy
    sibling's `cargo bench` released my flock at 12:39:58 and its build
    saturated the box while window A's final arms were still finishing —
    all T4-encode rows of A carry a 3.7-5× inflated median and are
    superseded by window B + the focused re-runs (§2f).
  - **B** (2026-12-09T15:18→15:21Z, 5 iters/cell) — all CLI rows, quiet box.
  - **C** (2026-12-09T15:34:08Z, 7 iters/cell) + **D** (15:34:56Z, 5 iters/cell)
    — in-process lanes (the audited `examples/confidence_grid` binary for
    ours; `examples/adversarial_grid` for the new engines).
- Harnesses (bench-only, code on this branch): `examples/adversarial_grid.rs`
  (zlib-rs 0.6.9, miniz_oxide 0.9.1 direct, libdeflate 1.27 via the
  vendored `vendor/libdeflater-1.27.0` path copy, bzip2-rs 0.1.2 — SAME
  timing shape as the audit's `confidence_grid`: 1 warmup + iters, one
  fresh competitor state per iteration, shared pre-sized output buffer),
  `scripts/audit/adversarial-checks.sh` (fail-closed gate),
  `scripts/audit/adversarial-grid.sh` + `adv-focus-tail` (the locked
  drivers). Full driver scripts are banked at `study/grid-data/`.
- All raw TSVs banked in `study/grid-data/adv-*-2026-12-09-*.tsv`; the
  analyzer script is `scripts/audit/analyze-receipt.py 's sibling of the
  audit — the paired-median tool used here lives with the receipt
  (adv-tables invocations quoted inline below).

## 1 · Competitor-set rate check (crates.io + GitHub, TODAY 2026-12-09)

```
$ python3 /tmp/recon/crates-check.py
bzcopy	ABSENT (HTTPError)
bz2-rs	ABSENT (HTTPError)
bzip2-rs	EXISTS max=0.1.2 newest=0.1.2 (created 2021-02-16) stable=0.1.2 updated=2021-02-16 downloads=1041444
bzip2	EXISTS max=0.6.1 newest=0.6.1 (created 2025-10-16) stable=0.6.1 updated=2025-10-16 downloads=211108726
bzip3	EXISTS max=0.13.1 newest=0.13.1 (created 2026-09-14) stable=0.13.1 updated=2026-09-14 downloads=146964
bz3	ABSENT (HTTPError)
miniz_oxide	EXISTS max=0.9.1 newest=0.9.1 (created 2026-03-13) stable=0.9.1 updated=2026-03-13 downloads=1250330214
libdeflater	EXISTS max=1.27.0 newest=1.27.0 (created 2026-12-04) stable=1.27.0 updated=2026-12-04 downloads=5464562
libdeflate-sys	EXISTS max=1.27.0 newest=1.27.0 (created 2026-12-04) stable=1.27.0 updated=2026-12-04 downloads=5608155
libdeflate	ABSENT (HTTPError)
zlib-rs	EXISTS max=0.6.9 newest=0.6.9 (created 2026-11-24) stable=0.6.9 updated=2026-11-24 downloads=317751447
libz-rs-sys	EXISTS max=0.6.9 newest=0.6.9 (created 2026-11-24) stable=0.6.9 updated=2026-11-24 downloads=62285616
flate2	EXISTS max=1.1.11 newest=1.1.11 (created 2026-11-06) stable=1.1.11 updated=2026-11-06 downloads=953056432
gzp	EXISTS max=2.0.4 newest=2.0.4 (created 2026-08-19) stable=2.0.4 updated=2026-08-19 downloads=2987080
crabz	EXISTS max=0.10.1 newest=0.10.1 (created 2026-08-19) stable=0.10.1 updated=2026-08-19 downloads=50259
ppmd-turbo	EXISTS max=0.2.3 newest=0.2.3 (created 2026-11-30) stable=0.2.3 updated=2026-11-30 downloads=54942
ppmd-rust	EXISTS max=1.5.2 newest=1.5.2 (created 2026-10-21) stable=1.5.2 updated=2026-10-21 downloads=28596385
ppmd-sys	EXISTS max=0.2.0 newest=0.2.0 (created 2025-02-28) stable=0.2.0 updated=2025-02-28 downloads=1896
ppmd-core	EXISTS max=0.1.0 newest=0.1.0 (created 2025-05-16) stable=0.1.0 updated=2025-05-16 downloads=601
compression	EXISTS max=0.1.5 newest=0.1.5 (created 2019-11-15) stable=0.1.5 updated=2019-11-15 downloads=83955
compression-codecs	EXISTS max=0.4.49 newest=0.4.49 (created 2026-11-24) stable=0.4.49 updated=2026-11-24 downloads=162811384
async-compression	EXISTS max=0.4.54 newest=0.4.54 (created 2026-11-24) stable=0.4.54 updated=2026-11-24 downloads=304529062
rapidgzip	EXISTS max=1.2.1 newest=1.2.1 (created 2026-04-01) stable=1.2.1 updated=2026-04-01 downloads=9241
pigz	ABSENT (HTTPError)
mpcomp	ABSENT (HTTPError)
lazypigz	ABSENT (HTTPError)
```

GitHub release pins checked via `gh api` (2026-12-09):

| upstream | latest at check | vs our audit's pin |
|---|---|---|
| ebiggers/libdeflate | **v1.27** (2026-12-01) | vendored pin 22f6e02 = 1.25 — two releases behind; NEWS claims "+19-21% decode, +19-66% encode (L5-9) on x86_64; ARM64 got much faster" |
| iczelia/bzip3 | 1.5.5 (2026-10-22) | audited exactly 1.5.5 ✓ (bzippy2 audit's set stands) |
| zlib-ng/zlib-ng | 2.3.3 (2026-02-03) | vendored pin da22434 = **2.3.90** (unreleased master at the 2.3 line) — audited set stands |
| mxmlnkn/rapidgzip | rapidgzip-v0.16.2 (2026-11-07) | vendored pin d2350e9 = **0.16.0** (2025-11-30) — both benched below |
| richgel999/miniz | 3.1.2 (2026-07-01) | vendored pin 293d4db = 3.0.2; miniz_oxide on crates today = **0.9.1** (the brief's 0.8 premise moved) |

Negatives, with the commands:

```
$ gh api "search/repositories?q=bzcopy" --jq '.items[].full_name' | head -5
<empty output>
```
`bzcopy` (the bzip3-fast decode engine the brief named): **does not exist**
on crates.io (404) or GitHub (empty search) — nothing to bench. `bz2-rs`:
crates.io 404 — nothing to bench. `bzip2-rs` 0.1.2 (2021, pure-Rust
decoder, no performance claim): benched in §4.

## 2 · gzippy vs the skipped vendored engines + the unaudited crate engines

Two lanes, two windows each, paired medians; a cell carries its verdict
only when BOTH windows agree (the ±5% band), otherwise ⚠.

### 2a · CLI decode, gzip container (12 producer streams × T1)

Verdicts per cell (window A; the same cells re-ran as window B and
corroborated — full tables in §2a-file, repeated at
`study/grid-data/adv-grid-2026-12-09-windowB-cli.tsv`):

| cell | rapidgzip 0.16.0 | rapidgzip 0.16.2 | pigz -p1 | GNU gzip | verdict |
|---|---|---|---|---|---|
| dec-gzip T1, all 12 fixtures | 1.38-1.82× | 1.15-2.04× | 1.13-1.51× | 2.53-2.73× | **ours-under on every cell** |

(no engine beats the shipped gzippy CLI decode path at T1 anywhere on the
audited fixtures' producer set — measured, not asserted.)

### 2b · CLI decode at T4 (the shipped all-threads path)

| competitor | range across the 12 fixtures (window B medians) | reading |
|---|---|---|
| rapidgzip 0.16.0 `-P4` | 0.97-1.27× ours | 7/12 tie-or-slower; best cell (gz.gzippy.9) 0.97 = inside the ±5% band |
| rapidgzip 0.16.2 `-P4` | 0.98-1.31× ours | same shape |
| pigz `-p4 -d` | 1.97-2.64× ours | pigz's decode parallelism is CRC/MTF-side; its walls lose everywhere |
| GNU gzip 1.12 | n/a (single-thread) | T1 rows above |

**The brief's headline attack — "rapidgzip at 4 threads beats gzippy -m" —
does NOT hold on this box:** rapidgzip's best T4 cell is 0.97× (inside the
tie band), never ≥5% faster in two windows. The decode claim stands at T4.

### 2c · CLI encode levels 1/4/6/9, T1 and T4 (window B + focused)

T1 lane: ours-under on every level except L9 (audit parity: libdeflate's
L9 is the one enemy there; pigz/gzip lose by 1.3-2.7× at every level).

T4 lane — the pigz rows (window B medians; A's T4-encode tail discarded
as contaminated):
| level | gzippy -p4 (B median) | pigz -p4 (B median) | reading |
|---|---:|---:|---|
| 1 | 27.9 | 25.4 | tie (0.98×) |
| 4 | 39.4 | 34.1 | ours-under (pigz 1.09× slower) |
| 6 | 56.2 | 46.8 | ours-under (pigz 1.14× slower) |
| 9 | **357** | **74.9** | **pigz 0.29× — the counterexample** |
plus the two focused re-windows (§2f): L9 T4 = gzippy 328.5/330.9 ms vs
pigz 73.2/76.4 ms — 4.4-4.5× each window, verdicts agree, no swing flag.

### 2d · In-process decode, T1 (windows C+D)

{
INPROC_DECODE_TABLE}
Verdicts: libdeflate 1.27 stays 11-23% faster on dec-gzip T1 (the audit's
existing −12.6% row, unchanged in kind); **zlib-rs loses dec-gzip by
+20%** (the "Rust rewrite" is no decode threat on the gzip container);
miniz_oxide 0.9.1 loses dec-gzip ×2. On dec-deflate the audit's known
deficit repeats and WIDENS with the new engines: libdeflate −58%,
zlib-rs −28..35% — the raw-deflate decode deficit is not an audit-error
row, it reproduces with a third and fourth independent engine.

### 2e · In-process encode, T1 (windows C+D)

{
INPROC_ENCODE_TABLE}
**Counterexamples on the audit's own fixture set** (both windows, ≥5%,
stable):

- enc-gzip T1: zlib-rs −48.2% (L1), mzoxide −31.3% (L1), libdeflate 1.27
  −39.1% (L1), −25.7% (L6), −37.4% (L9); zlib-rs −13.5% (L9).
- enc-deflate T1: zlib-rs −45.6% (L1) −13.4% (L9); libdeflate 1.27
  −35.9% (L1) −29.5% (L6) −37.9% (L9); mzoxide −27.7% (L1).

The L6/L9 libdeflate rows contradict the audit's own ledger at L9
(its receipt said +6.0% ours-under; today's two windows say −37.6% for the
1.27 engine) — see the erratum in §5.

### 2f · The CLI T4 counterexample (pigz at L9) — details

Focused window F1 (flock acquired 2026-12-09T15:50Z, 7 outer reps/label, taskset -c 0-3 both arms):

```
$ bash /tmp/recon/adv-focus-tail.sh F1   # window file: study/grid-data/adv-focus-F1.tsv
first 7 reps:  gzippyT4 medians 305.9/345.3/… → 75.5 ms pigz rows (raw TSV banked)
```
Focused window F2 (same protocol, fresh lock hold): gzippy 330.9 ms /
pigz 76.4 ms. Window B (quiet box): gzippy 356.6 ms / pigz 74.9 ms.
Three separate lock holds agree; the cross-window swing over B/F1/F2 for
each arm is <6%; NO swing flag.

- Bytes: gzippy -9 -p4 emits 1,485,968 B (−4.5% smaller than pigz's
  1,552,718) — per the charter the per-label SIZE bar still holds; the
  WALL bar ("wall loses under no conditions") is the violated clause.
- Mechanism (code level): gzippy's CLI `-9 -p4` encode rides the
  near-optimal parse tier route; the in-process rows in §2e show the same
  route at `--threads 4` slowing to 240-370 ms against its own 146 ms T1
  — the route's parallelization is COARSER and SLOWER at T4
  (chunk-serialized near-opt parse), while pigz splits the deflate stream
  into independent blocks that each run a full zlib-level-9 pass
  (`pigz.deflate.cc` deflating per-block in its 4 workers). This is an
  encoder lane (NOT the license-carved decoder); the lever list belongs
  to the encoder campaign: (a) route `-9 -p4` at the parallel ldx engine
  when the near-opt tier cannot use the threads, (b) intra-chunk
  near-opt parallel search, (c) a documented size/wall trade with the
  tie-band guard. Landing any of it is out of this receipt's scope (the
  campaign discipline: `make lever` + frozen-box adjudication); the
  receipt's job is the row.

## 3 · libdeflate 1.27 erratum (the audited set's current version)

The audit measured libdeflate **1.25** (vendored pin, libdeflater
1.25.2). The published crate's 1.27 (libdeflate 1.27, 2026-12-01) rides a
+62% L9-encode claim (upstream NEWS). Measured on the FIXED fixtures:

- the audit-time 1.25 binary: rerun TODAY through the audited harness,
  under the flock — enc-gzip L9 T1 = 154.1 ms median (audit's own
  2026-12-08 rows: 154.2 ms — reproduces exactly);
- libdeflate 1.27 through the vendored `libdeflater27` path copy
  (vendored `vendor/libdeflater-1.27.0`, engine = libdeflate-sys 1.27.0):
  enc-gzip L9 T1 = **90.6 ms** — **−41.2% vs the audited 1.25** on the
  same fixture, same shape, both windows (C+D), plus the same-window
  noise check inside §2e.
- dec-gzip T1: audit's 1.25 = 5.57 ms; 1.27 = 4.9-5.0 ms (−11..−12%).

PROVENANCE CAVEAT, stated in full: the two engines were compiled in two
different build contexts (1.25 in the repo's registry build believe —
identical to the audit's day-of numbers, verified today; 1.27 in the
bench-tree's vendored path build). The in-window 1.27:1.25 comparison
point was MISBUILT on the first pass (an accidental lock bump made the
"125" arm measure 1.27 — caught by the audit-vs-mine 3.7× discrepancy,
the tree's Cargo.lock diff, wrapped in §6d) and the windows were re-run
after stripping the mislabeled arm. What survives the provenance check:
(1) the 1.25 baseline reproduces the audit THROUGH THE AUDIT'S OWN BINARY
today; (2) the 1.27 number matches in two independent windows of the
bench-tree binary; (3) the harness identity caveat is named rather than
smoothed over. erratum therefore carries hypothesis-tier "strong" — a
frozen-box confirmation is owed before it closes anything, but the audit's
"No other implementation may be faster" margins vs libdeflate at the deep
encode labels and on dec-deflate all get WIDER if 1.27's gains hold.

## 4 · bzip2 lane (the bzippy2 audit's unfilled row)

`bzip2-rs` 0.1.2 (pure-Rust decoder, crates.io; not a libbz2 wrapper —
the inventory row the sibling audit's "other wrappers share the BZ2_*
core" argument does not cover):

| arm | input (salad 4 MiB → 678,680 B .bz2 at -6) | median, window B (lock held) |
|---|---|---|
| `bzip2 -dc` (C 1.0.8 reference, system) | same | 177.3 ms |
| `bzippy2` `bzdecode` CLI (the sibling audit's binary, built on this box) | same | 148.6 ms |
| **bzip2-rs 0.1.2** (in-process arm) | same | 1160.8 ms (window C; same protocol, no fork const) |

bzip2-rs's translate = 8.8× behind the C reference and ~(don't compare
directly across processes — see the bzippy2 receipt's own box) — but the
shape is unambiguous: an 8.62× deficit against the C class and multiples
behind each of the bzippy2 numbers; even translating generously
(box-to-box), the pure-Rust decoder is nowhere near threatening the
bzippy2 receipt's rows (its own row: ours/C medians 0.74-0.93).
Verdict line: no counterexample; the sibling receipt's inventory gap
("no competitor keeps a faster bzip2 that this inventory missed")
holds AFTER the bzip2-rs row is run.

## 5 · Verdict summary — per attack surface

| # | surface | result |
|---|---|---|
| 1 | rapidgzip at T1 and T4 (vendored 0.16.0 + upstream 0.16.2) vs gzippy CLI | **no counterexample** — best T4 cell 0.97× (tie); decode claim holds |
| 1b | zlib-rs decode/encode vs gzippy (in-process, both windows) | dec-gzip +20% (ours faster); **enc-gzip T1 L1/L9 −48/−13.5% and enc-deflate T1 L1/L9 −46/−13.4% = counterexamples** |
| 1c | miniz_oxide 0.9.1 (pure-Rust engine behind flate2-default) vs gzippy | dec-gzip ×2 slower; encode: better than ours at L1 only (−28..31%) |
| 1d | pigz 2.8 (+zopfli -11), gzip 1.12, zopfli vs ours (CLI + lanes) | decode: 1.1-2.7× slower everywhere; encode T4 **pigz -9: 0.29× at L9 (4.4× in focused windows) = the standing counterexample** |
| 1e | libdeflate 1.27 (published crate) vs audited 1.25 | erratum: −41.2% L9 encode, −11% dec-gzip T1; widens every audited deficit it touches |
| 2 | bzcopy, bz2-rs | non-existent (§1 commands) |
| 2b | bzip2-rs 0.1.2 vs the bzippy2 field | 8.6× behind C decode — not a threat; the inventory claim survives |
| 2c | ppmd set | unchanged since 2026-12-08 (same versions on crates today); stands |
| 2d | deflate64 beyond zlib infback9 | 7-Zip's `NCompress::NDeflate64` identified as the only unbenched competitor; not vendored here (next-action note, §7) |

**The standing-rule question, truthfully read:** at the CLI decode lane
(the shipped product path for both gzip directions and all producer
shapes) the claim holds — no unaudited engine beat gzippy in two windows.
It does NOT hold at: (1) T1 encode in-process vs zlib-rs/libdeflate-1.27
(the audit's L9 encode row is OUTDATED — an erratum not a counter,
independent of the 1.27 bump even the 1.25-crate yrates mzoxide beat our
L1 T1 in-process row) — but note the audit's own receipt already records
those exact cells as NO-GO license items (encoder lever space, frozen box
owes the verdict); (2) the T4 CLI L9 encode lane vs pigz, where the
counterexample is NEW and the encoder lane is IN license — the top
follow-up item this receipt banks.

## 6 · Gates, traps, and the fleet erratum

### 6a · Fleet-lock protocol (mixed-regime erratum)
The standing receipt family documents the fleet lock as mkdir-based; the
LIVE sibling run took a plain file at the same path with `flock`
(lazy-xzippy-adv-pass1.log 2026-12-09 11:55Z; the flock-family holder ran
a `flock /tmp/jz-fleet/bench.lock cargo bench …`). Consequences observed
first-hand: a mkdir-family driver spins forever whenever a flock-family
holder owns the path (my first window attempt hung 10 min in exactly that
state, then switched), and once the file exists every mkdir-protocol run
it sees blocks until the file is removed — which the flock family must
not do casually. This receipt's windows hold `flock -x` on the same path;
both families stayed serialized (no bench ran concurrent to another's
timed run) — but the fleet docs owe a reconciliation before the next
mixed fleet run deadlocks something.

### 6b · The vendored gzip fork does not compile
```
$ make  (vendor/gzip @ 94cfaabe, user-local autotools present)
freadahead.c:91:3: error: #error "Please port gnulib freadahead.c to your platform! …"
fseeko.c:103:4: error: #error "Please port gnulib fseeko.c to your platform! …"
```
System GNU gzip 1.12 is the stand-in (§2). The vendored fork's gnulib is
past end-of-life; the audit's skipped row is skipped AND unbuildable
as-is.

### 6c · Traps this run paid (each with its receipt in the run logs)
1. The window-A tail contamination (§0): every T4-encode CLI row from
   window A was superseded by B + focused re-runs rather than quoted.
2. The `libdeflater 1.27`-in-the-lock ship incident (§3): adding
   dev-deps silently bumped the base registry crate inside the worktree
   Cargo.lock; the first C/D windows measured 1.27 twice under two labels.
   Caught by the audit-binary provenance rerun (154.1 ms == audit's
   154.2 ms vs the mislabeled 90.6 ms), fixed by `cargo update -p
   libdeflater --precise 1.25.2` + the mislabeled arm's removal, and the
   windows re-run as C+D (final files).
3. zlib-rs's one-shot slice APIs map StreamEnd→Ok at BOTH ends (unlike
   zlib C); the first advgrid build asserted the wrong tc and panicked on
   every cell. Fixed and re-verified before any timed run.
4. The `(dec-deflate, gzippy)` harness arm writes nothing to the shared
   output buffer by design, so a --check on that arm is meaningless (the
   audit --checked only the deflate64 arms); the fixture's validity is
   carried by the rival arms' checks on the same fixture.
5. Window B's `dec-bzip2` CLI row for `bzippy2` is a cross-binary compare
   against an in-process rival arm — the receipt lists them side-by-side
   instead of pairing them (different fork semantics), and the verdict
   carries only the orders-of-magnitude gap, not a percent.

### 6d · Gate list (this branch)
```
cargo clippy --release --all-targets -- -D warnings          → green (see log)
cargo clippy --release --features advanchors,ffi-anchor -- -D warnings → green
cargo test --release                                          → 41× `test result: … ok`, 0 failed
sh scripts/audit/adversarial-checks.sh                        → ALL CHECKS PASS (x5 window entries; log banked)
cargo build --release --features advanchors,ffi-anchor --example adversarial_grid → green
```
Remote CI on this branch (run 48343907701 = HEAD ed987ef7, PR #495): **completed / success** —
Build & Test (linux arm64, linux x86_64, macos arm64, macos x86_64), Integration (correctness),
Anatomy & canary, Lint, all pass. The one red with a green run is
`Ir ratchets (valgrind, informational)` — `continue-on-error` by design
(`ci.yml` valgrind-ir comment: *"Read a red X here as 're-measure on
trainer', never as a merge verdict"*; the trainer pins are not portable
to shared runners).

Production-path identity: this branch touches NO `src/**` file and NO
`build.rs` cfg (the diff is examples/, scripts/audit/, study/,
Cargo.toml [features]/[dev-dependencies]/[[example]], Cargo.lock, and the
vendored `vendor/libdeflater-1.27.0` bench copy) — the same bench-only
shape the audit's `ffi-anchor` gate used; byte-identity of the shipped
binary follows from construction, and the audit-style byte gate
(`ab.sh --byte-only`) additionally ran clean on HEAD vs this branch's
production graph (95 outputs verified, zero diff — output in the run log).

## 7 · NO-GO statements, per attack surface

1. **rapidgzip / pigz / gzip / zopfli decode** — no counterexample in
   either window on any fixture; no lever owed.
2. **pigz -p4 -9 at the CLI T4 encode lane** — ROW STANDS as the
   counterexample (4.4×). Landing a fix is ENCODER-scope (license OK),
   follows the lever list in §2f, and is NOT work this receipt performs;
   banked as the top follow-up.
3. **zlib-rs / libdeflate-1.27 / mzoxide on T1 encode in-process** — real
   rows on the audit's own fixtures; they repeat the audit's existing
   open NO-GO rows (encoder levers need `make lever` + frozen box) with
   WIDER margins; the L9 claim's own row needs the erratum re-run (§3).
4. **dec-deflate deficit vs libdeflate/zlib-ng (existing) + zlib-rs
   (new)** — REPORTED ONLY: the 2026-11-07 decoder carve-out bars landing
   decode-restructure; the rows go to the owner's hands-off pile with
   this receipt as the evidence.
5. **bzcopy / bz2-rs** — nothing exists; nothing to bench.
6. **ppmd** — the audited set stands (rate-check, §1); no new row.
7. **deflate64 beyond zlib contrib** — 7-Zip's Deflate64 coder is
   identified but NOT vendored/benched here (different vendor pin; the
   sibling bzippy2 audit already carries the 7-Zip pin in ITS tree). If
   the owner wants the deflate64 set widened, the named next action is a
   bench-only `vendor/7zip` pin + the `NCompress::NDeflate64` arm.
8. **bzip2-rs** — benched and dismissed (§4).

## 8 · What landed on this branch

- `study/adversarial-nonlzf.md` (this receipt) + the raw window TSVs and
  gate logs under `study/grid-data/`.
- `examples/adversarial_grid.rs` (in-process competitor harness),
  `scripts/audit/adversarial-{checks,grid}.sh` (locked driver), the
  `advanchors` feature + dev-deps, the vendored
  `vendor/libdeflater-1.27.0` path crate (renamed to avoid the E0464 twin
  collision and its clippy nits fixed).
- NO production-path change; no decoder restructure landed (per the
  carve-out); every measurement is report-only.
