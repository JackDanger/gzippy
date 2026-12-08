# Confidence audit — gzippy (deflate/gzip/zlib decode+encode + deflate64)

Standing-rule receipt. Confidence question: **"No other implementation may be
faster."** Verdict per section, then per-competitor rows, then every slower
row's mechanism at code level with the lever list — each either followed by a
landed fix (byte-identity gates) or a NO-GO receipt.

## Provenance (every number names its command)

- Box: shared audit box (`/tmp/jz-fleet/bench.lock` taken for every measured
  run), 4-core aarch64 Linux, no CPU freeze available, co-runner audit agents
  share the machine. **All wall numbers here are hypothesis-tier** (CLAUDE.md
  frozen-box clause); the sub-5% racer band is TIE-WITHIN-NOISE by protocol.
- Vendored anchors (depth-1 submodules):
  - `vendor/libdeflate` 22f6e02 (libdeflate 1.25) bound via `libdeflater`
    1.25.2 (statically linked, the published crate).
  - `vendor/isa-l` 55916f5 (igzip-class C; compiled by the vendored
    `vendor/isal-rs/isal-sys`, driven through the published `isal` 0.5.3 API).
  - `vendor/zlib-ng` da22434 via flate2 1.1.9 / libz-ng-sys 1.1.28 — the
    backends the production binary already links.
  - `external/zlib` 51b7f2a = **zlib 1.3.1** — cc-built by build.rs behind the
    bench-only `ffi-anchor` feature (+ `contrib/infback9/inftree9.c` for the
    deflate64 decode reference).
  - `external/miniz` 293d4db = **miniz 3.0.2** — cc-built with
    `MINIZ_NO_ZLIB_COMPATIBLE_NAMES` (mz_* namespace).
- Harness + driver + analyzer (all bench-only):
  - `cargo build --release --features ffi-anchor --example confidence_grid`
  - `bash scripts/audit/confidence-grid.sh /tmp/audit-fixtures/all-6.8m.bin 1,4,6,9 5`
    → EXIT=0, 1,065 TSV rows →
    `study/grid-data/grid-2026-12-08-final-5iters.tsv` (run 2);
    the corroboration run at 7 iters (1,211 rows) is
    `study/grid-data/grid-2026-12-08-aarch64-7iters.tsv` (run 1). All
    verdicts below agree across both runs where the codec set matches.
  - `python3 scripts/audit/analyze-receipt.py <tsv>` — paired medians; verdict
    bands OURS-UNDER / TIE-WITHIN-NOISE (±5%) / WE-ARE-SLOWER. Tables:
    `study/grid-data/final-grid-tables.md` (+ zlib-section rerun file).
  - `scripts/audit/c_driver.c`: zlib-routing rows run as SUBPROCESS arms on
    every competitor (one driver binary per rival) AND ours through the
    gzippy CLI — every arm pays the same fork constant because gzippy's
    zlib route is CLI-only (there is no lib API for zlib).
- Raw input: `corpus/silesia_blocks/*.bin` concatenated → 6,994,357 B
  (`all-6.8m.bin`). Decode fixtures are each codec's own one-shot stream at
  the producer level in the fixture name; every decoder decodes EVERY
  producer's stream.
- Per-section row shape: `median bytes/ns` printed as MB/s of the
  compressed-input stream (in_len column).
- Levels: decode rows have no level knob (the level in the row names the
  producer's effort; libdeflate-9 producer streams are the hardest case).
  Encode rows run per-label: ours 1/4/6/9 vs zlib/zlib-ng/miniz 1/4/6/9;
  libdeflate 1/4/6/9 of its 1-12; isa-l caps its scale at 3 (its L2/L3 rows
  both run its strongest parser).

## Verdict summary per section

| section | competitor | verdict (worst margin) |
|---|---|---|
| dec-gzip (T1) | libdeflate | **WE-ARE-SLOWER −12.6%** |
| dec-gzip (T1) | isal | OURS-UNDER +110%…+132% |
| dec-gzip (T1) | zlib | OURS-UNDER +108%…+149% |
| dec-gzip (T1) | zlib-ng | OURS-UNDER +38%…+53% |
| dec-gzip (T1) | miniz | OURS-UNDER +68%…+97% |
| dec-gzip (T4 shipped) | any | **zero parallel gain** at 4 threads on 6.8 MB (T4 == T1 ±1%) — anomaly receipt |
| dec-deflate (T1) | libdeflate | **WE-ARE-SLOWER −54.7%** |
| dec-deflate | zlib-ng | **WE-ARE-SLOWER −25.8%** |
| dec-deflate | isal | OURS-UNDER +14%…+19% |
| dec-deflate | zlib / miniz | ties (±2%) or ours-under on longer-block producers |
| dec-zlib (CLI arms) | libdeflate | **WE-ARE-SLOWER −63.9%…−79.3%** |
| dec-zlib | zlib-ng | **WE-ARE-SLOWER −43.8%…−68.9%** |
| dec-zlib | isal | **WE-ARE-SLOWER −5%…−49%** |
| dec-zlib | zlib | WE-ARE-SLOWER −43%…−46% |
| dec-zlib | miniz | tie at L1, WE-ARE-SLOWER −42%…−45% deeper |
| dec-deflate64 | zlib contrib infback9 | **OURS-UNDER +57.5%** (ours 165 MB/s vs 105) |
| enc-gzip (T1) | libdeflate | L1 −35.6%, L4 tie, L6 −13.1%, **L9 OURS-UNDER +6.0%** |
| enc-gzip | zlib-ng | L1 −40.4%, L4 +16.6% ours, L6 +7.8% ours, L9 −10.1% |
| enc-gzip | isal | L1 −35.9% (labels ≥2 = their strongest) |
| enc-gzip | zlib / miniz | OURS-UNDER everywhere (+29%…+261%) |
| enc-deflate (T1) | libdeflate | L1 −36.2%, L4 tie, L6 −16.7%, L9 OURS-UNDER +5.8% |
| enc-deflate | zlib-ng | L1 −41.5%, L4 +9% ours, L6 tie, L9 −10.3% |
| enc-deflate | isal | L1 −36.7% |
| enc-deflate | zlib / miniz | OURS-UNDER ≥ +26% everywhere |
| enc-zlib (CLI arms) | libdeflate | L1 tie, L4/L6 ours-under, **L9 WE-ARE-SLOWER −52.1%** |
| enc-zlib | zlib-ng | L1 −11.4%, L4/L6 ours-under +30..42%, L9 −59.4% |
| enc-zlib | isal | L1 tie, L4/L6 ours-under, L9 −79.2% |
| enc-zlib | zlib | +95%…+169% ours-under, L9 −26.8% |
| enc-zlib | miniz | OURS-UNDER at every level |
| enc-deflate64 | others | N/A — no audited vendor encodes deflate64 |

Full tables (every (section, level, threads, fixture, codec) row):
`study/grid-data/final-grid-tables.md`.

## Slower rows — mechanism at code level + lever list + landed fix or NO-GO

1. **dec-deflate −54.7% vs libdeflate (constant across all six producer
   streams; ours decodes the isal/deflate64-shaped streams 2× faster yet still
   lose to libdeflate's one-shot on the same bytes).**
   Mechanism (code level):
   - `gzippy::decompress_raw` (src/lib.rs:304 → `decompress_raw_bytes`) and
     the gzip entry both land on the resumable tether inflate with
     growing-buffer allocation per call; libdeflate's one-shot
     `libdeflate_deflate_decompress` writes into a caller-preallocated
     buffer with a single-pass state machine.
   - the fast loop: `src/decompress/parallel/asm_kernel.rs` is cfg-gated to
     `x86_64 && linux` by build.rs — **aarch64 ships the pure-Rust fallback**
     (byte-identical scalar loop, no hand-scheduled Huffman/table decode).
   Levers: (a) caller-buffer decode API, (b) an aarch64 asm/NEON kernel port,
   (c) single-shot entry that skips resumable bookkeeping at known end.
   **NO-GO receipt:** CLAUDE.md's 2026-11-07 decoder carve-out — decompression
   performance restructuring is out of license; only demonstrated decoder
   DEFECTS may be separately PR'd. The x86 anchors are still the shipped-form
   authority; the aarch64 decode deficit is a hand-the-owner finding, not
   unilateral work landed here.

2. **dec-gzip −12.6% vs libdeflate at T1** — same mechanism family (pure-Rust
   fast loop on aarch64 + ParallelSM per-chunk setup on a 6.8 MB member).
   Same levers; same NO-GO license.

3. **dec-gzip zero parallel gain at 4 threads (T4 == T1 ±1%).**
   `classify_gzip` routes every single-member stream to the ParallelSM chunk
   pipeline (`decompress_single_member_for`, DecodePath::ParallelSM); 6.8 MB →
   ~4 chunks; the measured wall does not drop on this 4-core box. Candidate
   mechanisms: scheduler/assembly overhead ≈ compute at this size, or
   co-runner contention. NO-GO (decoder); a frozen-box re-measure is the named
   next action before any lever exists.

4. **enc rows at T1: libdeflate/zlib-ng/isal ahead at L1 (−36…−41%), and at
   the mid labels (L6 −13%…−17% vs libdeflate); ours at L9 (+6% over
   libdeflate) and ahead of zlib/optima-class engines.** Mechanism (code
   level): the T1 encoder is `src/compress/ldx` (the decision-for-decision
   port of libdeflate's `deflate_compress.c`), measured 1.03–1.11× of C on
   the FROZEN x86 box (CLAUDE.md status box). On THIS aarch64 box the x86
   SIMD match-extension/lz_extend/table-build paths in `src/compress/ldx/*`
   have NO arm64 port (x86_64-only), while libdeflate/zlib-ng compile their
   loops to tuned aarch64 code; the L1 route (igzip-derived hash3@256) also
   carries no NEON extensions.
   Levers: NEON ports of the ldx match-extension/lz_extend/table-build set,
   and an L1 hash3 revisit on arm codegen. **NO-GO receipt:** no lever may
   ship from an unfrozen box — landing the fix requires `make lever` +
   fulcrum on the frozen box with tie-guard; these rows earn the
   right-to-propose only.

5. **enc-zlib L9 −26.8…−79.2% and dec-zlib −42…−79%.** Mechanism: ours' `-z`
   L9 rides the near-optimal parser tier (`parse/near_optimal`), a far
   deeper algorithm than libdeflate's L9 — per-label semantics, so the
   "slower" row carries a size win convention; and the CLI decode route is
   single-threaded (`decompress_zlib_turbo`, src/decompress/mod.rs:888) while
   every rival is a one-shot single-thread C library. Also the process start
   constant (~2–3 ms exec) rides both zlib-section arms by protocol.
   Levers: zlib-container decode as a ParallelSM route (today CLI-only,
   single-thread), lib-API route for zlib. **NO-GO:** decode work is out of
   license (item 1's carve-out) and the encode-direction L9 gap is the level
   semantics the shipper chose (level-9 = near-optimal parser, not a
   libdeflate-shaped pass — the size/wall bar owns it on the frozen box).

6. **dec-deflate64: OURS-UNDER +57.5%** — no fix owed; ours is the only
   audited implementation with a fast deflate64 decoder (the competitor,
   zlib contrib infback9, is itself an unfused callback-API decode).

## Gates (every line names the command that produced it)

- `cargo clippy --release --all-targets -- -D warnings` → Finished clean
  (2026-12-08).
- `cargo clippy --release --features ffi-anchor -- -D warnings` → Finished
  (manifest informational notes only).
- `cargo test --release` → exit 0; 21 `test result:` lines all `0 failed`
  (2026-12-08).
- `scripts/perf/ab.sh --byte-only` → `byte identity: OK (96 outputs, levels
  2,4,9, -p1)` — the production graph carries ZERO diff in this change: the
  anchor sources compile only behind the bench-only `ffi-anchor` feature and
  land no cfg in a default build.
- Deflate64 decode self-check: both `dec-deflate64` arms byte-verified
  (`--check` against the raw file) in the smoke pass.

## Rows NOT measured, and why

- `pigz`, `rapidgzip`, `zopfli` (under vendor/): not on the standing-rule
  anchor list for this audit; they stay vendored as-is.
- isa-l DEF64: isa-l ships no deflate64 codec; the audited-set row is N/A.
- Windows: this crate's decode anchors are x86_64/aarch64 Linux (per
  build.rs); no other target was bundled for this audit.
