# FFI-anchor encode study: each native section next to its C counterpart

Branch `perf/ffi-anchor-encode`. Box: termag aarch64 **Neoverse-V1**, 4 cores, **unfrozen**. Wall numbers
are hypothesis-tier per CLAUDE.md, and a local delta under 5% is a tie. Sizes and decision checksums are
deterministic.

## What was built

* **C anchors, vendored.** `vendor/libdeflate` (v1.25, `22f6e02`) and `vendor/isa-l` were already submodules.
  They are now marked `shallow = true` (`.gitmodules`) and are compiled only behind the new
  `ffi-anchor` cargo feature (`build.rs::build_ffi_anchor`). The shipped binary never enables that feature.
  * `src/compress/ldx/anchor/ffi_anchor.c` `#include`s libdeflate's `deflate_compress.c` verbatim, so its
    `static forceinline` sections (hc/ht matchfinders, `deflate_finish_block`) are callable one at a time.
    The exported `libdeflate_*` symbols are renamed with `-D` so they cannot collide with `libdeflate-sys`.
    It is built at `-O2` with no `-march`, which is libdeflate's own build.
  * isa-l: `crc/aarch64/crc32_gzip_refl_3crc_fold.S` (the kernel isa-l's own dispatcher picks on a
    CRC32+PMULL core that is not N1/A57/A72) and `igzip/aarch64/igzip_isal_adler32_neon.S`. Both are renamed
    because zlib-ng also exports `adler32_neon`.
* **Drivers with the same loop shape on both sides** (`src/compress/ldx/anchor/mod.rs`). Each section returns
  a decision checksum, and `tests/ffi_anchor_gate.rs` requires C == Rust for every section on every class:
  hc walk decisions, final hc table state, ht decisions, the emit bitstream byte-for-byte (and it inflates),
  and crc/adler values. A timing row therefore cannot compare two different amounts of work.
* **Fixed buffers**: `anchor::gen(class, size, seed)`, a pure function. The classes are text (Zipf words),
  wasm (LEB128/opcode idioms plus a data section), binary (random / int tables / f32 / records / sparse),
  and mix (64 KiB interleave). The grid is 1/4/16 MiB × 5 seeds.
* **Two instruments.**
  * `benches/ffi_anchor.rs` is the requested criterion grid. One iteration covers all 5 seeds.
    It is summarized by `study/ffi_anchor_summarize.py`.
  * `examples/ffi_anchor_ratio.rs` is the falsifier-grade table. For each (round, seed), both arms run
    back-to-back in ABBA order and the **paired** ratio ours/C is recorded. The table reports the median
    and min..max over 15 pairs (3 rounds × 5 seeds).
    It also has `--solo` (one arm only, for `perf stat`) and `--size-table`.

Sections: `hc_walk` at depth/nice 6/10, 35/65 and 600/258 (shallow AND deep, hard stop #3); `hc_fill`
(`skip_bytes` insert-only); `ht_walk` (the L1 table); `emit` (`deflate_finish_block` = Huffman build +
block-type choice + header + sequence writer, replaying one fixed block plan); `crc32`; `adler32`.

## Per-section results (ratio = ours / C, median of paired ratios; < 1 means ours is faster)

**Before** comes from the first run on this branch, before any native change: 1 MiB, 3 rounds, same harness.
**After** is the range over all 4 classes × 3 sizes from `study/ffi-anchor-ratio-final.tsv`
(binary sha256 prefix `d618a214f16389a1`).

| section | anchor | before (1 MiB) | after (1/4/16 MiB, all classes) | verdict |
|---|---|---|---|---|
| hc_walk d6/10 (L2 search) | libdeflate | 1.005–1.036 | **0.953–1.006** | ≤ C except binary 1.006 (tie; see receipt) |
| hc_walk d35/65 | libdeflate | 0.950–1.004 | **0.948–0.989** | ≤ C |
| hc_walk d600/258 (L9 search) | libdeflate | 0.939–0.954 | **0.934–0.939** | ≤ C |
| hc_fill (table insert) | libdeflate | 0.990–0.995 | **0.989–0.996** | ≤ C |
| ht_walk (L1 table) | libdeflate | 1.121–1.183 | **1.008–1.055** | NO-GO receipt (below) |
| emit (huff + flush) | libdeflate | 1.106–1.126 | **0.964–1.004** | ≤ C (1.004 = wasm 1 MiB, inside spread 0.979–1.027) |
| crc32 (crc32fast) | libdeflate | 1.004–1.008 | 0.963–1.055 | NO-GO receipt (below) |
| crc32 (crc32fast) | isa-l 3crc_fold | 0.977–0.999 | 0.987–1.063 | NO-GO receipt (below) |
| adler32 | libdeflate dotprod | **21.1–22.0** | **0.989–1.023** (4 MiB, 10 rounds: 1.003–1.011) | tie at the memory bound |
| adler32 | isa-l adler32_neon | **9.6–9.7** | **0.452–0.554** | ours ~2x faster |

Whole raw-DEFLATE encode, as context (gzippy `ldx::compress_into` vs `libdeflate_deflate_compress`):

| level | ours / libdeflate | note |
|---|---|---|
| L2 | 0.967–1.001 | same config, byte-identical output |
| L4 | 0.954–0.998 | same config, byte-identical output |
| L6 | **1.115–1.195** | **different config by design**: ours is depth 128 + `good_match` 8 (zlib arm), libdeflate is 35/65. That search buys −0.21% size (table below). This is a level-map trade, not a section gap. Flagged, not touched. |
| L9 | 0.914–0.929 | same config, byte-identical output |

## What changed in native code, and why (vendor diff first, per hard stop #1)

1. **adler32** (`src/compress/zlib_container.rs`): the scalar per-byte loop became a port of libdeflate's
   `adler32_arm_neon_dotprod` (4×`udot` against ones + 4×`udot` against weights 64..1 per 64 B), runtime-
   dispatched on `dotprod`, plus libdeflate's 4-way `ADLER32_CHUNK` as the generic arm. It went from
   1.5 GB/s to 27–31 GB/s. The test `adler32_arms_match_the_definition` checks every length class, misaligned
   starts and an all-0xff overflow case against the RFC 1950 definition.
2. **lz_extend** (`matchfinder_common.rs`): aarch64 now runs the vendor's word loop (`lz_extend_word`:
   `xor; rbit; clz`) instead of a 16-byte NEON compare with a positional-mask locate. It was measured at
   shallow and deep depth before being kept. Effect: hc d6 1.010–1.037 → 0.956–1.016, d600
   0.938–0.954 → 0.934–0.944, ht 1.12–1.18 → 1.04–1.13. The NEON variant and its test were deleted
   (a measurement beat them). x86 keeps SSE because there was no x86 box in this study.
3. **ht_matchfinder_longest_match**: rewritten to the C's BUCKET_SIZE==2 control flow, addressing
   candidates as `in_base[cur_node]` (one base register + sign-extended index) instead of
   `in_next - (cur_pos - cand)`, which cost 3 extra ALU ops per probe. ht 1.12 → 1.05 on binary.
4. **emit**: (a) `#[inline(never)]` on `deflate_flush_block`, the shape C has. Inlined into its caller,
   LLVM spilled the sequence base, the block base and a length-table base, and reloaded 3 stack slots per
   sequence (seen in `perf annotate`). emit 1.11–1.14 → 1.03–1.05. (b) The sequence list is walked with a
   pointer (`seq++`, as C does) instead of `sequences[idx]`. That removed an `add base, idx, lsl #3` from
   the loop-carried sequence-load path. emit → 0.953–0.996. Our emit now executes ~12% fewer instructions
   than C's, and IPC is now level with C's.

**Output bytes are unchanged by every change above.** `scripts/perf/ab.sh -l 1..9 -p 1,4 --byte-only`:
"byte identity: OK (576 outputs, levels 1,2,3,4,5,6,7,8,9, -p1,4)", main vs this branch, all decoded
through an independent decoder.

## Shipped-binary wall: main vs branch (CLI, `scripts/perf/ab.sh -l 2,4,6,9 -p 1,4`, interleaved, median of 5)

| level | -p1 B/A | -p4 B/A |
|---|---|---|
| L2 | **0.971** (104.6 → 101.6 ms, raw spread < 0.5%) | 0.986 (tie, spread ~10%) |
| L4 | 0.999 | 1.019 (tie, spread ~12%) |
| L6 | **0.976** (202.5 → 197.6 ms) | 1.036 (tie, A spread 123–142 ms) |
| L9 | 1.002 | 0.980 (tie, spread ~20%) |

Byte identity: OK on all 256 outputs of that run. Every -p4 cell is a local tie (spreads are larger than the
delta), and the frozen box adjudicates the real number. The -p1 L2/L6 gains follow the emit win (emit runs
at every level).

## Size: within 2% of libdeflate at matched L0–L9 (deterministic, `--size-table 4`)

gzippy's shipped T1 path (`encode_gzip_bytes_to_vec`) vs `libdeflate_gzip_compress`, summed over 5 seeds ×
4 MiB per class. Every gzippy output was round-tripped (exact equality) through **gzippy's decoder,
libdeflate's and zlib-ng's** before its size counted. Full table: `study/ffi-anchor-size-table.tsv`.

| level | ALL Δ vs libdeflate | worst class |
|---|---|---|
| L0 | +0.000% | +0.000% |
| L1 | −5.522% | wasm **+0.549%** (max over all cells) |
| L2 | +0.000% | +0.000% (byte-equal) |
| L3 | −1.607% | binary −0.605% |
| L4 | +0.000% | +0.000% (byte-equal) |
| L5 | −0.003% | mix +0.031% |
| L6 | −0.206% | binary +0.045% |
| L7 | −0.140% | binary +0.021% |
| L8 | −0.010% | binary +0.006% |
| L9 | +0.000% | +0.000% (byte-equal) |

## NO-GO receipts (sections not at ≤ C, with the reason)

* **ht_walk 1.008–1.055.** This section is **not on any shipped path**: production L1 routes to the
  igzip-derived encoder (`level_uses_ldx` excludes 1, `src/compress/deflate/mod.rs`). After changes 2+3,
  instructions are within ~2% of C (perf stat, 4 MiB binary ×10: 970M vs 950M net). The remaining gap is
  inside the local 5% tie band. Further alignment would serve a dead route, so it stops here. If L1 ever moves
  to ldx, this is the first section to reopen.
* **hc_walk d6 on binary 1.006 (1.001–1.013).** Ours executes **9% fewer instructions** than C there
  (1,617M vs 1,774M, 4 MiB × 10), and cycles are +1%. That is a tie, and the other three classes are
  0.953–0.977.
* **crc32 (`crc32fast::hash`, the shipped gzip trailer call) 0.963–1.063.** It ties or wins at 1 and 16 MiB.
  At 4 MiB it sits 1.03–1.07 behind both anchors (10-round re-run). In absolute terms: crc runs at
  ~19 GB/s and L2 encode at ~100 MB/s, so crc is ~0.5% of L2 wall, and a 5% crc gap is ~0.03% of wall.
  The lever, if wanted, is a native port of libdeflate's `arm/crc32_impl.h` pmull+crc kernel to replace the
  crate. Not taken in this PR.
* **deflate64 window walk: no anchor exists.** `grep -rli deflate64 vendor/libdeflate vendor/isa-l` → 0 hits.
  Neither library implements Deflate64, encode or decode. The only rival is 7-Zip (not vendored). The decode
  side was settled against 7zz in PR #490 (`docs/board/deflate64-decode-wall-2026-12-05.md`), and CLAUDE.md
  freezes decoder performance work. No row.
* **whole_l6 1.12–1.19**: not a section gap. It is the shipped L6 config (see the table above). Re-tuning
  the level map is a size/wall board question for the frozen box, outside this study.

## Census rows / the umbrella census

The 7zippy umbrella census (`7zippy-census`, deflate lane: encode 0.094–0.546x, decode 0.41–0.71x of 7zz in
receipt v19) **cannot be re-run against this branch from here**:

1. 7zippy pins `gzippy = "0.8"` from crates.io.
2. gzippy 1.0.2 no longer exports the `deflate_encode`/`deflate_decode` it calls.
3. `7zz` is not installed on this box.

The umbrella re-run is owed on 7zippy's side once it bumps gzippy. Until then, the in-repo census rows are
the whole-encode lanes above (ours vs libdeflate L2/L4/L6/L9 × 4 classes × 3 sizes) plus the CLI A/B.

## Reproduce

    git submodule update --init --depth 1 vendor/libdeflate vendor/isa-l vendor/isal-rs
    cargo test  --release --features ffi-anchor --test ffi_anchor_gate          # decision gate
    cargo run   --release --features ffi-anchor --example ffi_anchor_ratio -- --sizes 1,4,16 --rounds 3
    cargo run   --release --features ffi-anchor --example ffi_anchor_ratio -- --size-table 4
    cargo bench --features ffi-anchor --bench ffi_anchor && python3 -I study/ffi_anchor_summarize.py
    scripts/perf/ab.sh -l 1,2,3,4,5,6,7,8,9 -p 1,4 --byte-only
    scripts/perf/ab.sh -l 2,4,6,9 -p 1,4

## Criterion grid

`cargo bench --features ffi-anchor --bench ffi_anchor` (criterion 0.5, sample_size 10, one iteration = all 5 seeds; arms run back-to-back, NOT interleaved — the interleaved table above is the adjudicating one). Medians, ms per 5-seed iteration. Cells above 1.000: ht_walk (receipt above), hc_walk_d6 binary 1.006–1.008 (receipt above), and emit/adler32 at 1.001–1.020 (inside the interleaved table's per-pair spread).

| section | class | size | ours ms | libdeflate ms | ours/libdeflate | isa-l ms | ours/isa-l |
|---|---|---|---:|---:|---:|---:|---:|
| hc_walk_d6 | binary | 1MiB | 27.14 | 26.92 | 1.008 | - | - |
| hc_walk_d6 | mix | 1MiB | 29.77 | 30.71 | 0.969 | - | - |
| hc_walk_d6 | text | 1MiB | 38.30 | 40.01 | 0.957 | - | - |
| hc_walk_d6 | wasm | 1MiB | 22.81 | 23.58 | 0.967 | - | - |
| hc_walk_d6 | binary | 4MiB | 110.72 | 110.00 | 1.006 | - | - |
| hc_walk_d6 | mix | 4MiB | 120.52 | 123.73 | 0.974 | - | - |
| hc_walk_d6 | text | 4MiB | 153.44 | 161.00 | 0.953 | - | - |
| hc_walk_d6 | wasm | 4MiB | 91.52 | 94.63 | 0.967 | - | - |
| hc_walk_d6 | binary | 16MiB | 452.46 | 449.64 | 1.006 | - | - |
| hc_walk_d6 | mix | 16MiB | 484.33 | 496.00 | 0.976 | - | - |
| hc_walk_d6 | text | 16MiB | 614.22 | 642.78 | 0.956 | - | - |
| hc_walk_d6 | wasm | 16MiB | 366.16 | 378.67 | 0.967 | - | - |
| hc_walk_d35 | binary | 1MiB | 32.60 | 33.01 | 0.988 | - | - |
| hc_walk_d35 | mix | 1MiB | 41.04 | 42.93 | 0.956 | - | - |
| hc_walk_d35 | text | 1MiB | 51.01 | 53.93 | 0.946 | - | - |
| hc_walk_d35 | wasm | 1MiB | 40.05 | 42.43 | 0.944 | - | - |
| hc_walk_d35 | binary | 4MiB | 131.89 | 133.49 | 0.988 | - | - |
| hc_walk_d35 | mix | 4MiB | 162.97 | 170.08 | 0.958 | - | - |
| hc_walk_d35 | text | 4MiB | 204.69 | 216.46 | 0.946 | - | - |
| hc_walk_d35 | wasm | 4MiB | 160.94 | 170.82 | 0.942 | - | - |
| hc_walk_d35 | binary | 16MiB | 534.74 | 541.00 | 0.988 | - | - |
| hc_walk_d35 | mix | 16MiB | 649.94 | 676.69 | 0.960 | - | - |
| hc_walk_d35 | text | 16MiB | 820.98 | 869.50 | 0.944 | - | - |
| hc_walk_d35 | wasm | 16MiB | 645.28 | 684.46 | 0.943 | - | - |
| hc_walk_d600 | binary | 1MiB | 67.96 | 72.53 | 0.937 | - | - |
| hc_walk_d600 | mix | 1MiB | 66.53 | 71.05 | 0.936 | - | - |
| hc_walk_d600 | text | 1MiB | 78.97 | 84.42 | 0.935 | - | - |
| hc_walk_d600 | wasm | 1MiB | 69.78 | 74.65 | 0.935 | - | - |
| hc_walk_d600 | binary | 4MiB | 265.61 | 282.95 | 0.939 | - | - |
| hc_walk_d600 | mix | 4MiB | 263.75 | 281.40 | 0.937 | - | - |
| hc_walk_d600 | text | 4MiB | 317.99 | 339.70 | 0.936 | - | - |
| hc_walk_d600 | wasm | 4MiB | 281.27 | 301.38 | 0.933 | - | - |
| hc_walk_d600 | binary | 16MiB | 1061.59 | 1129.63 | 0.940 | - | - |
| hc_walk_d600 | mix | 16MiB | 1054.81 | 1123.63 | 0.939 | - | - |
| hc_walk_d600 | text | 16MiB | 1274.86 | 1361.33 | 0.936 | - | - |
| hc_walk_d600 | wasm | 16MiB | 1128.87 | 1208.64 | 0.934 | - | - |
| hc_fill | binary | 1MiB | 11.44 | 11.54 | 0.992 | - | - |
| hc_fill | mix | 1MiB | 11.49 | 11.59 | 0.992 | - | - |
| hc_fill | text | 1MiB | 11.57 | 11.62 | 0.996 | - | - |
| hc_fill | wasm | 1MiB | 11.43 | 11.55 | 0.990 | - | - |
| hc_fill | binary | 4MiB | 43.60 | 43.94 | 0.992 | - | - |
| hc_fill | mix | 4MiB | 43.73 | 44.01 | 0.994 | - | - |
| hc_fill | text | 4MiB | 44.06 | 44.25 | 0.996 | - | - |
| hc_fill | wasm | 4MiB | 43.47 | 43.90 | 0.990 | - | - |
| hc_fill | binary | 16MiB | 172.11 | 173.44 | 0.992 | - | - |
| hc_fill | mix | 16MiB | 172.64 | 173.76 | 0.994 | - | - |
| hc_fill | text | 16MiB | 174.13 | 174.71 | 0.997 | - | - |
| hc_fill | wasm | 16MiB | 171.90 | 173.63 | 0.990 | - | - |
| ht_walk | binary | 1MiB | 25.43 | 24.04 | 1.058 | - | - |
| ht_walk | mix | 1MiB | 24.37 | 23.61 | 1.032 | - | - |
| ht_walk | text | 1MiB | 29.30 | 29.06 | 1.008 | - | - |
| ht_walk | wasm | 1MiB | 17.90 | 17.09 | 1.048 | - | - |
| ht_walk | binary | 4MiB | 104.10 | 98.41 | 1.058 | - | - |
| ht_walk | mix | 4MiB | 99.88 | 96.61 | 1.034 | - | - |
| ht_walk | text | 4MiB | 117.55 | 116.51 | 1.009 | - | - |
| ht_walk | wasm | 4MiB | 71.73 | 68.55 | 1.046 | - | - |
| ht_walk | binary | 16MiB | 424.04 | 401.19 | 1.057 | - | - |
| ht_walk | mix | 16MiB | 403.64 | 389.76 | 1.036 | - | - |
| ht_walk | text | 16MiB | 470.17 | 466.09 | 1.009 | - | - |
| ht_walk | wasm | 16MiB | 286.98 | 274.17 | 1.047 | - | - |
| emit | binary | 1MiB | 3.90 | 3.90 | 1.001 | - | - |
| emit | mix | 1MiB | 4.04 | 4.08 | 0.989 | - | - |
| emit | text | 1MiB | 4.51 | 4.62 | 0.976 | - | - |
| emit | wasm | 1MiB | 3.18 | 3.18 | 1.001 | - | - |
| emit | binary | 4MiB | 15.97 | 15.97 | 1.000 | - | - |
| emit | mix | 4MiB | 16.66 | 16.85 | 0.988 | - | - |
| emit | text | 4MiB | 17.79 | 18.33 | 0.971 | - | - |
| emit | wasm | 4MiB | 12.62 | 12.67 | 0.996 | - | - |
| emit | binary | 16MiB | 65.44 | 65.53 | 0.999 | - | - |
| emit | mix | 16MiB | 67.45 | 68.23 | 0.989 | - | - |
| emit | text | 16MiB | 70.84 | 73.13 | 0.969 | - | - |
| emit | wasm | 16MiB | 50.39 | 50.71 | 0.994 | - | - |
| crc32 | binary | 1MiB | 0.26 | 0.26 | 0.995 | 0.26 | 0.985 |
| crc32 | mix | 1MiB | 0.26 | 0.26 | 0.994 | 0.26 | 0.983 |
| crc32 | text | 1MiB | 0.26 | 0.26 | 0.986 | 0.26 | 0.975 |
| crc32 | wasm | 1MiB | 0.26 | 0.26 | 0.993 | 0.27 | 0.978 |
| crc32 | binary | 4MiB | 1.08 | 1.11 | 0.973 | 1.09 | 0.993 |
| crc32 | mix | 4MiB | 1.06 | 1.09 | 0.971 | 1.07 | 0.994 |
| crc32 | text | 4MiB | 1.09 | 1.12 | 0.970 | 1.10 | 0.986 |
| crc32 | wasm | 4MiB | 1.08 | 1.11 | 0.967 | 1.09 | 0.985 |
| crc32 | binary | 16MiB | 4.36 | 4.82 | 0.905 | 4.68 | 0.933 |
| crc32 | mix | 16MiB | 4.36 | 4.78 | 0.913 | 4.51 | 0.966 |
| crc32 | text | 16MiB | 4.31 | 4.76 | 0.905 | 4.66 | 0.925 |
| crc32 | wasm | 16MiB | 4.36 | 4.83 | 0.902 | 4.83 | 0.902 |
| adler32 | binary | 1MiB | 0.16 | 0.16 | 1.012 | 0.37 | 0.438 |
| adler32 | mix | 1MiB | 0.16 | 0.16 | 1.004 | 0.36 | 0.437 |
| adler32 | text | 1MiB | 0.16 | 0.16 | 1.006 | 0.36 | 0.437 |
| adler32 | wasm | 1MiB | 0.16 | 0.16 | 0.990 | 0.37 | 0.432 |
| adler32 | binary | 4MiB | 0.79 | 0.79 | 0.997 | 1.46 | 0.539 |
| adler32 | mix | 4MiB | 0.75 | 0.78 | 0.972 | 1.46 | 0.518 |
| adler32 | text | 4MiB | 0.79 | 0.79 | 0.999 | 1.46 | 0.541 |
| adler32 | wasm | 4MiB | 0.77 | 0.77 | 1.002 | 1.46 | 0.530 |
| adler32 | binary | 16MiB | 3.41 | 3.37 | 1.012 | 5.77 | 0.592 |
| adler32 | mix | 16MiB | 3.48 | 3.41 | 1.020 | 5.77 | 0.602 |
| adler32 | text | 16MiB | 3.30 | 3.32 | 0.994 | 5.76 | 0.573 |
| adler32 | wasm | 16MiB | 3.41 | 3.36 | 1.016 | 5.76 | 0.592 |

