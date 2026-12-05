# Deflate64 decode wall — attribution + repair (2026-12-05)

**Ask:** 7zippy census v20 / adversarial review F50 (`7zippy/docs/board/sprint-2026-11-30/ADVERSARIAL_REVIEW.md`):
`decompress_deflate64` decoded at **1.28–2.02× of 7zz** (geomean 1.61×, Neoverse-V1, `-m0=deflate64 -mmt=1`, 12 members)
while our deflate64 encode ran at 0.537×. That points at the decoder implementation, not at the format.

**Scope note.** CLAUDE.md's "decompression is done" covers the gzip/DEFLATE decoder (PR #116).
`src/decompress/deflate64.rs` is a separate, CLI-unreachable library surface that the owner
asked to be fixed. This change touches no gzip-decoder file.

## Where the wall was (code-level attribution)

Before this change the decoder was a **puff.c-style bit-serial canonical walk** (`git show HEAD~1:src/decompress/deflate64.rs`, now kept verbatim as the test-only oracle `src/decompress/deflate64_reference.rs`):

1. **Huffman decode, one bit at a time.** `HuffTable::decode` loops `for bits in 1..=15`. Every iteration calls
   `read_bit()`, which carries its own `avail == 0 → refill()` branch, and refill loads ONE byte.
   An 8-bit literal costs 8 loop trips, 8 data-dependent compare branches and about 1 byte refill.
   This is the dominant cost: literal-heavy members (photo.jpg, sao, x-ray) and match-heavy ones (xml) were both slow.
2. **A second, ring-buffered copy of the output.** Every output byte is written to `flush_buf` AND to a separate
   64 KiB `window` ring via `wpos = (wpos + 1) % WINDOW`, with `filled = (filled + 1).min(WINDOW)` per byte.
3. **Byte-at-a-time match copy**, with three modulo/min updates per byte and no wide copies.
4. **`write_all` per match** (the flush buffer is drained after every back-reference).

7-Zip's `CPP/7zip/Compress/DeflateDecoder.cpp` + `HuffmanDecoder.h` (the rival) is **table-major**: a
`kNumTableBits = 9` direct lookup resolves most symbols in one load, and only long codes fall to a short
limit-sorted walk. It reads bits through a word-wide `CInBuffer` bit decoder and copies matches inside its
`CLzOutWindow`. So the structural difference is that 7zz pays about one table load per symbol where we paid about
one branch per bit, and on top of that we wrote the output twice, byte by byte.

## Repair (this PR)

`src/decompress/deflate64.rs` is rewritten in the libdeflate shape (no new vendor decision. The public API
`decompress_deflate64` / `decompress_deflate64_to_writer` is unchanged):

* 64-bit bit buffer with a branchless 8-byte refill (`cnt |= 56`). Only the last 8 input bytes use a
  byte-wise, zero-padded refill. Truncation is detected exactly: a consumed padding bit is an `Err`.
* Two-level LSB-first lookup tables: a 10-bit litlen / 8-bit dist / 7-bit code-length primary table, plus
  one subtable level. Tables are reused across blocks, and the fixed tables are built once.
* The output buffer IS the window: no ring, no modulo, no second copy. Matches copy in 16- or 8-byte chunks,
  and distance 1 is a memset. Two literals are decoded per refill. The writer surface keeps the last 64 KiB
  and flushes in 1 MiB slabs.
* Over-subscribed codes are now rejected at table build. The old walk decoded garbage from them, but
  none occurred in the corruption sweep below (`ref_only=0`).

## Before / after (codec level)

Box: termag aarch64 **Neoverse-V2**, 4 vCPU, unfrozen. The census box was Neoverse-V1, so the absolute ms
differ but the ratios are comparable. Streams: the packed stream (offset 32, `Packed Size` bytes) of
`7zz a -t7z -m0=deflate64 -mmt=1 -mhc=off` (7-Zip 25.01 arm64). winexe.exe and armexe.elf use `-mf=off`
because 7zz's default BCJ filter otherwise makes the packed stream decode to filtered bytes. This
is the same bytes 7zz decodes. Ours: `examples/d64_decode_wall.rs` (`cargo build --release`), median of 5,
in-process, asserts the decoded output == the original member on every rep. 7zz: `7zz e -so -mmt=1 ARC >/dev/null`, median of 7,
process wall. "7zz copy-archive" is the same member stored with `-m0=copy`, which approximates 7zz's
process, container and CRC overhead. "net" subtracts it to give a codec-only rival.

| member | before ms | after ms | speedup | 7zz e wall ms | 7zz copy-archive ms | 7zz codec ms (net) | before/7zz | after/7zz | after/7zz net |
|---|---|---|---|---|---|---|---|---|---|
| silesia_ooffice | 58.80 | 21.26 | 2.77x | 39.86 | 2.82 | 37.04 | 1.48 | 0.53 | 0.57 |
| silesia_reymont | 36.67 | 10.59 | 3.46x | 25.38 | 2.77 | 22.61 | 1.44 | 0.42 | 0.47 |
| silesia_sao | 77.94 | 29.00 | 2.69x | 48.61 | 2.90 | 45.71 | 1.60 | 0.60 | 0.63 |
| silesia_x-ray | 88.12 | 37.28 | 2.36x | 67.96 | 2.97 | 64.99 | 1.30 | 0.55 | 0.57 |
| silesia_xml | 22.04 | 4.44 | 4.96x | 12.07 | 2.39 | 9.68 | 1.83 | 0.37 | 0.46 |
| squishy_armexe.elf | 10.66 | 3.83 | 2.78x | 8.70 | 1.81 | 6.89 | 1.23 | 0.44 | 0.56 |
| squishy_engine.wasm | 7.55 | 2.68 | 2.82x | 6.78 | 1.74 | 5.04 | 1.11 | 0.40 | 0.53 |
| squishy_markup.xml | 44.96 | 12.82 | 3.51x | 29.97 | 3.01 | 26.96 | 1.50 | 0.43 | 0.48 |
| squishy_minjs.min.js | 23.20 | 7.22 | 3.21x | 16.65 | 2.26 | 14.39 | 1.39 | 0.43 | 0.50 |
| squishy_photo.jpg | 77.62 | 33.34 | 2.33x | 45.96 | 2.74 | 43.22 | 1.69 | 0.73 | 0.77 |
| squishy_symbols.dwarf | 7.83 | 2.64 | 2.97x | 6.71 | 1.74 | 4.97 | 1.17 | 0.39 | 0.53 |
| squishy_winexe.exe | 30.40 | 10.37 | 2.93x | 20.61 | 4.97 | 15.64 | 1.48 | 0.50 | 0.66 |
| **geomean** | | | | | | | **1.42** | **0.47** | **0.56** |

Interleaved A/B (before, after, before, …; 3 rounds × median-of-3, `/tmp/d64/interleave.txt`): every
member's three after-medians sit within 0.3 ms of each other and 2.3–5.0× below the before-medians.
The delta is far outside the ±3–24% unfrozen-box swing CLAUDE.md warns about.

Binaries: wall-before sha256 `b48bbc3b…d530` (HEAD `a087cee7`), wall-after `d43b74db…80fd`,
7zz `e5ab3818…36d8`. Vec and writer surfaces were measured separately and agree within 3% (`after.tsv`).

## Equivalence receipts (tests in `src/decompress/deflate64.rs`)

* `fixture_7zz_mx9_decodes_identically`: the committed `test_data/deflate64/text-mix-7zz-mx9.d64` (7zz `-mx=9`,
  302,144 B out) decodes to the reconstructed original through the new Vec path, the new writer path and the
  reference decoder.
* `own_encoder_streams_decode_identically_to_reference`: `compress_deflate64` streams with length-65538
  matches, distances in (32 KiB, 64 KiB], short periods, and a 3 MiB input that forces writer flush/slide. New output == reference output == input.
* `corrupt_and_truncated_streams_agree_with_reference`: every truncation and 6,000 bit-flip mutants of two
  streams. Both decoders accepted and agreed on 3,913, both rejected 11,340, and there were 0 accept/reject disagreements. No panics.
* Suite: `cargo test --profile quicktest --lib --test lib_api --test decode_validity` gives 1233 + 9 + 41 passed.
  `cargo clippy --all-targets -D warnings` is clean.

## What is NOT claimed / what remains

* The census number (7zippy umbrella vs 7zz) must be re-run on 7zippy's side against this gzippy rev.
  This receipt is codec-level only.
* The remaining headroom is in literal-heavy streams (photo.jpg is 0.77× net, the worst member). Next
  levers, unmeasured: `get_unchecked` table loads, a literal-run loop (3+ literals per refill, libdeflate's
  fastloop shape), and a multi-symbol litlen table.
