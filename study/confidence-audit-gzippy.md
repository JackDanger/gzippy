# CONFIDENCE AUDIT — gzippy (deflate/gzip/zlib decode+encode, deflate64)

Standing-rule receipt. Anchor list: libdeflate (vendored submodule
`vendor/libdeflate` at 22f6e02, NEWS.md v1.25 + in-tree `ldx` port),
isa-l C `vendor/isa-l` (igzip-class) 55916f5, zlib-ng `vendor/zlib-ng`
da22434, zlib **1.3.1** (`external/zlib` 51b7f2a, NEW), miniz **3.0.2**
(`external/miniz` 293d4db, NEW; also carries pigz/rapidgzip/zopfli under
`vendor/` but those are not anchor rows for this receipt).

Method:
- One-process harness `examples/confidence_grid.rs` cc-builds the
  external C competitors (zlib 1.3.1, miniz 3.0.2) and links
  libdeflate (libdeflater 1.25.2 = libdeflate 1.25) + isa-l (isal 0.5.3
  over the vendored C) + zlib-ng (flate2 1.1.9 / libz-ng-sys 1.1.28).
  Driver: `scripts/audit/confidence-grid.sh` (build outside the lock,
  bench inside the shared `/tmp/jz-fleet/bench.lock`).
- Every arm: one-shot state allocated per iteration; output buffer
  reused; interleaved across arms; medians paired in the tables below.
- Rows = (section, codec, level, threads) with GB/s = in_bytes / ns.

SECTION GRID (filled by scripts/audit/analyze-receipt.py from
/tmp/audit-fixtures + the run TSVs — every number names its command).

| section | competitor | verdict | margin |
|---|---|---|---|
| (per section × codec) | — | — | — |

Slower-row mechanism notes + lever list + landed fix or NO-GO receipt:
(filled after the grid lands)
