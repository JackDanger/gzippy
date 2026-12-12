# Raw-DEFLATE declared-size decode — the gzippy side of the round-2 "deflate size hint dropped" row

Delivered on branch `feat/raw-deflate-declared` (PR #496), gzippy HEAD
282f5bfb on 2026-12-11. This is the gzippy half of the round-2 audit row the
7zippy consumer recorded under its `study/claude-audit2/timing.md` and
`resources.md` as **"deflate size hint dropped"**: the 7z Deflate coder's
folder metadata carries the declared member size, `decode(packed,
_unpacked_size)` discarded `_unpacked_size`, and every decode therefore ran
through the growing-buffer ladder below — as its own restart per growth step.
The 7zippy-side consumption (passing the declared size through) is a separate
slice; this note is what gzippy must carry for it to exist.

## The row, exactly

`decompress::decompress_raw_bytes` (`src/decompress/mod.rs`, added in
a23285f8 "feat: raw-deflate API for 7zippy and other DEFLATE-embedding
consumers") allocates a `4x` estimate — `data.len() * 4`, clamped
4096..2 GiB — runs the decode, and on the internal buffer-full condition
(`std::io::ErrorKind::WriteZero`, "Output full") re-allocates DOUBLE and
restarts the whole decode. A high-ratio stream pays that restart up to the
2 GiB cap. The consumer measured what that costs when the container's
declared size is thrown away: up to 7 restarts per stream, ~1.6x peak
memory on a 64 MB member (`study/claude-audit2/timing.md` + `resources.md`
rows in the 7zippy repo — that receipt belongs to their round-2 docs, not
here; no number is re-quoted from there without its own command run).

## What landed (additive only; decoder carve-out held)

- `decompress::decompress_raw_bytes_declared(data, declared)` — allocates
  exactly `declared` bytes ONCE, runs the SAME internal
  `inflate_consume_first(data, &mut out)`, then truncates to the used
  length. A declared size larger than the real output is fine under the
  truncate rule shared with `decompress_raw_bytes` (`Ok(n) → truncate`):
  the result is `n` bytes, not the declaration.
- A declared size too small reports the same internal buffer-full
  condition (`WriteZero`) and the whole call FALLS BACK to
  `decompress_raw_bytes(data)` — identical bytes, identical errors. The
  caller-side length error is the behavior contract; nothing in any
  decoder loop, growth ladder or cap was restructured, and
  `inflate_consume_first` itself is untouched (byte-identical to
  main 18a31e83 on that file: `git diff 18a31e83..HEAD --
  src/decompress/inflate/` is empty).
- `lib.rs`: `decompress_raw_declared` alongside `decompress_raw`, plus the
  `deflate_decode_declared` alias mirroring the `deflate_encode` /
  `deflate_decode` alias pair that PR precedent established for 7zippy.
- The 2 GiB output ceiling is kept: `declared` is clamped before the
  allocation, so an over-stated metadata field can never size a buffer
  larger than the old path's cap, and the clamped case defers to
  `decompress_raw_bytes` for its shape of answer.
- Version: MINOR bump 1.0.2 → 1.1.0 (VERSION + Cargo.toml + Cargo.lock
  together, the release-lint-required pair, same shape as the 1.0.2
  bump). No tag, no publish, no debian entry (pre-release bump).

## Gates (every claim names its command; run in this repo at 282f5bfb)

- `cargo fmt --check` — clean (after `cargo fmt` reformatted two added
  test lines).
- `cargo clippy --all-targets -- -D warnings` — passes; the one manifest
  warning printed (unused dependency `anyhow`) pre-exists on main.
- `cargo test --release` — battery green locally, exit 0 across all
  suites (run for this tree; final-tail suites `t1_mmap_route`,
  `t4_pins`, `thread_byte_parity` and doc-tests all ok), after the
  targeted `cargo test --lib raw_declared` placed the three new tests
  passing (`3 passed; 1260 filtered out`) inside the ~1263-test lib.
- Unit tests added in `src/decompress/mod.rs`:
  - `raw_declared_matching_size_decodes_exactly` — declared == real
    output decodes byte-exact;
  - `raw_declared_too_small_falls_back_and_decodes_exactly` — declared
    one byte short of the real decode (and declared 0) falls back to
    `decompress_raw_bytes` and returns the FULL correct bytes;
  - `raw_declared_larger_truncates_to_real_length` — declared larger
    truncates to `n`, no padding room leaks into the result.
  All three pack their fixtures with the independent flate2/zlib encoder
  (`flate2::write::DeflateEncoder`), the module's existing oracle shape,
  then compare against `decompress_raw_bytes` itself and the original
  payload.

## What this note does NOT claim

- No 7zippy wall/memory number is re-measured here; the round-2 rows live
  in the consumer's `study/claude-audit2/` with their own commands.
- No publish, no tag: the umbrella consumes the branch/registry in its own
  slice (registration is the consumer repo's move).
- No decoder loop changed: the additive wrapper, its fallback and its
  three tests are the entire production-tree surface; `inflate_consume_first`
  is byte-identical to main and no decode path's behavior changed.

## Standing disproof round (2026-12-12, over the 7z#110-112 successor main)

Fleet completion-disproof protocol: every claim below re-attacked on the
current heads — gzippy `origin/main` 1606193a (this PR's merge + the
landing) and 7zippy `origin/main` 629c536 (7z#110 consumption + the
7z#112-114 successors). Each row names its attack command and survived or
refuted; refuted rows carry the follow-up.

| claim | attack command | verdict |
| --- | --- | --- |
| The additive wrapper is intact on current gzippy main and no successor touched the internals | `git diff 18a31e83..origin/main -- src/decompress/inflate/` → empty output; `grep -c decompress_raw_bytes_declared src/decompress/mod.rs` on the origin/main checkout → 6; the `deflate_decode_declared` alias at `src/lib.rs:336` | SURVIVED |
| The version state reads 1.1.0 and resolves to the published crate | `cat VERSION` and `grep '^version' Cargo.toml` → 1.1.0 both; `git ls-remote --tags origin 'v1.1*'` → `refs/tags/v1.1.0` at 1606193a (owner-side release after this PR merged; the slice itself never tagged or published); 7z#110's Cargo.lock pins registry `gzippy 1.1.0` with a checksum | SURVIVED |
| The byte-identity gates stay green on current gzippy main | `cargo test --release` in the origin/main worktree → exit 0, every suite (t4 pins 107 s, thread_byte_parity, doc-tests incl.) | SURVIVED |
| The container-integrity adjacency (gz#483) coexists with this slice | throwaway worktree at #483's head b9d13adf merged with 1606193a (local only, never pushed), then `cargo test --release` → exit 0; targeted `cargo test --release --lib decode_integrity` → `13 passed; 0 failed`; `cargo test --release --test cli_dropin` → `35 passed; 0 failed`. `src/decompress/mod.rs`, `io.rs`, `main.rs` auto-merged — the only conflict is tests/cli_dropin.rs SECTION ORDERING (483's integrity family vs main's -S family), resolved for the co-run by keeping BOTH; #483's rebase must redo that union, nothing on the declared-size surface conflicts | SURVIVED |
| The 7z#110-112 successor group altered neither `deflate_decode_declared` nor the consumption path | `git log --oneline d3e5338..629c536 -- src/pipeline/deflate.rs` → empty (no commits); `git grep deflate_decode_declared 629c536 -- '*.rs'` → no references (the consumer calls `decompress_raw_declared(packed, n)` inside a `0 < n && n <= (1 << 31)` guard — exactly this API's ceiling and 0/oversized contract); `git diff --stat d3e5338..629c536 -- src/pipeline/` → `lzma2.rs` only (7z#112, a different coder) | SURVIVED |
| 7zippy's standing fixtures still round-trip byte-exact through the registry-pinned 1.1.0 decode | `cargo test --release --lib --features deflate` on the 7zippy 629c536 worktree → `287 passed; 0 failed; 2 ignored` (1623 s), incl. the layer3 gzippy round-trip gates | SURVIVED |
| The LANE/AGENTS wording reads true today | read 7zippy 629c536 docs | REFUTED (partial): LANE_AGREEMENT's "Deflate size hint dropped" row is accurate, but `AGENTS.md:82` says "gzippy 0.8", `Cargo.toml`'s feature comment says 0.8, `src/tests/layer3_per_coder.rs:192`'s doc comment says 0.7, and LANE_AGREEMENT:30 reads "Memory axisMemory axis". Follow-up: 7zippy PR from `audit/doc-drift-gzippy-version-refs` (4 comment/doc lines, zero behavior) — opened as the disproof-round follow-up |
| This note's own claims read true after the successors | re-read this note on main; consumption landed as a separate slice (7z#110, after this PR's merge + the owner's publish); the no-tag/no-publish caution remains true of the slice; inflate-untouchable re-proven by the first row | SURVIVED |

Nothing in the follow-up changes decode behavior, the API surface, or
this slice's contracts; the only REFUTED row is a doc-wording drift in
the consumer's lane files, answered by that separate PR.
