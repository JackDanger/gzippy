//! T-SCOPE: **T>1 ONLY**. Nothing in this file is on the T=1 path.
//!
//! Grep discipline (user, 2026-07-31): the encoder has two drivers over one shared
//! engine, and they must never be confused when searching. `T-SCOPE:` markers head
//! every module under `src/compress/` so `grep -rn 'T-SCOPE: \*\*T>1' src/compress/`
//! enumerates the parallel driver exactly, and the shared engine says so itself.
//! Decompression lives in `src/decompress/` and is finished — never in scope here.
//!
//! Pipelined compression with dictionary sharing for maximum compression
//!
//! At high compression levels (L7-L9), users expect maximum compression ratio.
//! This module implements pigz-style pipelined compression where each block
//! uses the previous block's data as a dictionary.
//!
//! Key insight from pigz: blocks can be compressed in PARALLEL because
//! block N only needs block N-1's INPUT data as dictionary, not its output.
//! Since all input is pre-read (mmap), we can pipeline efficiently.
//!
//! Trade-off:
//! - Better compression (matches pigz output size)
//! - Sequential decompression only (like pigz)
//!
//! This is used when compression_level >= 7 and threads > 1.

// Increment 7: the flate2 dictionary-sharing FFI methods are compiled only for
// tests / the `ffi-oracle` feature. In a NON-test `ffi-oracle` build they have
// no in-crate caller, so allow dead code in that one config only; the default
// and test builds keep full dead-code detection for the pure pipeline.
#![cfg_attr(all(feature = "ffi-oracle", not(test)), allow(dead_code))]

use crate::compress::parallel::GzipHeaderInfo;
use crate::compress::zlib_container::{adler32, adler32_combine, ContainerKind};
use crate::infra::scheduler::compress_parallel;
use std::cell::UnsafeCell;
use std::io::{self, Write};
use std::mem::MaybeUninit;

// Increment 7: the flate2/zlib-ng dictionary-sharing compress methods below are
// differential oracles compiled only under `ffi-oracle`. The pure production
// path (`compress_buffer_pure` → `compress_parallel_pipeline_pure`) uses the
// pure-Rust DEFLATE engine and none of these imports.
#[cfg(any(test, feature = "ffi-oracle"))]
use crate::compress::parallel::adjust_compression_level;
#[cfg(any(test, feature = "ffi-oracle"))]
use flate2::{Compress, Compression, FlushCompress, Status};
#[cfg(any(test, feature = "ffi-oracle"))]
use std::cell::RefCell;
#[cfg(any(test, feature = "ffi-oracle"))]
use std::io::Read;
#[cfg(any(test, feature = "ffi-oracle"))]
use std::path::Path;

// Thread-local Compress object to avoid reinitializing zlib state (~300KB) per block
// Note: We store Option<(level, Compress)> to cache by level
#[cfg(any(test, feature = "ffi-oracle"))]
thread_local! {
    static PIPELINED_COMPRESS: RefCell<Option<(u32, Compress)>> = const { RefCell::new(None) };
}

/// Dictionary size (DEFLATE maximum is 32KB)
#[cfg(any(test, feature = "ffi-oracle"))]
const DICT_SIZE: usize = 32 * 1024;

struct CrcSlot<T>(UnsafeCell<MaybeUninit<T>>);
// Safety: each slot is written by exactly one worker before all threads join.
unsafe impl<T> Sync for CrcSlot<T> {}

/// Largest parallel chunk. Each chunk pays exactly one CRC-combine and one
/// sync-flush seam, so orchestration cost falls as the chunk grows; 512KB
/// roughly halves the chunk count of the old 192KB grid while still leaving
/// ≥~4 chunks/thread at T16 on our smallest (35MB) corpus (35MB/512KB = 68
/// chunks). Bigger chunks also *shrink* output (fewer Huffman-table resets and
/// fewer stored sync-flush seams), so ratio holds-or-improves. See Lever 2.
const MAX_PARALLEL_BLOCK_SIZE: usize = 512 * 1024;

/// Smallest parallel chunk for the small-file floor. Keeps tiny inputs split
/// into a few chunks so the
/// parallel path still has work to hand out.
const MIN_PARALLEL_BLOCK_SIZE: usize = 128 * 1024;

const CHUNKS_PER_THREAD: usize = 2;

/// MEASUREMENT-ONLY override, resolved once per process.
///
/// 154 of the 200 failing size cells are T4, not T1 — at T1 our output is byte-identical
/// to libdeflate on every file tested, and the entire loss is the per-chunk SEAM. Each
/// seam restarts the coder, and the wall board shows we beat libdeflate 2-3x at T4, so
/// there is headroom to spend on fewer, larger chunks.
fn chunks_per_thread() -> usize {
    // NO ENV READ HERE. `CLAUDE.md` non-negotiable #3: "No env var changes behaviour."
    // This function used to consult `PROBE_CPT`, UNGATED, in the shipped T>1 path — not
    // behind a Cargo feature like `l1-tune`/`ladder-tune`, so it was live in every
    // release build. Proven by execution on dickens L6 T4 before removal:
    //     unset        sha dbb4533555a560d5   4,539,878 B
    //     PROBE_CPT=1  sha 4e65fced798c7026   4,539,726 B
    //     PROBE_CPT=8  sha 6cba9acc3d8fc88b   4,541,013 B
    // Three different outputs from the same binary and input. The chunk grid decides
    // seam placement, so the variable moved real bytes.
    CHUNKS_PER_THREAD
}

/// Ceiling on the thread-aware chunk size for L1-L5. Chunks are buffered in
/// flight, so this is an RSS bound (D2), not a performance knob. The reorder
/// window holds `(threads + 2)` slots of `~1.1 x chunk + 1 KiB` each
/// (`reorder_window_for`), so at T16 with 8 MiB chunks the ring is ~161 MiB,
/// NOT the ~128 MiB a threads-only reading of this constant suggests (and
/// ~300 MiB at T32). That is the deliberate ceiling; the per-slot product is
/// visible in the compress_parallel debug print.
const MAX_T_AWARE_BLOCK_SIZE_L1_5: usize = 8 * 1024 * 1024;
/// L6+ ONLY. `baabae9a` measured 8MB->2MB at L6 (10/16 -> 11/16 T4 L6 wall cells,
/// zero size regression) and shipped it as a GLOBAL constant — a cross-level
/// generalisation. The solvency try of 2026-08-30 (frozen box, full census) shows
/// the 2MB cap regressing BIG-FILE T4 wall at L3/L4/L5: data.sqlite (100 MB) L5 T4
/// ratio 0.21 / L6 T4 0.19 vs main — 50 chunks instead of 13, paying per-chunk
/// matchfinder table init + parse setup + extra Huffman builds ~0.3 s each. Scope
/// the 2MB cap to the levels where it was measured; L1-L5 keep the 8MB bound.
const MAX_T_AWARE_BLOCK_SIZE_L6_UP: usize = 2 * 1024 * 1024;

// Grid floor: the reference thread count. `-p N` grids DO NOT depend on the
// live request for N <= GRID_REF_THREADS (the T=4 layout is preserved bit-for-bit,
// so the board's dominant T>1 cells and the T4 fingerprint rows stay put); for
// N > GRID_REF_THREADS the grid scales up with N (the grid-by-threads lever).
pub const GRID_REF_THREADS: usize = 4;

#[inline]
// `pub` (not `pub(crate)`) so the perf-shape pin suite (tests/perf_shape.rs)
// can derive the chunk count of a T>1 run from the same pure function the
// encoder uses — bit-splice (#257) deleted the per-chunk sync-flush stored
// blocks the suite previously counted chunks by.
/// T-scaled chunk grid: `-p N` with N <= 4 keeps the T4 layout bit-for-bit;
/// N > 4 splits the input into up to ~`2 × N` chunks so wall can actually use
/// the extra cores.
///
/// THREAD-SCALED GRID (2026-11-08, the grid-by-threads lever). Renegotiates the
/// thread-free anchor of 2026-09-25 (design v3.1,
/// `docs/board/parity-unification-design.md`) for N > 4, on the charter
/// amendment v2 cross-`-p` bullet: cross-`-p` byte equality of a levered
/// change is renegotiable, per-N determinism is not (live contract:
/// `tests/thread_byte_parity.rs`).
///
/// * `N <= GRID_REF_THREADS = 4`: `target_chunks = GRID_REF_THREADS × cpt` —
///   THE T4 GRID EXACTLY, byte-for-byte what shipped before. The board's
///   dominant T>1 class — every T4 cell, and every other `-p` in 2..=4 —
///   keeps its bytes BY CONSTRUCTION (same `target_chunks` into the
///   untouched bounds/alignment expression).
/// * `N > 4`: `target_chunks = N × cpt` — the grid scales WITH THE LIVE
///   REQUEST. Why the renegotiation is worth its seams: pigz default strips
///   one worker per core and beat the thread-free grid's best `-p` by 12-38%
///   wall at L1-L4 (12% at L5), because the anchor capped every run at
///   `4 × cpt ≈ 8` chunks — extra `-p` bought idle pipes. Chunk count is the
///   only thing a `-p N` request has ever changed; giving it back to the user
///   is the one knob wall scaling has.
///
/// CONSTANTS kept: `cpt`/level rules, `MIN`/`MAX` chunk-size bounds, the
/// `MAX_PARALLEL_BLOCK_SIZE` floor, the `SOFT_MAX_BLOCK_LENGTH` alignment.
///
/// PURITY (unchanged): same `(input_len, num_threads, level)` ⇒ same grid. No
/// host reads: the CLI's `-p` is capped to `available_parallelism()` upstream
/// (in [`PipelinedGzEncoder::new`]), so a request above the core count
/// collapses to the core count deterministically. `tests/perf_shape.rs` and
/// `tests/chunk_grid_report.rs` derive chunk counts from this function.
///
/// Anchoring at `available_parallelism()` INSIDE the grid (ignoring `-p`) was
/// CONSIDERED and REJECTED in 2026-09-25 and stays rejected: it ignores the
/// user's explicit worker count. What changed in 2026-11-08 is only that a
/// user's explicit N > 4 is obeyed; N bytes are now per-N deterministic, not
/// per-host-constant.
pub fn pipelined_block_size(input_len: usize, num_threads: usize, level: u32) -> usize {
    // Chunk COUNT is what costs size: every chunk restarts the block
    // grid and pays its own dynamic-header mass plus a seam, so a 26 MB file cut into
    // 512 KiB chunks pays that ~50 times whether it is running on 4 threads or 32.
    // Sizing the grid to the WORK AVAILABLE instead of to a constant means a file only
    // pays for as many seams as its thread count can actually exploit.
    //
    // `CHUNKS_PER_THREAD` (not one chunk per thread) is the load-balancing margin: the
    // scheduler hands chunks out from an atomic queue, so oversubscription is what lets
    // a thread that drew an incompressible chunk pick up another while its neighbours
    // finish. One-chunk-per-thread would make the whole job as slow as its unluckiest
    // chunk. TWO is the shipped margin (`CHUNKS_PER_THREAD` above): it keeps a straggler
    // to half a thread's share while keeping chunks large enough to amortise the block
    // header and the per-chunk matchfinder warm-up. This prose used to argue for FOUR
    // while the constant said 2 — the constant is the fact.
    //
    // Bounds, both load-bearing:
    //   * MIN keeps tiny inputs from over-fragmenting (and preserves the small-file
    //     behaviour that existed before this change).
    //   * the MAX bound caps the win. Chunks are buffered, so unbounded growth
    //     is an RSS regression (D2) — this is the axis `CLAUDE.md` names as
    //     user-visible and ungraded, so the grid must not quietly trade bytes for
    //     memory. Level-aware since 2026-08-30: 2 MiB at L6+ (measured there),
    //     8 MiB at L1-L5 (the global 2 MiB regressed big-file T4 wall at L3-L5).
    debug_assert!(num_threads >= 1);
    // L1 uses fewer chunks (better amortization of the fast matchfinder);
    // L2+ uses the standard chunk count.
    let cpt = if level <= 1 { 1 } else { chunks_per_thread() };
    let max_block = if level >= 6 {
        MAX_T_AWARE_BLOCK_SIZE_L6_UP
    } else {
        MAX_T_AWARE_BLOCK_SIZE_L1_5
    };
    // The grid floor is the reference-thread layout (the T4 grid exactly —
    // `GRID_REF_THREADS` is the board's dominant T>1 class, preserved
    // bit-for-bit for N <= 4); ABOVE the reference the request scales the grid
    // instead of being capped by it — the parity renegotiation of 2026-11-08.
    // For L1, `cpt == 1`, so `-p N` targets N chunks, matching the former
    // `4 × 1` anchor shape.
    let target_chunks = GRID_REF_THREADS.max(num_threads).saturating_mul(cpt);
    let by_parallelism = input_len / target_chunks.max(1);
    // The 2026-09-25 direction ("remove seams, never add them") still governs
    // N <= 4 chunk sizing; the 2026-11-08 renegotiation deliberately ADDS
    // chunks in the N > 4 arm — wall beats pigz is the axis now, and the size
    // census (`-p16` per-member vs rivals, 0.1% tie band) prices the extra
    // seams explicitly per level.
    let raw = by_parallelism
        .max(MAX_PARALLEL_BLOCK_SIZE)
        .clamp(MIN_PARALLEL_BLOCK_SIZE, max_block)
        .min(input_len.max(MIN_PARALLEL_BLOCK_SIZE));

    // ALIGN THE SEAM TO A BLOCK BOUNDARY THE SPLITTER WOULD HAVE CHOSEN ANYWAY.
    let budget = crate::compress::deflate::parse::SOFT_MAX_BLOCK_LENGTH;
    let aligned = (raw / budget) * budget;
    if aligned >= MIN_PARALLEL_BLOCK_SIZE {
        aligned
    } else {
        raw
    }
}

/// Pipelined gzip compression with dictionary sharing
///
/// This produces a single gzip member with dictionary sharing between
/// internal blocks, achieving compression ratios comparable to pigz.
///
/// The output is gzip-compatible but requires sequential decompression.
pub struct PipelinedGzEncoder {
    compression_level: u32,
    num_threads: usize,
    header_info: GzipHeaderInfo,
    /// User's `-b`/`--blocksize`, present ONLY when they actually passed it.
    ///
    /// `-b` was advertised in `--help`, parsed in three spellings and range-checked in
    /// `cli.rs`, and then read by nothing: the grid came from [`pipelined_block_size`],
    /// whose parameters never included the user's value. Measured before the fix: `-b`
    /// 1024 / 65536 / 1048576 / 8388608 on the same input all produced the IDENTICAL
    /// output sha256, across an 8192x range, while `pigz -b 32` vs `-b 1024` differ by
    /// 13,249 bytes. pigz's CLI is the contract (CLAUDE.md non-negotiable #4).
    ///
    /// `None` MUST keep the computed grid: `block_size` carries a 128 KiB default, so
    /// honouring it unconditionally would silently change every existing T>1 output.
    block_size_override: Option<usize>,
    /// When true, emit the 10-byte libdeflate-style header (no FNAME). Set for
    /// `-c` / stdout so T>1 matches T1 mmap and libdeflate-gzip on `-c`.
    minimal_gzip_header: bool,
    /// `-vv` chunk-grid report switch (issue #259). OFF by default; the CLI
    /// callers set it from `args.verbosity >= 2`. Pure observation: nothing
    /// in the encoder reads it back except the one-line report, so output
    /// bytes and grid decisions are identical with it on or off.
    report_chunk_grid: bool,
    /// Which RFC container wraps the DEFLATE stream (issue #303). Default
    /// `Gzip` — every pre-existing gzip path is byte-identical. `Zlib` swaps
    /// only the framing: 2-byte CMF/FLG in, big-endian Adler-32 out, and no
    /// FNAME/FCOMMENT fields (zlib has no such container fields, so
    /// `-N`/`-n`/`-C` are inert or rejected upstream of the encoder).
    container: ContainerKind,
}

#[inline(never)]
fn flush_writer<W: Write>(writer: &mut W) -> io::Result<()> {
    writer.flush()
}

impl PipelinedGzEncoder {
    pub fn new(compression_level: u32, num_threads: usize) -> Self {
        Self {
            compression_level,
            // Keep this public constructor total: callers of the library can
            // pass zero even though the CLI rejects it.  The parallel scheduler
            // also normalizes defensively, but storing the effective value here
            // keeps the block-grid calculation and the worker count consistent.
            //
            // An EXPLICIT count is capped at the available parallelism (the
            // `compress_with_threads` doc has always claimed this). Without the
            // cap, `usize::MAX` overflowed `reorder_window_for`'s add and then
            // would have attempted to spawn 2^64 workers — the T>1 validity
            // gate exercises exactly these extreme requested counts.
            num_threads: num_threads.max(1).min(
                std::thread::available_parallelism()
                    .map(|p| p.get())
                    .unwrap_or(1),
            ),
            header_info: GzipHeaderInfo::default(),
            block_size_override: None,
            minimal_gzip_header: false,
            report_chunk_grid: false,
            container: ContainerKind::Gzip,
        }
    }

    /// `-c` / stdout: omit FNAME so size matches libdeflate-gzip on `-c`.
    pub fn set_minimal_gzip_header(&mut self, minimal: bool) {
        self.minimal_gzip_header = minimal;
    }

    /// `-vv` chunk-grid report (issue #259). When on,
    /// [`Self::compress_parallel_pipeline_pure`] prints ONE stderr line
    /// naming the grid it actually used. Callers pass `verbosity >= 2`.
    pub fn set_report_chunk_grid(&mut self, on: bool) {
        self.report_chunk_grid = on;
    }

    /// Choose the RFC container wrapping the DEFLATE stream: `Gzip` (the
    /// default, byte-identical to every pre-existing path) or `Zlib`
    /// (issue #303).
    pub fn set_container(&mut self, container: ContainerKind) {
        self.container = container;
    }

    /// Honour the user's `-b`. Pass `None` (the default) to keep the computed grid.
    pub fn set_block_size_override(&mut self, block_size: Option<usize>) {
        self.block_size_override = block_size;
    }

    /// The chunk grid: the user's `-b` when they gave one, else [`pipelined_block_size`].
    #[inline]
    fn grid_block_size(&self, input_len: usize, num_threads: usize, level: u32) -> usize {
        self.block_size_override
            .unwrap_or_else(|| pipelined_block_size(input_len, num_threads, level))
            .max(1024)
    }

    pub fn set_header_info(&mut self, info: GzipHeaderInfo) {
        self.header_info = info;
    }

    /// Gzip header for this encode. File output keeps FNAME for `gzip -N` drop-in;
    /// stdout (`-c`) uses the minimal header that libdeflate-gzip emits.
    fn gzip_header_bytes(&self) -> Vec<u8> {
        if self.minimal_gzip_header {
            return crate::compress::deflate::minimal_gzip_header(self.compression_level).to_vec();
        }
        self.header_info.to_member_header()
    }

    /// Container-framing bytes that precede the DEFLATE payload: the fixed
    /// 2-byte CMF/FLG for `Zlib`, or the (possibly FNAME-carrying) gzip
    /// header for `Gzip`.
    fn header_bytes(&self) -> Vec<u8> {
        if self.container == ContainerKind::Zlib {
            return crate::compress::zlib_container::header_bytes().to_vec();
        }
        self.gzip_header_bytes()
    }

    /// Compress a pre-read buffer to a single-member gzip stream using the
    /// pure-Rust DEFLATE engine — the SOLE production T>1 compress path
    /// (Increment 7). Multi-threaded parallel-pipeline path; empty input yields
    /// a valid empty gzip member.
    pub fn compress_buffer_pure<W: Write + Send>(
        &self,
        data: &[u8],
        mut writer: W,
    ) -> io::Result<u64> {
        // Gate-4 (CLAUDE.md measurement PROTOCOL): print at the call site of
        // the function that actually executes, not at either of the two
        // decision sites that route here (`io.rs`'s mmap fast path and
        // `compress::compress_with_pipeline_sized`'s T>1 fallback) — this
        // print fires identically regardless of which one reached it.
        crate::compress::route::emit(
            crate::compress::route::PURE_PARALLEL_PIPELINE,
            self.compression_level,
            self.num_threads,
        );
        // T1 uses the exact one-shot encoder. T>1 uses the parallel pipeline
        // (which may emit different bytes than T1 — CLAUDE.md STEP 2 allows this).
        if self.compression_level <= 12 && self.num_threads == 1 {
            let n = self.compress_exact_to_writer(data, &mut writer)?;
            flush_writer(&mut writer)?;
            return Ok(n);
        }
        if data.is_empty() {
            // Container header + one empty BFINAL stored block + trailer
            // (CRC(0)/ISIZE(0) for gzip, Adler-32(1) for zlib).
            writer.write_all(&self.header_bytes())?;
            let mut body = Vec::new();
            crate::compress::deflate::encode_deflate_segment_to_sink(
                &[],
                &[],
                self.compression_level,
                true,
                &mut body,
                false,
            );
            writer.write_all(&body)?;
            match self.container {
                ContainerKind::Gzip => {
                    writer.write_all(&0u32.to_le_bytes())?; // CRC32 of empty input
                    writer.write_all(&0u32.to_le_bytes())?; // ISIZE = 0
                }
                ContainerKind::Zlib => {
                    writer.write_all(&adler32(data).to_be_bytes())?; // empty Adler-32 = 1
                }
            }
            flush_writer(&mut writer)?;
            return Ok(0);
        }
        if self.compression_level == 0 {
            // Stored blocks are memory-bandwidth work, not a workload for the
            // matchfinder workers. Emit one stream so parallel chunk boundaries
            // cannot add stored-block framing. This is a single encode, not a
            // competing candidate.
            writer.write_all(&self.header_bytes())?;
            let mut body = Vec::with_capacity(data.len() + data.len() / 65535 + 16);
            crate::compress::deflate::encode_deflate_segment_to_sink(
                data,
                &[],
                0,
                true,
                &mut body,
                false,
            );
            writer.write_all(&body)?;
            match self.container {
                ContainerKind::Gzip => {
                    let crc = crc32fast::hash(data);
                    writer.write_all(&crc.to_le_bytes())?;
                    writer.write_all(&(data.len() as u32).to_le_bytes())?;
                }
                ContainerKind::Zlib => {
                    writer.write_all(&adler32(data).to_be_bytes())?;
                }
            }
            flush_writer(&mut writer)?;
            return Ok(data.len() as u64);
        }
        self.compress_parallel_pipeline_pure(data, writer)?;
        Ok(data.len() as u64)
    }

    /// Emit the established whole-stream gzip encoding with the caller's
    /// header. Levels routed to the libdeflate port (`level_uses_ldx`) use it
    /// without an input copy; every other level delegates to the production T1
    /// encoder so the remaining exception levels (L1/L3, the ledger-won
    /// routing pre-#363) cannot leak port bytes to library callers at levels
    /// whose ledger-won bytes the port does not carry. (The old Codex-review
    /// leak it was built to stop — L6 emitting 322,110 B instead of the
    /// ledger-won 304,252 B — is retired with PR #363: the port now carries
    /// the good_match pair and emits those same bytes at L6/L7.)
    /// The minimal-header case is byte-for-byte identical to
    /// `libdeflate-gzip -c` at the port levels; file metadata may
    /// intentionally differ.
    fn compress_exact_to_writer<W: Write>(&self, data: &[u8], writer: &mut W) -> io::Result<u64> {
        let level = self.compression_level;
        // Zlib container (issue #303): the identical engine selection as the
        // gzip arm below — the port where it is the production encoder, the
        // T1 whole-stream encoder otherwise — framed with CMF/FLG and the
        // big-endian Adler-32 of the ORIGINAL input.
        if self.container == ContainerKind::Zlib {
            let raw = raw_deflate_body(data, level)?;
            writer.write_all(&self.header_bytes())?;
            writer.write_all(&raw)?;
            writer.write_all(&adler32(data).to_be_bytes())?;
            return Ok(data.len() as u64);
        }
        if level <= 9 && crate::compress::deflate::level_uses_ldx(level) {
            writer.write_all(&self.gzip_header_bytes())?;
            let mut body = Vec::new();
            if !crate::compress::ldx::compress_into(level, data, &mut body) {
                return Err(io::Error::other(
                    "libdeflate port does not support this level",
                ));
            }
            writer.write_all(&body)?;
            writer.write_all(&crc32fast::hash(data).to_le_bytes())?;
            writer.write_all(&(data.len() as u32).to_le_bytes())?;
            return Ok(data.len() as u64);
        }

        // Every other level (the two remaining exception levels and 10-12) delegates to
        // the production T1 whole-stream encoder — the bytes the per-label
        // ledger and the pins were graded on.
        let gzip = crate::compress::deflate::encode_gzip_bytes_to_vec(data, level);
        writer.write_all(&self.gzip_header_bytes())?;
        writer.write_all(&gzip[10..])?;
        Ok(data.len() as u64)
    }

    #[cfg(any(test, feature = "ffi-oracle"))]
    /// Build a flate2 GzBuilder with FNAME/MTIME/FCOMMENT from header_info
    fn gz_builder(&self) -> flate2::GzBuilder {
        let mut builder = flate2::GzBuilder::new();
        if let Some(ref name) = self.header_info.filename {
            builder = builder.filename(name.as_bytes());
        }
        builder = builder.mtime(self.header_info.mtime);
        if let Some(ref comment) = self.header_info.comment {
            builder = builder.comment(comment.as_bytes());
        }
        builder
    }

    #[cfg(any(test, feature = "ffi-oracle"))]
    /// Compress a pre-read buffer directly, avoiding the extra copy from Reader→Vec.
    #[allow(dead_code)] // C-FFI oracle method; no in-crate caller
    pub fn compress_buffer<W: Write + Send>(&self, data: &[u8], writer: W) -> io::Result<u64> {
        if data.is_empty() {
            let encoder = self
                .gz_builder()
                .write(writer, Compression::new(self.compression_level));
            encoder.finish()?;
            return Ok(0);
        }

        if self.num_threads > 1 {
            self.compress_parallel_pipeline(data, writer)?;
        } else {
            self.compress_sequential(data, writer)?;
        }
        Ok(data.len() as u64)
    }

    #[cfg(any(test, feature = "ffi-oracle"))]
    /// Compress data with dictionary sharing
    pub fn compress<R: Read, W: Write + Send>(&self, mut reader: R, writer: W) -> io::Result<u64> {
        // Read all input data
        let mut input_data = Vec::new();
        let bytes_read = reader.read_to_end(&mut input_data)? as u64;

        if input_data.is_empty() {
            // Write empty gzip file
            let encoder = self
                .gz_builder()
                .write(writer, Compression::new(self.compression_level));
            encoder.finish()?;
            return Ok(0);
        }

        if self.num_threads > 1 {
            self.compress_parallel_pipeline(&input_data, writer)?;
        } else {
            self.compress_sequential(&input_data, writer)?;
        }
        Ok(bytes_read)
    }

    #[cfg(any(test, feature = "ffi-oracle"))]
    /// Compress file using memory-mapped I/O with dictionary sharing
    #[allow(dead_code)] // C-FFI oracle method; no in-crate caller
    pub fn compress_file<P: AsRef<Path>, W: Write + Send>(
        &self,
        path: P,
        writer: W,
    ) -> io::Result<u64> {
        use memmap2::Mmap;
        use std::fs::File;

        let file = File::open(path.as_ref())?;
        let file_len = file.metadata()?.len() as usize;

        if file_len == 0 {
            let encoder = self
                .gz_builder()
                .write(writer, Compression::new(self.compression_level));
            encoder.finish()?;
            return Ok(0);
        }

        // Memory-map the file for zero-copy access
        let mmap = unsafe { Mmap::map(&file)? };

        // Hint to kernel that we'll access the data sequentially
        #[cfg(unix)]
        {
            let _ = mmap.advise(memmap2::Advice::Sequential);
        }

        if self.num_threads > 1 {
            if self.compression_level >= 6 {
                self.compress_parallel_pipeline_pure(&mmap, writer)?;
            } else {
                self.compress_parallel_pipeline(&mmap, writer)?;
            }
        } else {
            self.compress_sequential(&mmap, writer)?;
        }
        Ok(file_len as u64)
    }

    /// Parallel pipelined compression using custom scheduler
    ///
    /// Each block is compressed with dictionary = previous block's input data.
    /// Blocks are compressed in parallel since we have all input data upfront.
    /// Output is streamed in order as blocks complete.
    ///
    /// Uses our custom scheduler instead of rayon for:
    /// - Zero work-stealing overhead (uniform block sizes)
    /// - Streaming output (no bulk collection)
    /// - Pre-allocated buffers (no allocation in hot path)
    #[cfg(any(test, feature = "ffi-oracle"))]
    fn compress_parallel_pipeline<W: Write + Send>(
        &self,
        data: &[u8],
        mut writer: W,
    ) -> io::Result<()> {
        let level = adjust_compression_level(self.compression_level);
        let data_len = data.len();
        let block_size = self.grid_block_size(data_len, self.num_threads, level);
        let num_blocks = data_len.div_ceil(block_size);

        // Write gzip header before spawning threads
        let mut header = Vec::with_capacity(64);
        let mut flags: u8 = 0x00;
        if self.header_info.filename.is_some() {
            flags |= 0x08;
        }
        if self.header_info.comment.is_some() {
            flags |= 0x10;
        }
        header.extend_from_slice(&[0x1f, 0x8b, 0x08, flags]);
        header.extend_from_slice(&self.header_info.mtime.to_le_bytes());
        header.extend_from_slice(&[0x00, 0xff]);
        if let Some(ref name) = self.header_info.filename {
            header.extend_from_slice(name.as_bytes());
            header.push(0);
        }
        if let Some(ref comment) = self.header_info.comment {
            header.extend_from_slice(comment.as_bytes());
            header.push(0);
        }
        writer.write_all(&header)?;

        // Use a CRC combiner to compute final CRC
        // Each block's CRC is computed in parallel, then combined
        let crc_parts: Vec<CrcSlot<crc32fast::Hasher>> = (0..num_blocks)
            .map(|_| CrcSlot(UnsafeCell::new(MaybeUninit::uninit())))
            .collect();

        // Compress all blocks using custom scheduler with dedicated writer thread
        let mut writer = compress_parallel(
            data,
            block_size,
            self.num_threads,
            writer,
            |block_idx, block, dict, is_last, output| {
                // Compress this block with dictionary
                compress_block_with_dict(block, dict, level, block_size, is_last, output);

                // Compute CRC for this block
                let mut hasher = crc32fast::Hasher::new();
                hasher.update(block);
                unsafe {
                    *crc_parts[block_idx].0.get() = MaybeUninit::new(hasher);
                }
                // flate2 sync-flush chunks are complete byte-aligned streams:
                // written verbatim, never bit-shifted.
                crate::compress::deflate::bitstream::ChunkMeta::ALIGNED
            },
        )?;

        // Combine CRCs in order
        let mut combined_hasher = crc32fast::Hasher::new();
        for part in &crc_parts {
            let hasher = unsafe { (*part.0.get()).assume_init_read() };
            combined_hasher.combine(&hasher);
        }
        let combined_crc = combined_hasher.finalize();

        // Write gzip trailer
        let isize = (data_len as u32).to_le_bytes();
        writer.write_all(&combined_crc.to_le_bytes())?;
        writer.write_all(&isize)?;

        Ok(())
    }

    /// Parallel pipelined compression using the pure-Rust DEFLATE engine.
    ///
    /// Byte-for-byte the same framing and scheduling as
    /// [`Self::compress_parallel_pipeline`] — single-member gzip (header +
    /// concatenated per-chunk DEFLATE + combined CRC/ISIZE), the same
    /// data-length-only block grid, the same dictionary-from-previous-chunk, the
    /// same in-order streaming writer and CRC-combine — EXCEPT each chunk is
    /// compressed by [`deflate::encode_deflate_segment_to_sink`] instead of
    /// flate2/zlib-ng. Non-final chunks are closed with a sync-flush marker by
    /// that function so the concatenation is one valid DEFLATE stream.
    ///
    /// NOTE (2026-11-08, grid-by-threads): the grid is the T4 layout for every
    /// N ≤ 4 and scales with the live thread count for N > 4
    /// (`target_chunks = N × cpt`; see [`pipelined_block_size`]), so `-p N`
    /// streams are per-N deterministic but MAY differ across N for N > 4
    /// (renegotiated contract, charter amendment v2; gates:
    /// `tests/thread_byte_parity.rs`). The N ≤ 4 cross-N byte identity that
    /// PR-2 landed is preserved.
    /// T1 remains a distinct whole-buffer stream class (a digest tie with the
    /// chunked route is structurally unreachable; the tie is sizes-only —
    /// `FINAL-ADJUDICATION.md:48`). The parallel path parses with
    /// `level::params_parallel` + `HeaderBudget::Generous`, keyed on
    /// `parallel` — plus, since the 2026-11-11 wave-9 `-p2` route flip, the
    /// live thread count for ONE band: L9-L12 at threads <= 2 parse the
    /// chunked Lazy2-600 arm instead of near-optimal (renegotiated T2 arm;
    /// `tests/thread_byte_parity.rs` is the gate).
    fn compress_parallel_pipeline_pure<W: Write + Send>(
        &self,
        data: &[u8],
        mut writer: W,
    ) -> io::Result<()> {
        use crate::compress::deflate;

        // Pass the real compression level (1..=12) straight through — the
        // pure-Rust engine has its own per-level parser table and does NOT need
        // the zlib-ng L1→L2 remap that `adjust_compression_level` applies.
        let level = self.compression_level;
        let data_len = data.len();
        let block_size = self.grid_block_size(data_len, self.num_threads, level);
        let num_blocks = data_len.div_ceil(block_size);

        // -vv chunk-grid report (issue #259): ONE stderr line naming the grid
        // this run actually uses — route name, effective thread count, the
        // per-chunk block size and its source (computed grid vs explicit
        // `-b`), chunk count, avg + max chunk size. Read-only over the
        // `block_size`/`num_blocks`/`data_len` values already computed above
        // (avg/max are plain arithmetic on them, not a second grid call), so
        // the encode below is untouched with the report on or off. The
        // single-stream paths of `compress_buffer_pure` (empty input, level 0,
        // the whole-buffer T1 route) use no chunk grid and stay silent; the T1
        // routes report their whole-buffer summary from their own call sites.
        if self.report_chunk_grid {
            let block_source = if self.block_size_override.is_some() {
                "explicit-b"
            } else {
                "computed"
            };
            // num_blocks >= 1 here: empty input is handled by the earlier
            // empty-member branch of `compress_buffer_pure`, so the avg
            // division never divides by zero.
            let avg = data_len / num_blocks;
            let max = block_size.min(data_len);
            eprintln!(
                "gzippy: chunk grid: route={} threads={} block={} block-source={} chunks={} avg={} max={}",
                crate::compress::route::PURE_PARALLEL_PIPELINE,
                self.num_threads,
                block_size,
                block_source,
                num_blocks,
                avg,
                max,
            );
        }

        // Write container header before spawning threads (identical to the flate2 path).
        writer.write_all(&self.header_bytes())?;

        // Gzip: per-block CRC32 parts, combined in order after all workers
        // join. Zlib: per-block Adler-32 (raw `adler32(block)` values) folded
        // in order with [`adler32_combine`] — the worker computes its own
        // chunk's checksum, so NEITHER container adds a sequential pass over
        // the input behind the pipeline.
        let is_gzip = self.container == ContainerKind::Gzip;
        let crc_parts: Vec<CrcSlot<crc32fast::Hasher>> = if is_gzip {
            (0..num_blocks)
                .map(|_| CrcSlot(UnsafeCell::new(MaybeUninit::uninit())))
                .collect()
        } else {
            Vec::new()
        };
        let adler_parts: Vec<CrcSlot<u32>> = if is_gzip {
            Vec::new()
        } else {
            (0..num_blocks)
                .map(|_| CrcSlot(UnsafeCell::new(MaybeUninit::uninit())))
                .collect()
        };

        let mut writer = compress_parallel(
            data,
            block_size,
            self.num_threads,
            writer,
            |block_idx, block, dict, is_last, output| {
                // Compress this chunk with the pure-Rust engine as a raw
                // SPLICE FRAGMENT: no sync-flush seam, no byte-align padding.
                // The writer thread bit-splices fragments into one continuous
                // DEFLATE stream, so the old ~5-byte-per-chunk framing floor
                // never reaches the output (except ahead of a fragment that
                // contains a stored block, which must start byte-aligned —
                // the returned ChunkMeta says so and the splicer re-creates
                // the seam at exactly those boundaries).
                output.clear();
                // `parallel = true`: this IS the T>1 chunk worker, so it uses
                // `level::params_parallel` — the stronger parse the T4 wall slack pays for
                // (except the wave-9 -p2 flip: L9-L12 at <= 2 threads parse chunked
                // Lazy2-600). The T1 path (`encode_gzip_slack_padded_to_vec`) never
                // reaches here and is byte-unchanged.
                let meta = deflate::encode_deflate_splice_chunk_to_sink(
                    block,
                    dict.unwrap_or(&[]),
                    level,
                    is_last,
                    output,
                    true,
                    self.num_threads,
                    data_len,
                );

                if is_gzip {
                    let mut hasher = crc32fast::Hasher::new();
                    hasher.update(block);
                    // SAFETY: `compress_parallel` returns Ok only when every block
                    // was compressed (its debug_assert pins that invariant where
                    // the counter lives); the `?` below skips this combine loop on
                    // any cancelled/failed run, because a claimed-but-unfinished
                    // slot would leave `crc_parts` entries uninitialized.
                    unsafe {
                        *crc_parts[block_idx].0.get() = MaybeUninit::new(hasher);
                    }
                } else {
                    // SAFETY: as above — every block's worker ran to completion,
                    // so each `adler_parts` slot is written exactly once.
                    unsafe {
                        *adler_parts[block_idx].0.get() = MaybeUninit::new(adler32(block));
                    }
                }
                meta
            },
        )?;

        // Combine/emit the container trailer in block order.
        let isize = (data_len as u32).to_le_bytes();
        match self.container {
            ContainerKind::Gzip => {
                let mut combined_hasher = crc32fast::Hasher::new();
                for part in &crc_parts {
                    // SAFETY: compressor_parallel reported no error, so every block's
                    // worker ran to completion (see the debug_assert in
                    // `compress_parallel`) — every slot here is initialized.
                    let hasher = unsafe { (*part.0.get()).assume_init_read() };
                    combined_hasher.combine(&hasher);
                }
                let combined_crc = combined_hasher.finalize();
                writer.write_all(&combined_crc.to_le_bytes())?;
                writer.write_all(&isize)?;
            }
            ContainerKind::Zlib => {
                let mut combined = 1u32; // the empty prefix: s1 = 1
                for (idx, part) in adler_parts.iter().enumerate() {
                    let chunk_len = data.chunks(block_size).nth(idx).map_or(0, |c| c.len());
                    // SAFETY: `compress_parallel` reported no error, so every
                    // block's worker ran to completion — every slot is initialized.
                    let chunk_adler = unsafe { (*part.0.get()).assume_init_read() };
                    combined = adler32_combine(combined, chunk_adler, chunk_len);
                }
                writer.write_all(&combined.to_be_bytes())?;
            }
        }

        flush_writer(&mut writer)?;
        Ok(())
    }

    /// Sequential compression (single-threaded, for -p1)
    #[cfg(any(test, feature = "ffi-oracle"))]
    fn compress_sequential<W: Write>(&self, data: &[u8], mut writer: W) -> io::Result<()> {
        use crc32fast::Hasher;

        let level = adjust_compression_level(self.compression_level);

        // Write gzip header with FNAME/MTIME
        let mut header = Vec::with_capacity(64);
        let mut flags: u8 = 0x00;
        if self.header_info.filename.is_some() {
            flags |= 0x08;
        }
        if self.header_info.comment.is_some() {
            flags |= 0x10;
        }
        header.extend_from_slice(&[0x1f, 0x8b, 0x08, flags]);
        header.extend_from_slice(&self.header_info.mtime.to_le_bytes());
        header.extend_from_slice(&[0x00, 0xff]);
        if let Some(ref name) = self.header_info.filename {
            header.extend_from_slice(name.as_bytes());
            header.push(0);
        }
        if let Some(ref comment) = self.header_info.comment {
            header.extend_from_slice(comment.as_bytes());
            header.push(0);
        }
        writer.write_all(&header)?;

        let mut compress = Compress::new(Compression::new(level), false);
        let block_size = self.grid_block_size(data.len(), 1, level);
        let mut output_buf = vec![0u8; block_size * 2];
        let mut crc_hasher = Hasher::new();

        let blocks: Vec<&[u8]> = data.chunks(block_size).collect();

        for (i, block) in blocks.iter().enumerate() {
            crc_hasher.update(block);

            // Set dictionary from previous block
            if i > 0 {
                let prev = blocks[i - 1];
                let dict = if prev.len() > DICT_SIZE {
                    &prev[prev.len() - DICT_SIZE..]
                } else {
                    prev
                };
                let _ = compress.set_dictionary(dict);
            }

            let flush = if i == blocks.len() - 1 {
                FlushCompress::Finish
            } else {
                FlushCompress::Sync
            };

            let mut block_data = *block;
            loop {
                let before_in = compress.total_in();
                let before_out = compress.total_out();
                let status = compress.compress(block_data, &mut output_buf, flush)?;
                let consumed = (compress.total_in() - before_in) as usize;
                let produced = (compress.total_out() - before_out) as usize;

                if produced > 0 {
                    writer.write_all(&output_buf[..produced])?;
                }

                block_data = &block_data[consumed..];

                match status {
                    Status::Ok if block_data.is_empty() && flush != FlushCompress::Finish => break,
                    Status::BufError if produced == 0 => break,
                    Status::StreamEnd => break,
                    _ => {}
                }
            }
        }

        // Write trailer
        let crc = crc_hasher.finalize();
        writer.write_all(&crc.to_le_bytes())?;
        writer.write_all(&(data.len() as u32).to_le_bytes())?;

        Ok(())
    }
}

/// Raw DEFLATE payload bytes for a whole-stream (T1-style) encode of `data`
/// at `level`: the libdeflate port where it owns the level, otherwise the
/// production T1 whole-stream encoder minus its fixed 10-byte gzip header.
/// The zlib arm of `compress_exact_to_writer` (issue #303) frames exactly
/// these bytes with CMF/FLG + Adler-32, so both containers are served by
/// the same engine selection.
fn raw_deflate_body(data: &[u8], level: u32) -> io::Result<Vec<u8>> {
    let mut body = Vec::new();
    if level <= 9 && crate::compress::deflate::level_uses_ldx(level) {
        if !crate::compress::ldx::compress_into(level, data, &mut body) {
            return Err(io::Error::other(
                "libdeflate port does not support this level",
            ));
        }
    } else {
        let gzip = crate::compress::deflate::encode_gzip_bytes_to_vec(data, level);
        // Strip BOTH the fixed 10-byte gzip header and the 8-byte CRC32 +
        // ISIZE trailer: this returns the raw DEFLATE payload only (the
        // zlib container appends its own Adler-32, not gzip's trailer).
        body.extend_from_slice(&gzip[10..gzip.len() - 8]);
    }
    Ok(body)
}

/// Compress a single block with optional dictionary
///
/// Uses thread-local Compress object to avoid per-block allocation.
#[cfg(any(test, feature = "ffi-oracle"))]
fn compress_block_with_dict(
    block: &[u8],
    dict: Option<&[u8]>,
    level: u32,
    block_size: usize,
    is_last: bool,
    output: &mut Vec<u8>,
) {
    PIPELINED_COMPRESS.with(|comp_cell| {
        let mut comp_opt = comp_cell.borrow_mut();

        output.clear();

        // Ensure buffer is large enough for worst case (incompressible data).
        // Compressed output can be slightly larger than input for random data.
        let initial_capacity = block_size + (block_size / 10) + 1024;
        if output.capacity() < initial_capacity {
            output.reserve(initial_capacity - output.capacity());
        }

        // Get or create Compress at the right level
        let compress = match comp_opt.as_mut() {
            Some((cached_level, comp)) if *cached_level == level => {
                comp.reset();
                comp
            }
            _ => {
                *comp_opt = Some((level, Compress::new(Compression::new(level), false)));
                &mut comp_opt.as_mut().unwrap().1
            }
        };

        // Set dictionary if provided (last 32KB of previous block's input)
        if let Some(d) = dict {
            // Only use last DICT_SIZE bytes
            let dict_slice = if d.len() > DICT_SIZE {
                &d[d.len() - DICT_SIZE..]
            } else {
                d
            };
            let _ = compress.set_dictionary(dict_slice);
        }

        let flush = if is_last {
            FlushCompress::Finish
        } else {
            FlushCompress::Sync
        };

        let mut input = block;

        loop {
            let before_in = compress.total_in();
            let status = compress
                .compress_vec(input, output, flush)
                .expect("compression failed");

            let consumed = (compress.total_in() - before_in) as usize;
            input = &input[consumed..];

            match status {
                Status::Ok if input.is_empty() && flush != FlushCompress::Finish => break,
                Status::BufError => {
                    // Need more output space (rare case for incompressible data)
                    let extra = output.capacity().max(1024);
                    output.reserve(extra);
                }
                Status::StreamEnd => break,
                _ => {}
            }
        }
    })
}

// These tests exercise the C-FFI flate2 dictionary compress path and the ParallelGzEncoder
// oracle, both compiled only under `ffi-oracle`.
#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::GzDecoder;
    use std::io::Read;

    #[test]
    fn test_pipelined_compress() {
        let data = b"Hello, world! ".repeat(10000);
        let mut output = Vec::new();

        let encoder = PipelinedGzEncoder::new(9, 4);
        encoder
            .compress(std::io::Cursor::new(&data), &mut output)
            .unwrap();

        // Verify we can decompress
        let mut decoder = GzDecoder::new(&output[..]);
        let mut decompressed = Vec::new();
        decoder.read_to_end(&mut decompressed).unwrap();

        assert_eq!(decompressed, data);
    }

    #[test]
    fn test_pipelined_vs_parallel_size() {
        use crate::compress::parallel::ParallelGzEncoder;

        let data = b"The quick brown fox jumps over the lazy dog. ".repeat(5000);

        // Pipelined (with dictionary)
        let mut pipelined_output = Vec::new();
        let pipelined = PipelinedGzEncoder::new(9, 4);
        pipelined
            .compress(std::io::Cursor::new(&data), &mut pipelined_output)
            .unwrap();

        // Parallel (independent blocks)
        let mut parallel_output = Vec::new();
        let parallel = ParallelGzEncoder::new(9, 4);
        parallel
            .compress(std::io::Cursor::new(&data), &mut parallel_output)
            .unwrap();

        // Pipelined should be smaller (dictionary sharing)
        println!(
            "Pipelined: {} bytes, Parallel: {} bytes",
            pipelined_output.len(),
            parallel_output.len()
        );
        assert!(
            pipelined_output.len() <= parallel_output.len(),
            "Pipelined should produce smaller output"
        );
    }
}
