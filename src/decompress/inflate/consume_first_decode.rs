//! Consume-First Decode - Matching libdeflate's Exact Structure
//!
//! This is a fresh implementation that exactly matches libdeflate's decompress_template.h.
//! Key invariants:
//! 1. Entry is preloaded BEFORE the loop body
//! 2. Consume happens FIRST (unconditionally)
//! 3. saved_bitbuf is captured BEFORE consume
//! 4. Every literal path ends with `continue` - NEVER falls through to length
//! 5. Length handling is ONLY reached if NOT a literal

#![allow(dead_code)]

#[cfg(target_arch = "aarch64")]
#[allow(unused_imports)]
use std::arch::aarch64::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64;

use crate::decompress::inflate::jit_decode::TableFingerprint;
use crate::decompress::inflate::libdeflate_entry::{DistTable, LitLenTable};
use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{Error, ErrorKind, Result};

#[inline(always)]
fn unlikely(b: bool) -> bool {
    b
}

// Thread-local cache for built Huffman tables (bounded & collision-checked).
const MAX_TABLE_CACHE_ENTRIES: usize = 64;
type TableCacheEntry = (Vec<u8>, Vec<u8>, LitLenTable, DistTable);

thread_local! {
    static TABLE_CACHE: RefCell<HashMap<TableFingerprint, TableCacheEntry>> =
        RefCell::new(HashMap::new());
    static CACHE_STATS: RefCell<(usize, usize)> = const { RefCell::new((0, 0)) }; // (hits, misses)
    static SPEC_CACHE: RefCell<crate::decompress::inflate::specialized_decode::SpecializedCache> =
        RefCell::new(crate::decompress::inflate::specialized_decode::SpecializedCache::new());
    static SPEC_STATS: RefCell<(usize, usize)> = const { RefCell::new((0, 0)) }; // (specialized_used, generic_used)
    static BLOCK_STATS: RefCell<BlockStats> = const { RefCell::new(BlockStats::new()) };
    // Timing stats: (table_build_nanos, decode_nanos, header_parse_nanos)
    static TIMING_STATS: RefCell<TimingStats> = const { RefCell::new(TimingStats::new()) };
}

/// Timing statistics for profiling table building vs decoding
#[derive(Debug, Clone, Copy, Default)]
pub struct TimingStats {
    pub table_build_nanos: u64,
    pub decode_nanos: u64,
    pub header_parse_nanos: u64,
    pub table_build_count: u64,
    pub decode_count: u64,
}

impl TimingStats {
    pub const fn new() -> Self {
        Self {
            table_build_nanos: 0,
            decode_nanos: 0,
            header_parse_nanos: 0,
            table_build_count: 0,
            decode_count: 0,
        }
    }
}

/// Block type statistics for analysis
#[derive(Debug, Clone, Copy, Default)]
pub struct BlockStats {
    pub stored_blocks: usize,
    pub fixed_blocks: usize,
    pub dynamic_blocks: usize,
    pub stored_bytes: usize,
    pub fixed_bytes: usize,
    pub dynamic_bytes: usize,
}

impl BlockStats {
    pub const fn new() -> Self {
        Self {
            stored_blocks: 0,
            fixed_blocks: 0,
            dynamic_blocks: 0,
            stored_bytes: 0,
            fixed_bytes: 0,
            dynamic_bytes: 0,
        }
    }

    pub fn total_blocks(&self) -> usize {
        self.stored_blocks + self.fixed_blocks + self.dynamic_blocks
    }

    pub fn total_bytes(&self) -> usize {
        self.stored_bytes + self.fixed_bytes + self.dynamic_bytes
    }
}

/// Get cache statistics (hits, misses, hit_rate)
pub fn get_cache_stats() -> (usize, usize, f64) {
    CACHE_STATS.with(|stats| {
        let (hits, misses) = *stats.borrow();
        let total = hits + misses;
        let rate = if total > 0 {
            hits as f64 / total as f64
        } else {
            0.0
        };
        (hits, misses, rate)
    })
}

/// Get specialized decoder statistics (used, fallback)
pub fn get_spec_stats() -> (usize, usize) {
    SPEC_STATS.with(|stats| *stats.borrow())
}

/// Get block type statistics
pub fn get_block_stats() -> BlockStats {
    BLOCK_STATS.with(|stats| *stats.borrow())
}

/// Get TABLE_CACHE size (number of unique fingerprints)
pub fn get_table_cache_size() -> usize {
    TABLE_CACHE.with(|cache| cache.borrow().len())
}

/// Get SPEC_CACHE detailed stats: (decoders, failed, total_uses, max_uses)
pub fn get_spec_cache_stats() -> (usize, usize, usize, usize) {
    SPEC_CACHE.with(|cache| cache.borrow().detailed_stats())
}

/// Get timing statistics
pub fn get_timing_stats() -> TimingStats {
    TIMING_STATS.with(|stats| *stats.borrow())
}

/// Reset all statistics (cache, spec, block, timing)
pub fn reset_cache_stats() {
    CACHE_STATS.with(|stats| {
        *stats.borrow_mut() = (0, 0);
    });
    SPEC_STATS.with(|stats| {
        *stats.borrow_mut() = (0, 0);
    });
    BLOCK_STATS.with(|stats| {
        *stats.borrow_mut() = BlockStats::new();
    });
    TABLE_CACHE.with(|cache| {
        cache.borrow_mut().clear();
    });
    SPEC_CACHE.with(|cache| {
        *cache.borrow_mut() =
            crate::decompress::inflate::specialized_decode::SpecializedCache::new();
    });
    TIMING_STATS.with(|stats| {
        *stats.borrow_mut() = TimingStats::new();
    });
}

// =============================================================================
// Bit Extraction - BMI2 BZHI on x86_64, branchless fallback elsewhere
// =============================================================================

/// Extract low n bits from a value using BMI2 BZHI when available
/// On x86_64 with BMI2, this compiles to a single `bzhi` instruction
/// Elsewhere, uses branchless mask computation
#[inline(always)]
fn bzhi_u64(x: u64, n: u32) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        use std::arch::x86_64::_bzhi_u64;
        // BMI2 bzhi instruction - single cycle bit extraction
        unsafe { _bzhi_u64(x, n) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        // Branchless: compute mask and apply
        // For n=0, mask = 0; for n=63, mask = 0x7FFF_FFFF_FFFF_FFFF
        let mask = (1u64 << (n & 63)).wrapping_sub(1);
        x & mask
    }
}

/// Alias for backward compatibility
#[allow(dead_code)]
#[inline(always)]
fn extract_bits(value: u64, n: u32) -> u64 {
    bzhi_u64(value, n)
}

// =============================================================================
// Bit Reader - Matching libdeflate exactly
// =============================================================================

/// Bit buffer matching libdeflate's structure
/// Bit buffer matching libdeflate's structure
pub struct Bits<'a> {
    pub data: &'a [u8],
    pub pos: usize,
    pub bitbuf: u64,
    pub bitsleft: u32,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut bits = Self {
            data,
            pos: 0,
            bitbuf: 0,
            bitsleft: 0,
        };
        bits.refill();
        bits
    }

    /// Seek to a non-byte-aligned bit offset in `data`.
    pub fn at_bit_offset(data: &'a [u8], bit_offset: usize) -> Self {
        let byte_idx = bit_offset / 8;
        let skip = (bit_offset % 8) as u32;
        let mut bits = Self {
            data,
            pos: byte_idx,
            bitbuf: 0,
            bitsleft: 0,
        };
        if skip != 0 && byte_idx < data.len() {
            bits.bitbuf = (data[byte_idx] as u64) >> skip;
            bits.bitsleft = 8 - skip;
            bits.pos = byte_idx + 1;
        } else {
            bits.refill();
        }
        bits
    }

    /// Absolute bit position of the next bit to consume.
    pub fn bit_position(&self) -> usize {
        let b = self.bitsleft as u8;
        // Underflow (`b > 64`) means we consumed past available bits; treat as
        // 0 unread bits instead of clamping to 64 (which would rewind 8 bytes).
        let unread = if b > 64 { 0 } else { b as usize };
        self.pos.saturating_mul(8).saturating_sub(unread)
    }

    /// Branchless refill matching libdeflate
    /// CRITICAL: Handles underflow where bitsleft has wrapped to > 64, and
    /// safely treats `bitsleft == 64` as already full (avoiding `word << 64`).
    #[inline(always)]
    pub fn refill(&mut self) {
        // Detect and handle underflow (bitsleft > 64 means we consumed more than available)
        let bits_u8 = self.bitsleft as u8;
        if bits_u8 == 64 {
            return;
        }
        let bits_u8 = if bits_u8 > 64 {
            self.bitbuf = 0;
            0
        } else {
            bits_u8
        };

        if self.pos + 8 <= self.data.len() {
            let word = unsafe { (self.data.as_ptr().add(self.pos) as *const u64).read_unaligned() };
            let word = u64::from_le(word);
            self.bitbuf |= word << bits_u8;
            self.pos += (7 - ((bits_u8 >> 3) & 7)) as usize;
            self.bitsleft = (bits_u8 as u32) | 56;
        } else {
            self.refill_slow_with_bits(bits_u8);
        }
    }

    #[inline(never)]
    fn refill_slow_with_bits(&mut self, mut bits_u8: u8) {
        while bits_u8 <= 56 {
            if self.pos < self.data.len() {
                self.bitbuf |= (self.data[self.pos] as u64) << bits_u8;
                self.pos += 1;
                bits_u8 += 8;
            } else {
                break;
            }
        }
        self.bitsleft = bits_u8 as u32;
    }

    #[inline(never)]
    pub fn refill_slow(&mut self) {
        let bits_u8 = if (self.bitsleft as u8) > 64 {
            self.bitbuf = 0;
            0u8
        } else {
            self.bitsleft as u8
        };
        self.refill_slow_with_bits(bits_u8);
    }

    #[inline(always)]
    pub fn peek(&self) -> u64 {
        self.bitbuf
    }

    #[inline(always)]
    pub fn consume(&mut self, n: u32) {
        self.bitbuf >>= n as u8;
        // `wrapping_sub` matches the sibling `consume_entry` and libdeflate's
        // "garbage allowed in the high bits of bitsleft" model (`available()`
        // reads only the low 8 bits). For any valid stream `bitsleft >= n`, so
        // this is byte-identical; on malformed input it wraps instead of
        // panicking under overflow-checks. (Found by the parallel-SM fuzz
        // target via parse_dynamic_header on a crafted deflate header.)
        self.bitsleft = self.bitsleft.wrapping_sub(n);
    }

    /// Consume using entry's low 5 bits
    #[inline(always)]
    pub fn consume_entry(&mut self, entry: u32) {
        self.bitbuf >>= entry as u8;
        self.bitsleft = self.bitsleft.wrapping_sub(entry & 0x1F);
    }

    /// Available bits (low 8 bits only - matching libdeflate's (u8)bitsleft pattern)
    #[inline(always)]
    pub fn available(&self) -> u32 {
        // libdeflate allows garbage in high bits, so cast to u8 for the real value
        (self.bitsleft as u8) as u32
    }

    pub fn align_to_byte(&mut self) {
        // bitsleft may have garbage in high bits, use (u8) cast
        let discard = (self.bitsleft as u8) & 7;
        self.consume(discard as u32);
    }

    pub fn read_u16(&mut self) -> u16 {
        self.align_to_byte();

        // If we have bytes in the bit buffer, extract from there
        if self.available() >= 16 {
            let val = (self.bitbuf & 0xFFFF) as u16;
            self.consume(16);
            return val;
        }

        // Need more bits, refill first
        self.refill();
        let val = (self.bitbuf & 0xFFFF) as u16;
        self.consume(16);
        val
    }
}

// =============================================================================
// Match Copy - Matching libdeflate's decompress_template.h lines 575-680
// =============================================================================

/// Prefetch hint for x86_64
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn prefetch_read(ptr: *const u8) {
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
}

/// Prefetch hint for arm64 via inline asm. `prfm pldl1keep` = preload
/// into L1 data cache, "keep" temporal locality hint. Universally
/// available on aarch64 (no extension needed). Stable Rust inline-asm
/// is the correct path since `core::arch::aarch64::_prefetch` is
/// unstable.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) fn prefetch_read(ptr: *const u8) {
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, preserves_flags, readonly),
        );
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
pub(crate) fn prefetch_read(_ptr: *const u8) {}

/// AVX2 copy for large non-overlapping matches (distance >= 32, length >= 64).
/// Uses 32-byte stores for 4x throughput vs scalar 8-byte copies.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn copy_match_avx2(mut dst: *mut u8, mut src: *const u8, end: *const u8) {
    while dst.add(32) <= end as *mut u8 {
        let v = x86_64::_mm256_loadu_si256(src as *const x86_64::__m256i);
        x86_64::_mm256_storeu_si256(dst as *mut x86_64::__m256i, v);
        src = src.add(32);
        dst = dst.add(32);
    }
    while dst < end as *mut u8 {
        (dst as *mut u64).write_unaligned((src as *const u64).read_unaligned());
        src = src.add(8);
        dst = dst.add(8);
    }
}

/// AVX2 byte fill for distance==1 RLE (memset-like).
/// Uses 32-byte broadcast stores.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fill_byte_avx2(mut dst: *mut u8, end: *const u8, byte: u8) {
    let pattern = x86_64::_mm256_set1_epi8(byte as i8);
    while dst.add(32) <= end as *mut u8 {
        x86_64::_mm256_storeu_si256(dst as *mut x86_64::__m256i, pattern);
        dst = dst.add(32);
    }
    let v = 0x0101010101010101u64 * (byte as u64);
    while dst < end as *mut u8 {
        (dst as *mut u64).write_unaligned(v);
        dst = dst.add(8);
    }
}

/// Fast match copy for fastloop - may write up to 40 bytes beyond length.
/// ONLY use when you have FASTLOOP_MARGIN bytes of buffer margin!
///
/// Faithful port of libdeflate 1.25's MATCH_COPY
/// (`lib/decompress_template.h:633-712`). vs the prior gzippy body this removes
/// (a) the per-match `len > 40` prefetch branch and (b) the leading
/// `dist >= 32 && len >= 64` SIMD branch that the common short-match path
/// had to fall through before reaching `dist >= 8`.
/// Here `offset >= WORDBYTES` (`dist >= 8`) is tested FIRST — exactly
/// libdeflate's order — and all copies are scalar unaligned machine words with
/// libdeflate's unroll (5× main, 4× RLE, 2× small-dist do-while). This is
/// branchless within each (dist,len) class and correct for OVERLAPPING copies
/// (`dist < len`): for `dist >= 8` each 8-byte read is at least one full word
/// behind `dst` (fully materialized); for `dist == 1` it is an RLE byte fill;
/// for `dist` in 2..=7 the stride-by-`dist` word copy lets each iteration
/// finalize exactly `dist` correct bytes ahead of the frontier. Max overrun
/// stays < 40 bytes (within the FASTLOOP overwrite budget), same contract as
/// before. Exhaustively gated by
/// `copy_match_fast_matches_naive_reference_all_dist_len`.
#[inline(always)]
pub(crate) fn copy_match_fast(
    output: &mut [u8],
    out_pos: usize,
    distance: u32,
    length: u32,
) -> usize {
    let dist = distance as usize;
    let len = length as usize;

    unsafe {
        let out_ptr = output.as_mut_ptr();
        let mut dst = out_ptr.add(out_pos);
        let mut src = out_ptr.add(out_pos - dist);
        let end = dst.add(len);

        // Copy one unaligned machine word src->dst and advance both by 8.
        macro_rules! cw {
            () => {{
                (dst as *mut u64).write_unaligned((src as *const u64).read_unaligned());
                src = src.add(8);
                dst = dst.add(8);
            }};
        }

        if dist >= 8 {
            // offset >= WORDBYTES (decompress_template.h:633-665): 5 unconditional
            // words then a 5×-unrolled word loop.
            cw!();
            cw!();
            cw!();
            cw!();
            cw!();
            while dst < end {
                cw!();
                cw!();
                cw!();
                cw!();
                cw!();
            }
        } else if dist == 1 {
            // RLE (decompress_template.h:666-691): broadcast byte, 4 unconditional
            // words then a 4×-unrolled fill loop (kept a multiple of 16 bytes so
            // the autovectorizer can widen it).
            let v = 0x0101010101010101u64 * (*src as u64);
            macro_rules! fw {
                () => {{
                    (dst as *mut u64).write_unaligned(v);
                    dst = dst.add(8);
                }};
            }
            fw!();
            fw!();
            fw!();
            fw!();
            while dst < end {
                fw!();
                fw!();
                fw!();
                fw!();
            }
        } else {
            // Small distance 2..=7 (decompress_template.h:692-706): word copy with
            // stride = offset, 2 unconditional words then a do-while of 2.
            macro_rules! sw {
                () => {{
                    (dst as *mut u64).write_unaligned((src as *const u64).read_unaligned());
                    src = src.add(dist);
                    dst = dst.add(dist);
                }};
            }
            sw!();
            sw!();
            loop {
                sw!();
                sw!();
                if dst >= end {
                    break;
                }
            }
        }
    }

    out_pos + len
}

/// Safe match copy for generic loop - writes exactly `length` bytes, no overwrite
#[inline(always)]
fn copy_match_safe(output: &mut [u8], out_pos: usize, distance: u32, length: u32) -> usize {
    let dist = distance as usize;
    let len = length as usize;
    let src_start = out_pos - dist;

    if dist >= len {
        // Non-overlapping - direct copy
        output.copy_within(src_start..src_start + len, out_pos);
    } else if dist == 1 {
        // RLE - fill with single byte
        let byte = output[src_start];
        for i in 0..len {
            output[out_pos + i] = byte;
        }
    } else {
        // Overlapping copy - must go byte by byte
        for i in 0..len {
            output[out_pos + i] = output[src_start + (i % dist)];
        }
    }

    out_pos + len
}

// =============================================================================
// Main Decode Function - Matching libdeflate's Structure EXACTLY
// =============================================================================

/// Debug logging for decode operations
/// Set DEBUG_POS environment variable to log around a specific position
/// Example: DEBUG_POS=124088477 cargo run --release --features debug_decode -- -d < file.gz
#[cfg(feature = "debug_decode")]
use std::io::Write;

#[cfg(feature = "debug_decode")]
thread_local! {
    static DEBUG_LOG: std::cell::RefCell<Option<std::fs::File>> = const { std::cell::RefCell::new(None) };
    static DEBUG_POS: std::cell::Cell<usize> = std::cell::Cell::new(
        std::env::var("DEBUG_POS").ok().and_then(|s| s.parse().ok()).unwrap_or(124088477)
    );
}

#[cfg(feature = "debug_decode")]
macro_rules! debug_write {
    ($out_pos:expr, $($arg:tt)*) => {
        DEBUG_POS.with(|pos| {
            let target = pos.get();
            // Log if within 200 bytes of target position
            if $out_pos >= target.saturating_sub(200) && $out_pos <= target + 200 {
                DEBUG_LOG.with(|log| {
                    let mut log = log.borrow_mut();
                    if log.is_none() {
                        *log = std::fs::File::create("/tmp/decode_debug.log").ok();
                    }
                    if let Some(ref mut f) = *log {
                        let _ = writeln!(f, $($arg)*);
                    }
                });
            }
        });
    };
}

/// Libdeflate-style optimized decoder
/// Key differences from baseline:
/// 1. `bitsleft -= entry` (garbage in high bits allowed)
/// 2. Entry preloaded at loop start, updated during iteration
/// 3. Pointer arithmetic instead of index
/// 4. Up to 2 extra literals decoded per iteration on 64-bit
/// 5. Next entry preloaded before refill to hide latency
#[inline(never)]
fn decode_huffman_libdeflate_style(
    bits: &mut Bits,
    output: &mut [u8],
    mut out_pos: usize,
    litlen: &LitLenTable,
    dist: &DistTable,
) -> Result<usize> {
    const FASTLOOP_MARGIN: usize = 320;
    const LITLEN_TABLEMASK: u64 = (1u64 << LitLenTable::TABLE_BITS) - 1;

    let out_ptr = output.as_mut_ptr();
    let out_end = output.len();
    let litlen_ptr = litlen.entries_ptr();

    // Local copies for register allocation
    let mut bitbuf = bits.bitbuf;
    let mut bitsleft = bits.bitsleft;
    let mut in_pos = bits.pos;
    let in_data = bits.data;
    let in_ptr = in_data.as_ptr();

    // Calculate fastloop input end - need margin for branchless refill
    // We use 32 bytes margin to account for multiple refills per iteration
    // (up to 3 refills in 8-literal path, each reading up to 8 bytes)
    let in_fastloop_end = in_data.len().saturating_sub(32);

    // Truly branchless refill for fastloop - ONLY use when in_pos < in_fastloop_end
    // NOTE: Underflow (bitsleft > 64) should not happen now that we refill BEFORE lookup
    // and check bitsleft >= 48 at loop start. If it does, the behavior is undefined.
    macro_rules! refill_branchless_fast {
        () => {
            unsafe {
                let bits_u8 = bitsleft as u8;
                let word = (in_ptr.add(in_pos) as *const u64).read_unaligned();
                let word = u64::from_le(word);
                bitbuf |= word << bits_u8;
                in_pos += (7 - ((bits_u8 >> 3) & 7)) as usize;
                bitsleft = (bits_u8 as u32) | 56;
            }
        };
    }

    // Safe refill with bounds checking - for generic loop
    macro_rules! refill_branchless {
        () => {
            if in_pos + 8 <= in_data.len() {
                refill_branchless_fast!();
            } else {
                // Slow path for end of input - also handle underflow
                let mut bits_u8 = bitsleft as u8;
                if bits_u8 > 64 {
                    bits_u8 = 0;
                    bitbuf = 0;
                }
                while bits_u8 <= 56 && in_pos < in_data.len() {
                    bitbuf |= (in_data[in_pos] as u64) << bits_u8;
                    in_pos += 1;
                    bits_u8 = bits_u8.wrapping_add(8);
                }
                bitsleft = bits_u8 as u32;
            }
        };
    }

    // Inline entry lookup: mask + indexed load
    // On ARM64 compiles to: AND Xidx, Xbitbuf, #MASK; LDR Wentry, [Xtable, Xidx, LSL #2]
    macro_rules! lookup {
        () => {
            unsafe { (*litlen_ptr.add((bitbuf & LITLEN_TABLEMASK) as usize)).raw() }
        };
    }

    // =========================================================================
    // HUFFDEC micro-ops: software equivalents of a fused indexed-load instruction
    //
    // These two macros capture the critical serial dependency chain in Huffman
    // decoding. A hypothetical hardware HUFFDEC instruction would fuse the
    // table lookup with the bit-buffer shift into a single pipeline stage.
    // In software, we express the same intent by keeping these operations
    // adjacent with nothing between them, giving the CPU's OoO engine the
    // best chance to pipeline them.
    //
    // The critical path per symbol is:
    //   LSR  Xbitbuf, Xbitbuf, Xentry       (1 cycle: consume)
    //   AND  Xidx, Xbitbuf, #MASK           (1 cycle: mask, depends on LSR)
    //   LDR  Wentry, [Xtable, Xidx, LSL #2] (3-4 cycles: load, depends on AND)
    //   SUB  Wbitsleft, Wbitsleft, Wentry    (parallel with LSR, free)
    // Total: 5-6 cycles per symbol on the critical path.
    // =========================================================================

    /// Consume current entry from bit buffer, return saved_bitbuf for extra bits.
    /// Used at loop top where we need saved_bitbuf but don't know the entry type yet.
    macro_rules! consume {
        ($entry:expr) => {{
            let saved = bitbuf;
            bitbuf >>= $entry as u8;
            bitsleft = bitsleft.wrapping_sub($entry);
            saved
        }};
    }

    /// Fused consume + lookup: the HUFFDEC micro-op.
    /// Consumes current entry's bits from bitbuf, then immediately looks up the
    /// next entry. This is the innermost serial dependency in deflate decoding —
    /// the shift feeds the mask feeds the load. Keeping these adjacent and
    /// uninterrupted is critical for throughput.
    macro_rules! huffdec {
        ($entry:expr) => {{
            bitbuf >>= $entry as u8;
            bitsleft = bitsleft.wrapping_sub($entry);
            $entry = lookup!();
        }};
    }

    // PRELOAD first entry BEFORE loop (libdeflate pattern)
    refill_branchless!();
    let mut entry = lookup!();

    // The multi-literal path consumes up to 4 entries (each up to TABLE_BITS) before
    // the mandatory refill after literal 4. We need enough bits to cover this worst case.
    // For TABLE_BITS=11: 4*11=44, for 13: 4*13=52, for 15: 4*15=60.
    // After refill, bitsleft is at least 56, so threshold must be <= 56.
    // For TABLE_BITS >= 15, we cap at 56 and rely on the intermediate refills in the
    // multi-literal path (added below for literal 3 when TABLE_BITS > 13).
    const REFILL_THRESHOLD: u8 = if LitLenTable::TABLE_BITS * 4 <= 56 {
        LitLenTable::TABLE_BITS * 4
    } else {
        56
    };

    // FASTLOOP - check BOTH input and output bounds to enable truly branchless refill
    while in_pos < in_fastloop_end && out_pos + FASTLOOP_MARGIN <= out_end {
        // CRITICAL: Ensure we have enough bits BEFORE starting a multi-literal batch.
        if (bitsleft as u8) < REFILL_THRESHOLD {
            refill_branchless_fast!();
        }

        // consume! — save bitbuf for extra bits, then consume entry's bits.
        // saved_bitbuf is used by the length code path for extra bits extraction.
        let saved_bitbuf = consume!(entry);

        // Check LITERAL (bit 31 set = negative as i32)
        if (entry as i32) < 0 {
            // LITERAL PATH - libdeflate style multi-literal decode
            // Note: E1 was already consumed above. Bare lookup for E2.
            let lit1 = (entry >> 16) as u8;
            entry = lookup!();

            if (entry as i32) < 0 {
                // 2nd literal — huffdec! fuses consume + next lookup
                let lit2 = (entry >> 16) as u8;
                huffdec!(entry);

                if (entry as i32) < 0 {
                    // 3rd literal
                    let lit3 = (entry >> 16) as u8;
                    // For TABLE_BITS > 13: 3 × TABLE_BITS can exceed 56 bits,
                    // so we need to refill before the 4th literal
                    if LitLenTable::TABLE_BITS > 13 && (bitsleft as u8) < 32 {
                        refill_branchless_fast!();
                    }
                    huffdec!(entry);

                    if (entry as i32) < 0 {
                        // 4th literal
                        let lit4 = (entry >> 16) as u8;
                        // Always refill before 5th lookup - we need bits for potential length/distance
                        // CRITICAL: Must refill BEFORE lookup so entry matches the post-refill bitbuf
                        consume!(entry);
                        refill_branchless_fast!();
                        entry = lookup!();

                        if (entry as i32) < 0 {
                            // 5th literal
                            let lit5 = (entry >> 16) as u8;
                            huffdec!(entry);

                            // Try to decode 3 more literals for 8-literal batch
                            if (entry as i32) < 0 {
                                // 6th literal
                                let lit6 = (entry >> 16) as u8;
                                huffdec!(entry);

                                if (entry as i32) < 0 {
                                    // 7th literal
                                    let lit7 = (entry >> 16) as u8;
                                    // Refill BEFORE lookup to ensure entry matches post-refill bitbuf
                                    consume!(entry);
                                    refill_branchless_fast!();
                                    entry = lookup!();

                                    if (entry as i32) < 0 {
                                        // 8th literal — write all 8 at once
                                        let lit8 = (entry >> 16) as u8;
                                        huffdec!(entry);

                                        // Pack 8 literals into a u64 and write
                                        let packed = (lit1 as u64)
                                            | ((lit2 as u64) << 8)
                                            | ((lit3 as u64) << 16)
                                            | ((lit4 as u64) << 24)
                                            | ((lit5 as u64) << 32)
                                            | ((lit6 as u64) << 40)
                                            | ((lit7 as u64) << 48)
                                            | ((lit8 as u64) << 56);
                                        unsafe {
                                            (out_ptr.add(out_pos) as *mut u64)
                                                .write_unaligned(packed);
                                        }
                                        out_pos += 8;
                                        continue;
                                    }

                                    // 7 literals
                                    let packed = (lit1 as u64)
                                        | ((lit2 as u64) << 8)
                                        | ((lit3 as u64) << 16)
                                        | ((lit4 as u64) << 24)
                                        | ((lit5 as u64) << 32)
                                        | ((lit6 as u64) << 40)
                                        | ((lit7 as u64) << 48);
                                    unsafe {
                                        (out_ptr.add(out_pos) as *mut u64).write_unaligned(packed);
                                    }
                                    out_pos += 7;
                                    continue;
                                }

                                // 6 literals
                                let packed = (lit1 as u64)
                                    | ((lit2 as u64) << 8)
                                    | ((lit3 as u64) << 16)
                                    | ((lit4 as u64) << 24)
                                    | ((lit5 as u64) << 32)
                                    | ((lit6 as u64) << 40);
                                unsafe {
                                    (out_ptr.add(out_pos) as *mut u64).write_unaligned(packed);
                                }
                                out_pos += 6;
                                refill_branchless_fast!();
                                continue;
                            }

                            // 5 literals
                            let packed = (lit1 as u64)
                                | ((lit2 as u64) << 8)
                                | ((lit3 as u64) << 16)
                                | ((lit4 as u64) << 24)
                                | ((lit5 as u64) << 32);
                            unsafe {
                                (out_ptr.add(out_pos) as *mut u64).write_unaligned(packed);
                            }
                            out_pos += 5;
                            refill_branchless_fast!();
                            continue;
                        }

                        let packed = (lit1 as u32)
                            | ((lit2 as u32) << 8)
                            | ((lit3 as u32) << 16)
                            | ((lit4 as u32) << 24);
                        unsafe {
                            (out_ptr.add(out_pos) as *mut u32).write_unaligned(packed);
                        }
                        out_pos += 4;
                        continue;
                    }

                    // Pack 3 literals and write (u32 is fine, we only need 3 bytes)
                    let packed = (lit1 as u32) | ((lit2 as u32) << 8) | ((lit3 as u32) << 16);
                    unsafe {
                        (out_ptr.add(out_pos) as *mut u32).write_unaligned(packed);
                    }
                    out_pos += 3;
                    // Conditional refill - only if we need more bits
                    if (bitsleft as u8) < 32 {
                        refill_branchless_fast!();
                    }
                    continue;
                }

                let packed = (lit1 as u16) | ((lit2 as u16) << 8);
                unsafe {
                    (out_ptr.add(out_pos) as *mut u16).write_unaligned(packed);
                }
                out_pos += 2;
                // Conditional refill - only if we need more bits
                if (bitsleft as u8) < 32 {
                    refill_branchless_fast!();
                }
                continue;
            }

            unsafe {
                *out_ptr.add(out_pos) = lit1;
            }
            out_pos += 1;
            // Conditional refill - only if we need more bits
            if (bitsleft as u8) < 32 {
                refill_branchless_fast!();
            }
            continue;
        }

        // Not a literal - check EXCEPTIONAL (subtable, EOB, or invalid symbol)
        if (entry & 0x8000) != 0 {
            if (entry & 0x2000) != 0 {
                // HUFFDEC_END_OF_BLOCK
                bits.bitbuf = bitbuf;
                bits.bitsleft = bitsleft;
                bits.pos = in_pos;
                return Ok(out_pos);
            }
            if (entry & 0x4000) == 0 {
                return Err(Error::new(ErrorKind::InvalidData, "Invalid Huffman symbol"));
            }

            // Subtable lookup
            let subtable_start = (entry >> 16) as usize;
            let subtable_bits = ((entry >> 8) & 0x3F) as u64;
            let sub_idx = (bitbuf & ((1u64 << subtable_bits) - 1)) as usize;
            entry = unsafe { (*litlen_ptr.add(subtable_start + sub_idx)).raw() };

            let saved_sub = consume!(entry);

            if (entry as i32) < 0 {
                // Literal from subtable
                let lit = ((entry >> 16) & 0xFF) as u8;
                // Refill BEFORE lookup to ensure entry matches post-refill bitbuf
                refill_branchless_fast!();
                entry = lookup!();
                unsafe {
                    *out_ptr.add(out_pos) = lit;
                }
                out_pos += 1;
                continue;
            }
            if (entry & 0x2000) != 0 {
                // EOB from subtable
                bits.bitbuf = bitbuf;
                bits.bitsleft = bitsleft;
                bits.pos = in_pos;
                return Ok(out_pos);
            }
            if (entry & 0x8000) != 0 {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    "Invalid Huffman symbol in subtable",
                ));
            }

            // Length from subtable - BMI2 BZHI pattern
            let length = (entry >> 16)
                + (extract_bits(saved_sub, (entry as u8) as u32) >> ((entry >> 8) as u8)) as u32;

            // Decode distance
            refill_branchless_fast!();
            let mut dist_entry = dist.lookup(bitbuf);

            if dist_entry.is_subtable_ptr() {
                bitbuf >>= DistTable::TABLE_BITS;
                bitsleft = bitsleft.wrapping_sub(DistTable::TABLE_BITS as u32);
                dist_entry = dist.lookup_subtable_direct(dist_entry, bitbuf);
            }

            let dist_extra_saved = bitbuf;
            let dist_raw = dist_entry.raw();
            bitbuf >>= dist_raw as u8;
            bitsleft = bitsleft.wrapping_sub(dist_raw);
            let distance = (dist_raw >> 16)
                + (extract_bits(dist_extra_saved, (dist_raw as u8) as u32)
                    >> ((dist_raw >> 8) as u8)) as u32;

            if distance == 0 || distance as usize > out_pos {
                bits.bitbuf = bitbuf;
                bits.bitsleft = bitsleft;
                bits.pos = in_pos;
                return Err(Error::new(ErrorKind::InvalidData, "Invalid distance"));
            }

            // Refill BEFORE preload to ensure entry matches post-refill bitbuf
            refill_branchless_fast!();
            entry = lookup!();

            out_pos = copy_match_fast(output, out_pos, distance, length);
            continue;
        }

        // LENGTH CODE - distance lookup overlaps with length computation
        let mut dist_entry = dist.lookup(bitbuf);

        // Compute length while dist_entry fetch is in flight
        let length = (entry >> 16)
            + (extract_bits(saved_bitbuf, (entry as u8) as u32) >> ((entry >> 8) as u8)) as u32;

        // Conditional refill after length computation
        if (bitsleft as u8) < 32 {
            refill_branchless_fast!();
        }

        if dist_entry.is_subtable_ptr() {
            bitbuf >>= DistTable::TABLE_BITS;
            bitsleft = bitsleft.wrapping_sub(DistTable::TABLE_BITS as u32);
            // Use current bitbuf after consuming main table bits (libdeflate pattern)
            dist_entry = dist.lookup_subtable_direct(dist_entry, bitbuf);
        }

        let dist_extra_saved = bitbuf;
        let dist_raw = dist_entry.raw();
        bitbuf >>= dist_raw as u8;
        bitsleft = bitsleft.wrapping_sub(dist_raw);
        // BMI2 BZHI pattern for distance extra bits
        let distance = (dist_raw >> 16)
            + (extract_bits(dist_extra_saved, (dist_raw as u8) as u32) >> ((dist_raw >> 8) as u8))
                as u32;

        if distance == 0 || distance as usize > out_pos {
            bits.bitbuf = bitbuf;
            bits.bitsleft = bitsleft;
            bits.pos = in_pos;
            return Err(Error::new(ErrorKind::InvalidData, "Invalid distance"));
        }

        // Refill BEFORE preload to ensure entry matches post-refill bitbuf
        refill_branchless_fast!();
        entry = lookup!();

        out_pos = copy_match_fast(output, out_pos, distance, length);
    }

    // Write back state - the entry is preloaded but generic loop will re-lookup
    // Need to make sure bitsleft has valid low bits
    bits.bitbuf = bitbuf;
    bits.bitsleft = bitsleft & 0xFF; // Clear garbage in high bits for generic loop
    bits.pos = in_pos;

    // Generic loop for remainder
    decode_huffman_cf(bits, output, out_pos, litlen, dist)
}

/// Dispatch function - uses libdeflate-style decode with BZHI bit extraction
fn decode_huffman_with_dispatch(
    bits: &mut Bits,
    output: &mut [u8],
    out_pos: usize,
    litlen: &LitLenTable,
    dist: &DistTable,
) -> Result<usize> {
    // Use the original libdeflate-style decoder with bzhi_u64 for bit extraction
    decode_huffman_libdeflate_style(bits, output, out_pos, litlen, dist)
}

/// Inline match decode for flat loop
#[inline(always)]
fn decode_match_inline(
    bits: &mut Bits,
    output: &mut [u8],
    out_pos: usize,
    length: u32,
    dist: &DistTable,
) -> Result<usize> {
    bits.refill();
    let dist_saved = bits.peek();
    let mut dist_entry = dist.lookup(dist_saved);

    if dist_entry.is_subtable_ptr() {
        bits.consume(DistTable::TABLE_BITS as u32);
        dist_entry = dist.lookup_subtable(dist_entry, dist_saved);
    }

    let dist_extra_saved = bits.peek();
    bits.consume_entry(dist_entry.raw());
    let distance = dist_entry.decode_distance(dist_extra_saved);

    if distance == 0 || distance as usize > out_pos {
        return Err(Error::new(ErrorKind::InvalidData, "Invalid distance"));
    }

    Ok(copy_match_fast(output, out_pos, distance, length))
}

/// Public wrappers for block-level decode functions (used by two-pass parallel)
pub fn decode_stored_pub(bits: &mut Bits, output: &mut [u8], out_pos: usize) -> Result<usize> {
    decode_stored(bits, output, out_pos)
}

pub fn decode_fixed_pub(bits: &mut Bits, output: &mut [u8], out_pos: usize) -> Result<usize> {
    decode_fixed(bits, output, out_pos)
}

pub fn decode_dynamic_pub(bits: &mut Bits, output: &mut [u8], out_pos: usize) -> Result<usize> {
    decode_dynamic(bits, output, out_pos)
}

/// Non-inert counter: every call to the flat libdeflate-style decoder
/// (engine A) increments this. A harness asserts it advanced by exactly the
/// rep count after each timed loop, proving the flat kernel actually executed
/// — not a silently-skipped/inert path.
pub static FLAT_DECODE_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Flat-table (libdeflate-style) clean decoder, called with PRE-BUILT tables
/// so table-build can be amortized outside a timed loop and start at the SAME
/// body bit as engine B (`Block::decode_clean_into_contig`). A thin transparent
/// wrapper around the production `decode_huffman_libdeflate_style` — the SAME
/// function bgzf/scan/multi-member run — with a non-inert call counter.
#[doc(hidden)]
pub fn decode_flat_clean_pub(
    bits: &mut Bits,
    output: &mut [u8],
    out_pos: usize,
    litlen: &LitLenTable,
    dist: &DistTable,
) -> Result<usize> {
    FLAT_DECODE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    decode_huffman_libdeflate_style(bits, output, out_pos, litlen, dist)
}

/// Non-inert counter: every call to the parallel-SM clean-path bounded
/// flat fastloop (engine A, wired into `decode_clean_into_contig`) increments
/// this. A measurement asserts it advanced (>0) so the flat kernel is
/// PROVEN to have run on the production ParallelSM clean path (not inert /
/// silently-skipped on an arch-gate).
pub static FLAT_CONTIG_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Companion byte counter (bytes emitted by the bounded flat fastloop).
pub static FLAT_CONTIG_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Non-inert counter: every call to the engine-A flat CLEAN *careful
/// tail* (`decode_clean_careful_flat`, wired into the parallel-SM clean contig
/// path to finish the <FASTLOOP_MARGIN residual + the exact `n_max`/EOB
/// boundary that the bounded fastloop stops short of) increments this. A
/// positive count PROVES the clean path is 100% engine A — the engine-B
/// two-level careful loop no longer runs on the clean path.
pub static FLAT_CAREFUL_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Non-inert counter: every time the parallel-SM clean contig path
/// FALLS BACK to building the engine-B two-level `lut_litlen` table (i.e. the
/// flat engine A did NOT take the block). On a pure-clean run this stays 0,
/// PROVING the double table-build is gone from the clean path.
pub static CLEAN_LUT_BUILDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Outcome of one bounded flat-CLEAN careful-tail call.
pub enum FlatCarefulExit {
    /// Reached HUFFDEC_END_OF_BLOCK; `out_pos` is the byte just past EOB.
    EndOfBlock(usize),
    /// `out_pos` reached the `n_max`/`out_room` cap at a clean SYMBOL boundary
    /// (`bits` left consistent — `bit_position()` is exact). The block is NOT
    /// finished; the caller resumes from `bits` next call.
    Stopped(usize),
    /// Decoded an invalid backref distance (distance==0 or > available output).
    /// All `out_pos` bytes so far are valid; the caller surfaces a terminal
    /// error after committing them.
    InvalidDistance(usize),
}

/// Engine A's flat, RESUMABLE, CLEAN careful tail — the per-symbol decode that
/// finishes a block after [`decode_huffman_fastloop_bounded`] stops short of the
/// budget (by FASTLOOP_MARGIN) or runs out of input margin. It is byte-for-byte
/// the SAME per-symbol decode as [`decode_huffman_cf`]'s generic loop (the
/// proven production careful decode used by bgzf / scan_inflate / multi-member),
/// using the SAME flat `LitLenTable` / `DistTable` the bounded fastloop uses, so
/// the seam between the two is byte-exact BY CONSTRUCTION (identical tables,
/// identical entry-decode helpers, resuming from the canonical re-read `bits`).
///
/// Contract differences from `decode_huffman_cf` that make it the parallel-SM
/// CLEAN careful tail (replacing engine B's two-level careful loop):
///   * **Bounded + resumable.** Yields [`FlatCarefulExit::Stopped`] when
///     `out_pos >= out_cap_end` at a symbol boundary instead of running to
///     `output.len()`. This mirrors engine B's `while emitted < local_cap`
///     exactly: the cap is checked at the TOP of each iteration, so ONE full
///     symbol may overshoot `out_cap_end` by ≤ `MAX_RUN_LENGTH-1` bytes — the
///     identical overshoot semantics engine B had, which the caller's `out_room`
///     reservation (`cap - MAX_RUN_LENGTH - 8`) keeps in-bounds.
///   * **Exit enum, not Result.** EOB → `EndOfBlock`; a bad backref →
///     `InvalidDistance` (the caller maps it to a terminal `BlockError`). No
///     fallback hides the error.
///   * **`copy_match_safe`** (byte-by-byte, no copy overshoot) so a backref
///     landing at the cap never writes past the reserved headroom.
///
/// # Safety / bounds
/// `output.len() >= out_cap_end + MAX_RUN_LENGTH` so a full backref at the cap
/// stays in-bounds (the caller passes `out_cap_end <= cap - MAX_RUN_LENGTH - 8`).
pub(crate) fn decode_clean_careful_flat(
    bits: &mut Bits,
    output: &mut [u8],
    mut out_pos: usize,
    out_cap_end: usize,
    litlen: &LitLenTable,
    dist: &DistTable,
) -> FlatCarefulExit {
    FLAT_CAREFUL_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    loop {
        // Resumable cap: yield at a clean symbol boundary (block NOT finished).
        if out_pos >= out_cap_end {
            return FlatCarefulExit::Stopped(out_pos);
        }
        // Always refill at the top — handles end-of-input gracefully (mirror of
        // `decode_huffman_cf`'s generic loop).
        bits.refill();
        let mut saved_bitbuf = bits.peek();
        let mut entry = litlen.lookup(saved_bitbuf);
        if entry.is_subtable_ptr() {
            bits.consume(LitLenTable::TABLE_BITS as u32);
            entry = litlen.lookup_subtable(entry, saved_bitbuf);
            saved_bitbuf = bits.peek();
            bits.consume_entry(entry.raw());
        } else {
            bits.consume_entry(entry.raw());
        }

        if (entry.raw() as i32) < 0 {
            // LITERAL. `out_pos < out_cap_end <= output.len()` (top guard).
            output[out_pos] = entry.literal_value();
            out_pos += 1;
            continue;
        }

        if entry.is_end_of_block() {
            return FlatCarefulExit::EndOfBlock(out_pos);
        }
        if entry.is_exceptional() {
            return FlatCarefulExit::InvalidDistance(out_pos);
        }

        // LENGTH code — decode from saved_bitbuf, then DISTANCE.
        let length = entry.decode_length(saved_bitbuf);
        bits.refill();
        let dist_saved = bits.peek();
        let mut dist_entry = dist.lookup(dist_saved);
        if dist_entry.is_subtable_ptr() {
            bits.consume(DistTable::TABLE_BITS as u32);
            dist_entry = dist.lookup_subtable(dist_entry, dist_saved);
        }
        let dist_extra_saved = bits.peek();
        bits.consume_entry(dist_entry.raw());
        let distance = dist_entry.decode_distance(dist_extra_saved);
        if distance == 0 || distance as usize > out_pos {
            return FlatCarefulExit::InvalidDistance(out_pos);
        }
        out_pos = copy_match_safe(output, out_pos, distance, length);
    }
}

/// Outcome of one bounded-flat-fastloop call.
pub enum FlatFastloopExit {
    /// Reached HUFFDEC_END_OF_BLOCK; `out_pos` is the byte just past EOB.
    EndOfBlock(usize),
    /// Stopped on the output budget or input margin at a clean SYMBOL boundary
    /// (`bits` written back canonically — re-readable by any decoder). The
    /// block is NOT finished; the caller's resumable careful tail continues
    /// from `bits`.
    Stopped(usize),
    /// Decoded an invalid backref distance (distance==0 or > available output).
    /// All `out_pos` bytes emitted so far are valid; the caller must surface a
    /// terminal error after committing them. (`bits` left written-back.)
    InvalidDistance(usize),
}

/// Engine A's fastloop, parameterized by an EXPLICIT output budget end
/// (`out_fastloop_end`) that is decoupled from the slice length so the callable
/// can decode into a contiguous buffer that has copy-overshoot headroom beyond
/// the budget. Byte-for-byte the same per-symbol logic as
/// `decode_huffman_libdeflate_style`'s fastloop (consume_first_decode.rs:763)
/// with TWO differences:
///   1. the loop bound is `out_pos + FASTLOOP_MARGIN <= out_fastloop_end`
///      (the caller's `*pos + budget`), NOT `output.len()`;
///   2. on exit it returns a [`FlatFastloopExit`] instead of chaining into the
///      non-resumable generic tail (`decode_huffman_cf`) — the parallel-SM
///      caller owns a RESUMABLE careful tail (engine B) for the <FASTLOOP_MARGIN
///      residual + the exact n_max boundary.
///
/// On a `Stopped`/`EndOfBlock` exit the bit cursor sits at a clean symbol
/// boundary and `bits` is written back so `bits.bit_position()` is exact — the
/// caller re-reads a canonical `Bits` from that position (the N32-safe
/// reclass_reread seam) before handing to the careful tail.
///
/// # Safety contract (caller-enforced)
/// `output` must be valid for `[0, output.len())` and
/// `output.len() >= out_fastloop_end + MAX_RUN_LENGTH + copy_overshoot` so the
/// match-copy / 8-literal-store overshoot past `out_fastloop_end` stays
/// in-bounds. `out_fastloop_end <= output.len()`.
pub(crate) fn decode_huffman_fastloop_bounded(
    bits: &mut Bits,
    output: &mut [u8],
    mut out_pos: usize,
    out_fastloop_end: usize,
    litlen: &LitLenTable,
    dist: &DistTable,
) -> FlatFastloopExit {
    const FASTLOOP_MARGIN: usize = 320;
    const LITLEN_TABLEMASK: u64 = (1u64 << LitLenTable::TABLE_BITS) - 1;

    let out_ptr = output.as_mut_ptr();
    let litlen_ptr = litlen.entries_ptr();

    let mut bitbuf = bits.bitbuf;
    let mut bitsleft = bits.bitsleft;
    let mut in_pos = bits.pos;
    let in_data = bits.data;
    let in_ptr = in_data.as_ptr();
    let in_fastloop_end = in_data.len().saturating_sub(32);

    macro_rules! refill_branchless_fast {
        () => {
            unsafe {
                let bits_u8 = bitsleft as u8;
                let word = (in_ptr.add(in_pos) as *const u64).read_unaligned();
                let word = u64::from_le(word);
                bitbuf |= word << bits_u8;
                in_pos += (7 - ((bits_u8 >> 3) & 7)) as usize;
                bitsleft = (bits_u8 as u32) | 56;
            }
        };
    }
    macro_rules! lookup {
        () => {
            unsafe { (*litlen_ptr.add((bitbuf & LITLEN_TABLEMASK) as usize)).raw() }
        };
    }
    macro_rules! consume {
        ($entry:expr) => {{
            let saved = bitbuf;
            bitbuf >>= $entry as u8;
            bitsleft = bitsleft.wrapping_sub($entry);
            saved
        }};
    }
    macro_rules! huffdec {
        ($entry:expr) => {{
            bitbuf >>= $entry as u8;
            bitsleft = bitsleft.wrapping_sub($entry);
            $entry = lookup!();
        }};
    }
    macro_rules! writeback_stopped {
        () => {{
            bits.bitbuf = bitbuf;
            bits.bitsleft = bitsleft & 0xFF;
            bits.pos = in_pos;
        }};
    }

    // PRELOAD first entry BEFORE loop (libdeflate pattern). The fastloop input
    // margin guards the read; if the chunk's compressed tail is within 8 bytes
    // of the end we never enter the loop and the caller's careful tail starts
    // from the unmodified `bits`.
    if in_pos + 8 > in_data.len() {
        return FlatFastloopExit::Stopped(out_pos);
    }
    refill_branchless_fast!();
    let mut entry = lookup!();

    const REFILL_THRESHOLD: u8 = if LitLenTable::TABLE_BITS * 4 <= 56 {
        LitLenTable::TABLE_BITS * 4
    } else {
        56
    };

    while in_pos < in_fastloop_end && out_pos + FASTLOOP_MARGIN <= out_fastloop_end {
        if (bitsleft as u8) < REFILL_THRESHOLD {
            refill_branchless_fast!();
        }

        let saved_bitbuf = consume!(entry);

        if (entry as i32) < 0 {
            let lit1 = (entry >> 16) as u8;
            entry = lookup!();
            if (entry as i32) < 0 {
                let lit2 = (entry >> 16) as u8;
                huffdec!(entry);
                if (entry as i32) < 0 {
                    let lit3 = (entry >> 16) as u8;
                    if LitLenTable::TABLE_BITS > 13 && (bitsleft as u8) < 32 {
                        refill_branchless_fast!();
                    }
                    huffdec!(entry);
                    if (entry as i32) < 0 {
                        let lit4 = (entry >> 16) as u8;
                        consume!(entry);
                        refill_branchless_fast!();
                        entry = lookup!();
                        if (entry as i32) < 0 {
                            let lit5 = (entry >> 16) as u8;
                            huffdec!(entry);
                            if (entry as i32) < 0 {
                                let lit6 = (entry >> 16) as u8;
                                huffdec!(entry);
                                if (entry as i32) < 0 {
                                    let lit7 = (entry >> 16) as u8;
                                    consume!(entry);
                                    refill_branchless_fast!();
                                    entry = lookup!();
                                    if (entry as i32) < 0 {
                                        let lit8 = (entry >> 16) as u8;
                                        huffdec!(entry);
                                        let packed = (lit1 as u64)
                                            | ((lit2 as u64) << 8)
                                            | ((lit3 as u64) << 16)
                                            | ((lit4 as u64) << 24)
                                            | ((lit5 as u64) << 32)
                                            | ((lit6 as u64) << 40)
                                            | ((lit7 as u64) << 48)
                                            | ((lit8 as u64) << 56);
                                        unsafe {
                                            (out_ptr.add(out_pos) as *mut u64)
                                                .write_unaligned(packed);
                                        }
                                        out_pos += 8;
                                        continue;
                                    }
                                    let packed = (lit1 as u64)
                                        | ((lit2 as u64) << 8)
                                        | ((lit3 as u64) << 16)
                                        | ((lit4 as u64) << 24)
                                        | ((lit5 as u64) << 32)
                                        | ((lit6 as u64) << 40)
                                        | ((lit7 as u64) << 48);
                                    unsafe {
                                        (out_ptr.add(out_pos) as *mut u64).write_unaligned(packed);
                                    }
                                    out_pos += 7;
                                    continue;
                                }
                                let packed = (lit1 as u64)
                                    | ((lit2 as u64) << 8)
                                    | ((lit3 as u64) << 16)
                                    | ((lit4 as u64) << 24)
                                    | ((lit5 as u64) << 32)
                                    | ((lit6 as u64) << 40);
                                unsafe {
                                    (out_ptr.add(out_pos) as *mut u64).write_unaligned(packed);
                                }
                                out_pos += 6;
                                refill_branchless_fast!();
                                continue;
                            }
                            let packed = (lit1 as u64)
                                | ((lit2 as u64) << 8)
                                | ((lit3 as u64) << 16)
                                | ((lit4 as u64) << 24)
                                | ((lit5 as u64) << 32);
                            unsafe {
                                (out_ptr.add(out_pos) as *mut u64).write_unaligned(packed);
                            }
                            out_pos += 5;
                            refill_branchless_fast!();
                            continue;
                        }
                        let packed = (lit1 as u32)
                            | ((lit2 as u32) << 8)
                            | ((lit3 as u32) << 16)
                            | ((lit4 as u32) << 24);
                        unsafe {
                            (out_ptr.add(out_pos) as *mut u32).write_unaligned(packed);
                        }
                        out_pos += 4;
                        continue;
                    }
                    let packed = (lit1 as u32) | ((lit2 as u32) << 8) | ((lit3 as u32) << 16);
                    unsafe {
                        (out_ptr.add(out_pos) as *mut u32).write_unaligned(packed);
                    }
                    out_pos += 3;
                    if (bitsleft as u8) < 32 {
                        refill_branchless_fast!();
                    }
                    continue;
                }
                let packed = (lit1 as u16) | ((lit2 as u16) << 8);
                unsafe {
                    (out_ptr.add(out_pos) as *mut u16).write_unaligned(packed);
                }
                out_pos += 2;
                if (bitsleft as u8) < 32 {
                    refill_branchless_fast!();
                }
                continue;
            }
            unsafe {
                *out_ptr.add(out_pos) = lit1;
            }
            out_pos += 1;
            if (bitsleft as u8) < 32 {
                refill_branchless_fast!();
            }
            continue;
        }

        // Not a literal - check EXCEPTIONAL (subtable or EOB)
        if (entry & 0x8000) != 0 {
            if (entry & 0x2000) != 0 {
                writeback_stopped!();
                return FlatFastloopExit::EndOfBlock(out_pos);
            }
            let subtable_start = (entry >> 16) as usize;
            let subtable_bits = ((entry >> 8) & 0x3F) as u64;
            let sub_idx = (bitbuf & ((1u64 << subtable_bits) - 1)) as usize;
            entry = unsafe { (*litlen_ptr.add(subtable_start + sub_idx)).raw() };
            let saved_sub = consume!(entry);
            if (entry as i32) < 0 {
                let lit = ((entry >> 16) & 0xFF) as u8;
                refill_branchless_fast!();
                entry = lookup!();
                unsafe {
                    *out_ptr.add(out_pos) = lit;
                }
                out_pos += 1;
                continue;
            }
            if (entry & 0x2000) != 0 {
                writeback_stopped!();
                return FlatFastloopExit::EndOfBlock(out_pos);
            }
            let length = (entry >> 16)
                + (extract_bits(saved_sub, (entry as u8) as u32) >> ((entry >> 8) as u8)) as u32;
            refill_branchless_fast!();
            let mut dist_entry = dist.lookup(bitbuf);
            if dist_entry.is_subtable_ptr() {
                bitbuf >>= DistTable::TABLE_BITS;
                bitsleft = bitsleft.wrapping_sub(DistTable::TABLE_BITS as u32);
                dist_entry = dist.lookup_subtable_direct(dist_entry, bitbuf);
            }
            let dist_extra_saved = bitbuf;
            let dist_raw = dist_entry.raw();
            bitbuf >>= dist_raw as u8;
            bitsleft = bitsleft.wrapping_sub(dist_raw);
            let distance = (dist_raw >> 16)
                + (extract_bits(dist_extra_saved, (dist_raw as u8) as u32)
                    >> ((dist_raw >> 8) as u8)) as u32;
            if distance == 0 || distance as usize > out_pos {
                writeback_stopped!();
                return FlatFastloopExit::InvalidDistance(out_pos);
            }
            refill_branchless_fast!();
            entry = lookup!();
            out_pos = copy_match_fast(output, out_pos, distance, length);
            continue;
        }

        // LENGTH CODE
        let mut dist_entry = dist.lookup(bitbuf);
        let length = (entry >> 16)
            + (extract_bits(saved_bitbuf, (entry as u8) as u32) >> ((entry >> 8) as u8)) as u32;
        if (bitsleft as u8) < 32 {
            refill_branchless_fast!();
        }
        if dist_entry.is_subtable_ptr() {
            bitbuf >>= DistTable::TABLE_BITS;
            bitsleft = bitsleft.wrapping_sub(DistTable::TABLE_BITS as u32);
            dist_entry = dist.lookup_subtable_direct(dist_entry, bitbuf);
        }
        let dist_extra_saved = bitbuf;
        let dist_raw = dist_entry.raw();
        bitbuf >>= dist_raw as u8;
        bitsleft = bitsleft.wrapping_sub(dist_raw);
        let distance = (dist_raw >> 16)
            + (extract_bits(dist_extra_saved, (dist_raw as u8) as u32) >> ((dist_raw >> 8) as u8))
                as u32;
        if distance == 0 || distance as usize > out_pos {
            writeback_stopped!();
            return FlatFastloopExit::InvalidDistance(out_pos);
        }
        refill_branchless_fast!();
        entry = lookup!();
        out_pos = copy_match_fast(output, out_pos, distance, length);
    }

    // Budget/input-margin exit at a clean symbol boundary: the preloaded `entry`
    // was NOT consumed, so (bitbuf,bitsleft,pos) describe the next-to-decode
    // position. Write back; the caller re-reads a canonical Bits and resumes.
    writeback_stopped!();
    FlatFastloopExit::Stopped(out_pos)
}

/// ROUTE-B (aarch64): FAITHFUL PORT of libdeflate 1.25's SOFTWARE-PIPELINED
/// fastloop ORGANIZATION (`libdeflate-sys-1.25.2/libdeflate/lib/decompress_template.h`
/// fastloop, lines 344-671) into the engine-A bounded contiguous fastloop.
///
/// Byte-for-byte the same OUTPUT as [`decode_huffman_fastloop_bounded`] and the
/// SAME [`FlatFastloopExit`] resumable contract; the ONLY differences are the
/// loop *organization* that is the one remaining structural divergence vs
/// libdeflate:
///   1. **No top-of-loop refill gate.** The baseline opens each iteration with
///      `if bitsleft < REFILL_THRESHOLD { refill }`; libdeflate instead WEAVES the
///      refills into the symbol chain (template lines 413/431/572). Every body path
///      here still hits ≥1 refill, so the gate is removable.
///   2. **Software-pipelined literal chain (template lines 366-435).** Instead of
///      the baseline's pack-≤8-literals-into-one-u64 (which DEFERS stores), this
///      issues the NEXT litlen table load EARLY (`entry = lookup!()`) and stores the
///      *current* literal as a single byte immediately AFTER, so the load-use
///      latency of the table read is hidden behind the store. Capped at 2 extra
///      fast literals + a 3rd "in lieu of primary" (exactly libdeflate's bound for
///      LITLEN_TABLEBITS=11 on a 64-bit bitbuffer: 3*11=33 ≤ CONSUMABLE_NBITS=56).
///
/// KEPT from gz (superior to libdeflate's scalar word-copy, do NOT regress):
/// `copy_match_fast` (NEON-128 + prefetch), `*mut`/`get_unchecked` raw stores (no
/// bounds checks), the branchless u64 refill. The match/offset decode is already
/// libdeflate-faithful in the baseline (preload next litlen + refill before the
/// copy) and is carried over unchanged.
///
/// Selected at the call site by `pipelined_kernel_enabled()`; the production
/// default remains the baseline.
///
/// # Safety contract
/// Identical to [`decode_huffman_fastloop_bounded`].
pub(crate) fn decode_huffman_fastloop_bounded_pipelined(
    bits: &mut Bits,
    output: &mut [u8],
    mut out_pos: usize,
    out_fastloop_end: usize,
    litlen: &LitLenTable,
    dist: &DistTable,
) -> FlatFastloopExit {
    const FASTLOOP_MARGIN: usize = 320;
    const LITLEN_TABLEMASK: u64 = (1u64 << LitLenTable::TABLE_BITS) - 1;

    let out_ptr = output.as_mut_ptr();
    let litlen_ptr = litlen.entries_ptr();

    let mut bitbuf = bits.bitbuf;
    let mut bitsleft = bits.bitsleft;
    let mut in_pos = bits.pos;
    let in_data = bits.data;
    let in_ptr = in_data.as_ptr();
    let in_fastloop_end = in_data.len().saturating_sub(32);

    macro_rules! refill_branchless_fast {
        () => {
            unsafe {
                let bits_u8 = bitsleft as u8;
                let word = (in_ptr.add(in_pos) as *const u64).read_unaligned();
                let word = u64::from_le(word);
                bitbuf |= word << bits_u8;
                in_pos += (7 - ((bits_u8 >> 3) & 7)) as usize;
                bitsleft = (bits_u8 as u32) | 56;
            }
        };
    }
    macro_rules! lookup {
        () => {
            unsafe { (*litlen_ptr.add((bitbuf & LITLEN_TABLEMASK) as usize)).raw() }
        };
    }
    macro_rules! consume {
        ($entry:expr) => {{
            let saved = bitbuf;
            bitbuf >>= $entry as u8;
            bitsleft = bitsleft.wrapping_sub($entry);
            saved
        }};
    }
    macro_rules! writeback_stopped {
        () => {{
            bits.bitbuf = bitbuf;
            bits.bitsleft = bitsleft & 0xFF;
            bits.pos = in_pos;
        }};
    }
    macro_rules! store_lit {
        ($lit:expr) => {{
            unsafe {
                *out_ptr.add(out_pos) = $lit;
            }
            out_pos += 1;
        }};
    }

    // PRELOAD first entry BEFORE loop (libdeflate template line 346-347).
    if in_pos + 8 > in_data.len() {
        return FlatFastloopExit::Stopped(out_pos);
    }
    refill_branchless_fast!();
    let mut entry = lookup!();

    while in_pos < in_fastloop_end && out_pos + FASTLOOP_MARGIN <= out_fastloop_end {
        // Consume the (preloaded, unconsumed) primary entry; save pre-consume
        // bitbuf for length/offset extra-bit extraction (template line 358-360).
        let mut saved_bitbuf = consume!(entry);

        // ── LITERAL: software-pipelined chain (template lines 366-435) ──
        if (entry as i32) < 0 {
            // 1st extra fast literal: store primary AFTER issuing next load.
            let lit = (entry >> 16) as u8;
            entry = lookup!();
            saved_bitbuf = consume!(entry);
            store_lit!(lit);
            if (entry as i32) < 0 {
                // 2nd extra fast literal.
                let lit = (entry >> 16) as u8;
                entry = lookup!();
                saved_bitbuf = consume!(entry);
                store_lit!(lit);
                if (entry as i32) < 0 {
                    // 3rd literal in lieu of primary: load next (unconsumed),
                    // refill, store, and loop (template lines 411-415).
                    let lit = (entry >> 16) as u8;
                    entry = lookup!();
                    refill_branchless_fast!();
                    store_lit!(lit);
                    continue;
                }
            }
            // Fell through: `entry` is the first NON-literal symbol, already
            // consumed, `saved_bitbuf` = its pre-consume bitbuf. Drop into the
            // exceptional / length-match handling below.
        }

        // ── EXCEPTIONAL: subtable pointer, end-of-block, or invalid symbol (template 442-483) ──
        if (entry & 0x8000) != 0 {
            if (entry & 0x2000) != 0 {
                writeback_stopped!();
                return FlatFastloopExit::EndOfBlock(out_pos);
            }
            if (entry & 0x4000) == 0 {
                writeback_stopped!();
                return FlatFastloopExit::InvalidDistance(out_pos);
            }
            let subtable_start = (entry >> 16) as usize;
            let subtable_bits = ((entry >> 8) & 0x3F) as u64;
            let sub_idx = (bitbuf & ((1u64 << subtable_bits) - 1)) as usize;
            entry = unsafe { (*litlen_ptr.add(subtable_start + sub_idx)).raw() };
            let saved_sub = consume!(entry);
            if (entry as i32) < 0 {
                // Subtable literal (template 472-478): refill, preload, store.
                let lit = ((entry >> 16) & 0xFF) as u8;
                refill_branchless_fast!();
                entry = lookup!();
                store_lit!(lit);
                continue;
            }
            if (entry & 0x2000) != 0 {
                writeback_stopped!();
                return FlatFastloopExit::EndOfBlock(out_pos);
            }
            if (entry & 0x8000) != 0 {
                writeback_stopped!();
                return FlatFastloopExit::InvalidDistance(out_pos);
            }
            // Subtable length.
            let length = (entry >> 16)
                + (extract_bits(saved_sub, (entry as u8) as u32) >> ((entry >> 8) as u8)) as u32;
            refill_branchless_fast!();
            let mut dist_entry = dist.lookup(bitbuf);
            if dist_entry.is_subtable_ptr() {
                bitbuf >>= DistTable::TABLE_BITS;
                bitsleft = bitsleft.wrapping_sub(DistTable::TABLE_BITS as u32);
                dist_entry = dist.lookup_subtable_direct(dist_entry, bitbuf);
            }
            let dist_extra_saved = bitbuf;
            let dist_raw = dist_entry.raw();
            bitbuf >>= dist_raw as u8;
            bitsleft = bitsleft.wrapping_sub(dist_raw);
            let distance = (dist_raw >> 16)
                + (extract_bits(dist_extra_saved, (dist_raw as u8) as u32)
                    >> ((dist_raw >> 8) as u8)) as u32;
            if distance == 0 || distance as usize > out_pos {
                writeback_stopped!();
                return FlatFastloopExit::InvalidDistance(out_pos);
            }
            refill_branchless_fast!();
            entry = lookup!();
            out_pos = copy_match_fast(output, out_pos, distance, length);
            continue;
        }

        // ── LENGTH CODE (no subtable) + match (template 485-572) ──
        let mut dist_entry = dist.lookup(bitbuf);
        let length = (entry >> 16)
            + (extract_bits(saved_bitbuf, (entry as u8) as u32) >> ((entry >> 8) as u8)) as u32;
        // Refill threshold = LITLEN_TABLEBITS + OFFSET_MAXFASTBITS
        // (DistTable::TABLE_BITS + 13 extra bits), so that after the worst-case
        // main-table offset consume bitsleft >= LITLEN_TABLEBITS at the
        // load-before-refill preload below. aarch64: 11 + 8 + 13 = 32, the
        // historical constant (identical code). x86_64 (12-bit litlen / 9-bit
        // dist tables): 34. With the old `< 32` on x86, bitsleft could reach
        // 32 - 22 = 10; if the last refill had left bitsleft == 63 the buffer
        // then held only 11 valid bits, and the 12-bit preload index read a
        // shifted-in zero for bit 11 — a wrong litlen entry on a VALID stream.
        // (The debug_assert below fired at bitsleft=11 on x86 audit streams;
        // 11 is still exact because >= 1 valid bit always sits above bitsleft
        // after a branchless refill, 10 is the corrupting case.)
        const PRELOAD_REFILL_THRESHOLD: u8 = LitLenTable::TABLE_BITS + DistTable::TABLE_BITS + 13;
        if (bitsleft as u8) < PRELOAD_REFILL_THRESHOLD {
            refill_branchless_fast!();
        }
        if dist_entry.is_subtable_ptr() {
            bitbuf >>= DistTable::TABLE_BITS;
            bitsleft = bitsleft.wrapping_sub(DistTable::TABLE_BITS as u32);
            // INVARIANT GUARD for the load-before-refill preload below.
            // After the primary `<32` refill (line above), the FAST offset path
            // leaves bitsleft >= 32 - OFFSET_MAXFASTBITS(21) = 11, so the next
            // litlen preload can read the CURRENT (pre-refill) bitbuf: the refill
            // only ORs bits ABOVE position `bitsleft`, so the low LITLEN_TABLEBITS
            // (11) — the preload index — are preserved iff bitsleft >= 11.
            // The SUBTABLE offset path consumes TABLE_BITS(8) here + up to ~21
            // more, which can drop bitsleft below 11. Refill now so that after the
            // subtable-offset consume bitsleft still >= 11 and the pre-refill
            // preload stays byte-identical. Rare path; refill is a hint-free
            // in-margin read (see FASTLOOP read-margin, in_fastloop_end = len-32).
            if (bitsleft as u8) < 32 {
                refill_branchless_fast!();
            }
            dist_entry = dist.lookup_subtable_direct(dist_entry, bitbuf);
        }
        let dist_extra_saved = bitbuf;
        let dist_raw = dist_entry.raw();
        bitbuf >>= dist_raw as u8;
        bitsleft = bitsleft.wrapping_sub(dist_raw);
        let distance = (dist_raw >> 16)
            + (extract_bits(dist_extra_saved, (dist_raw as u8) as u32) >> ((dist_raw >> 8) as u8))
                as u32;
        if distance == 0 || distance as usize > out_pos {
            writeback_stopped!();
            return FlatFastloopExit::InvalidDistance(out_pos);
        }
        // Preload next litlen entry, THEN refill — mirrors libdeflate template
        // lines 571-572 (load at 571 BEFORE refill at 572). The preload reads the
        // CURRENT (pre-refill) bitbuf, so its address does NOT depend on the
        // refill's word-load+shift+or; the M1 out-of-order core can issue this
        // dependent table load in parallel with the refill instead of serializing
        // the ~3-4cyc load latency behind it. Byte-identical: bitsleft >= 11 is
        // guaranteed at this point (fast path via the `<32` guard; subtable path
        // via the guard added above), so the low LITLEN_TABLEBITS index bits are
        // unchanged by the refill. The refill then tops bitbuf up for next iter.
        //
        // Byte-identical guard: the reorder is byte-identical ONLY when
        // bitsleft >= LitLenTable::TABLE_BITS at THIS preload. Assert it loudly so
        // future cfg/code drift (e.g. a wider TABLE_BITS, or a change to the `<32`
        // guard or the subtable-offset guard refill above) TRIPS in debug/test
        // instead of silently corrupting output. Uses the type-level TABLE_BITS
        // constant, not a hardcoded 11, so a cfg flip to 12 tightens the guard.
        debug_assert!(
            (bitsleft as u8) >= LitLenTable::TABLE_BITS,
            "load-before-refill preload invariant violated: bitsleft={} < LITLEN_TABLEBITS={}",
            bitsleft as u8,
            LitLenTable::TABLE_BITS,
        );
        entry = lookup!();
        refill_branchless_fast!();
        out_pos = copy_match_fast(output, out_pos, distance, length);
    }

    writeback_stopped!();
    FlatFastloopExit::Stopped(out_pos)
}

fn decode_huffman_cf(
    bits: &mut Bits,
    output: &mut [u8],
    mut out_pos: usize,
    litlen: &LitLenTable,
    dist: &DistTable,
) -> Result<usize> {
    // CRITICAL: Must be >= max_match(258) + copy_match_fast overwrite(40) + safety
    const FASTLOOP_MARGIN: usize = 320;

    // PRELOAD first entry BEFORE loop
    bits.refill();
    let mut entry = litlen.lookup(bits.peek());

    // FASTLOOP
    while out_pos + FASTLOOP_MARGIN <= output.len() {
        // Step 1: SAVE bitbuf BEFORE consume (for extra bits extraction)
        let saved_bitbuf = bits.peek();

        // Step 2: CONSUME unconditionally
        bits.consume_entry(entry.raw());

        // Step 3: Check if LITERAL (bit 31 set = negative as i32)
        if (entry.raw() as i32) < 0 {
            // LITERAL PATH - Unrolled with bit-availability guards so we never
            // underflow `bitbuf` across consecutive 11/12-bit literal lookups.
            let out_ptr = output.as_mut_ptr();

            // Literal 1
            let lit1 = entry.literal_value();
            unsafe {
                *out_ptr.add(out_pos) = lit1;
            }
            out_pos += 1;

            let avail = bits.bitsleft as u8;
            if !(24..=64).contains(&avail) {
                bits.refill();
            }
            entry = litlen.lookup(bits.peek());

            // Literal 2
            if (entry.raw() as i32) < 0 {
                bits.consume_entry(entry.raw());
                let lit2 = entry.literal_value();
                unsafe {
                    *out_ptr.add(out_pos) = lit2;
                }
                out_pos += 1;

                let avail = bits.bitsleft as u8;
                if !(24..=64).contains(&avail) {
                    bits.refill();
                }
                entry = litlen.lookup(bits.peek());

                // Literal 3
                if (entry.raw() as i32) < 0 {
                    bits.consume_entry(entry.raw());
                    let lit3 = entry.literal_value();
                    unsafe {
                        *out_ptr.add(out_pos) = lit3;
                    }
                    out_pos += 1;

                    let avail = bits.bitsleft as u8;
                    if !(24..=64).contains(&avail) {
                        bits.refill();
                    }
                    entry = litlen.lookup(bits.peek());

                    // Literal 4
                    if (entry.raw() as i32) < 0 {
                        bits.consume_entry(entry.raw());
                        let lit4 = entry.literal_value();
                        unsafe {
                            *out_ptr.add(out_pos) = lit4;
                        }
                        out_pos += 1;

                        let avail = bits.bitsleft as u8;
                        if !(24..=64).contains(&avail) {
                            bits.refill();
                        }
                        entry = litlen.lookup(bits.peek());

                        // Literal 5
                        if (entry.raw() as i32) < 0 {
                            bits.consume_entry(entry.raw());
                            let lit5 = entry.literal_value();
                            bits.refill();
                            entry = litlen.lookup(bits.peek());
                            unsafe {
                                *out_ptr.add(out_pos) = lit5;
                            }
                            out_pos += 1;
                            continue;
                        }
                    }
                    let avail = bits.bitsleft as u8;
                    if !(32..=64).contains(&avail) {
                        bits.refill();
                    }
                    continue;
                }
                let avail = bits.bitsleft as u8;
                if !(32..=64).contains(&avail) {
                    bits.refill();
                }
                continue;
            }
            let avail = bits.bitsleft as u8;
            if !(32..=64).contains(&avail) {
                bits.refill();
            }
            continue;
        }

        // Step 4: Check for EXCEPTIONAL (subtable, EOB, or invalid symbol)
        if entry.is_exceptional() {
            if entry.is_end_of_block() {
                return Ok(out_pos);
            }
            if !entry.is_subtable_ptr() {
                return Err(Error::new(ErrorKind::InvalidData, "Invalid Huffman symbol"));
            }

            // Subtable needed - resolve it
            // lookup_subtable expects the ORIGINAL saved_bitbuf and shifts internally
            entry = litlen.lookup_subtable(entry, saved_bitbuf);

            // Now we need to consume the subtable entry bits
            // saved_sub should be CURRENT bitbuf (after main table was consumed, for extra bits)
            let saved_sub = bits.peek();
            bits.consume_entry(entry.raw());

            // Check subtable result
            if (entry.raw() as i32) < 0 {
                // Literal from subtable
                let lit = entry.literal_value();
                bits.refill();
                entry = litlen.lookup(bits.peek());
                unsafe {
                    *output.as_mut_ptr().add(out_pos) = lit;
                }
                out_pos += 1;
                continue; // NEVER fall through
            }
            if entry.is_end_of_block() {
                return Ok(out_pos);
            }
            if entry.is_exceptional() {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    "Invalid Huffman symbol in subtable",
                ));
            }

            // Length from subtable - decode it here, don't fall through
            let length = entry.decode_length(saved_sub);

            bits.refill();
            let dist_saved = bits.peek();
            let mut dist_entry = dist.lookup(dist_saved);

            let is_subtable = dist_entry.is_subtable_ptr();
            if is_subtable {
                // lookup_subtable handles the main_bits shift internally
                // We need to consume main bits AFTER the lookup
                bits.consume(DistTable::TABLE_BITS as u32);
                dist_entry = dist.lookup_subtable(dist_entry, dist_saved);
            }

            // Now capture saved_bitbuf for extra bits extraction
            let dist_extra_saved = bits.peek();
            bits.consume_entry(dist_entry.raw());
            let distance = dist_entry.decode_distance(dist_extra_saved);

            if distance == 0 || distance as usize > out_pos {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    format!(
                        "Invalid distance {} at pos {} from subtable",
                        distance, out_pos
                    ),
                ));
            }

            // PRELOAD next entry BEFORE copy
            bits.refill();
            entry = litlen.lookup(bits.peek());

            // FAST copy in fastloop - we have FASTLOOP_MARGIN bytes of buffer margin
            out_pos = copy_match_fast(output, out_pos, distance, length);
            continue; // NEVER fall through
        }

        // Step 5: LENGTH CODE - decode from saved_bitbuf
        let length = entry.decode_length(saved_bitbuf);

        // Step 6: DISTANCE
        bits.refill();
        let dist_saved = bits.peek();
        let mut dist_entry = dist.lookup(dist_saved);

        if dist_entry.is_subtable_ptr() {
            // lookup_subtable handles the main_bits shift internally
            bits.consume(DistTable::TABLE_BITS as u32);
            dist_entry = dist.lookup_subtable(dist_entry, dist_saved);
        }

        // Capture saved_bitbuf for extra bits extraction
        let dist_extra_saved = bits.peek();
        bits.consume_entry(dist_entry.raw());
        let distance = dist_entry.decode_distance(dist_extra_saved);

        if distance == 0 || distance as usize > out_pos {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("Invalid distance {} at pos {}", distance, out_pos),
            ));
        }

        // PRELOAD next entry BEFORE copy (libdeflate optimization)
        // This hides memory latency by overlapping lookup with copy
        bits.refill();
        entry = litlen.lookup(bits.peek());

        // FAST copy in fastloop - we have FASTLOOP_MARGIN bytes of buffer margin
        out_pos = copy_match_fast(output, out_pos, distance, length);
    }

    // GENERIC LOOP (near end of output)
    // This loop handles bytes near the end where we can't afford copy overwrites
    // KEY: Always refill at start of each iteration (like libdeflate's generic_loop)
    loop {
        // Always refill - handles end-of-input gracefully
        bits.refill();

        let mut saved_bitbuf = bits.peek();
        entry = litlen.lookup(saved_bitbuf);

        if entry.is_subtable_ptr() {
            // Consume main table bits FIRST
            bits.consume(LitLenTable::TABLE_BITS as u32);
            entry = litlen.lookup_subtable(entry, saved_bitbuf);
            // Capture saved_bitbuf AFTER main bits for extra bits extraction
            saved_bitbuf = bits.peek();
            bits.consume_entry(entry.raw()); // subtable entry bits only
        } else {
            bits.consume_entry(entry.raw()); // main entry bits
        }

        if (entry.raw() as i32) < 0 {
            // Literal
            if out_pos >= output.len() {
                return Err(Error::new(
                    ErrorKind::WriteZero,
                    format!(
                        "Generic literal overflow: out_pos={} output.len={}",
                        out_pos,
                        output.len()
                    ),
                ));
            }
            output[out_pos] = entry.literal_value();
            out_pos += 1;
            continue;
        }

        if entry.is_end_of_block() {
            return Ok(out_pos);
        }

        // Length code - decode from saved_bitbuf
        let length = entry.decode_length(saved_bitbuf);

        bits.refill();
        let dist_saved = bits.peek();
        let mut dist_entry = dist.lookup(dist_saved);
        if dist_entry.is_subtable_ptr() {
            bits.consume(DistTable::TABLE_BITS as u32);
            dist_entry = dist.lookup_subtable(dist_entry, dist_saved);
        }
        let dist_extra_saved = bits.peek();
        bits.consume_entry(dist_entry.raw());
        let distance = dist_entry.decode_distance(dist_extra_saved);

        if distance == 0 || distance as usize > out_pos {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("Invalid distance {} at pos {}", distance, out_pos),
            ));
        }

        if out_pos + length as usize > output.len() {
            return Err(Error::new(
                ErrorKind::WriteZero,
                format!(
                    "Generic match overflow: out_pos={} length={} output.len={}",
                    out_pos,
                    length,
                    output.len()
                ),
            ));
        }

        // SAFE copy in generic loop - no buffer margin here
        out_pos = copy_match_safe(output, out_pos, distance, length);
    }
}

// =============================================================================
// Block Handling
// =============================================================================

fn decode_stored(bits: &mut Bits, output: &mut [u8], mut out_pos: usize) -> Result<usize> {
    bits.align_to_byte();

    if bits.available() < 32 {
        bits.refill();
    }
    if bits.available() < 32 {
        return Err(Error::new(
            ErrorKind::UnexpectedEof,
            "Truncated stored block header",
        ));
    }

    let len = bits.read_u16();
    let nlen = bits.read_u16();

    if len != !nlen {
        if std::env::var_os("GZIPPY_DEBUG").is_some() {
            eprintln!(
                "Invalid stored block: len={:#x}, nlen={:#x}, !nlen={:#x}, pos={}, out_pos={}, bit_pos={}",
                len, nlen, !nlen, bits.pos, out_pos, bits.bit_position()
            );
        }
        return Err(Error::new(ErrorKind::InvalidData, "Invalid stored block"));
    }

    let len = len as usize;
    if len == 0 {
        return Ok(out_pos);
    }

    if out_pos + len > output.len() {
        return Err(Error::new(ErrorKind::WriteZero, "Output full"));
    }

    // Calculate true position: pos is where we've loaded from, but we may have buffered bytes
    // After align + reading 32 bits, remaining bits should be extracted from buffer
    let _bytes_in_buffer = bits.available() as usize / 8;

    // First, drain any bytes still in the bit buffer
    let mut remaining = len;
    while remaining > 0 && bits.available() >= 8 {
        output[out_pos] = (bits.bitbuf & 0xFF) as u8;
        bits.consume(8);
        out_pos += 1;
        remaining -= 1;
    }

    // Copy the rest directly from input
    if remaining > 0 {
        if bits.pos + remaining > bits.data.len() {
            return Err(Error::new(
                ErrorKind::UnexpectedEof,
                "Truncated stored block",
            ));
        }

        output[out_pos..out_pos + remaining]
            .copy_from_slice(&bits.data[bits.pos..bits.pos + remaining]);
        bits.pos += remaining;
        out_pos += remaining;

        // Moving `pos` past bytes that never went through the bit buffer
        // invalidates the refill invariant, so the buffer must be reset — but
        // ONLY here. The drain loop above ran until `available() < 8`, and the
        // payload is byte-aligned, so reaching this branch means `available()`
        // is exactly 0 and nothing valid is discarded.
        //
        // ⚠ THE RESET USED TO BE UNCONDITIONAL, AND THAT WAS A DESYNC BUG.
        // `bitbuf` holds bits loaded from bytes BEFORE `bits.pos` (see
        // `Bits::refill`: it ORs an 8-byte word in and advances `pos`). When a
        // stored payload ends while whole bytes are still buffered — the drain
        // loop exits on `remaining == 0`, not on an empty buffer — zeroing
        // `bitbuf`/`bitsleft` without rewinding `pos` throws those bytes away
        // and the next block starts `available()/8` bytes too far into the
        // stream. `marker_inflate::read_stored_bytes_aligned` (the parallel-SM
        // sibling, which cites these lines) already scoped its reset this way;
        // this site did not.
        //
        // RECEIPT: our own `-1` output for
        // `movie.mp4` and `tool.bin` — the only 2 of 115 corpus streams that
        // contain BTYPE=00 blocks — failed `decompress_raw_bytes` with
        // "Invalid repeat" / "Invalid distance" while `gzip -dc`,
        // `libdeflate-gzip -dc` and `gzippy -dc` all decoded them byte-exactly.
        // The trigger is our stored grid: a 65,536-byte stored block emits
        // sub-blocks of 65,535 + 1, and the 1-byte sub-block leaves several
        // bytes buffered. This silently blinded `examples/blockcensus` to every
        // stored block we emit.
        bits.bitbuf = 0;
        bits.bitsleft = 0;
    }

    Ok(out_pos)
}

/// Get or build the specialized decoder for fixed Huffman (cached)
fn get_fixed_specialized_decoder(
) -> &'static crate::decompress::inflate::specialized_decode::SpecializedDecoder {
    use std::sync::OnceLock;
    static DECODER: OnceLock<crate::decompress::inflate::specialized_decode::SpecializedDecoder> =
        OnceLock::new();
    DECODER.get_or_init(|| {
        // Fixed Huffman code lengths per RFC 1951
        let mut litlen_lens = vec![0u8; 288];
        litlen_lens[0..144].fill(8);
        litlen_lens[144..256].fill(9);
        litlen_lens[256..280].fill(7);
        litlen_lens[280..288].fill(8);

        let mut dist_lens = vec![0u8; 32];
        dist_lens.fill(5);

        crate::decompress::inflate::specialized_decode::SpecializedDecoder::build(
            &litlen_lens,
            &dist_lens,
        )
        .expect("Fixed Huffman should always build")
    })
}

fn decode_fixed(bits: &mut Bits, output: &mut [u8], out_pos: usize) -> Result<usize> {
    // Use the same fast path as dynamic Huffman for maximum speed.
    let (litlen, dist) = crate::decompress::inflate::libdeflate_decode::get_fixed_tables();
    decode_huffman_libdeflate_style(bits, output, out_pos, litlen, dist)
}

/// Parse a dynamic-Huffman block header (called AFTER the 3-bit block header
/// `BFINAL|BTYPE` has been consumed) and return `(litlen_lengths,
/// dist_lengths)`, leaving `bits` positioned at the block BODY.
///
/// This is the single source of truth for the dynamic-header parse:
/// `decode_dynamic` calls it.
pub fn parse_dynamic_header(bits: &mut Bits) -> Result<(Vec<u8>, Vec<u8>)> {
    // Read dynamic Huffman table header
    if bits.available() < 14 {
        bits.refill();
    }

    let hlit = (bits.peek() & 0x1F) as usize + 257;
    bits.consume(5);
    let hdist = (bits.peek() & 0x1F) as usize + 1;
    bits.consume(5);
    let hclen = (bits.peek() & 0xF) as usize + 4;
    bits.consume(4);
    // RFC 1951 §3.2.7 / zlib `inflate.c` "too many length or distance
    // symbols" / gzip(1) `inflate.c` `if (nl > 286 || nd > 30)`. Litlen 286-287
    // and distance 30-31 are reserved; accepting HLIT up to 288 let a code
    // assign symbol 286, whose table entry is a 0-bit length-0 match, and the
    // body loop spun forever on it.
    if hlit > 286 || hdist > 30 {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "Dynamic header: too many length or distance symbols",
        ));
    }

    // Read code length code lengths
    const CODE_LENGTH_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut code_length_lengths = [0u8; 19];
    for i in 0..hclen {
        if bits.available() < 3 {
            bits.refill();
        }
        code_length_lengths[CODE_LENGTH_ORDER[i]] = (bits.peek() & 0x7) as u8;
        bits.consume(3);
    }

    // Build code length table
    let cl_table = build_code_length_table(&code_length_lengths)?;

    // Read literal/length and distance code lengths
    let mut all_lengths = vec![0u8; hlit + hdist];
    let mut i = 0;
    while i < hlit + hdist {
        // Need up to 7 bits for codeword + 7 for repeat = 14 max
        if bits.available() < 15 {
            bits.refill();
        }

        let entry = cl_table[(bits.peek() & 0x7F) as usize];
        let symbol = (entry >> 8) as u8;
        let len = (entry & 0xFF) as u8;
        if len == 0 {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "Dynamic header: undefined code-length code",
            ));
        }
        bits.consume(len as u32);

        match symbol {
            0..=15 => {
                all_lengths[i] = symbol;
                i += 1;
            }
            16 => {
                if i == 0 {
                    return Err(Error::new(ErrorKind::InvalidData, "Invalid repeat"));
                }
                let repeat = 3 + (bits.peek() & 0x3) as usize;
                bits.consume(2);
                if i + repeat > hlit + hdist {
                    return Err(Error::new(
                        ErrorKind::InvalidData,
                        "Dynamic header: repeat extends past HLIT + HDIST",
                    ));
                }
                let val = all_lengths[i - 1];
                for _ in 0..repeat {
                    all_lengths[i] = val;
                    i += 1;
                }
            }
            17 => {
                let repeat = 3 + (bits.peek() & 0x7) as usize;
                bits.consume(3);
                if i + repeat > hlit + hdist {
                    return Err(Error::new(
                        ErrorKind::InvalidData,
                        "Dynamic header: zero-repeat extends past HLIT + HDIST",
                    ));
                }
                for _ in 0..repeat {
                    all_lengths[i] = 0;
                    i += 1;
                }
            }
            18 => {
                let repeat = 11 + (bits.peek() & 0x7F) as usize;
                bits.consume(7);
                if i + repeat > hlit + hdist {
                    return Err(Error::new(
                        ErrorKind::InvalidData,
                        "Dynamic header: long zero-repeat extends past HLIT + HDIST",
                    ));
                }
                for _ in 0..repeat {
                    all_lengths[i] = 0;
                    i += 1;
                }
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    "Invalid code length symbol",
                ))
            }
        }
    }

    // zlib "invalid code -- missing end-of-block": without an EOB codeword
    // the block can never terminate.
    if all_lengths[256] == 0 {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "Dynamic header: missing end-of-block code",
        ));
    }

    let litlen_lengths = all_lengths[..hlit].to_vec();
    let dist_lengths = all_lengths[hlit..].to_vec();
    Ok((litlen_lengths, dist_lengths))
}

fn decode_dynamic(bits: &mut Bits, output: &mut [u8], out_pos: usize) -> Result<usize> {
    let (litlen_lengths, dist_lengths) = parse_dynamic_header(bits)?;

    // Compute fingerprint for table caching
    let fingerprint = crate::decompress::inflate::jit_decode::TableFingerprint::combined(
        &litlen_lengths,
        &dist_lengths,
    );

    // Use libdeflate-style decoder for all dynamic blocks.
    SPEC_STATS.with(|s| s.borrow_mut().1 += 1);
    decode_dynamic_fallback(
        bits,
        output,
        out_pos,
        &litlen_lengths,
        &dist_lengths,
        fingerprint,
    )
}

/// Fallback to generic table-based decoder
fn decode_dynamic_fallback(
    bits: &mut Bits,
    output: &mut [u8],
    out_pos: usize,
    litlen_lengths: &[u8],
    dist_lengths: &[u8],
    fingerprint: TableFingerprint,
) -> Result<usize> {
    // Try to get cached tables (verifying exact lengths to rule out 64-bit
    // hash collisions and bounding cache size against OOM DoS).
    #[cfg(feature = "profile")]
    let ((litlen_table, dist_table), build_time) = {
        use std::time::Instant;
        TABLE_CACHE.with(|cache| -> Result<((LitLenTable, DistTable), u64)> {
            let mut cache = cache.borrow_mut();
            if let Some((cached_ll, cached_d, litlen, dist)) = cache.get(&fingerprint) {
                if cached_ll.as_slice() == litlen_lengths && cached_d.as_slice() == dist_lengths {
                    CACHE_STATS.with(|s| s.borrow_mut().0 += 1); // hit
                    return Ok(((litlen.clone(), dist.clone()), 0u64));
                }
            }

            CACHE_STATS.with(|s| s.borrow_mut().1 += 1); // miss

            let start = Instant::now();
            let litlen = LitLenTable::build(litlen_lengths).ok_or_else(|| {
                Error::new(ErrorKind::InvalidData, "Invalid litlen Huffman table")
            })?;
            let dist = DistTable::build(dist_lengths)
                .ok_or_else(|| Error::new(ErrorKind::InvalidData, "Invalid dist Huffman table"))?;
            let build_nanos = start.elapsed().as_nanos() as u64;

            if cache.len() >= MAX_TABLE_CACHE_ENTRIES {
                cache.clear();
            }
            cache.insert(
                fingerprint,
                (
                    litlen_lengths.to_vec(),
                    dist_lengths.to_vec(),
                    litlen.clone(),
                    dist.clone(),
                ),
            );
            Ok(((litlen, dist), build_nanos))
        })?
    };

    #[cfg(not(feature = "profile"))]
    let (litlen_table, dist_table) = {
        #[cfg(feature = "debug_decode")]
        {
            let litlen = LitLenTable::build(litlen_lengths).ok_or_else(|| {
                Error::new(ErrorKind::InvalidData, "Invalid litlen Huffman table")
            })?;
            let dist = DistTable::build(dist_lengths)
                .ok_or_else(|| Error::new(ErrorKind::InvalidData, "Invalid dist Huffman table"))?;
            (litlen, dist)
        }
        #[cfg(not(feature = "debug_decode"))]
        TABLE_CACHE.with(|cache| -> Result<(LitLenTable, DistTable)> {
            let mut cache = cache.borrow_mut();
            if let Some((cached_ll, cached_d, litlen, dist)) = cache.get(&fingerprint) {
                if cached_ll.as_slice() == litlen_lengths && cached_d.as_slice() == dist_lengths {
                    CACHE_STATS.with(|s| s.borrow_mut().0 += 1); // hit
                    return Ok((litlen.clone(), dist.clone()));
                }
            }

            CACHE_STATS.with(|s| s.borrow_mut().1 += 1); // miss

            let litlen = LitLenTable::build(litlen_lengths).ok_or_else(|| {
                Error::new(ErrorKind::InvalidData, "Invalid litlen Huffman table")
            })?;
            let dist = DistTable::build(dist_lengths)
                .ok_or_else(|| Error::new(ErrorKind::InvalidData, "Invalid dist Huffman table"))?;

            if cache.len() >= MAX_TABLE_CACHE_ENTRIES {
                cache.clear();
            }
            cache.insert(
                fingerprint,
                (
                    litlen_lengths.to_vec(),
                    dist_lengths.to_vec(),
                    litlen.clone(),
                    dist.clone(),
                ),
            );
            Ok((litlen, dist))
        })?
    };

    // Record table build time (only with profile feature)
    #[cfg(feature = "profile")]
    if build_time > 0 {
        TIMING_STATS.with(|s| {
            let mut stats = s.borrow_mut();
            stats.table_build_nanos += build_time;
            stats.table_build_count += 1;
        });
    }

    // Time the decode (only with profile feature)
    #[cfg(feature = "profile")]
    let decode_start = std::time::Instant::now();

    let result = decode_dynamic_speculative(bits, output, out_pos, &litlen_table, &dist_table);

    #[cfg(feature = "profile")]
    {
        let decode_nanos = decode_start.elapsed().as_nanos() as u64;
        TIMING_STATS.with(|s| {
            let mut stats = s.borrow_mut();
            stats.decode_nanos += decode_nanos;
            stats.decode_count += 1;
        });
    }

    result
}

/// Decode using specialized flat tables (no subtables, direct lookup)
#[inline(never)]
fn decode_with_specialized_tables(
    bits: &mut Bits,
    output: &mut [u8],
    mut out_pos: usize,
    spec: &crate::decompress::inflate::specialized_decode::SpecializedDecoder,
) -> Result<usize> {
    #[allow(unused_imports)]
    use crate::decompress::inflate::specialized_decode::SpecEntry;

    const FASTLOOP_MARGIN: usize = 320;
    let out_ptr = output.as_mut_ptr();
    let out_end = output.len();
    let in_data = bits.data;

    let mut bitbuf = bits.bitbuf;
    let mut bitsleft = bits.bitsleft;
    let mut in_pos = bits.pos;

    // Branchless refill macro - handles underflow where bitsleft > 64
    macro_rules! refill {
        () => {
            // Detect and handle underflow
            let mut bits_u8 = bitsleft as u8;
            if bits_u8 > 64 {
                bits_u8 = 0;
                bitbuf = 0;
            }
            if in_pos + 8 <= in_data.len() {
                let word = unsafe { (in_data.as_ptr().add(in_pos) as *const u64).read_unaligned() };
                let word = u64::from_le(word);
                bitbuf |= word << bits_u8;
                in_pos += (7 - ((bits_u8 >> 3) & 7)) as usize;
                bitsleft = (bits_u8 as u32) | 56;
            } else {
                while bits_u8 <= 56 && in_pos < in_data.len() {
                    bitbuf |= (in_data[in_pos] as u64) << bits_u8;
                    in_pos += 1;
                    bits_u8 = bits_u8.wrapping_add(8);
                }
                bitsleft = bits_u8 as u32;
            }
        };
    }

    // Initial refill
    refill!();

    // FASTLOOP with specialized main tables
    while out_pos + FASTLOOP_MARGIN <= out_end {
        // CRITICAL: Ensure enough bits before multi-literal batch to prevent underflow
        if (bitsleft as u8) < 48 {
            refill!();
        }

        // Decode litlen using flat 11-bit main table
        let mut entry = unsafe { *spec.litlen.get_unchecked((bitbuf & 0x7FF) as usize) };

        let bits_used = entry.total_bits() as u32;
        bitbuf >>= bits_used;
        bitsleft = bitsleft.wrapping_sub(bits_used);

        // Check literal FIRST (most common case)
        if entry.is_literal() {
            if entry.is_double() {
                unsafe {
                    let ptr = out_ptr.add(out_pos);
                    ptr.write(entry.lit1());
                    ptr.add(1).write(entry.lit2());
                }
                out_pos += 2;
            } else {
                unsafe {
                    *out_ptr.add(out_pos) = entry.literal_value();
                }
                out_pos += 1;
            }

            // PRELOAD next entry BEFORE writing (hides memory latency)
            entry = unsafe { *spec.litlen.get_unchecked((bitbuf & 0x7FF) as usize) };

            if entry.is_literal() {
                let bits2 = entry.total_bits() as u32;
                bitbuf >>= bits2;
                bitsleft = bitsleft.wrapping_sub(bits2);

                if entry.is_double() {
                    unsafe {
                        let ptr = out_ptr.add(out_pos);
                        ptr.write(entry.lit1());
                        ptr.add(1).write(entry.lit2());
                    }
                    out_pos += 2;
                } else {
                    unsafe {
                        *out_ptr.add(out_pos) = entry.literal_value();
                    }
                    out_pos += 1;
                }

                // Try one more literal batch if we have enough bits (up to 6 total literals)
                if bitsleft >= 32 {
                    let next_entry =
                        unsafe { *spec.litlen.get_unchecked((bitbuf & 0x7FF) as usize) };
                    if next_entry.is_literal() {
                        let bits3 = next_entry.total_bits() as u32;
                        bitbuf >>= bits3;
                        bitsleft = bitsleft.wrapping_sub(bits3);
                        if next_entry.is_double() {
                            unsafe {
                                let ptr = out_ptr.add(out_pos);
                                ptr.write(next_entry.lit1());
                                ptr.add(1).write(next_entry.lit2());
                            }
                            out_pos += 2;
                        } else {
                            unsafe {
                                *out_ptr.add(out_pos) = next_entry.literal_value();
                            }
                            out_pos += 1;
                        }
                    }
                }

                refill!();
                continue;
            }
            refill!();
            continue;
        }

        // Check EOB
        if entry.is_eob() {
            bits.bitbuf = bitbuf;
            bits.bitsleft = bitsleft;
            bits.pos = in_pos;
            return Ok(out_pos);
        }

        // LENGTH - decode with extra bits
        let length_base = entry.length_base() as u32;
        let extra = entry.extra_bits();
        let length = if extra > 0 {
            let extra_val = (bitbuf & ((1u64 << extra) - 1)) as u32;
            bitbuf >>= extra;
            bitsleft = bitsleft.wrapping_sub(extra as u32);
            length_base + extra_val
        } else {
            length_base
        };

        refill!();

        // DISTANCE - flat 11-bit table + subtables
        let mut dist_entry = spec.dist[(bitbuf & 0x7FF) as usize];
        if unlikely(dist_entry.is_subtable()) {
            let offset = dist_entry.subtable_offset() as usize;
            let sub_bits = dist_entry.subtable_bits();
            let idx = (bitbuf >> 11) & ((1 << sub_bits) - 1);
            dist_entry = spec.dist[offset + idx as usize];
        }
        let dist_bits = dist_entry.total_bits() as u32;
        bitbuf >>= dist_bits;
        bitsleft = bitsleft.wrapping_sub(dist_bits);

        let dist_base = dist_entry.symbol() as u32;
        let dist_extra = dist_entry.extra_bits();
        let distance = if dist_extra > 0 {
            let extra_val = (bitbuf & ((1u64 << dist_extra) - 1)) as u32;
            bitbuf >>= dist_extra;
            bitsleft = bitsleft.wrapping_sub(dist_extra as u32);
            dist_base + extra_val
        } else {
            dist_base
        };

        if distance == 0 || distance as usize > out_pos {
            bits.bitbuf = bitbuf;
            bits.bitsleft = bitsleft;
            bits.pos = in_pos;
            return Err(Error::new(ErrorKind::InvalidData, "Invalid distance"));
        }

        refill!();

        // Copy match
        out_pos = copy_match_fast(output, out_pos, distance, length);
    }

    // Write back state for generic loop
    bits.bitbuf = bitbuf;
    bits.bitsleft = bitsleft & 0xFF;
    bits.pos = in_pos;

    // Generic loop for remainder - use the specialized tables
    decode_generic_with_spec(bits, output, out_pos, spec)
}

/// Generic loop using specialized tables
fn decode_generic_with_spec(
    bits: &mut Bits,
    output: &mut [u8],
    mut out_pos: usize,
    spec: &crate::decompress::inflate::specialized_decode::SpecializedDecoder,
) -> Result<usize> {
    loop {
        bits.refill();

        let entry = spec.decode_symbol(bits.peek());
        let bits_used = entry.total_bits() as u32;
        bits.consume(bits_used);

        // CRITICAL: Check EOB BEFORE literal - EOB's symbol 0xFFFF has the literal flag set!
        if entry.is_eob() {
            return Ok(out_pos);
        }

        if entry.is_literal() {
            if out_pos + 2 > output.len() {
                return Err(Error::new(ErrorKind::InvalidData, "Output overflow"));
            }
            if entry.is_double() {
                output[out_pos] = entry.lit1();
                output[out_pos + 1] = entry.lit2();
                out_pos += 2;
            } else {
                output[out_pos] = entry.literal_value();
                out_pos += 1;
            }
            continue;
        }

        // Length
        let length_base = entry.length_base() as u32;
        let extra = entry.extra_bits();
        let length = if extra > 0 {
            let extra_val = (bits.peek() & ((1u64 << extra) - 1)) as u32;
            bits.consume(extra as u32);
            length_base + extra_val
        } else {
            length_base
        };

        bits.refill();

        // Distance
        let dist_entry = spec.decode_distance(bits.peek());
        let dist_bits = dist_entry.total_bits() as u32;
        bits.consume(dist_bits);

        let dist_base = dist_entry.symbol() as u32;
        let dist_extra = dist_entry.extra_bits();
        let distance = if dist_extra > 0 {
            let extra_val = (bits.peek() & ((1u64 << dist_extra) - 1)) as u32;
            bits.consume(dist_extra as u32);
            dist_base + extra_val
        } else {
            dist_base
        };

        if distance == 0 || distance as usize > out_pos {
            return Err(Error::new(ErrorKind::InvalidData, "Invalid distance"));
        }

        if out_pos + length as usize > output.len() {
            return Err(Error::new(ErrorKind::InvalidData, "Output overflow"));
        }

        out_pos = copy_match_safe(output, out_pos, distance, length);
    }
}

/// Dynamic block decoder with SIMD speculative fast path
///
/// Uses SIMD parallel speculative decode for literal runs,
/// falls back to scalar for lengths and exceptional cases.
#[inline(never)]
fn decode_dynamic_speculative(
    bits: &mut Bits,
    output: &mut [u8],
    out_pos: usize,
    litlen: &LitLenTable,
    dist: &DistTable,
) -> Result<usize> {
    // Use BMI2-optimized decoder if available, otherwise libdeflate-style
    decode_huffman_with_dispatch(bits, output, out_pos, litlen, dist)
}

pub(crate) fn build_code_length_table(lengths: &[u8; 19]) -> Result<[u16; 128]> {
    let mut table = [0u16; 128];

    let mut count = [0u16; 8];
    let mut total_syms = 0u32;
    for &len in lengths.iter() {
        if len > 7 {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "Dynamic header: code-length code exceeds 7 bits",
            ));
        }
        if len > 0 {
            count[len as usize] += 1;
            total_syms += 1;
        }
    }
    if total_syms == 0 {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "Dynamic header: empty code-length Huffman tree",
        ));
    }
    let mut left: i32 = 1;
    for len in 1..=7 {
        left = (left << 1) - count[len] as i32;
        if left < 0 {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "Dynamic header: over-subscribed code-length Huffman tree",
            ));
        }
    }
    if left > 0 && !(total_syms == 1 && count[1] == 1) {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "Dynamic header: incomplete code-length Huffman tree",
        ));
    }

    let mut code = 0u32;
    let mut first_code = [0u32; 8];
    for len in 1..=7 {
        code = (code + count[len - 1] as u32) << 1;
        first_code[len] = code;
    }

    let mut next_code = first_code;
    for (symbol, &len) in lengths.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let len = len as usize;
        let codeword = next_code[len];
        next_code[len] += 1;

        let mut reversed = 0u32;
        let mut c = codeword;
        for _ in 0..len {
            reversed = (reversed << 1) | (c & 1);
            c >>= 1;
        }

        let stride = 1usize << len;
        let mut idx = reversed as usize;
        while idx < 128 {
            table[idx] = ((symbol as u16) << 8) | (len as u16);
            idx += stride;
        }
    }

    Ok(table)
}

// =============================================================================
// Public API
// =============================================================================

/// Decode a deflate stream using consume-first pattern
pub fn inflate_consume_first(input: &[u8], output: &mut [u8]) -> Result<usize> {
    let mut bits = Bits::new(input);
    let out_size = inflate_consume_first_bits(&mut bits, output)?;
    Ok(out_size)
}

/// Decode a deflate stream from a Bits reader
pub fn inflate_consume_first_bits(bits: &mut Bits, output: &mut [u8]) -> Result<usize> {
    let mut out_pos = 0;
    // DoS/liveness guard counter — see the guard at the bottom of the loop.
    let mut blocks_after_input_end: u32 = 0;

    loop {
        if bits.available() < 3 {
            bits.refill();
        }

        let bfinal = (bits.peek() & 1) != 0;
        let btype = ((bits.peek() >> 1) & 3) as u8;
        bits.consume(3);

        let prev_pos = out_pos;
        match btype {
            0 => out_pos = decode_stored(bits, output, out_pos)?,
            1 => out_pos = decode_fixed(bits, output, out_pos)?,
            2 => out_pos = decode_dynamic(bits, output, out_pos)?,
            3 => return Err(Error::new(ErrorKind::InvalidData, "Reserved block type")),
            _ => unreachable!(),
        }

        // Record block statistics
        let block_bytes = out_pos - prev_pos;
        BLOCK_STATS.with(|stats| {
            let mut s = stats.borrow_mut();
            match btype {
                0 => {
                    s.stored_blocks += 1;
                    s.stored_bytes += block_bytes;
                }
                1 => {
                    s.fixed_blocks += 1;
                    s.fixed_bytes += block_bytes;
                }
                2 => {
                    s.dynamic_blocks += 1;
                    s.dynamic_bytes += block_bytes;
                }
                _ => {}
            }
        });

        if bfinal {
            // Align bits to byte boundary at end of deflate stream
            bits.align_to_byte();
            return Ok(out_pos);
        }

        // DoS/liveness guard (per-block boundary — NOT the hot per-symbol loop,
        // so perf-neutral; this runs once per DEFLATE block). Once every input
        // byte has been pulled into the bit reader (`bits.pos >= data.len()`), at
        // most ~64 buffered bits remain, so a well-formed stream MUST reach its
        // BFINAL block within a small, bounded number of further blocks (≤ ~7:
        // the minimum valid block is ~10 bits). Malformed/truncated input instead
        // lets the reader fabricate endless empty "blocks" from the zero-padding
        // past end-of-input — `bfinal`/`btype` read as 0 → `decode_stored`'s
        // trailing-zero tolerance returns Ok with no progress, and the loop spins
        // forever (observed: >18 min CPU on a 5-byte body; `bitsleft` wraps so
        // `bit_position()` is not a usable progress metric — `bits.pos` pinned at
        // EOF is). Cap the post-exhaustion non-final blocks and error instead of
        // hanging. Byte-transparent: no valid stream decodes anywhere near 64
        // blocks after its input is exhausted.
        if bits.pos >= bits.data.len() {
            blocks_after_input_end += 1;
            if blocks_after_input_end > 64 {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    "deflate stream did not terminate: no BFINAL block before end of input \
                     (malformed/truncated)",
                ));
            }
        }
    }
}

// =============================================================================
// Option 3: Interleaved Multi-Block Decode (SIMD-style parallelism)
// =============================================================================
//
// Decode 4 independent deflate blocks simultaneously within a single thread.
// Uses instruction-level parallelism by interleaving operations across lanes.

/// State for one decode lane (one independent block)
#[derive(Clone)]
pub struct DecodeLane<'a> {
    pub data: &'a [u8],
    pub pos: usize,
    pub bitbuf: u64,
    pub bitsleft: u32,
    pub out_pos: usize,
    pub done: bool,
}

impl<'a> DecodeLane<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut lane = Self {
            data,
            pos: 0,
            bitbuf: 0,
            bitsleft: 0,
            out_pos: 0,
            done: false,
        };
        lane.refill();
        lane
    }

    #[inline(always)]
    pub fn refill(&mut self) {
        // Detect and handle underflow (bitsleft > 64 means we consumed more than available)
        let mut bits_u8 = self.bitsleft as u8;
        if bits_u8 == 64 {
            return;
        }
        if bits_u8 > 64 {
            bits_u8 = 0;
            self.bitbuf = 0;
        }

        if self.pos + 8 <= self.data.len() {
            let word = unsafe { (self.data.as_ptr().add(self.pos) as *const u64).read_unaligned() };
            let word = u64::from_le(word);
            self.bitbuf |= word << bits_u8;
            self.pos += (7 - ((bits_u8 >> 3) & 7)) as usize;
            self.bitsleft = (bits_u8 as u32) | 56;
        } else {
            while bits_u8 <= 56 && self.pos < self.data.len() {
                self.bitbuf |= (self.data[self.pos] as u64) << bits_u8;
                self.pos += 1;
                bits_u8 += 8;
            }
            self.bitsleft = bits_u8 as u32;
        }
    }

    #[inline(always)]
    pub fn peek(&self) -> u64 {
        self.bitbuf
    }

    #[inline(always)]
    pub fn consume(&mut self, n: u32) {
        self.bitbuf >>= n as u8;
        // See the sibling `Bits::consume` above: wrapping is byte-identical for
        // valid streams (bitsleft >= n) and panic-free on malformed input.
        self.bitsleft = self.bitsleft.wrapping_sub(n);
    }
}

// =============================================================================
// Tests - Using REAL silesia data, not simulations
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assert_slices_eq;

    /// Exhaustive byte-exactness gate for the production `copy_match_fast`
    /// (libdeflate-faithful unrolled scalar word copy). For every (distance,
    /// length) pair in the legal DEFLATE range this lays down an LZ77
    /// back-reference with the production `copy_match_fast` and compares the
    /// produced `length` bytes against a naive byte-by-byte LZ77 reference that
    /// handles arbitrary overlap. Covers the OVERLAPPING danger zone
    /// (`dist < len`) across every branch (dist==1 RLE, dist 2..=7 small-stride,
    /// dist>=8 word) and every loop-trip count.
    /// A stored block whose payload ENDS while whole bytes are still sitting in
    /// the bit buffer must not lose them. `decode_stored` used to zero
    /// `bitbuf`/`bitsleft` unconditionally after the payload, while `pos` had
    /// already been advanced past those bytes by `refill` — so the next block
    /// was read `available()/8` bytes too far into the stream.
    ///
    /// This fixture is the minimum that reproduces it: a non-final stored block
    /// with LEN=1 followed by a final stored block. After the 1-byte payload the
    /// buffer still holds the SECOND block's header byte, which the old code
    /// discarded. It is not hypothetical — our own `-1` output for `movie.mp4`
    /// and `tool.bin` emits 65,536-byte stored blocks as 65,535 + 1 sub-blocks
    /// and hit exactly this; those streams
    /// decoded byte-exactly through `gzip`, `libdeflate-gzip` and `gzippy -dc`
    /// but NOT through `decompress_raw_bytes`, which silently blinded
    /// `examples/blockcensus` to every stored block we emit.
    #[test]
    fn stored_block_ending_mid_buffer_keeps_the_next_block_header() {
        // Block 1: BFINAL=0 BTYPE=00, LEN=1, NLEN=!1, payload "A".
        // Block 2: BFINAL=1 BTYPE=00, LEN=4, NLEN=!4, payload "BCDE".
        let mut raw: Vec<u8> = Vec::new();
        raw.push(0b0000_0000); // bfinal=0, btype=00, 5 pad bits
        raw.extend_from_slice(&1u16.to_le_bytes());
        raw.extend_from_slice(&(!1u16).to_le_bytes());
        raw.push(b'A');
        raw.push(0b0000_0001); // bfinal=1, btype=00, 5 pad bits
        raw.extend_from_slice(&4u16.to_le_bytes());
        raw.extend_from_slice(&(!4u16).to_le_bytes());
        raw.extend_from_slice(b"BCDE");

        let mut out = vec![0u8; 64];
        let n = inflate_consume_first(&raw, &mut out).expect("stored chain must decode");
        assert_eq!(
            &out[..n],
            b"ABCDE",
            "stored payload ending with bytes still buffered desynced the next block"
        );
    }

    #[test]
    fn copy_match_fast_matches_naive_reference_all_dist_len() {
        // Generous tail so the fast path's <40-byte overwrite never runs off
        // the end (production callers guarantee FASTLOOP_MARGIN headroom).
        const TAIL: usize = 512;
        // Distances: every small/RLE value plus boundary values around the
        // 8-byte (WORDBYTES) and 32-byte thresholds, plus large ones.
        let dists: Vec<usize> = (1usize..=40)
            .chain([48, 63, 64, 65, 100, 127, 128, 200, 255, 256, 257, 300])
            .collect();
        for &dist in &dists {
            // Lengths: full DEFLATE match range 3..=258.
            for len in 3usize..=258 {
                let prefix = dist; // valid history == exactly `dist` bytes
                let total = prefix + len + TAIL;

                // Deterministic, dist-dependent history so RLE/overlap patterns
                // are non-trivial.
                let mut got = vec![0u8; total];
                for (i, b) in got.iter_mut().enumerate().take(prefix) {
                    *b = ((i * 31 + dist * 7 + 13) & 0xff) as u8;
                }
                let mut want = got.clone();

                // Naive reference: byte-by-byte LZ77 copy (handles any overlap).
                let out_pos = prefix;
                for i in 0..len {
                    want[out_pos + i] = want[out_pos + i - dist];
                }

                let ret = copy_match_fast(&mut got, out_pos, dist as u32, len as u32);
                assert_eq!(ret, out_pos + len, "dist={dist} len={len} return");
                assert_eq!(
                    &got[out_pos..out_pos + len],
                    &want[out_pos..out_pos + len],
                    "copy_match_fast mismatch at dist={dist} len={len}"
                );
                // Bytes BEFORE the match must be untouched.
                assert_eq!(
                    &got[..out_pos],
                    &want[..out_pos],
                    "prefix clobbered dist={dist} len={len}"
                );
            }
        }
    }

    /// Does `Bits::at_bit_offset` (the bulk clean-tail re-entry constructor)
    /// produce the SAME bit stream as the marker phase's
    /// `Bits::new(&data[byte..]) + consume(skip)` construction, for
    /// NON-byte-aligned offsets? If this test FAILS at some offset,
    /// `at_bit_offset` is the cursor-handoff bug.
    #[test]
    fn at_bit_offset_matches_new_plus_consume() {
        let data: Vec<u8> = (0..96u32)
            .map(|i| (i.wrapping_mul(73).wrapping_add(11)) as u8)
            .collect();
        for offset in 0..(64 * 8usize) {
            let byte_idx = offset / 8;
            let skip = (offset % 8) as u32;
            // bulk re-entry constructor
            let mut a = Bits::at_bit_offset(&data, offset);
            a.refill();
            // marker-phase constructor
            let mut b = Bits::new(&data[byte_idx..]);
            if skip > 0 {
                b.consume(skip);
            }
            b.refill();
            // Compare the next 32 readable bits (well within both buffers).
            assert_eq!(
                a.bitbuf & 0xFFFF_FFFF,
                b.bitbuf & 0xFFFF_FFFF,
                "bitbuf diverged at offset {offset} (byte {byte_idx}, skip {skip})"
            );
            // And the absolute bit position must round-trip to the seek offset
            // exactly (refill must not perturb it).
            assert_eq!(
                a.bit_position(),
                offset,
                "bit_position drift at offset {offset}"
            );
        }
    }

    /// Helper for benchmarking a single dataset
    fn run_bench(name: &str, gz_path: &str) {
        // Ensure files are prepared
        let _ = crate::tests::datasets::prepare_datasets();

        let gz = match std::fs::read(gz_path) {
            Ok(d) => d,
            Err(_) => {
                eprintln!("Skipping {} benchmark - file not found: {}", name, gz_path);
                return;
            }
        };

        // A gzip member is a 10-byte header + 8-byte trailer, so anything
        // shorter cannot be valid and would panic the `gz[3]` / `gz[len-8]`
        // indexing below. This can happen transiently when a sibling test
        // races `prepare_datasets()` on the same fixture file; skip rather
        // than panic.
        if gz.len() < 18 {
            eprintln!(
                "Skipping {} benchmark - fixture too short ({} bytes): {}",
                name,
                gz.len(),
                gz_path
            );
            return;
        }

        // Parse gzip header properly
        let mut pos = 10;
        let flg = gz[3];
        if (flg & 0x04) != 0 {
            let xlen = u16::from_le_bytes([gz[pos], gz[pos + 1]]) as usize;
            pos += 2 + xlen;
        }
        if (flg & 0x08) != 0 {
            while pos < gz.len() && gz[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
        if (flg & 0x10) != 0 {
            while pos < gz.len() && gz[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
        if (flg & 0x02) != 0 {
            pos += 2;
        }

        let deflate = &gz[pos..gz.len() - 8];
        let isize = u32::from_le_bytes([
            gz[gz.len() - 4],
            gz[gz.len() - 3],
            gz[gz.len() - 2],
            gz[gz.len() - 1],
        ]) as usize;

        let mut output = vec![0u8; isize + 1024];
        let mut lib_output = vec![0u8; isize + 1024];

        // Verify libdeflate can decode it first
        let lib_size = libdeflater::Decompressor::new()
            .deflate_decompress(deflate, &mut lib_output)
            .expect("libdeflate failed");

        // Now try our decoder
        let our_result = inflate_consume_first(deflate, &mut output);

        if let Err(e) = &our_result {
            eprintln!("Error decoding {}: {:?}", name, e);
            let check_len = lib_size.min(output.len());
            for i in 0..check_len {
                if output[i] != lib_output[i] {
                    eprintln!(
                        "First mismatch at byte {}: got {:02x} expected {:02x}",
                        i, output[i], lib_output[i]
                    );
                    break;
                }
            }
            panic!("Our decode failed for {}", name);
        }

        let our_size = our_result.unwrap();
        assert_eq!(our_size, lib_size, "Size mismatch for {}", name);

        // Check first 10KB for correctness (matches original benchmark behavior)
        let check_len = 10000.min(our_size);
        if output[..check_len] != lib_output[..check_len] {
            for i in 0..check_len {
                if output[i] != lib_output[i] {
                    panic!("Data mismatch at byte {} for {}", i, name);
                }
            }
        }

        // Benchmark
        let iterations = 10;
        reset_cache_stats();

        let start_t = std::time::Instant::now();
        for _ in 0..iterations {
            let _ = inflate_consume_first(deflate, &mut output);
        }
        let our_time = start_t.elapsed();

        let start_t = std::time::Instant::now();
        for _ in 0..iterations {
            let _ = libdeflater::Decompressor::new().deflate_decompress(deflate, &mut lib_output);
        }
        let lib_time = start_t.elapsed();

        let our_throughput = (isize * iterations) as f64 / our_time.as_secs_f64() / 1e6;
        let lib_throughput = (isize * iterations) as f64 / lib_time.as_secs_f64() / 1e6;

        let (hits, misses, hit_rate) = get_cache_stats();

        eprintln!(
            "\n=== [EXPERIMENTAL] PURE-RUST INFLATE {} ===",
            name.to_uppercase()
        );
        eprintln!("Data size: {:.1} MB", isize as f64 / 1_000_000.0);
        eprintln!(
            "experimental inflate_consume_first: {:>8.1} MB/s",
            our_throughput
        );
        eprintln!(
            "production  inflate_into_pub (FFI): {:>8.1} MB/s",
            lib_throughput
        );
        eprintln!(
            "Ratio: {:.1}% (goal: >100% to replace production)",
            100.0 * our_throughput / lib_throughput
        );
        eprintln!(
            "Cache: {} hits, {} misses ({:.1}% hit rate)",
            hits,
            misses,
            hit_rate * 100.0
        );
        let (spec_used, spec_fallback) = get_spec_stats();
        if spec_used + spec_fallback > 0 {
            let spec_rate = spec_used as f64 / (spec_used + spec_fallback) as f64;
            eprintln!(
                "Specialized: {} used, {} fallback ({:.1}% specialized)",
                spec_used,
                spec_fallback,
                spec_rate * 100.0
            );
        }
        eprintln!("=============================\n");
    }

    #[test]
    fn test_cf_simple_literals() {
        let original = b"Hello, World!";

        let mut compressed = Vec::new();
        {
            use std::io::Write;
            let mut enc =
                flate2::write::DeflateEncoder::new(&mut compressed, flate2::Compression::default());
            enc.write_all(original).unwrap();
            enc.finish().unwrap();
        }

        let mut output = vec![0u8; original.len() + 100];
        let size = inflate_consume_first(&compressed, &mut output).expect("Decode failed");

        assert_eq!(size, original.len());
        assert_slices_eq!(&output[..size], original.as_slice());
    }

    #[test]
    fn test_cf_rle() {
        let original = b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";

        let mut compressed = Vec::new();
        {
            use std::io::Write;
            let mut enc =
                flate2::write::DeflateEncoder::new(&mut compressed, flate2::Compression::default());
            enc.write_all(original).unwrap();
            enc.finish().unwrap();
        }

        let mut output = vec![0u8; original.len() + 100];
        let size = inflate_consume_first(&compressed, &mut output).expect("Decode failed");

        assert_eq!(size, original.len());
        assert_slices_eq!(&output[..size], original.as_slice());
    }

    #[test]
    fn test_cf_matches() {
        let original = b"abcabcabcabcabcabcabcabc";

        let mut compressed = Vec::new();
        {
            use std::io::Write;
            let mut enc =
                flate2::write::DeflateEncoder::new(&mut compressed, flate2::Compression::best());
            enc.write_all(original).unwrap();
            enc.finish().unwrap();
        }

        let mut output = vec![0u8; original.len() + 100];
        let size = inflate_consume_first(&compressed, &mut output).expect("Decode failed");

        assert_eq!(size, original.len());
        assert_slices_eq!(&output[..size], original.as_slice());
    }

    #[test]
    fn test_cf_large_data() {
        let original = b"This is a test of the consume-first decoder. ".repeat(1000);

        let mut compressed = Vec::new();
        {
            use std::io::Write;
            let mut enc =
                flate2::write::DeflateEncoder::new(&mut compressed, flate2::Compression::best());
            enc.write_all(&original).unwrap();
            enc.finish().unwrap();
        }

        let mut output = vec![0u8; original.len() + 100];
        let size = inflate_consume_first(&compressed, &mut output).expect("Decode failed");

        assert_eq!(size, original.len());
        assert_slices_eq!(&output[..size], original.as_slice());
    }

    /// Pure-Rust inflate benchmark on silesia.
    ///
    /// inflate_consume_first() IS the production path (the libdeflate C FFI
    /// decode graph is gone; see bgzf.rs's `inflate_into` doc). Despite the
    /// file-test name, this is a plain perf bench over the production engine.
    ///
    /// Run with: cargo test --release bench_cf_silesia -- --nocapture
    #[test]
    fn bench_cf_silesia() {
        run_bench("silesia", "benchmark_data/silesia-gzip.tar.gz");
    }

    /// Pure-Rust inflate benchmark on software archive.
    #[test]
    fn bench_cf_software() {
        run_bench("software", "benchmark_data/software.archive.gz");
    }

    /// Pure-Rust inflate benchmark on logs dataset.
    #[test]
    fn bench_cf_logs() {
        run_bench("logs", "benchmark_data/logs.txt.gz");
    }

    #[test]
    fn test_cf_single_bgzf_block() {
        // Test on a BGZF block to match what parallel decompress does
        let data = match std::fs::read("benchmark_data/test-gzippy-l1-t14.gz") {
            Ok(d) => d,
            Err(_) => {
                eprintln!("Skip - no file");
                return;
            }
        };

        // Get expected from flate2 MultiGzDecoder
        use std::io::Read;
        let mut expected = Vec::new();
        let mut decoder = flate2::read::MultiGzDecoder::new(&data[..]);
        decoder.read_to_end(&mut expected).unwrap();

        // Parse first BGZF block manually
        // Header: 1f 8b 08 04 (gzip with FEXTRA)
        let xlen = u16::from_le_bytes([data[10], data[11]]) as usize;
        let header_end = 12 + xlen;

        // Find block size from extra field
        let mut pos = 12;
        let mut bsize = None;
        while pos < header_end {
            let slen = u16::from_le_bytes([data[pos + 2], data[pos + 3]]) as usize;
            let si = [data[pos], data[pos + 1]];
            if si == *b"GZ" && slen >= 4 {
                // Our BGZF uses GZ with 4-byte block size
                bsize = Some(u32::from_le_bytes([
                    data[pos + 4],
                    data[pos + 5],
                    data[pos + 6],
                    data[pos + 7],
                ]) as usize);
            } else if si == *b"BC" && slen == 2 {
                // Standard BGZF uses BC with 2-byte block size
                bsize = Some(u16::from_le_bytes([data[pos + 4], data[pos + 5]]) as usize + 1);
            }
            pos += 4 + slen;
        }

        let bsize = bsize.expect("No block size in BGZF header");
        let isize_expected = u32::from_le_bytes([
            data[bsize - 4],
            data[bsize - 3],
            data[bsize - 2],
            data[bsize - 1],
        ]) as usize;

        let deflate_data = &data[header_end..bsize - 8];

        // Test decoding a single BGZF block

        // Test with libdeflate first (reference)
        let mut lib_out = vec![0u8; isize_expected];
        let lib_size = libdeflater::Decompressor::new()
            .deflate_decompress(deflate_data, &mut lib_out)
            .expect("libdeflate failed");
        assert_eq!(lib_size, isize_expected, "libdeflate size mismatch");

        // Test with our decoder - exact size
        let mut our_out = vec![0u8; isize_expected];
        let our_size =
            inflate_consume_first(deflate_data, &mut our_out).expect("our decoder failed");

        assert_eq!(our_size, isize_expected, "size mismatch");
        assert_eq!(
            &our_out[..our_size],
            &lib_out[..lib_size],
            "content mismatch"
        );
    }

    #[test]
    fn bench_interleaved_4_blocks() {
        // Create 4 independent deflate blocks and benchmark interleaved decode
        use flate2::write::DeflateEncoder;
        use flate2::Compression;
        use std::io::Write;

        // Create 4 different data chunks
        let chunks: Vec<Vec<u8>> = (0..4)
            .map(|i| {
                (0..50_000)
                    .map(|j| ((i * 37 + j * 13) % 256) as u8)
                    .collect()
            })
            .collect();

        // Compress each chunk
        let compressed: Vec<Vec<u8>> = chunks
            .iter()
            .map(|chunk| {
                let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
                encoder.write_all(chunk).unwrap();
                encoder.finish().unwrap()
            })
            .collect();

        // Build fixed Huffman tables for all blocks
        let tables = crate::decompress::inflate::libdeflate_decode::get_fixed_tables();
        let _litlen = &tables.0;
        let _dist = &tables.1;

        // Prepare outputs
        let mut outputs: Vec<Vec<u8>> = chunks.iter().map(|c| vec![0u8; c.len() + 1000]).collect();

        // Verify single-threaded decode first
        for (i, (comp, expected)) in compressed.iter().zip(chunks.iter()).enumerate() {
            let mut out = vec![0u8; expected.len() + 100];
            let size = inflate_consume_first(comp, &mut out).expect("decode failed");
            assert_eq!(size, expected.len(), "Block {} size mismatch", i);
            assert_eq!(&out[..size], &expected[..], "Block {} content mismatch", i);
        }

        eprintln!("\n=== INTERLEAVED 4-BLOCK BENCHMARK ===");

        // Benchmark sequential decode (baseline)
        let iterations = 100;
        let start = std::time::Instant::now();
        for _ in 0..iterations {
            for (comp, out) in compressed.iter().zip(outputs.iter_mut()) {
                let _ = inflate_consume_first(comp, out);
            }
        }
        let seq_time = start.elapsed();
        let total_bytes: usize = chunks.iter().map(|c| c.len()).sum();
        let seq_throughput = (total_bytes * iterations) as f64 / seq_time.as_secs_f64() / 1e6;
        eprintln!("Sequential 4 blocks: {:.1} MB/s", seq_throughput);

        // Benchmark interleaved decode
        // Note: This requires dynamic tables, so we need to build them for each block
        // For now, just compare against sequential as a concept demonstration

        eprintln!("(Interleaved decode requires per-block table building - testing concept)");
        eprintln!("=====================================\n");
    }

    /// SEAM DIFFERENTIAL: the bounded flat fastloop
    /// (`decode_huffman_fastloop_bounded`, the engine-A wire-in for the
    /// parallel-SM clean contig path) must be byte-exact AND cleanly RESUMABLE
    /// at EVERY output-budget boundary `k` — the cap may land inside a
    /// multi-literal lookahead batch or mid-back-ref. For every `k` we assert:
    ///   (1) the bytes it emitted == the oracle prefix;
    ///   (2) on a budget Stop, the canonical bit-cursor re-read
    ///       (`bit_position()` → `at_bit_offset`, the N32-safe reclass_reread
    ///       seam) lets a fresh decode RESUME and reproduce the FULL block
    ///       (concatenation == full decode);
    ///   (3) a budget ≥ block_out + FASTLOOP_MARGIN reaches EndOfBlock with the
    ///       exact byte count.
    /// A coarse sha grid would MISS a mid-batch seam bug; this fuzzes the cap at
    /// every bit position in a window around the block end + a coarse sweep of
    /// every mid-block resume point.
    #[test]
    fn seam_bounded_fastloop_resumes_byte_exact_at_every_budget() {
        use flate2::write::DeflateEncoder;
        use flate2::Compression;
        use std::io::Write as _;

        // A dynamic block carrying BOTH dense literal runs AND back-refs so the
        // cap lands in 8-literal batches, length codes, dist codes, and copies.
        let mut data: Vec<u8> = Vec::with_capacity(120_000);
        let mut x: u32 = 0x1234_5678;
        for i in 0..120_000usize {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // Mostly a small alphabet (literal-heavy → dynamic) with periodic
            // long repeats (back-refs).
            if i % 64 < 40 {
                data.push((x >> 24) as u8 & 0x1F);
            } else {
                data.push(b"the quick brown fox "[i % 20]);
            }
        }

        let mut enc = DeflateEncoder::new(Vec::new(), Compression::new(6));
        enc.write_all(&data).unwrap();
        let deflate = enc.finish().unwrap();

        // Parse the FIRST block header; require dynamic so we exercise subtables.
        let mut hbits = Bits::at_bit_offset(&deflate, 0);
        hbits.refill();
        let btype = ((hbits.peek() >> 1) & 3) as u8;
        assert_eq!(btype, 2, "first block must be dynamic for this test");
        hbits.consume(3);
        let (ll, dl) = parse_dynamic_header(&mut hbits).expect("parse dynamic header");
        let litlen = LitLenTable::build(&ll).expect("LitLenTable::build");
        let dist = DistTable::build(&dl).expect("DistTable::build");

        // Body cursor (immediately after the dynamic header).
        let body_bit = hbits.bit_position();

        // Oracle: full first-block decode via the production flat engine.
        let mut oracle = vec![0u8; data.len() + 1024];
        let mut obits = Bits::at_bit_offset(&deflate, body_bit);
        let block_out = decode_flat_clean_pub(&mut obits, &mut oracle, 0, &litlen, &dist)
            .expect("oracle decode");
        oracle.truncate(block_out);
        assert!(block_out > 4_000, "block too small to be meaningful");

        const FASTLOOP_MARGIN: usize = 320;
        let cap = block_out + 1024;

        let check_budget = |k: usize| {
            let mut bits = Bits::at_bit_offset(&deflate, body_bit);
            let mut out = vec![0u8; cap];
            let exit = decode_huffman_fastloop_bounded(&mut bits, &mut out, 0, k, &litlen, &dist);
            match exit {
                FlatFastloopExit::EndOfBlock(p) => {
                    assert_eq!(p, block_out, "EOB at wrong count (budget {k})");
                    assert_eq!(&out[..p], &oracle[..], "EOB bytes mismatch (budget {k})");
                }
                FlatFastloopExit::Stopped(p) => {
                    assert!(
                        p <= k.max(FASTLOOP_MARGIN),
                        "Stopped past budget (k {k}, p {p})"
                    );
                    assert_eq!(
                        &out[..p],
                        &oracle[..p],
                        "prefix mismatch (budget {k}, p {p})"
                    );
                    // Canonical re-read seam, then resume to completion.
                    let bp = bits.bit_position();
                    let mut rbits = Bits::at_bit_offset(&deflate, bp);
                    let total = decode_flat_clean_pub(&mut rbits, &mut out, p, &litlen, &dist)
                        .expect("resume decode");
                    assert_eq!(total, block_out, "resume count mismatch (budget {k})");
                    assert_eq!(
                        &out[..total],
                        &oracle[..],
                        "resume bytes mismatch (budget {k})"
                    );
                }
                FlatFastloopExit::InvalidDistance(p) => {
                    panic!("unexpected InvalidDistance at budget {k}, p {p}");
                }
            }
        };

        // (a) every bit position in a wide window around the block end (the
        //     highest-risk caps: inside the trailing lookahead batch / EOB).
        let lo = block_out.saturating_sub(FASTLOOP_MARGIN + 258 + 64);
        for k in lo..=(block_out + FASTLOOP_MARGIN + 64) {
            check_budget(k);
        }
        // (b) coarse sweep of every mid-block resume point (prime step so the
        //     stop lands at varied intra-batch offsets across the whole block).
        let mut k = 1usize;
        while k < block_out {
            check_budget(k);
            k += 97;
        }
    }

    /// ROUTE-B SEAM DIFFERENTIAL for the libdeflate-software-pipelined fastloop
    /// port (`decode_huffman_fastloop_bounded_pipelined`). The faithful port MUST
    /// be byte-IDENTICAL to (a) the flate2 oracle, (b) the production flat engine
    /// oracle, and (c) the baseline fastloop — at EVERY output-budget boundary `k`
    /// (the budget IS the per-chunk cap, so this sweeps "multiple chunk sizes"
    /// densely: every bit position around the block end + a coarse full-block
    /// sweep). The cap deliberately lands inside the pipelined 2-extra+lieu literal
    /// chain (the changed code), mid-length, mid-dist, and mid-copy. Two block
    /// shapes: a literal/back-ref mix AND a literal-heavy block that stresses the
    /// 3-literal cap path. Ships in the SAME commit as the kernel per the
    /// real-corpus-test rule.
    #[test]
    fn seam_pipelined_fastloop_matches_baseline_and_flate2_at_every_budget() {
        use flate2::write::DeflateEncoder;
        use flate2::Compression;
        use std::io::{Read as _, Write as _};

        // Two block shapes: mixed (literals + back-refs) and literal-heavy.
        for shape in 0..2u8 {
            let mut data: Vec<u8> = Vec::with_capacity(120_000);
            let mut x: u32 = 0x1234_5678 ^ ((shape as u32) << 24);
            for i in 0..120_000usize {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                if shape == 0 {
                    // mixed: small alphabet + periodic long repeats (back-refs)
                    if i % 64 < 40 {
                        data.push((x >> 24) as u8 & 0x1F);
                    } else {
                        data.push(b"the quick brown fox "[i % 20]);
                    }
                } else {
                    // literal-heavy: skewed 64-symbol alphabet, few exploitable
                    // matches → stays dynamic-Huffman but exercises the 2-extra+lieu
                    // literal chain hardest (random bytes would emit a STORED block).
                    let b = (x >> 24) as u8 & 0x3F;
                    // Bias toward a few common symbols so Huffman (dynamic) wins.
                    data.push(if b < 0x10 { b & 0x07 } else { b });
                }
            }

            let mut enc = DeflateEncoder::new(Vec::new(), Compression::new(6));
            enc.write_all(&data).unwrap();
            let deflate = enc.finish().unwrap();

            let mut hbits = Bits::at_bit_offset(&deflate, 0);
            hbits.refill();
            let btype = ((hbits.peek() >> 1) & 3) as u8;
            // Only the dynamic-block shape exercises subtables; require it.
            assert_eq!(btype, 2, "shape {shape}: first block must be dynamic");
            hbits.consume(3);
            let (ll, dl) = parse_dynamic_header(&mut hbits).expect("parse dynamic header");
            let litlen = LitLenTable::build(&ll).expect("LitLenTable::build");
            let dist = DistTable::build(&dl).expect("DistTable::build");
            let body_bit = hbits.bit_position();

            // Oracle 1: production flat engine.
            let mut oracle = vec![0u8; data.len() + 1024];
            let mut obits = Bits::at_bit_offset(&deflate, body_bit);
            let block_out = decode_flat_clean_pub(&mut obits, &mut oracle, 0, &litlen, &dist)
                .expect("oracle decode");
            oracle.truncate(block_out);
            assert!(block_out > 4_000, "shape {shape}: block too small");

            // Oracle 2 (independent): flate2 raw-deflate decode of the WHOLE
            // stream — its prefix of length block_out must equal the flat oracle.
            let mut f2 = Vec::new();
            flate2::read::DeflateDecoder::new(&deflate[..])
                .read_to_end(&mut f2)
                .expect("flate2 decode");
            assert!(f2.len() >= block_out, "shape {shape}: flate2 short");
            assert_eq!(
                &f2[..block_out],
                &oracle[..],
                "shape {shape}: flate2 vs flat-engine oracle disagree"
            );

            const FASTLOOP_MARGIN: usize = 320;
            let cap = block_out + 1024;

            // Decode the WHOLE block through `arm` at budget `k`; assert byte-exact
            // vs the oracle (= flate2) and, on a budget Stop, that the canonical
            // re-read seam resumes to the exact full block. NOTE: the pipelined and
            // baseline kernels legitimately hit the FASTLOOP_MARGIN budget at
            // DIFFERENT granularities (3-literal vs 8-literal batches), so they may
            // return DIFFERENT exit variants (EOB vs Stopped) at the same `k` — that
            // is correct; only the emitted/resumed BYTES must match. Both arms are
            // run so the test exercises the production (pipe) AND escape (base) paths
            // identically; their byte-exactness is the gate (transitively pipe==base
            // since both == oracle).
            let check_arm = |k: usize, arm: u8| {
                let mut bits = Bits::at_bit_offset(&deflate, body_bit);
                let mut out = vec![0u8; cap];
                let exit = if arm == 0 {
                    decode_huffman_fastloop_bounded_pipelined(
                        &mut bits, &mut out, 0, k, &litlen, &dist,
                    )
                } else {
                    decode_huffman_fastloop_bounded(&mut bits, &mut out, 0, k, &litlen, &dist)
                };
                let who = if arm == 0 { "pipe" } else { "base" };
                match exit {
                    FlatFastloopExit::EndOfBlock(p) => {
                        assert_eq!(p, block_out, "shape {shape} {who}: EOB count k={k}");
                        assert_eq!(
                            &out[..p],
                            &oracle[..],
                            "shape {shape} {who}: EOB bytes k={k}"
                        );
                    }
                    FlatFastloopExit::Stopped(p) => {
                        assert!(
                            p <= k.max(FASTLOOP_MARGIN),
                            "shape {shape} {who}: Stopped past budget k={k} p={p}"
                        );
                        assert_eq!(
                            &out[..p],
                            &oracle[..p],
                            "shape {shape} {who}: prefix k={k} p={p}"
                        );
                        let bp = bits.bit_position();
                        let mut rbits = Bits::at_bit_offset(&deflate, bp);
                        let total = decode_flat_clean_pub(&mut rbits, &mut out, p, &litlen, &dist)
                            .expect("resume");
                        assert_eq!(total, block_out, "shape {shape} {who}: resume count k={k}");
                        assert_eq!(
                            &out[..total],
                            &oracle[..],
                            "shape {shape} {who}: resume k={k}"
                        );
                    }
                    FlatFastloopExit::InvalidDistance(p) => {
                        panic!("shape {shape} {who}: unexpected InvalidDistance k={k} p={p}")
                    }
                }
            };
            let check_budget = |k: usize| {
                check_arm(k, 0);
                check_arm(k, 1);
            };

            let lo = block_out.saturating_sub(FASTLOOP_MARGIN + 258 + 64);
            for k in lo..=(block_out + FASTLOOP_MARGIN + 64) {
                check_budget(k);
            }
            let mut k = 1usize;
            while k < block_out {
                check_budget(k);
                k += 97;
            }
        }
    }

    /// SEAM DIFFERENTIAL for the engine-A flat CLEAN *careful tail*
    /// (`decode_clean_careful_flat`) — the convergence that makes the parallel-SM
    /// clean path 100% engine A (no engine-B two-level careful loop). Two arms:
    ///   (A) fastloop(k) → Stopped → canonical re-read → careful tail to EOB must
    ///       reproduce the FULL block, for EVERY budget `k` (the cap lands at
    ///       every intra-batch offset / mid-back-ref / EOB);
    ///   (B) the careful tail's OWN resumable cap: drive the whole block through
    ///       the careful tail alone in tiny `out_cap_end` steps (1,2,3,7,17,64,
    ///       259 bytes) with a canonical re-read between calls — concatenation
    ///       must equal the oracle and reach EOB exactly. A mid-symbol cap bug or
    ///       a seam desync is caught here, invisible to a coarse sha grid.
    #[test]
    fn seam_flat_careful_tail_byte_exact_and_resumable() {
        use flate2::write::DeflateEncoder;
        use flate2::Compression;
        use std::io::Write as _;

        let mut data: Vec<u8> = Vec::with_capacity(120_000);
        let mut x: u32 = 0x1234_5678;
        for i in 0..120_000usize {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if i % 64 < 40 {
                data.push((x >> 24) as u8 & 0x1F);
            } else {
                data.push(b"the quick brown fox "[i % 20]);
            }
        }
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::new(6));
        enc.write_all(&data).unwrap();
        let deflate = enc.finish().unwrap();

        let mut hbits = Bits::at_bit_offset(&deflate, 0);
        hbits.refill();
        let btype = ((hbits.peek() >> 1) & 3) as u8;
        assert_eq!(btype, 2, "first block must be dynamic for this test");
        hbits.consume(3);
        let (ll, dl) = parse_dynamic_header(&mut hbits).expect("parse dynamic header");
        let litlen = LitLenTable::build(&ll).expect("LitLenTable::build");
        let dist = DistTable::build(&dl).expect("DistTable::build");
        let body_bit = hbits.bit_position();

        let mut oracle = vec![0u8; data.len() + 1024];
        let mut obits = Bits::at_bit_offset(&deflate, body_bit);
        let block_out =
            decode_flat_clean_pub(&mut obits, &mut oracle, 0, &litlen, &dist).expect("oracle");
        oracle.truncate(block_out);
        assert!(block_out > 4_000, "block too small");

        const FASTLOOP_MARGIN: usize = 320;
        let cap = block_out + 1024;
        // > block_out so the careful tail decodes the EOB symbol (no output).
        let eob_cap_end = block_out + 512;

        // (A) fastloop → careful-tail completion at every budget.
        let check = |k: usize| {
            let mut bits = Bits::at_bit_offset(&deflate, body_bit);
            let mut out = vec![0u8; cap];
            let start =
                match decode_huffman_fastloop_bounded(&mut bits, &mut out, 0, k, &litlen, &dist) {
                    FlatFastloopExit::EndOfBlock(p) => {
                        assert_eq!(p, block_out, "fastloop EOB count k={k}");
                        assert_eq!(&out[..p], &oracle[..], "fastloop EOB bytes k={k}");
                        return;
                    }
                    FlatFastloopExit::Stopped(p) => {
                        let bp = bits.bit_position();
                        bits = Bits::at_bit_offset(&deflate, bp); // canonical re-read seam
                        p
                    }
                    FlatFastloopExit::InvalidDistance(p) => panic!("invalid dist k={k} p={p}"),
                };
            match decode_clean_careful_flat(&mut bits, &mut out, start, eob_cap_end, &litlen, &dist)
            {
                FlatCarefulExit::EndOfBlock(p) => {
                    assert_eq!(p, block_out, "careful EOB count k={k}");
                    assert_eq!(&out[..p], &oracle[..], "careful bytes k={k}");
                }
                FlatCarefulExit::Stopped(p) => panic!("careful never reached EOB k={k} p={p}"),
                FlatCarefulExit::InvalidDistance(p) => panic!("careful invalid dist k={k} p={p}"),
            }
        };
        let lo = block_out.saturating_sub(FASTLOOP_MARGIN + 258 + 64);
        for k in lo..=(block_out + FASTLOOP_MARGIN + 64) {
            check(k);
        }
        let mut k = 1usize;
        while k < block_out {
            check(k);
            k += 97;
        }

        // (B) careful tail's own resumable cap, tiny steps, whole block.
        for step in [1usize, 2, 3, 7, 17, 64, 259] {
            let mut bits = Bits::at_bit_offset(&deflate, body_bit);
            let mut out = vec![0u8; cap];
            let mut pos = 0usize;
            loop {
                let cap_end = (pos + step).min(eob_cap_end);
                match decode_clean_careful_flat(&mut bits, &mut out, pos, cap_end, &litlen, &dist) {
                    FlatCarefulExit::Stopped(p) => {
                        assert!(p >= pos, "step {step}: regressed");
                        assert_eq!(&out[pos..p], &oracle[pos..p], "step {step} prefix at {pos}");
                        pos = p;
                        let bp = bits.bit_position();
                        bits = Bits::at_bit_offset(&deflate, bp); // canonical re-read
                    }
                    FlatCarefulExit::EndOfBlock(p) => {
                        assert_eq!(p, block_out, "step {step} EOB count");
                        assert_eq!(&out[..p], &oracle[..], "step {step} EOB bytes");
                        break;
                    }
                    FlatCarefulExit::InvalidDistance(p) => {
                        panic!("step {step} invalid dist at {p}")
                    }
                }
            }
        }
    }

    /// Verify AVX2 is detected and used on x86_64 CI runners.
    ///
    /// All CI x86_64 runners (GitHub Actions ubuntu-latest, etc.) support AVX2.
    /// If this test fails, our runtime AVX2 dispatch in copy_match_fast and
    /// fill_byte_avx2 will silently fall back to scalar code, losing ~10% throughput.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_avx2_detected_on_x86() {
        assert!(
            is_x86_feature_detected!("avx2"),
            "AVX2 not detected on this x86_64 machine. \
             GitHub Actions runners always support AVX2. \
             If this fails in CI, the AVX2 fast path in copy_match_fast \
             and fill_byte_avx2 will be unused, reducing decompression throughput."
        );
    }
}
