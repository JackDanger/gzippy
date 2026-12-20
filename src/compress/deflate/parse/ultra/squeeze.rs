//! Optimal LZ77 by dynamic programming + iterative re-statisticking.
//! Port of Google Zopfli squeeze.c.
//!
//! Built across plan Steps 10 (`SymbolStats`, cost models, `RanState`),
//! 11 (`get_best_lengths`, `trace_backwards`, `follow_path`), and
//! 12 (`lz77_optimal`, `lz77_optimal_fixed`, end-to-end FFI oracle).

use super::deflate_size::calculate_block_size;
use super::hash::ZopfliHash;
use super::lz77::{lz77_greedy, verify_len_dist, BlockState, LZ77Store};
use super::symbols::{
    dist_extra_bits, dist_symbol, length_extra_bits, length_symbol, ZOPFLI_LARGE_FLOAT,
    ZOPFLI_MAX_MATCH, ZOPFLI_MIN_MATCH, ZOPFLI_NUM_D, ZOPFLI_NUM_LL, ZOPFLI_WINDOW_SIZE,
};
use crate::compress::deflate::huffman::optimal::{
    length_limited_code_lengths, optimize_huffman_for_rle,
};
use crate::compress::deflate::matchfinder::lzfind::{MatchFinder, MAX_MATCH_U16};

// ── entropy cost model (port of Google Zopfli tree.c's ZopfliCalculateEntropy) ──

// Must match C exactly — uses ln * kInvLog2, NOT log2().
// The C code uses the truncated constant 1.4426950408889 (not LOG2_E =
// 1.4426950408889634), which produces slightly different results.
#[allow(clippy::approx_constant)]
const K_INV_LOG2: f64 = 1.4426950408889;

/// Idealized (continuous, unlimited) per-symbol bit-length cost estimate from
/// a frequency histogram — the squeeze DP's cost-model proxy for what a real
/// Huffman code would charge. Port of Google Zopfli `tree.c`'s
/// `ZopfliCalculateEntropy`.
///
/// Lives here (not in `huffman::optimal`, alongside the OTHER `tree.c` half —
/// `calculate_bit_lengths`/`lengths_to_symbols`) because it computes a COST
/// MODEL quantity, not a Huffman code; `SymbolStats::calculate_statistics`
/// below is its sole consumer (see `docs/compressor-architecture.md` §5
/// Stage C).
fn calculate_entropy(count: &[usize], bitlengths: &mut [f64]) {
    let n = count.len();
    let sum: u32 = count.iter().map(|&c| c as u32).sum();
    let log2sum = (if sum == 0 {
        (n as f64).ln()
    } else {
        (sum as f64).ln()
    }) * K_INV_LOG2;

    for i in 0..n {
        if count[i] == 0 {
            bitlengths[i] = log2sum;
        } else {
            bitlengths[i] = log2sum - (count[i] as f64).ln() * K_INV_LOG2;
        }
        if bitlengths[i] < 0.0 && bitlengths[i] > -1e-5 {
            bitlengths[i] = 0.0;
        }
    }
}

// ── SymbolStats ──────────────────────────────────────────────────────────────

/// Length of `len_cost`: one entry per match length 3..=258.
const LEN_COST_LEN: usize = ZOPFLI_MAX_MATCH - ZOPFLI_MIN_MATCH + 1;

/// Per-symbol frequencies + entropy bit-lengths used as the squeeze cost model.
/// Mirrors C `SymbolStats` field-for-field, plus a precomputed `len_cost`
/// table hoisted out of the squeeze DP inner loop (plan.md Phase 12.1).
#[derive(Clone)]
pub struct SymbolStats {
    pub litlens: [usize; ZOPFLI_NUM_LL],
    pub dists: [usize; ZOPFLI_NUM_D],
    pub ll_symbols: [f64; ZOPFLI_NUM_LL],
    pub d_symbols: [f64; ZOPFLI_NUM_D],
    /// `len_cost[k - ZOPFLI_MIN_MATCH] = length_extra_bits(k) +
    /// ll_symbols[length_symbol(k)]` for `k` in 3..=258. **Lockstep
    /// invariant:** any code that mutates `ll_symbols` must also call
    /// `rebuild_len_cost`. The audit (plan.md §12.1) is binding: the
    /// only writers are `calculate_statistics` and `copy_from`, and
    /// both are updated below. `add_weighted` writes only `litlens` /
    /// `dists` and is always followed by `calculate_statistics` at
    /// the call site (squeeze.rs:533).
    pub len_cost: [f64; LEN_COST_LEN],
}

impl Default for SymbolStats {
    fn default() -> Self {
        Self::new()
    }
}

impl SymbolStats {
    pub fn new() -> Self {
        Self {
            litlens: [0; ZOPFLI_NUM_LL],
            dists: [0; ZOPFLI_NUM_D],
            ll_symbols: [0.0; ZOPFLI_NUM_LL],
            d_symbols: [0.0; ZOPFLI_NUM_D],
            len_cost: [0.0; LEN_COST_LEN],
        }
    }

    pub fn copy_from(&mut self, src: &Self) {
        self.litlens = src.litlens;
        self.dists = src.dists;
        self.ll_symbols = src.ll_symbols;
        self.d_symbols = src.d_symbols;
        // Lockstep with ll_symbols.
        self.len_cost = src.len_cost;
    }

    pub fn clear_freqs(&mut self) {
        self.litlens = [0; ZOPFLI_NUM_LL];
        self.dists = [0; ZOPFLI_NUM_D];
    }

    /// In-place: `self = self*w1 + other*w2`. The C `AddWeighedStatFreqs` has
    /// a third `result` argument, but the only call site (`squeeze.c:509`)
    /// passes `result == stats1`. Also forces `litlens[256] = 1` (end symbol)
    /// to mirror the C tail.
    pub fn add_weighted(&mut self, w1: f64, other: &Self, w2: f64) {
        for i in 0..ZOPFLI_NUM_LL {
            self.litlens[i] = (self.litlens[i] as f64 * w1 + other.litlens[i] as f64 * w2) as usize;
        }
        for i in 0..ZOPFLI_NUM_D {
            self.dists[i] = (self.dists[i] as f64 * w1 + other.dists[i] as f64 * w2) as usize;
        }
        self.litlens[256] = 1;
    }

    /// Recomputes entropy bit-lengths from the current frequencies and
    /// rebuilds `len_cost` from the fresh `ll_symbols`.
    pub fn calculate_statistics(&mut self) {
        calculate_entropy(&self.litlens, &mut self.ll_symbols);
        calculate_entropy(&self.dists, &mut self.d_symbols);
        self.rebuild_len_cost();
    }

    /// Periodic real-Huffman re-anchor (ECT squeeze.c ~995-1019, the
    /// `i == 9 || i == 30 || (i == numiterations-1 && numiterations>5)`
    /// gate): overwrite `self.ll_symbols`/`self.d_symbols` (and rebuild
    /// `len_cost`) with REAL RLE-optimized, length-limited canonical
    /// Huffman code lengths computed from `freqs_from`'s frequency
    /// histograms, in place of the `calculate_entropy` proxy estimate.
    ///
    /// The proxy (`calculate_entropy` above) is a continuous, unlimited
    /// idealized bit-length; the actual encoder emits INTEGER,
    /// 15-bit-limited, RLE-smoothed code lengths (`optimize_huffman_for_rle`
    /// + `length_limited_code_lengths`, the same building blocks
    /// `huffman::optimal` uses to emit the real tree). Pricing the
    /// squeeze DP against the real lengths periodically lets it correct for
    /// proxy drift the entropy estimate can't see (RLE collapsing, the
    /// 15-bit cap, package-merge's integer rounding), which ECT's mechanism
    /// study measured as a real cost drop at the anchor iterations.
    ///
    /// Leaves `self` untouched if the length-limited solver reports failure
    /// (lossless no-op fallback — the proxy stays in effect for this
    /// iteration; can only happen on pathological weight overflow, never on
    /// a legal 288/32-symbol DEFLATE alphabet in practice).
    pub fn apply_real_huffman_lengths(&mut self, freqs_from: &Self) {
        let mut ll_counts = freqs_from.litlens;
        let mut d_counts = freqs_from.dists;
        optimize_huffman_for_rle(&mut ll_counts);
        optimize_huffman_for_rle(&mut d_counts);

        let mut ll_bits = [0u32; ZOPFLI_NUM_LL];
        if length_limited_code_lengths(&ll_counts, 15, &mut ll_bits).is_err() {
            return;
        }
        let mut d_bits = [0u32; ZOPFLI_NUM_D];
        if length_limited_code_lengths(&d_counts, 15, &mut d_bits).is_err() {
            return;
        }

        for i in 0..ZOPFLI_NUM_LL {
            if ll_bits[i] > 0 {
                self.ll_symbols[i] = ll_bits[i] as f64;
            } else {
                // Keep a high cost for unused symbols rather than 0.0 bits so
                // the DP never treats absent codes as free.
                self.ll_symbols[i] = self.ll_symbols[i].max(15.0);
            }
        }
        for i in 0..ZOPFLI_NUM_D {
            if d_bits[i] > 0 {
                self.d_symbols[i] = d_bits[i] as f64;
            } else {
                self.d_symbols[i] = self.d_symbols[i].max(15.0);
            }
        }
        self.rebuild_len_cost();
    }

    /// Refreshes `len_cost` from the current `ll_symbols`. Lockstep
    /// helper for the invariant on the field.
    fn rebuild_len_cost(&mut self) {
        for k in ZOPFLI_MIN_MATCH..=ZOPFLI_MAX_MATCH {
            let lsym = length_symbol(k as i32) as usize;
            let lbits = length_extra_bits(k as i32) as f64;
            self.len_cost[k - ZOPFLI_MIN_MATCH] = lbits + self.ll_symbols[lsym];
        }
    }

    /// Histograms a freshly-built `LZ77Store` into a new `SymbolStats`,
    /// forcing the end symbol and computing entropy bit-lengths.
    /// Equivalent to C `GetStatistics`.
    pub fn from_store(store: &LZ77Store<'_>) -> Self {
        let mut s = Self::new();
        for i in 0..store.size() {
            if store.dists[i] == 0 {
                s.litlens[store.litlens[i] as usize] += 1;
            } else {
                let ls = length_symbol(store.litlens[i] as i32) as usize;
                let ds = dist_symbol(store.dists[i] as i32) as usize;
                s.litlens[ls] += 1;
                s.dists[ds] += 1;
            }
        }
        s.litlens[256] = 1;
        s.calculate_statistics();
        s
    }

    /// Seed statistics from an ALL-LITERAL parse of `in_[instart..inend]`:
    /// every byte is counted as a literal, no matches. Length/dist symbols get
    /// zero count, so `calculate_entropy` prices them at `log2(n)` — expensive
    /// enough that the squeeze DP only takes matches that genuinely beat the
    /// literal run. This anchors the iterated-price fixed point in the
    /// literal-dominant basin, which the greedy seed misses on low-entropy
    /// data (DNA, long runs), where the true optimal parse is literal-heavy.
    pub fn from_literals(in_: &[u8], instart: usize, inend: usize) -> Self {
        let mut s = Self::new();
        for &b in &in_[instart..inend] {
            s.litlens[b as usize] += 1;
        }
        s.litlens[256] = 1;
        s.calculate_statistics();
        s
    }
}

// ── RanState (Marsaglia MWC) ─────────────────────────────────────────────────

/// 32-bit Multiply-With-Carry PRNG with seeds `(m_w=1, m_z=2)`. Must produce
/// the exact sequence the C `RanState` does — full squeeze byte-equality
/// depends on it.
pub struct RanState {
    pub m_w: u32,
    pub m_z: u32,
}

impl Default for RanState {
    fn default() -> Self {
        Self::new()
    }
}

impl RanState {
    pub fn new() -> Self {
        Self { m_w: 1, m_z: 2 }
    }

    // Stage A structural move (docs/compressor-architecture.md) newly
    // exposes this fn under the crate's already-public `compress::` tree
    // (previously nested under the private `mod backends;`), activating
    // clippy's `Iterator::next`-confusion lint for the first time. This is
    // a faithful port of Zopfli's `MSVCRT` xorshift `RanState::next` —
    // kept as-is (not renamed) per the no-signature-change rule for a
    // structural move.
    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn next(&mut self) -> u32 {
        self.m_z = 36969u32
            .wrapping_mul(self.m_z & 0xffff)
            .wrapping_add(self.m_z >> 16);
        self.m_w = 18000u32
            .wrapping_mul(self.m_w & 0xffff)
            .wrapping_add(self.m_w >> 16);
        (self.m_z << 16).wrapping_add(self.m_w)
    }

    pub fn randomize_freqs(&mut self, freqs: &mut [usize]) {
        let n = freqs.len();
        for i in 0..n {
            if (self.next() >> 4).is_multiple_of(3) {
                freqs[i] = freqs[(self.next() as usize) % n];
            }
        }
    }

    /// Randomises both histograms then forces the end symbol back to 1.
    pub fn randomize_stat_freqs(&mut self, stats: &mut SymbolStats) {
        self.randomize_freqs(&mut stats.litlens);
        self.randomize_freqs(&mut stats.dists);
        stats.litlens[256] = 1;
    }
}

// ── Cost models ──────────────────────────────────────────────────────────────

/// Cost of one (litlen, dist) pair under the fixed Huffman tree (btype=01).
pub fn cost_fixed(litlen: u32, dist: u32) -> f64 {
    if dist == 0 {
        if litlen <= 143 {
            8.0
        } else {
            9.0
        }
    } else {
        let dbits = dist_extra_bits(dist as i32);
        let lbits = length_extra_bits(litlen as i32);
        let lsym = length_symbol(litlen as i32);
        let mut cost: i32 = 0;
        cost += if lsym <= 279 { 7 } else { 8 };
        cost += 5; // every dist symbol has length 5 in the fixed tree
        (cost + dbits + lbits) as f64
    }
}

/// Cost of one (litlen, dist) pair under the dynamic statistical model.
/// Match path uses `stats.len_cost` (precomputed `lbits + ll_symbols[lsym]`,
/// plan.md Phase 12.1) so the inner DP loop drops two table lookups per
/// iteration. Sum order changes vs C — the corpus oracle (Phase 11.2) is
/// the contract that this reordering doesn't shift any decision by 1 ULP.
pub fn cost_stat(litlen: u32, dist: u32, stats: &SymbolStats) -> f64 {
    if dist == 0 {
        stats.ll_symbols[litlen as usize]
    } else {
        let dsym = dist_symbol(dist as i32) as usize;
        let dbits = dist_extra_bits(dist as i32) as f64;
        dbits + stats.d_symbols[dsym] + stats.len_cost[(litlen - ZOPFLI_MIN_MATCH as u32) as usize]
    }
}

/// Trait the DP loop dispatches over. Per the plan's FAQ, generic
/// monomorphization gives the same machine code as C's indirect call —
/// usually better. `FixedCost` and `StatCost<'a>` are the only impls.
///
/// `literal_cost` is a Phase 12.2 specialization: the literal-candidate
/// site in the DP loop hits this on every byte and only ever passes
/// `dist=0`, so a dedicated method lets the optimizer skip the
/// `if dist == 0` branch entirely. Default impl forwards to `cost`
/// for any future model that doesn't bother specializing.
pub trait CostModel {
    fn cost(&self, litlen: u32, dist: u32) -> f64;

    #[inline]
    fn literal_cost(&self, byte: u8) -> f64 {
        self.cost(byte as u32, 0)
    }

    /// Length-only component of a match cost (the length symbol code length
    /// plus its extra bits), without the distance component. Split out so the
    /// ECT-shaped DP can precompute `litlentable[3..=258]` and `disttable[..]`
    /// separately and sum them in the inner loop (see `get_best_lengths`).
    fn len_cost(&self, len: u32) -> f64;

    /// Distance-only component of a match cost (the distance symbol code length
    /// plus its extra bits).
    fn dist_cost(&self, dist: u32) -> f64;
}

pub struct FixedCost;
impl CostModel for FixedCost {
    #[inline]
    fn cost(&self, litlen: u32, dist: u32) -> f64 {
        cost_fixed(litlen, dist)
    }

    #[inline]
    fn literal_cost(&self, byte: u8) -> f64 {
        if byte <= 143 {
            8.0
        } else {
            9.0
        }
    }

    #[inline]
    fn len_cost(&self, len: u32) -> f64 {
        let lsym = length_symbol(len as i32);
        let lbits = length_extra_bits(len as i32);
        ((if lsym <= 279 { 7 } else { 8 }) + lbits) as f64
    }

    #[inline]
    fn dist_cost(&self, dist: u32) -> f64 {
        // Every distance symbol has code length 5 in the fixed tree.
        (5 + dist_extra_bits(dist as i32)) as f64
    }
}

pub struct StatCost<'a>(pub &'a SymbolStats);
impl CostModel for StatCost<'_> {
    #[inline]
    fn cost(&self, litlen: u32, dist: u32) -> f64 {
        cost_stat(litlen, dist, self.0)
    }

    #[inline]
    fn literal_cost(&self, byte: u8) -> f64 {
        self.0.ll_symbols[byte as usize]
    }

    #[inline]
    fn len_cost(&self, len: u32) -> f64 {
        self.0.len_cost[(len as usize) - ZOPFLI_MIN_MATCH]
    }

    #[inline]
    fn dist_cost(&self, dist: u32) -> f64 {
        let dsym = dist_symbol(dist as i32) as usize;
        dist_extra_bits(dist as i32) as f64 + self.0.d_symbols[dsym]
    }
}

// ── LzFind-driven optimal DP (ECT `GetBestLengths` shape) ────────────────────

/// Bit width by which a distance is shifted when packed alongside a length in a
/// `length_array` entry (`entry = len | (dist << 9)`; `len` occupies the low 9
/// bits, max 258 < 512).
const DIST_SHIFT: u32 = 9;
/// Mask isolating the length component of a packed `length_array` entry.
const LEN_MASK: u32 = (1 << DIST_SHIFT) - 1;

/// ECT's `LZCache`: on the first optimal-parse iteration the matchfinder's
/// emitted pairs are recorded here; every later iteration (which uses a new
/// cost model but sees the *same* matches) replays them instead of re-running
/// the binary-tree search. This is what makes 15–60 iterations affordable.
///
/// Layout: for every position that runs the matchfinder, one length-prefixed
/// record `[count, len, dist, len, dist, …]` where `count` is the number of
/// following `u16` values (`= 2 * numPairs`, `<= 512`). Positions skipped by
/// the `ML_RLE` fast path emit no record — the replay walks the identical fast
/// path and skips them too, so the read cursor stays aligned.
pub struct LzCache {
    data: Vec<u16>,
    read_pos: usize,
}

impl LzCache {
    fn new(blocksize: usize) -> Self {
        Self {
            data: Vec::with_capacity(blocksize + 513),
            read_pos: 0,
        }
    }

    fn clear(&mut self) {
        self.data.clear();
        self.read_pos = 0;
    }

    fn reset_read(&mut self) {
        self.read_pos = 0;
    }

    /// Appends one record for the pairs in `pairs` (`pairs.len() == 2*numPairs`).
    fn store(&mut self, pairs: &[u16]) {
        self.data.push(pairs.len() as u16);
        self.data.extend_from_slice(pairs);
    }

    /// Copies the next record's pairs into `out`, returning the count of `u16`.
    fn read_into(&mut self, out: &mut [u16]) -> usize {
        let count = self.data[self.read_pos] as usize;
        self.read_pos += 1;
        out[..count].copy_from_slice(&self.data[self.read_pos..self.read_pos + count]);
        self.read_pos += count;
        count
    }
}

/// Source of match pairs for the DP: run the matchfinder and discard, run it
/// and record into the cache, or replay a previously recorded cache.
pub(crate) enum Mode<'c> {
    NoCache,
    Store(&'c mut LzCache),
    Replay(&'c mut LzCache),
}

// ── SIMD DP-relax (port of ECT PR #146's vectorized min-relax) ─────────────
//
// ECT (Efficient-Compression-Tool) PR #146
// (github.com/fhanau/Efficient-Compression-Tool/pull/146,
// `src/zopfli/squeeze.c` `GetBestLengths2`) vectorizes exactly the
// relaxation `get_best_lengths` performs below: for a match candidate
// `(len, dist)`, every `curr` in `[curr, len]` gets
// `cost = price2 + litlentable[curr]; if cost < costs[j+curr] { costs[j+curr]
// = cost; length_array[j+curr] = curr | (dist<<9) }`. That is an elementwise
// vector-min over `costs` plus a masked-select over `length_array` on
// whichever lanes improved. min/select don't care what order lanes are
// visited in, so vectorizing this is BYTE-IDENTICAL to the scalar loop it
// replaces — verified below by the corpus differential + zopfli fixtures.
//
// NOTE ON FIDELITY: the ECT PR's own vectorized code (`squeeze.c` AVX2
// branch) references an undefined `cmp_mask` and (in the non-SSE4.1 branch)
// an undefined `old_vlength` — as posted it does not compile. This is a
// re-derivation of the intended semantics (vector-min the candidate cost
// against the old cost, derive an "improved" lane mask from that SAME
// comparison, select `length_array` on that mask) rather than a
// transliteration of those two broken branches.
//
// gzippy keeps the DP relaxation in f64 precision (`litlentable`/`dcost`/
// `costj` below are all f64; only the `costs[]` STORAGE is f32 — see the
// doc comment on `get_best_lengths`) for stock-zopfli tie-break parity, so
// this is a 4-wide f64 AVX loop / 2-wide f64 NEON loop — NOT ECT's 8-wide
// f32 AVX loop (switching to f32 arithmetic would change output; forbidden
// per CLAUDE.md).
//
// `get_best_lengths`'s scalar loop additionally guards each `curr` with
// `if costs[j+curr] as f64 > mincostaddcostj` before computing `x` — a
// redundant-work skip, not a correctness gate: on the branch it would skip,
// `costs[j+curr] <= mincostaddcostj == mincost + costj <= (dcost +
// litlentable[curr]) + costj == x` (since `mincost` is defined as the min
// over ALL valid `dcost`/`litlentable` entries), so `x < costs[j+curr]`
// can never hold there anyway — the guarded branch never fires an update.
// The vector routines below always compute-and-compare (there is no cheap
// per-lane early-out), which is therefore provably equivalent; the guard is
// kept ONLY in the scalar tail (the `< WIDTH` leftover, or non-SIMD
// targets) where it costs nothing to keep and preserves the original
// scalar's small perf benefit there.
#[cfg(target_arch = "x86_64")]
mod simd_dispatch {
    /// Cached AVX-availability check. When built with `target-feature=+avx`
    /// (this crate's default `.cargo/config.toml` sets `target-cpu=native`,
    /// so this is the common case) this is a compile-time `true` with no
    /// runtime cost; otherwise it's a one-time `is_x86_feature_detected!`
    /// probe (cached in a `OnceLock`, declared only in this branch so a
    /// native-AVX build doesn't warn about an unused static) so a portable
    /// (non-native-cpu) build still dispatches correctly on an AVX-capable
    /// host.
    #[inline]
    pub(super) fn avx_available() -> bool {
        #[cfg(target_feature = "avx")]
        {
            true
        }
        #[cfg(not(target_feature = "avx"))]
        {
            use std::sync::OnceLock;
            static AVX: OnceLock<bool> = OnceLock::new();
            *AVX.get_or_init(|| std::is_x86_feature_detected!("avx"))
        }
    }
}

/// Relax `costs[j+curr..=j+len]` / `length_array[j+curr..=j+len]` against one
/// match candidate (`dcost` = `disttable[dist]`, `dist_shifted` = `(dist as
/// u32) << DIST_SHIFT`), taking SIMD lanes for the bulk of the range where
/// available and a scalar tail (identical to the pre-vectorization loop
/// body, guard included) for the remainder. `curr` is threaded through by
/// mutable reference so the caller's cross-pair state carries forward
/// exactly as it did before vectorization.
#[inline]
#[allow(clippy::too_many_arguments)]
fn relax_range(
    litlentable: &[f64; 259],
    costs: &mut [f32],
    length_array: &mut [u32],
    j: usize,
    curr: &mut usize,
    len: usize,
    dcost: f64,
    costj: f64,
    dist_shifted: u32,
    mincostaddcostj: f64,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if simd_dispatch::avx_available() {
            *curr = unsafe {
                relax_range_avx(
                    litlentable,
                    costs,
                    length_array,
                    j,
                    *curr,
                    len,
                    dcost,
                    costj,
                    dist_shifted,
                )
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // NEON is baseline on aarch64 — no runtime feature check needed.
        *curr = unsafe {
            relax_range_neon(
                litlentable,
                costs,
                length_array,
                j,
                *curr,
                len,
                dcost,
                costj,
                dist_shifted,
            )
        };
    }
    // Scalar tail: the < WIDTH leftover after a SIMD chunk above, or the
    // FULL range on targets with no SIMD path here. Byte-identical to the
    // original (pre-vectorization) loop body, guard included.
    while *curr <= len {
        if costs[j + *curr] as f64 > mincostaddcostj {
            let x = dcost + litlentable[*curr] + costj;
            if x < costs[j + *curr] as f64 {
                costs[j + *curr] = x as f32;
                length_array[j + *curr] = *curr as u32 | dist_shifted;
            }
        }
        *curr += 1;
    }
}

/// AVX (not AVX2 — base AVX covers every intrinsic used here) 4-wide f64
/// relax. `#[target_feature(enable = "avx")]` lets this compile
/// unconditionally (regardless of the crate's baseline target-features);
/// callers gate on [`simd_dispatch::avx_available`] before calling.
///
/// # Safety
/// Caller must ensure AVX is available on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn relax_range_avx(
    litlentable: &[f64; 259],
    costs: &mut [f32],
    length_array: &mut [u32],
    j: usize,
    mut curr: usize,
    len: usize,
    dcost: f64,
    costj: f64,
    dist_shifted: u32,
) -> usize {
    use std::arch::x86_64::*;
    const WIDTH: usize = 4;

    let dcost_v = _mm256_set1_pd(dcost);
    let costj_v = _mm256_set1_pd(costj);

    // Tightest correct bound: only enter the SIMD body when a FULL WIDTH
    // chunk fits inside [curr, len] (inclusive) — `curr + WIDTH - 1 <= len`.
    // (ECT's own AVX loop uses the looser `curr + 8 < len`, leaving an extra
    // trailing element to the scalar tail every time; this bound vectorizes
    // strictly more of the range without changing any computed value — see
    // the module doc for why the SIMD/scalar split point can't affect
    // output.)
    while curr + WIDTH - 1 <= len {
        let base = j + curr;

        let lit_v = _mm256_loadu_pd(litlentable.as_ptr().add(curr));
        // (dcost + litlentable[curr]) + costj — same left-to-right f64
        // addition order as the scalar `dcost + litlentable[curr] + costj`
        // (Rust's `+` is left-associative), so identical per-lane rounding.
        // NOT ECT's own order (`price2 = price + disttable[dist]` computed
        // first, i.e. `(costj + dcost) + litlentable[curr]`).
        let sum1 = _mm256_add_pd(dcost_v, lit_v);
        let x_v = _mm256_add_pd(sum1, costj_v);

        let old_f32 = _mm_loadu_ps(costs.as_ptr().add(base));
        let old_v = _mm256_cvtps_pd(old_f32);

        // Strict less-than, ordered/non-signaling — matches scalar `x <
        // costs[j+curr] as f64` exactly (no NaNs occur here, so the
        // ordered/unordered distinction is moot; `_CMP_LT_OQ` is the
        // natural translation of `<`).
        let cmp = _mm256_cmp_pd(x_v, old_v, _CMP_LT_OQ);
        let improved_mask = _mm256_movemask_pd(cmp) as u32;

        // MINPD returns the first operand when it is strictly smaller, else
        // the second — i.e. `min(x, old)` keeps `old` on an exact tie,
        // matching the scalar's "only update on strict improvement".
        let min_v = _mm256_min_pd(x_v, old_v);
        let new_f32 = _mm256_cvtpd_ps(min_v); // round-to-nearest-even, same as `as f32`.
        _mm_storeu_ps(costs.as_mut_ptr().add(base), new_f32);

        if improved_mask != 0 {
            for (lane, cell) in length_array[base..base + WIDTH].iter_mut().enumerate() {
                if improved_mask & (1 << lane) != 0 {
                    *cell = (curr + lane) as u32 | dist_shifted;
                }
            }
        }

        curr += WIDTH;
    }
    curr
}

/// NEON 2-wide f64 relax (aarch64 baseline — no feature-gate needed, NEON is
/// mandatory on aarch64).
///
/// # Safety
/// NEON is always available on aarch64; this has no additional preconditions
/// beyond the slice-bounds contract shared with the scalar loop (the caller
/// guarantees `j + curr .. j + len` and `curr .. len` are in-bounds for
/// `costs`/`length_array`/`litlentable`, same as the original scalar code).
#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn relax_range_neon(
    litlentable: &[f64; 259],
    costs: &mut [f32],
    length_array: &mut [u32],
    j: usize,
    mut curr: usize,
    len: usize,
    dcost: f64,
    costj: f64,
    dist_shifted: u32,
) -> usize {
    use std::arch::aarch64::*;
    const WIDTH: usize = 2;

    let dcost_v = vdupq_n_f64(dcost);
    let costj_v = vdupq_n_f64(costj);

    while curr + WIDTH - 1 <= len {
        let base = j + curr;

        let lit_v = vld1q_f64(litlentable.as_ptr().add(curr));
        // Same left-to-right order as scalar / the AVX path above.
        let sum1 = vaddq_f64(dcost_v, lit_v);
        let x_v = vaddq_f64(sum1, costj_v);

        let old_f32 = vld1_f32(costs.as_ptr().add(base));
        let old_v = vcvt_f64_f32(old_f32);

        // uint64x2_t lane = all-1s where x < old, all-0s otherwise.
        let cmp = vcltq_f64(x_v, old_v);

        let min_v = vminq_f64(x_v, old_v);
        let new_f32 = vcvt_f32_f64(min_v); // round-to-nearest-even, same as `as f32`.
        vst1_f32(costs.as_mut_ptr().add(base), new_f32);

        if vgetq_lane_u64(cmp, 0) != 0 {
            length_array[base] = curr as u32 | dist_shifted;
        }
        if vgetq_lane_u64(cmp, 1) != 0 {
            length_array[base + 1] = (curr + 1) as u32 | dist_shifted;
        }

        curr += WIDTH;
    }
    curr
}

/// Length of the run of `in_[i-1]` starting at `i` (distance-1 match), returned
/// as an absolute end index in `in_`. Used by the `ML_RLE` fast path. Mirrors
/// ECT's `GetMatch(&in[i], &in[i-1], …)`.
fn run_end_dist1(in_: &[u8], i: usize, inend: usize) -> usize {
    let mut s = i;
    let mut m = i - 1;
    let safe = inend.saturating_sub(8);
    while s < safe {
        let a = u64::from_le_bytes(in_[s..s + 8].try_into().unwrap());
        let b = u64::from_le_bytes(in_[m..m + 8].try_into().unwrap());
        let x = a ^ b;
        if x != 0 {
            return s + (x.trailing_zeros() >> 3) as usize;
        }
        s += 8;
        m += 8;
    }
    while s < inend && in_[s] == in_[m] {
        s += 1;
        m += 1;
    }
    s
}

/// Forward DP pass, ECT `GetBestLengths` shape. For every byte `j` in
/// `[0, blocksize]`, `length_array[j]` receives the optimal packed
/// `len | (dist << 9)` to reach byte `j` from a previous byte (`dist == 0` for
/// a literal, encoded as the bare value `1`); `costs[j]` is that path's cost.
/// Returns `costs[blocksize]`.
///
/// The DP is driven by the LzFind binary-tree matchfinder's match frontier
/// (or its cached replay), relaxing every `(len, dist)` pair with ECT's
/// `+6.0` promise-pruning heuristic and its `ML_RLE` long-run fast path.
pub(crate) fn get_best_lengths<C: CostModel>(
    in_: &[u8],
    instart: usize,
    inend: usize,
    model: &C,
    length_array: &mut [u32],
    costs: &mut [f32],
    mut mode: Mode<'_>,
) -> f64 {
    if instart == inend {
        return 0.0;
    }

    let blocksize = inend - instart;
    let windowstart = instart.saturating_sub(ZOPFLI_WINDOW_SIZE);

    // Precompute the cost tables hoisted out of the inner loop. Kept in `f64`
    // (with the DP relaxation summed in `f64`, `costs[]` stored as `f32`) so the
    // parse tie-breaking matches stock zopfli's precision exactly — the BT
    // frontier then yields the same parse as the hash chain where the chain
    // wasn't capped, and a better one where it was.
    let mut litlentable = [0f64; 259];
    for (k, slot) in litlentable
        .iter_mut()
        .enumerate()
        .take(ZOPFLI_MAX_MATCH + 1)
        .skip(ZOPFLI_MIN_MATCH)
    {
        *slot = model.len_cost(k as u32);
    }
    let mut disttable = vec![0f64; ZOPFLI_WINDOW_SIZE];
    for (d, slot) in disttable.iter_mut().enumerate().skip(1) {
        *slot = model.dist_cost(d as u32);
    }
    let mut literals = [0f64; 256];
    for (b, slot) in literals.iter_mut().enumerate() {
        *slot = model.literal_cost(b as u8);
    }
    // Cost of one distance-1 max-match, used by the ML_RLE fast path.
    let symbolcost = litlentable[ZOPFLI_MAX_MATCH] + disttable[1];

    let large = ZOPFLI_LARGE_FLOAT as f32;
    for c in &mut costs[1..=blocksize] {
        *c = large;
    }
    costs[0] = 0.0;

    // Lower bound on the cost of any single length/distance symbol, used for
    // the lossless DP prune below (stock-zopfli `GetCostModelMinCost`): the
    // match cost is separable into `len_cost + dist_cost`, so the global
    // minimum is the min of each table.
    let min_len = litlentable[ZOPFLI_MIN_MATCH..=ZOPFLI_MAX_MATCH]
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let min_dist = disttable[1..].iter().copied().fold(f64::INFINITY, f64::min);
    let mincost = min_len + min_dist;

    // Matchfinder is only needed when we're actually searching (NoCache/Store).
    let mut mf = match mode {
        Mode::Replay(ref mut c) => {
            c.reset_read();
            None
        }
        Mode::Store(ref mut c) => {
            c.clear();
            Some(MatchFinder::new(in_, windowstart, instart, inend))
        }
        Mode::NoCache => Some(MatchFinder::new(in_, windowstart, instart, inend)),
    };

    let mut scratch = [0u16; MAX_MATCH_U16];
    let mut match_type_rle = false;

    let mut i = instart;
    while i < inend {
        let mut j = i - instart;

        // ML_RLE: inside a long distance-1 run, force a max-match at every
        // position and skip the matchfinder past the whole run. Exact shortcut
        // (a run's optimal parse is always max-matches at distance 1).
        if match_type_rle {
            let match_end = run_end_dist1(in_, i, inend);
            if match_end >= i + ZOPFLI_MAX_MATCH {
                let matchn = match_end - i - ZOPFLI_MAX_MATCH + 1;
                for _ in 0..matchn {
                    costs[j + ZOPFLI_MAX_MATCH] = (costs[j] as f64 + symbolcost) as f32;
                    length_array[j + ZOPFLI_MAX_MATCH] =
                        ZOPFLI_MAX_MATCH as u32 | (1u32 << DIST_SHIFT);
                    j += 1;
                }
                if let Some(mf) = mf.as_mut() {
                    mf.skip2(matchn);
                }
                i += matchn;
            }
            match_type_rle = false;
        }

        // Fetch this position's match frontier.
        let count = match &mut mode {
            Mode::NoCache => mf.as_mut().unwrap().get_matches(&mut scratch),
            Mode::Store(cache) => {
                let c = mf.as_mut().unwrap().get_matches(&mut scratch);
                cache.store(&scratch[..c]);
                c
            }
            Mode::Replay(cache) => cache.read_into(&mut scratch),
        };

        if count != 0 {
            let costj = costs[j] as f64;
            // A distance-1 max-length match means we're entering a run; arm the
            // ML_RLE fast path for the next position (in a run the nearest match
            // is dist 1 and already maxes out, so it is `scratch[0..2]`).
            if scratch[0] as usize == ZOPFLI_MAX_MATCH && scratch[1] == 1 {
                match_type_rle = true;
            }

            // Full relaxation over the binary-tree frontier. The strictly
            // increasing `(len, dist)` pairs encode `sublen[k]` exactly (for
            // `k` in `(prev_len, len]`, the closest distance is `dist`), so this
            // is stock-zopfli's optimal-parse relaxation — never worse than the
            // hash chain — but driven by the uncapped BT finder. The `mincost`
            // guard is a lossless skip (a slot already at the theoretical floor
            // can't be improved). Sum order matches stock zopfli exactly:
            // `(dist_cost + len_cost) + costs[j]`.
            let mincostaddcostj = mincost + costj;
            let mut curr = ZOPFLI_MIN_MATCH;
            let mut p = 0;
            while p < count {
                let len = scratch[p] as usize;
                let dist = scratch[p + 1] as usize;
                p += 2;
                let dcost = disttable[dist];
                relax_range(
                    &litlentable,
                    costs,
                    length_array,
                    j,
                    &mut curr,
                    len,
                    dcost,
                    costj,
                    (dist as u32) << DIST_SHIFT,
                    mincostaddcostj,
                );
            }
        }

        // Literal candidate. Sum order matches stock zopfli: `literal + costs[j]`.
        let new_cost = literals[in_[i] as usize] + costs[j] as f64;
        if new_cost < costs[j + 1] as f64 {
            costs[j + 1] = new_cost as f32;
            length_array[j + 1] = 1;
        }

        i += 1;
    }

    costs[blocksize] as f64
}

/// Walks `length_array` from the end back to 0, recording the picked packed
/// entries, then mirrors them into forward order in `path`.
pub(crate) fn trace_backwards(size: usize, length_array: &[u32], path: &mut Vec<u32>) {
    if size == 0 {
        return;
    }
    let mut index = size;
    loop {
        let e = length_array[index];
        path.push(e);
        let l = (e & LEN_MASK) as usize;
        debug_assert!(l <= index);
        debug_assert!(l <= ZOPFLI_MAX_MATCH);
        debug_assert!(l != 0);
        index -= l;
        if index == 0 {
            break;
        }
    }
    path.reverse();
}

/// Replays the packed `path` against the input, populating `store`. The
/// distance is read straight from each packed entry — no re-search — with
/// `verify_len_dist` kept as a debug safety check.
pub(crate) fn follow_path(in_: &[u8], instart: usize, path: &[u32], store: &mut LZ77Store<'_>) {
    let mut pos = instart;
    for &e in path {
        let length = (e & LEN_MASK) as u16;
        if length as usize >= ZOPFLI_MIN_MATCH {
            let dist = (e >> DIST_SHIFT) as u16;
            verify_len_dist(in_, pos, dist, length);
            store.store_lit_len_dist(length, dist, pos);
            pos += length as usize;
        } else {
            store.store_lit_len_dist(in_[pos] as u16, 0, pos);
            pos += 1;
        }
    }
}

/// One squeeze iteration: forward DP → trace → follow. Returns the DP cost.
/// The `path`, `length_array`, and `costs` scratch buffers are reused across
/// iterations by the caller; `mode` selects fresh-search / record / replay.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lz77_optimal_run<C: CostModel>(
    in_: &[u8],
    instart: usize,
    inend: usize,
    path: &mut Vec<u32>,
    length_array: &mut [u32],
    model: &C,
    store: &mut LZ77Store<'_>,
    costs: &mut [f32],
    mode: Mode<'_>,
) -> f64 {
    let cost = get_best_lengths(in_, instart, inend, model, length_array, costs, mode);
    path.clear();
    trace_backwards(inend - instart, length_array, path);
    follow_path(in_, instart, path, store);
    debug_assert!(cost < ZOPFLI_LARGE_FLOAT);
    cost
}

// ── Step 12: lz77_optimal / lz77_optimal_fixed ───────────────────────────────

/// Multi-iteration optimal squeeze. Each iteration uses the previous run's
/// histogram as the cost model; the cheapest run wins. Mirrors C
/// `ZopfliLZ77Optimal` literally — including the magic numbers `i > 5`,
/// the 1.0/0.5 weighted blend after the randomization kicks in, and the
/// `lastrandomstep == -1` activation gate.
pub fn lz77_optimal<'a>(
    s: &mut BlockState<'_>,
    in_: &'a [u8],
    instart: usize,
    inend: usize,
    numiterations: i32,
    store: &mut LZ77Store<'a>,
) {
    let numiterations = numiterations.max(1);
    let blocksize = inend - instart;
    let mut length_array = vec![0u32; blocksize + 1];
    let mut costs = vec![0f32; blocksize + 1];
    let mut path: Vec<u32> = Vec::new();
    // First iteration records the matchfinder's pairs; later iterations replay
    // them (same matches, new cost model).
    let mut cache = LzCache::new(blocksize);

    let mut currentstore = LZ77Store::new(in_);
    let mut h = ZopfliHash::new(ZOPFLI_WINDOW_SIZE);

    let mut beststats = SymbolStats::new();
    let mut laststats = SymbolStats::new();

    let mut bestcost = ZOPFLI_LARGE_FLOAT;
    let mut lastcost: f64 = 0.0;
    let mut ran_state = RanState::new();
    let mut lastrandomstep: i32 = -1;

    // Initial run: greedy parse → seed statistics.
    lz77_greedy(s, in_, instart, inend, &mut currentstore, &mut h);
    let mut stats = SymbolStats::from_store(&currentstore);

    for i in 0..numiterations {
        currentstore.reset();
        // Periodic real-Huffman re-anchor (ECT squeeze.c ~995-1019): at
        // iterations 9, 30, and the last iteration (numiterations>5), price
        // this iteration's DP against REAL RLE-optimized, length-limited
        // code lengths derived from the best frequencies found so far,
        // instead of the `calculate_entropy` proxy. See
        // `SymbolStats::apply_real_huffman_lengths` doc.
        if i == 9 || i == 30 || (i == numiterations - 1 && numiterations > 5) {
            stats.apply_real_huffman_lengths(&beststats);
        }
        let model = StatCost(&stats);
        let mode = if i == 0 {
            Mode::Store(&mut cache)
        } else {
            Mode::Replay(&mut cache)
        };
        lz77_optimal_run(
            in_,
            instart,
            inend,
            &mut path,
            &mut length_array,
            &model,
            &mut currentstore,
            &mut costs,
            mode,
        );
        let cost = calculate_block_size(&currentstore, 0, currentstore.size(), 2);
        if s.options.verbose_more != 0 || (s.options.verbose != 0 && cost < bestcost) {
            eprintln!("Iteration {}: {} bit", i, cost as i64);
        }
        if cost < bestcost {
            // Copy the run's output into the caller's store.
            store.reset();
            store.append_from(&currentstore);
            beststats.copy_from(&stats);
            bestcost = cost;
        }
        laststats.copy_from(&stats);
        stats.clear_freqs();
        stats = SymbolStats::from_store(&currentstore);
        if lastrandomstep != -1 {
            // Once randomness has kicked in, blend last + current to slow
            // convergence but improve final ratio. C uses an in-place
            // (`&stats, &laststats, &stats`) call; our `add_weighted` is
            // already in-place per the FAQ.
            stats.add_weighted(1.0, &laststats, 0.5);
            stats.calculate_statistics();
        }
        if i > 5 && cost == lastcost {
            stats.copy_from(&beststats);
            ran_state.randomize_stat_freqs(&mut stats);
            stats.calculate_statistics();
            lastrandomstep = i;
        }
        lastcost = cost;
    }

    // Extra seeds: the greedy seed above lands in a single basin, and zopfli's
    // iterated-price loop is a basin-preserving fixed point. Two failure modes
    // measured against the optimal-parse frontier: low-entropy data (DNA, runs)
    // gets stuck OVER-matching (greedy over-matches → literals priced high),
    // and structured/high-entropy data (CSV, binaries) gets stuck UNDER-matching
    // (greedy under-anchors matches). Re-run the same iterated loop from two
    // extra basin anchors and keep the global argmin by true block cost, so no
    // input regresses:
    //   • literal seed  → the literal-dominant basin (fixes DNA over-matching);
    //   • fixed-price seed → the match-heavy basin (fixes structured
    //     under-matching), mirroring the frontier's fixed-price iteration-0.
    // The match cache is already primed, so every iteration below is a cheap
    // replay.
    let literal_seed = SymbolStats::from_literals(in_, instart, inend);
    squeeze_from_seed(
        in_,
        instart,
        inend,
        numiterations,
        literal_seed,
        &mut cache,
        &mut path,
        &mut length_array,
        &mut costs,
        &mut currentstore,
        store,
        &mut bestcost,
    );

    // Fixed-price seed: one static-Huffman DP parse (replayed off the cache)
    // seeds a match-heavy histogram.
    currentstore.reset();
    lz77_optimal_run(
        in_,
        instart,
        inend,
        &mut path,
        &mut length_array,
        &FixedCost,
        &mut currentstore,
        &mut costs,
        Mode::Replay(&mut cache),
    );
    let fixed_cost = calculate_block_size(&currentstore, 0, currentstore.size(), 2);
    if fixed_cost < bestcost {
        store.reset();
        store.append_from(&currentstore);
        bestcost = fixed_cost;
    }
    let fixed_seed = SymbolStats::from_store(&currentstore);
    squeeze_from_seed(
        in_,
        instart,
        inend,
        numiterations,
        fixed_seed,
        &mut cache,
        &mut path,
        &mut length_array,
        &mut costs,
        &mut currentstore,
        store,
        &mut bestcost,
    );

    // Ultra post-loop refinement (ECT squeeze.c ~1076-1096, the `ultra1`
    // stage): re-squeeze the CURRENT global-best output against REAL
    // RLE-optimized, length-limited Huffman code lengths derived from its
    // own statistics (not the entropy proxy), replaying the already-primed
    // match cache. Repeat while a candidate is strictly cheaper, stopping
    // once the marginal improvement drops below ECT's ~80-bit threshold (or
    // the candidate stops improving at all). This is the same real-Huffman
    // idea as the periodic re-anchor above, but iterated to a fixed point
    // AFTER all three basin-seeded loops (greedy/literal/fixed) have
    // already settled — recovering the residual proxy-drift gap between
    // `calculate_entropy`'s idealized cost and what the tree emitter will
    // actually pay for the winning parse. Unconditional (not gated on
    // `--ultra`/high `-F`): each round is one cheap cache replay, and the
    // loop can never regress `store`/`bestcost` since a round only commits
    // when strictly cheaper by true block cost.
    loop {
        let best_stats = SymbolStats::from_store(store);
        let mut real_stats = best_stats.clone();
        real_stats.apply_real_huffman_lengths(&best_stats);
        currentstore.reset();
        lz77_optimal_run(
            in_,
            instart,
            inend,
            &mut path,
            &mut length_array,
            &StatCost(&real_stats),
            &mut currentstore,
            &mut costs,
            Mode::Replay(&mut cache),
        );
        let newcost = calculate_block_size(&currentstore, 0, currentstore.size(), 2);
        if newcost < bestcost {
            let improv = bestcost - newcost;
            bestcost = newcost;
            store.reset();
            store.append_from(&currentstore);
            if improv < 80.0 {
                break;
            }
        } else {
            break;
        }
    }
}

/// One iterated-price squeeze pass from a given `init` seed, replaying the
/// already-primed match `cache`. Writes the caller's `store`/`bestcost`
/// whenever a run beats the running global argmin (by true block cost), so
/// adding a seed can only improve the result, never regress it. Factored out
/// of `lz77_optimal` so the literal- and fixed-price basin anchors share one
/// implementation.
#[allow(clippy::too_many_arguments)]
fn squeeze_from_seed<'a>(
    in_: &'a [u8],
    instart: usize,
    inend: usize,
    numiterations: i32,
    mut stats: SymbolStats,
    cache: &mut LzCache,
    path: &mut Vec<u32>,
    length_array: &mut [u32],
    costs: &mut [f32],
    currentstore: &mut LZ77Store<'a>,
    store: &mut LZ77Store<'a>,
    bestcost: &mut f64,
) {
    let mut beststats = SymbolStats::new();
    let mut laststats = SymbolStats::new();
    let mut lastcost: f64 = 0.0;
    let mut ran_state = RanState::new();
    let mut lastrandomstep: i32 = -1;
    let mut seedbest = ZOPFLI_LARGE_FLOAT;
    for i in 0..numiterations {
        currentstore.reset();
        // Periodic real-Huffman re-anchor — see the identical gate in
        // `lz77_optimal`'s main loop and `SymbolStats::apply_real_huffman_lengths`.
        if i == 9 || i == 30 || (i == numiterations - 1 && numiterations > 5) {
            stats.apply_real_huffman_lengths(&beststats);
        }
        let model = StatCost(&stats);
        lz77_optimal_run(
            in_,
            instart,
            inend,
            path,
            length_array,
            &model,
            currentstore,
            costs,
            Mode::Replay(cache),
        );
        let cost = calculate_block_size(currentstore, 0, currentstore.size(), 2);
        if cost < seedbest {
            beststats.copy_from(&stats);
            seedbest = cost;
        }
        if cost < *bestcost {
            store.reset();
            store.append_from(currentstore);
            *bestcost = cost;
        }
        laststats.copy_from(&stats);
        stats.clear_freqs();
        stats = SymbolStats::from_store(currentstore);
        if lastrandomstep != -1 {
            stats.add_weighted(1.0, &laststats, 0.5);
            stats.calculate_statistics();
        }
        if i > 5 && cost == lastcost {
            stats.copy_from(&beststats);
            ran_state.randomize_stat_freqs(&mut stats);
            stats.calculate_statistics();
            lastrandomstep = i;
        }
        lastcost = cost;
    }
}

/// Single-shot squeeze under the fixed Huffman tree (btype=01). Mirrors
/// `ZopfliLZ77OptimalFixed`. No iteration; the fixed tree is known so
/// `FixedCost` is the optimal cost model.
pub fn lz77_optimal_fixed<'a>(
    in_: &'a [u8],
    instart: usize,
    inend: usize,
    store: &mut LZ77Store<'a>,
) {
    let blocksize = inend - instart;
    let mut length_array = vec![0u32; blocksize + 1];
    let mut costs = vec![0f32; blocksize + 1];
    let mut path: Vec<u32> = Vec::new();

    lz77_optimal_run(
        in_,
        instart,
        inend,
        &mut path,
        &mut length_array,
        &FixedCost,
        store,
        &mut costs,
        Mode::NoCache,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent 64-bit reference for the Marsaglia MWC. Computes each
    /// step in full-width integer math then narrows; if our wrapping-`u32`
    /// implementation disagrees, the test pinpoints which step diverged.
    /// This is genuinely independent (no `wrapping_*` ops, no shared code)
    /// even though it computes the same formula.
    fn mwc_reference(steps: usize) -> Vec<u32> {
        let mut m_w: u64 = 1;
        let mut m_z: u64 = 2;
        let mut out = Vec::with_capacity(steps);
        for _ in 0..steps {
            m_z = 36969 * (m_z & 0xffff) + (m_z >> 16);
            m_w = 18000 * (m_w & 0xffff) + (m_w >> 16);
            // 32-bit truncated combine.
            let v = (((m_z & 0xffff_ffff) << 16) + (m_w & 0xffff_ffff)) & 0xffff_ffff;
            out.push(v as u32);
        }
        out
    }

    #[test]
    fn ran_state_matches_64bit_reference() {
        let expected = mwc_reference(64);
        let mut r = RanState::new();
        for (i, &exp) in expected.iter().enumerate() {
            let got = r.next();
            assert_eq!(
                got, exp,
                "step {} mismatch: got 0x{:08x}, expected 0x{:08x}",
                i, got, exp
            );
        }
    }

    #[test]
    fn ran_state_progress() {
        // Smoke-test that successive `next` calls produce distinct values
        // (a stuck PRNG would silently break squeeze without this).
        let mut r = RanState::new();
        let a = r.next();
        let b = r.next();
        let c = r.next();
        assert!(a != b && b != c && a != c);
    }

    #[test]
    fn cost_fixed_literal_lo_lengths() {
        assert_eq!(cost_fixed(0, 0), 8.0);
        assert_eq!(cost_fixed(143, 0), 8.0);
        assert_eq!(cost_fixed(144, 0), 9.0);
        assert_eq!(cost_fixed(255, 0), 9.0);
    }

    #[test]
    fn cost_fixed_match() {
        // length=3, dist=1 → lsym=257 (≤279, +7), +5 dist + 0 dbits + 0 lbits
        assert_eq!(cost_fixed(3, 1), 12.0);
        // length=258, dist=32768 → lsym=285 (>279, +8), +5 dist + 13 dbits + 0 lbits
        assert_eq!(cost_fixed(258, 32_768), 8.0 + 5.0 + 13.0);
    }

    #[test]
    fn len_dist_cost_split_sums_to_cost() {
        // len_cost + dist_cost must equal the combined match cost for both
        // models (the DP relies on this decomposition).
        let f = FixedCost;
        for &(len, dist) in &[(3u32, 1u32), (10, 5), (258, 32_768), (128, 1234)] {
            assert!((f.len_cost(len) + f.dist_cost(dist) - f.cost(len, dist)).abs() < 1e-9);
        }
    }

    #[test]
    fn add_weighted_in_place_and_end_symbol() {
        let mut a = SymbolStats::new();
        let mut b = SymbolStats::new();
        a.litlens[10] = 100;
        a.dists[3] = 8;
        b.litlens[10] = 50;
        b.dists[3] = 4;
        a.add_weighted(0.5, &b, 0.5);
        // 100*0.5 + 50*0.5 = 75
        assert_eq!(a.litlens[10], 75);
        // 8*0.5 + 4*0.5 = 6
        assert_eq!(a.dists[3], 6);
        // End symbol must always be 1.
        assert_eq!(a.litlens[256], 1);
    }

    #[test]
    fn entropy_nonnegative() {
        let counts = vec![1usize, 2, 3, 4, 5, 6, 7, 8];
        let mut bl = vec![0.0f64; 8];
        calculate_entropy(&counts, &mut bl);
        for &b in &bl {
            assert!(b >= 0.0, "negative entropy {}", b);
        }
    }

    #[test]
    fn entropy_uniform_is_log2n() {
        // For n uniform symbols the entropy per symbol is log2(n).
        let n = 8;
        let counts = vec![1usize; n];
        let mut bl = vec![0.0f64; n];
        calculate_entropy(&counts, &mut bl);
        let expected = (n as f64).log2();
        for &b in &bl {
            assert!(
                (b - expected).abs() < 1e-9,
                "expected {} got {}",
                expected,
                b
            );
        }
    }
}
