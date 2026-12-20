//! Near-optimal parser (levels 10-12).
//!
//! Faithful transliteration of libdeflate's near-optimal compressor
//! (`vendor/libdeflate/lib/deflate_compress.c`):
//!   * `deflate_compress_near_optimal` (`:3592-3849`) — the driver: cache all
//!     matches for a block with the bt matchfinder, gather split/length stats,
//!     skip the interior of long matches, trigger block ends (max length / cache
//!     overflow / split heuristic), and rewind-on-split.
//!   * `deflate_find_min_cost_path` (`:3327-3399`) — the backward min-cost-path
//!     DP over the cached matches, using the smallest offset available for each
//!     length (the vendor heuristic that relies on the match list being sorted
//!     by strictly-increasing length and non-decreasing offset).
//!   * `deflate_optimize_and_flush_block` (`:3416-3530`) — iterative refinement:
//!     seed costs, repeatedly find the path and re-cost from the resulting
//!     Huffman codes until the true (whole-bit) cost stops improving, and choose
//!     the cheapest of the optimized dynamic path, an only-literals block, and
//!     (for small blocks) a static-Huffman-optimized path.
//!
//! Bridge to the shared substrate: rather than re-porting `deflate_flush_block`,
//! the chosen min-cost path is walked into the substrate's [`super::Sink`] and
//! handed to [`super::emit_block`], which independently emits the cheapest of a
//! stored / static / dynamic coding of that exact token stream — the same
//! final decision `deflate_flush_block` makes. The near-optimal work (which
//! *path* to code) is the DP's; the coding choice is emit_block's.

use super::super::bitstream::BitWriter;
use super::super::block_split::{BlockSplitStats, NUM_OBSERVATION_TYPES};
use super::super::costs::{
    set_initial_costs, DeflateCosts, OffsetSlotFull, BIT_COST, OPTIMUM_LEN_MASK,
    OPTIMUM_OFFSET_SHIFT,
};
use super::super::encode_types::HeaderBudget;
use super::super::huffman::{
    build_dynamic_header, make_huffman_code_into, CodeScratch, HeaderScratch, HuffmanCode,
};
use super::super::level::LevelParams;
use super::super::matchfinder::bt::{LzMatch, BT_MATCHFINDER_REQUIRED_NBYTES, WINDOW_SIZE};
use super::super::matchfinder::NearOptFill;
use super::super::tables::{
    length_slot, DEFLATE_END_OF_BLOCK, DEFLATE_FIRST_LEN_SYM, DEFLATE_MAX_MATCH_LEN,
    DEFLATE_MIN_MATCH_LEN, DEFLATE_NUM_LITLEN_SYMS, DEFLATE_NUM_OFFSET_SYMS, LENGTH_EXTRA_BITS,
    MAX_LITLEN_CODEWORD_LEN, MAX_OFFSET_CODEWORD_LEN, OFFSET_EXTRA_BITS,
};
use super::{
    adjust_max_and_nice_len, calculate_min_match_len, choose_max_block_end, emit_block, Sink,
    StaticCodes,
};

const MIN_MATCH_LEN: u32 = DEFLATE_MIN_MATCH_LEN;
const MAX_MATCH_LEN: u32 = DEFLATE_MAX_MATCH_LEN;
const NUM_LEN_SLOTS: usize = 29;

/// `MAX_MATCHES_PER_POS` (`:177-178`).
const MAX_MATCHES_PER_POS: usize = (MAX_MATCH_LEN - MIN_MATCH_LEN + 1) as usize;
/// `MATCH_CACHE_LENGTH = SOFT_MAX_BLOCK_LENGTH * 5` (`:158`).
const MATCH_CACHE_LENGTH: usize = 300_000 * 5;
/// Total cached-match slots incl. worst-case overflow slop (`:571-573`).
const MATCH_CACHE_TOTAL: usize =
    MATCH_CACHE_LENGTH + MAX_MATCHES_PER_POS + (MAX_MATCH_LEN as usize - 1);
/// `MAX_BLOCK_LENGTH` (`:188-190`).
const MAX_BLOCK_LENGTH: usize = {
    let a = 300_000 + 5_000 - 1;
    let b = 300_000 + 1 + MAX_MATCH_LEN as usize;
    if a > b {
        a
    } else {
        b
    }
};
/// `optimum_nodes` length (`:583-584`).
const OPTIMUM_NODES_LEN: usize = MAX_BLOCK_LENGTH + 1;

/// The dense offset → offset-slot map helpers for the NEON items adder
/// (`item = item_base + lane`) — see `len_step8_neon`.
#[cfg(target_arch = "aarch64")]
static LANE_IDX_0123: [u32; 4] = [0, 1, 2, 3];
#[cfg(target_arch = "aarch64")]
static LANE_IDX_4567: [u32; 4] = [4, 5, 6, 7];

/// The min-cost-path result for one pass: the chosen path's symbol
/// frequencies. The Huffman codes built from those frequencies
/// (`deflate_make_huffman_codes`) are written into the Optimizer's pre-owned
/// scratch pairs — [`Optimizer::pass_litcode`] / [`Optimizer::pass_offcode`]
/// for the DP passes and recovery tail, [`Optimizer::only_lits_litcode`] /
/// [`Optimizer::only_lits_offcode`] for the (a) candidate — see Lever C.
struct PathFreqs {
    litlen_freqs: [u32; DEFLATE_NUM_LITLEN_SYMS],
    offset_freqs: [u32; DEFLATE_NUM_OFFSET_SYMS],
}

/// Everything the DP / flush phase needs (the fill matchfinder — production
/// bt, or the d3 chain gather under `near-opt-d3-probe` — lives separately in
/// [`run`] so it can write into `match_cache` without aliasing).
struct Optimizer {
    match_cache: Vec<LzMatch>,
    /// The DP graph (`optimum_nodes`, vendor `:417-434`) in SoA form — Lever C,
    /// node-SoA: `node_costs` is the `cost_to_end` column ONLY, contiguous, so
    /// the aarch64 len-scan (`len_step8_neon`) streams it with plain
    /// `vld1q_u32` loads; pre-#457-layout the scan's `vld2q_u32` deinterleave
    /// also loaded the discarded `item` half of every node it touched. The two
    /// columns are the same length by construction (`OPTIMUM_NODES_LEN`); the
    /// DP writes both of them at every node it visits (`0..=block_length`), and
    /// every reader's bounds argument (`find_min_cost_path`'s soundness
    /// invariant, `tally_and_build_codes`'s path walk) holds per column exactly
    /// as it held on the packed arrays.
    node_costs: Vec<u32>,
    node_items: Vec<u32>,
    costs: DeflateCosts,
    costs_saved: DeflateCosts,
    offset_slot_full: OffsetSlotFull,
    /// Merged approximate greedy match-length histogram (`match_len_freqs`).
    match_len_freqs: Vec<u32>,
    /// Per-block sequence sink, reused across blocks via `begin()` (which
    /// `.clear()`s `seqs` without dropping its capacity) instead of being
    /// reconstructed fresh per block. A brand-new `Sink::new()` per block
    /// forces `seqs` to regrow from empty every time — DHAT on the L10
    /// bin6/parquet corpora showed this as the #1-by-count allocation site
    /// (`push_seq`, thousands of allocs, one growth spurt per block).
    sink: Sink,
    /// `build_dynamic_header`'s scratch buffers (see `HeaderScratch`'s doc
    /// comment), reused the same way `sink` is: `compute_true_cost` calls
    /// `build_dynamic_header` 2-4x per block (once per refinement pass) plus
    /// once more in `optimize_and_flush`'s final emit, so a fresh `Vec` per
    /// call was the same waste class as the pre-fix `sink`.
    header_scratch: HeaderScratch,
    /// Lever A (near-opt DP fast path): the `.item` snapshot of the
    /// static-Huffman DP (branch (b)), taken right where (b) restores
    /// `costs_saved`, and restored by the "(d) static block is cheapest"
    /// recovery branch instead of RE-RUNNING `find_min_cost_path` under
    /// identical costs (the re-run reads only `costs` + `match_cache` + the
    /// pinned sentinel costs — all unchanged since (b) — so it was a pure
    /// re-derivation; the copy-back is byte-exact, sha-verified on the
    /// corpus / 34-member / tabular cells). Pre-sized `[0; OPTIMUM_NODES_LEN]`;
    /// only `[..block_length]` is ever touched.
    path_items_static: Vec<u32>,
    /// Lever A: the `.item` snapshot of the best dynamic pass, taken at the
    /// exact statement where `costs_saved` is cloned in the refinement loop,
    /// restored by the "(d) the final pass regressed" recovery branch — same
    /// byte-exactness argument as `path_items_static` (under the restored
    /// `costs_saved`, the re-run was deterministic and only re-produced these
    /// items + the same codes, whose `set_from_codes` already holds in
    /// `self.costs`).
    path_items_best: Vec<u32>,
    code_scratch: CodeScratch,
    /// Lever C: pre-owned codes for the DP tail's per-pass builds.
    ///
    /// ## Receipt block (lever arms)
    ///
    /// Before this lever, `tally_and_build_codes` handed its freqs to the
    /// ALLOCATING `make_huffman_code`, which built a fresh `lens` + `codewords`
    /// `Vec` pair per code — four fresh `Vec`s per call, one pair of
    /// calls per refinement pass, per recovery tail, per block, once more for
    /// the (a) only-literals candidate. libdeflate's discipline is a FIXED
    /// `c->codes` array inside the compressor
    /// (vendor/libdeflate/lib/deflate_compress.c `:1414-1429`,
    /// `deflate_make_huffman_codes` writing `codes->lens.*` + `codes->codewords.*`
    /// in place, never reallocated). The `&mut`-params form already ran
    /// through `make_huffman_code_into` (huffman/fast.rs) — the same arithmetic,
    /// clear+resize over CALLER-OWNED buffers — which existed for the final
    /// emit's `emit_block(... &mut self.code_scratch ...)` but was bypassed by
    /// this module's per-pass tail.
    ///
    /// The lever arm: `tally_and_build_codes` and the (a) candidate call
    /// [`build_code_pair`], which routes through `make_huffman_code_into` into
    /// THESE buffers instead of handing fresh `Vec`s to the allocator. The
    /// arithmetic is unchanged (same tree, same codewords — `make_huffman_code`
    /// is a thin allocating wrapper around `make_huffman_code_into`), so the
    /// output stream is byte-exact by construction, and the anatomy counter
    /// `huffman_make_code_calls` counts builds INSIDE `make_huffman_code_into`,
    /// so every pinned call count holds exactly (no pin may move).
    ///
    /// Allocation shape: `Vec` fields here (`HuffmanCode::default` = empty)
    /// allocate only on the FIRST `resize` of each buffer and are reused for
    /// the parser's lifetime after that — per-pass/per-block heap traffic from
    /// this module drops to zero in steady state. (Startup anatomy note: the
    /// pinned 1-byte counters don't see these buffers at all — `alloc_events`
    /// pins the named `Vec::with_capacity` sites in `deflate/mod.rs` +
    /// `header.rs`, and the renamed harness counters see no change of call
    /// count — so the post-#457 `1byte:L9:T4 = 14` pin cannot move.)
    pass_litcode: HuffmanCode,
    pass_offcode: HuffmanCode,
    /// Lever C: same pre-owned-scratch discipline for the (a) only-literals
    /// candidate. SEPARATE pair from `pass_*` because the only-literals
    /// candidate's costs must survive the refinement loop: branch (d)'s
    /// `set_from_codes` re-reads these lens AFTER every pass has overwritten
    /// `pass_*`. (Same four-`Vec`-per-pass starting point, same fix.)
    only_lits_litcode: HuffmanCode,
    only_lits_offcode: HuffmanCode,
}

impl Optimizer {
    fn new(budget: HeaderBudget) -> Self {
        Optimizer {
            match_cache: vec![LzMatch::default(); MATCH_CACHE_TOTAL],
            node_costs: vec![0u32; OPTIMUM_NODES_LEN],
            node_items: vec![0u32; OPTIMUM_NODES_LEN],
            costs: DeflateCosts::default(),
            costs_saved: DeflateCosts::default(),
            offset_slot_full: OffsetSlotFull::new(),
            match_len_freqs: vec![0u32; MAX_MATCH_LEN as usize + 1],
            sink: Sink::new(),
            header_scratch: HeaderScratch::new(),
            path_items_static: vec![0u32; OPTIMUM_NODES_LEN],
            path_items_best: vec![0u32; OPTIMUM_NODES_LEN],
            code_scratch: CodeScratch {
                budget,
                ..Default::default()
            },
            pass_litcode: HuffmanCode::default(),
            pass_offcode: HuffmanCode::default(),
            only_lits_litcode: HuffmanCode::default(),
            only_lits_offcode: HuffmanCode::default(),
        }
    }

    /// Lever B: one 8-lane step of the near-opt DP's len-step min-scan
    /// (`find_min_cost_path`'s inner loop, `vendor/libdeflate`'s
    /// `deflate_find_min_cost_path`). Processes the lengths `len ..= len+7` of a
    /// SINGLE match under its `offset`, returning the block's (cost, item) pair
    /// — the caller folds it into the scalar running best with a strict `<`.
    ///
    /// ## Exactness of the tie-break (the fold-over contract)
    ///
    /// The scalar loop keeps the first candidate reaching a cost: `cost_to_end <
    /// best_cost` is strict, and lens arrive ascending (first across matches,
    /// then ascending within a match), so equal costs always keep the SMALLER len.
    /// Blocks here never cross a match (each `m` is scanned alone), so all eight
    /// candidates share one `offset`. Packaging cost and item as
    /// `((u64)cost << 32) | item` with `item == (offset << OPTIMUM_OFFSET_SHIFT)
    /// | len_abs` makes a plain u64 min encode EXACTLY (min cost, then smallest
    /// len among ties) — `item` values within the block are strictly increasing
    /// with lane index because `(offset << SHIFT) + len + k == itembase + k`
    /// stays under the 9-bit length field (`len + 7 <= 258 < 512`).
    ///
    /// ## Safety (as compared to the scalar path's invariant doc)
    ///
    /// All eight `costs.length[len+k]` reads and eight
    /// `node_costs[node+len+k]` reads stay within the same bounds the scalar
    /// iteration asserted (`len+7 <= m.length <= MAX_MATCH_LEN` bounds the
    /// length table; the caller's `hi = min(block_length-1 + MAX_MATCH_LEN,
    /// ...)` pin covers `node + len + 7`). Lever C's node-SoA split makes the
    /// cost column a standalone `u32` array at element stride 4, so the scan
    /// reads ONLY that column (`vld1q_u32`, contiguous; the pre-split
    /// `vld2q_u32` deinterleave additionally loaded the discarded `item` half
    /// of each node); the candidate `item`s are computed arithmetically below,
    /// never loaded — `offset_cost` is already in registers. A read of state
    /// the caller owns.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn len_step8_neon(
        costs_length_ptr: *const u32,
        node_costs_ptr: *const u32,
        len: usize,
        node: usize,
        offset: u32,
        offset_cost: u32,
    ) -> (u32, u32) {
        use core::arch::aarch64::{
            uint32x4_t, vaddq_u32, vbslq_u32, vcgtq_u64, vdupq_n_u32, vgetq_lane_u64, vld1q_u32,
            vreinterpretq_u32_u64, vreinterpretq_u64_u32, vzip1q_u32, vzip2q_u32,
        };

        let off_bc = vdupq_n_u32(offset_cost);
        // Length costs for the 8 lens: `costs.length` is contiguous.
        let lc0 = unsafe { vld1q_u32(costs_length_ptr.add(len)) };
        let lc1 = unsafe { vld1q_u32(costs_length_ptr.add(len + 4)) };
        // Node costs: the SoA cost column (Lever C) is contiguous at stride 4
        // bytes — two plain vector loads, no deinterleave, and the item column
        // is not touched by this scan at all.
        let nc0 = unsafe { vld1q_u32(node_costs_ptr.add(node + len)) };
        let nc1 = unsafe { vld1q_u32(node_costs_ptr.add(node + len + 4)) };
        let c0 = vaddq_u32(vaddq_u32(off_bc, lc0), nc0);
        let c1 = vaddq_u32(vaddq_u32(off_bc, lc1), nc1);

        // Candidate items: item_k = item_base + k (exact under OPTIMUM_LEN_MASK).
        let item_base = (offset << OPTIMUM_OFFSET_SHIFT) | len as u32;
        let it0: uint32x4_t = vaddq_u32(vdupq_n_u32(item_base), unsafe {
            vld1q_u32(LANE_IDX_0123.as_ptr())
        });
        let it1: uint32x4_t = vaddq_u32(vdupq_n_u32(item_base), unsafe {
            vld1q_u32(LANE_IDX_4567.as_ptr())
        });

        // Pack (cost, item) into u64 lanes (item in the LOW half so `<` reads
        // cost-first) and fold lane pairs: zip(it, c) → {lane0, lane1} pairs.
        let p01 = vreinterpretq_u64_u32(vzip1q_u32(it0, c0));
        let p23 = vreinterpretq_u64_u32(vzip2q_u32(it0, c0));
        let p45 = vreinterpretq_u64_u32(vzip1q_u32(it1, c1));
        let p67 = vreinterpretq_u64_u32(vzip2q_u32(it1, c1));

        // Bitwise select (u64 lanes via u32 view — vbslq has no u64 form, and
        // the mask is all-ones-per-64-lane, so it is the same select).
        let min_0415 = {
            let mask = vcgtq_u64(p01, p45); // true iff p45 strictly smaller
            vreinterpretq_u64_u32(vbslq_u32(
                vreinterpretq_u32_u64(mask),
                vreinterpretq_u32_u64(p45),
                vreinterpretq_u32_u64(p01),
            ))
        };
        let min_2637 = {
            let mask = vcgtq_u64(p23, p67);
            vreinterpretq_u64_u32(vbslq_u32(
                vreinterpretq_u32_u64(mask),
                vreinterpretq_u32_u64(p67),
                vreinterpretq_u32_u64(p23),
            ))
        };
        // Horizontal fold: plain min of the packed u64 values is the exact
        // lexicographic winner (ties pick the smaller item == smaller len).
        let a = vgetq_lane_u64(min_0415, 0);
        let b = vgetq_lane_u64(min_0415, 1);
        let c = vgetq_lane_u64(min_2637, 0);
        let d = vgetq_lane_u64(min_2637, 1);
        let v = a.min(b).min(c).min(d);
        ((v >> 32) as u32, v as u32)
    }

    /// `deflate_find_min_cost_path` (`:3327-3399`): backward DP filling
    /// `node_costs`/`node_items` over `[0..=block_length]`, then tally the
    /// resulting path into symbol frequencies and build the Huffman codes into
    /// the pre-owned `pass_*` scratch pair (Lever C).
    ///
    /// `cache_end` is the index one past the block's last position header in
    /// `match_cache` (the C `cache_ptr`). The costs at `block_length+1 ..` must
    /// already be pinned to `0x8000_0000` by the caller.
    ///
    /// ## Soundness invariant (unchecked-index hot loop)
    ///
    /// The body below drops Rust's bounds checks to match libdeflate's C
    /// codegen (measured: ~21-23% of this function's excess instruction count
    /// vs `deflate_find_min_cost_path` at L10-12 is inlined
    /// `core::slice::index` panic-path overhead). Every elided check is
    /// discharged by construction, same as the `hc.rs` matchfinder hot loop:
    ///  * **`cptr` walks `match_cache` backward.** It starts at `cache_end
    ///    <= match_cache.len()` and only decreases (by 1 per node, and by
    ///    `num_matches` when rewound to `first`), always landing on a header
    ///    or match slot the FORWARD pass already wrote contiguously below
    ///    `cache_end` — so `cptr`/`mi` stay in `0..match_cache.len()`.
    ///  * **`node` walks the node columns backward**, from `block_length` down
    ///    to `0` — Lever C keeps the graph as two parallel `OPTIMUM_NODES_LEN`
    ///    columns (`node_costs`, `node_items`), every node index valid in BOTH.
    ///    `node+1` and `node+len` (`len <= m.length <= MAX_MATCH_LEN`)
    ///    stay `<= hi < node_costs.len() == node_items.len() == OPTIMUM_NODES_LEN`
    ///    because the caller (`optimize_and_flush`) pins `node_costs[block_length..=hi]`
    ///    (`hi = min(block_length-1+MAX_MATCH_LEN, OPTIMUM_NODES_LEN-1)`)
    ///    before calling — the exact invariant the checked code already
    ///    relied on to read sentinel costs past the block end.
    ///  * **`literal`** is a cache-header byte (`buf[pos] as u16` widened to
    ///    `u32`), so always `< 256 == costs.literal.len()`.
    ///  * **`len`** ranges `MIN_MATCH_LEN..=m.length` with `m.length <=
    ///    MAX_MATCH_LEN`, so always `< costs.length.len() ==
    ///    MAX_MATCH_LEN+1`.
    ///  * **`offset_slot`** comes from `OffsetSlotFull::slot_unchecked`,
    ///    itself bound to `offset in 1..=MAX_MATCH_OFFSET`, and the map only
    ///    ever emits the 30 real slots, so `< 32 == costs.offset_slot.len()`.
    fn find_min_cost_path(&mut self, block_length: usize, cache_end: usize) -> PathFreqs {
        let mut node = block_length;
        self.node_costs[node] = 0;
        let mut cptr = cache_end;

        loop {
            node -= 1;
            cptr -= 1;
            // SAFETY: see the soundness invariant above (`cptr` bound).
            debug_assert!(cptr < self.match_cache.len());
            let header = unsafe { *self.match_cache.get_unchecked(cptr) };
            let num_matches = header.length as usize;
            let literal = header.offset as u32;

            // A literal is always available.
            // SAFETY: `literal < 256`; `node + 1 <= hi < node_costs.len()` ==
            // `node_items.len()` (invariant above).
            debug_assert!((literal as usize) < self.costs.literal.len());
            debug_assert!(node + 1 < self.node_costs.len());
            let mut best_cost = unsafe {
                self.costs
                    .literal
                    .get_unchecked(literal as usize)
                    .wrapping_add(*self.node_costs.get_unchecked(node + 1))
            };
            let mut best_item = (literal << OPTIMUM_OFFSET_SHIFT) | 1;

            if num_matches != 0 {
                let first = cptr - num_matches;
                let mut mi = first;
                let mut len = MIN_MATCH_LEN as usize;
                loop {
                    // SAFETY: `mi < cptr <= match_cache.len()` (invariant above).
                    debug_assert!(mi < self.match_cache.len());
                    let m = unsafe { *self.match_cache.get_unchecked(mi) };
                    let offset = m.offset as u32;
                    // SAFETY: `offset` is a valid DEFLATE match offset
                    // (`1..=MAX_MATCH_OFFSET`) — see `slot_unchecked`'s own
                    // debug_assert.
                    let offset_slot = unsafe { self.offset_slot_full.slot_unchecked(offset) };
                    debug_assert!(offset_slot < self.costs.offset_slot.len());
                    let offset_cost = unsafe { *self.costs.offset_slot.get_unchecked(offset_slot) };
                    // Lever B (NEON len-step min-scan): the match's new lens
                    // arrive in strictly-increasing order (the cache layout
                    // contract — matches sorted by strictly-increasing
                    // length), so an 8-lane SIMD pass over them can fold the
                    // scalar's strict-`<` smallest-len-win discipline exactly:
                    // within one match every candidate shares `offset`, so
                    // packed (cost, item) keys order ties by item == len and
                    // a plain min reproduces "first candidate wins"; blocks
                    // never straddle matches, and the shipped scalar
                    // threshold takes over across matches. aarch64 only; the
                    // scalar loop below is compiled unchanged elsewhere.
                    #[cfg(target_arch = "aarch64")]
                    while len + 8 <= m.length as usize + 1 {
                        // SAFETY: `len + 7 <= m.length <= MAX_MATCH_LEN` so
                        // `costs.length.len()` bounds the 8-load, and
                        // `node + len + 7 <= hi` holds by the caller's pin
                        // (same invariant the scalar iteration relies on) —
                        // `node_costs.len() == OPTIMUM_NODES_LEN` bounds the
                        // SoA cost-column 8-load identically.
                        let (blk_cost, blk_item) = unsafe {
                            Self::len_step8_neon(
                                self.costs.length.as_ptr(),
                                self.node_costs.as_ptr(),
                                len,
                                node,
                                offset,
                                offset_cost,
                            )
                        };
                        if blk_cost < best_cost {
                            best_cost = blk_cost;
                            best_item = blk_item;
                        }
                        len += 8;
                    }
                    if len <= m.length as usize {
                        loop {
                            // SAFETY: `len <= m.length <= MAX_MATCH_LEN` and
                            // `node + len <= hi < node_costs.len()` (invariant
                            // above).
                            debug_assert!(len < self.costs.length.len());
                            debug_assert!(node + len < self.node_costs.len());
                            let cost_to_end = offset_cost
                                .wrapping_add(unsafe { *self.costs.length.get_unchecked(len) })
                                .wrapping_add(unsafe {
                                    *self.node_costs.get_unchecked(node + len)
                                });
                            if cost_to_end < best_cost {
                                best_cost = cost_to_end;
                                best_item = (len as u32) | (offset << OPTIMUM_OFFSET_SHIFT);
                            }
                            len += 1;
                            if len > m.length as usize {
                                break;
                            }
                        }
                    }
                    mi += 1;
                    if mi == cptr {
                        break;
                    }
                }
                cptr = first;
            }

            // SAFETY: `node < node_costs.len() == node_items.len()` (invariant
            // above).
            debug_assert!(node < self.node_costs.len());
            debug_assert!(node < self.node_items.len());
            unsafe {
                *self.node_costs.get_unchecked_mut(node) = best_cost;
                *self.node_items.get_unchecked_mut(node) = best_item;
            }
            if node == 0 {
                break;
            }
        }

        self.tally_and_build_codes(block_length)
    }

    /// `deflate_tally_item_list` (`:2843-2868`) + `deflate_make_huffman_codes`.
    ///
    /// ## Soundness invariant (unchecked-index path walk)
    ///
    /// Same DP-output invariants `find_min_cost_path` already established, walked
    /// forward instead of backward:
    ///  * **`node`** only ever holds a value `< block_length` at the point it
    ///    indexes the item column — the loop reads `node_items[node]`, then
    ///    advances `node += length` and breaks IMMEDIATELY if that lands exactly
    ///    on `block_length` (a chosen path always partitions `0..block_length`
    ///    exactly, per the DP), so `node < block_length <= MAX_BLOCK_LENGTH <
    ///    node_items.len() == OPTIMUM_NODES_LEN` on every read.
    ///  * **`hi` as a literal byte** (`length == 1`) is always `< 256 ==
    ///    litlen_freqs.len()` by the DP's own encoding (`best_item = (literal <<
    ///    SHIFT) | 1` with `literal < 256`, `find_min_cost_path`).
    ///  * **`hi` as a match offset** (`length != 1`) is a valid DEFLATE offset,
    ///    so `offset_slot_full.slot_unchecked(hi)` is sound (same contract as
    ///    its other call site).
    ///  * **`length`** is `MIN_MATCH_LEN..=MAX_MATCH_LEN`, so `length_slot`
    ///    returns `< NUM_LEN_SLOTS` and `DEFLATE_FIRST_LEN_SYM + ls <= 257 + 28
    ///    == 285 < 288 == litlen_freqs.len()`.
    fn tally_and_build_codes(&mut self, block_length: usize) -> PathFreqs {
        let mut litlen_freqs = [0u32; DEFLATE_NUM_LITLEN_SYMS];
        let mut offset_freqs = [0u32; DEFLATE_NUM_OFFSET_SYMS];

        let mut node = 0usize;
        loop {
            debug_assert!(node < self.node_items.len());
            let item = unsafe { *self.node_items.get_unchecked(node) };
            let length = (item & OPTIMUM_LEN_MASK) as usize;
            let hi = item >> OPTIMUM_OFFSET_SHIFT;
            if length == 1 {
                debug_assert!((hi as usize) < litlen_freqs.len());
                unsafe {
                    *litlen_freqs.get_unchecked_mut(hi as usize) += 1;
                }
            } else {
                let ls = length_slot(length as u32) as usize;
                debug_assert!(DEFLATE_FIRST_LEN_SYM + ls < litlen_freqs.len());
                unsafe {
                    *litlen_freqs.get_unchecked_mut(DEFLATE_FIRST_LEN_SYM + ls) += 1;
                }
                // SAFETY: `hi` is a valid DEFLATE match offset here (same
                // contract as `slot_unchecked`'s other call site).
                let slot = unsafe { self.offset_slot_full.slot_unchecked(hi) };
                debug_assert!(slot < offset_freqs.len());
                unsafe {
                    *offset_freqs.get_unchecked_mut(slot) += 1;
                }
            }
            node += length;
            if node == block_length {
                break;
            }
        }
        litlen_freqs[DEFLATE_END_OF_BLOCK] += 1;

        build_code_pair(
            &litlen_freqs,
            &offset_freqs,
            &mut self.pass_litcode,
            &mut self.pass_offcode,
        );
        PathFreqs {
            litlen_freqs,
            offset_freqs,
        }
    }

    /// `deflate_compute_true_cost` (`:2889-2921`): exact whole-bit cost of the
    /// block if the tallied path were coded with the built Huffman codes. The
    /// codes are identified by their length columns — the pre-owned scratch
    /// pair the caller just wrote (`pass_*` per DP pass and recovery tail,
    /// `only_lits_*` for branch (a)) — passing them keeps this reader agnostic
    /// to WHICH scratch pair holds the code.
    ///
    /// (A free fn, not a method: the callers pass disjoint field borrows of
    /// `self` (`lens` from one scratch field + `&mut self.header_scratch`),
    /// which a `&mut self` receiver would lock out.)
    fn compute_true_cost(
        freqs: &PathFreqs,
        lit_lens: &[u8],
        off_lens: &[u8],
        header_scratch: &mut HeaderScratch,
    ) -> u32 {
        let header = build_dynamic_header(lit_lens, off_lens, header_scratch);
        let mut cost: u64 = header.header_bits();

        for sym in 0..DEFLATE_FIRST_LEN_SYM {
            cost += freqs.litlen_freqs[sym] as u64 * lit_lens[sym] as u64;
        }
        for slot in 0..NUM_LEN_SLOTS {
            let sym = DEFLATE_FIRST_LEN_SYM + slot;
            cost += freqs.litlen_freqs[sym] as u64
                * (lit_lens[sym] as u64 + LENGTH_EXTRA_BITS[slot] as u64);
        }
        for slot in 0..OFFSET_EXTRA_BITS.len() {
            cost += freqs.offset_freqs[slot] as u64
                * (off_lens[slot] as u64 + OFFSET_EXTRA_BITS[slot] as u64);
        }
        cost as u32
    }

    /// `deflate_choose_all_literals`: frequencies for an all-literal block +
    /// their code pair, into the pre-owned `only_lits_*` scratch (Lever C —
    /// this was `build_all_literals_codes` handing a fresh owned pair to every
    /// block; see [`build_code_pair`]'s receipt). The offset alphabet is
    /// unused and its code gets exactly the two 1-bit padding codewords.
    fn build_only_literals_codes(&mut self, block: &[u8]) -> PathFreqs {
        let mut litlen_freqs = [0u32; DEFLATE_NUM_LITLEN_SYMS];
        for &b in block {
            litlen_freqs[b as usize] += 1;
        }
        litlen_freqs[DEFLATE_END_OF_BLOCK] += 1;
        let offset_freqs = [0u32; DEFLATE_NUM_OFFSET_SYMS];
        build_code_pair(
            &litlen_freqs,
            &offset_freqs,
            &mut self.only_lits_litcode,
            &mut self.only_lits_offcode,
        );
        PathFreqs {
            litlen_freqs,
            offset_freqs,
        }
    }

    /// `deflate_optimize_and_flush_block` (`:3416-3530`). Chooses the token path
    /// and emits the block via [`emit_block`]. Returns whether the "only
    /// literals" strategy was used (feeds the next block's min-len heuristic).
    #[allow(clippy::too_many_arguments)]
    fn optimize_and_flush(
        &mut self,
        buf: &[u8],
        block_begin: usize,
        block_length: usize,
        cache_end: usize,
        is_first: bool,
        is_final: bool,
        params: &LevelParams,
        statics: &StaticCodes,
        split_stats: &BlockSplitStats,
        prev_observations: &[u32; NUM_OBSERVATION_TYPES],
        prev_num_observations: u32,
        bw: &mut BitWriter,
        // [flipsafe] the fp-settle observer (feature `near-opt-parallel-flush`;
        // serial arms pass `None` — zero change). Called ONCE, right after the
        // FIRST refinement pass's true cost exists, with `(fp, only_lits)` =
        // (that first pass's true cost, branch (a)'s candidate cost). The
        // fp-soundness contract lives on `POISON_SETTLES` in the
        // `parallel_flush` module below.
        #[cfg(feature = "near-opt-parallel-flush")] mut first_pass_observer: Option<
            &mut (dyn FnMut(u32, u32) + '_),
        >,
    ) -> bool {
        let block = &buf[block_begin..block_begin + block_length];
        let np = &params.near_optimal;

        // (a) only-literals candidate. Lever C: the codes are built into the
        // pre-owned `only_lits_*` scratch pair (a SEPARATE pair from `pass_*`
        // — branch (d) re-reads these lens below, after every pass has
        // overwritten the pass pair).
        let only_lits_freqs = self.build_only_literals_codes(block);
        let only_lits_cost = Self::compute_true_cost(
            &only_lits_freqs,
            &self.only_lits_litcode.lens,
            &self.only_lits_offcode.lens,
            &mut self.header_scratch,
        );

        // Pin the costs past the block end so a match cannot extend past it.
        let hi = (block_length - 1 + MAX_MATCH_LEN as usize).min(self.node_costs.len() - 1);
        for i in block_length..=hi {
            self.node_costs[i] = 0x8000_0000;
        }

        // (b) static-Huffman-optimized candidate (small blocks only).
        let mut static_cost = u32::MAX;
        if block_length <= np.max_len_to_optimize_static_block as usize {
            self.costs_saved = self.costs.clone();
            self.costs
                .set_from_codes(&statics.litcode.lens, &statics.offcode.lens);
            let _ = self.find_min_cost_path(block_length, cache_end);
            static_cost = (self.node_costs[0] / BIT_COST).wrapping_add(7);
            self.costs = self.costs_saved.clone();
            // Lever A: freeze the static path's items NOW — the (d) static
            // recovery branch used to re-derive them with a second
            // `find_min_cost_path` under the SAME (restored) costs, i.e. a
            // byte-identical duplicate of this DP pass (folded into
            // [`save_path_items`]'s note).
            save_path_items(&self.node_items, block_length, &mut self.path_items_static);
        }

        // (c) iterative dynamic optimization.
        set_initial_costs(
            &mut self.costs,
            block,
            &self.match_len_freqs,
            params.max_search_depth,
            is_first,
            split_stats.observations(),
            split_stats.num_observations(),
            prev_observations,
            prev_num_observations,
        );

        let mut best_true_cost = u32::MAX;
        // Assigned on the first (always-executed) loop iteration; read after.
        let mut true_cost;
        let mut num_passes_remaining = np.max_optim_passes;
        // [flipsafe] the FIRST pass's publication is one-shot per call (the
        // `first_pass_observer` runs exactly once, after pass 1).
        #[cfg(feature = "near-opt-parallel-flush")]
        let mut first_pass_unpublished = first_pass_observer.is_some();
        loop {
            crate::anatomy_count!(nearopt_pass_entries);
            let freqs = self.find_min_cost_path(block_length, cache_end);
            true_cost = Self::compute_true_cost(
                &freqs,
                &self.pass_litcode.lens,
                &self.pass_offcode.lens,
                &mut self.header_scratch,
            );
            #[cfg(feature = "near-opt-parallel-flush")]
            if first_pass_unpublished {
                first_pass_unpublished = false;
                if let Some(ref mut obs) = first_pass_observer {
                    obs(true_cost, only_lits_cost);
                }
            }
            if true_cost.wrapping_add(np.min_improvement_to_continue) > best_true_cost {
                break;
            }
            best_true_cost = true_cost;
            self.costs_saved = self.costs.clone();
            // Lever A: the best pass's items, frozen at exactly the point
            // `costs_saved` is cloned (the recovery branch restores them
            // together with `costs_saved`; see [`save_path_items`]).
            save_path_items(&self.node_items, block_length, &mut self.path_items_best);
            self.costs
                .set_from_codes(&self.pass_litcode.lens, &self.pass_offcode.lens);
            num_passes_remaining -= 1;
            // Fixed-point skip (lever `nearopt-fixedpoint-skip`, instrument
            // counters under `anatomy-counters`): the sheet this pass
            // CONSUMED is `costs_saved` (cloned one step above, before the
            // overwrite); the sheet the NEXT pass would consume is the
            // `set_from_codes` result now in `self.costs`. If the two are
            // bitwise-equal over the DP-read ranges, the next pass is a
            // pure recomputation — identical DP inputs ⇒ identical items and
            // codes ⇒ the same `true_cost` ⇒ the improvement gate breaks it
            // identically (best_true_cost == true_cost here, and every
            // shipped route has min_improvement_to_continue >= 1, so
            // `best + mi > best` holds). Break BEFORE the recomputation;
            // every observable state below the loop (`true_cost`,
            // `best_true_cost`, `costs_saved`, `path_items_best`,
            // `optimum_nodes`, and the `costs` the next block's
            // `set_initial_costs` blends from) is already identical to the
            // no-break run — the lemma and its whole-stream sha receipts
            // live in the feature comment (Cargo.toml) and the record under
            // `docs/board/records/2026-11-11-nearopt-fixedpoint/`.
            #[cfg(any(feature = "anatomy-counters", feature = "nearopt-fixedpoint-skip"))]
            if self.costs.dp_input_sheet_eq(&self.costs_saved) {
                crate::anatomy_count!(cost_sheet_equal_flags);
                // Passes the break saves, split by whether a next pass even
                // exists: at `num_passes_remaining == 0` (a route's
                // exhaustion boundary — e.g. every L9/L10 `-p4` pass-2 end)
                // the loop exits here with no further DP, so the duplicate
                // sheet is a stable exit, not skippable work; otherwise the
                // next pass IS the recomputation — 1 pass saved while the
                // improvement gate trips on the identical pass (mi >= 1;
                // a route shipping `min_improvement_to_continue == 0` would
                // not trip and would rerun every remaining pass, so the
                // block's skip volume is all remaining passes — no shipped
                // route has 0).
                #[cfg(feature = "anatomy-counters")]
                if num_passes_remaining > 0 {
                    let would_save = if np.min_improvement_to_continue == 0 {
                        num_passes_remaining as u64
                    } else {
                        1u64
                    };
                    crate::anatomy_count!(nearopt_finite_skip_would_save, would_save);
                } else {
                    crate::anatomy_count!(cost_sheet_equal_at_last_pass);
                }
                #[cfg(feature = "nearopt-fixedpoint-skip")]
                break;
            }
            if num_passes_remaining == 0 {
                break;
            }
        }

        // (d) selection.
        //
        // ## Lever A (near-opt DP fast path)
        //
        // The two recovery branches below used to RE-RUN
        // [`Self::find_min_cost_path`] under costs IDENTICAL to the pass whose
        // path they recover (the static branch: `set_from_codes(statics)` —
        // exactly branch (b)'s costs; the best-path branch: `costs =
        // costs_saved`, exactly the seed costs of the best pass). The DP is a
        // pure function of (`costs`, `match_cache[0..cache_end]`, the pinned
        // sentinel `cost_to_end`s past `block_length`, and the backward
        // walk's own outputs) — none of those change between the pass and the
        // recovery, so each re-run re-derived the byte-identical `item`s (and
        // codes) it had already computed. The lever pushes an `.item`
        // snapshot taken where `costs_saved` is cloned and replaces each
        // re-run with [`restore_path_items`] + [`Self::tally_and_build_codes`]
        // (the DP's own tail, same codes, no second full-path scan of the
        // match cache). Byte-exactness is sha-proven (corpus -9 -p2/-p4,
        // tabular:L9:T1/T4, text, 34-member -p4 set) in the commit receipt.
        // `node_costs` below `block_length` is stale after a restore but is
        // not read downstream (the token walk reads `node_items` only, and
        // the next block's DP rewrites every cost before reading it); past
        // `block_length` the (a)-pinned sentinels stay untouched.
        let mut used_only_literals = false;
        if only_lits_cost.min(static_cost) < best_true_cost {
            if only_lits_cost < static_cost {
                // Only literals is cheapest.
                used_only_literals = true;
                self.costs
                    .set_from_codes(&self.only_lits_litcode.lens, &self.only_lits_offcode.lens);
            } else {
                // Static block is cheapest: regenerate its path.
                self.costs
                    .set_from_codes(&statics.litcode.lens, &statics.offcode.lens);
                // Lever A: restore the static path instead of re-running
                // `find_min_cost_path` under these identical costs (the
                // snapshot IS that re-run's output; see the (d) note above).
                restore_path_items(&mut self.node_items, &self.path_items_static, block_length);
            }
        } else if true_cost >= best_true_cost.wrapping_add(np.min_bits_to_use_nonfinal_path) {
            // The final pass regressed; recover the best non-final path.
            self.costs = self.costs_saved.clone();
            // Lever A: restore the best pass's items; the re-run's only other
            // effect — rebuilding `codes` — is reproduced exactly by the tally
            // of the restored path, because under `costs_saved` the DP was
            // deterministic and its codes came from these same items.
            // Lever C: the rebuilt pair lands in the pre-owned `pass_*`
            // scratch (not fresh `Vec`s).
            restore_path_items(&mut self.node_items, &self.path_items_best, block_length);
            self.tally_and_build_codes(block_length);
            self.costs
                .set_from_codes(&self.pass_litcode.lens, &self.pass_offcode.lens);
        }
        // else: node_items already holds the final (good) path.

        // Build the token stream for the chosen path and emit. Reuse the
        // persistent `self.sink` (cleared, capacity kept) instead of a fresh
        // `Sink::new()` per block — see the field doc comment.
        self.sink.begin();
        if used_only_literals {
            for &b in block {
                self.sink.push_literal(b);
            }
        } else {
            let mut node = 0usize;
            while node < block_length {
                let item = self.node_items[node];
                let length = (item & OPTIMUM_LEN_MASK) as usize;
                let hi = item >> OPTIMUM_OFFSET_SHIFT;
                if length == 1 {
                    self.sink.push_literal(hi as u8);
                    node += 1;
                } else {
                    self.sink.push_match(length as u32, hi);
                    node += length;
                }
            }
        }
        emit_block(
            bw,
            buf,
            block_begin,
            &self.sink,
            statics,
            is_final,
            &mut self.header_scratch,
            &mut self.code_scratch,
            false,
            None,
        );

        // Freshness-chain probe: the flip rate of the
        // only-literals selection that feeds the NEXT block's
        // `min_match_len`. feature-off builds compile both to zero bytes.
        crate::anatomy_count!(near_opt_flush_blocks);
        if used_only_literals {
            crate::anatomy_count!(near_opt_only_literals_blocks);
        }

        used_only_literals
    }
}

/// `deflate_make_huffman_codes`: build the litlen + offset codes from freqs,
/// into CALLER-OWNED [`HuffmanCode`] buffers (Lever C).
///
/// ## Receipt block (Lever C — scratch-routed pass codes)
///
/// This used to call the ALLOCATING `make_huffman_code` and return the pair
/// inside `PathCodes`, so every DP tail called it with four fresh `Vec`s per
/// call — one pair of calls per refinement pass, per recovery tail, per
/// only-literals candidate, per block. libdeflate's mirror is a FIXED
/// `c->codes` array inside the compressor
/// (`vendor/libdeflate/lib/deflate_compress.c:1414-1429`): `deflate_make_huffman_codes`
/// writes lengths + codewords into that never-reallocated state for every
/// block. The `&mut`-params builder (`make_huffman_code_into`,
/// huffman/fast.rs) is exactly that shape and already existed for the final
/// emit's `code_scratch`; the per-pass tail simply bypassed it. The routing is
/// now uniform: every non-emit build in this module goes through here into the
/// optimizer's pre-owned pairs.
///
/// Byte-exactness: `make_huffman_code` IS a thin wrapper over
/// `make_huffman_code_into` (same sort, same stripped tree, same generator —
/// only the buffer ownership differs), so the built lens/codewords are
/// bit-identical and the only observable difference is allocation traffic.
/// If a future caller needs an OWNED pair, add callers of the allocating
/// `make_huffman_code` — this site stays scratch-routed.
fn build_code_pair(
    litlen_freqs: &[u32; DEFLATE_NUM_LITLEN_SYMS],
    offset_freqs: &[u32; DEFLATE_NUM_OFFSET_SYMS],
    out_litcode: &mut HuffmanCode,
    out_offcode: &mut HuffmanCode,
) {
    make_huffman_code_into(
        out_litcode,
        DEFLATE_NUM_LITLEN_SYMS,
        MAX_LITLEN_CODEWORD_LEN,
        litlen_freqs,
    );
    make_huffman_code_into(
        out_offcode,
        DEFLATE_NUM_OFFSET_SYMS,
        MAX_OFFSET_CODEWORD_LEN,
        offset_freqs,
    );
}

/// Lever A: freeze `node_items[0..block_length]` into a flat snapshot buffer.
/// Downstream (`optimize_and_flush`'s token walk, `tally_and_build_codes`)
/// reads the item column only, and only below `block_length`, so this is the
/// complete observable state of a DP pass — see the `(d) selection` note.
#[inline]
fn save_path_items(node_items: &[u32], block_length: usize, dst: &mut [u32]) {
    debug_assert!(node_items.len() >= block_length && dst.len() >= block_length);
    for k in 0..block_length {
        dst[k] = node_items[k];
    }
}

/// Lever A: the restore direction of [`save_path_items`].
#[inline]
fn restore_path_items(node_items: &mut [u32], src: &[u32], block_length: usize) {
    debug_assert!(node_items.len() >= block_length && src.len() >= block_length);
    // `src[0..block_length]` is exactly the item column a re-run of
    // `find_min_cost_path` would write under the same costs (the DP writes
    // every node `0..block_length`), so this closes the recovery branch without
    // the second full DP pass.
    for k in 0..block_length {
        node_items[k] = src[k];
    }
}

// ── `near-opt-parallel-flush` test/observability surface ────────────────────
// Thin re-exports of the `parallel_flush` module's probe accessors at THIS
// module's top level so `parse::near_opt_flush_probe` can name them (the
// module itself stays private to the near-optimal parser).

// The whole block is allowed dead: its only non-test caller is nothing (the
// integration tests drive it; see the probe re-export in parse/mod.rs).

#[cfg(feature = "near-opt-parallel-flush")]
#[allow(dead_code)]
pub(super) fn parallel_flush_writes() -> u64 {
    parallel_flush::parallel_flush_writes()
}

#[cfg(feature = "near-opt-parallel-flush")]
#[allow(dead_code)]
pub(super) fn set_force_serial(v: bool) {
    parallel_flush::set_force_serial(v);
}

#[cfg(feature = "near-opt-parallel-flush")]
#[allow(dead_code)]
pub(super) fn stale_flag_fired() -> bool {
    parallel_flush::stale_flag_fired()
}

#[cfg(feature = "near-opt-parallel-flush")]
#[allow(dead_code)]
pub(super) fn set_stale_flag_for_tests(v: bool) {
    parallel_flush::set_stale_flag_for_tests(v);
}

#[cfg(all(
    feature = "near-opt-parallel-flush",
    feature = "near-opt-parallel-flush-flipsafe"
))]
#[allow(dead_code)]
pub(super) fn poison_settles() -> u64 {
    parallel_flush::poison_settles()
}

// ── `near-opt-d3-probe` test/observability surface (LEVER #2, row 2) ────────
// Thin forwards of the `matchfinder::near_opt_probe` selector's force-bt
// state at THIS module's top level so `parse::near_opt_d3_probe` can name it
// (the same measurement-surface precedent as the flush block above: the
// byte/wall probes need BOTH arms — production bt vs the d3 chain gather —
// of the same binary, and no production call site reads the toggle).
#[cfg(feature = "near-opt-d3-probe")]
#[allow(dead_code)]
pub(super) fn set_force_bt(v: bool) {
    crate::compress::deflate::matchfinder::near_opt_probe::set_force_bt(v);
}

#[cfg(feature = "near-opt-d3-probe")]
#[allow(dead_code)]
pub(super) fn bt_forced() -> bool {
    crate::compress::deflate::matchfinder::near_opt_probe::bt_forced()
}

// ── `near-opt-bt-probebudget` knob (the probe-budget class) ──
// The per-descent probe budget, PROMOTED to being the shipped parse shape
// (priced: 0.981x wall
// at −1,251 B against the pigz floor; the official cell reads 1.076 → 1.055).
// The static below is the measured joint winner — 48 — and the feature sits
// in the DEFAULT feature set, so every production build carries the budget.
// `run` reads it once per run and threads it into every bt descent via the
// cfg'd parameter (see `bt.rs`'s get_matches); the pricing history:
// the ABIT 24 budget binds hardest (anatomy probe: 3.68% of descents
// / 16.8% of descent probe-volume lives beyond it) but pays +31,130 B
// (+0.048%); 48 pays −745 B (−0.001%) on the M1 and −1,251 B on the frozen
// census box for −6.3% (M1) / −1.9% (box) wall. "Byte-clean" here = inside
// the census gate's ≤1%-bytes bound, NOT byte identity: on repeat-heavy
// corpora the shipped stream differs from the pre-promotion stream by these
// small NEGATIVE byte deltas; on the fixture corpora the budget is PROVABLY
// inert (every sampled descent ends ≤24 probes — the anatomy pins record
// zero rows above 24), so fixture bytes are unchanged. 96/150 priced
// −4,619 B/−844 B at −4.8%/−5.2% wall. 48 closes the wall cell with the
// LOWEST size-board risk. text-1MB binds at neither
// (mean 3.30 probes/descent, zero descents over 24) — the lever prices only
// on repeat-heavy corpora, exactly the named-loss corpus class.
// The `set_budget` knob stays the L9-T4 probe's side-by-side arms surface:
// no production call site reads it, and it is driven only by
// tests/l9_t4_chunk_cost_probe.rs (dead-code allowed on that basis).
#[cfg(feature = "near-opt-bt-probebudget")]
use std::sync::atomic::{AtomicU32, Ordering};
#[cfg(feature = "near-opt-bt-probebudget")]
static BT_PROBE_BUDGET: AtomicU32 = AtomicU32::new(48);

#[cfg(feature = "near-opt-bt-probebudget")]
#[allow(dead_code)] // driven by tests/l9_t4_chunk_cost_probe.rs; unused in the binary
pub(super) fn set_probe_budget(v: u32) {
    BT_PROBE_BUDGET.store(v, Ordering::Relaxed);
}

#[cfg(feature = "near-opt-bt-probebudget")]
pub(super) fn probe_budget() -> u32 {
    BT_PROBE_BUDGET.load(Ordering::Relaxed)
}

// ===========================================================================
// Lever — block-parallel `optimize_and_flush` (feature
// `near-opt-parallel-flush`, DEFAULT OFF; see
// `docs/board/sprint-2026-09-25.md`).
// ===========================================================================

/// The flush-dispatch instrument for [`run`] (feature-gated; compiles to
/// nothing without `near-opt-parallel-flush`).
///
/// ## What leaves the chunk's serial critical path
///
/// Today's per-internal-block shape is [bt FILL: per-position cache + split
/// stats] → [`optimize_and_flush`] → [next block's fill], all on one thread.
/// Lever-0's conserved split prices the flush share at 52.9% of the 3 MB chunk
/// (13 blocks: fill 104.1 ms / flush 117.7 ms). With this feature on, the fill
/// thread keeps producing and hands each completed block's flush sub-phase
/// (the DP refinement passes + per-candidate Huffman construction + block
/// emission) to a pool of `min(2, num_cpus - 1)` worker threads; the chunk's
/// own thread only fills, snapshots, and — at chunk end — repacks the finished
/// fragments into `bw` IN BLOCK ORDER (see `Dispatcher::finish_and_write`).
///
/// ## The carriers contract (verified against this file)
///
/// `optimize_and_flush`'s inputs are all FILL-produced: the block's byte
/// range; its cached bt matches — `opt.match_cache[0..cache_end]`, which for
/// EVERY block starts at index 0 (a non-rewind flush leaves `cache_ptr == 0`,
/// and a rewind flush copies the rewound tail back to index 0 before the next
/// fill); the merged `match_len_freqs`; the final `split_stats`; the previous
/// block's `prev_observations`/`prev_num_observations` (a pure copy of block
/// N-1's end-of-fill stats, taken after the previous flush but not BY it);
/// `params`/`statics` (shared immutable inputs); `is_first`/`is_final`.
///
/// **One input is NOT fill-produced (the carrier list above omits
/// it)**: `self.costs` at flush entry. For every non-first block,
/// `set_initial_costs` runs `adjust_costs`, which BLENDS the entering cost
/// model toward the block's default costs (`costs.rs:320-348` —
/// `adjust_impl` reads the current `self.literal[i]` / `self.length[len]` /
/// `self.offset_slot[slot]` values), and that entering value is the previous
/// flush's EXIT state (`optimize_and_flush`'s (d) selection leaves
/// `self.costs` set from the chosen path's code lengths, `:409-428`). The
/// b5281a96 spike cleared the freshness chain's OTHER carrier
/// (`prev_block_used_only_literals`, 0 flips / 47 flushes); this one is
/// structural — it carries data on every similar-block pair, i.e. exactly on
/// real corpora. Two flushes of the same chunk therefore cannot run
/// CONCURRENTLY and stay byte-exact.
///
/// The design is consequently the pipelined shape the lever itself names:
/// flush N runs concurrently with fill N+1 (and with other chunks' fills in
/// the T>1 dispatcher), with the flushes THEMSELVES chained in block order.
/// Consecutive flushes on this chain cost the chunk
/// ≈ one last-flush tail, matching the ledger's projected ~0.60-0.75x chunk
/// wall; the flush share does NOT divide by the worker count, and this
/// module documents why instead of silently producing shifted bytes.
///
/// ## Writeback contract
///
/// Each flush runs into its own `BitWriter::from_vec(Vec::new())` and reports
/// `finish_unaligned()`'s `(bytes, pad_bits)` — the per-block pending state.
/// `finish_and_write` takes the results IN BLOCK ORDER and appends them to the
/// real `bw` through `BitWriter::append_fragment`, which shifts the stream's
/// accumulated partial byte across the fragment (and, for the only fragment
/// family that needs it, a block whose emission chose STORED — which
/// byte-aligns relative to its own start — replays the serial writer's own
/// 3-bit header + `align_to_byte` + verbatim tail). The concatenation is
/// bit-identical to one writer having produced the whole chunk, pinned whole-
/// chunk by `tests/l9_t4_chunk_cost_probe.rs::parallel_flush_*` on the probe
/// corpus and the four bench corpora.
///
/// ## The stale-flag guard
///
/// `finish_and_write` tallies the chunk's `used_only_literals` returns —
/// exactly the condition behind the `near_opt_flush_blocks` /
/// `near_opt_only_literals_blocks` counters (which keep firing, from the
/// workers, as process-wide atomics). A nonzero tally logs to stderr ONCE per
/// process and latches a static veto that routes every subsequent chunk
/// (any near-optimal `run` in this process) to the plain serial loop. The
/// zero-flip finding means the latch never fires on the benchmarks; the
/// within-chunk dispatch order cannot retro-fit the boolean into block N+1's
/// `min_match_len` anyway — that one-block drift is what the guard
/// quarantines rather than what it can repair, which is exactly why the
/// count must stand at chunk end.
///
/// ## Deviation from the thread-shape brief
///
/// The brief says "std::thread scope". The pool uses plain
/// `std::thread::spawn` + `JoinHandle`s joined at write-back, with fully
/// owned jobs (block bytes + cache-region copies, `LevelParams` copied into
/// the job — it is `Copy`). Sharing `&buf`/`&LevelParams` through a
/// `thread::scope` closure would have required moving the entire ~300-line
/// fill loop inside the scope body (reindenting every line of the hot loop
/// the feature must not touch); owned jobs keep the fill loop untouched
/// at the cost of one bounded snapshot copy per
/// flushed block (~1.3 MB typical, worst case ~6 MB at the match-cache
/// overflow cap). Teardown is deterministic all the same: dispatch never
/// leaks a worker; `finish_and_write` joins every handle before returning.
///
/// ## The anatomy instruments under this feature
///
/// `anatomy_wall_time!(near_opt_flush_ns, ...)`: the dispatched flushes never
/// enter it (their work is off the fill thread by construction — an
/// instrument run must not report the same wall twice, serial or parallel).
/// The serial timer sites are untouched. The flip counters DO fire from the
/// pool workers. This module's own `WRITES` counter is the test/observability
/// surface that distinguishes "the pool actually engaged" from a feature-off
/// build — a byte-identity test whose parallel arm silently ran serial would
/// otherwise pass vacuously.
#[cfg(feature = "near-opt-parallel-flush")]
mod parallel_flush {
    use super::*;

    use std::collections::{BTreeMap, VecDeque};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    use std::sync::{Arc, Condvar, Mutex};

    /// Process-wide stale-flag latch (the stale-flag contract): a chunk whose
    /// parallelized flushes used the only-literals strategy vetoes the pool
    /// for the rest of the process. The b5281a96 finding (0 flips across 47
    /// flushes) means this never fires on the bench corpora.
    static STALE_FLAG: AtomicBool = AtomicBool::new(false);
    /// One-shot stderr note for the first latch (logs once per process, not
    /// once per chunk).
    static STALE_FLAG_LOGGED: AtomicBool = AtomicBool::new(false);
    /// Test/observability toggle: force the pool off regardless of CPU count
    /// or the stale flag, without a second build. Same rationale as the
    /// repo's other measurement-feature surfaces (`probe::enable`/`take`,
    /// `encode_census::reset`): the byte-identity probe needs BOTH arms of
    /// the same binary, and no env var may pick an encode path in a
    /// production build (CLAUDE.md non-negotiable #3) — this static exists
    /// only under the default-off feature.
    static FORCE_SERIAL: AtomicBool = AtomicBool::new(false);
    /// Number of pools that completed a write-back (test/observability; see
    /// the module doc — an identity test must prove its parallel arm ran).
    static WRITES: AtomicU64 = AtomicU64::new(0);

    // ── the flip-safe shape (`near-opt-parallel-flush-flipsafe`) ──
    //
    // One freshness carrier is left dangling by the pool: flush block k's
    // `used_only_literals` verdict feeds block k+1's `min_match_len` in the
    // serial shape (`run`'s `prev_block_used_only_literals`) and the dispatch
    // arm assumes `false` for it. This sub-feature closes that edge with a
    // WAIT gated on a fill-side predicate.

    /// THE FP-SETTLE SIGNAL (`near-opt-parallel-flush-flipsafe`): what makes
    /// the wait Truncatable instead of unbounded. The freshness chain's edge
    /// is: flush block k's `used_only_literals` verdict feeds block k+1's
    /// `min_match_len` (`run` reads it as `prev_block_used_only_literals`);
    /// the dispatch arm assumes `false`. Sound WAIT TRUNCATION comes from the
    /// (d) decision's own shape:
    ///
    ///   verdict=true ⟹ only_lits_cost < best_true_cost   (the nested `if
    ///   only_lits_cost < static_cost` inside `min(only,static) < best`),
    ///   best_true_cost = min over passes ≤ FIRST pass's true_cost.
    ///
    /// Necessarily: verdict ⟹ only_lits < F1; contrapositive: only_lits ≥ F1
    /// ⟹ used_only_literals=false GUARANTEED. A worker therefore publishes
    /// `(F1, only_lits_cost)` right after the first refinement pass, and the
    /// fill thread's settle resolves EARLY (no-flip, proven) withOUT waiting
    /// for the whole flush whenever only_lits ≥ F1 — the common case on
    /// match-dense blocks (`only_lits / best` ratios of 1.5-8 on the envelope
    /// census); the rare negative-margin block falls back to waiting for the
    /// real verdict. There is NO fill-side shape predicate: the fp-soundness
    /// is per-block and per-corpus by construction (measured sh2 range
    /// check: fp-settle resolves weights.safetensors' 300 KB/125-entries
    /// flip blocks by full-wait, mozilla's by full-wait, in16m's narrow
    /// ones by fp-truncation or fp-resolve).
    ///
    /// This replaces the first draft's `(block_len, matched)` envelope: the
    /// 51-member envelope campaign showed the flip class spans
    /// matched ∈ [1..125_031] and len ∈ [5_000..300_126] — no shape cutoff
    /// is complete, and an incomplete predicate manufactured a THIRD wrong
    /// stream (measured: prefix-of-flips caught ⇒ SAFE diverged from BOTH
    /// arms on mozilla/sil40).
    #[cfg(feature = "near-opt-parallel-flush-flipsafe")]
    static POISON_SETTLES: AtomicU64 = AtomicU64::new(0);

    /// `min(2, cpus - 1)` extra flush workers (the worker-count contract). A
    /// single-CPU host gets 0 and never spawns the pool (pure serial bytes
    /// fall out of the `None` arm).
    fn worker_count() -> usize {
        num_cpus::get().saturating_sub(1).min(2)
    }

    /// Whether this `run` should engage the pool (feature on, no stale flag,
    /// no test override, at least one worker).
    ///
    /// [flipsafe] `STALE_FLAG` is deliberately NOT consulted: that latch is
    /// the byte-quarantine of the UNtil-served freshness edge — under
    /// flipsafe the verdict is taken exactly (the fp-settle ladder), so a
    /// chunk's flips stop being a divergence event and the pool keeps
    /// serving later chunks. The plain `near-opt-parallel-flush` build
    /// (flipsafe off) latches exactly as shipped.
    pub(super) fn engaged() -> bool {
        #[cfg(feature = "near-opt-parallel-flush-flipsafe")]
        {
            !FORCE_SERIAL.load(Relaxed) && worker_count() > 0
        }
        #[cfg(not(feature = "near-opt-parallel-flush-flipsafe"))]
        {
            !FORCE_SERIAL.load(Relaxed) && !STALE_FLAG.load(Relaxed) && worker_count() > 0
        }
    }

    // ── test/observability surface (`parse` re-exports this block) ──
    // (allowed dead: driven from the integration tests through the
    // `near_optimal::` re-exports, never from the binary)

    /// Probe accessors, re-exported by `parse::near_opt_flush_probe` for the
    /// integration tests. Private to this module otherwise.
    #[allow(dead_code)]
    pub(super) fn parallel_flush_writes() -> u64 {
        WRITES.load(Relaxed)
    }

    #[allow(dead_code)]
    pub(super) fn note_parallel_flush_write() {
        WRITES.fetch_add(1, Relaxed);
    }

    #[allow(dead_code)]
    pub(super) fn set_force_serial(v: bool) {
        FORCE_SERIAL.store(v, Relaxed);
    }

    #[allow(dead_code)]
    pub(super) fn stale_flag_fired() -> bool {
        STALE_FLAG.load(Relaxed)
    }

    #[allow(dead_code)]
    pub(super) fn set_stale_flag_for_tests(v: bool) {
        // Never log from a test-driven write: the one-shot stderr note is for
        // real chunks only (the test asserts the LATCH, not the print).
        STALE_FLAG_LOGGED.store(true, Relaxed);
        STALE_FLAG.store(v, Relaxed);
    }

    /// [flipsafe] Probe accessor: how many settles took the wait arm so far
    /// (see `POISON_SETTLES`). Re-exported by `parse::near_opt_flush_probe`.
    #[cfg(feature = "near-opt-parallel-flush-flipsafe")]
    #[allow(dead_code)]
    pub(super) fn poison_settles() -> u64 {
        POISON_SETTLES.load(Relaxed)
    }

    // ── job + result plumbing ──

    /// A finished block fragment, ready for in-order write-back.
    struct Fragment {
        /// `finish_unaligned`'s bytes: complete bytes, then the final partial
        /// byte zero-padded under `pad_bits`.
        bytes: Vec<u8>,
        /// High bits of the fragment's LAST byte that are padding (0..=7).
        pad_bits: u8,
        /// The block's emission chose STORED (at least one BTYPE=00
        /// sub-block): the fragment byte-aligns relative to its own start
        /// and must be written back through the alignment replay, never
        /// plain bit-shifting. Relayed onto the chunk thread for
        /// `STORED_BLOCK_EMITTED` (the T>1 splicer's tripwire lives in a
        /// thread-local set by the emitting thread).
        stored: bool,
        /// The flush's only-literals decision — the per-chunk stale-flag
        /// tally (the runtime guard's condition).
        used_only_literals: bool,
    }

    /// One flushable block: every input `optimize_and_flush` needs,
    /// snapshotted at dispatch (see the module doc's carriers audit).
    struct Job {
        index: usize,
        /// `buf[block_begin .. block_begin + block_length]` copied — the two
        /// consumers that read raw bytes (`build_all_literals_codes` and the
        /// emit's literal runs) must see the fill instant's bytes.
        block: Vec<u8>,
        /// `opt.match_cache[0..cache_end]`: the block's bt match headers +
        /// matches, ALWAYS starting at index 0 (see the module doc).
        cache_region: Vec<LzMatch>,
        /// The merged approximate match-length histogram at block end.
        match_len_freqs: Vec<u32>,
        split_stats: BlockSplitStats,
        prev_observations: [u32; NUM_OBSERVATION_TYPES],
        prev_num_observations: u32,
        is_first: bool,
        is_final: bool,
        params: LevelParams,
    }

    /// Shared worker state: the FIFO job queue (bounded at the worker count —
    /// the block-order chain, below, makes a deeper backlog pure memory), the
    /// per-index result slots, and this chunk's flush→flush exit-cost mailbox
    /// (keyed by flushed-index; the chain is per-chunk because chunks of the
    /// T>1 dispatcher run concurrently and each starts a fresh cost chain).
    struct Core {
        queue: Mutex<Queue>,
        queue_cv: Condvar,
        results: Mutex<Vec<Option<Fragment>>>,
        results_cv: Condvar,
        /// `exited[k]` = the cost model block `k`'s flush LEFT. Job `k+1`'s
        /// worker parks on this key (and consumes it) before optimizing.
        exited: Mutex<BTreeMap<usize, DeflateCosts>>,
        exited_cv: Condvar,
        /// [flipsafe] THE fp-settle mailbox: `settle[k]` = block k's
        /// first-pass signal (`(F1, only_lits)` — posted after the first
        /// refinement pass) and, later, the block's REAL verdict. The fill
        /// thread's `settle_poison` parks here; see the fp-soundness note on
        /// [`POISON_SETTLES`].
        #[cfg(feature = "near-opt-parallel-flush-flipsafe")]
        settle: Mutex<BTreeMap<usize, SettleEntry>>,
        #[cfg(feature = "near-opt-parallel-flush-flipsafe")]
        settle_cv: Condvar,
    }

    /// [flipsafe] One block's row of the settle mailbox: the first-pass
    /// snapshot (`None` until the worker reaches the first refinement pass)
    /// and the definitive verdict (`None` until `optimize_and_flush`
    /// returns). `only_lits ≥ fp` resolves the settle to `false` PROVEN (the
    /// contrapositive of `verdict ⟹ only_lits < min(F1, …)`) without the
    /// flush's remaining passes; otherwise the settle waits for `verdict`.
    #[cfg(feature = "near-opt-parallel-flush-flipsafe")]
    struct SettleEntry {
        fp_and_only: Option<(u32, u32)>,
        verdict: Option<bool>,
    }

    struct Queue {
        jobs: VecDeque<Job>,
        open: bool,
    }

    /// The flush pool. Created per `run`; workers spawn lazily on the first
    /// dispatch and join in `finish_and_write` (see the module doc's
    /// thread-shape note).
    pub(super) struct Dispatcher {
        workers: usize,
        statics: &'static StaticCodes,
        budget: HeaderBudget,
        core: Arc<Core>,
        handles: Vec<std::thread::JoinHandle<()>>,
        spawned: bool,
        /// Ordinal of the next dispatched block (the result-slot index).
        next_index: usize,
    }

    impl Dispatcher {
        /// A dispatcher, or `None` when the pool must not run: `min(2,
        /// cpus-1) == 0` (a single-CPU host has no spare flush worker), the
        /// test/observability override is on, or the stale-flag guard has
        /// latched a previous chunk's only-literals flip. For every `None`
        /// the serial arms of the flush sites below run byte-identical to
        /// today's code — the structural no-op the contract requires.
        pub(super) fn maybe_new(
            statics: &'static StaticCodes,
            budget: HeaderBudget,
        ) -> Option<Self> {
            if !engaged() {
                return None;
            }
            Some(Dispatcher {
                workers: worker_count(),
                statics,
                budget,
                core: Arc::new(Core {
                    queue: Mutex::new(Queue {
                        jobs: VecDeque::new(),
                        open: true,
                    }),
                    queue_cv: Condvar::new(),
                    results: Mutex::new(Vec::new()),
                    results_cv: Condvar::new(),
                    exited: Mutex::new(BTreeMap::new()),
                    exited_cv: Condvar::new(),
                    #[cfg(feature = "near-opt-parallel-flush-flipsafe")]
                    settle: Mutex::new(BTreeMap::new()),
                    #[cfg(feature = "near-opt-parallel-flush-flipsafe")]
                    settle_cv: Condvar::new(),
                }),
                handles: Vec::new(),
                spawned: false,
                next_index: 0,
            })
        }

        /// Hand one completed block's flush to the pool: the dispatcher
        /// snapshots every FILL-produced input at this instant (the fill will
        /// overwrite the match-cache region and zero the freqs immediately
        /// after) and pushes the job. Blocks are pushed in fill order and the
        /// workers process them as a chained pipeline (each flush parks on
        /// its predecessor's exit costs), so the queue bound of `workers` is
        /// enough: the third-and-later pending flushes would sit on their
        /// chain slot anyway.
        #[allow(clippy::too_many_arguments)]
        pub(super) fn snapshot_and_dispatch(
            &mut self,
            block: Vec<u8>,
            cache_region: Vec<LzMatch>,
            match_len_freqs: Vec<u32>,
            split_stats: BlockSplitStats,
            prev_observations: [u32; NUM_OBSERVATION_TYPES],
            prev_num_observations: u32,
            is_first: bool,
            is_final: bool,
            params: LevelParams,
        ) {
            let index = self.next_index;
            self.next_index += 1;
            let job = Job {
                index,
                block,
                cache_region,
                match_len_freqs,
                split_stats,
                prev_observations,
                prev_num_observations,
                is_first,
                is_final,
                params,
            };
            if !self.spawned {
                self.spawned = true;
                for _ in 0..self.workers {
                    let core = Arc::clone(&self.core);
                    let (statics, budget) = (self.statics, self.budget);
                    self.handles.push(std::thread::spawn(move || {
                        flush_worker(&core, statics, budget)
                    }));
                }
            }
            {
                let mut results = self
                    .core
                    .results
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                debug_assert!(
                    results.len() == index,
                    "near-opt parallel flush: results registered out of order"
                );
                results.push(None);
            }
            {
                let mut queue = self
                    .core
                    .queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                // Backpressure: hold the fill thread while the queue is at
                // capacity. The chain means each queued flush's predecessor
                // is already in a worker's hands, so this parks only during
                // real contention.
                while queue.jobs.len() >= self.workers {
                    queue = self.core.queue_cv.wait(queue).unwrap();
                }
                queue.jobs.push_back(job);
            }
            self.core.queue_cv.notify_one();
        }

        /// [flipsafe] THE byte-conserving serialization of the one unserved
        /// freshness edge, with the wait truncated where it is PROVEN safe.
        /// Called at the top of `run`'s block loop, before block k+1's
        /// `min_len`: it resolves the `used_only_literals` verdict of the
        /// last dispatched block (slot `next_index - 1`) — bit-for-bit the
        /// value the serial arm would assign into
        /// `prev_block_used_only_literals`.
        ///
        /// Resolution ladder (park on [`Core::settle`], see the fp-soundness
        /// note on `POISON_SETTLES`):
        /// 1. nothing dispatched yet (first block of the chunk): `false` —
        ///    the serial arm's only possible value there;
        /// 2. `(F1, only_lits)` published AND `only_lits ≥ F1`: `false`
        ///    PROVEN — `verdict=true` requires `only_lits < best ≤ F1`, so
        ///    the flush that is still running in its own worker WILL return
        ///    `false`; the fill thread resumes without the remaining passes;
        /// 3. the REAL `verdict` posted: return it (the rare negative-margin
        ///    block falls here and pays the full-flush wait).
        ///
        /// Why the wait cannot deadlock: the settle parks on the settle
        /// mailbox only, whose writers (the flush workers) never need the
        /// fill thread — the flush→flush exit-cost chain lives between
        /// workers, the queue is not closed before every dispatched slot's
        /// verdict is posted, and the fill thread releases no lock around
        /// this call.
        ///
        /// Why the ONLY edge that needs it is this one: every other
        /// `optimize_and_flush` input is fill-produced (the carriers audit,
        /// the module doc) or the `costs` entry state, which the flush→flush
        /// mailbox already chains in block order.
        #[cfg(feature = "near-opt-parallel-flush-flipsafe")]
        pub(super) fn settle_poison(&mut self) -> bool {
            if self.next_index == 0 {
                return false;
            }
            let index = self.next_index - 1;
            let verdict = {
                let mut settle = self
                    .core
                    .settle
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                loop {
                    match settle.get(&index) {
                        None => {}
                        Some(entry) => {
                            if let Some(v) = entry.verdict {
                                break v;
                            }
                            if let Some((fp, only_lits)) = entry.fp_and_only {
                                if only_lits >= fp {
                                    // PROVEN false: see the ladder's step 2
                                    // (the contrapositive argument on
                                    // `POISON_SETTLES`).
                                    break false;
                                }
                            }
                        }
                    }
                    settle = self
                        .core
                        .settle_cv
                        .wait(settle)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            };
            POISON_SETTLES.fetch_add(1, Relaxed);
            crate::anatomy_count!(near_opt_flip_safe_settles);
            verdict
        }

        /// Close the queue, wait for every dispatched flush, join the
        /// workers, then write the finished fragments into `bw` in block
        /// order. Returns the chunk's only-literals count (the guard's
        /// condition).
        pub(super) fn finish_and_write(mut self, bw: &mut BitWriter) -> usize {
            {
                let mut queue = self
                    .core
                    .queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                queue.open = false;
            }
            self.core.queue_cv.notify_all();
            {
                let mut results = self
                    .core
                    .results
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                while results.iter().any(std::option::Option::is_none) {
                    results = self.core.results_cv.wait(results).unwrap();
                }
            }
            for handle in self.handles.drain(..) {
                let _ = handle.join();
            }
            let mut flips = 0usize;
            {
                let mut results = self
                    .core
                    .results
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for slot in results.iter_mut() {
                    let frag = slot.take().expect("all slots filled before write-back");
                    // RELAY the stored tripwire onto the chunk thread: the
                    // emission ran here, but `STORED_BLOCK_EMITTED` (and the
                    // T>1 splicer that reads it) belongs to the thread that
                    // ran `run`.
                    if frag.stored {
                        super::super::super::note_stored_block_emitted();
                    }
                    if frag.used_only_literals {
                        flips += 1;
                    }
                    bw.append_fragment(&frag.bytes, frag.pad_bits, frag.stored);
                }
            }
            note_parallel_flush_write();
            if flips > 0 {
                // The stale-flag guard's runtime half. The zero-flip
                // finding makes this unreachable on the bench corpora;
                // when it does fire the process latches to serial.
                // [flipsafe] no latch: the fp-settle ladder took every
                // verdict exactly, so a flip never diverged this chunk's
                // bytes and later chunks need no quarantine — `engaged()`
                // already reads accordingly. (The tally above still reports
                // through the anatomy counters.)
                #[cfg(not(feature = "near-opt-parallel-flush-flipsafe"))]
                {
                    STALE_FLAG.store(true, Relaxed);
                    if !STALE_FLAG_LOGGED.swap(true, Relaxed) {
                        eprintln!(
                            "gzippy: near-optimal parallel flush guard tripped \
                             ({flips} only-literals flushes in one chunk) -- \
                             falling back to the serial optimize_and_flush for the \
                             rest of this process"
                        );
                    }
                }
            }
            flips
        }
    }

    impl Drop for Dispatcher {
        fn drop(&mut self) {
            if self.handles.is_empty() {
                return;
            }
            {
                let mut q = self
                    .core
                    .queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                q.open = false;
                self.core.queue_cv.notify_all();
            }
            // Wake any workers waiting on the exit-cost chain if an unwind happened mid-chunk.
            self.core.exited_cv.notify_all();
            for handle in self.handles.drain(..) {
                let _ = handle.join();
            }
        }
    }

    /// One flush worker: pull jobs FIFO, wait on the chain, run the EXACT
    /// serial `optimize_and_flush` into a private writer, record the
    /// fragment in this job's slot.
    fn flush_worker(core: &Core, statics: &'static StaticCodes, budget: HeaderBudget) {
        // One pooled Optimizer per worker: the serial Optimizer's exact shape
        // (match cache, DP node table, cost model, sink, header/code
        // scratch), reused across blocks of every chunk this worker serves.
        // Nothing in it survives a flush that the next flush reads EXCEPT
        // `costs` — which the chain re-seeds per job (see `run_job`).
        let mut opt = Optimizer::new(budget);
        loop {
            let job = {
                let mut queue = core
                    .queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                loop {
                    if let Some(job) = queue.jobs.pop_front() {
                        core.queue_cv.notify_all();
                        break job;
                    }
                    if !queue.open {
                        return;
                    }
                    queue = core.queue_cv.wait(queue).unwrap();
                }
            };
            let index = job.index;
            let frag = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_job(core, &mut opt, job, statics)
            }))
            .unwrap_or_else(|_| {
                // A panicking flush must not hang its successors: the
                // increment below posts a POISONED entry into the
                // flush→flush chain (zero costs — the next flush then
                // computes *something*, and the empty fragment above makes
                // the whole-chunk stream a LOUD mismatch the byte-identity
                // tests reject), where `run_job`'s own post would have
                // been skipped.
                core.exited
                    .lock()
                    .unwrap()
                    .insert(index, DeflateCosts::default());
                core.exited_cv.notify_all();
                // [flipsafe] the settle mailbox must also see a verdict, or a
                // panic between the fp post and this handler parks the fill
                // thread forever (in release `panic = "abort"` takes the
                // process first; this keeps the debug pipeline loud instead
                // of stuck).
                #[cfg(feature = "near-opt-parallel-flush-flipsafe")]
                {
                    let mut settle = core.settle.lock().unwrap();
                    settle
                        .entry(index)
                        .or_insert(SettleEntry {
                            fp_and_only: None,
                            verdict: None,
                        })
                        .verdict = Some(false);
                    drop(settle);
                    core.settle_cv.notify_all();
                }
                Fragment {
                    // A panicking flush leaves its slot EMPTY-sized: the
                    // write-back then produces a stream that the
                    // byte-identity tests reject loudly instead of the
                    // process hanging on a poisoned pipeline. (In release
                    // builds `panic = "abort"` takes the process first.)
                    bytes: Vec::new(),
                    pad_bits: 0,
                    stored: false,
                    used_only_literals: false,
                }
            });
            {
                let mut results = core
                    .results
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                results[index] = Some(frag);
            }
            core.results_cv.notify_all();
        }
    }

    /// The flush itself: identical inputs, identical call, only the writer
    /// is this block's private `BitWriter`.
    fn run_job(core: &Core, opt: &mut Optimizer, job: Job, statics: &StaticCodes) -> Fragment {
        // The costs carrier the carrier list omitted (see the module doc):
        // block N's entering cost model is block N-1's exit state; block 0
        // enters with the fresh Optimizer's zero costs, i.e. exactly what the
        // serial run's fresh `Optimizer` holds. For every index > 0 the
        // worker has already parked on (and consumed) the predecessor's
        // exit entry before this call.
        if job.index > 0 {
            park_on_exit_costs(core, opt, job.index);
        }
        opt.match_cache[..job.cache_region.len()].copy_from_slice(&job.cache_region);
        opt.match_len_freqs.copy_from_slice(&job.match_len_freqs);
        // Per-flush stored tripwire on THIS thread: reset-read around the
        // emit, relayed at write-back.
        super::super::super::clear_stored_block_emitted();
        let mut w = BitWriter::from_vec(Vec::new());
        // The suppression guard applies to THE POOL's flush workers too: their
        // emit_block sub-regions must stay silent while the flush region owns
        // the span (fresh thread => fresh flag; set only around this call).
        let __flush_guard = crate::compress::deflate::anatomy_wall::NearOptFlushGuard::enter();
        // [flipsafe] the fp-settle publisher: captures the FIRST pass's true
        // cost together with the (a) candidate's cost and posts them to the
        // settle mailbox where the fill thread's `settle_poison` parks (the
        // fp-soundness contract on `POISON_SETTLES`). Inert without flipsafe.
        #[cfg(feature = "near-opt-parallel-flush-flipsafe")]
        let mut fp_observer = |fp: u32, only_lits: u32| {
            let mut settle = core
                .settle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            settle
                .entry(job.index)
                .or_insert(SettleEntry {
                    fp_and_only: None,
                    verdict: None,
                })
                .fp_and_only = Some((fp, only_lits));
            drop(settle);
            core.settle_cv.notify_all();
        };
        let used_only_literals = opt.optimize_and_flush(
            &job.block,
            0,
            job.block.len(),
            job.cache_region.len(),
            job.is_first,
            job.is_final,
            &job.params,
            statics,
            &job.split_stats,
            &job.prev_observations,
            job.prev_num_observations,
            &mut w,
            #[cfg(feature = "near-opt-parallel-flush-flipsafe")]
            Some(&mut fp_observer),
            #[cfg(all(
                feature = "near-opt-parallel-flush",
                not(feature = "near-opt-parallel-flush-flipsafe")
            ))]
            None,
        );
        // Chain: post this flush's EXIT state where job index+1's worker
        // will find it. Serial `run` just leaves `opt.costs` in place for the
        // next block; the pipelined worker does the same thing through the
        // mailbox (the pooled Optimizer's costs are re-seeded at every job
        // entry, so nothing else in it matters across jobs).
        record_exit_costs(core, job.index, opt.costs.clone());
        #[cfg(feature = "near-opt-parallel-flush-flipsafe")]
        {
            // The definitive verdict for any settle still parked on this
            // block (the fp-truncation path skipped it for resolved blocks;
            // negative-margin blocks waited for exactly this).
            let mut settle = core
                .settle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            settle
                .entry(job.index)
                .or_insert(SettleEntry {
                    fp_and_only: None,
                    verdict: None,
                })
                .verdict = Some(used_only_literals);
            drop(settle);
            core.settle_cv.notify_all();
        }
        let (bytes, pad_bits) = w.finish_unaligned();
        Fragment {
            bytes,
            pad_bits,
            stored: super::super::super::stored_block_emitted_on_this_thread(),
            used_only_literals,
        }
    }

    /// Block `index > 0` parks here until block `index - 1`'s worker posts
    /// the exited cost model (index key `k` = the mode LEAVING flush `k`):
    /// the flush→flush chain the carriers audit found. FIFO queue discipline
    /// guarantees the predecessor was popped before this job.
    fn park_on_exit_costs(core: &Core, opt: &mut Optimizer, index: usize) {
        let mut exited = core
            .exited
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !exited.contains_key(&(index - 1)) {
            exited = core.exited_cv.wait(exited).unwrap();
        }
        if let Some(costs) = exited.remove(&(index - 1)) {
            opt.costs = costs;
        }
    }

    /// Post the flushed block's exited cost model where block `index+1`'s
    /// worker will consume it (and wake it).
    fn record_exit_costs(core: &Core, index: usize, costs: DeflateCosts) {
        core.exited
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(index, costs);
        core.exited_cv.notify_all();
    }
}

/// The block loop's loop-carried fill state of [`run`], hoisted verbatim from
/// the ~13 stack locals it used to thread across DEFLATE blocks
/// (audit §E3 / ranked plan item #8; `docs/board/audit-2026-09-26.md`).
/// A FIELD HOIST, not a redesign: every field is one pre-hoist local — same
/// name, same initial value, same update sites — so the fill loop, the flush
/// sites, and the lever-0 anatomy regions behave exactly as before.
///
/// The struct is what makes the flush-overlap shared-state surface readable:
/// under `near-opt-parallel-flush`, what flush k must see from fill k is
/// precisely the fields the `snapshot_and_dispatch` sites copy out
/// (`split_stats`, the `prev_*` pair, plus the `Optimizer`-side
/// `match_cache[..cache_ptr]` / `match_len_freqs` regions) — a reader lists
/// fields, not variables. Deliberately NOT hoisted: the bt matchfinder
/// (`fill_mf`, [`NearOptFill`]) and the [`Optimizer`] stay where they are.
struct ChunkFillState {
    /// Matchfinder window bookkeeping (indices into `buf`): the current
    /// window's base, the global walk cursor, and where the next slide
    /// fires (`in_next + remaining.min(WINDOW_SIZE)`).
    in_cur_base: usize,
    in_next: usize,
    in_next_slide: usize,
    /// bt rolling-hash seeds (`[hash3, hash4]`): the chain state each
    /// `get_matches` / `skip_byte` advances, carried from the dict-seeding
    /// pass through every block.
    next_hashes: [u32; 2],
    /// Write cursor into `opt.match_cache` (state in `opt`, cursor here):
    /// zeroed at init, walked forward per position, walked BACK to the
    /// chosen end at a rewind (then compacted to `cache_len_rewound`), or
    /// reset to 0 at a straight block end.
    cache_ptr: usize,
    /// The current block's split / end-block-check observations
    /// (`deflate_near_optimal_init_stats` zero state), compacted
    /// (`clear_old_observations`) or reset at each block end.
    split_stats: BlockSplitStats,
    /// Per-position match-length frequencies since the last `merge_stats`
    /// fold into `opt.match_len_freqs`; zeroed after every merge.
    new_match_len_freqs: Vec<u32>,
    /// The previous block's ingest stats as the flush entered it —
    /// `optimize_and_flush`'s `prev_observations` / `prev_num_observations`
    /// carriers, pushed through `save_stats` after every flush. This pair is
    /// the flush's own shared input surface (snapshot-and-dispatch copies it
    /// verbatim under `near-opt-parallel-flush`).
    prev_observations: [u32; NUM_OBSERVATION_TYPES],
    prev_num_observations: u32,
    /// Whether the previous flush fell back to an only-literals block
    /// (raises the next block's `min_len`); the parallel dispatch arm
    /// ASSUMES false — the b5281a96 zero-flip finding plus the
    /// `STALE_FLAG` runtime guard keep the assumption honest.
    prev_block_used_only_literals: bool,
    /// Match-length caps, adjusted in place per position by
    /// `adjust_max_and_nice_len` and carried across positions and blocks.
    max_len: u32,
    nice_len: u32,
    /// Start of the current DEFLATE block in `buf`; set to the post-dict
    /// pass cursor here and moved to the (possibly rewound) block end at
    /// every block flush.
    in_block_begin: usize,
}

impl ChunkFillState {
    /// Fresh state at `run` entry: the pre-hoist initializers verbatim —
    /// window cursors at 0, hash seeds zeroed, the first slide point
    /// `in_end.min(WINDOW_SIZE)`, a fresh stats/freqs zero-block (the
    /// `deflate_near_optimal_init_stats` shape: `split_stats` /
    /// `new_match_len_freqs` zero; the Optimizer's `match_len_freqs` is
    /// zeroing itself in `Optimizer::new`), `nice_len` capped by
    /// `MAX_MATCH_LEN`.
    fn new(in_end: usize, params: &LevelParams) -> Self {
        ChunkFillState {
            in_cur_base: 0usize,
            in_next: 0usize,
            in_next_slide: in_end.min(WINDOW_SIZE),
            next_hashes: [0u32; 2],
            cache_ptr: 0usize,
            split_stats: BlockSplitStats::new(),
            new_match_len_freqs: vec![0u32; MAX_MATCH_LEN as usize + 1],
            prev_observations: [0u32; NUM_OBSERVATION_TYPES],
            prev_num_observations: 0u32,
            prev_block_used_only_literals: false,
            max_len: MAX_MATCH_LEN,
            nice_len: params.nice_match_length.min(MAX_MATCH_LEN),
            in_block_begin: 0usize,
        }
    }
}

/// Near-optimal driver. Compresses `buf[data_start..in_end]` into DEFLATE blocks
/// appended to `bw` (a preset dictionary in `buf[..data_start]` is seeded into
/// the matchfinder but not coded). Port of `deflate_compress_near_optimal`.
///
/// `statics` is `&'static` because the pool workers outlive this call's frame
/// (`near-opt-parallel-flush` flush workers; every other use is reference
/// sharing, unchanged). The only caller builds it from the process-wide
/// `OnceLock`, so this widening is free.
pub(super) fn run(
    buf: &[u8],
    data_start: usize,
    in_end: usize,
    params: &LevelParams,
    statics: &'static StaticCodes,
    bw: &mut BitWriter,
    is_last: bool,
    budget: HeaderBudget,
) {
    let mut opt = Box::new(Optimizer::new(budget));
    let mut fill_mf = NearOptFill::new();

    // LEVER #3 (feature `near-opt-parallel-flush`): the flush dispatcher.
    // `None` without the feature, on a single-CPU host, or after the stale
    // flag latched — every `None` arm is exactly today's serial code (see the
    // parallel_flush module doc for the carriers audit and the guard).
    #[cfg(feature = "near-opt-parallel-flush")]
    let mut flush_pipe = parallel_flush::Dispatcher::maybe_new(statics, budget);

    let depth = params.max_search_depth;

    // LEVER bt-probebudget: the per-descent probe budget, read once per run
    // (the knob is process-wide; feature-on arm drives only). Inert at the
    // depth winding: a budget >= depth is the unrestricted walk, and when
    // the feature is off this local and the cfg'd parameters do not exist.
    #[cfg(feature = "near-opt-bt-probebudget")]
    let bt_probe_budget = probe_budget();

    // ChunkFillState: the block loop's loop-carried fill locals, hoisted
    // into one struct (audit §E3 / item #8). Construct BEFORE the dict pass
    // — `next_hashes` and the window indices must flow into the seeding
    // loop below and out into the block loop with the seeding pass's
    // updates intact.
    let mut fill = ChunkFillState::new(in_end, params);

    // Seed a preset dictionary (untested in this increment; dict is always empty
    // here). Insert positions [0, data_start) into the bt tree without coding.
    while fill.in_next < data_start {
        let remaining = in_end - fill.in_next;
        if fill.in_next == fill.in_next_slide {
            fill_mf.slide_window();
            fill.in_cur_base = fill.in_next;
            fill.in_next_slide = fill.in_next + remaining.min(WINDOW_SIZE);
        }
        let mut ml = MAX_MATCH_LEN;
        let mut nl = fill.nice_len;
        adjust_max_and_nice_len(&mut ml, &mut nl, remaining);
        if ml >= BT_MATCHFINDER_REQUIRED_NBYTES {
            fill_mf.skip_byte(
                buf,
                fill.in_cur_base,
                (fill.in_next - fill.in_cur_base) as isize,
                nl,
                depth,
                #[cfg(feature = "near-opt-bt-probebudget")]
                bt_probe_budget,
                &mut fill.next_hashes,
            );
        }
        fill.in_next += 1;
    }

    fill.in_block_begin = fill.in_next;

    loop {
        // Starting a new DEFLATE block.
        let in_max_block_end = choose_max_block_end(fill.in_block_begin, in_end);
        let mut prev_end_block_check: Option<usize> = None;
        let mut change_detected = false;
        let mut next_observation = fill.in_next;

        // [flipsafe] Serialize the ONE unserved freshness edge. The dispatch
        // arms below assume the previous block's only-literals verdict was
        // `false` (the serial arm's other value); the settle here takes that
        // verdict EXACTLY (waiting only where the fp-soundness contract
        // permits a proven-early false), so `min_len` below re-derives
        // bit-for-bit what the serial arm derives — on every corpus, at
        // every flip rate. When the parallel arm resolves early with the
        // proven `false`, the wait costs nothing beyond the already-elided
        // fill-to-flush overlap (see `parallel_flush::settle_poison` and the
        // fp-soundness note on `POISON_SETTLES`).
        #[cfg(all(
            feature = "near-opt-parallel-flush",
            feature = "near-opt-parallel-flush-flipsafe"
        ))]
        if flush_pipe.is_some() {
            fill.prev_block_used_only_literals =
                flush_pipe.as_mut().expect("checked Some").settle_poison();
        }

        let min_len = if fill.prev_block_used_only_literals {
            MAX_MATCH_LEN + 1
        } else {
            calculate_min_match_len(&buf[fill.in_block_begin..in_max_block_end], depth)
        };

        // ## Soundness invariant (unchecked `match_cache` writes — forward fill)
        //
        // `opt.match_cache` is sized `MATCH_CACHE_TOTAL == MATCH_CACHE_LENGTH +
        // MAX_MATCHES_PER_POS + (MAX_MATCH_LEN - 1)` (`Optimizer::new`) — the
        // exact libdeflate slop (`:571-573`) that guarantees room for one more
        // FULL position's worth of writes (a header + up to `MAX_MATCHES_PER_POS`
        // matches, or up to `MAX_MATCH_LEN - 1` skip-header writes) after the
        // loop's own `cache_ptr >= MATCH_CACHE_LENGTH` overflow check fires. This
        // is the SAME invariant `find_min_cost_path`'s Tranche-1 unchecked reads
        // already trust ("cptr/mi walk match_cache within the forward pass's
        // contiguous write region") — this increment makes the write side that
        // produces that region unchecked too.
        //
        // LIVE SUBJECTION: one `anatomy_wall_time!` per OUTER-loop iteration
        // wraps the whole inner fill loop (per-internal-block granularity —
        // the contract; per-position timing is contract-forbidden). The
        // inner loop's `continue`/`break` both target this loop, which lives
        // INSIDE the timer's body block, so the accounting stays correct.
        crate::anatomy_wall_time!(near_opt_fill_ns, near_opt_fill_calls, {
            loop {
                let remaining = in_end - fill.in_next;

                // Slide the window forward if needed.
                if fill.in_next == fill.in_next_slide {
                    fill_mf.slide_window();
                    fill.in_cur_base = fill.in_next;
                    fill.in_next_slide = fill.in_next + remaining.min(WINDOW_SIZE);
                }

                // Find and cache matches at the current position.
                let matches_start = fill.cache_ptr;
                let mut best_len = 0u32;
                adjust_max_and_nice_len(&mut fill.max_len, &mut fill.nice_len, remaining);
                if fill.max_len >= BT_MATCHFINDER_REQUIRED_NBYTES {
                    let n = fill_mf.get_matches(
                        buf,
                        fill.in_cur_base,
                        (fill.in_next - fill.in_cur_base) as isize,
                        fill.max_len,
                        fill.nice_len,
                        depth,
                        #[cfg(feature = "near-opt-bt-probebudget")]
                        bt_probe_budget,
                        &mut fill.next_hashes,
                        &mut opt.match_cache[matches_start..],
                    );
                    fill.cache_ptr = matches_start + n;
                    if n > 0 {
                        // SAFETY: see the soundness invariant above; `cache_ptr - 1
                        // == matches_start + n - 1` is a slot `get_matches` just
                        // wrote (`n <= MAX_MATCHES_PER_POS` slots from
                        // `matches_start`, within the cache's slop capacity).
                        debug_assert!(fill.cache_ptr - 1 < opt.match_cache.len());
                        best_len = unsafe {
                            opt.match_cache.get_unchecked(fill.cache_ptr - 1).length as u32
                        };
                    }
                }

                // Observe a match or literal for the split / cost statistics.
                if fill.in_next >= next_observation {
                    if best_len >= min_len {
                        fill.split_stats.observe_match(best_len);
                        next_observation = fill.in_next + best_len as usize;
                        fill.new_match_len_freqs[best_len as usize] += 1;
                    } else {
                        fill.split_stats.observe_literal(buf[fill.in_next]);
                        next_observation = fill.in_next + 1;
                    }
                }

                // Write this position's cache header (num matches, literal byte).
                // SAFETY: see the soundness invariant above (`cache_ptr` bound).
                debug_assert!(fill.cache_ptr < opt.match_cache.len());
                unsafe {
                    let hdr = opt.match_cache.get_unchecked_mut(fill.cache_ptr);
                    hdr.length = (fill.cache_ptr - matches_start) as u16;
                    hdr.offset = buf[fill.in_next] as u16;
                }
                fill.in_next += 1;
                fill.cache_ptr += 1;

                // Skip the interior of a very long match (don't cache its bytes).
                if best_len >= MIN_MATCH_LEN && best_len >= fill.nice_len {
                    let mut skip = best_len - 1;
                    loop {
                        let remaining = in_end - fill.in_next;
                        if fill.in_next == fill.in_next_slide {
                            fill_mf.slide_window();
                            fill.in_cur_base = fill.in_next;
                            fill.in_next_slide = fill.in_next + remaining.min(WINDOW_SIZE);
                        }
                        adjust_max_and_nice_len(&mut fill.max_len, &mut fill.nice_len, remaining);
                        if fill.max_len >= BT_MATCHFINDER_REQUIRED_NBYTES {
                            fill_mf.skip_byte(
                                buf,
                                fill.in_cur_base,
                                (fill.in_next - fill.in_cur_base) as isize,
                                fill.nice_len,
                                depth,
                                #[cfg(feature = "near-opt-bt-probebudget")]
                                bt_probe_budget,
                                &mut fill.next_hashes,
                            );
                        }
                        // SAFETY: see the soundness invariant above (`cache_ptr` bound).
                        debug_assert!(fill.cache_ptr < opt.match_cache.len());
                        unsafe {
                            let hdr = opt.match_cache.get_unchecked_mut(fill.cache_ptr);
                            hdr.length = 0;
                            hdr.offset = buf[fill.in_next] as u16;
                        }
                        fill.in_next += 1;
                        fill.cache_ptr += 1;
                        skip -= 1;
                        if skip == 0 {
                            break;
                        }
                    }
                }

                // Maximum block length or end of input reached?
                if fill.in_next >= in_max_block_end {
                    break;
                }
                // Match cache overflowed?
                if fill.cache_ptr >= MATCH_CACHE_LENGTH {
                    break;
                }
                // Not ready to check for a block end (again)?
                if !fill
                    .split_stats
                    .ready_to_check_block(fill.in_next - fill.in_block_begin, in_end - fill.in_next)
                {
                    continue;
                }
                // Would ending the block be worthwhile?
                if fill
                    .split_stats
                    .do_end_block_check((fill.in_next - fill.in_block_begin) as u32)
                {
                    change_detected = true;
                    break;
                }
                // Not worthwhile: merge the recent stats and remember this point.
                merge_stats(
                    &mut fill.split_stats,
                    &mut opt.match_len_freqs,
                    &mut fill.new_match_len_freqs,
                );
                prev_end_block_check = Some(fill.in_next);
            }
        });

        // Choose the block end + the item sequence, then flush.
        let rewind_end = if change_detected {
            prev_end_block_check
        } else {
            None
        };
        if let Some(in_block_end) = rewind_end {
            let block_length = in_block_end - fill.in_block_begin;
            let is_first = fill.in_block_begin == data_start;
            let mut num_bytes_to_rewind = fill.in_next - in_block_end;

            // Rewind the match cache to the chosen block end.
            // SAFETY: `cache_ptr` only ever walks backward here, starting
            // `< orig_cache_ptr <= opt.match_cache.len()` and stepping onto
            // header slots the forward fill above already wrote (a header's
            // `length` is exactly its own match count, so subtracting it lands
            // on the PRECEDING header) — the same backward-walk invariant
            // `find_min_cost_path` relies on for the same array.
            let orig_cache_ptr = fill.cache_ptr;
            while num_bytes_to_rewind != 0 {
                fill.cache_ptr -= 1;
                debug_assert!(fill.cache_ptr < opt.match_cache.len());
                fill.cache_ptr -=
                    unsafe { opt.match_cache.get_unchecked(fill.cache_ptr).length as usize };
                num_bytes_to_rewind -= 1;
            }
            let cache_len_rewound = orig_cache_ptr - fill.cache_ptr;
            let block_cache_end = fill.cache_ptr;

            #[cfg(feature = "near-opt-parallel-flush")]
            let prev_used_only_literals = match flush_pipe.as_mut() {
                // The parallel-flush dispatch: hand the flush sub-phase to a
                // pool
                // worker with fill-instant snapshots of every carrier; the
                // only chunk-visible boolean result (the only-literals
                // backedge) is ASSUMED false here — the zero-flip
                // finding makes the assumption true on the bench corpora,
                // and finish_and_write's chunk-end guard is what keeps it
                // honest (see the parallel_flush module doc).
                Some(pipe) => {
                    pipe.snapshot_and_dispatch(
                        buf[fill.in_block_begin..in_block_end].to_vec(),
                        opt.match_cache[..block_cache_end].to_vec(),
                        opt.match_len_freqs.clone(),
                        fill.split_stats.clone(),
                        fill.prev_observations,
                        fill.prev_num_observations,
                        is_first,
                        false,
                        *params,
                    );
                    false
                }
                None => crate::anatomy_wall_time!(near_opt_flush_ns, near_opt_flush_calls, {
                    let __flush_guard =
                        crate::compress::deflate::anatomy_wall::NearOptFlushGuard::enter();
                    opt.optimize_and_flush(
                        buf,
                        fill.in_block_begin,
                        block_length,
                        block_cache_end,
                        is_first,
                        false,
                        params,
                        statics,
                        &fill.split_stats,
                        &fill.prev_observations,
                        fill.prev_num_observations,
                        bw,
                        None,
                    )
                }),
            };
            #[cfg(not(feature = "near-opt-parallel-flush"))]
            let prev_used_only_literals =
                crate::anatomy_wall_time!(near_opt_flush_ns, near_opt_flush_calls, {
                    let __flush_guard =
                        crate::compress::deflate::anatomy_wall::NearOptFlushGuard::enter();
                    opt.optimize_and_flush(
                        buf,
                        fill.in_block_begin,
                        block_length,
                        block_cache_end,
                        is_first,
                        false,
                        params,
                        statics,
                        &fill.split_stats,
                        &fill.prev_observations,
                        fill.prev_num_observations,
                        bw,
                    )
                });
            fill.prev_block_used_only_literals = prev_used_only_literals;

            // Move the rewound tail back to the start of the cache.
            opt.match_cache
                .copy_within(fill.cache_ptr..fill.cache_ptr + cache_len_rewound, 0);
            fill.cache_ptr = cache_len_rewound;

            save_stats(
                &fill.split_stats,
                &mut fill.prev_observations,
                &mut fill.prev_num_observations,
            );
            // Clear the flushed block's stats, keep the next block's beginning.
            fill.split_stats.clear_old_observations();
            for f in opt.match_len_freqs.iter_mut() {
                *f = 0;
            }
            fill.in_block_begin = in_block_end;
        } else {
            let block_length = fill.in_next - fill.in_block_begin;
            let is_first = fill.in_block_begin == data_start;
            // BFINAL only on the last internal block AND only if this is the
            // last chunk of the stream; a non-final chunk closes with the
            // caller-appended sync-flush marker instead.
            let is_final = is_last && fill.in_next == in_end;

            merge_stats(
                &mut fill.split_stats,
                &mut opt.match_len_freqs,
                &mut fill.new_match_len_freqs,
            );

            #[cfg(feature = "near-opt-parallel-flush")]
            let prev_used_only_literals = match flush_pipe.as_mut() {
                // LEVER #3 dispatch (final-branch): same contract as the
                // rewind branch above. `is_final` is known at dispatch (it
                // only depends on the fill's own position).
                Some(pipe) => {
                    pipe.snapshot_and_dispatch(
                        buf[fill.in_block_begin..fill.in_next].to_vec(),
                        opt.match_cache[..fill.cache_ptr].to_vec(),
                        opt.match_len_freqs.clone(),
                        fill.split_stats.clone(),
                        fill.prev_observations,
                        fill.prev_num_observations,
                        is_first,
                        is_final,
                        *params,
                    );
                    false
                }
                None => crate::anatomy_wall_time!(near_opt_flush_ns, near_opt_flush_calls, {
                    let __flush_guard =
                        crate::compress::deflate::anatomy_wall::NearOptFlushGuard::enter();
                    opt.optimize_and_flush(
                        buf,
                        fill.in_block_begin,
                        block_length,
                        fill.cache_ptr,
                        is_first,
                        is_final,
                        params,
                        statics,
                        &fill.split_stats,
                        &fill.prev_observations,
                        fill.prev_num_observations,
                        bw,
                        None,
                    )
                }),
            };
            #[cfg(not(feature = "near-opt-parallel-flush"))]
            let prev_used_only_literals =
                crate::anatomy_wall_time!(near_opt_flush_ns, near_opt_flush_calls, {
                    let __flush_guard =
                        crate::compress::deflate::anatomy_wall::NearOptFlushGuard::enter();
                    opt.optimize_and_flush(
                        buf,
                        fill.in_block_begin,
                        block_length,
                        fill.cache_ptr,
                        is_first,
                        is_final,
                        params,
                        statics,
                        &fill.split_stats,
                        &fill.prev_observations,
                        fill.prev_num_observations,
                        bw,
                    )
                });
            fill.prev_block_used_only_literals = prev_used_only_literals;

            fill.cache_ptr = 0;
            save_stats(
                &fill.split_stats,
                &mut fill.prev_observations,
                &mut fill.prev_num_observations,
            );
            // init_stats: reset split stats + match_len_freqs for the next block.
            fill.split_stats.reset();
            for f in opt.match_len_freqs.iter_mut() {
                *f = 0;
            }
            for f in fill.new_match_len_freqs.iter_mut() {
                *f = 0;
            }
            fill.in_block_begin = fill.in_next;
        }

        if fill.in_next == in_end {
            break;
        }
    }

    // LEVER #3 writeback: consume the finished flush buffers IN BLOCK ORDER,
    // joining the pool. The dispatch order plus this in-order repack (with
    // `BitWriter::append_fragment`'s bit-exact pending-byte shifting) is what
    // makes the parallel chunk byte-identical to the serial chunk; the
    // returned flip tally is the runtime guard it applies for later chunks.
    #[cfg(feature = "near-opt-parallel-flush")]
    if let Some(pipe) = flush_pipe.take() {
        pipe.finish_and_write(bw);
    }
}

/// `deflate_near_optimal_merge_stats`: fold the recent split observations and the
/// new match-length frequencies into the running totals.
fn merge_stats(
    split_stats: &mut BlockSplitStats,
    match_len_freqs: &mut [u32],
    new_match_len_freqs: &mut [u32],
) {
    split_stats.merge_new_observations();
    for (dst, src) in match_len_freqs
        .iter_mut()
        .zip(new_match_len_freqs.iter_mut())
    {
        *dst += *src;
        *src = 0;
    }
}

/// `deflate_near_optimal_save_stats`.
fn save_stats(
    split_stats: &BlockSplitStats,
    prev_observations: &mut [u32; NUM_OBSERVATION_TYPES],
    prev_num_observations: &mut u32,
) {
    *prev_observations = *split_stats.observations();
    *prev_num_observations = split_stats.num_observations();
}

#[cfg(test)]
mod tests {
    // near_optimal -> parse(super) -> deflate(super::super); encode_gzip_bytes_to_vec /
    // encode_deflate_bytes_to_vec live in deflate::mod.
    use super::super::super::{encode_deflate_bytes_to_vec, encode_gzip_bytes_to_vec};
    use std::io::Read;

    fn decode(gz: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        flate2::read::GzDecoder::new(gz)
            .read_to_end(&mut out)
            .expect("flate2 decode");
        out
    }

    #[test]
    fn near_optimal_roundtrips_levels_10_11_12() {
        let mut data = Vec::new();
        let phrase = b"near-optimal deflate must roundtrip byte for byte across blocks. ";
        for i in 0..12000 {
            data.extend_from_slice(phrase);
            if i % 11 == 0 {
                data.extend_from_slice(format!("<{i}>").as_bytes());
            }
        }
        for level in [10u32, 11, 12] {
            let gz = encode_gzip_bytes_to_vec(&data, level);
            assert_eq!(decode(&gz), data, "L{level} roundtrip");
        }
    }

    #[test]
    fn near_optimal_beats_lazy2_on_text() {
        // The DP should not be WORSE than the L9 lazy2 parse on compressible text.
        let mut data = Vec::new();
        let phrase = b"the near optimal parser weighs fractional bit costs. ";
        for _ in 0..8000 {
            data.extend_from_slice(phrase);
        }
        let l9 = encode_deflate_bytes_to_vec(&data, 9).len();
        let l12 = encode_deflate_bytes_to_vec(&data, 12).len();
        assert!(
            l12 <= l9,
            "L12 near-optimal ({l12}) worse than L9 lazy2 ({l9})"
        );
    }
}
