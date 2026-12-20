//! C: `vendor/libdeflate/lib/deflate_compress.c:2393` and `:4050` —
//! `deflate_compress_none` (the level 0 "compressor") and
//! `libdeflate_deflate_compress` (the public entry point).
//!
//! # `max_passthrough_size` is why short inputs never reach a parser
//!
//! `libdeflate_deflate_compress` routes any input of `max_passthrough_size` bytes or
//! fewer straight to `deflate_compress_none`, and the level map sets that to
//! `55 - 4 * level` (so 51 at level 1, 19 at level 9) — or `SIZE_MAX` at level 0.
//!
//! This is not a fast path that happens to also be correct: `deflate_flush_block`
//! ASSERTs `block_length >= MIN_BLOCK_LENGTH || (is_final_block && block_length > 0)`,
//! so a zero-length input reaching it is undefined behaviour in the C (it computes
//! `DIV_ROUND_UP(0, 65535) - 1`, which underflows). The passthrough is what guarantees
//! that never happens. A port that skips it appears to work on every non-empty input
//! and then produces garbage — or, in Rust, panics — on the empty one.

use super::bitstream::DeflateOutputBitstream;
use super::compress_fastest::{deflate_compress_fastest, FastestState};
use super::compress_greedy::{deflate_compress_greedy, GreedyState};
use super::compress_lazy::{deflate_compress_lazy, deflate_compress_lazy2};
use super::flush::Compressor;
use super::{DEFLATE_BLOCKTYPE_UNCOMPRESSED, DEFLATE_MAX_MATCH_LEN};

/// C stores parser-private scratch in a union: only the implementation selected
/// for this compressor exists.  Levels are immutable after construction, so an
/// enum gives Rust the same lifetime and allocation behavior without a manual
/// union or drop bookkeeping.
enum ParserState {
    None,
    /// Keep only the selected arm, but do not touch its large tables until an
    /// input actually crosses the stored-block boundary.  C allocates one
    /// compressor object and likewise leaves parser scratch untouched for this
    /// path; eagerly zeroing Rust's separately allocated tables made a one-byte
    /// level-3 request pay tens of microseconds for work it cannot use.
    Fastest(Option<FastestState>),
    Greedy(Option<GreedyState>),
}

/// C: `deflate_compress_none(const u8 *in, size_t in_nbytes, u8 *out,
/// size_t out_nbytes_avail)` (:2393)
///
/// This is the level 0 "compressor". It always outputs uncompressed blocks. Returns
/// the number of bytes written, or 0 if the output buffer is too small.
pub(crate) fn deflate_compress_none(
    r#in: &[u8],
    in_nbytes: usize,
    out: &mut [core::mem::MaybeUninit<u8>],
) -> usize {
    #[inline(always)]
    fn write_bytes(dst: &mut [core::mem::MaybeUninit<u8>], src: &[u8]) {
        debug_assert_eq!(dst.len(), src.len());
        // SAFETY: `dst` and `src` are disjoint valid slices of equal length.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr() as *mut u8, src.len());
        }
    }

    let mut in_next: usize = 0;
    let in_end: usize = in_nbytes;
    let mut out_next: usize = 0;
    let out_end: usize = out.len();

    // If the input is zero-length, we still must output a block in order for the
    // output to be a valid DEFLATE stream. Handle this case specially to avoid
    // potentially passing NULL to memcpy() below.
    if in_nbytes == 0 {
        if out_end < 5 {
            return 0;
        }
        // BFINAL and BTYPE
        out[0].write(1 | ((DEFLATE_BLOCKTYPE_UNCOMPRESSED as u8) << 1));
        // LEN and NLEN
        write_bytes(&mut out[1..5], &0xFFFF_0000u32.to_le_bytes());
        return 5;
    }

    loop {
        let mut bfinal: u8 = 0;
        let mut len: usize = u16::MAX as usize;

        if in_end - in_next <= u16::MAX as usize {
            bfinal = 1;
            len = in_end - in_next;
        }
        if out_end - out_next < 5 + len {
            return 0;
        }
        // Output BFINAL and BTYPE. The stream is already byte-aligned here, so this
        // step always requires outputting exactly 1 byte.
        out[out_next].write(bfinal | ((DEFLATE_BLOCKTYPE_UNCOMPRESSED as u8) << 1));
        out_next += 1;

        // Output LEN and NLEN, then the data itself.
        write_bytes(
            &mut out[out_next..out_next + 2],
            &(len as u16).to_le_bytes(),
        );
        out_next += 2;
        write_bytes(
            &mut out[out_next..out_next + 2],
            &(!(len as u16)).to_le_bytes(),
        );
        out_next += 2;
        write_bytes(
            &mut out[out_next..out_next + len],
            &r#in[in_next..in_next + len],
        );
        out_next += len;
        in_next += len;

        if in_next == in_end {
            break;
        }
    }

    out_next
}

/// The ported subset of `struct libdeflate_compressor`'s configuration. C: `:466` and
/// the level map at `:3874`.
///
/// Levels 0-9 are wired up. Higher vendor levels use near-optimal parsing and
/// remain outside this isolated port; `new` returns `None` for them rather
/// than silently selecting a different algorithm.
pub(crate) struct LdxCompressor {
    pub(crate) compression_level: u32,
    /// C: `c->max_passthrough_size` (:468)
    pub(crate) max_passthrough_size: usize,
    /// C: `c->nice_match_length`
    pub(crate) nice_match_length: u32,
    /// C: `c->max_search_depth`
    pub(crate) max_search_depth: u32,
    /// Not in C (libdeflate has no good_length). The zlib/gzip/pigz `good_match`
    /// rule: when the current best match is already >= good_match, quarter the
    /// chain walk (zlib `deflate_slow`). The legacy zlib arm carried it and won
    /// the L6 cells with it (see `level_uses_ldx`); 0 disables.
    pub(crate) good_match: u32,
    /// The far-len-3 cost gate (legacy `far_len3` module): accept a len-3 match
    /// at a far offset only when the block's cost model says it beats the three
    /// literals it replaces. L3 only; off everywhere else (see the level map).
    pub(crate) far_len3_gate: bool,
    /// The L3 sparse-blocks split-hold + 4096-cutoff modulator (legacy
    /// `lazy_sparse_len3_guard_mul`); 0 disables.
    pub(crate) sparse_split_guard_mul: u32,
    pub(crate) c: Compressor,
    parser: ParserState,
}

impl LdxCompressor {
    /// C: `libdeflate_alloc_compressor_ex` (:3874), for levels 0-9.
    pub(crate) fn new(compression_level: u32) -> Option<Self> {
        // C: `c->max_passthrough_size = 55 - (compression_level * 4);` (:3919)
        let mut max_passthrough_size = 55usize.wrapping_sub(compression_level as usize * 4);
        // C: the level -> config map at :3919-3990, ported verbatim for the levels whose
        // compressor exists. CLAUDE.md clause 5: no test pins these VALUES; the
        // invariant test lives in `compress_greedy` and checks that effort RISES.
        // MEASUREMENT-ONLY override (`ladder-tune` feature, never in default, no
        // production caller reads the env in shipped builds): `GZIPPY_LDX_CFG=<level>:<depth>:<nice>[:<good>]`
        // replaces that ONE level's triple so the config space is bisectable on
        // the port itself (the residual-card probe surface for the cadence band).
        #[cfg(feature = "ladder-tune")]
        let mut cfg_override: Option<(u32, u32, u32)> = None;
        #[cfg(feature = "ladder-tune")]
        for (lvl, depth, nice, good) in std::env::var("GZIPPY_LDX_CFG")
            .ok()
            .map(|raw| {
                raw.split(',')
                    .filter_map(|seg| {
                        let mut it = seg.split(':');
                        let l: u32 = it.next()?.parse().ok()?;
                        let d: u32 = it.next()?.parse().ok()?;
                        let n: u32 = it.next()?.parse().ok()?;
                        let g: u32 = it.next().and_then(|x| x.parse().ok()).unwrap_or(0);
                        Some((l, d, n, g))
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
        {
            if lvl == compression_level {
                cfg_override = Some((depth, nice, good));
            }
        }

        let (max_search_depth, nice_match_length, good_match) = match compression_level {
            0 => {
                // C: `c->impl = NULL; c->max_passthrough_size = SIZE_MAX;` (:3922)
                max_passthrough_size = usize::MAX;
                (0, 0, 0)
            }
            // C: `c->impl = deflate_compress_fastest;` (:3926). `max_search_depth` is
            // unused at this level — it is hardcoded in ht_matchfinder.h.
            // No chain walk at this level, so good_match is inert.
            1 => (0, 32, 0),
            // C: `c->impl = deflate_compress_greedy;` (:3931, :3936, :3941)
            2 => (6, 10, 0),
            // L3 DIVERGES FROM LIBDEFLATE ON PURPOSE: libdeflate's L3 is
            // GREEDY(12,14); ours is ZLIB-STYLE LAZY(12,14) plus the far-len-3
            // cost gate (accept far len-3 when it beats the three literals it
            // replaces) and the 224x sparse-blocks split hold. The config
            // matches origin/main's L3 LevelParams EXACTLY (depth 12 — NOT 8:
            // branch commit 37cb96c7 lowered the legacy arm's depth to 8 as a
            // WALL tweak; that is a lost regression the port does not inherit —
            // the port must reproduce the winning incumbent). Both arms' lazy
            // parsers are Rust ports of the same C and agree byte-for-byte at
            // equal configs (see the L5-L7 note below).
            3 => (12, 14, 0),
            4 => (16, 30, 0),
            // C: `c->impl = deflate_compress_lazy;` (:3946, :3951, :3956)
            // L5: UNCHANGED libdeflate config — the zlib-arm pair (24, 8) lost
            // the L5 probe (dovi -4,149 B, logs +134,778 B); the lever is L6/L7
            // only. L6-L7: the zlib arm's depth + good_match pair (winning
            // config: good_length 8/32, chain 128/256). The port and the legacy
            // L6/L7 arm agree byte-for-byte when the configs agree; whether the
            // router sends a level here is `level_uses_ldx` in
            // `src/compress/deflate/mod.rs`.
            5 => (16, 30, 0),
            6 => (128, 65, 8),
            7 => (256, 130, 32),
            // C: `c->impl = deflate_compress_lazy2;` (:3961, :3967)
            8 => (300, DEFLATE_MAX_MATCH_LEN, 0),
            9 => (600, DEFLATE_MAX_MATCH_LEN, 0),
            _ => return None,
        };
        // The override shadows the table ONLY under the measurement feature;
        // shipped builds keep the table's own triple with no cfg dance.
        #[cfg(feature = "ladder-tune")]
        let (max_search_depth, nice_match_length, good_match) =
            cfg_override.unwrap_or((max_search_depth, nice_match_length, good_match));

        let (far_len3_gate, sparse_split_guard_mul) = match compression_level {
            // ADJUDICATED — SHIPPED, not a probe row. The L5 card came from the
            // 2026-09-28 residual board (the fingerprint diff named 50,210
            // len-3 tokens in gzip's access.log stream where ours carried
            // zero); PR #410 (b2eca3bc) shipped the row armed on 2026-09-29,
            // and PR #442's adversarial re-measurement adjudicated it: main vs
            // row-disarmed, 34 members (-5 -p1 -n), the ARMED row wins the
            // aggregate (-263 B, -0.0066% on the composed corpus; every
            // per-member delta inside the 0.1% tie band) with the wall TIED at
            // -p1 and -p4 (all deltas <=1.9%, inside the measured A/A noise
            // floor; 68/68 outputs round-trip on both arms). The PR's disarm
            // failed its own `tie = NO-SHIP` falsifier line and was closed
            // unmerged — this row stays shipped as an ordinary size/wall
            // lever, in the same family as the `8 => (true, 224)` arm below
            // (the L8 SIZE-RECLAIM lever, #453) and `far_len3_gate: true` at
            // `level.rs:914` (L3 — lever 6165d87f) / `level.rs:1061` (L8).
            // Receipt: `.review-tmp/p442.md`. What REMAINS measurement-only:
            // the `ladder-tune`-gated `GZIPPY_LDX_*` probing just below — a
            // shipped binary reads neither env — so any further gate variant
            // (retuning the 224x modulator; the disarm variant, which lives
            // armed under `ladder-tune`-only on the closed branch
            // `compress/ldx-l5-farlen3-off`) is probed there, never by editing
            // a shipped row; and re-opening the disarm question must sweep the
            // WHOLE size board (15 of the 32 members the branch measured
            // change bytes when the row flips), not just the residual members
            // that named the card.
            3 => (true, 224),
            5 => (true, 224),
            // SIZE-RECLAIM LEVER (byte-freedom): Lazy2-300 ties libdeflate -8
            // on aggregate and sits +4..+7 B on members 023/024/028 — arm the
            // far-len-3 cost gate (near-3s at the ~-1 B/len-3 ask) so the
            // depth-300 chains can convert those near-ties. Accept-only: it
            // prices the arc against its 3 literals at emit time and changes
            // no probe/chain-walk volume.
            8 => (true, 224),
            _ => (false, 0),
        };

        let parser = match compression_level {
            0 => ParserState::None,
            1 => ParserState::Fastest(None),
            2..=9 => ParserState::Greedy(None),
            _ => unreachable!("unported levels returned above"),
        };

        Some(Self {
            compression_level,
            max_passthrough_size,
            max_search_depth,
            nice_match_length,
            good_match,
            far_len3_gate,
            sparse_split_guard_mul,
            c: Compressor::new(),
            parser,
        })
    }

    /// C: `libdeflate_deflate_compress(...)` (:4050)
    ///
    /// Returns the compressed size in bytes, or 0 if the output buffer is too small.
    pub(crate) fn compress(&mut self, r#in: &[u8], in_nbytes: usize, out: &mut [u8]) -> usize {
        // SAFETY: `&mut [u8]` has identical layout to `&mut [MaybeUninit<u8>]`,
        // and `compress_uninit` only writes initialized bytes.
        let out_uninit = unsafe {
            core::slice::from_raw_parts_mut(
                out.as_mut_ptr() as *mut core::mem::MaybeUninit<u8>,
                out.len(),
            )
        };
        self.compress_uninit(r#in, in_nbytes, out_uninit)
    }

    /// Sound zero-init-free variant writing directly into uninitialized memory
    /// (such as `Vec::spare_capacity_mut()`).
    pub(crate) fn compress_uninit(
        &mut self,
        r#in: &[u8],
        in_nbytes: usize,
        out: &mut [core::mem::MaybeUninit<u8>],
    ) -> usize {
        // Every production caller passes `input.len()`.  Keep that boundary
        // contract checked: the matchfinders use unchecked input loads after this
        // entry point has selected the logical input extent.
        debug_assert!(in_nbytes <= r#in.len());

        // For extremely short inputs, or for compression level 0, just output
        // uncompressed blocks.
        if in_nbytes <= self.max_passthrough_size {
            return deflate_compress_none(r#in, in_nbytes, out);
        }

        // Initialize the output bitstream structure.
        let mut os = DeflateOutputBitstream::new_uninit(out);

        // Call the actual compression function. C: `(*c->impl)(c, in, in_nbytes, &os);`
        let max_search_depth = self.max_search_depth;
        let nice_match_length = self.nice_match_length;
        let good_match = self.good_match;
        let far_len3_gate = self.far_len3_gate;
        let sparse_split_guard_mul = self.sparse_split_guard_mul;
        // PROBE (zopfli #119, ladder-tune builds only — a shipped binary reads
        // neither env): the length-graded len-3/4/5 accept surface at the
        // residual board's priced levels (L4 greedy, L5 lazy). The tuple is
        // (LEN_GRADE armed, MIN3 armed); `GZIPPY_LDX_MIN3=1` arms the gate —
        // the content heuristic's min_len is relieved to give the sheet
        // candidates (the b2eca3bc honest zero starved it to death) and every
        // len-3 goes through the per-block cost sheet (near shadow priced,
        // greedy's fixed >4096 far guard widened into it).
        // `GZIPPY_LDX_LEN_GRADE=1` layers #119's length grades on top:
        // margin-free len-3 within 1024, and the sheet catching near len-4
        // beyond 2048 / len-5 beyond 4096.
        #[cfg(feature = "ladder-tune")]
        let ldx_probe: Option<(bool, bool)> = if matches!(self.compression_level, 4 | 5)
            && std::env::var("GZIPPY_LDX_MIN3").ok().as_deref() == Some("1")
        {
            Some((
                true,
                std::env::var("GZIPPY_LDX_LEN_GRADE").ok().as_deref() == Some("1"),
            ))
        } else {
            None
        };
        // PROBE (zlib-ng deflate_medium, ladder-tune builds only — a shipped
        // binary reads neither env): `GZIPPY_LDX_MEDIUM=1` routes the L4 arm to
        // `compress_medium::deflate_compress_medium` — the vendor-precedented
        // look-ahead-probe + fizzle parser sharing greedy's knobs, accept
        // predicate and emission helpers (that module's header documents the
        // eight deviations from the vendor). Throttled to L4 for the
        // data.sqlite:L4:T1 pricing cell; every other level keeps the shipped
        // parser verbatim.
        #[cfg(feature = "ladder-tune")]
        let medium_probe = self.compression_level == 4
            && std::env::var("GZIPPY_LDX_MEDIUM").ok().as_deref() == Some("1");
        match (&mut self.parser, self.compression_level) {
            (ParserState::Fastest(p), 1) => deflate_compress_fastest(
                &mut self.c,
                p.get_or_insert_with(FastestState::new),
                r#in,
                in_nbytes,
                &mut os,
                nice_match_length,
            ),
            // L2 stays on libdeflate's greedy parser; L4 is the greedy arm of
            // the #119 probe (data.sqlite L4 cell) and — under
            // `GZIPPY_LDX_MEDIUM` — the zlib-ng-medium arm of the 2026-11-11 L4
            // rung; L3 runs the lazy parser (the measured divergence documented
            // in the level map) and is deliberately OUTSIDE the probe levels —
            // its shipped far-len-3 gate is a landed lever and must not move.
            // The far-len-3 gate and split-hold knobs are lazy-parser machinery
            // (L3) — the greedy parser takes no such parameters.
            (ParserState::Greedy(p), 2) => {
                #[cfg(feature = "ladder-tune")]
                deflate_compress_greedy(
                    &mut self.c,
                    p.get_or_insert_with(GreedyState::new),
                    r#in,
                    in_nbytes,
                    &mut os,
                    max_search_depth,
                    nice_match_length,
                    good_match,
                    ldx_probe,
                );
                #[cfg(not(feature = "ladder-tune"))]
                deflate_compress_greedy(
                    &mut self.c,
                    p.get_or_insert_with(GreedyState::new),
                    r#in,
                    in_nbytes,
                    &mut os,
                    max_search_depth,
                    nice_match_length,
                    good_match,
                );
            }
            (ParserState::Greedy(p), 4) => {
                // The medium arm exists only in a ladder-tune build (the module
                // itself is cfg'd out otherwise); shipped dispatch below is
                // byte-for-byte the old `2 | 4` arm.
                #[cfg(feature = "ladder-tune")]
                if medium_probe {
                    super::compress_medium::deflate_compress_medium(
                        &mut self.c,
                        p.get_or_insert_with(GreedyState::new),
                        r#in,
                        in_nbytes,
                        &mut os,
                        max_search_depth,
                        nice_match_length,
                        good_match,
                    );
                } else {
                    deflate_compress_greedy(
                        &mut self.c,
                        p.get_or_insert_with(GreedyState::new),
                        r#in,
                        in_nbytes,
                        &mut os,
                        max_search_depth,
                        nice_match_length,
                        good_match,
                        ldx_probe,
                    );
                }
                #[cfg(not(feature = "ladder-tune"))]
                deflate_compress_greedy(
                    &mut self.c,
                    p.get_or_insert_with(GreedyState::new),
                    r#in,
                    in_nbytes,
                    &mut os,
                    max_search_depth,
                    nice_match_length,
                    good_match,
                );
            }
            (ParserState::Greedy(p), 3) => {
                #[cfg(feature = "ladder-tune")]
                deflate_compress_lazy(
                    &mut self.c,
                    p.get_or_insert_with(GreedyState::new),
                    r#in,
                    in_nbytes,
                    &mut os,
                    max_search_depth,
                    nice_match_length,
                    good_match,
                    far_len3_gate,
                    sparse_split_guard_mul,
                    ldx_probe,
                );
                #[cfg(not(feature = "ladder-tune"))]
                deflate_compress_lazy(
                    &mut self.c,
                    p.get_or_insert_with(GreedyState::new),
                    r#in,
                    in_nbytes,
                    &mut os,
                    max_search_depth,
                    nice_match_length,
                    good_match,
                    far_len3_gate,
                    sparse_split_guard_mul,
                );
            }
            // C: `deflate_compress_lazy` is `_lazy_generic(..., false)` and
            // `deflate_compress_lazy2` is `_lazy_generic(..., true)`.
            (ParserState::Greedy(p), 5..=7) => {
                #[cfg(feature = "ladder-tune")]
                deflate_compress_lazy(
                    &mut self.c,
                    p.get_or_insert_with(GreedyState::new),
                    r#in,
                    in_nbytes,
                    &mut os,
                    max_search_depth,
                    nice_match_length,
                    good_match,
                    far_len3_gate,
                    sparse_split_guard_mul,
                    ldx_probe,
                );
                #[cfg(not(feature = "ladder-tune"))]
                deflate_compress_lazy(
                    &mut self.c,
                    p.get_or_insert_with(GreedyState::new),
                    r#in,
                    in_nbytes,
                    &mut os,
                    max_search_depth,
                    nice_match_length,
                    good_match,
                    far_len3_gate,
                    sparse_split_guard_mul,
                );
            }
            (ParserState::Greedy(p), 8..=9) => {
                #[cfg(feature = "ladder-tune")]
                deflate_compress_lazy2(
                    &mut self.c,
                    p.get_or_insert_with(GreedyState::new),
                    r#in,
                    in_nbytes,
                    &mut os,
                    max_search_depth,
                    nice_match_length,
                    good_match,
                    far_len3_gate,
                    sparse_split_guard_mul,
                    ldx_probe,
                );
                #[cfg(not(feature = "ladder-tune"))]
                deflate_compress_lazy2(
                    &mut self.c,
                    p.get_or_insert_with(GreedyState::new),
                    r#in,
                    in_nbytes,
                    &mut os,
                    max_search_depth,
                    nice_match_length,
                    good_match,
                    far_len3_gate,
                    sparse_split_guard_mul,
                );
            }
            _ => unreachable!("parser state must match the immutable compression level"),
        }

        // Return 0 if the output buffer is too small.
        if os.overflow {
            return 0;
        }

        // Write the final byte if needed. This can't overflow the output buffer
        // because deflate_flush_block() would have set the overflow flag if there
        // wasn't enough space remaining for the full final block.
        debug_assert!(os.bitcount <= 7);
        let mut n = os.next;
        if os.bitcount != 0 {
            debug_assert!(n < os.buf.len());
            os.buf[n].write(os.bitbuf as u8);
            n += 1;
        }

        // Return the compressed size in bytes.
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    fn inflate(bytes: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        flate2::read::DeflateDecoder::new(bytes)
            .read_to_end(&mut out)
            .expect("emitted stream must inflate");
        out
    }

    fn compress_at(level: u32, data: &[u8]) -> Vec<u8> {
        let mut c = LdxCompressor::new(level).expect("level must be ported");
        let mut out = vec![0u8; data.len() * 2 + 4096];
        let n = c.compress(data, data.len(), &mut out);
        assert!(n > 0, "level {level}: output buffer reported too small");
        out.truncate(n);
        out
    }

    #[test]
    fn allocates_only_the_parser_selected_by_level() {
        assert!(matches!(
            LdxCompressor::new(0).unwrap().parser,
            ParserState::None
        ));
        assert!(matches!(
            LdxCompressor::new(1).unwrap().parser,
            ParserState::Fastest(None)
        ));
        for level in 2..=9 {
            assert!(matches!(
                LdxCompressor::new(level).unwrap().parser,
                ParserState::Greedy(None)
            ));
        }
    }

    /// A stored short input must not leave parser state which contaminates the
    /// next stream.  Exercise the actual reuse pattern for every parser arm.
    #[test]
    fn parser_reuse_survives_a_passthrough_between_streams() {
        let first: Vec<u8> = (0..80_000).map(|i| b"abcdefghij"[i % 10]).collect();
        let second: Vec<u8> = (0usize..100_000)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 3)) & 0xff) as u8)
            .collect();

        for level in 1..=9 {
            let mut c = LdxCompressor::new(level).unwrap();
            for (stream, data) in [&first[..], b"short stored input".as_slice(), &second[..]]
                .into_iter()
                .enumerate()
            {
                let mut out = vec![0u8; data.len() * 2 + 4096];
                let n = c.compress(data, data.len(), &mut out);
                assert!(n > 0, "level {level}: output buffer reported too small");
                assert_eq!(inflate(&out[..n]), data, "level {level}: reuse round-trip");
                if stream == 0 {
                    assert!(matches!(
                        (&c.parser, level),
                        (ParserState::Fastest(Some(_)), 1) | (ParserState::Greedy(Some(_)), 2..=9)
                    ));
                }
            }
        }
    }

    /// Level 0 must be pure stored blocks, and must round-trip at every size —
    /// including zero, which is the case the passthrough exists for.
    #[test]
    fn level_0_stores_and_round_trips() {
        for n in [0usize, 1, 2, 100, 65534, 65535, 65536, 131_070, 131_071] {
            let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
            let bytes = compress_at(0, &data);
            assert_eq!(inflate(&bytes), data, "level 0, {n} bytes");
            if n > 0 {
                assert_eq!((bytes[0] >> 1) & 3, 0, "level 0 must emit stored blocks");
            }
            // 5 bytes of framing per 65535-byte block, and at least one block.
            let blocks = n.div_ceil(65535).max(1);
            assert_eq!(bytes.len(), n + 5 * blocks, "level 0, {n} bytes: framing");
        }
    }

    /// **The bug this module exists for.** Level 1 must route inputs of 51 bytes or
    /// fewer to `deflate_compress_none` — `55 - 4 * 1`. Above that it must use the
    /// fastest compressor. Both must round-trip.
    #[test]
    fn level_1_passthrough_boundary_is_51_bytes() {
        let mut c = LdxCompressor::new(1).unwrap();
        assert_eq!(c.max_passthrough_size, 51);

        for n in 0..=64usize {
            let data: Vec<u8> = (0..n).map(|i| b"abcabcabd"[i % 9]).collect();
            let mut out = vec![0u8; 4096];
            let written = c.compress(&data, n, &mut out);
            assert!(written > 0, "{n} bytes: reported too small");
            out.truncate(written);
            assert_eq!(inflate(&out), data, "{n} bytes did not round-trip");

            if n <= 51 {
                assert_eq!(
                    (out[0] >> 1) & 3,
                    0,
                    "{n} bytes must pass through to a stored block"
                );
            }
            // A fresh compressor per length: the passthrough path leaves the parser
            // state untouched, so reusing it across lengths would hide state bugs.
            c = LdxCompressor::new(1).unwrap();
        }
    }

    /// Level 1 end to end, at sizes above the passthrough, through an independent
    /// decoder. This is the real gate for the whole port so far: matchfinder,
    /// sequence store, Huffman construction, precode and emitter, all at once.
    #[test]
    fn level_1_round_trips_end_to_end() {
        let mut cases: Vec<Vec<u8>> = Vec::new();

        // Every length across the passthrough boundary and well past it.
        for n in 52..400usize {
            cases.push((0..n).map(|i| b"the quick brown fox "[i % 20]).collect());
        }

        let unit = b"the rain in spain falls mainly on the plain. ";
        let mut rep = Vec::new();
        while rep.len() < 250_000 {
            rep.extend_from_slice(unit);
        }
        cases.push(rep);

        let mut state: u32 = 0x0BAD_F00D;
        cases.push(
            (0..90_000)
                .map(|_| {
                    state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    (state >> 16) as u8
                })
                .collect(),
        );

        for data in &cases {
            let bytes = compress_at(1, data);
            assert_eq!(
                &inflate(&bytes),
                data,
                "level 1 round-trip failed for {} bytes",
                data.len()
            );
        }
    }

    /// An output buffer that is too small must report 0, not panic and not write
    /// past the end. The C returns 0 for this and callers rely on it.
    #[test]
    fn a_short_output_buffer_reports_zero() {
        let data: Vec<u8> = (0..50_000).map(|i| (i % 256) as u8).collect();

        let mut c = LdxCompressor::new(1).unwrap();
        let mut out = vec![0u8; 16];
        assert_eq!(c.compress(&data, data.len(), &mut out), 0);

        // Level 0 too, including the zero-length special case.
        let mut c0 = LdxCompressor::new(0).unwrap();
        let mut tiny = vec![0u8; 4];
        assert_eq!(c0.compress(b"", 0, &mut tiny), 0, "needs 5 bytes for empty");
        let mut just_enough = vec![0u8; 5];
        assert_eq!(c0.compress(b"", 0, &mut just_enough), 5);
    }

    /// Unported levels must refuse rather than silently answer with the wrong
    /// algorithm.
    #[test]
    fn unported_levels_refuse() {
        for level in 10..=12u32 {
            assert!(
                LdxCompressor::new(level).is_none(),
                "level {level} is not ported yet and must not pretend otherwise"
            );
        }
    }
}
