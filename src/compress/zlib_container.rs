//! RFC 1950 zlib container helpers — header, Adler-32, and trailer framing.
//!
//! The gzip containers live inline in the encoders (header functions +
//! `crc32fast`); zlib needs the same services with one difference: a 2-byte
//! CMF/FLG header and a big-endian Adler-32 trailer instead of the 10-byte
//! gzip header and CRC32/ISIZE trailer. The DEFLATE payload between them is
//! produced by the same engines either way.
//!
//! `adler32` is runtime-dispatched (see its doc); `deflate/parse/ultra/zlib.rs`
//! reuses it.

/// Which container wraps the DEFLATE stream. Wired through
/// [`crate::compress::pipelined::PipelinedGzEncoder`] so T>1 stays parallel
/// for both containers (issue #303); the engine and scheduling are
/// container-independent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContainerKind {
    /// RFC 1952 gzip (the default; the historic behaviour, byte-identical).
    #[default]
    Gzip,
    /// RFC 1950 zlib (the `-z/--zlib` CLI flag; issue #303).
    Zlib,
}

/// The fixed 2-byte zlib header: CM=8 (deflate), CINFO=7 (32 KiB window),
/// FLEVEL=3, FDICT=0, FCHECK adjusted so `(CMF<<8 | FLG) % 31 == 0`.
/// Port of the zopfli `zlib_container.c` header recipe (zlib's own
/// construction). FLEVEL is advisory metadata for the decoder; a constant
/// value keeps every level's header identical so only the DEFLATE payload
/// varies.
#[inline]
pub(crate) fn header_bytes() -> [u8; 2] {
    const CMF: u16 = 0x78; // CM = 8, CINFO = 7
    const FLEVEL: u16 = 3;
    const FDICT: u16 = 0;
    let cmfflg = (CMF * 256) + FDICT * 32 + FLEVEL * 64;
    let fcheck = 31 - (cmfflg % 31);
    let v = cmfflg + fcheck;
    [(v >> 8) as u8, (v & 0xff) as u8]
}

/// True when `data` opens with a valid zlib header this crate can decode:
/// CM = 8, no preset dictionary, and the FCHECK sum divisible by 31. Sniffs
/// content, not the file name — used by the CLI's `-t` and by the
/// decompress dispatcher when the extension does not already identify .zz.
pub(crate) fn is_zlib_stream(data: &[u8]) -> bool {
    // `decompress_zlib_turbo`'s documented floor: 2 header + 4 ADLER32 and
    // at least one DEFLATE byte.
    if data.len() < 6 {
        return false;
    }
    let cmf = data[0] as u16;
    let flg = data[1] as u16;
    if cmf & 0x0f != 8 {
        return false; // CM must be 8 (deflate)
    }
    if cmf >> 4 > 7 {
        return false; // CINFO window size > 32 KiB is invalid
    }
    if flg & 0x20 != 0 {
        return false; // FDICT: our inflate path has no preset-dictionary step
    }
    (cmf * 256 + flg).is_multiple_of(31)
}

/// Adler-32 (RFC 1950): `s1 = 1 + Σ bytes`, `s2 = Σ s1`, both mod 65521,
/// packed `(s2 << 16) | s1`.
///
/// Runtime-dispatched like libdeflate's `adler32.c` (vendor diff, PR
/// `perf/ffi-anchor-encode`, `study/ffi-anchor-encode.md` §adler32): the
/// scalar loop this replaced ran 1.5 GB/s against libdeflate's
/// `adler32_arm_neon_dotprod` at 32 GB/s on Neoverse-V1 (21x), and against
/// isa-l's `adler32_neon` at 14.5 GB/s (9.7x). AArch64 with `dotprod` takes the
/// port of libdeflate's dotprod kernel; everything else takes the 4-way
/// unrolled scalar chunk (libdeflate's `ADLER32_CHUNK`).
pub(crate) fn adler32(data: &[u8]) -> u32 {
    adler32_update(1, data)
}

/// Continue an Adler-32 from `adler` over `data`.
pub(crate) fn adler32_update(adler: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: the feature was detected at runtime.
            return unsafe { adler32_neon_dotprod(adler, data) };
        }
    }
    adler32_generic(adler, data)
}

const ADLER_DIVISOR: u32 = 65521;
/// The most bytes that can be summed without `s2` overflowing u32 (libdeflate
/// `MAX_CHUNK_LEN`; zlib's NMAX).
const ADLER_MAX_CHUNK_LEN: usize = 5552;

/// libdeflate `ADLER32_CHUNK`: 4-way unrolled scalar sums over `p` (which
/// must be at most `ADLER_MAX_CHUNK_LEN` bytes), then the mod reduction.
#[inline(always)]
fn adler32_chunk(s1: &mut u32, s2: &mut u32, p: &[u8]) {
    let (quads, rest) = p.as_chunks::<4>();
    if !quads.is_empty() {
        let (mut s1_sum, mut b0, mut b1, mut b2, mut b3) = (0u32, 0u32, 0u32, 0u32, 0u32);
        for q in quads {
            s1_sum += *s1;
            let (x0, x1, x2, x3) = (q[0] as u32, q[1] as u32, q[2] as u32, q[3] as u32);
            *s1 += x0 + x1 + x2 + x3;
            b0 += x0;
            b1 += x1;
            b2 += x2;
            b3 += x3;
        }
        *s2 += 4 * (s1_sum + b0) + 3 * b1 + 2 * b2 + b3;
    }
    for &b in rest {
        *s1 += b as u32;
        *s2 += *s1;
    }
    *s1 %= ADLER_DIVISOR;
    *s2 %= ADLER_DIVISOR;
}

fn adler32_generic(adler: u32, data: &[u8]) -> u32 {
    let (mut s1, mut s2) = (adler & 0xffff, adler >> 16);
    for chunk in data.chunks(ADLER_MAX_CHUNK_LEN & !3) {
        adler32_chunk(&mut s1, &mut s2, chunk);
    }
    (s2 << 16) | s1
}

/// Port of libdeflate `adler32_arm_neon_dotprod` (lib/arm/adler32_impl.h):
/// per 64-byte step, four `udot`s against ones (s1) and four against the
/// descending weights 64..1 (s2), with the running s1 total folded in as
/// `64 * Σ s1_prev` at chunk end.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn adler32_neon_dotprod(adler: u32, data: &[u8]) -> u32 {
    use core::arch::aarch64::*;
    #[repr(align(16))]
    struct Mults([u8; 64]);
    static MULTS: Mults = Mults([
        64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43, 42,
        41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19,
        18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
    ]);
    let m = MULTS.0.as_ptr();
    let (mults_a, mults_b, mults_c, mults_d) = (
        vld1q_u8(m),
        vld1q_u8(m.add(16)),
        vld1q_u8(m.add(32)),
        vld1q_u8(m.add(48)),
    );
    let ones = vdupq_n_u8(1);
    let (mut s1, mut s2) = (adler & 0xffff, adler >> 16);
    let mut rest = data;

    // Large misaligned input: align to 16 first (libdeflate does the same).
    let mis = rest.as_ptr() as usize & 15;
    if rest.len() > 32768 && mis != 0 {
        let (head, tail) = rest.split_at(16 - mis);
        for &b in head {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= ADLER_DIVISOR;
        s2 %= ADLER_DIVISOR;
        rest = tail;
    }

    while !rest.is_empty() {
        let n = rest.len().min(ADLER_MAX_CHUNK_LEN & !63);
        let (chunk, tail) = rest.split_at(n);
        rest = tail;
        let vec_len = n & !63;
        if vec_len != 0 {
            let z = vdupq_n_u32(0);
            let (mut s1a, mut s1b, mut s1c, mut s1d) = (z, z, z, z);
            let (mut s2a, mut s2b, mut s2c, mut s2d) = (z, z, z, z);
            let (mut ssa, mut ssb, mut ssc, mut ssd) = (z, z, z, z);
            s2 += s1 * vec_len as u32;
            let mut p = chunk.as_ptr();
            let end = p.add(vec_len);
            while p < end {
                let (da, db, dc, dd) = (
                    vld1q_u8(p),
                    vld1q_u8(p.add(16)),
                    vld1q_u8(p.add(32)),
                    vld1q_u8(p.add(48)),
                );
                ssa = vaddq_u32(ssa, s1a);
                s1a = vdotq_u32(s1a, da, ones);
                s2a = vdotq_u32(s2a, da, mults_a);
                ssb = vaddq_u32(ssb, s1b);
                s1b = vdotq_u32(s1b, db, ones);
                s2b = vdotq_u32(s2b, db, mults_b);
                ssc = vaddq_u32(ssc, s1c);
                s1c = vdotq_u32(s1c, dc, ones);
                s2c = vdotq_u32(s2c, dc, mults_c);
                ssd = vaddq_u32(ssd, s1d);
                s1d = vdotq_u32(s1d, dd, ones);
                s2d = vdotq_u32(s2d, dd, mults_d);
                p = p.add(64);
            }
            let v_s1 = vaddq_u32(vaddq_u32(s1a, s1b), vaddq_u32(s1c, s1d));
            let mut v_s2 = vaddq_u32(vaddq_u32(s2a, s2b), vaddq_u32(s2c, s2d));
            let v_ss = vaddq_u32(vaddq_u32(ssa, ssb), vaddq_u32(ssc, ssd));
            v_s2 = vaddq_u32(v_s2, vqshlq_n_u32::<6>(v_ss));
            s1 += vaddvq_u32(v_s1);
            s2 += vaddvq_u32(v_s2);
        }
        adler32_chunk(&mut s1, &mut s2, &chunk[vec_len..]);
    }
    (s2 << 16) | s1
}

/// Fold the Adler-32 of the NEXT chunk into that of the concatenation so
/// far. `acc` is the forged Adler over the stream prefix, `chunk` the naive
/// `adler32` of the plain chunk bytes, `chunk_len` the chunk's byte length.
///
/// Derivation (all mod 65521), where a stream state is `s1 = 1 + Σ bytes`
/// and `s2 = Σ running s1`:
/// * `s1(A‖B) = s1(A) - 1 + s1(B)` — s1(B) already includes its own 1.
/// * A byte at position p in B sits at L + p in the concatenation, and its
///   running sum picks up `s1(A) - 1` extra, so `s2(A‖B) = s2(A) + s2(B) +
///   L·(s1(A) - 1)`.
/// Used by the T>1 pipeline, which computes the per-chunk Adler in the
/// worker and folds them in block order after the join (the same shape as
/// the gzip path's CRC32 combine), so no sequential pass over the input is
/// added. Pinned equal to a whole-input [`adler32`] pass by the unit test
/// below.
pub(crate) fn adler32_combine(acc: u32, chunk: u32, chunk_len: usize) -> u32 {
    const M: u64 = 65521;
    let s1_acc = (acc & 0xffff) as u64;
    let s2_acc = (acc >> 16) as u64;
    let s1_chunk = (chunk & 0xffff) as u64;
    let s2_chunk = (chunk >> 16) as u64;
    let s1 = (s1_acc + s1_chunk + M - 1) % M;
    let s2 = (s2_acc + s2_chunk + (chunk_len as u64) * ((s1_acc + M - 1) % M)) % M;
    ((s2 << 16) | s1) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adler32_matches_known_values() {
        // Reference values from RFC 1950 / common implementations.
        assert_eq!(adler32(b""), 0x0000_0001);
        assert_eq!(adler32(b"a"), 0x0062_0062);
        assert_eq!(adler32(b"abc"), 0x024d_0127);
        // Hand-computed: s1 = 1+sum(bytes) = 920 = 0x398;
        // s2 = sum of running s1 values = 4582 = 0x11E6.
        assert_eq!(adler32(b"Wikipedia"), 0x11e6_0398);
    }

    /// Every dispatch arm equals the RFC 1950 definition, across every length
    /// class the kernels branch on (sub-quad tails, the 64-byte vector step,
    /// the 5552-byte chunk, the >32 KiB alignment prologue) and misaligned
    /// starts.
    #[test]
    fn adler32_arms_match_the_definition() {
        fn naive(d: &[u8]) -> u32 {
            let (mut a, mut b) = (1u32, 0u32);
            for &x in d {
                a = (a + x as u32) % 65521;
                b = (b + a) % 65521;
            }
            (b << 16) | a
        }
        let mut x = 0x1234_5678u32;
        let data: Vec<u8> = (0..200_000)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                if i % 3 == 0 {
                    0xff
                } else {
                    x as u8
                }
            })
            .collect();
        for len in [
            0usize, 1, 3, 4, 63, 64, 65, 127, 5503, 5504, 5552, 5553, 11_105, 32_769, 70_001,
            199_990,
        ] {
            for off in [0usize, 1, 7] {
                let d = &data[off..off + len];
                let want = naive(d);
                assert_eq!(adler32(d), want, "dispatch len {len} off {off}");
                assert_eq!(adler32_generic(1, d), want, "generic len {len} off {off}");
            }
        }
        // all-0xff worst case for the overflow bound
        let ff = vec![0xffu8; 100_000];
        assert_eq!(adler32(&ff), naive(&ff));
        assert_eq!(adler32_generic(1, &ff), naive(&ff));
    }

    #[test]
    fn header_modulo_31_is_zero_and_cm_is_deflate() {
        let [cmf, flg] = header_bytes();
        assert_eq!(cmf & 0x0f, 8, "CM must be deflate");
        assert_eq!(cmf >> 4, 7, "CINFO must be the 32 KiB window");
        assert_eq!(flg & 0x20, 0, "FDICT must be clear (we never preset one)");
        let cmfflg = ((cmf as u16) << 8) | flg as u16;
        assert_eq!(cmfflg % 31, 0, "RFC 1950 FCHECK");
    }

    #[test]
    fn chunked_adler32_combine_equals_scalar_over_whole_input() {
        // Deterministic pseudo-random buffer, then folded combines over
        // assorted chunk grids — including the 5550 overflow boundary and a
        // 0-length trailing chunk — must equal the scalar whole-input pass.
        let mut data = Vec::with_capacity(1 << 18);
        let mut x: u64 = 0x243f_6a88_85a3_08d3;
        while data.len() < 256 * 1024 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            data.push((x >> 33) as u8);
        }
        let whole = adler32(&data);
        for &chunk_size in &[1usize, 2, 7, 100, 5549, 5550, 5551, 65536, 200_000] {
            let mut combined = 1u32; // adler32 of the empty prefix (s1 = 1)
            let mut rest = data.as_slice();
            while !rest.is_empty() {
                let take = rest.len().min(chunk_size);
                let chunk_adler = adler32(&rest[..take]);
                combined = adler32_combine(combined, chunk_adler, take);
                rest = &rest[take..];
            }
            assert_eq!(
                combined, whole,
                "chunked combine diverged at chunk size {chunk_size}"
            );
        }
        // The empty tail must be a no-op.
        assert_eq!(adler32_combine(whole, 1, 0), whole);
    }

    #[test]
    fn is_zlib_stream_accepts_our_header_and_rejects_gzip_and_truncations() {
        // ≥ 6 bytes: header + at least one DEFLATE byte + trailer space.
        let ok = [header_bytes()[0], header_bytes()[1], 0x03, 0, 0, 0];
        assert!(is_zlib_stream(&ok));
        // gzip magic must not sniff as zlib.
        assert!(!is_zlib_stream(&[0x1f, 0x8b, 0x08, 0, 0, 0]));
        // Truncations fall out (and never panic).
        for n in 0..6 {
            assert!(!is_zlib_stream(&ok[..n]));
        }
        // An FDICT flag with a matching FCHECK is rejected (we cannot preset
        // a dictionary). FLG must satisfy (0x78*256 + FLG) % 31 == 0, and
        // with bit 5 (FDICT) set that is FLG = 32.
        let mut fdict = ok;
        fdict[1] = 32;
        assert!((0x7800u16 + 32).is_multiple_of(31));
        assert!(
            !is_zlib_stream(&fdict),
            "FDICT streams must not sniff as ours"
        );
        // An FCHECK-violating header is not zlib.
        assert!(!is_zlib_stream(&[0x78, 0x00, 0, 0, 0, 0]));
        // A CINFO above 7 (window > 32 KiB) is invalid per RFC 1950. FLG=28
        // would satisfy the FCHECK sum for CMF=0x88, so this proves the
        // CINFO check bites, not just the checksum.
        assert!(!is_zlib_stream(&[0x88, 0x1c, 0, 0, 0, 0]));
    }
}
