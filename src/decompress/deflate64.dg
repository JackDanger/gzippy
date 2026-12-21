/// Deflate64 (Enhanced Deflate, ZIP method 9) decompressor.
///
/// Differences from standard DEFLATE (RFC 1951):
/// - 64 KB (65536-byte) sliding window instead of 32 KB
/// - Length code 285: 16 extra bits, base = 3  (max length 65538)
/// - Distance codes 30-31: 14 extra bits each  (max distance 65536)
///
/// # Shape (2026-12-05, `docs/board/deflate64-decode-wall-2026-12-05.md`)
///
/// Table-driven, output-is-the-window decoder. The previous decoder (kept as
/// the test-only differential oracle in `deflate64_reference.rs`) was a
/// puff.c-style canonical walk: one `read_bit()` (with its own refill branch)
/// per code bit, up to 15 iterations per symbol, a separate 64 KiB ring buffer
/// written byte-by-byte with `% WINDOW`, and a `write_all` per match. 7-Zip's
/// `DeflateDecoder.cpp` (the rival in 7zippy's census) instead does a
/// table-major lookup (`kNumTableBits = 9` direct table, then a short
/// length-sorted limit walk) and copies matches inside an LZ out-window.
/// This file takes that shape, libdeflate-flavoured:
///
/// * 64-bit bit buffer, branchless 8-byte refill (`bitcount |= 56`), byte-wise
///   zero-padded refill only in the last 8 input bytes.
/// * Two-level LSB-first lookup tables (10-bit litlen / 8-bit dist primary,
///   one subtable level for longer codes), one table load per symbol in the
///   common case; tables are reused across blocks (no per-block allocation).
/// * Decode straight into the output buffer, which IS the window — no ring,
///   no modulo, no second copy. Matches copy 16/8 bytes at a time, with a
///   memset for distance 1. The writer surface keeps the last 64 KiB and
///   flushes in ~1 MiB slabs.
///
/// Malformed-input contract: every non-conforming stream is an `Err`, never a
/// panic. Over-subscribed Huffman codes are rejected at table build (the old
/// walk silently decoded garbage from them); incomplete codes are allowed and
/// a code word that lands in a hole is an `Err` when it is used.
use crate::error::{GzippyError, GzippyResult};
use std::io::Write;
use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const WINDOW: usize = 65536;
/// Longest match: length code 285 = base 3 + 16 extra bits.
const MAX_MATCH: usize = 65538;
/// Spare capacity the hot loop may scribble into past `len` (wide copies).
const SLACK: usize = MAX_MATCH + 64;
/// Writer surface: flush once this much output is buffered beyond the window.
const FLUSH_SLAB: usize = 1 << 20;

// Length base values for codes 257..=285. Code 257 → index 0.
// Code 285 gets base=3 with 16 extra bits (Deflate64 extension).
#[rustfmt::skip]
const LENGTH_BASE: [u32; 29] = [
     3,  4,  5,  6,  7,  8,  9, 10,
    11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227,
    3, // code 285 — Deflate64: base 3 + 16 extra bits
];

// Extra bits for length codes 257..=285.
#[rustfmt::skip]
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4,
    5, 5, 5, 5,
    16, // code 285 — Deflate64 extension
];

// Distance base values for codes 0..=31.
// Codes 0-29 identical to DEFLATE; codes 30-31 are Deflate64 additions.
#[rustfmt::skip]
const DIST_BASE: [u32; 32] = [
       1,    2,    3,    4,    5,    7,    9,   13,
      17,   25,   33,   49,   65,   97,  129,  193,
     257,  385,  513,  769, 1025, 1537, 2049, 3073,
    4097, 6145, 8193,12289,16385,24577,
    32769, 49153, // Deflate64: codes 30-31
];

// Extra bits for distance codes 0..=31.
#[rustfmt::skip]
const DIST_EXTRA: [u8; 32] = [
     0, 0, 0, 0, 1, 1, 2, 2,
     3, 3, 4, 4, 5, 5, 6, 6,
     7, 7, 8, 8, 9, 9,10,10,
    11,11,12,12,13,13,
    14, 14, // Deflate64: codes 30-31
];

// Code-length alphabet ordering (same as DEFLATE).
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

// ---------------------------------------------------------------------------
// Huffman lookup tables
// ---------------------------------------------------------------------------
//
// Entry (u32):
//   direct    : (sym << 16) | len                 — len = full code length
//   subtable  : (offset << 16) | SUB | (sb << 8)  — sb = subtable index bits
// A hole in an incomplete code decodes as `HOLE_SYM`, which every caller's
// range check already rejects (litlen idx >= 29, dist code >= 32, CL sym > 18).

const SUB: u32 = 0x8000;
const HOLE_SYM: u32 = 0xFFFF;
const HOLE: u32 = (HOLE_SYM << 16) | 1;

const LIT_BITS: u32 = 10;
const DIST_BITS: u32 = 8;
const CL_BITS: u32 = 7;

struct HuffTable {
    bits: u32,
    entries: Vec<u32>,
}

impl HuffTable {
    fn new(bits: u32) -> Self {
        Self {
            bits,
            entries: Vec::new(),
        }
    }

    /// Build the lookup table for canonical code `lengths` (0 = unused).
    fn build(&mut self, lengths: &[u8]) -> GzippyResult<()> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return Err(GzippyError::decompression("deflate64: code length > 15"));
            }
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        // Reject over-subscribed codes (Kraft sum > 1).
        let mut left: i32 = 1;
        for &c in &counts[1..] {
            left = (left << 1) - c as i32;
            if left < 0 {
                return Err(GzippyError::decompression(
                    "deflate64: over-subscribed Huffman code",
                ));
            }
        }
        // First canonical code per length.
        let mut next = [0u32; 16];
        let mut code = 0u32;
        for len in 1..16 {
            code = (code + counts[len - 1] as u32) << 1;
            next[len] = code;
        }

        let p = self.bits;
        let psize = 1usize << p;
        let pmask = (psize - 1) as u32;
        // Pass 1: subtable widths per primary prefix.
        let mut sub_bits = [0u8; 1 << LIT_BITS];
        let mut nxt = next;
        let mut codes = [(0u32, 0u8); 288];
        for (sym, &l) in lengths.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let c = nxt[l as usize];
            nxt[l as usize] += 1;
            let rev = (c as u16).reverse_bits() as u32 >> (16 - l as u32);
            codes[sym] = (rev, l);
            if l as u32 > p {
                let pre = (rev & pmask) as usize;
                sub_bits[pre] = sub_bits[pre].max(l - p as u8);
            }
        }
        // Lay out: primary, then subtables in prefix order.
        self.entries.clear();
        self.entries.resize(psize, HOLE);
        let mut sub_off = [0u32; 1 << LIT_BITS];
        for pre in 0..psize {
            let sb = sub_bits[pre] as u32;
            if sb != 0 {
                let off = self.entries.len() as u32;
                sub_off[pre] = off;
                self.entries[pre] = (off << 16) | SUB | (sb << 8);
                self.entries.resize(off as usize + (1usize << sb), HOLE);
            }
        }
        // Pass 2: fill.
        for (sym, &(rev, l)) in codes[..lengths.len()].iter().enumerate() {
            if l == 0 {
                continue;
            }
            let l = l as u32;
            let e = ((sym as u32) << 16) | l;
            if l <= p {
                let mut i = rev as usize;
                while i < psize {
                    self.entries[i] = e;
                    i += 1 << l;
                }
            } else {
                let pre = (rev & pmask) as usize;
                let sb = sub_bits[pre] as u32;
                let base = sub_off[pre] as usize;
                let mut i = (rev >> p) as usize;
                let step = 1usize << (l - p);
                while i < (1usize << sb) {
                    self.entries[base + i] = e;
                    i += step;
                }
            }
        }
        Ok(())
    }

    /// Look up the entry for the low bits of `buf` (caller guarantees >= 15
    /// valid bits). Returns a direct entry.
    #[inline(always)]
    fn lookup(&self, buf: u64) -> u32 {
        let pmask = (1u64 << self.bits) - 1;
        // Indices are masked into the laid-out range; the bounds checks stay.
        let e = self.entries[(buf & pmask) as usize];
        if e & SUB == 0 {
            return e;
        }
        let sb = (e >> 8) & 0x7F;
        let idx = (e >> 16) as usize + ((buf >> self.bits) & ((1u64 << sb) - 1)) as usize;
        self.entries[idx]
    }
}

fn fixed_tables() -> &'static (HuffTable, HuffTable) {
    static FIXED: OnceLock<(HuffTable, HuffTable)> = OnceLock::new();
    FIXED.get_or_init(|| {
        let mut lens = [0u8; 288];
        lens[..=143].fill(8);
        lens[144..=255].fill(9);
        lens[256..=279].fill(7);
        lens[280..=287].fill(8);
        let mut lit = HuffTable::new(LIT_BITS);
        lit.build(&lens).expect("fixed lit table is always valid");
        let mut dist = HuffTable::new(DIST_BITS);
        dist.build(&[5u8; 32])
            .expect("fixed dist table is always valid");
        (lit, dist)
    })
}

// ---------------------------------------------------------------------------
// Bit reader — LSB-first, 64-bit buffer.
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    src: &'a [u8],
    pos: usize,
    buf: u64,
    /// Valid bits in `buf` (counts virtual zero padding past the end).
    cnt: u32,
    /// Virtual zero bytes appended past the end of `src`.
    overrun: u32,
}

impl<'a> BitReader<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self {
            src,
            pos: 0,
            buf: 0,
            cnt: 0,
            overrun: 0,
        }
    }

    /// Ensure `cnt >= 56`. Past the end of input, zero bytes are appended
    /// virtually; consuming any of them is reported as truncation by
    /// [`Self::check`] (called at every refill and at end of stream).
    #[inline(always)]
    fn refill(&mut self) -> GzippyResult<()> {
        if self.pos + 8 <= self.src.len() {
            let w = u64::from_le_bytes(self.src[self.pos..self.pos + 8].try_into().unwrap());
            self.buf |= w << self.cnt;
            self.pos += ((63 - self.cnt) >> 3) as usize;
            self.cnt |= 56;
            Ok(())
        } else {
            self.refill_slow()
        }
    }

    #[cold]
    #[inline(never)]
    fn refill_slow(&mut self) -> GzippyResult<()> {
        self.check()?;
        while self.cnt <= 56 {
            if self.pos < self.src.len() {
                self.buf |= (self.src[self.pos] as u64) << self.cnt;
                self.pos += 1;
            } else {
                self.overrun += 1;
            }
            self.cnt += 8;
        }
        Ok(())
    }

    /// Err if any virtual padding bit has been consumed.
    #[inline]
    fn check(&self) -> GzippyResult<()> {
        if self.overrun * 8 > self.cnt {
            return Err(GzippyError::decompression(
                "deflate64: unexpected end of input",
            ));
        }
        Ok(())
    }

    #[inline(always)]
    fn consume(&mut self, n: u32) {
        self.buf >>= n;
        self.cnt -= n;
    }

    /// Read `n <= 32` bits (requires cnt >= n; callers refill first).
    #[inline(always)]
    fn take(&mut self, n: u32) -> u32 {
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.consume(n);
        v
    }

    fn read_bits(&mut self, n: u32) -> GzippyResult<u32> {
        if self.cnt < n {
            self.refill()?;
        }
        Ok(self.take(n))
    }

    /// Align to a byte boundary and hand back the byte cursor (bit buffer
    /// emptied). Used for stored blocks.
    fn align_to_byte(&mut self) -> GzippyResult<usize> {
        self.check()?;
        self.consume(self.cnt & 7);
        let buffered = (self.cnt / 8) as usize;
        let real_buffered = buffered - self.overrun as usize; // check() ⇒ >= 0
        self.pos -= real_buffered;
        self.buf = 0;
        self.cnt = 0;
        self.overrun = 0;
        Ok(self.pos)
    }
}

// ---------------------------------------------------------------------------
// Output sink: the output buffer is the window.
// ---------------------------------------------------------------------------

struct Out<'w> {
    buf: Vec<u8>,
    /// Bytes already handed to the writer and drained from `buf`.
    flushed: u64,
    writer: Option<&'w mut dyn Write>,
}

impl Out<'_> {
    /// Called when `buf.len() > limit()`: flush (writer) or grow (Vec), so that
    /// afterwards at least SLACK bytes of spare capacity exist.
    #[cold]
    #[inline(never)]
    fn make_room(&mut self) -> GzippyResult<()> {
        if let Some(w) = self.writer.as_mut() {
            let len = self.buf.len();
            if len > WINDOW {
                let n = len - WINDOW;
                w.write_all(&self.buf[..n])?;
                self.buf.copy_within(n.., 0);
                self.buf.truncate(WINDOW);
                self.flushed += n as u64;
            }
        }
        if self.buf.capacity() - self.buf.len() < SLACK {
            let extra = SLACK.max(self.buf.len());
            self.buf.reserve(extra);
        }
        Ok(())
    }

    /// Length at or below which the hot loop needs no `make_room`.
    #[inline(always)]
    fn limit(&self) -> usize {
        let cap_lim = self.buf.capacity() - SLACK;
        if self.writer.is_some() {
            cap_lim.min(WINDOW + FLUSH_SLAB)
        } else {
            cap_lim
        }
    }
}

// ---------------------------------------------------------------------------
// Main decoder
// ---------------------------------------------------------------------------

fn inflate(data: &[u8], out: &mut Out<'_>) -> GzippyResult<()> {
    let mut br = BitReader::new(data);
    let mut lit = HuffTable::new(LIT_BITS);
    let mut dist = HuffTable::new(DIST_BITS);
    let mut cl = HuffTable::new(CL_BITS);
    out.make_room()?;

    loop {
        br.refill()?;
        let bfinal = br.take(1);
        let btype = br.take(2);

        match btype {
            0b00 => {
                let p = br.align_to_byte()?;
                if p + 4 > data.len() {
                    return Err(GzippyError::decompression(
                        "deflate64: truncated stored block header",
                    ));
                }
                let len = u16::from_le_bytes([data[p], data[p + 1]]);
                let nlen = u16::from_le_bytes([data[p + 2], data[p + 3]]);
                if len != !nlen {
                    return Err(GzippyError::decompression(
                        "deflate64: stored block LEN/NLEN mismatch",
                    ));
                }
                let start = p + 4;
                let end = start + len as usize;
                if end > data.len() {
                    return Err(GzippyError::decompression(
                        "deflate64: truncated stored block",
                    ));
                }
                out.buf.extend_from_slice(&data[start..end]);
                br.pos = end;
                if out.buf.len() > out.limit() {
                    out.make_room()?;
                }
            }
            0b01 => {
                let (l, d) = fixed_tables();
                decode_block(l, d, &mut br, out)?;
            }
            0b10 => {
                read_dynamic_tables(&mut br, &mut cl, &mut lit, &mut dist)?;
                decode_block(&lit, &dist, &mut br, out)?;
            }
            _ => {
                return Err(GzippyError::decompression("deflate64: reserved block type"));
            }
        }

        if bfinal == 1 {
            break;
        }
    }
    br.check()
}

/// Decompress a raw Deflate64 stream into `out`.
/// Returns the number of decompressed bytes written.
#[allow(dead_code)] // called from lib.rs; unused in the binary
pub fn decompress_deflate64_to_writer<W: Write>(data: &[u8], out: &mut W) -> GzippyResult<u64> {
    let mut o = Out {
        buf: Vec::with_capacity(WINDOW + FLUSH_SLAB + SLACK),
        flushed: 0,
        writer: Some(out),
    };
    let res = inflate(data, &mut o);
    // Match the previous decoder: bytes decoded before an error still reach
    // the writer (it streamed per match).
    let w = o.writer.take().unwrap();
    w.write_all(&o.buf)?;
    res?;
    w.flush()?;
    Ok(o.flushed + o.buf.len() as u64)
}

/// Decompress a raw Deflate64 stream, returning an owned `Vec<u8>`.
#[allow(dead_code)] // called from lib.rs; unused in the binary
pub fn decompress_deflate64(data: &[u8]) -> GzippyResult<Vec<u8>> {
    let mut o = Out {
        buf: Vec::with_capacity(data.len().saturating_mul(4).max(4096) + SLACK),
        flushed: 0,
        writer: None,
    };
    inflate(data, &mut o)?;
    Ok(o.buf)
}

// ---------------------------------------------------------------------------
// Block decoder (shared by fixed and dynamic paths)
// ---------------------------------------------------------------------------

/// Copy `length` bytes from `distance` back, LZ77 semantics (overlap = repeat).
///
/// # Safety
/// `distance <= len`, `distance >= 1`, and `len + length + 16 <= capacity`.
#[inline(always)]
unsafe fn lz_copy(base: *mut u8, len: usize, distance: usize, length: usize) {
    let dst = base.add(len);
    let src = dst.sub(distance);
    if distance >= 16 {
        let mut i = 0;
        while i < length {
            std::ptr::copy_nonoverlapping(src.add(i), dst.add(i), 16);
            i += 16;
        }
    } else if distance >= 8 {
        let mut i = 0;
        while i < length {
            std::ptr::copy_nonoverlapping(src.add(i), dst.add(i), 8);
            i += 8;
        }
    } else if distance == 1 {
        std::ptr::write_bytes(dst, *src, length);
    } else {
        for i in 0..length {
            *dst.add(i) = *src.add(i);
        }
    }
}

fn decode_block(
    lit: &HuffTable,
    dist: &HuffTable,
    br: &mut BitReader<'_>,
    out: &mut Out<'_>,
) -> GzippyResult<()> {
    let mut limit = out.limit();
    let mut len = out.buf.len();
    let mut base = out.buf.as_mut_ptr();

    loop {
        if len > limit {
            // SAFETY: bytes [0, len) were all initialised by this decoder.
            unsafe { out.buf.set_len(len) };
            out.make_room()?;
            len = out.buf.len();
            base = out.buf.as_mut_ptr();
            limit = out.limit();
        }
        br.refill()?;
        // cnt >= 56 covers two litlen codes (<= 15 bits each); a match after
        // them refills again before its extra bits and distance.
        let mut e = lit.lookup(br.buf);
        br.consume(e & 0xFF);
        let mut sym = e >> 16;
        if sym < 256 {
            // SAFETY: len <= limit <= capacity - SLACK.
            unsafe { *base.add(len) = sym as u8 };
            len += 1;
            e = lit.lookup(br.buf);
            br.consume(e & 0xFF);
            sym = e >> 16;
            if sym < 256 {
                unsafe { *base.add(len) = sym as u8 };
                len += 1;
                continue;
            }
        }
        if sym == 256 {
            break;
        }
        let idx = (sym - 257) as usize;
        if idx >= 29 {
            unsafe { out.buf.set_len(len) };
            return Err(GzippyError::decompression("deflate64: invalid length code"));
        }
        // Up to 30 bits used since refill; need <= 16 length extra +
        // <= 15 dist code + <= 14 dist extra = 45 more: refill once.
        br.refill()?;
        let length = (LENGTH_BASE[idx] + br.take(LENGTH_EXTRA[idx] as u32)) as usize;
        let de = dist.lookup(br.buf);
        br.consume(de & 0xFF);
        let dist_code = (de >> 16) as usize;
        if dist_code >= 32 {
            unsafe { out.buf.set_len(len) };
            return Err(GzippyError::decompression(
                "deflate64: invalid distance code",
            ));
        }
        let distance = (DIST_BASE[dist_code] + br.take(DIST_EXTRA[dist_code] as u32)) as usize;
        if distance > len {
            unsafe { out.buf.set_len(len) };
            return Err(GzippyError::decompression(
                "deflate64: back-reference distance exceeds available output",
            ));
        }
        // SAFETY: 1 <= distance <= len; length <= MAX_MATCH and
        // len <= capacity - SLACK, so the 16-byte overshoot stays in capacity.
        unsafe { lz_copy(base, len, distance, length) };
        len += length;
    }
    unsafe { out.buf.set_len(len) };
    if len > out.limit() {
        out.make_room()?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Dynamic Huffman table reader
// ---------------------------------------------------------------------------

fn read_dynamic_tables(
    br: &mut BitReader<'_>,
    cl: &mut HuffTable,
    lit: &mut HuffTable,
    dist: &mut HuffTable,
) -> GzippyResult<()> {
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;

    let mut cl_lens = [0u8; 19];
    for &o in &CL_ORDER[..hclen] {
        cl_lens[o] = br.read_bits(3)? as u8;
    }
    cl.build(&cl_lens)?;

    let total = hlit + hdist;
    let mut lengths = [0u8; 288 + 32];
    let mut i = 0;
    while i < total {
        br.refill()?;
        let e = cl.lookup(br.buf);
        br.consume(e & 0xFF);
        let sym = e >> 16;
        let (val, count) = match sym {
            0..=15 => (sym as u8, 1),
            16 => {
                if i == 0 {
                    return Err(GzippyError::decompression(
                        "deflate64: repeat with no prior code",
                    ));
                }
                (lengths[i - 1], br.take(2) as usize + 3)
            }
            17 => (0, br.take(3) as usize + 3),
            18 => (0, br.take(7) as usize + 11),
            _ => {
                return Err(GzippyError::decompression(
                    "deflate64: invalid code-length symbol",
                ))
            }
        };
        if i + count > total {
            return Err(GzippyError::decompression(
                "deflate64: code length overflow",
            ));
        }
        lengths[i..i + count].fill(val);
        i += count;
    }

    lit.build(&lengths[..hlit])?;
    dist.build(&lengths[hlit..total])?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // ── Bit-stream builder for hand-crafted Deflate64 test vectors ────────────

    /// Writes bits into a byte vector, LSB-first within each byte.
    struct BitWriter {
        data: Vec<u8>,
        cur: u8,
        nbits: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                data: Vec::new(),
                cur: 0,
                nbits: 0,
            }
        }

        fn write_bit(&mut self, bit: u8) {
            self.cur |= bit << self.nbits;
            self.nbits += 1;
            if self.nbits == 8 {
                self.data.push(self.cur);
                self.cur = 0;
                self.nbits = 0;
            }
        }

        /// Write `n` bits of `val`, LSB first — used for BFINAL/BTYPE and extra bits.
        fn write_lsb(&mut self, mut val: u64, n: u8) {
            for _ in 0..n {
                self.write_bit((val & 1) as u8);
                val >>= 1;
            }
        }

        /// Write `n` bits of `code`, MSB first — required for Huffman code words.
        fn write_msb(&mut self, code: u32, n: u8) {
            for i in (0..n).rev() {
                self.write_bit(((code >> i) & 1) as u8);
            }
        }

        /// Write a fixed lit/len symbol using RFC 1951 §3.2.6 code lengths.
        fn write_fixed_lit(&mut self, sym: u16) {
            match sym {
                0..=143 => self.write_msb(48 + sym as u32, 8),
                144..=255 => self.write_msb(400 + (sym - 144) as u32, 9),
                256..=279 => self.write_msb((sym - 256) as u32, 7),
                _ => self.write_msb(192 + (sym - 280) as u32, 8),
            }
        }

        /// Write a fixed distance symbol (all 32 codes have length 5, value = code).
        fn write_fixed_dist(&mut self, dist_code: u8) {
            self.write_msb(dist_code as u32, 5);
        }

        fn finish(mut self) -> Vec<u8> {
            if self.nbits > 0 {
                self.data.push(self.cur);
            }
            self.data
        }
    }

    // ── Stored-block helpers ──────────────────────────────────────────────────

    fn make_stored_stream(data: &[u8]) -> Vec<u8> {
        let len = data.len() as u16;
        let nlen = !len;
        let mut out = vec![0x01u8]; // BFINAL=1, BTYPE=00
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    // ── Stored-block tests ────────────────────────────────────────────────────

    #[test]
    fn test_stored_block_roundtrip() {
        let input = b"hello, deflate64!";
        let stream = make_stored_stream(input);
        let got = decompress_deflate64(&stream).unwrap();
        assert_eq!(got, input);
    }

    #[test]
    fn test_empty_stored_block() {
        let stream = make_stored_stream(b"");
        let got = decompress_deflate64(&stream).unwrap();
        assert!(got.is_empty());
    }

    #[test]
    fn test_stored_block_large() {
        let input: Vec<u8> = (0..60_000).map(|i| (i % 251) as u8).collect();
        let stream = make_stored_stream(&input);
        let got = decompress_deflate64(&stream).unwrap();
        assert_eq!(got, input);
    }

    // ── Deflate64-specific golden tests (hand-crafted bit streams) ────────────

    /// Length code 285 with 16 extra bits — the primary Deflate64 extension.
    ///
    /// Stream: fixed-Huffman block containing literal 'a' followed by a
    /// back-reference (length=1000, distance=1) then EOB.
    /// Deflate64 length code 285: base=3, extra=16; extra value = 997.
    /// Expected output: 'a' × 1001.
    #[test]
    fn test_length_code_285_extended() {
        let mut bw = BitWriter::new();
        // Block header: BFINAL=1 (1 bit), BTYPE=01 fixed-Huffman (2 bits LSB).
        bw.write_lsb(1, 1);
        bw.write_lsb(1, 2); // BTYPE=01 → value 1, 2 bits LSB-first
                            // Literal 'a' (97): fixed 8-bit code = 48+97 = 145.
        bw.write_fixed_lit(97);
        // Length code 285: fixed 8-bit code = 192+(285-280) = 197.
        // In Deflate64: base=3, 16 extra bits; extra = 1000-3 = 997.
        bw.write_fixed_lit(285);
        bw.write_lsb(997, 16);
        // Distance code 0 (distance=1): 5-bit fixed code = 0, no extra bits.
        bw.write_fixed_dist(0);
        // EOB (256): fixed 7-bit code = 0.
        bw.write_fixed_lit(256);

        let stream = bw.finish();
        let got = decompress_deflate64(&stream).unwrap();
        assert_eq!(got, vec![b'a'; 1001]);
    }

    /// Distance code 30 (Deflate64 addition) and a back-reference that crosses
    /// the standard DEFLATE 32 KB window boundary.
    ///
    /// Stream:
    ///   stored block (BFINAL=0): 33 000 bytes of 'b'
    ///   fixed-Huffman block (BFINAL=1): back-ref (length=3, distance=33 000) + EOB
    /// Expected output: 'b' × 33 003.
    #[test]
    fn test_distance_code_30_and_large_window() {
        let n: usize = 33_000;
        let data_b = vec![b'b'; n];

        // Block 1: stored, BFINAL=0, BTYPE=00.
        let mut stream = vec![0x00u8]; // BFINAL=0, BTYPE=00
        let len16 = n as u16;
        stream.extend_from_slice(&len16.to_le_bytes());
        stream.extend_from_slice(&(!len16).to_le_bytes());
        stream.extend_from_slice(&data_b);

        // Block 2: fixed Huffman, BFINAL=1, BTYPE=01.
        // Length code 257 (length=3, 7-bit fixed code=1, 0 extra bits).
        // Distance code 30: base=32769, 14 extra bits; extra = 33000-32769 = 231.
        let mut bw = BitWriter::new();
        bw.write_lsb(1, 1); // BFINAL=1
        bw.write_lsb(1, 2); // BTYPE=01
        bw.write_fixed_lit(257); // length=3
        bw.write_fixed_dist(30); // dist code 30
        bw.write_lsb(231, 14); // extra bits for distance
        bw.write_fixed_lit(256); // EOB
        stream.extend_from_slice(&bw.finish());

        let got = decompress_deflate64(&stream).unwrap();
        let mut expected = data_b;
        expected.extend_from_slice(b"bbb");
        assert_eq!(got, expected);
    }

    // ── flate2-based correctness tests ───────────────────────────────────────
    //
    // Standard DEFLATE is a strict subset of Deflate64 *except* length code 285
    // (DEFLATE: fixed length 258; Deflate64: 16 extra bits).  flate2 only emits
    // code 285 when a match is exactly 258 bytes, which requires total input >
    // 258 bytes of repetitive data.  All inputs below are ≤ 258 bytes total so
    // code 285 cannot appear.  For multi-block coverage we use incompressible
    // data (no back-references, hence no code 285 regardless of size).

    #[test]
    fn test_fixed_huffman_literals() {
        use flate2::write::DeflateEncoder;
        use flate2::Compression;
        use std::io::Write;

        let input = b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"; // 52 'A's
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
        enc.write_all(input).unwrap();
        let compressed = enc.finish().unwrap();

        let got = decompress_deflate64(&compressed).unwrap();
        assert_eq!(got.as_slice(), input.as_ref());
    }

    #[test]
    fn test_dynamic_huffman_short_input() {
        use flate2::write::DeflateEncoder;
        use flate2::Compression;
        use std::io::Write;

        let input: Vec<u8> = (0u8..50).cycle().take(200).collect();
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&input).unwrap();
        let compressed = enc.finish().unwrap();

        let got = decompress_deflate64(&compressed).unwrap();
        assert_eq!(got, input);
    }

    #[test]
    fn test_back_references_short_input() {
        use flate2::write::DeflateEncoder;
        use flate2::Compression;
        use std::io::Write;

        // 160 bytes total; max match = 152 < 258.
        let input: Vec<u8> = b"abcdefgh".iter().cloned().cycle().take(160).collect();
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&input).unwrap();
        let compressed = enc.finish().unwrap();

        let got = decompress_deflate64(&compressed).unwrap();
        assert_eq!(got, input);
    }

    #[test]
    fn test_multi_stored_blocks() {
        let data1: Vec<u8> = (0u8..=255).collect();
        let data2: Vec<u8> = (0u8..=255).rev().collect();

        let mut stream = Vec::new();
        stream.push(0x00u8); // BFINAL=0, BTYPE=00
        let l1 = data1.len() as u16;
        stream.extend_from_slice(&l1.to_le_bytes());
        stream.extend_from_slice(&(!l1).to_le_bytes());
        stream.extend_from_slice(&data1);
        stream.push(0x01u8); // BFINAL=1, BTYPE=00
        let l2 = data2.len() as u16;
        stream.extend_from_slice(&l2.to_le_bytes());
        stream.extend_from_slice(&(!l2).to_le_bytes());
        stream.extend_from_slice(&data2);

        let got = decompress_deflate64(&stream).unwrap();
        let mut expected = data1;
        expected.extend_from_slice(&data2);
        assert_eq!(got, expected);
    }

    #[test]
    fn test_multi_huffman_block_large() {
        use flate2::write::DeflateEncoder;
        use flate2::Compression;
        use std::io::Write;

        // 70 KB of LCG pseudo-random bytes: incompressible, so flate2 emits
        // pure literals — no back-references, no length code 285.
        // The large size forces multiple DEFLATE blocks.
        let mut x = 0xdeadbeefu32;
        let input: Vec<u8> = (0..70_000)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (x >> 24) as u8
            })
            .collect();
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&input).unwrap();
        let compressed = enc.finish().unwrap();

        let got = decompress_deflate64(&compressed).unwrap();
        assert_eq!(got, input);
    }

    // ── Decode-equivalence pins (2026-12-05 table-driven rewrite) ────────────
    //
    // The decoder above replaced the puff.c-style walk now kept verbatim in
    // `deflate64_reference.rs`. These tests pin the two to identical output
    // on a committed 7zz-produced fixture, on our own encoder's streams
    // (length code 285 up to 65538, distances past 32 KiB, > FLUSH_SLAB so
    // the writer surface flushes and slides), and pin Ok/Err agreement on
    // corrupted and truncated streams.

    use crate::decompress::deflate64_reference as reference;

    fn lcg_bytes(n: usize, mut x: u32) -> Vec<u8> {
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (x >> 24) as u8
            })
            .collect()
    }

    fn decode_writer(data: &[u8]) -> GzippyResult<Vec<u8>> {
        let mut v = Vec::new();
        let n = decompress_deflate64_to_writer(data, &mut v)?;
        assert_eq!(n as usize, v.len());
        Ok(v)
    }

    /// `test_data/deflate64/text-mix-7zz-mx9.d64` is the packed stream of
    /// `7zz a -t7z -m0=deflate64 -mx=9 -mmt=1 -mhc=off -mf=off` (7-Zip 25.01)
    /// over: text-1MB.txt[..196608] ++ 40000 LCG bytes (seed 0xdeadbeef,
    /// `x>>24`) ++ text-1MB.txt[196608..262144]  (302,144 B; sha256
    /// 73dec18bc7ffc95bdadca74dea98f348cfd330ca78581704a388360cd0e6877c).
    #[test]
    fn fixture_7zz_mx9_decodes_identically() {
        let stream = include_bytes!("../../test_data/deflate64/text-mix-7zz-mx9.d64");
        let text = include_bytes!("../../test_data/text-1MB.txt");
        let mut expected = text[..196_608].to_vec();
        expected.extend_from_slice(&lcg_bytes(40_000, 0xdeadbeef));
        expected.extend_from_slice(&text[196_608..262_144]);

        assert!(decompress_deflate64(stream).unwrap() == expected);
        assert!(decode_writer(stream).unwrap() == expected);
        assert!(reference::decompress_deflate64(stream).unwrap() == expected);
    }

    #[test]
    fn own_encoder_streams_decode_identically_to_reference() {
        let text = include_bytes!("../../test_data/text-1MB.txt");
        let mut long_runs = vec![b'z'; 200_000]; // length code 285, len 65538
        long_runs.extend_from_slice(&text[..70_000]);
        long_runs.extend(std::iter::repeat_n(7u8, 131_077));
        let mut far = lcg_bytes(60_000, 1); // distances in (32 KiB, 64 KiB]
        far.extend_from_within(..60_000);
        far.extend_from_within(5..40_005);
        let mut big = text.to_vec(); // 3 MiB > FLUSH_SLAB + WINDOW
        big.extend_from_slice(&lcg_bytes(1 << 20, 9));
        big.extend_from_slice(text);
        let short_period: Vec<u8> = (0..100_000u32).map(|i| (i % 3 + i % 7) as u8).collect();
        let inputs: Vec<Vec<u8>> = vec![
            Vec::new(),
            b"a".to_vec(),
            text[..1000].to_vec(),
            long_runs,
            far,
            big,
            short_period,
            lcg_bytes(70_000, 3),
        ];
        for input in &inputs {
            let stream = crate::compress::deflate64::compress_deflate64(input).unwrap();
            let r = reference::decompress_deflate64(&stream).unwrap();
            assert!(&r == input, "reference roundtrip, len {}", input.len());
            assert!(decompress_deflate64(&stream).unwrap() == r);
            assert!(decode_writer(&stream).unwrap() == r);
        }
    }

    /// Corrupted / truncated streams: the new decoder never panics, and on
    /// every case where both decoders succeed they agree byte-for-byte; the
    /// new decoder may only refuse what the reference accepts when the
    /// reference decoded a code the format makes invalid (over-subscribed).
    #[test]
    fn corrupt_and_truncated_streams_agree_with_reference() {
        let text = include_bytes!("../../test_data/text-1MB.txt");
        let stream = crate::compress::deflate64::compress_deflate64(&text[..20_000]).unwrap();
        let fixed = {
            use flate2::write::DeflateEncoder;
            let mut e = DeflateEncoder::new(Vec::new(), flate2::Compression::new(1));
            e.write_all(&text[..200]).unwrap();
            e.finish().unwrap()
        };
        let mut both_ok = 0;
        let mut both_err = 0;
        let mut ref_only = 0;
        let mut check = |s: &[u8]| {
            let n = decompress_deflate64(s);
            let w = decode_writer(s);
            let r = reference::decompress_deflate64(s);
            assert_eq!(n.is_ok(), w.is_ok());
            match (n, r) {
                (Ok(a), Ok(b)) => {
                    assert!(a == b, "decoders disagree on an accepted stream");
                    assert!(w.unwrap() == a);
                    both_ok += 1;
                }
                (Err(_), Err(_)) => both_err += 1,
                (Ok(_), Err(e)) => panic!("new accepts what reference rejects: {e}"),
                (Err(_), Ok(_)) => ref_only += 1,
            }
        };
        for base in [&stream, &fixed] {
            for cut in 0..base.len() {
                check(&base[..cut]);
            }
            let mut x = 12345u32;
            for _ in 0..3000 {
                let mut m = base.to_vec();
                for _ in 0..1 + (x % 3) {
                    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let i = (x as usize >> 8) % m.len();
                    m[i] ^= 1 << (x % 8);
                }
                check(&m);
            }
        }
        // Receipt counts (deterministic): printed with --nocapture.
        println!("both_ok={both_ok} both_err={both_err} ref_only={ref_only}");
        assert!(both_err > 0 && both_ok > 0);
    }
}
