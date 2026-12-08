//! Per-SECTION FFI anchors: each native encoder section next to its C
//! counterpart, driven by an identical loop on identical buffers.
//!
//! Measurement-only (`ffi-anchor` feature; never in a shipped build). The C
//! side is `ffi_anchor.c` (libdeflate v1.25's static sections, compiled from
//! the vendored submodule) plus isa-l's aarch64 checksum kernels. Consumers:
//! `benches/ffi_anchor.rs` (the criterion grid), `examples/ffi_anchor_ratio.rs`
//! (the interleaved paired-ratio table in `study/ffi-anchor-encode.md`), and
//! `tests/ffi_anchor_gate.rs` (every row's DECISION checksum is equal C vs
//! Rust, so a timing row can never compare two different amounts of work).
//!
//! Sections:
//!
//! | section   | ours                                   | C anchor                          |
//! |-----------|----------------------------------------|-----------------------------------|
//! | `hc_walk` | `hc_matchfinder_longest_match` + skip   | libdeflate `hc_matchfinder.h`     |
//! | `hc_fill` | `hc_matchfinder_skip_bytes` (insert)    | libdeflate `hc_matchfinder.h`     |
//! | `ht_walk` | `ht_matchfinder_longest_match` + skip   | libdeflate `ht_matchfinder.h`     |
//! | `emit`    | `deflate_finish_block` (huff + flush)   | libdeflate `deflate_finish_block` |
//! | `crc32`   | `crc32fast::hash` (the shipped call)    | libdeflate / isa-l 3crc_fold      |
//! | `adler32` | [`adler32`] (the shipped zlib path)     | libdeflate / isa-l adler32_neon   |

use super::bitstream::DeflateOutputBitstream;
use super::codes::DeflateFreqs;
use super::flush::{Compressor, DeflateSequence};
use super::hc_matchfinder::{
    hc_matchfinder_longest_match, hc_matchfinder_skip_bytes, HcMatchfinder,
};
use super::ht_matchfinder::{
    ht_matchfinder_longest_match, ht_matchfinder_skip_bytes, HtMatchfinder,
    HT_MATCHFINDER_REQUIRED_NBYTES,
};
use super::sequences::{
    adjust_max_and_nice_len, deflate_begin_sequences, deflate_choose_literal, deflate_choose_match,
    deflate_finish_block,
};
use super::{DEFLATE_MAX_MATCH_LEN, SEQ_STORE_LENGTH, SOFT_MAX_BLOCK_LENGTH};

const MAXLEN: u32 = DEFLATE_MAX_MATCH_LEN;

// ---------------------------------------------------------------------------
// Fixed input buffers: four classes, deterministic from (class, size, seed).
// ---------------------------------------------------------------------------

/// Input class of a fixed anchor buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Zipf-distributed words, sentences, wrapped lines (English-like).
    Text,
    /// A synthetic WebAssembly module: LEB128 immediates, compiler-idiom
    /// opcode runs, a data section of strings and tables.
    Wasm,
    /// Native-binary-like segments: random, small-int tables, smooth f32,
    /// repeated records, sparse/zero runs.
    Binary,
    /// 64 KiB segments interleaved from the three classes above.
    Mix,
}

impl Class {
    pub const ALL: [Class; 4] = [Class::Text, Class::Wasm, Class::Binary, Class::Mix];
    pub fn name(self) -> &'static str {
        match self {
            Class::Text => "text",
            Class::Wasm => "wasm",
            Class::Binary => "binary",
            Class::Mix => "mix",
        }
    }
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Zipf-ish index in `0..n` (heavy head).
    fn zipf(&mut self, n: usize) -> usize {
        let u = self.unit();
        ((n as f64) * u * u * u) as usize % n
    }
}

fn gen_text(n: usize, seed: u64) -> Vec<u8> {
    const LETTERS: &[u8] = b"eeeeeeeeeeeetttttttttaaaaaaaaooooooooiiiiiiinnnnnnnssssssshhhhhhrrrrrrdddduuulllcccmmmwwffggyyppbbvkjxqz";
    let mut r = Rng::new(seed.wrapping_mul(3) + 1);
    let vocab: Vec<Vec<u8>> = (0..4000)
        .map(|_| {
            let len = 1 + r.below(4) as usize + r.below(6) as usize;
            (0..len)
                .map(|_| LETTERS[r.below(LETTERS.len() as u64) as usize])
                .collect()
        })
        .collect();
    let mut out = Vec::with_capacity(n + 64);
    let mut col = 0usize;
    while out.len() < n {
        let words = 4 + r.below(20) as usize;
        for w in 0..words {
            let word = &vocab[r.zipf(vocab.len())];
            if col + word.len() + 1 > 72 {
                out.push(b'\n');
                col = 0;
            } else if col > 0 {
                out.push(b' ');
                col += 1;
            }
            let start = out.len();
            out.extend_from_slice(word);
            if w == 0 {
                out[start] = out[start].to_ascii_uppercase();
            }
            col += word.len();
            if w + 1 < words && r.below(9) == 0 {
                out.push(b',');
                col += 1;
            }
        }
        out.push(if r.below(8) == 0 { b'?' } else { b'.' });
        col += 1;
        if r.below(7) == 0 {
            out.extend_from_slice(b"\n\n");
            col = 0;
        }
    }
    out.truncate(n);
    out
}

fn leb_u(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn gen_wasm(n: usize, seed: u64) -> Vec<u8> {
    let mut r = Rng::new(seed.wrapping_mul(5) + 2);
    // One instruction with a plausible immediate.
    fn insn(r: &mut Rng, out: &mut Vec<u8>) {
        match r.below(16) {
            0..=3 => {
                out.push(0x20 + r.below(3) as u8); // local.get/set/tee
                leb_u(out, r.zipf(24) as u64);
            }
            4 | 5 => {
                out.push(0x41); // i32.const
                let v = if r.below(4) == 0 {
                    r.below(1 << 20)
                } else {
                    r.below(64)
                };
                leb_u(out, v);
            }
            6 => {
                out.push(0x10); // call
                leb_u(out, r.zipf(3000) as u64);
            }
            7 | 8 => {
                out.push(0x28 + r.below(10) as u8); // loads/stores
                out.push(2);
                leb_u(out, (r.zipf(64) * 4) as u64);
            }
            9 => {
                out.push(0x0d); // br_if
                leb_u(out, r.below(4));
            }
            10 => out.extend_from_slice(&[0x02, 0x40]), // block
            11 => out.push(0x0b),                       // end
            _ => out.push(0x45 + r.below(0x7a) as u8),  // numeric ops
        }
    }
    let idioms: Vec<Vec<u8>> = (0..96)
        .map(|_| {
            let mut v = Vec::new();
            for _ in 0..(3 + r.below(14)) {
                insn(&mut r, &mut v);
            }
            v
        })
        .collect();
    let mut out = b"\0asm\x01\0\0\0".to_vec();
    let code_end = n * 4 / 5;
    while out.len() < code_end {
        // function body: locals header + instruction stream + end
        let mut body = Vec::new();
        body.push(1 + r.below(3) as u8);
        for _ in 0..body[0] {
            leb_u(&mut body, 1 + r.below(8));
            body.push(0x7f - r.below(4) as u8);
        }
        for _ in 0..(8 + r.zipf(400)) {
            if r.below(10) < 7 {
                body.extend_from_slice(&idioms[r.zipf(idioms.len())]);
            } else {
                insn(&mut r, &mut body);
            }
        }
        body.push(0x0b);
        leb_u(&mut out, body.len() as u64);
        out.extend_from_slice(&body);
    }
    // data section: identifier-like strings and little-endian tables
    let text = gen_text(n / 8 + 64, seed ^ 0xda7a);
    let mut t = 0;
    while out.len() < n {
        if r.below(3) == 0 {
            for _ in 0..(4 + r.below(60)) {
                out.extend_from_slice(&(r.zipf(1 << 16) as u32).to_le_bytes());
            }
        } else {
            let len = 4 + r.below(40) as usize;
            let s = &text[t % (text.len() - len)..][..len];
            out.extend_from_slice(s);
            out.push(0);
            t += len * 7;
        }
    }
    out.truncate(n);
    out
}

fn gen_binary(n: usize, seed: u64) -> Vec<u8> {
    let mut r = Rng::new(seed.wrapping_mul(7) + 3);
    let mut out = Vec::with_capacity(n + 20_000);
    let record: Vec<u8> = (0..48).map(|_| r.next() as u8).collect();
    while out.len() < n {
        let seg = 4096 + r.below(12_288) as usize;
        let start = out.len();
        match r.below(20) {
            0..=3 => (0..seg).for_each(|_| out.push(r.next() as u8)),
            4..=8 => {
                let mut v: i64 = r.below(1 << 16) as i64;
                while out.len() - start < seg {
                    v += r.below(64) as i64 - 24;
                    out.extend_from_slice(&(v as u32).to_le_bytes());
                }
            }
            9..=11 => {
                let (f, mut ph) = (0.001 + r.unit() * 0.05, r.unit());
                while out.len() - start < seg {
                    ph += f;
                    // Fixed literal (not TAU): the buffers are pinned by value.
                    #[allow(clippy::approx_constant)]
                    let x = (ph * 6.283).sin() as f32 * 100.0;
                    out.extend_from_slice(&((x * 64.0).round() / 64.0).to_le_bytes());
                }
            }
            12..=16 => {
                let mut rec = record.clone();
                while out.len() - start < seg {
                    rec[0..4].copy_from_slice(&((out.len() / 48) as u32).to_le_bytes());
                    let k = 8 + r.below(40) as usize;
                    rec[k] = r.next() as u8;
                    out.extend_from_slice(&rec);
                }
            }
            _ => {
                while out.len() - start < seg {
                    if r.below(16) == 0 {
                        out.push(r.next() as u8);
                    } else {
                        out.push(0);
                    }
                }
            }
        }
    }
    out.truncate(n);
    out
}

/// The fixed buffer for `(class, size, seed)`. Pure function; identical on
/// every run, box and arch.
pub fn gen(class: Class, size: usize, seed: u64) -> Vec<u8> {
    match class {
        Class::Text => gen_text(size, seed),
        Class::Wasm => gen_wasm(size, seed),
        Class::Binary => gen_binary(size, seed),
        Class::Mix => {
            let parts = [
                gen_text(size, seed ^ 0x11),
                gen_wasm(size, seed ^ 0x22),
                gen_binary(size, seed ^ 0x33),
            ];
            let mut r = Rng::new(seed ^ 0x44);
            let mut out = Vec::with_capacity(size);
            while out.len() < size {
                let i = out.len();
                let take = (64 << 10).min(size - i);
                out.extend_from_slice(&parts[r.below(3) as usize][i..i + take]);
            }
            out
        }
    }
}

// ---------------------------------------------------------------------------
// C anchors.
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CSeq {
    litrunlen_and_length: u32,
    offset: u16,
    offset_slot: u16,
}

#[repr(C)]
struct CBlock {
    begin: u32,
    len: u32,
    seqs: *const CSeq,
    litlen_freqs: *const u32,
    offset_freqs: *const u32,
    is_final: u32,
}

extern "C" {
    fn anchor_c_hc_walk(input: *const u8, n: usize, depth: u32, nice: u32) -> u64;
    fn anchor_c_hc_fill(input: *const u8, n: usize) -> u64;
    fn anchor_c_ht_walk(input: *const u8, n: usize, nice: u32) -> u64;
    fn anchor_c_compressor_new(level: i32) -> *mut core::ffi::c_void;
    fn anchor_c_compressor_free(c: *mut core::ffi::c_void);
    fn anchor_c_emit_replay(
        c: *mut core::ffi::c_void,
        input: *const u8,
        blocks: *const CBlock,
        nblocks: usize,
        out: *mut u8,
        cap: usize,
    ) -> usize;
    fn anchor_c_sizeof_sequence() -> u32;
}

#[cfg(ffi_anchor_isal)]
extern "C" {
    #[link_name = "isal_anchor_crc32_gzip_refl_3crc_fold"]
    fn crc32_gzip_refl_3crc_fold(crc: u32, buf: *const u8, len: u64) -> u32;
    #[link_name = "isal_anchor_adler32_neon"]
    fn adler32_neon(adler: u32, buf: *const u8, len: u64) -> u32;
}

/// Section `hc_walk`, C anchor. Returns the decision checksum.
pub fn hc_walk_c(buf: &[u8], depth: u32, nice: u32) -> u64 {
    unsafe { anchor_c_hc_walk(buf.as_ptr(), buf.len(), depth, nice) }
}

/// Section `hc_walk`, ours: the same loop over the port's matchfinder.
pub fn hc_walk_rust(buf: &[u8], depth: u32, nice: u32) -> u64 {
    let mut mf = HcMatchfinder::new();
    let (n, mut in_base, mut in_next) = (buf.len(), 0usize, 0usize);
    let (mut max_len, mut nice_len) = (MAXLEN, nice.min(MAXLEN));
    let mut next_hashes = [0u32; 2];
    let mut sum = 0u64;
    while in_next < n {
        let mut offset = 0u32;
        adjust_max_and_nice_len(&mut max_len, &mut nice_len, n - in_next);
        let length = hc_matchfinder_longest_match(
            &mut mf,
            buf,
            &mut in_base,
            in_next,
            2,
            max_len,
            nice_len,
            depth,
            0,
            &mut next_hashes,
            &mut offset,
        );
        if length >= 3 {
            sum += ((length as u64) << 32) + offset as u64;
            hc_matchfinder_skip_bytes(
                &mut mf,
                buf,
                &mut in_base,
                in_next + 1,
                n,
                length - 1,
                &mut next_hashes,
            );
            in_next += length as usize;
        } else {
            sum += 1;
            in_next += 1;
        }
    }
    sum
}

/// Section `hc_fill`, C anchor. Returns a checksum of the final table state.
pub fn hc_fill_c(buf: &[u8]) -> u64 {
    unsafe { anchor_c_hc_fill(buf.as_ptr(), buf.len()) }
}

/// Section `hc_fill`, ours.
pub fn hc_fill_rust(buf: &[u8]) -> u64 {
    let mut mf = HcMatchfinder::new();
    let (n, mut in_base, mut in_next) = (buf.len(), 0usize, 0usize);
    let mut next_hashes = [0u32; 2];
    while n - in_next > MAXLEN as usize + 5 {
        hc_matchfinder_skip_bytes(
            &mut mf,
            buf,
            &mut in_base,
            in_next,
            n,
            MAXLEN,
            &mut next_hashes,
        );
        in_next += MAXLEN as usize;
    }
    mf.tables_flat().iter().fold(0u64, |s, &p| {
        s.wrapping_mul(31).wrapping_add(p as u16 as u64)
    })
}

/// Section `ht_walk`, C anchor.
pub fn ht_walk_c(buf: &[u8], nice: u32) -> u64 {
    unsafe { anchor_c_ht_walk(buf.as_ptr(), buf.len(), nice) }
}

/// Section `ht_walk`, ours.
pub fn ht_walk_rust(buf: &[u8], nice: u32) -> u64 {
    let mut mf = HtMatchfinder::new();
    let (n, mut in_base, mut in_next) = (buf.len(), 0usize, 0usize);
    let (mut max_len, mut nice_len) = (MAXLEN, nice.min(MAXLEN));
    let mut next_hash = 0u32;
    let mut sum = 0u64;
    while in_next < n {
        let mut offset = 0u32;
        let remaining = n - in_next;
        if remaining < MAXLEN as usize {
            max_len = remaining as u32;
            if max_len < HT_MATCHFINDER_REQUIRED_NBYTES {
                sum += max_len as u64;
                break;
            }
            nice_len = nice_len.min(max_len);
        }
        let length = ht_matchfinder_longest_match(
            &mut mf,
            buf,
            &mut in_base,
            in_next,
            max_len,
            nice_len,
            &mut next_hash,
            &mut offset,
        );
        if length != 0 {
            sum += ((length as u64) << 32) + offset as u64;
            ht_matchfinder_skip_bytes(
                &mut mf,
                buf,
                &mut in_base,
                in_next + 1,
                n,
                length - 1,
                &mut next_hash,
            );
            in_next += length as usize;
        } else {
            sum += 1;
            in_next += 1;
        }
    }
    sum
}

// ---------------------------------------------------------------------------
// Section `emit`: a fixed block plan replayed through both block writers.
// ---------------------------------------------------------------------------

struct PlanBlock {
    begin: usize,
    len: usize,
    seqs: Vec<DeflateSequence>,
    cseqs: Vec<CSeq>,
    freqs: DeflateFreqs,
    is_final: bool,
}

/// A block plan: the sequences and frequencies of a greedy hash-chain parse
/// (depth 16, nice 30 — libdeflate's L4 search) cut at libdeflate's soft
/// block length / sequence-store limits. Built ONCE, untimed; both arms then
/// replay exactly these blocks.
pub struct EmitPlan {
    blocks: Vec<PlanBlock>,
}

impl EmitPlan {
    pub fn build(buf: &[u8]) -> Self {
        let (depth, nice) = (16u32, 30u32);
        let mut c = Compressor::new();
        let mut mf = HcMatchfinder::new();
        let (n, mut in_base, mut in_next) = (buf.len(), 0usize, 0usize);
        let (mut max_len, mut nice_len) = (MAXLEN, nice);
        let mut next_hashes = [0u32; 2];
        let mut blocks = Vec::new();
        let mut seqs = vec![DeflateSequence::default(); SEQ_STORE_LENGTH + 1];
        while in_next < n {
            let begin = in_next;
            let block_end = (begin + SOFT_MAX_BLOCK_LENGTH).min(n);
            let mut seq_idx = 0usize;
            deflate_begin_sequences(&mut c, &mut seqs[0]);
            while in_next < block_end && seq_idx < SEQ_STORE_LENGTH {
                let mut offset = 0u32;
                adjust_max_and_nice_len(&mut max_len, &mut nice_len, n - in_next);
                let length = hc_matchfinder_longest_match(
                    &mut mf,
                    buf,
                    &mut in_base,
                    in_next,
                    2,
                    max_len,
                    nice_len,
                    depth,
                    0,
                    &mut next_hashes,
                    &mut offset,
                );
                if length >= 3 {
                    deflate_choose_match(&mut c, length, offset, false, &mut seqs, &mut seq_idx);
                    hc_matchfinder_skip_bytes(
                        &mut mf,
                        buf,
                        &mut in_base,
                        in_next + 1,
                        n,
                        length - 1,
                        &mut next_hashes,
                    );
                    in_next += length as usize;
                } else {
                    deflate_choose_literal(
                        &mut c,
                        buf[in_next] as usize,
                        false,
                        &mut seqs[seq_idx],
                    );
                    in_next += 1;
                }
            }
            let used = seqs[..=seq_idx].to_vec();
            let cseqs = used
                .iter()
                .map(|s| CSeq {
                    litrunlen_and_length: s.litrunlen_and_length,
                    offset: s.offset,
                    offset_slot: s.offset_slot,
                })
                .collect();
            blocks.push(PlanBlock {
                begin,
                len: in_next - begin,
                seqs: used,
                cseqs,
                freqs: c.freqs.clone(),
                is_final: in_next == n,
            });
        }
        EmitPlan { blocks }
    }

    pub fn nblocks(&self) -> usize {
        self.blocks.len()
    }
}

/// Output capacity both emit arms write into.
pub fn emit_cap(n: usize) -> usize {
    n + n / 8 + 65_536
}

/// Section `emit`, ours: replay the plan through `deflate_finish_block`.
/// Returns the stream length; `out` holds the raw DEFLATE stream.
pub fn emit_rust(plan: &EmitPlan, buf: &[u8], out: &mut [u8]) -> usize {
    let mut c = Compressor::new();
    let mut os = DeflateOutputBitstream::new(out);
    for b in &plan.blocks {
        c.freqs = b.freqs.clone();
        deflate_finish_block(
            &mut c,
            &mut os,
            &buf[b.begin..b.begin + b.len],
            b.len as u32,
            &b.seqs,
            b.is_final,
        );
    }
    if os.overflow {
        return 0;
    }
    let mut n = os.next;
    if os.bitcount != 0 {
        os.buf[n] = os.bitbuf as u8;
        n += 1;
    }
    n
}

/// A libdeflate compressor object for the C emit arm (allocated once, outside
/// the timed region, like ours is per call — `Compressor::new` is ~10 KB of
/// table init and is included on the Rust side; the C alloc is not, which only
/// ever biases the row AGAINST ours).
pub struct CEmitter(*mut core::ffi::c_void);
impl CEmitter {
    pub fn new() -> Self {
        assert_eq!(
            unsafe { anchor_c_sizeof_sequence() } as usize,
            core::mem::size_of::<CSeq>()
        );
        let p = unsafe { anchor_c_compressor_new(4) };
        assert!(!p.is_null());
        CEmitter(p)
    }
}
impl Default for CEmitter {
    fn default() -> Self {
        Self::new()
    }
}
impl Drop for CEmitter {
    fn drop(&mut self) {
        unsafe { anchor_c_compressor_free(self.0) }
    }
}

/// Section `emit`, C anchor.
pub fn emit_c(e: &CEmitter, plan: &EmitPlan, buf: &[u8], out: &mut [u8]) -> usize {
    let cblocks: Vec<CBlock> = plan
        .blocks
        .iter()
        .map(|b| CBlock {
            begin: b.begin as u32,
            len: b.len as u32,
            seqs: b.cseqs.as_ptr(),
            litlen_freqs: b.freqs.litlen.as_ptr(),
            offset_freqs: b.freqs.offset.as_ptr(),
            is_final: b.is_final as u32,
        })
        .collect();
    unsafe {
        anchor_c_emit_replay(
            e.0,
            buf.as_ptr(),
            cblocks.as_ptr(),
            cblocks.len(),
            out.as_mut_ptr(),
            out.len(),
        )
    }
}

// ---------------------------------------------------------------------------
// Checksums.
// ---------------------------------------------------------------------------

/// Section `crc32`, ours: the call the shipped gzip writer makes
/// (`src/compress/deflate/mod.rs`, `encode_gzip_slack_padded_to_vec`).
pub fn crc32_rust(buf: &[u8]) -> u32 {
    crc32fast::hash(buf)
}

/// Section `crc32`, libdeflate anchor (`libdeflate_crc32`, runtime-dispatched).
pub fn crc32_libdeflate(buf: &[u8]) -> u32 {
    unsafe { libdeflate_sys::libdeflate_crc32(0, buf.as_ptr() as *const _, buf.len()) }
}

/// Section `crc32`, isa-l anchor (`crc32_gzip_refl_3crc_fold`, the kernel
/// isa-l's dispatcher selects on CRC32+PMULL cores other than N1/A57/A72).
#[cfg(ffi_anchor_isal)]
pub fn crc32_isal(buf: &[u8]) -> u32 {
    unsafe { crc32_gzip_refl_3crc_fold(0, buf.as_ptr(), buf.len() as u64) }
}

/// Section `adler32`, ours (the zlib-container path).
pub fn adler32_rust(buf: &[u8]) -> u32 {
    crate::compress::zlib_container::adler32(buf)
}

/// Section `adler32`, libdeflate anchor.
pub fn adler32_libdeflate(buf: &[u8]) -> u32 {
    unsafe { libdeflate_sys::libdeflate_adler32(1, buf.as_ptr() as *const _, buf.len()) }
}

/// Section `adler32`, isa-l anchor (`adler32_neon`).
#[cfg(ffi_anchor_isal)]
pub fn adler32_isal(buf: &[u8]) -> u32 {
    unsafe { adler32_neon(1, buf.as_ptr(), buf.len() as u64) }
}

/// Whether the isa-l arm was compiled for this target.
pub const HAS_ISAL: bool = cfg!(ffi_anchor_isal);
