//! Confidence-audit grid harness (bench-only).
//!
//! Drives the confidence-audit anchor set from ONE process at matched
//! settings: gzippy's production API vs libdeflate (libdeflater 1.25),
//! ISA-L/igzip (isal 0.5, vendored C), zlib-ng (flate2 `zlib-ng` backend),
//! zlib 1.3.1 and miniz 3.0.2 (the latter two cc-built from the `external/`
//! submodules by build.rs under the `ffi-anchor` feature).
//!
//! Build:  cargo build --release --features ffi-anchor \
//!             --example confidence_grid
//! Usage:  confidence_grid <SECTION> <CODEC> --input FILE [--level N]
//!                          [--threads N] [--iters N] [--out N]
//!                          [--emit FILE | --check FILE]
//!
//! Sections: dec-gzip dec-deflate dec-zlib dec-deflate64
//!           enc-gzip enc-deflate enc-zlib enc-deflate64
//! Codecs:   gzippy libdeflate isal zlib zlibng miniz (per-section subsets:
//!           deflate64 encode is ours-only, deflate64 decode adds zlib's
//!           infback9; gzippy's zlib container is CLI-only — see the
//!           receipt's N/A rows)
//!
//! Timing protocol: 1 warmup iteration (also the `--check` pass), then
//! `--iters` measured iterations, one TSV row each. The suite driver
//! (`scripts/audit/grid.sh`) interleaves cell invocations round-robin and
//! brackets the whole run with the shared bench lock. Every competitor's
//! one-shot state is freshly allocated per iteration (no arm gets its
//! allocation hoisted out of the measured region); the output buffer is
//! sized once per invocation and reused across iterations for ALL codecs.
//!
//! This harness is NOT in the production graph: it only links under
//! `ffi-anchor`, and `src/**` never references these symbols.

mod mzffi {
    //! zlib 1.3.1 + miniz 3.0.2 + zlib-contrib infback9 (deflate64) FFI.
    use std::os::raw::{c_char, c_int, c_ulong, c_void};

    pub const Z_DEFLATED: c_int = 8;
    pub const Z_FINISH: c_int = 4;
    pub const Z_NO_FLUSH: c_int = 0;
    pub const Z_OK: c_int = 0;
    pub const Z_STREAM_END: c_int = 1;
    pub const Z_DEFAULT_STRATEGY: c_int = 0;

    pub const ZLIB_VERSION: &[u8] = b"1.3.1\0";

    /// zlib 1.3.1 `z_stream`, LP64 layout mirroring zlib.h. Zeroed
    /// `zalloc`/`zfree`/`opaque` = zlib's internal default allocation
    /// (documented, unmodified): every run allocates its own state.
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct ZStream {
        pub next_in: *mut u8,
        pub avail_in: u32,
        pub total_in: c_ulong,
        pub next_out: *mut u8,
        pub avail_out: u32,
        pub total_out: c_ulong,
        pub msg: *mut c_char,
        pub state: *mut c_void,
        pub zalloc: Option<unsafe extern "C" fn(*mut c_void, u32, u32) -> *mut c_void>,
        pub zfree: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
        pub opaque: *mut c_void,
        pub data_type: c_int,
        pub adler: c_ulong,
        pub reserved: c_ulong,
    }

    impl ZStream {
        pub fn zeroed() -> Self {
            unsafe { std::mem::zeroed() }
        }
    }

    unsafe extern "C" {
        fn deflateInit2_(
            strm: *mut ZStream,
            level: c_int,
            method: c_int,
            window_bits: c_int,
            mem_level: c_int,
            strategy: c_int,
            version: *const c_char,
            stream_size: c_int,
        ) -> c_int;
        pub fn deflate(strm: *mut ZStream, flush: c_int) -> c_int;
        pub fn deflateEnd(strm: *mut ZStream) -> c_int;
        fn inflateInit2_(
            strm: *mut ZStream,
            window_bits: c_int,
            version: *const c_char,
            stream_size: c_int,
        ) -> c_int;
        pub fn inflate(strm: *mut ZStream, flush: c_int) -> c_int;
        pub fn inflateEnd(strm: *mut ZStream) -> c_int;

        pub fn mz_crc32(crc: c_ulong, ptr: *const u8, buf_len: usize) -> c_ulong;
        pub fn mz_compress2(
            dest: *mut u8,
            dest_len: *mut c_ulong,
            source: *const u8,
            source_len: c_ulong,
            level: c_int,
        ) -> c_int;
        pub fn tinfl_decompress_mem_to_mem(
            out: *mut u8,
            out_len: usize,
            src: *const u8,
            src_len: usize,
            flags: c_int,
        ) -> usize;
        pub fn tdefl_compress_mem_to_mem(
            out: *mut u8,
            out_len: usize,
            src: *const u8,
            src_len: usize,
            flags: c_int,
        ) -> usize;
        pub fn tdefl_create_comp_flags_from_zip_params(
            level: c_int,
            window_bits: c_int,
            strategy: c_int,
        ) -> u32;

        pub fn inflateBack9(
            strm: *mut ZStream,
            in_fn: InFunc,
            in_desc: *mut c_void,
            out_fn: OutFunc,
            out_desc: *mut c_void,
        ) -> c_int;
        pub fn inflateBack9End(strm: *mut ZStream);
        pub fn inflateBack9Init_(
            strm: *mut ZStream,
            window: *mut u8,
            version: *const c_char,
            stream_size: c_int,
        ) -> c_int;
    }

    /// zlib.h's `in_func` for inflateBack*: `(desc, &next)` → bytes handed
    /// over via *next, return value = the byte count. (The older
    /// three-argument shape with the count slot was my first draft and
    /// crashes — the C header is authoritative.)
    pub type InFunc = unsafe extern "C" fn(desc: *mut c_void, buf: *mut *const u8) -> u32;
    pub type OutFunc = unsafe extern "C" fn(desc: *mut c_void, buf: *mut u8, len: u32) -> c_int;

    pub fn stream_size() -> c_int {
        std::mem::size_of::<ZStream>() as c_int
    }

    pub fn init_deflate(st: *mut ZStream, level: u32, window_bits: c_int) {
        let rc = unsafe {
            deflateInit2_(
                st,
                level as c_int,
                Z_DEFLATED,
                window_bits,
                8, // zlib's DEF_MEM_LEVEL default
                Z_DEFAULT_STRATEGY,
                ZLIB_VERSION.as_ptr() as *const c_char,
                stream_size(),
            )
        };
        assert!(rc == Z_OK, "zlib deflateInit2_ failed rc={rc}");
    }

    pub fn init_inflate(st: *mut ZStream, window_bits: c_int) {
        let rc = unsafe {
            inflateInit2_(
                st,
                window_bits,
                ZLIB_VERSION.as_ptr() as *const c_char,
                stream_size(),
            )
        };
        assert!(rc == Z_OK, "zlib inflateInit2_ failed rc={rc}");
    }
}

use mzffi::ZStream;
use std::io::{Read as _, Write as _};

/// Sections. `dec-<fmt>` benchmarks each codec's decoder over the SAME
/// input stream; `enc-<fmt>` each codec's encoder over the SAME raw input.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Section {
    DecGzip,
    DecDeflate,
    DecZlib,
    DecDeflate64,
    EncGzip,
    EncDeflate,
    EncZlib,
    EncDeflate64,
}

impl Section {
    fn name(self) -> &'static str {
        match self {
            Section::DecGzip => "dec-gzip",
            Section::DecDeflate => "dec-deflate",
            Section::DecZlib => "dec-zlib",
            Section::DecDeflate64 => "dec-deflate64",
            Section::EncGzip => "enc-gzip",
            Section::EncDeflate => "enc-deflate",
            Section::EncZlib => "enc-zlib",
            Section::EncDeflate64 => "enc-deflate64",
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Codec {
    Gzippy,
    Libdeflate,
    Isal,
    Zlib,
    Zlibng,
    Miniz,
}

impl Codec {
    fn name(self) -> &'static str {
        match self {
            Codec::Gzippy => "gzippy",
            Codec::Libdeflate => "libdeflate",
            Codec::Isal => "isal",
            Codec::Zlib => "zlib",
            Codec::Zlibng => "zlibng",
            Codec::Miniz => "miniz",
        }
    }
}

struct Args {
    section: Section,
    codec: Codec,
    input: String,
    level: u32,
    threads: usize,
    iters: usize,
    check: Option<String>,
    emit: Option<String>,
    out_hint: usize,
}

fn usage() -> ! {
    eprintln!(
        "usage: confidence_grid <SECTION> <CODEC> --input F [--level N] [--threads N] \
         [--iters N] [--out N] [--emit F | --check F]"
    );
    std::process::exit(2)
}

fn parse() -> Args {
    let mut it = std::env::args().skip(1);
    let parse_section = |s: &str| match s {
        "dec-gzip" => Section::DecGzip,
        "dec-deflate" => Section::DecDeflate,
        "dec-zlib" => Section::DecZlib,
        "dec-deflate64" => Section::DecDeflate64,
        "enc-gzip" => Section::EncGzip,
        "enc-deflate" => Section::EncDeflate,
        "enc-zlib" => Section::EncZlib,
        "enc-deflate64" => Section::EncDeflate64,
        _ => usage(),
    };
    let parse_codec = |s: &str| match s {
        "gzippy" => Codec::Gzippy,
        "libdeflate" => Codec::Libdeflate,
        "isal" => Codec::Isal,
        "zlib" => Codec::Zlib,
        "zlibng" => Codec::Zlibng,
        "miniz" => Codec::Miniz,
        _ => usage(),
    };
    let mut args = Args {
        section: parse_section(&it.next().unwrap_or_else(|| usage())),
        codec: parse_codec(&it.next().unwrap_or_else(|| usage())),
        input: String::new(),
        level: 6,
        threads: 1,
        iters: 5,
        check: None,
        emit: None,
        out_hint: 0,
    };
    while let Some(a) = it.next() {
        match a.as_str() {
            "--input" => args.input = it.next().unwrap_or_else(|| usage()),
            "--level" => args.level = it.next().unwrap_or_else(|| usage()).parse().unwrap(),
            "--threads" => args.threads = it.next().unwrap_or_else(|| usage()).parse().unwrap(),
            "--iters" => args.iters = it.next().unwrap_or_else(|| usage()).parse().unwrap(),
            "--out" => args.out_hint = it.next().unwrap_or_else(|| usage()).parse().unwrap(),
            "--check" => args.check = Some(it.next().unwrap_or_else(|| usage())),
            "--emit" => args.emit = Some(it.next().unwrap_or_else(|| usage())),
            _ => usage(),
        }
    }
    args
}

/// Reject N/A cells up front so the orchestrator's matrix matches the
/// receipt rows exactly (nothing gets silently "measured" as nothing).
fn validate_cell(section: Section, codec: Codec) -> Result<(), String> {
    let ok = match (section, codec) {
        // deflate64: decode = ours + zlib's infback9 contrib only;
        // encode = ours only. No audited vendor ships the other cells.
        (Section::DecDeflate64, Codec::Gzippy | Codec::Zlib) => true,
        (Section::DecDeflate64, _) => false,
        (Section::EncDeflate64, Codec::Gzippy) => true,
        (Section::EncDeflate64, _) => false,
        // zlib container: gzippy's public library API has no zlib route
        // (CLI `-z` only) — the harness measures the CLI-config rows outside
        // this binary; everything else is in.
        (Section::DecZlib | Section::EncZlib, Codec::Gzippy) => false,
        _ => true,
    };
    if ok {
        Ok(())
    } else {
        Err(format!(
            "cell ({} x {}) is a receipt N/A row",
            section.name(),
            codec.name()
        ))
    }
}

/// Output capacity per invocation. Encode rows: zlib compressBound + a
/// gzip-container margin (an incompressible worst case may grow a stored
/// stream slightly past the input). Decode rows get `--out N` when the
/// orchestrator knows the raw size; a 16x fallback covers self-test runs.
fn out_cap(section: Section, in_len: usize, out_hint: usize) -> usize {
    match section {
        Section::EncDeflate64 => in_len.saturating_mul(2) + (1 << 20),
        Section::EncGzip | Section::EncDeflate | Section::EncZlib => {
            in_len.saturating_mul(2) + (1 << 20)
        }
        _ => {
            if out_hint > 0 {
                out_hint
            } else {
                in_len.saturating_mul(16).saturating_add(1 << 16)
            }
        }
    }
}

/// Strip a gzip header (RFC 1952) for miniz's raw-decode path. miniz 3.0.2
/// ships no gzip-container API — the 10-byte fixed header + variable
/// fields parse is the same work every rival does internally. The CRC32
/// trailer is NOT verified by tinfl (a MINIZ limitation recorded in the
/// receipt).
fn gzip_header_len(data: &[u8]) -> usize {
    assert!(data.len() >= 20 && data[0] == 0x1f && data[1] == 0x8b && data[2] == 8);
    let flg = data[3];
    let mut p = 10usize;
    if flg & 0x04 != 0 {
        let xlen = u16::from_le_bytes([data[p], data[p + 1]]) as usize;
        p += 2 + xlen;
    }
    if flg & 0x08 != 0 {
        // FNAME: NUL-terminated
        while data[p] != 0 {
            p += 1;
        }
        p += 1;
    }
    if flg & 0x10 != 0 {
        while data[p] != 0 {
            p += 1;
        }
        p += 1;
    }
    if flg & 0x02 != 0 {
        p += 2;
    }
    p
}

/// One measured step per (codec, section). Every arm allocates its own
/// fresh state; the output buffer is the caller's single reusable buffer.
fn run_once(args: &Args, data: &[u8], out: &mut Vec<u8>) -> usize {
    let level = args.level;
    match (args.section, args.codec) {
        // ═══ gzippy (pure-Rust production API) ══════════════════════════════
        (Section::DecGzip, Codec::Gzippy) => {
            out.clear();
            gzippy::decompress_to_writer_with_threads(data, out, args.threads).unwrap();
            out.len()
        }
        (Section::DecDeflate, Codec::Gzippy) => {
            let v = gzippy::decompress_raw(data).unwrap();
            std::hint::black_box(v.len());
            v.len()
        }
        (Section::DecDeflate64, Codec::Gzippy) => {
            out.clear();
            gzippy::decompress_deflate64_to_writer(data, out).unwrap();
            out.len()
        }
        (Section::EncGzip, Codec::Gzippy) => {
            out.clear();
            gzippy::compress_to_writer_with_threads(
                std::io::Cursor::new(data),
                &mut *out,
                level.min(12) as u8,
                args.threads,
            )
            .unwrap();
            out.len()
        }
        (Section::EncDeflate, Codec::Gzippy) => {
            out.clear();
            let v = gzippy::compress_raw(data, level.min(12) as u8).unwrap();
            out.extend_from_slice(&v);
            out.len()
        }
        (Section::EncDeflate64, Codec::Gzippy) => {
            out.clear();
            gzippy::compress_deflate64_to_writer(data, out).unwrap();
            out.len()
        }

        // ═══ libdeflate (libdeflater 1.25, statically linked) ═══════════════
        (Section::DecGzip, Codec::Libdeflate) => {
            let mut d = libdeflater::Decompressor::new();
            d.gzip_decompress(data, out).unwrap()
        }
        (Section::DecDeflate, Codec::Libdeflate) => {
            let mut d = libdeflater::Decompressor::new();
            d.deflate_decompress(data, out).unwrap()
        }
        (Section::DecZlib, Codec::Libdeflate) => {
            let mut d = libdeflater::Decompressor::new();
            d.zlib_decompress(data, out).unwrap()
        }
        (Section::EncGzip, Codec::Libdeflate) => {
            let lvl = libdeflater::CompressionLvl::new(level.min(12) as i32).unwrap();
            let mut c = libdeflater::Compressor::new(lvl);
            c.gzip_compress(data, out).unwrap()
        }
        (Section::EncDeflate, Codec::Libdeflate) => {
            let lvl = libdeflater::CompressionLvl::new(level.min(12) as i32).unwrap();
            let mut c = libdeflater::Compressor::new(lvl);
            c.deflate_compress(data, out).unwrap()
        }
        (Section::EncZlib, Codec::Libdeflate) => {
            let lvl = libdeflater::CompressionLvl::new(level.min(12) as i32).unwrap();
            let mut c = libdeflater::Compressor::new(lvl);
            c.zlib_compress(data, out).unwrap()
        }

        // ═══ ISA-L / igzip (isal 0.5 → vendored isa-l C) ════════════════════
        (Section::DecGzip, Codec::Isal) => {
            isal::decompress_into(data, out, isal::Codec::Gzip).unwrap()
        }
        (Section::DecDeflate, Codec::Isal) => {
            isal::decompress_into(data, out, isal::Codec::Deflate).unwrap()
        }
        (Section::DecZlib, Codec::Isal) => {
            isal::decompress_into(data, out, isal::Codec::Zlib).unwrap()
        }
        (
            Section::EncGzip | Section::EncDeflate | Section::EncZlib,
            Codec::Isal,
        ) => {
            let codec = match args.section {
                Section::EncGzip => isal::Codec::Gzip,
                Section::EncZlib => isal::Codec::Zlib,
                _ => isal::Codec::Deflate,
            };
            // ISA-L's scale is 0-3: labels >= 2 all run its strongest (3).
            let lvl = match level {
                0 => isal::CompressionLevel::Zero,
                1 => isal::CompressionLevel::One,
                _ => isal::CompressionLevel::Three,
            };
            isal::compress_into(data, out, lvl, codec).unwrap()
        }

        // ═══ zlib 1.3.1 (raw z_stream FFI) ══════════════════════════════════
        (Section::DecGzip | Section::DecDeflate | Section::DecZlib, Codec::Zlib) => {
            let wb: std::os::raw::c_int = match args.section {
                Section::DecGzip => 15 + 16,
                Section::DecZlib => 15,
                _ => -15,
            };
            let mut st = ZStream::zeroed();
            mzffi::init_inflate(&mut st, wb);
            unsafe {
                st.next_in = data.as_ptr() as *mut _;
                st.avail_in = data.len() as u32;
                st.next_out = out.as_mut_ptr();
                st.avail_out = out.len() as u32;
                loop {
                    let rc = mzffi::inflate(&mut st, mzffi::Z_NO_FLUSH);
                    if rc == mzffi::Z_STREAM_END {
                        break;
                    }
                    assert!(rc == mzffi::Z_OK, "zlib inflate rc={rc}");
                }
                let n = st.total_out as usize;
                mzffi::inflateEnd(&mut st);
                n
            }
        }
        (Section::EncGzip | Section::EncDeflate | Section::EncZlib, Codec::Zlib) => {
            let wb: std::os::raw::c_int = match args.section {
                Section::EncGzip => 15 + 16,
                Section::EncZlib => 15,
                _ => -15,
            };
            let mut st = ZStream::zeroed();
            mzffi::init_deflate(&mut st, level.min(9), wb);
            unsafe {
                st.next_in = data.as_ptr() as *mut _;
                st.avail_in = data.len() as u32;
                st.next_out = out.as_mut_ptr();
                st.avail_out = out.len() as u32;
                loop {
                    let rc = mzffi::deflate(&mut st, mzffi::Z_FINISH);
                    if rc == mzffi::Z_STREAM_END {
                        break;
                    }
                    assert!(rc == mzffi::Z_OK, "zlib deflate rc={rc}");
                }
                let n = st.total_out as usize;
                mzffi::deflateEnd(&mut st);
                n
            }
        }
        (Section::DecDeflate64, Codec::Zlib) => {
            // zlib-contrib inflateBack9: THE deflate64 decode reference in
            // the audited set (contrib/infback9; callback API, 64 KiB
            // user-provided window mandatory).
            out.clear();
            let mut window: [u8; 65_536] = [0; 65_536];
            let mut st = ZStream::zeroed();
            let mut ctx = Inf9Ctx { data, pos: 0, out };
            unsafe {
                let rc = mzffi::inflateBack9Init_(
                    &mut st,
                    window.as_mut_ptr(),
                    mzffi::ZLIB_VERSION.as_ptr() as *const _,
                    mzffi::stream_size(),
                );
                assert!(rc == mzffi::Z_OK, "inflateBack9Init rc={rc}");
                let rc = mzffi::inflateBack9(
                    &mut st,
                    inf9_in,
                    &mut ctx as *mut _ as *mut _,
                    inf9_out,
                    &mut ctx as *mut _ as *mut _,
                );
                mzffi::inflateBack9End(&mut st);
                assert!(rc == mzffi::Z_STREAM_END, "inflateBack9 rc={rc}");
            }
            drop(ctx);
            out.len()
        }

        // ═══ miniz 3.0.2 (tinfl/tdefl one-shots) ════════════════════════════
        (Section::DecGzip, Codec::Miniz) => {
            let p = gzip_header_len(data);
            let n = unsafe {
                mzffi::tinfl_decompress_mem_to_mem(
                    out.as_mut_ptr(),
                    out.len(),
                    data.as_ptr().add(p),
                    data.len() - p - 8, // - CRC32 + ISIZE trailer
                    0,
                )
            };
            assert_ne!(n, usize::MAX, "tinfl gzip failed");
            n
        }
        (Section::DecDeflate, Codec::Miniz) => {
            let n = unsafe {
                mzffi::tinfl_decompress_mem_to_mem(
                    out.as_mut_ptr(),
                    out.len(),
                    data.as_ptr(),
                    data.len(),
                    0,
                )
            };
            assert_ne!(n, usize::MAX, "tinfl raw failed");
            n
        }
        (Section::DecZlib, Codec::Miniz) => {
            // PARSE_ZLIB + COMPUTE_ADLER32 = the same work mz_streams do.
            let n = unsafe {
                mzffi::tinfl_decompress_mem_to_mem(
                    out.as_mut_ptr(),
                    out.len(),
                    data.as_ptr(),
                    data.len(),
                    1 | 8,
                )
            };
            assert_ne!(n, usize::MAX, "tinfl zlib failed");
            n
        }
        (Section::EncDeflate, Codec::Miniz) => {
            let flags = unsafe {
                mzffi::tdefl_create_comp_flags_from_zip_params(level.min(10) as i32, -15, 0)
                    as i32
            };
            let n = unsafe {
                mzffi::tdefl_compress_mem_to_mem(
                    out.as_mut_ptr(),
                    out.len(),
                    data.as_ptr(),
                    data.len(),
                    flags,
                )
            };
            assert_ne!(n, 0, "tdefl raw failed");
            n
        }
        (Section::EncZlib, Codec::Miniz) => {
            let mut dlen = out.len() as std::os::raw::c_ulong;
            let rc = unsafe {
                mzffi::mz_compress2(
                    out.as_mut_ptr(),
                    &mut dlen,
                    data.as_ptr(),
                    data.len() as _,
                    level.min(9) as i32,
                )
            };
            assert!(rc == 0, "mz_compress2 rc={rc}");
            dlen as usize
        }
        (Section::EncGzip, Codec::Miniz) => {
            // miniz has NO gzip container: 10-B RFC header + tdefl raw +
            // CRC32/ISIZE trailer (mz_crc32 is provided by miniz).
            let flags = unsafe {
                mzffi::tdefl_create_comp_flags_from_zip_params(level.min(10) as i32, -15, 0)
                    as i32
            };
            let hdr: [u8; 10] = [0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff];
            let n = unsafe {
                mzffi::tdefl_compress_mem_to_mem(
                    out.as_mut_ptr().add(10),
                    out.len() - 18,
                    data.as_ptr(),
                    data.len(),
                    flags,
                )
            };
            assert_ne!(n, 0, "tdefl gzip failed");
            let crc = unsafe { mzffi::mz_crc32(0, data.as_ptr(), data.len()) } as u32;
            out[..10].copy_from_slice(&hdr);
            out[10 + n..10 + n + 4].copy_from_slice(&crc.to_le_bytes());
            out[10 + n + 4..10 + n + 8].copy_from_slice(&(data.len() as u32).to_le_bytes());
            10 + n + 8
        }

        // ═══ zlib-ng via flate2 (libz-ng-sys; streaming io shapes) ══════════
        (Section::DecGzip, Codec::Zlibng) => {
            out.clear();
            let mut r = flate2::read::GzDecoder::new(std::io::Cursor::new(data));
            r.read_to_end(out).unwrap()
        }
        (Section::DecDeflate, Codec::Zlibng) => {
            out.clear();
            let mut r = flate2::read::DeflateDecoder::new(std::io::Cursor::new(data));
            r.read_to_end(out).unwrap()
        }
        (Section::DecZlib, Codec::Zlibng) => {
            out.clear();
            let mut r = flate2::read::ZlibDecoder::new(std::io::Cursor::new(data));
            r.read_to_end(out).unwrap()
        }
        (Section::EncGzip, Codec::Zlibng) => {
            out.clear();
            let mut e =
                flate2::write::GzEncoder::new(&mut *out, flate2::Compression::new(level.min(9)));
            e.write_all(data).unwrap();
            let _ = e.finish().unwrap();
            out.len()
        }
        (Section::EncDeflate, Codec::Zlibng) => {
            out.clear();
            let mut e = flate2::write::DeflateEncoder::new(
                &mut *out,
                flate2::Compression::new(level.min(9)),
            );
            e.write_all(data).unwrap();
            let _ = e.finish().unwrap();
            out.len()
        }
        (Section::EncZlib, Codec::Zlibng) => {
            out.clear();
            let mut e = flate2::write::ZlibEncoder::new(
                &mut *out,
                flate2::Compression::new(level.min(9)),
            );
            e.write_all(data).unwrap();
            let _ = e.finish().unwrap();
            out.len()
        }

        _ => panic!("invalid cell (validate_cell should have rejected)"),
    }
}

// ── zlib-contrib infback9 callbacks (deflate64 decode context) ───────────────

/// Callback context: hand over contiguous 1 MiB input chunks; the output
/// callback appends 64K pages into `out`. infback9 veries the deflate64
/// grammar itself (windowBits is not a parameter of inflateBack9).
struct Inf9Ctx<'a> {
    data: &'a [u8],
    pos: usize,
    out: &'a mut Vec<u8>,
}

unsafe extern "C" fn inf9_in(desc: *mut std::os::raw::c_void, buf: *mut *const u8) -> u32 {
    let ctx = &mut *(desc as *mut Inf9Ctx);
    let n = ctx.data.len().saturating_sub(ctx.pos).min(1 << 20);
    if n == 0 {
        return 0;
    }
    *buf = ctx.data.as_ptr().add(ctx.pos);
    ctx.pos += n;
    n as u32
}

unsafe extern "C" fn inf9_out(
    desc: *mut std::os::raw::c_void,
    buf: *mut u8,
    len: u32,
) -> std::os::raw::c_int {
    let ctx = &mut *(desc as *mut Inf9Ctx);
    ctx.out
        .extend_from_slice(std::slice::from_raw_parts(buf, len as usize));
    0
}

fn main() {
    let args = parse();
    if let Err(e) = validate_cell(args.section, args.codec) {
        eprintln!("confidence_grid: {e}");
        std::process::exit(3);
    }
    let mut args = args;
    if args.threads == 0 {
        // threads 0 = the shipped default (all available CPUs).
        args.threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
    }
    let data = std::fs::read(&args.input).unwrap_or_else(|e| panic!("read {}: {e}", args.input));
    let in_len = data.len();
    let cap = out_cap(args.section, in_len, args.out_hint);
    let mut out: Vec<u8> = vec![0u8; cap];

    // --emit: one-shot encode write-out (decode-fixture generation).
    if let Some(path) = args.emit.clone() {
        let n = run_once(&args, &data, &mut out);
        std::fs::write(path, &out[..n]).unwrap_or_else(|e| panic!("emit write: {e}"));
        eprintln!("emitted {n} bytes: {}", args.codec.name());
        return;
    }

    // Warmup + the `--check` correctness pass.
    let n0 = run_once(&args, &data, &mut out);
    if let Some(expect_path) = &args.check {
        let want = std::fs::read(expect_path).unwrap_or_else(|e| panic!("read {}: {e}", expect_path));
        assert_eq!(
            &want[..],
            &out[..n0],
            "decode mismatch for {} {}",
            args.section.name(),
            args.codec.name()
        );
        eprintln!("check OK: {} {} == {}", args.section.name(), args.codec.name(), expect_path);
    }

    // Measured iterations → TSV.
    for i in 1..=args.iters {
        let t0 = std::time::Instant::now();
        let n = run_once(&args, &data, &mut out);
        let dt = t0.elapsed();
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            args.section.name(),
            args.codec.name(),
            args.level,
            args.threads,
            args.input,
            i,
            dt.as_nanos(),
            in_len,
            n
        );
        let _ = std::io::stdout().flush();
    }
}
