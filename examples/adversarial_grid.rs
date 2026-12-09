//! adversarial_grid — adversarial competitor grid harness (bench-only).
//!
//! Port of the 2026-12-09 adversarial audit's /tmp-recon harness into the
//! tree (study/adversarial-nonlzf.md receipt). Same timing protocol as
//! examples/confidence_grid.rs: 1 warmup + `--iters` measured rows, output
//! buffer allocated once per invocation and reused, one fresh competitor
//! state per iteration; 9-column TSV rows pair with the same analyzers.
//!
//! Arms (--codec): zlibrs (zlib-rs 0.6.9), mzoxide (miniz_oxide 0.9.x via a
//! DEFAULT-features flate2 1.1.11 = the rust_backend), libdeflate127
//! (libdeflater 1.27 = libdeflate 1.27), libdeflate125 (1.25 same-window
//! arm), bzip2rs (bzip2-rs 0.1.2, dec-bzip2 only).
//!
//! Sections: dec-gzip dec-deflate dec-zlib dec-bzip2 enc-gzip enc-deflate enc-zlib
//!
//! Build: cargo build --release --features advanchors,ffi-anchor
//!            --example adversarial_grid
//! The MULTITHREAD and CLI arms (rapidgzip vendored 0.16.0 + upstream
//! 0.16.2, pigz 2.8+vendor-zopfli, GNU gzip, zopfli, gzippy CLI itself) are
//! subprocess walls timed by scripts/audit/adversarial-grid.sh with the
//! fleet flock; their binary paths come from env so the script is
//! self-contained on any fleet box:
//!   ADV_GZIPPY_BIN (default target/release/gzippy)
//!   ADV_RAPIDGZIP_VEND_BIN / ADV_RAPIDGZIP_UP_BIN / ADV_PIGZ_BIN /
//!   ADV_GZIP_BIN / ADV_ZOPFLI_BIN / ADV_BZIPPY2_BZDECODE_BIN

use std::io::Read as _;
use std::io::Write as _;

use libdeflater27 as ld127;

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Section {
    DecGzip,
    DecDeflate,
    DecZlib,
    DecBzip2,
    EncGzip,
    EncDeflate,
    EncZlib,
}

impl Section {
    fn name(self) -> &'static str {
        match self {
            Section::DecGzip => "dec-gzip",
            Section::DecDeflate => "dec-deflate",
            Section::DecZlib => "dec-zlib",
            Section::DecBzip2 => "dec-bzip2",
            Section::EncGzip => "enc-gzip",
            Section::EncDeflate => "enc-deflate",
            Section::EncZlib => "enc-zlib",
        }
    }
    fn decode(self) -> bool {
        matches!(
            self,
            Section::DecGzip | Section::DecDeflate | Section::DecZlib | Section::DecBzip2
        )
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Codec {
    Zlibrs,
    Mzoxide,
    Libdeflate127,
    Bzip2rs,
}

impl Codec {
    fn name(self) -> &'static str {
        match self {
            Codec::Zlibrs => "zlibrs",
            Codec::Mzoxide => "mzoxide",
            Codec::Libdeflate127 => "libdeflate127",
            Codec::Bzip2rs => "bzip2rs",
        }
    }
}

struct Args {
    section: Section,
    codec: Codec,
    input: String,
    level: u32,
    iters: usize,
    out_hint: usize,
    check: Option<String>,
    emit: Option<String>,
}

fn usage() -> ! {
    eprintln!(
        "usage: advgrid <SECTION> <CODEC> --input F [--level N] [--iters N] [--out N] [--check F]"
    );
    std::process::exit(2)
}

fn parse() -> Args {
    let mut it = std::env::args().skip(1);
    let parse_section = |s: &str| match s {
        "dec-gzip" => Section::DecGzip,
        "dec-deflate" => Section::DecDeflate,
        "dec-zlib" => Section::DecZlib,
        "dec-bzip2" => Section::DecBzip2,
        "enc-gzip" => Section::EncGzip,
        "enc-deflate" => Section::EncDeflate,
        "enc-zlib" => Section::EncZlib,
        _ => usage(),
    };
    let parse_codec = |s: &str| match s {
        "zlibrs" => Codec::Zlibrs,
        "mzoxide" => Codec::Mzoxide,
        "libdeflate127" => Codec::Libdeflate127,
        "bzip2rs" => Codec::Bzip2rs,
        _ => usage(),
    };
    let mut args = Args {
        section: parse_section(&it.next().unwrap_or_else(|| usage())),
        codec: parse_codec(&it.next().unwrap_or_else(|| usage())),
        input: String::new(),
        level: 6,
        iters: 5,
        out_hint: 0,
        check: None,
        emit: None,
    };
    while let Some(a) = it.next() {
        match a.as_str() {
            "--input" => args.input = it.next().unwrap_or_else(|| usage()),
            "--level" => args.level = it.next().unwrap_or_else(|| usage()).parse().unwrap(),
            "--iters" => args.iters = it.next().unwrap_or_else(|| usage()).parse().unwrap(),
            "--out" => args.out_hint = it.next().unwrap_or_else(|| usage()).parse().unwrap(),
            "--check" => args.check = Some(it.next().unwrap_or_else(|| usage())),
            "--emit" => args.emit = Some(it.next().unwrap_or_else(|| usage())),
            _ => usage(),
        }
    }
    args
}

/// Strip a gzip header (RFC 1952): identical parse the audited harness
/// (examples/confidence_grid.rs:miniz arm) performs for the C-miniz arm.
fn gzip_header_len(data: &[u8]) -> usize {
    assert!(data.len() >= 20 && data[0] == 0x1f && data[1] == 0x8b && data[2] == 8);
    let flg = data[3];
    let mut p = 10usize;
    if flg & 0x04 != 0 {
        let xlen = u16::from_le_bytes([data[p], data[p + 1]]) as usize;
        p += 2 + xlen;
    }
    if flg & 0x08 != 0 {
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

fn zlibrs_wbits(section: Section) -> i32 {
    match section {
        Section::DecGzip | Section::EncGzip => 15 + 16,
        Section::DecZlib | Section::EncZlib => 15,
        Section::DecDeflate | Section::EncDeflate => -15,
        Section::DecBzip2 => unreachable!(),
    }
}

fn validate_cell(section: Section, codec: Codec) -> Result<(), String> {
    let ok = match (section, codec) {
        (Section::DecBzip2, Codec::Bzip2rs) => true,
        (Section::DecBzip2, _) => false,
        (_, Codec::Bzip2rs) => false,
        _ => true,
    };
    if ok {
        Ok(())
    } else {
        Err(format!("N/A cell {section:?} {codec:?}"))
    }
}

/// One measured step. Fresh competitor state per call; `out` is the shared,
/// pre-sized buffer (concatenate with the audited harness protocol).
fn run_once(args: &Args, data: &[u8], out: &mut Vec<u8>) -> usize {
    let level = args.level as i32;
    match (args.section, args.codec) {
        // ═══ zlib-rs 0.6.9 (the Rust zlib rewrite, slice one-shots) ════════
        (Section::DecGzip | Section::DecDeflate | Section::DecZlib, Codec::Zlibrs) => {
            let cfg = zlib_rs::InflateConfig {
                window_bits: zlibrs_wbits(args.section),
            };
            let (written, rc) = zlib_rs::decompress_slice(out, data, cfg);
            assert!(rc == zlib_rs::ReturnCode::Ok, "zlibrs inflate rc={rc:?}");
            written.len()
        }
        (Section::EncGzip | Section::EncDeflate | Section::EncZlib, Codec::Zlibrs) => {
            let mut cfg = zlib_rs::DeflateConfig::new(level);
            cfg.window_bits = zlibrs_wbits(args.section);
            let (compressed, rc) = zlib_rs::compress_slice(out, data, cfg);
            assert!(rc == zlib_rs::ReturnCode::Ok, "zlibrs deflate rc={rc:?}");
            // compress_slice returns the written prefix; return its length.
            compressed.len()
        }

        // ═══ miniz_oxide 0.9.1 (the audit's flate2-default engine, driven
        // directly: flate2's gz container differs only in the 10-byte header
        // loop + CRC read, which the audited miniz-C arm never touched) ═══
        (Section::DecGzip, Codec::Mzoxide) => {
            let p = gzip_header_len(data);
            let v = miniz_oxide::inflate::decompress_to_vec_with_limit(
                &data[p..data.len() - 8],
                out.len(),
            )
            .expect("mzoxide gzip decode");
            out[..v.len()].copy_from_slice(&v);
            std::hint::black_box(&out[..v.len()]);
            v.len()
        }
        (Section::DecDeflate, Codec::Mzoxide) => {
            let v = miniz_oxide::inflate::decompress_to_vec_with_limit(data, out.len())
                .expect("mzoxide raw decode");
            out[..v.len()].copy_from_slice(&v);
            v.len()
        }
        (Section::DecZlib, Codec::Mzoxide) => {
            let v = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(data, out.len())
                .expect("mzoxide zlib decode");
            out[..v.len()].copy_from_slice(&v);
            v.len()
        }
        (Section::EncGzip, Codec::Mzoxide) => {
            let tdefl = miniz_oxide::deflate::compress_to_vec(data, level.min(9) as u8);
            let hdr: [u8; 10] = [0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff];
            out[0..10].copy_from_slice(&hdr);
            out[10..10 + tdefl.len()].copy_from_slice(&tdefl);
            let crc = crc32fast::hash(data) as u32;
            out[10 + tdefl.len()..10 + tdefl.len() + 4].copy_from_slice(&crc.to_le_bytes());
            out[10 + tdefl.len() + 4..14 + tdefl.len() + 4]
                .copy_from_slice(&(data.len() as u32).to_le_bytes());
            10 + tdefl.len() + 8
        }
        (Section::EncDeflate, Codec::Mzoxide) => {
            let v = miniz_oxide::deflate::compress_to_vec(data, level.min(9) as u8);
            out[..v.len()].copy_from_slice(&v);
            v.len()
        }
        (Section::EncZlib, Codec::Mzoxide) => {
            let v = miniz_oxide::deflate::compress_to_vec_zlib(data, level.min(9) as u8);
            out[..v.len()].copy_from_slice(&v);
            v.len()
        }

        // ═══ libdeflater 1.27.0 / 1.25.2 (libdeflate 1.27 / 1.25 static) ═══
        (Section::DecGzip, Codec::Libdeflate127) => {
            let mut d = ld127::Decompressor::new();
            d.gzip_decompress(data, out)
                .expect("libdeflate 1.27 gzip decode")
        }
        (Section::DecDeflate, Codec::Libdeflate127) => {
            let mut d = ld127::Decompressor::new();
            d.deflate_decompress(data, out)
                .expect("libdeflate 1.27 raw decode")
        }
        (Section::DecZlib, Codec::Libdeflate127) => {
            let mut d = ld127::Decompressor::new();
            d.zlib_decompress(data, out)
                .expect("libdeflate 1.27 zlib decode")
        }
        (Section::EncGzip, Codec::Libdeflate127) => {
            let lvl = ld127::CompressionLvl::new(level.min(12)).unwrap();
            let mut c = ld127::Compressor::new(lvl);
            c.gzip_compress(data, out).unwrap()
        }
        (Section::EncDeflate, Codec::Libdeflate127) => {
            let lvl = ld127::CompressionLvl::new(level.min(12)).unwrap();
            let mut c = ld127::Compressor::new(lvl);
            c.deflate_compress(data, out).unwrap()
        }
        (Section::EncZlib, Codec::Libdeflate127) => {
            let lvl = ld127::CompressionLvl::new(level.min(12)).unwrap();
            let mut c = ld127::Compressor::new(lvl);
            c.zlib_compress(data, out).unwrap()
        }

        // ═══ bzip2-rs 0.1.2 (pure-Rust decoder; dec-bzip2 only) ════════════
        (Section::DecBzip2, Codec::Bzip2rs) => {
            out.clear();
            let mut r = bzip2_rs::DecoderReader::new(std::io::Cursor::new(data));
            r.read_to_end(out).unwrap()
        }

        _ => panic!("invalid cell"),
    }
}

fn out_cap(section: Section, in_len: usize, out_hint: usize) -> usize {
    if section.decode() {
        if out_hint > 0 {
            out_hint
        } else {
            in_len.saturating_mul(16).saturating_add(1 << 16)
        }
    } else {
        in_len.saturating_mul(2).saturating_add(1 << 20)
    }
}

fn main() {
    let mut args = parse();
    if let Err(e) = validate_cell(args.section, args.codec) {
        eprintln!("advgrid: {e}");
        std::process::exit(3);
    }
    let data = std::fs::read(&args.input).unwrap_or_else(|e| panic!("read {}: {e}", args.input));
    let in_len = data.len();
    let mut out: Vec<u8> = vec![0u8; out_cap(args.section, in_len, args.out_hint)];

    // --emit: one-shot encode write-out (fixture generation).
    if let Some(path) = &args.emit {
        let n = run_once(&args, &data, &mut out);
        std::fs::write(path, &out[..n]).unwrap_or_else(|e| panic!("emit write: {e}"));
        eprintln!("emitted {n} bytes");
        return;
    }

    // Warmup + --check correctness pass.
    let n0 = run_once(&args, &data, &mut out);
    if let Some(expect) = &args.check {
        // Decode rows: expect depref = the RAW file (we pass its path).
        let want = std::fs::read(expect).unwrap_or_else(|e| panic!("read {expect}: {e}"));
        assert_eq!(
            &want[..],
            &out[..n0],
            "advgrid decode mismatch {} {:?}",
            args.section.name(),
            args.codec.name()
        );
        eprintln!(
            "check OK: {} {} == {}",
            args.section.name(),
            args.codec.name(),
            expect
        );
    }

    for i in 1..=args.iters {
        let t0 = std::time::Instant::now();
        let n = run_once(&args, &data, &mut out);
        let dt = t0.elapsed();
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            args.section.name(),
            args.codec.name(),
            args.level,
            1,
            args.input,
            i,
            dt.as_nanos(),
            in_len,
            n
        );
        let _ = std::io::stdout().flush();
    }
}
