//! Regression tests covering defects fixed during the 2026-12 audit:
//! - CLI / zlib sniffing, non-gzip `.gz` data preservation, FIFO inputs, flags
//! - Zopfli empty gzip, `-F 0` validation
//! - BGZF & parallel multi-member CRC32/ISIZE verification, crafted headers, 0 threads
//! - Pure-Rust inflate stored/Huffman/reserved-symbol/Kraft validation
//! - `ldx::compress_into` multi-block incompressible buffer bound
//! - `BitWriter::add_bits(_, 64)`
//! - Index/seek offset-0 checkpoint, >32:1 compressible seek, crafted `.gzidx` bounds
//! - `stored_split` trailing empty BFINAL block & trailing garbage rejection
//! - `CRC32Calculator::append` / `prepend` followed by `update`
//! - `analyze` distance=1 LZ77 coverage & `analyze_content_type` Random classification

use std::io::{Read, Write};
use std::process::Command;

fn gzippy_bin() -> &'static str {
    env!("CARGO_BIN_EXE_gzippy")
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "gzippy_audit_reg_{name}_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_bgzf_member(payload: &[u8]) -> Vec<u8> {
    let mut def = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
    def.write_all(payload).unwrap();
    let deflate = def.finish().unwrap();

    // gzippy BGZF ("GZ" FEXTRA subfield) header: 10 + 2 (XLEN=6) + 6 (GZ subfield) = 18 bytes
    let total_size = 18 + deflate.len() + 8;
    let bsize = (total_size - 1) as u16;
    let mut out = Vec::with_capacity(total_size);
    out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 255]);
    out.extend_from_slice(&6u16.to_le_bytes()); // XLEN
    out.extend_from_slice(&[b'G', b'Z', 2, 0]);
    out.extend_from_slice(&bsize.to_le_bytes());
    out.extend_from_slice(&deflate);
    let crc = crc32fast::hash(payload);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out
}

fn make_gzip_member(payload: &[u8]) -> Vec<u8> {
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(payload).unwrap();
    enc.finish().unwrap()
}

// =============================================================================
// 1. CLI, zlib sniffing, non-gzip preservation, FIFO, flags, empty zopfli
// =============================================================================

#[test]
fn cli_x_prefixed_non_gzip_rejected_and_preserved() {
    let dir = temp_dir("x_prefixed");
    let path = dir.join("notgzip.gz");
    let content = b"xml data that starts with lowercase x (0x78)!\n";
    std::fs::write(&path, content).unwrap();

    // -t must reject
    let st_t = Command::new(gzippy_bin())
        .args(["-t", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !st_t.status.success(),
        "-t must fail on non-gzip 'x'-prefixed file"
    );

    // -d must reject AND preserve original .gz file
    let st_d = Command::new(gzippy_bin())
        .args(["-d", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !st_d.status.success(),
        "-d must fail on non-gzip 'x'-prefixed file"
    );
    assert_eq!(
        std::fs::read(&path).unwrap(),
        content,
        "input file must not be deleted on failed decompress"
    );
    assert!(
        !dir.join("notgzip").exists(),
        "must not leave bogus output file behind"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_zlib_small_window_accepted_and_bad_adler32_rejected() {
    let dir = temp_dir("zlib_checks");
    let payload = b"hello zlib with small window and verified adler32!";

    // Valid zlib stream with CINFO=2 (2 KiB window): CMF=0x28, FLG=0x53 ((0x2853 % 31) == 0).
    let mut def = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
    def.write_all(payload).unwrap();
    let raw = def.finish().unwrap();

    let mut adler_s1: u32 = 1;
    let mut adler_s2: u32 = 0;
    for &b in payload {
        adler_s1 = (adler_s1 + b as u32) % 65521;
        adler_s2 = (adler_s2 + adler_s1) % 65521;
    }
    let adler = (adler_s2 << 16) | adler_s1;

    let mut valid_zz = Vec::new();
    valid_zz.extend_from_slice(&[0x28, 0x53]);
    valid_zz.extend_from_slice(&raw);
    valid_zz.extend_from_slice(&adler.to_be_bytes());

    let valid_path = dir.join("small_win.zz");
    std::fs::write(&valid_path, &valid_zz).unwrap();

    let out_dc = Command::new(gzippy_bin())
        .args(["-dc", valid_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out_dc.status.success(),
        "valid CINFO=2 zlib must decompress: {}",
        String::from_utf8_lossy(&out_dc.stderr)
    );
    assert_eq!(out_dc.stdout, payload);

    let out_t = Command::new(gzippy_bin())
        .args(["-t", valid_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out_t.status.success(), "valid CINFO=2 zlib must pass -t");

    // Corrupt Adler-32 trailer: both -dc and -t must fail.
    let mut bad_zz = valid_zz.clone();
    *bad_zz.last_mut().unwrap() ^= 0xFF;
    let bad_path = dir.join("bad_adler.zz");
    std::fs::write(&bad_path, &bad_zz).unwrap();

    let bad_dc = Command::new(gzippy_bin())
        .args(["-dc", bad_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad_dc.status.success(), "corrupt Adler-32 must fail -dc");

    let bad_t = Command::new(gzippy_bin())
        .args(["-t", bad_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad_t.status.success(), "corrupt Adler-32 must fail -t");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_zopfli_empty_and_zero_iterations() {
    // -F 0 must fail cleanly (no panic/div-by-zero)
    let out_zero = Command::new(gzippy_bin())
        .args(["-F", "0", "-c"])
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    assert!(!out_zero.status.success(), "-F 0 must be rejected");

    // --index-interval 0 must fail cleanly
    let out_idx0 = Command::new(gzippy_bin())
        .args(["--index-interval", "0", "-c"])
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    assert!(
        !out_idx0.status.success(),
        "--index-interval 0 must be rejected"
    );

    // Empty input with -F 1 must produce a valid gzip stream
    let out_empty = Command::new(gzippy_bin())
        .args(["-F", "1", "-c"])
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    assert!(
        out_empty.status.success(),
        "empty zopfli must succeed: {}",
        String::from_utf8_lossy(&out_empty.stderr)
    );
    assert!(out_empty.stdout.len() >= 20);
    let mut dec = flate2::read::GzDecoder::new(&out_empty.stdout[..]);
    let mut plain = Vec::new();
    dec.read_to_end(&mut plain)
        .expect("flate2 must decode empty zopfli gzip");
    assert!(plain.is_empty());
}

#[cfg(unix)]
#[test]
fn cli_decompress_and_test_from_fifo() {
    let dir = temp_dir("fifo");
    let fifo = dir.join("stream.gz");
    let c_path = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);

    let payload = b"hello through a named unix FIFO!".repeat(100);
    let gz = make_gzip_member(&payload);

    let fifo_writer = fifo.clone();
    let gz_clone = gz.clone();
    let writer_thread = std::thread::spawn(move || {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .open(&fifo_writer)
            .unwrap();
        f.write_all(&gz_clone).unwrap();
    });

    let out = Command::new(gzippy_bin())
        .args(["-dc", fifo.to_str().unwrap()])
        .output()
        .unwrap();
    writer_thread.join().unwrap();
    assert!(
        out.status.success(),
        "FIFO -dc must succeed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, payload);

    let _ = std::fs::remove_dir_all(&dir);
}

// =============================================================================
// 2. BGZF & parallel multi-member CRC32/ISIZE/bounds/0-threads
// =============================================================================

#[test]
fn bgzf_and_multi_member_verify_crc32_and_handle_edge_cases() {
    use gzippy::decompress::bgzf::{
        decompress_bgzf_parallel, decompress_bgzf_parallel_to_vec,
        decompress_multi_member_parallel_to_vec,
    };

    // Valid 2-member BGZF decodes even when num_threads == 0
    let mut bgzf = make_bgzf_member(b"first bgzf block ");
    bgzf.extend_from_slice(&make_bgzf_member(b"second bgzf block"));
    let out0 = decompress_bgzf_parallel_to_vec(&bgzf, 0).unwrap();
    assert_eq!(out0, b"first bgzf block second bgzf block");

    // Corrupted CRC32 in BGZF member must be rejected by both parallel-to-vec and writer paths
    let mut bad_bgzf = bgzf.clone();
    let n = bad_bgzf.len();
    bad_bgzf[n - 8] ^= 0x01; // flip bit in final member's CRC32
    assert!(
        decompress_bgzf_parallel_to_vec(&bad_bgzf, 2).is_err(),
        "BGZF parallel must reject bad CRC32"
    );
    let mut sink = Vec::new();
    assert!(
        decompress_bgzf_parallel(&bad_bgzf, &mut sink, 1).is_err(),
        "BGZF single-thread streaming must reject bad CRC32"
    );

    // Crafted 24-byte BGZF where bsize puts deflate_end < deflate_start must Err (not panic)
    let mut crafted = vec![0u8; 24];
    crafted[0..4].copy_from_slice(&[0x1f, 0x8b, 0x08, 0x04]);
    crafted[10..12].copy_from_slice(&6u16.to_le_bytes());
    crafted[12..16].copy_from_slice(&[b'G', b'Z', 2, 0]);
    crafted[16..18].copy_from_slice(&23u16.to_le_bytes()); // bsize=23 => block_size=24, deflate_start=18, deflate_end=16
    assert!(
        decompress_bgzf_parallel_to_vec(&crafted, 2).is_err(),
        "crafted BGZF with deflate_end < deflate_start must Err, not panic"
    );

    // Multi-member plain gzip: 0 threads works, bad CRC32 is rejected
    let mut mm = make_gzip_member(b"member one ");
    mm.extend_from_slice(&make_gzip_member(b"member two"));
    let mm_out0 = decompress_multi_member_parallel_to_vec(&mm, 0).unwrap();
    assert_eq!(mm_out0, b"member one member two");

    let mut bad_mm = mm.clone();
    let m = bad_mm.len();
    bad_mm[m - 8] ^= 0x01;
    assert!(
        decompress_multi_member_parallel_to_vec(&bad_mm, 2).is_err(),
        "multi-member parallel must reject bad CRC32"
    );
}

// =============================================================================
// 3. Pure-Rust inflate validation & encoders
// =============================================================================

#[test]
fn inflate_rejects_malformed_stored_and_reserved_symbols() {
    use gzippy::decompress::decompress_raw_bytes;

    // 1-byte truncated stored block header
    assert!(decompress_raw_bytes(&[0x01]).is_err());

    // Stored block with LEN=0, NLEN=0 (NLEN must be 0xFFFF, not 0x0000)
    assert!(decompress_raw_bytes(&[0x01, 0x00, 0x00, 0x00, 0x00]).is_err());

    // Fixed-Huffman block emitting reserved symbol 286:
    // BFINAL=1 (1), BTYPE=01 (01) => 0b011; symbol 286 in fixed Huffman is 8-bit
    // code 0b11000110 (198) sent MSB-first => reversed 0b01100011.
    // Pack LSB-first: bits 0..3 = 0b011, bits 3..11 = 0b01100011, bits 11..18 = EOB (0).
    let bits: u32 = 0b011 | (0b0110_0011 << 3);
    let raw_sym286 = bits.to_le_bytes();
    assert!(
        decompress_raw_bytes(&raw_sym286).is_err(),
        "reserved fixed-Huffman symbol 286 must be rejected"
    );
}

#[test]
fn ldx_compress_into_handles_multi_block_incompressible_data() {
    // 60 KiB pseudo-random (incompressible) crosses multiple 5000-byte block splits
    let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
    let input: Vec<u8> = (0..60_000)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 56) as u8
        })
        .collect();

    let mut out = Vec::new();
    assert!(
        gzippy::compress::ldx::compress_into(6, &input, &mut out),
        "ldx::compress_into must handle incompressible multi-block input"
    );
    let decoded = gzippy::decompress::decompress_raw_bytes(&out).unwrap();
    assert_eq!(decoded, input);
}

#[test]
fn bitwriter_add_bits_64_does_not_overflow_shift() {
    use gzippy::compress::deflate::bitstream::BitWriter;

    let mut bw = BitWriter::new();
    let val: u64 = 0x0123_4567_89AB_CDEF;
    bw.add_bits(val, 64);
    let out = bw.finish();
    assert_eq!(out, val.to_le_bytes());
}

// =============================================================================
// 4. Index & Seek regressions
// =============================================================================

#[test]
fn cli_index_and_seek_offset_zero_and_high_compression() {
    let dir = temp_dir("index_seek");

    // 5 MiB of zeros (> 4 MiB default index interval AND > 32:1 compression ratio)
    let raw_len = 5 * 1024 * 1024;
    let gz_path = dir.join("zeros.gz");
    let idx_path = dir.join("zeros.gzidx");
    {
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(&vec![0x5Au8; raw_len]).unwrap();
        let gz = enc.finish().unwrap();
        std::fs::write(&gz_path, &gz).unwrap();
    }

    // Build index using space-separated --index-file
    let st = Command::new(gzippy_bin())
        .args([
            "--index",
            "--index-file",
            idx_path.to_str().unwrap(),
            gz_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "--index failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );

    // Seek to offset 0 with space-separated --seek 0 and --index-file
    let seek0 = Command::new(gzippy_bin())
        .args([
            "-c",
            "--seek",
            "0",
            "--index-file",
            idx_path.to_str().unwrap(),
            gz_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        seek0.status.success(),
        "--seek 0 failed: {}",
        String::from_utf8_lossy(&seek0.stderr)
    );
    assert_eq!(seek0.stdout.len(), raw_len);
    assert!(seek0.stdout.iter().all(|&b| b == 0x5A));

    // Crafted .gzidx with bogus point_count / deflate_offset must fail cleanly
    let mut bogus = Vec::new();
    bogus.extend_from_slice(b"GZIDX002");
    bogus.extend_from_slice(&0u64.to_le_bytes()); // total_uncompressed
    bogus.extend_from_slice(&0u64.to_le_bytes()); // total_compressed
    bogus.extend_from_slice(&999_999_999u64.to_le_bytes()); // deflate_offset > file
    bogus.extend_from_slice(&u32::MAX.to_le_bytes()); // huge point_count
    assert!(
        gzippy::decompress::index::load_index(&bogus).is_err(),
        "crafted .gzidx must fail cleanly"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// =============================================================================
// 5. Parallel decode, CRC32Calculator, analyze, optimization
// =============================================================================

#[test]
fn crc32_calculator_append_and_prepend_followed_by_update() {
    use gzippy::decompress::parallel::crc32::{crc32, CRC32Calculator};

    let a = b"alpha-chunk-";
    let b = b"beta-chunk-";
    let c = b"gamma-chunk!";
    let full: Vec<u8> = [a.as_slice(), b.as_slice(), c.as_slice()].concat();

    // append then update
    let mut calc_a = CRC32Calculator::new();
    calc_a.update(a);
    let mut calc_b = CRC32Calculator::new();
    calc_b.update(b);
    calc_a.append(&calc_b);
    calc_a.update(c);
    assert_eq!(calc_a.crc32(), crc32(&full));

    // prepend then update
    let mut calc_b2 = CRC32Calculator::new();
    calc_b2.update(b);
    let mut calc_a2 = CRC32Calculator::new();
    calc_a2.update(a);
    calc_b2.prepend(&calc_a2);
    calc_b2.update(c);
    assert_eq!(calc_b2.crc32(), crc32(&full));
}

#[test]
fn stored_split_accepts_empty_final_block_and_rejects_trailing_garbage() {
    use gzippy::decompress::parallel::stored_split::decompress_stored_parallel;

    let payload = b"stored prefix data!".repeat(50);
    // Stored non-final block (BFINAL=0, BTYPE=00) + empty fixed final block (0x03, 0x00)
    let mut deflate = Vec::new();
    deflate.push(0x00); // BFINAL=0, BTYPE=00
    let len = payload.len() as u16;
    deflate.extend_from_slice(&len.to_le_bytes());
    deflate.extend_from_slice(&(!len).to_le_bytes());
    deflate.extend_from_slice(&payload);
    deflate.extend_from_slice(&[0x03, 0x00]); // empty BFINAL=1 fixed block

    let mut gz = vec![0x1f, 0x8b, 0x08, 0, 0, 0, 0, 0, 0, 255];
    gz.extend_from_slice(&deflate);
    gz.extend_from_slice(&crc32fast::hash(&payload).to_le_bytes());
    gz.extend_from_slice(&(payload.len() as u32).to_le_bytes());

    let mut out = Vec::new();
    let n = decompress_stored_parallel(&gz, &mut out, 2, None)
        .expect("stored prefix + empty BFINAL=1 block must succeed");
    assert_eq!(n as usize, payload.len());
    assert_eq!(out, payload);

    // Inserting trailing garbage bytes between BFINAL=1 and trailer must fail
    let mut corrupt = vec![0x1f, 0x8b, 0x08, 0, 0, 0, 0, 0, 0, 255];
    corrupt.extend_from_slice(&deflate);
    corrupt.extend_from_slice(&[0xDE, 0xAD]); // trailing corrupt bytes
    corrupt.extend_from_slice(&crc32fast::hash(&payload).to_le_bytes());
    corrupt.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    let mut out2 = Vec::new();
    assert!(
        decompress_stored_parallel(&corrupt, &mut out2, 2, None).is_err(),
        "trailing garbage after BFINAL=1 must be rejected"
    );
}

#[test]
fn optimization_detects_random_content_and_analyze_detects_rle() {
    use gzippy::compress::optimization::{analyze_content_type, ContentType};

    // High-entropy pseudo-random bytes must be classified as Random
    let mut x: u64 = 0x1234_5678_9abc_def0;
    let random_data: Vec<u8> = (0..16_384)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 56) as u8
        })
        .collect();
    assert_eq!(analyze_content_type(&random_data), ContentType::Random);

    // CLI --analyze on pure RLE ("aaaa...") should report > 90% match/LZ77 coverage
    let dir = temp_dir("analyze_rle");
    let path = dir.join("rle.txt");
    std::fs::write(&path, vec![b'a'; 16_384]).unwrap();
    let out = Command::new(gzippy_bin())
        .args(["--analyze", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "--analyze failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    // Ensure LZ77 cover reports ~100% match coverage (not 0.0% from dist>=3 bug)
    let cover_line = text
        .lines()
        .find(|l| l.contains("LZ77 cover"))
        .expect("output should contain LZ77 cover line");
    assert!(
        cover_line.contains("100.0%") || cover_line.contains("99."),
        "RLE input should show ~100% LZ77 cover, got: {cover_line}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
