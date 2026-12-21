//! Deflate64 decode wall probe — the instrument behind
//! `docs/board/deflate64-decode-wall-2026-12-05.md` (7zippy census v20 / F50:
//! `decompress_deflate64` ran 1.28-2.02x of `7zz` on 12 members).
//!
//! Usage: `d64_decode_wall REPS RAW1:ORIG1 [RAW2:ORIG2 ...]`
//!
//! `RAW` is a raw Deflate64 stream (the packed stream of a single-file
//! `7zz a -t7z -m0=deflate64 -mmt=1` archive), `ORIG` the uncompressed member.
//! Every rep decodes through BOTH public surfaces (`decompress_deflate64` and
//! `decompress_deflate64_to_writer` into `io::sink`), checks the Vec result is
//! byte-equal to ORIG, and prints the median wall (ms) of each surface.
use std::time::Instant;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let reps: usize = args[1].parse().expect("REPS");
    for spec in &args[2..] {
        let (raw, orig) = spec.split_once(':').expect("RAW:ORIG");
        let raw_b = std::fs::read(raw).unwrap();
        let orig_b = std::fs::read(orig).unwrap();
        let mut vec_ms = Vec::new();
        let mut wr_ms = Vec::new();
        for _ in 0..reps {
            let t = Instant::now();
            let out = gzippy::decompress_deflate64(&raw_b).expect("decode");
            vec_ms.push(t.elapsed().as_secs_f64() * 1e3);
            assert!(out == orig_b, "{raw}: decoded bytes differ from {orig}");
            drop(out);
            let t = Instant::now();
            let n = gzippy::decompress_deflate64_to_writer(&raw_b, &mut std::io::sink())
                .expect("decode");
            wr_ms.push(t.elapsed().as_secs_f64() * 1e3);
            assert_eq!(n as usize, orig_b.len());
        }
        println!(
            "{}\t{}\tvec_ms={:.2}\twriter_ms={:.2}",
            std::path::Path::new(raw)
                .file_name()
                .unwrap()
                .to_string_lossy(),
            orig_b.len(),
            median(&mut vec_ms),
            median(&mut wr_ms)
        );
    }
}
