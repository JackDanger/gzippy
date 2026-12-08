//! Interleaved paired-ratio table for the per-section FFI anchor grid.
//!
//! For every (section, class, size) cell: R rounds × 5 seeds; within each
//! (round, seed) both arms run back-to-back in alternating order (ABBA across
//! rounds), and the PAIRED ratio ours/anchor is recorded. Reports the median
//! paired ratio, its min..max, and the median absolute throughput per arm.
//! This is the falsifier-grade table (interleaved, medians); the criterion grid
//! (`benches/ffi_anchor.rs`) is the raw per-arm record.
//!
//!     cargo run --release --features ffi-anchor --example ffi_anchor_ratio -- \
//!         [--sizes 1,4,16] [--rounds 5] [--sections hc_walk_d6,emit,...]
use gzippy::compress::ldx::anchor::*;
use std::hint::black_box;
use std::time::Instant;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn time<F: FnMut() -> u64>(mut f: F) -> (f64, u64) {
    let t = Instant::now();
    let r = black_box(f());
    (t.elapsed().as_secs_f64(), r)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .map(|i| args[i + 1].clone())
    };
    let sizes: Vec<usize> = get("--sizes")
        .unwrap_or("1,4,16".into())
        .split(',')
        .map(|s| s.parse::<usize>().unwrap() << 20)
        .collect();
    let rounds: usize = get("--rounds").map(|s| s.parse().unwrap()).unwrap_or(5);
    let all = "hc_walk_d6,hc_walk_d35,hc_walk_d600,hc_fill,ht_walk,emit,crc32,adler32";
    let sections: Vec<String> = get("--sections")
        .unwrap_or(all.into())
        .split(',')
        .map(String::from)
        .collect();
    let ce = CEmitter::new();

    // `--size-table [MiB]`: deterministic L0-L9 size table, gzippy's shipped
    // T1 gzip path vs libdeflate's gzip at the same level, every class and
    // seed; every gzippy output is round-tripped (sha-equal) through gzippy's
    // decoder, libdeflate's and zlib-ng's (flate2) before its size counts.
    if let Some(i) = args.iter().position(|a| a == "--size-table") {
        let size: usize = args.get(i + 1).and_then(|x| x.parse().ok()).unwrap_or(4) << 20;
        println!("level\tclass\tours_B\tlibdeflate_B\tdelta_pct");
        let mut d = libdeflater::Decompressor::new();
        for level in 0..=9u32 {
            let (mut tot_o, mut tot_l) = (0usize, 0usize);
            for class in Class::ALL {
                let (mut o_sum, mut l_sum) = (0usize, 0usize);
                for seed in 0..5 {
                    let b = gen(class, size, seed);
                    let ours = gzippy::compress::deflate::encode_gzip_bytes_to_vec(&b, level);
                    assert_eq!(
                        gzippy::decompress(&ours).unwrap(),
                        b,
                        "gzippy decode L{level}"
                    );
                    let mut v = vec![0u8; b.len()];
                    let n = d.gzip_decompress(&ours, &mut v).expect("libdeflate decode");
                    assert_eq!(&v[..n], &b[..], "libdeflate decode L{level}");
                    let mut z = Vec::new();
                    std::io::Read::read_to_end(
                        &mut flate2::read::MultiGzDecoder::new(&ours[..]),
                        &mut z,
                    )
                    .unwrap();
                    assert_eq!(z, b, "zlib-ng decode L{level}");
                    let mut lc = libdeflater::Compressor::new(
                        libdeflater::CompressionLvl::new(level as i32).unwrap(),
                    );
                    let mut lo = vec![0u8; lc.gzip_compress_bound(b.len())];
                    let ln = lc.gzip_compress(&b, &mut lo).unwrap();
                    o_sum += ours.len();
                    l_sum += ln;
                }
                println!(
                    "{level}\t{}\t{o_sum}\t{l_sum}\t{:+.3}",
                    class.name(),
                    (o_sum as f64 / l_sum as f64 - 1.0) * 100.0
                );
                tot_o += o_sum;
                tot_l += l_sum;
            }
            println!(
                "{level}\tALL\t{tot_o}\t{tot_l}\t{:+.3}",
                (tot_o as f64 / tot_l as f64 - 1.0) * 100.0
            );
        }
        return;
    }

    // `--solo <section> <ours|anchor> <class> <MiB> <iters>`: run ONE arm in a
    // loop (for `perf stat` / `perf record` on one side; no ratio printed).
    if let Some(i) = args.iter().position(|a| a == "--solo") {
        let (sec, arm, cls) = (&args[i + 1], &args[i + 2], &args[i + 3]);
        let size: usize = args[i + 4].parse::<usize>().unwrap() << 20;
        let iters: usize = args[i + 5].parse().unwrap();
        let class = *Class::ALL.iter().find(|c| c.name() == cls).unwrap();
        let b = gen(class, size, 0);
        let plan = EmitPlan::build(&b);
        let mut out = vec![0u8; emit_cap(size)];
        let ours = arm == "ours";
        let mut acc = 0u64;
        for _ in 0..iters {
            acc = acc.wrapping_add(match (sec.as_str(), ours) {
                ("hc_walk_d6", true) => hc_walk_rust(&b, 6, 10),
                ("hc_walk_d6", false) => hc_walk_c(&b, 6, 10),
                ("hc_walk_d600", true) => hc_walk_rust(&b, 600, 258),
                ("hc_walk_d600", false) => hc_walk_c(&b, 600, 258),
                ("ht_walk", true) => ht_walk_rust(&b, 32),
                ("ht_walk", false) => ht_walk_c(&b, 32),
                ("emit", true) => emit_rust(&plan, &b, &mut out) as u64,
                ("emit", false) => emit_c(&ce, &plan, &b, &mut out) as u64,
                ("adler32", true) => adler32_rust(&b) as u64,
                ("adler32", false) => adler32_libdeflate(&b) as u64,
                _ => panic!("solo: unknown section/arm"),
            });
        }
        println!("{acc}");
        return;
    }

    println!(
        "section\tclass\tsize\tanchor\tours_MBps\tanchor_MBps\tratio_med\tratio_min\tratio_max\tn"
    );
    for &size in &sizes {
        for class in Class::ALL {
            let bufs: Vec<Vec<u8>> = (0..5).map(|s| gen(class, size, s)).collect();
            let need_plan = sections.iter().any(|s| s == "emit");
            let plans: Vec<EmitPlan> = if need_plan {
                bufs.iter().map(|b| EmitPlan::build(b)).collect()
            } else {
                vec![]
            };
            let mut out_a = vec![0u8; emit_cap(size)];
            let mut out_b = vec![0u8; emit_cap(size)];
            for section in &sections {
                // (anchor name, ours, anchor) — each closure returns a checksum
                // that must match between arms on every call.
                let mut pairs: Vec<(
                    &str,
                    Box<dyn FnMut(usize) -> u64 + '_>,
                    Box<dyn FnMut(usize) -> u64 + '_>,
                )> = Vec::new();
                let b = &bufs;
                match section.as_str() {
                    s if s.starts_with("hc_walk_d") => {
                        let (d, n) = match s {
                            "hc_walk_d6" => (6, 10),
                            "hc_walk_d35" => (35, 65),
                            _ => (600, 258),
                        };
                        pairs.push((
                            "libdeflate",
                            Box::new(move |i| hc_walk_rust(&b[i], d, n)),
                            Box::new(move |i| hc_walk_c(&b[i], d, n)),
                        ));
                    }
                    "hc_fill" => pairs.push((
                        "libdeflate",
                        Box::new(move |i| hc_fill_rust(&b[i])),
                        Box::new(move |i| hc_fill_c(&b[i])),
                    )),
                    "ht_walk" => pairs.push((
                        "libdeflate",
                        Box::new(move |i| ht_walk_rust(&b[i], 32)),
                        Box::new(move |i| ht_walk_c(&b[i], 32)),
                    )),
                    "emit" => {
                        let (p, oa, ob, cer) = (&plans, &mut out_a, &mut out_b, &ce);
                        pairs.push((
                            "libdeflate",
                            Box::new(move |i| emit_rust(&p[i], &b[i], oa) as u64),
                            Box::new(move |i| emit_c(cer, &p[i], &b[i], ob) as u64),
                        ));
                    }
                    w if w.starts_with("whole_l") => {
                        // Whole raw-DEFLATE encode at a level: gzippy's ldx entry vs
                        // libdeflate's public API. Outputs differ where the level
                        // maps differ (L3/L5-L8), so the checksum is the input
                        // length, not the stream; this row is context, not a gate.
                        let level: u32 = w[7..].parse().unwrap();
                        let (oa, ob) = (&mut out_a, &mut out_b);
                        pairs.push((
                            "libdeflate",
                            Box::new(move |i| {
                                let mut v = std::mem::take(oa);
                                v.clear();
                                assert!(gzippy::compress::ldx::compress_into(level, &b[i], &mut v));
                                *oa = v;
                                b[i].len() as u64
                            }),
                            Box::new(move |i| {
                                let mut c = libdeflater::Compressor::new(
                                    libdeflater::CompressionLvl::new(level as i32).unwrap(),
                                );
                                c.deflate_compress(&b[i], ob).unwrap();
                                b[i].len() as u64
                            }),
                        ));
                    }
                    "crc32" => {
                        pairs.push((
                            "libdeflate",
                            Box::new(move |i| crc32_rust(&b[i]) as u64),
                            Box::new(move |i| crc32_libdeflate(&b[i]) as u64),
                        ));
                        #[cfg(target_arch = "aarch64")]
                        pairs.push((
                            "isa-l",
                            Box::new(move |i| crc32_rust(&b[i]) as u64),
                            Box::new(move |i| crc32_isal(&b[i]) as u64),
                        ));
                    }
                    "adler32" => {
                        pairs.push((
                            "libdeflate",
                            Box::new(move |i| adler32_rust(&b[i]) as u64),
                            Box::new(move |i| adler32_libdeflate(&b[i]) as u64),
                        ));
                        #[cfg(target_arch = "aarch64")]
                        pairs.push((
                            "isa-l",
                            Box::new(move |i| adler32_rust(&b[i]) as u64),
                            Box::new(move |i| adler32_isal(&b[i]) as u64),
                        ));
                    }
                    other => panic!("unknown section {other}"),
                }
                // checksum sections are fast: more reps per sample to beat timer noise
                let reps = if section == "crc32" || section == "adler32" {
                    20
                } else {
                    1
                };
                for (anchor, ours, theirs) in pairs.iter_mut() {
                    let (mut ratios, mut ta, mut tb) = (vec![], vec![], vec![]);
                    // warm-up, both arms
                    for i in 0..2 {
                        assert_eq!(ours(i), theirs(i), "{section} decision mismatch");
                    }
                    for r in 0..rounds {
                        for i in 0..5 {
                            let run = |f: &mut Box<dyn FnMut(usize) -> u64 + '_>| {
                                let (mut t, mut c) = (0.0, 0);
                                for _ in 0..reps {
                                    let (dt, cc) = time(|| f(i));
                                    t += dt;
                                    c = cc;
                                }
                                (t / reps as f64, c)
                            };
                            let ((a, ca), (bt, cb)) = if (r + i) % 2 == 0 {
                                let x = run(ours);
                                (x, run(theirs))
                            } else {
                                let y = run(theirs);
                                (run(ours), y)
                            };
                            assert_eq!(ca, cb, "{section} decision mismatch");
                            ratios.push(a / bt);
                            ta.push(size as f64 / a / 1e6);
                            tb.push(size as f64 / bt / 1e6);
                        }
                    }
                    let n = ratios.len();
                    let (lo, hi) = ratios
                        .iter()
                        .fold((f64::MAX, 0f64), |(l, h), &x| (l.min(x), h.max(x)));
                    println!(
                        "{section}\t{}\t{}MiB\t{anchor}\t{:.0}\t{:.0}\t{:.3}\t{:.3}\t{:.3}\t{n}",
                        class.name(),
                        size >> 20,
                        median(&mut ta),
                        median(&mut tb),
                        median(&mut ratios),
                        lo,
                        hi
                    );
                }
            }
        }
    }
}
