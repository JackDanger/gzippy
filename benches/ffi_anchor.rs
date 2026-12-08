//! Per-section criterion grid: each native encoder section vs its C anchor
//! (libdeflate v1.25 statics compiled from `vendor/libdeflate`, isa-l aarch64
//! checksum kernels from `vendor/isa-l`) on fixed buffers — 1/4/16 MiB ×
//! text/wasm/binary/mix × 5 seeds. One criterion iteration runs the section
//! over ALL FIVE seed buffers of the cell, so every row is a 5-seed aggregate.
//!
//!     cargo bench --features ffi-anchor --bench ffi_anchor [-- <filter>]
//!
//! Decision equality C-vs-Rust for every section is pinned by
//! `tests/ffi_anchor_gate.rs`; the interleaved paired-ratio table in
//! `study/ffi-anchor-encode.md` comes from `examples/ffi_anchor_ratio.rs`.
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use gzippy::compress::ldx::anchor::*;
use std::hint::black_box;
use std::time::{Duration, Instant};

const SEEDS: u64 = 5;
const SIZES: [(usize, &str); 3] = [(1 << 20, "1MiB"), (4 << 20, "4MiB"), (16 << 20, "16MiB")];

type Arm<'a> = (&'static str, Box<dyn Fn(&[u8], usize) -> u64 + 'a>);

fn grid(c: &mut Criterion) {
    let ce = CEmitter::new();
    for &(size, sname) in &SIZES {
        for class in Class::ALL {
            let bufs: Vec<Vec<u8>> = (0..SEEDS).map(|s| gen(class, size, s)).collect();
            let plans: Vec<EmitPlan> = bufs.iter().map(|b| EmitPlan::build(b)).collect();
            let mut out = vec![0u8; emit_cap(size)];
            let out_ptr = out.as_mut_ptr();
            let out_len = out.len();
            // SAFETY: one arm runs at a time (criterion is sequential).
            let out_slice = move || unsafe { std::slice::from_raw_parts_mut(out_ptr, out_len) };
            let plans_ref = &plans;
            let ce_ref = &ce;

            let mut sections: Vec<(&str, Vec<Arm>)> = Vec::new();
            for (d, n, name) in [
                (6u32, 10u32, "hc_walk_d6"),
                (35, 65, "hc_walk_d35"),
                (600, 258, "hc_walk_d600"),
            ] {
                sections.push((
                    name,
                    vec![
                        ("ours", Box::new(move |b: &[u8], _| hc_walk_rust(b, d, n))),
                        (
                            "libdeflate",
                            Box::new(move |b: &[u8], _| hc_walk_c(b, d, n)),
                        ),
                    ],
                ));
            }
            sections.push((
                "hc_fill",
                vec![
                    ("ours", Box::new(|b: &[u8], _| hc_fill_rust(b))),
                    ("libdeflate", Box::new(|b: &[u8], _| hc_fill_c(b))),
                ],
            ));
            sections.push((
                "ht_walk",
                vec![
                    ("ours", Box::new(|b: &[u8], _| ht_walk_rust(b, 32))),
                    ("libdeflate", Box::new(|b: &[u8], _| ht_walk_c(b, 32))),
                ],
            ));
            sections.push((
                "emit",
                vec![
                    (
                        "ours",
                        Box::new(move |b: &[u8], i| {
                            emit_rust(&plans_ref[i], b, out_slice()) as u64
                        }),
                    ),
                    (
                        "libdeflate",
                        Box::new(move |b: &[u8], i| {
                            emit_c(ce_ref, &plans_ref[i], b, out_slice()) as u64
                        }),
                    ),
                ],
            ));
            let mut crc: Vec<Arm> = vec![
                ("ours", Box::new(|b: &[u8], _| crc32_rust(b) as u64)),
                (
                    "libdeflate",
                    Box::new(|b: &[u8], _| crc32_libdeflate(b) as u64),
                ),
            ];
            let mut adler: Vec<Arm> = vec![
                ("ours", Box::new(|b: &[u8], _| adler32_rust(b) as u64)),
                (
                    "libdeflate",
                    Box::new(|b: &[u8], _| adler32_libdeflate(b) as u64),
                ),
            ];
            #[cfg(target_arch = "aarch64")]
            {
                crc.push(("isa-l", Box::new(|b: &[u8], _| crc32_isal(b) as u64)));
                adler.push(("isa-l", Box::new(|b: &[u8], _| adler32_isal(b) as u64)));
            }
            sections.push(("crc32", crc));
            sections.push(("adler32", adler));

            for (section, arms) in &sections {
                let mut g = c.benchmark_group(format!("{section}/{}/{sname}", class.name()));
                g.throughput(Throughput::Bytes(size as u64 * SEEDS));
                g.sample_size(10);
                g.warm_up_time(Duration::from_millis(500));
                g.measurement_time(Duration::from_secs(2));
                for (arm, f) in arms {
                    g.bench_function(BenchmarkId::from_parameter(arm), |bch| {
                        bch.iter_custom(|iters| {
                            let t = Instant::now();
                            for _ in 0..iters {
                                for (i, b) in bufs.iter().enumerate() {
                                    black_box(f(black_box(b), i));
                                }
                            }
                            t.elapsed()
                        })
                    });
                }
                g.finish();
            }
        }
    }
}

criterion_group!(benches, grid);
criterion_main!(benches);
