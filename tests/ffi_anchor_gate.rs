//! Gate for the per-section FFI anchor grid (`benches/ffi_anchor.rs`): every
//! section's native driver and its C anchor must make the SAME decisions on the
//! SAME fixed buffers, so a timing row can never compare different work.
//! Run: `cargo test --release --features ffi-anchor --test ffi_anchor_gate`.
#![cfg(feature = "ffi-anchor")]

use gzippy::compress::ldx::anchor::*;
use std::io::Read;

const SIZES: [usize; 2] = [1 << 20, 4 << 20];

fn inflate(raw: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    flate2::read::DeflateDecoder::new(raw)
        .read_to_end(&mut v)
        .unwrap();
    v
}

#[test]
fn buffers_are_deterministic_and_exact_size() {
    for class in Class::ALL {
        let a = gen(class, 1 << 20, 3);
        assert_eq!(a.len(), 1 << 20);
        assert_eq!(a, gen(class, 1 << 20, 3), "{}", class.name());
        assert_ne!(a, gen(class, 1 << 20, 4), "{}", class.name());
    }
}

#[test]
fn matchfinder_sections_make_identical_decisions() {
    for class in Class::ALL {
        for &size in &SIZES {
            for seed in 0..2 {
                let b = gen(class, size, seed);
                for (d, n) in [(6, 10), (35, 65), (600, 258)] {
                    assert_eq!(
                        hc_walk_rust(&b, d, n),
                        hc_walk_c(&b, d, n),
                        "hc_walk {} {size} {seed} d{d}",
                        class.name()
                    );
                }
                assert_eq!(
                    hc_fill_rust(&b),
                    hc_fill_c(&b),
                    "hc_fill {} {size} {seed}",
                    class.name()
                );
                assert_eq!(
                    ht_walk_rust(&b, 32),
                    ht_walk_c(&b, 32),
                    "ht_walk {} {size} {seed}",
                    class.name()
                );
            }
        }
    }
}

#[test]
fn emit_sections_write_identical_valid_streams() {
    let ce = CEmitter::new();
    for class in Class::ALL {
        for &size in &SIZES {
            let b = gen(class, size, 1);
            let plan = EmitPlan::build(&b);
            let (mut o1, mut o2) = (vec![0u8; emit_cap(size)], vec![0u8; emit_cap(size)]);
            let n1 = emit_rust(&plan, &b, &mut o1);
            let n2 = emit_c(&ce, &plan, &b, &mut o2);
            assert!(n1 > 0 && n2 > 0);
            assert_eq!(&o1[..n1], &o2[..n2], "emit {} {size}", class.name());
            assert_eq!(
                inflate(&o1[..n1]),
                b,
                "emit roundtrip {} {size}",
                class.name()
            );
        }
    }
}

#[test]
fn checksum_sections_agree() {
    for class in Class::ALL {
        let b = gen(class, 1 << 20, 2);
        for cut in [0usize, 1, 15, 16, 63, 4097, b.len()] {
            let s = &b[..cut];
            let want = crc32fast::hash(s);
            assert_eq!(crc32_rust(s), want);
            assert_eq!(crc32_libdeflate(s), want);
            let a = adler32_libdeflate(s);
            assert_eq!(adler32_rust(s), a, "adler {cut}");
            #[cfg(target_arch = "aarch64")]
            {
                assert_eq!(crc32_isal(s), want, "isal crc {cut}");
                assert_eq!(adler32_isal(s), a, "isal adler {cut}");
            }
        }
    }
}
