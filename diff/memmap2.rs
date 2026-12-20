use memmap2::{Advice, Mmap, MmapOptions};
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::os::fd::FromRawFd;
use std::path::Path;

fn digest(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &b| (hash ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

fn show(label: &str, mapped: std::io::Result<Mmap>) {
    match mapped {
        Ok(map) => println!("{label} ok len {} digest {:016x} advise {}", map.len(), digest(&map), map.advise(Advice::Sequential).is_ok()),
        Err(error) => println!("{label} err {:?}", error.raw_os_error()),
    }
}

fn main() {
    let fixtures = std::env::args().nth(1).expect("fixture directory");
    let fixtures = Path::new(&fixtures);
    for name in ["empty", "small", "page", "odd"] {
        let file = File::open(fixtures.join(name)).expect("open fixture");
        let len = file.metadata().expect("metadata").len() as usize;
        show(&format!("{name} map"), unsafe { Mmap::map(&file) });
        for extra in [0usize, 1, 32] {
            let slack = 4096 - len % 4096;
            if extra > 0 && (len % 4096 == 0 || slack < extra) {
                continue;
            }
            show(&format!("{name} len+{extra}"), unsafe { MmapOptions::new().len(len + extra).map(&file) });
        }
        show(&format!("{name} len/2"), unsafe { MmapOptions::new().len(len / 2).map(&file) });
    }
    let mut positioned = File::open(fixtures.join("small")).expect("open small");
    let mut first = [0u8; 2];
    positioned.read_exact(&mut first).expect("read");
    show("after-read map", unsafe { Mmap::map(&positioned) });
    let mut rest = Vec::new();
    positioned.read_to_end(&mut rest).expect("read rest");
    println!("position kept {}", rest.len());
    show("directory", unsafe { Mmap::map(&File::open(fixtures).expect("open directory")) });
    let write_only = OpenOptions::new().write(true).open(fixtures.join("small")).expect("open write-only");
    show("write-only", unsafe { Mmap::map(&write_only) });
    let stdin = std::mem::ManuallyDrop::new(unsafe { File::from_raw_fd(0) });
    show("stdin", unsafe { Mmap::map(&*stdin) });
}
