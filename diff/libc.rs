use std::ffi::CStr;
use std::fs::{self, File};
use std::io::Read;
use std::os::fd::{AsRawFd, FromRawFd};
use std::path::Path;

fn vectors(parts: &[&[u8]]) -> Vec<libc::iovec> {
    parts.iter().map(|part| libc::iovec { iov_base: part.as_ptr() as *mut libc::c_void, iov_len: part.len() }).collect()
}

fn main() {
    let fixtures = std::env::args().nth(1).expect("fixture directory");
    for code in 0..140 {
        let text = unsafe { CStr::from_ptr(libc::strerror(code)) }.to_string_lossy().into_owned();
        println!("strerror {code} {text}");
    }
    println!("pagesize {} iov_max {}", unsafe { libc::sysconf(libc::_SC_PAGESIZE) }, unsafe { libc::sysconf(libc::_SC_IOV_MAX) });

    let path = Path::new(&fixtures).join("vectored");
    let file = File::create(&path).expect("create");
    let parts: [&[u8]; 4] = [b"alpha ", b"", b"beta ", b"gamma\n"];
    let iov = vectors(&parts);
    let wrote = unsafe { libc::writev(file.as_raw_fd(), iov.as_ptr(), iov.len() as libc::c_int) };
    println!("writev {wrote} {:?}", fs::read_to_string(&path).expect("read back"));
    let fd = file.as_raw_fd();
    println!("lseek cur {} end {} set {}", unsafe { libc::lseek(fd, 0, libc::SEEK_CUR) }, unsafe { libc::lseek(fd, 0, libc::SEEK_END) }, unsafe { libc::lseek(fd, 3, 0) });
    println!("lseek cur after {} bad fd {}", unsafe { libc::lseek(fd, 0, libc::SEEK_CUR) }, unsafe { libc::lseek(9999, 0, libc::SEEK_CUR) });
    println!("fchown unchanged {}", unsafe { libc::fchown(fd, libc::uid_t::MAX, libc::gid_t::MAX) });
    println!("fcntl pipe size on file {}", unsafe { libc::fcntl(fd, libc::F_GETPIPE_SZ) });
    println!("madvise {}", unsafe { libc::madvise(std::ptr::null_mut(), 0, libc::MADV_DONTNEED) });

    let mut fds = [0 as libc::c_int; 2];
    println!("pipe {}", unsafe { libc::pipe(fds.as_mut_ptr()) });
    println!("fcntl pipe size {}", unsafe { libc::fcntl(fds[1], libc::F_GETPIPE_SZ) });
    let spliced: [&[u8]; 3] = [b"one ", b"two ", b"three"];
    let iov = vectors(&spliced);
    println!("vmsplice {}", unsafe { libc::vmsplice(fds[1], iov.as_ptr(), iov.len(), 0) });
    let iov = vectors(&[b" four"]);
    println!("writev pipe {}", unsafe { libc::writev(fds[1], iov.as_ptr(), 1) });
    println!("close {}", unsafe { libc::close(fds[1]) });
    let mut reader = unsafe { File::from_raw_fd(fds[0]) };
    let mut got = String::new();
    reader.read_to_string(&mut got).expect("read pipe");
    println!("pipe gave {got:?}");
    unsafe { libc::_exit(3) }
}
