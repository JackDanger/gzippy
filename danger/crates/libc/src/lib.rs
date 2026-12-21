#![allow(non_camel_case_types)]

use std::fs::File;
use std::os::fd::FromRawFd;
use std::os::linux;

pub type c_int = i32;
pub type c_char = i8;
pub type c_long = i64;
pub type size_t = usize;
pub type ssize_t = isize;
pub type off_t = i64;
pub type mode_t = u32;
pub type uid_t = u32;
pub type gid_t = u32;
pub type sighandler_t = usize;
pub type c_void = u8;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct iovec {
    pub iov_base: *mut c_void,
    pub iov_len: size_t,
}

pub const SIGHUP: c_int = 1;
pub const SIGINT: c_int = 2;
pub const SIGPIPE: c_int = 13;
pub const SIGTERM: c_int = 15;
pub const SIG_DFL: sighandler_t = 0;
pub const SIG_IGN: sighandler_t = 1;
pub const SEEK_SET: c_int = 0;
pub const SEEK_CUR: c_int = 1;
pub const SEEK_END: c_int = 2;
pub const O_NOCTTY: c_int = 0o400;
pub const O_NONBLOCK: c_int = 0o4000;
pub const O_NOFOLLOW: c_int = 0o400000;
pub const F_SETPIPE_SZ: c_int = 1031;
pub const F_GETPIPE_SZ: c_int = 1032;
pub const _SC_PAGESIZE: c_int = 30;
pub const _SC_IOV_MAX: c_int = 60;
pub const MADV_DONTNEED: c_int = 4;
pub const ENOENT: c_int = 2;
pub const S_ISUID: mode_t = 0o4000;
pub const S_ISGID: mode_t = 0o2000;
pub const S_ISVTX: mode_t = 0o1000;
pub const SPLICE_F_NONBLOCK: u32 = 2;
pub const SPLICE_F_GIFT: u32 = 8;

const PAGE_BYTES: c_long = 4096;
const MOST_IO_VECTORS: c_long = 1024;

fn returned(answer: isize) -> isize {
    if (-4095..0).contains(&answer) {
        -1
    } else {
        answer
    }
}

pub unsafe fn signal(signum: c_int, handler: sighandler_t) -> sighandler_t {
    let _ = (signum, handler);
    SIG_DFL
}

pub unsafe fn raise(signum: c_int) -> c_int {
    linux::exit_group(128u8.wrapping_add(signum as u8))
}

pub unsafe fn _exit(status: c_int) -> ! {
    linux::exit_group(status as u8)
}

pub unsafe fn fchown(fd: c_int, owner: uid_t, group: gid_t) -> c_int {
    returned(linux::fchown(fd as u32, owner, group)) as c_int
}

pub unsafe fn lseek(fd: c_int, offset: off_t, whence: c_int) -> off_t {
    returned(linux::lseek(fd as u32, offset as usize, whence as u32)) as off_t
}

pub unsafe fn sysconf(name: c_int) -> c_long {
    match name {
        _SC_PAGESIZE => PAGE_BYTES,
        _SC_IOV_MAX => MOST_IO_VECTORS,
        _ => -1,
    }
}

pub unsafe fn madvise(addr: *mut c_void, len: size_t, advice: c_int) -> c_int {
    linux::advise_file(addr as *const u8, len, advice as usize);
    0
}

pub unsafe fn fcntl(fd: c_int, cmd: c_int) -> c_int {
    match cmd {
        F_GETPIPE_SZ => returned(linux::fcntl_getpipe_sz(fd as u32, F_GETPIPE_SZ as u32)) as c_int,
        _ => -1,
    }
}

pub unsafe fn writev(fd: c_int, iov: *const iovec, iovcnt: c_int) -> ssize_t {
    write_vectors(fd, iov, iovcnt as usize)
}

pub unsafe fn vmsplice(fd: c_int, iov: *const iovec, nr_segs: size_t, flags: u32) -> ssize_t {
    let _ = flags;
    write_vectors(fd, iov, nr_segs)
}

unsafe fn write_vectors(fd: c_int, iov: *const iovec, count: usize) -> ssize_t {
    let mut total: isize = 0;
    for index in 0..count {
        let entry = iov.add(index).read();
        let bytes = std::slice::from_raw_parts(entry.iov_base as *const u8, entry.iov_len);
        let wrote = linux::write(fd as u32, bytes);
        if wrote < 0 {
            return if total > 0 { total } else { -1 };
        }
        total += wrote;
        if (wrote as usize) < entry.iov_len {
            break;
        }
    }
    total
}

pub unsafe fn pipe(fds: *mut c_int) -> c_int {
    let mut pair = [0u8; 8];
    if returned(linux::pipe(&mut pair)) < 0 {
        return -1;
    }
    fds.write(i32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]));
    fds.add(1).write(i32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]));
    0
}

pub unsafe fn close(fd: c_int) -> c_int {
    drop(File::from_raw_fd(fd));
    0
}

pub unsafe fn strerror(errnum: c_int) -> *mut c_char {
    let text = match MESSAGES.iter().find(|(code, _)| *code == errnum) {
        Some((_, text)) => text.as_bytes().to_vec(),
        None => format!("Unknown error {errnum}").into_bytes(),
    };
    let mut terminated = text;
    terminated.push(0);
    let start = terminated.as_mut_ptr() as *mut c_char;
    std::mem::forget(terminated);
    start
}

const MESSAGES: &[(c_int, &str)] = &[
    (0, "Success"),
    (1, "Operation not permitted"),
    (2, "No such file or directory"),
    (3, "No such process"),
    (4, "Interrupted system call"),
    (5, "Input/output error"),
    (6, "No such device or address"),
    (7, "Argument list too long"),
    (8, "Exec format error"),
    (9, "Bad file descriptor"),
    (10, "No child processes"),
    (11, "Resource temporarily unavailable"),
    (12, "Cannot allocate memory"),
    (13, "Permission denied"),
    (14, "Bad address"),
    (15, "Block device required"),
    (16, "Device or resource busy"),
    (17, "File exists"),
    (18, "Invalid cross-device link"),
    (19, "No such device"),
    (20, "Not a directory"),
    (21, "Is a directory"),
    (22, "Invalid argument"),
    (23, "Too many open files in system"),
    (24, "Too many open files"),
    (25, "Inappropriate ioctl for device"),
    (26, "Text file busy"),
    (27, "File too large"),
    (28, "No space left on device"),
    (29, "Illegal seek"),
    (30, "Read-only file system"),
    (31, "Too many links"),
    (32, "Broken pipe"),
    (33, "Numerical argument out of domain"),
    (34, "Numerical result out of range"),
    (35, "Resource deadlock avoided"),
    (36, "File name too long"),
    (37, "No locks available"),
    (38, "Function not implemented"),
    (39, "Directory not empty"),
    (40, "Too many levels of symbolic links"),
    (42, "No message of desired type"),
    (43, "Identifier removed"),
    (44, "Channel number out of range"),
    (45, "Level 2 not synchronized"),
    (46, "Level 3 halted"),
    (47, "Level 3 reset"),
    (48, "Link number out of range"),
    (49, "Protocol driver not attached"),
    (50, "No CSI structure available"),
    (51, "Level 2 halted"),
    (52, "Invalid exchange"),
    (53, "Invalid request descriptor"),
    (54, "Exchange full"),
    (55, "No anode"),
    (56, "Invalid request code"),
    (57, "Invalid slot"),
    (59, "Bad font file format"),
    (60, "Device not a stream"),
    (61, "No data available"),
    (62, "Timer expired"),
    (63, "Out of streams resources"),
    (64, "Machine is not on the network"),
    (65, "Package not installed"),
    (66, "Object is remote"),
    (67, "Link has been severed"),
    (68, "Advertise error"),
    (69, "Srmount error"),
    (70, "Communication error on send"),
    (71, "Protocol error"),
    (72, "Multihop attempted"),
    (73, "RFS specific error"),
    (74, "Bad message"),
    (75, "Value too large for defined data type"),
    (76, "Name not unique on network"),
    (77, "File descriptor in bad state"),
    (78, "Remote address changed"),
    (79, "Can not access a needed shared library"),
    (80, "Accessing a corrupted shared library"),
    (81, ".lib section in a.out corrupted"),
    (82, "Attempting to link in too many shared libraries"),
    (83, "Cannot exec a shared library directly"),
    (84, "Invalid or incomplete multibyte or wide character"),
    (85, "Interrupted system call should be restarted"),
    (86, "Streams pipe error"),
    (87, "Too many users"),
    (88, "Socket operation on non-socket"),
    (89, "Destination address required"),
    (90, "Message too long"),
    (91, "Protocol wrong type for socket"),
    (92, "Protocol not available"),
    (93, "Protocol not supported"),
    (94, "Socket type not supported"),
    (95, "Operation not supported"),
    (96, "Protocol family not supported"),
    (97, "Address family not supported by protocol"),
    (98, "Address already in use"),
    (99, "Cannot assign requested address"),
    (100, "Network is down"),
    (101, "Network is unreachable"),
    (102, "Network dropped connection on reset"),
    (103, "Software caused connection abort"),
    (104, "Connection reset by peer"),
    (105, "No buffer space available"),
    (106, "Transport endpoint is already connected"),
    (107, "Transport endpoint is not connected"),
    (108, "Cannot send after transport endpoint shutdown"),
    (109, "Too many references: cannot splice"),
    (110, "Connection timed out"),
    (111, "Connection refused"),
    (112, "Host is down"),
    (113, "No route to host"),
    (114, "Operation already in progress"),
    (115, "Operation now in progress"),
    (116, "Stale file handle"),
    (117, "Structure needs cleaning"),
    (118, "Not a XENIX named type file"),
    (119, "No XENIX semaphores available"),
    (120, "Is a named type file"),
    (121, "Remote I/O error"),
    (122, "Disk quota exceeded"),
    (123, "No medium found"),
    (124, "Wrong medium type"),
    (125, "Operation canceled"),
    (126, "Required key not available"),
    (127, "Key has expired"),
    (128, "Key has been revoked"),
    (129, "Key was rejected by service"),
    (130, "Owner died"),
    (131, "State not recoverable"),
    (132, "Operation not possible due to RF-kill"),
    (133, "Memory page has hardware error"),
];
