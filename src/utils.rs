use crate::error::GzippyError;
use std::fs;
use std::path::{Path, PathBuf};

/// Check whether `GZIPPY_DEBUG` is set. Cached after first call.
#[inline]
pub fn debug_enabled() -> bool {
    use std::sync::OnceLock;
    static DEBUG: OnceLock<bool> = OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var("GZIPPY_DEBUG").is_ok())
}

/// Whether `-v` was passed on the CLI. The route-assert stderr lines
/// (`[gzippy] compress path=… threads=N`, the documented parity-census /
/// Gate-4 contract) print under **either** this or `GZIPPY_DEBUG`. ONE
/// module-scope static shared by `set_verbose`/`verbose_enabled` — the first
/// cut of this (2026-11-12) hid its `OnceLock` inside each function, which
/// yields two independent storages for identically-named function-local
/// statics: `set_verbose(true)` then read back `false` forever
/// (receipt: the probe test `set_then_route_assert_agrees`, below).
static VERBOSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Set once from the parsed args in `main::run` — anything before the first
/// call wins, which is fine because the CLI only routes after parsing. The
/// only caller is the binary target (`src/main.rs`), which the lib target
/// legitimately sees as dead — hence the allow.
#[allow(dead_code)]
#[inline]
pub fn set_verbose(on: bool) {
    let _ = VERBOSE.set(on);
}

/// Read the `-v` state (`false` unless the binary recorded it).
#[inline]
pub fn verbose_enabled() -> bool {
    *VERBOSE.get_or_init(|| false)
}

/// True when the route-assert stderr prints belong to this invocation: the
/// `GZIPPY_DEBUG` diagnostic channel or an explicit `-v`. Print-gated at
/// startup only — nothing here touches the hot loop.
#[inline]
pub fn route_assert_enabled() -> bool {
    debug_enabled() || verbose_enabled()
}

// ── gzip's suffix recognition ────────────────────────────────────────────────

/// The suffix set gzip RECOGNIZES as its own, verbatim from the vendored
/// `get_suffix` `known_suffixes` table (gzip.c:987-991). `-S <suf>` is extra:
/// the C table's first entry is z_suffix itself.
pub const KNOWN_GZIP_SUFFIXES: [&str; 7] = [".gz", ".z", ".taz", ".tgz", "-gz", "-z", "_z"];

/// Mirror of gzip.c `get_suffix` (gzip.c:979-1015): the trailing
/// RECOGNIZED-suffix substring of `name` — original case preserved, because
/// gzip prints it verbatim in the "already has %s suffix -- unchanged"
/// notice (verified: `gzip FOO.GZ` → "already has .GZ suffix -- unchanged")
/// — or None when the name carries no gzip suffix. `ours` is args.suffix
/// (z_suffix) and is checked first, exactly like the C table's `*suf =
/// z_suffix`. Tail matching is case-insensitive (the C code strlwr's the
/// tail buffer) and never matches right after a path separator
/// (gzip.c:1006-1008).
pub fn known_gzip_suffix<'a>(name: &'a str, ours: &str) -> Option<&'a str> {
    let mut candidates: Vec<&str> = Vec::with_capacity(1 + KNOWN_GZIP_SUFFIXES.len());
    candidates.push(ours);
    for s in KNOWN_GZIP_SUFFIXES {
        if s != ours {
            candidates.push(s);
        }
    }
    for suf in candidates {
        let slen = name.len();
        if slen > suf.len() // C "slen > s": name longer than the suffix
            && !name[..slen - suf.len()].ends_with('/') // PATH_SEP guard
            && name[slen - suf.len()..].eq_ignore_ascii_case(suf)
        {
            return Some(&name[slen - suf.len()..]);
        }
    }
    None
}

// ── gzip's input-open contract ───────────────────────────────────────────────

/// How `open_gzip_input` failed, with the PATH GZIP WOULD NAME in the error
/// (`progerror(ifname)` — gzip.c:389-394).
pub enum OpenFailure {
    /// ENOENT all the way through (input absent; for the decompress suffix
    /// ladder, absent under every candidate). `Missing` holds the last-tried
    /// path: the GIVEN name when it already has a recognized suffix
    /// (gzip.c:1103-1106), else the z_suffix-appended name — "No suffix
    /// found, complain using z_suffix" (gzip.c:1147-1151).
    Missing(PathBuf),
    /// Non-ENOENT errno while opening `path` (EACCES, ELOOP, ...). Carries
    /// the path that failed, whose name the rendered message must use
    /// (gzip.c:1104/1151/1136-1140 all `progerror` the *attempted* ifname).
    SysErr(PathBuf, std::io::Error),
}

/// Mirror of gzip.c `open_input_file` (gzip.c:1072-1163) plus its
/// `open_and_stat` helper (gzip.c:1022-1049) — the ENTIRE contract of
/// opening a gzip CLI input, which pre-open exists/is_symink checks could
/// not reproduce:
///
/// - O_NOFOLLOW unless output goes to stdout or -f was typed — gzip "refuse[s]
///   to follow symbolic links unless -c or -f" (gzip.c:1022-1025). A refused
///   link fails `open` with ELOOP and reports like any other errno: "Too many
///   levels of symbolic links", ERROR/exit-1 class — including a DANGLING
///   link, which hits ELOOP before ENOENT (probed: gzip 1.12/1.14 both
///   versions).
/// - In DECOMPRESS mode (`-d`, and `-t`/`-l` set it internally; COMPRESS
///   never retries), a missing `file` WITHOUT a recognized suffix is revealed
///   against the gzip suffix ladder `{z_suffix, .gz, .z, -z, .Z}`
///   (gzip.c:1077-1079, 1100-1146) — the archive may live under its suffixed
///   name, and the RESOLVED path then replaces the operand for all
///   downstream naming.
pub fn open_gzip_input(
    path: &Path,
    decompress: bool,
    stdout_mode: bool,
    force: bool,
    suffix: &str,
) -> Result<(fs::File, PathBuf), OpenFailure> {
    match open_once(path, stdout_mode, force) {
        Ok(f) => return Ok((f, path.to_path_buf())),
        // COMPRESS mode has no retry (gzip.c:1100-1101); its missing-file
        // error names the given path directly.
        Err(e) if !decompress => {
            return Err(match e.kind() {
                std::io::ErrorKind::NotFound => OpenFailure::Missing(path.to_path_buf()),
                _ => OpenFailure::SysErr(path.to_path_buf(), e),
            })
        }
        // DECOMPRESS mode + ENOENT: fall through to the suffix ladder below.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(OpenFailure::SysErr(path.to_path_buf(), e)),
    }

    // For decompression: `file.ext` doesn't exist, try adding the suffixes
    // (gzip.c:1108 comment). If the given name already carries a recognized
    // suffix, gzip does NOT retry (gzip.c:1103-1106: "ifname already has z
    // suffix and does not exist") — the missing-file error names it directly.
    if let Some(name) = path.to_str() {
        if known_gzip_suffix(name, suffix).is_some() {
            return Err(OpenFailure::Missing(path.to_path_buf()));
        }
    }

    // gzip.c:1077-1079: suffixes[] = {NULL, ".gz", ".z", "-z", ".Z", NULL};
    // z_suffix is tried FIRST and is what the final complaint names.
    let mut ladder: Vec<&str> = vec![suffix];
    for s in [".gz", ".z", "-z", ".Z"] {
        if !ladder.contains(&s) {
            ladder.push(s);
        }
    }

    let mut missing_suffix_name: Option<PathBuf> = None;
    for suf in &ladder {
        let attempt = path_with_suffix(path, suf);
        match open_once(&attempt, stdout_mode, force) {
            Ok(f) => return Ok((f, attempt)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // The complaint names the z_suffix-appended attempt
                // (gzip.c:1147-1151), so remember the FIRST candidate only.
                if missing_suffix_name.is_none() {
                    missing_suffix_name = Some(attempt);
                }
            }
            // gzip.c:1136-1140: a non-ENOENT errno exits the ladder and is
            // reported against the attempted (suffixed) ifname.
            Err(e) => return Err(OpenFailure::SysErr(attempt, e)),
        }
    }
    Err(OpenFailure::Missing(
        missing_suffix_name.unwrap_or_else(|| path.to_path_buf()),
    ))
}

/// One `open()` attempt with gzip's flags (gzip.c:1119-1121): O_NOFOLLOW
/// outside -c/-f, and O_NONBLOCK | O_NOCTTY like `open_input_file` — a FIFO
/// input opened read-only WITHOUT O_NONBLOCK would block forever when the
/// writer side does not exist (gzip never tries to block: the treat_file
/// ladder skips non-regular files before any read).
fn open_once(path: &Path, stdout_mode: bool, force: bool) -> std::io::Result<fs::File> {
    let mut opts = fs::OpenOptions::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // gzip.c:1119-1121: O_RDONLY | O_NONBLOCK | O_NOCTTY — a bare FIFO
        // (writer open pending, or none) must not block the open.
        let mut flags = libc::O_NONBLOCK | libc::O_NOCTTY;
        // gzip "refuse[s] to follow symbolic links unless -c or -f": a
        // refused link (dangling or not) fails open() with ELOOP, which is
        // how the refusal reaches the caller as an errno (and then renders
        // strerror-accurately through OpenFailure::SysErr).
        if !stdout_mode && !force {
            flags |= libc::O_NOFOLLOW;
        }
        opts.custom_flags(flags);
    }
    #[cfg(not(unix))]
    let _ = (stdout_mode, force);
    opts.read(true).open(path)
}

/// `strcat(ifname, z_suffix)` — plain concatenation, no separator inserted
/// (gzip.c:1128/1149), so "file" + ".gz" → "file.gz".
fn path_with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut s = path.to_string_lossy().into_owned();
    s.push_str(suffix);
    PathBuf::from(s)
}

/// Report an [`OpenFailure`] the way gzip does and return its exit class.
/// `progerror` (gzip.c:389-394) prints `program: name: strerror(errno)` and
/// sets `exit_code = ERROR` (1) for THIS file while the invocation's
/// remaining files keep processing (treat_file just returns) — which is
/// exactly main.rs's `bump_exit_code` ledger fed `1`.
pub fn report_open_failure(failure: OpenFailure, quiet: bool) -> i32 {
    let (path, e) = match failure {
        OpenFailure::Missing(p) => (p, std::io::Error::from_raw_os_error(libc::ENOENT)),
        OpenFailure::SysErr(p, e) => (p, e),
    };
    if !quiet {
        eprintln!("gzippy: {}: {}", path.display(), GzippyError::os(&e));
    }
    1
}

/// Whether anything occupies `path` — a regular file, a directory, or a
/// symlink INCLUDING a dangling one. gzip's check_ofname lstat()s the output
/// name; `Path::exists()` follows links, so a planted dangling symlink read
/// as "absent" and the create then wrote through it.
pub fn output_occupied(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok()
}

/// Create an output file the way gzip.c `create_outfile` does:
/// `O_WRONLY | O_CREAT | O_EXCL`, mode 0600 (the real mode is copied from the
/// input on success, on the fd — see [`copy_stat`]). O_EXCL never follows a
/// symlink and never writes through an existing hardlink, and 0600 keeps the
/// half-written output unreadable to other users.
///
/// `overwrite`: the caller already approved replacing whatever occupies the
/// name (`-f`, or a "y" at the prompt). Then — and only then — an existing
/// entry is unlinked (the link itself, never its target) and the create is
/// retried once, exactly gzip's `unlink`-then-reopen under `-f`.
pub fn create_output_file(path: &Path, overwrite: bool) -> std::io::Result<fs::File> {
    let open = || {
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NOCTTY);
        }
        opts.open(path)
    };
    match open() {
        Err(e) if overwrite && e.kind() == std::io::ErrorKind::AlreadyExists => {
            fs::remove_file(path)?;
            open()
        }
        r => r,
    }
}

/// True when `path` names the same inode as `istat` (gzip.c `same_file`).
pub fn is_same_file(istat: &fs::Metadata, path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        fs::metadata(path)
            .map(|o| o.dev() == istat.dev() && o.ino() == istat.ino())
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        let _ = (istat, path);
        false
    }
}

/// Copy ownership, permissions and times from the input's stat to the
/// OUTPUT FD — gzip.c `copy_stat`. Everything goes through the open handle,
/// never a path, so a name swapped after the write cannot redirect a chmod
/// or utime onto another file. Order is gzip's: group first, then mode
/// (masked to 07777), then owner — so the input's group-permission bits are
/// never granted to the directory's group. `mtime` overrides the input's
/// mtime (the header MTIME under `-dN`). Errors are ignored, as in gzip:
/// an unprivileged user cannot chown to another owner.
pub fn copy_stat(istat: &fs::Metadata, out: &fs::File, mtime: Option<filetime::FileTime>) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        use std::os::unix::io::AsRawFd;
        let fd = out.as_raw_fd();
        // SAFETY: fchown on a valid, owned fd; -1 leaves that id unchanged.
        unsafe { libc::fchown(fd, libc::uid_t::MAX, istat.gid()) };
        let _ = out.set_permissions(fs::Permissions::from_mode(istat.mode() & 0o7777));
        // SAFETY: as above.
        unsafe { libc::fchown(fd, istat.uid(), libc::gid_t::MAX) };
    }
    #[cfg(not(unix))]
    let _ = out.set_permissions(istat.permissions());
    let _ = filetime::set_file_handle_times(
        out,
        Some(filetime::FileTime::from_last_access_time(istat)),
        Some(mtime.unwrap_or_else(|| filetime::FileTime::from_last_modification_time(istat))),
    );
}

pub fn detect_format_from_file(path: &Path) -> Option<crate::format::CompressionFormat> {
    if let Some(ext) = path.extension() {
        if let Some(ext_str) = ext.to_str() {
            return crate::format::CompressionFormat::from_extension(ext_str);
        }
    }
    None
}

pub fn is_compressed_file(path: &Path) -> bool {
    detect_format_from_file(path).is_some()
}

pub fn strip_compression_extension(path: &Path) -> std::path::PathBuf {
    let mut result = path.to_path_buf();

    // Handle special suffix mappings first
    if let Some(ext) = path.extension() {
        if let Some(ext_str) = ext.to_str() {
            match ext_str.to_lowercase().as_str() {
                // .tgz → .tar, .taz → .tar (standard gzip convention)
                "tgz" | "taz" => {
                    result.set_extension("tar");
                    return result;
                }
                _ => {}
            }
            if crate::format::CompressionFormat::from_extension(ext_str).is_some() {
                result.set_extension("");
            }
        }
    }

    // Also handle -gz, -z, _z suffixes (e.g., file-gz → file)
    if result == path.to_path_buf() {
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            let lower = name.to_lowercase();
            for suffix in &["-gz", "-z", "_z"] {
                if lower.ends_with(suffix) {
                    let new_name = &name[..name.len() - suffix.len()];
                    result.set_file_name(new_name);
                    return result;
                }
            }
        }
    }

    result
}

/// gzip's real exit-code precedence, established by execution (gzip 1.14):
/// ERROR (1) ALWAYS wins regardless of arrival order; WARNING (2) — e.g. "is
/// a directory -- ignored" — only takes the code if nothing worse has been
/// recorded yet. A multi-file invocation with `good1 baddir missing2 good2`
/// still processes both good files AND settles on exit 1 (error), never 2,
/// regardless of whether the directory-warning or the missing-file-error
/// argument came first — verified both orders give exit 1 on real gzip.
///
/// Mechanism, from the vendored source: ERROR is set unconditionally
/// (`exit_code = ERROR;` — gzip.c:1165/1324/1476/1815...), while warnings go
/// through WARN which escalates ONLY from OK: "if (exit_code == OK)
/// exit_code = WARNING;" (gzip.h:263-264). Mirrors of that escalation for
/// the -r directory walks live in compress_directory/decompress_directory.
pub fn bump_exit_code(exit_code: &mut i32, new_code: i32) {
    if new_code == 1 {
        *exit_code = 1;
    } else if new_code != 0 && *exit_code == 0 {
        *exit_code = new_code;
    }
}

thread_local! {
    /// (dev, ino) of every directory a `-r` walk is currently inside.
    static WALKING_DIRS: std::cell::RefCell<Vec<(u64, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Held while a `-r` walk is inside one directory; leaving drops it.
pub struct DirWalkGuard(Option<(u64, u64)>);

impl Drop for DirWalkGuard {
    fn drop(&mut self) {
        if let Some(key) = self.0 {
            WALKING_DIRS.with(|w| {
                let mut w = w.borrow_mut();
                if let Some(i) = w.iter().rposition(|k| *k == key) {
                    w.remove(i);
                }
            });
        }
    }
}

/// Enter the directory `istat` describes for a `-r` walk, or `None` if the
/// walk is already inside it. Under `-f` a symlinked directory is followed
/// (gzip's open does not pass O_NOFOLLOW then), and a link back to an
/// ancestor made the compress_file -> *_directory recursion unbounded: a
/// stack overflow abort (exit 134) before anything was compressed. A
/// directory is walked at most once per ancestry chain; real loops are
/// reported once and skipped.
pub fn enter_dir_walk(istat: &fs::Metadata) -> Option<DirWalkGuard> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let key = (istat.dev(), istat.ino());
        WALKING_DIRS.with(|w| {
            let mut w = w.borrow_mut();
            if w.contains(&key) {
                None
            } else {
                w.push(key);
                Some(DirWalkGuard(Some(key)))
            }
        })
    }
    #[cfg(not(unix))]
    {
        let _ = istat;
        Some(DirWalkGuard(None))
    }
}

/// Map stdin when it is a regular file redirected AT ITS START (`< file`).
///
/// A redirected fd carries an offset: `{ head -c 1000 >/dev/null; gzippy -c; } < f`
/// must compress f from byte 1000, as gzip does by reading. Mapping from 0
/// ignored it and silently compressed bytes that were already consumed
/// (encoder audit: `-p4` emitted a VALID gzip of the WRONG content). A
/// non-zero offset returns `None`, so the caller's read-from-fd path runs
/// from the current position. After mapping, the fd is moved to EOF —
/// where a reading gzip leaves it — so a later reader of the same open file
/// description does not see the input a second time.
#[cfg(unix)]
pub fn mmap_stdin_regular_from_start() -> Option<memmap2::Mmap> {
    use std::os::unix::io::FromRawFd;
    // SAFETY: fd 0 is borrowed, never closed (forgotten below).
    let f = std::fs::File::from(unsafe { std::os::unix::io::OwnedFd::from_raw_fd(0) });
    let result = (|| {
        if !f.metadata().ok()?.file_type().is_file() {
            return None;
        }
        // SAFETY: lseek on a valid fd.
        if unsafe { libc::lseek(0, 0, libc::SEEK_CUR) } != 0 {
            return None;
        }
        // SAFETY: read-only map of a regular file; gzippy never mutates it.
        let m = unsafe { memmap2::Mmap::map(&f) }.ok()?;
        let _ = m.advise(memmap2::Advice::Sequential);
        // SAFETY: lseek on a valid fd.
        unsafe { libc::lseek(0, 0, libc::SEEK_END) };
        Some(m)
    })();
    std::mem::forget(f);
    result
}

#[cfg(not(feature = "danger"))]
pub(crate) fn boxed_array<T: Copy, const N: usize>(items: Vec<T>) -> Box<[T; N]> {
    let len = items.len();
    items
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| panic!("boxed_array: {len} items for an array of {N}"))
}

#[cfg(feature = "danger")]
pub(crate) fn boxed_array<T: Copy, const N: usize>(items: Vec<T>) -> Box<[T; N]> {
    assert_eq!(items.len(), N, "boxed_array: {} items for an array of {N}", items.len());
    let mut boxed = Box::new([items[0]; N]);
    boxed.copy_from_slice(&items);
    boxed
}
