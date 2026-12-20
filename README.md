# gzippy-danger

Danger-dialect replacements for the crates gzippy depends on, covering only the API gzippy calls.
Each one compiles under Rattle and is tested against the real crate on the same driver program.
`docs/gzippy-port.md` in the danger repo explains how they fit the port.

| Crate | Replaces | How |
|---|---|---|
| `memchr` | `memmem::Finder::new`, `find` | first-byte scan eight bytes at a time, then a compare |
| `memmap2` | `Mmap::map`, `MmapOptions::new().len().map`, `advise` | `pread64` into an owned buffer; the file offset is untouched; zeros past the end, as a mapping reads inside the last page; ENODEV for anything but a regular file and EACCES for a write-only one, as `mmap` gives |
| `num_cpus` | `get`, `get_physical` | the crate's algorithm: cgroup v1 or v2 quota against the affinity mask, and `cpu cores` per `physical id` from `/proc/cpuinfo` |
| `core_affinity` | `get_core_ids`, `set_for_current` | `sched_getaffinity`; `set_for_current` returns `false` |
| `filetime` | `FileTime`, `set_file_handle_times` | `MetadataExt` times and `File::set_times` |
| `walkdir` | `WalkDir::new`, its iterator, `DirEntry`, `Error` | the crate's walk: preorder, readdir order, the root's link followed, at most 10 directories open |
| `libc` | the calls and constants gzippy makes | Rattle's `std::os::linux` system calls; `writev` and `vmsplice` as a run of `write`s; glibc's `strerror` texts |
| `rpmalloc_sys` | `rpmalloc`, `rpaligned_alloc`, `rpfree`, the init calls | the global allocator, with the size and alignment in a header |
| `allocator_api2` | `Allocator`, `Global`, `vec::Vec<T, A>` | a vector that allocates, grows and frees through its allocator |

## What Danger can't yet express

Each gap is a missing system call or type in Danger's library, not a choice made here.

- **`mmap`, `madvise`:** `memmap2` copies the file instead of mapping it. That costs one read
  of the input, and `libc::madvise` has to be a no-op, since `MADV_DONTNEED` on the copy would zero
  it.
- **`sched_setaffinity`:** `core_affinity::set_for_current` can't pin. gzippy's decode pool is
  built with an empty pinning map, so nothing calls it.
- **`rt_sigaction` with a restorer, `kill`:** `libc::signal` installs nothing, so gzippy's
  SIGINT, SIGTERM and SIGHUP handlers don't remove a partial output file. `raise` exits with
  status 128 plus the signal number.
- **`Allocator::allocate` returning `NonNull<[u8]>`:** this takes unsized types. The trait
  returns `NonNull<u8>`, and gzippy's two allocators are shimmed to match.
- **`dyn Error`:** `walkdir::Error::source` keeps the default.

## Differential tests

```sh
light 14m bash scripts/diff.sh                 # every crate
light 14m bash scripts/diff.sh memchr walkdir  # some of them
```

`diff/CRATE.rs` is one program. The script builds it twice:
- with rustc against the real crate, from the sources pinned in gzippy's `Cargo.lock`;
- with Rattle against `crates/CRATE`.

It runs both on the same fixtures and inputs and compares their output line for line. A crate
passes when the outputs are identical, or when they differ by exactly `diff/expected/CRATE.diff`.
Only `core_affinity` has such a file: its `set_for_current` lines.

The fixtures cover:
- **memchr:** 4,000 random needle and haystack pairs, then the gzip magic scan over gzippy's
  test corpus.
- **memmap2:** empty, sub-page, page-sized and odd files, lengths inside the last page, a
  directory, a write-only handle, stdin as a file and as a pipe, and whether the offset is kept.
- **num_cpus, core_affinity:** the `light` CPU set and one pinned CPU.
- **filetime:** both times, either one, neither, before 1970 and after 2100, and a read-only
  handle.
- **walkdir:** a tree 13 directories deep with links to a directory and a file, a dangling link,
  an unreadable directory, a linked root, a file root and a missing root.
- **libc:** every `strerror` text up to 139, `writev` to a file and a pipe, `vmsplice`, `lseek`,
  `fcntl`, `pipe`, `close` and `_exit`.
- **allocator_api2, rpmalloc_sys:** vectors of `u8`, `u16` and `String`, and 400 aligned
  allocations.

Inputs, as environment variables: `RATTLE` (default `~/gzippy/bin/rattle`), `RATTLE_SOURCES`
(`~/fastloop/src/rattle`), `DEPS` (the pinned crate sources, `~/gzippy/runs/p11/src`), `CORPUS`
(a gzippy checkout, `~/gzippy/miri/src`) and `WORK` (`~/gzippy/diff`).

## Milestone 1: `gzippy -d -p1` in Danger

```sh
RELEASE=1 STUBS=~/gzippy/m1/crates OUT=~/gzippy/m1/gzippy light 12m ~/gzippy/tool/buildbin.sh p11
light 30m bash scripts/m1-gate.sh
```

`~/gzippy/m1/crates` links every crate here, plus the `flate2` stub, which only `--analyze`
reaches. The gate builds its cases once from gzippy's test corpus:
- every file under `test_data` and `corpus/silesia_blocks`, and `silesia.tar`;
- each compressed by gzip at `-1`, `-6` and `-9`, and by gzippy at `-6 -p4` and `-1 -p1`;
- two members, trailing garbage, trailing zeros, two truncations, a bad CRC, a flipped byte, a
  bare magic, one byte, an empty file, a file that isn't gzip, and a Deflate64 stream.

For every case it compares, between gzippy built by Cargo (`REF`) and the Danger build (`OURS`):
- what `-d -c -p1` writes, by sha256, with its exit status and stderr;
- what `-d -p1 -k` leaves on disk, with its mtime and mode.
