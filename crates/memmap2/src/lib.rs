use std::fs::File;
use std::io;
use std::ops::Deref;
use std::os::fd::AsRawFd;
use std::os::linux;

const NO_SUCH_DEVICE: i32 = 19;
const PERMISSION_DENIED: i32 = 13;
const ACCESS_MODE: isize = 3;
const WRITE_ONLY: isize = 1;
const READ_CHUNK: usize = 1 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Advice {
    Normal,
    Random,
    Sequential,
    WillNeed,
}

pub struct Mmap {
    bytes: Vec<u8>,
}

impl Mmap {
    pub unsafe fn map(file: &File) -> io::Result<Mmap> {
        MmapOptions::new().map(file)
    }

    pub fn advise(&self, advice: Advice) -> io::Result<()> {
        let _ = advice;
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

impl Deref for Mmap {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

impl AsRef<[u8]> for Mmap {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MmapOptions {
    len: Option<usize>,
}

impl MmapOptions {
    pub fn new() -> MmapOptions {
        MmapOptions { len: None }
    }

    pub fn len(&mut self, len: usize) -> &mut MmapOptions {
        self.len = Some(len);
        self
    }

    pub unsafe fn map(&self, file: &File) -> io::Result<Mmap> {
        let metadata = file.metadata()?;
        let descriptor = file.as_raw_fd() as u32;
        if !metadata.is_file() {
            return Err(io::Error::from_raw_os_error(NO_SUCH_DEVICE));
        }
        let mode = checked(linux::fcntl_getfl(descriptor, 3))?;
        if mode as isize & ACCESS_MODE == WRITE_ONLY {
            return Err(io::Error::from_raw_os_error(PERMISSION_DENIED));
        }
        let file_len = metadata.len() as usize;
        let len = self.len.unwrap_or(file_len);
        let mut bytes = vec![0u8; len];
        let readable = len.min(file_len);
        let mut filled = 0;
        while filled < readable {
            let end = readable.min(filled + READ_CHUNK);
            let got = checked(linux::pread64(descriptor, &mut bytes[filled..end], filled))?;
            if got == 0 {
                break;
            }
            filled += got;
        }
        Ok(Mmap { bytes })
    }
}

fn checked(answer: isize) -> io::Result<usize> {
    if (-4095..0).contains(&answer) {
        Err(io::Error::from_raw_os_error(-answer as i32))
    } else {
        Ok(answer as usize)
    }
}
