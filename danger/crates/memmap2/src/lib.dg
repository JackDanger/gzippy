use std::fs::{self, File, Hint, Mapping};
use std::io;
use std::ops::Deref;

const NO_SUCH_DEVICE: i32 = 19;
const INVALID_ARGUMENT: i32 = 22;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Advice {
    Normal,
    Random,
    Sequential,
    WillNeed,
}

pub struct Mmap {
    mapping: Mapping,
    len: usize,
}

impl Mmap {
    pub unsafe fn map(file: &File) -> io::Result<Mmap> {
        MmapOptions::new().map(file)
    }

    pub fn advise(&self, advice: Advice) -> io::Result<()> {
        let hint = match advice {
            Advice::Sequential => Hint::Sequential,
            Advice::WillNeed => Hint::WillNeed,
            Advice::Normal | Advice::Random => return Ok(()),
        };
        self.mapping.advise(0, self.len, hint);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Deref for Mmap {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.mapping.as_bytes()[..self.len]
    }
}

impl AsRef<[u8]> for Mmap {
    fn as_ref(&self) -> &[u8] {
        &self.mapping.as_bytes()[..self.len]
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
        if !metadata.is_file() {
            return Err(io::Error::from_raw_os_error(NO_SUCH_DEVICE));
        }
        if self.len.is_some_and(|len| len as u64 > metadata.len()) {
            return Err(io::Error::from_raw_os_error(INVALID_ARGUMENT));
        }
        let mapping = fs::map_file(file.try_clone()?)?;
        let len = self.len.unwrap_or(mapping.len());
        Ok(Mmap { mapping, len })
    }
}
