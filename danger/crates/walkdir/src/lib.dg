use std::fmt;
use std::fs::{self, FileType, ReadDir};
use std::io;
use std::path::{Path, PathBuf};
use std::vec;

const MAX_OPEN: usize = 10;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub struct Error {
    depth: usize,
    path: Option<PathBuf>,
    error: io::Error,
}

impl Error {
    fn from_path(depth: usize, path: PathBuf, error: io::Error) -> Error {
        Error { depth, path: Some(path), error }
    }

    fn from_io(depth: usize, error: io::Error) -> Error {
        Error { depth, path: None, error }
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_ref().map(|path| path.as_path())
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn io_error(&self) -> Option<&io::Error> {
        Some(&self.error)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.path {
            None => self.error.fmt(f),
            Some(path) => write!(f, "IO error for operation on {}: {}", path.display(), self.error),
        }
    }
}

impl std::error::Error for Error {}

impl From<Error> for io::Error {
    fn from(walk: Error) -> io::Error {
        walk.error
    }
}

#[derive(Debug)]
pub struct DirEntry {
    path: PathBuf,
    file_type: FileType,
    depth: usize,
}

impl DirEntry {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn into_path(self) -> PathBuf {
        self.path
    }

    pub fn file_type(&self) -> FileType {
        self.file_type
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    fn from_path(depth: usize, path: PathBuf) -> Result<DirEntry> {
        match fs::symlink_metadata(&path) {
            Ok(metadata) => Ok(DirEntry { path, file_type: metadata.file_type(), depth }),
            Err(error) => Err(Error::from_path(depth, path, error)),
        }
    }

    fn from_entry(depth: usize, entry: &fs::DirEntry) -> Result<DirEntry> {
        let path = entry.path();
        match entry.file_type() {
            Ok(file_type) => Ok(DirEntry { path, file_type, depth }),
            Err(error) => Err(Error::from_path(depth, path, error)),
        }
    }
}

pub struct WalkDir {
    root: PathBuf,
}

impl WalkDir {
    pub fn new<P: AsRef<Path>>(root: P) -> WalkDir {
        WalkDir { root: root.as_ref().to_path_buf() }
    }
}

impl IntoIterator for WalkDir {
    type Item = Result<DirEntry>;
    type IntoIter = IntoIter;

    fn into_iter(self) -> IntoIter {
        IntoIter { start: Some(self.root), stack: Vec::new(), oldest_opened: 0, depth: 0 }
    }
}

enum Listing {
    Opened { depth: usize, entries: std::result::Result<ReadDir, Option<Error>> },
    Closed(vec::IntoIter<Result<DirEntry>>),
}

impl Listing {
    fn close(&mut self) {
        if let Listing::Opened { .. } = self {
            let remaining: Vec<Result<DirEntry>> = self.by_ref().collect();
            *self = Listing::Closed(remaining.into_iter());
        }
    }
}

impl Iterator for Listing {
    type Item = Result<DirEntry>;

    fn next(&mut self) -> Option<Result<DirEntry>> {
        match self {
            Listing::Closed(rest) => rest.next(),
            Listing::Opened { depth, entries } => match entries {
                Err(error) => error.take().map(Err),
                Ok(listing) => listing.next().map(|entry| match entry {
                    Ok(entry) => DirEntry::from_entry(*depth + 1, &entry),
                    Err(error) => Err(Error::from_io(*depth + 1, error)),
                }),
            },
        }
    }
}

pub struct IntoIter {
    start: Option<PathBuf>,
    stack: Vec<Listing>,
    oldest_opened: usize,
    depth: usize,
}

impl IntoIter {
    fn handle_entry(&mut self, entry: DirEntry) -> Result<DirEntry> {
        let is_symlink = entry.file_type.is_symlink();
        if !is_symlink && entry.file_type.is_dir() {
            self.push(&entry);
        } else if entry.depth == 0 && is_symlink {
            match fs::metadata(&entry.path) {
                Ok(metadata) if metadata.file_type().is_dir() => self.push(&entry),
                Ok(_) => {}
                Err(error) => return Err(Error::from_path(entry.depth, entry.path.clone(), error)),
            }
        }
        Ok(entry)
    }

    fn push(&mut self, entry: &DirEntry) {
        let open = self.stack.len() - self.oldest_opened;
        if open == MAX_OPEN {
            self.stack[self.oldest_opened].close();
        }
        let entries = fs::read_dir(&entry.path)
            .map_err(|error| Some(Error::from_path(self.depth, entry.path.clone(), error)));
        self.stack.push(Listing::Opened { depth: self.depth, entries });
        if open == MAX_OPEN {
            self.oldest_opened += 1;
        }
    }

    fn pop(&mut self) {
        self.stack.pop();
        self.oldest_opened = self.oldest_opened.min(self.stack.len());
    }
}

impl Iterator for IntoIter {
    type Item = Result<DirEntry>;

    fn next(&mut self) -> Option<Result<DirEntry>> {
        if let Some(start) = self.start.take() {
            return Some(DirEntry::from_path(0, start).and_then(|entry| self.handle_entry(entry)));
        }
        loop {
            self.depth = self.stack.len();
            let listing = self.stack.last_mut()?;
            match listing.next() {
                None => self.pop(),
                Some(Err(error)) => return Some(Err(error)),
                Some(Ok(entry)) => return Some(self.handle_entry(entry)),
            }
        }
    }
}
