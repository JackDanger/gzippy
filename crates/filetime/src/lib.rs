use std::fmt;
use std::fs::{File, FileTimes, Metadata};
use std::io;
use std::os::unix::fs::MetadataExt;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FileTime {
    seconds: i64,
    nanos: u32,
}

impl FileTime {
    pub fn zero() -> FileTime {
        FileTime { seconds: 0, nanos: 0 }
    }

    pub fn from_unix_time(seconds: i64, nanos: u32) -> FileTime {
        FileTime { seconds, nanos }
    }

    pub fn from_last_modification_time(meta: &Metadata) -> FileTime {
        FileTime { seconds: meta.mtime(), nanos: meta.mtime_nsec() as u32 }
    }

    pub fn from_last_access_time(meta: &Metadata) -> FileTime {
        FileTime { seconds: meta.atime(), nanos: meta.atime_nsec() as u32 }
    }

    pub fn seconds(&self) -> i64 {
        self.seconds
    }

    pub fn unix_seconds(&self) -> i64 {
        self.seconds
    }

    pub fn nanoseconds(&self) -> u32 {
        self.nanos
    }

    fn system_time(self) -> SystemTime {
        let whole = Duration::from_secs(self.seconds.unsigned_abs());
        let since = if self.seconds < 0 { UNIX_EPOCH - whole } else { UNIX_EPOCH + whole };
        since + Duration::from_nanos(self.nanos as u64)
    }
}

impl fmt::Display for FileTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{:09}s", self.seconds, self.nanos)
    }
}

pub fn set_file_handle_times(file: &File, atime: Option<FileTime>, mtime: Option<FileTime>) -> io::Result<()> {
    if atime.is_none() && mtime.is_none() {
        return Ok(());
    }
    let mut times = FileTimes::new();
    if let Some(atime) = atime {
        times = times.set_accessed(atime.system_time());
    }
    if let Some(mtime) = mtime {
        times = times.set_modified(mtime.system_time());
    }
    file.set_times(times)
}
