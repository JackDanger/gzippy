#[derive(Clone, Copy, Debug)]
pub struct Compression(u32);

impl Compression {
    pub fn new(level: u32) -> Compression {
        Compression(level)
    }
    pub fn fast() -> Compression {
        Compression(1)
    }
    pub fn best() -> Compression {
        Compression(9)
    }
    pub fn level(&self) -> u32 {
        self.0
    }
}

impl Default for Compression {
    fn default() -> Compression {
        Compression(6)
    }
}

fn unavailable() -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::Unsupported, "zlib is not in the Danger build of gzippy")
}

pub mod read {
    use std::io::{self, Read};

    macro_rules! decoder {
        ($name:ident) => {
            pub struct $name<R> {
                inner: R,
            }
            impl<R: Read> $name<R> {
                pub fn new(inner: R) -> $name<R> {
                    $name { inner }
                }
                pub fn into_inner(self) -> R {
                    self.inner
                }
            }
            impl<R: Read> Read for $name<R> {
                fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                    let _ = (&mut self.inner, buf);
                    Err(super::unavailable())
                }
            }
        };
    }

    decoder!(GzDecoder);
    decoder!(MultiGzDecoder);
    decoder!(ZlibDecoder);
    decoder!(DeflateDecoder);
}

pub mod write {
    use super::Compression;
    use std::io::{self, Write};

    macro_rules! encoder {
        ($name:ident) => {
            pub struct $name<W: Write> {
                inner: W,
                level: Compression,
            }
            impl<W: Write> $name<W> {
                pub fn new(inner: W, level: Compression) -> $name<W> {
                    $name { inner, level }
                }
                pub fn finish(self) -> io::Result<W> {
                    let _ = self.level;
                    Ok(self.inner)
                }
            }
            impl<W: Write> Write for $name<W> {
                fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                    let _ = (&mut self.inner, buf);
                    Err(super::unavailable())
                }
                fn flush(&mut self) -> io::Result<()> {
                    self.inner.flush()
                }
            }
        };
    }

    encoder!(GzEncoder);
    encoder!(ZlibEncoder);
    encoder!(DeflateEncoder);
}
