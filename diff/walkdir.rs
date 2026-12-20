use walkdir::WalkDir;

fn kind(file_type: std::fs::FileType) -> &'static str {
    if file_type.is_symlink() {
        "link"
    } else if file_type.is_dir() {
        "dir"
    } else if file_type.is_file() {
        "file"
    } else {
        "other"
    }
}

fn main() {
    for root in std::env::args().skip(1) {
        println!("walk {root}");
        for entry in WalkDir::new(&root) {
            match entry {
                Ok(entry) => println!("  {} {} {}", entry.depth(), kind(entry.file_type()), entry.path().display()),
                Err(error) => println!(
                    "  error depth {} path {:?} os {:?}: {}",
                    error.depth(),
                    error.path().map(|path| path.display().to_string()),
                    error.io_error().and_then(|io| io.raw_os_error()),
                    error
                ),
            }
        }
    }
}
