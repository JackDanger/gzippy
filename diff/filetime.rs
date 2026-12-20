use filetime::FileTime;
use std::fs::{self, File};
use std::path::Path;

fn show(label: &str, path: &Path) {
    let meta = fs::metadata(path).expect("metadata");
    let accessed = FileTime::from_last_access_time(&meta);
    let modified = FileTime::from_last_modification_time(&meta);
    println!(
        "{label} atime {} {} {} mtime {} {} {}",
        accessed.unix_seconds(),
        accessed.nanoseconds(),
        accessed,
        modified.seconds(),
        modified.nanoseconds(),
        modified
    );
}

fn main() {
    let fixtures = std::env::args().nth(1).expect("fixture directory");
    let path = Path::new(&fixtures).join("times");
    let file = File::create(&path).expect("create");
    let cases = [
        (Some(FileTime::from_unix_time(1_000_000_000, 123_456_789)), Some(FileTime::from_unix_time(1_500_000_000, 987_654_321))),
        (None, Some(FileTime::from_unix_time(1_600_000_000, 1))),
        (Some(FileTime::from_unix_time(1_700_000_000, 0)), None),
        (None, None),
        (Some(FileTime::from_unix_time(-5, 500)), Some(FileTime::from_unix_time(-86_400, 999_999_999))),
        (Some(FileTime::from_unix_time(0, 0)), Some(FileTime::from_unix_time(4_102_444_800, 42))),
    ];
    for (index, (atime, mtime)) in cases.iter().enumerate() {
        let outcome = filetime::set_file_handle_times(&file, *atime, *mtime);
        println!("case {index} ok {}", outcome.is_ok());
        show(&format!("case {index}"), &path);
    }
    let meta = fs::metadata(&path).expect("metadata");
    let source = FileTime::from_last_modification_time(&meta);
    println!("eq {} {}", source == FileTime::from_unix_time(source.unix_seconds(), source.nanoseconds()), source < FileTime::from_unix_time(source.unix_seconds() + 1, 0));
    let read_only = File::open(&path).expect("open read-only");
    let outcome = filetime::set_file_handle_times(&read_only, None, Some(FileTime::from_unix_time(7, 7)));
    println!("read-only handle ok {}", outcome.is_ok());
    show("read-only handle", &path);
}
