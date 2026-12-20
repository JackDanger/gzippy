use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const UNKNOWN: usize = 0;
const NO_QUOTA: usize = 1;

static CGROUP_CPUS: AtomicUsize = AtomicUsize::new(UNKNOWN);

pub fn get() -> usize {
    match cgroup_cpus() {
        Some(count) => count,
        None => logical_cpus(),
    }
}

pub fn get_physical() -> usize {
    let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") else {
        return get();
    };
    let mut cores_by_package: Vec<(u32, usize)> = Vec::new();
    let mut package: u32 = 0;
    let mut cores: usize = 0;
    let mut seen = 0;
    for line in cpuinfo.lines() {
        let mut parts = line.split(':');
        let (Some(key), Some(value)) = (parts.next(), parts.next()) else {
            continue;
        };
        let (key, value) = (key.trim(), value.trim());
        if key == "physical id" {
            match value.parse() {
                Ok(parsed) => package = parsed,
                Err(_) => break,
            }
            seen += 1;
        }
        if key == "cpu cores" {
            match value.parse() {
                Ok(parsed) => cores = parsed,
                Err(_) => break,
            }
            seen += 1;
        }
        if seen == 2 {
            match cores_by_package.iter_mut().find(|(id, _)| *id == package) {
                Some(entry) => entry.1 = cores,
                None => cores_by_package.push((package, cores)),
            }
            seen = 0;
        }
    }
    let count: usize = cores_by_package.iter().map(|(_, cores)| cores).sum();
    if count == 0 {
        get()
    } else {
        count
    }
}

fn logical_cpus() -> usize {
    match std::thread::available_parallelism() {
        Ok(count) => count.get(),
        Err(_) => online_cpus().unwrap_or(1),
    }
}

fn online_cpus() -> Option<usize> {
    let online = fs::read_to_string("/sys/devices/system/cpu/online").ok()?;
    let mut count = 0;
    for range in online.trim().split(',') {
        let mut ends = range.split('-');
        let first: usize = ends.next()?.parse().ok()?;
        let last: usize = match ends.next() {
            Some(last) => last.parse().ok()?,
            None => first,
        };
        count += last.checked_sub(first)? + 1;
    }
    if count < 1 {
        None
    } else {
        Some(count)
    }
}

fn cgroup_cpus() -> Option<usize> {
    let mut cached = CGROUP_CPUS.load(Ordering::Acquire);
    if cached == UNKNOWN {
        cached = match cgroup_quota() {
            Some(quota) if quota > 0 => quota.min(logical_cpus()) + NO_QUOTA,
            _ => NO_QUOTA,
        };
        CGROUP_CPUS.store(cached, Ordering::Release);
    }
    if cached == NO_QUOTA {
        None
    } else {
        Some(cached - NO_QUOTA)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Version {
    One,
    Two,
}

fn cgroup_quota() -> Option<usize> {
    let (version, base) = cpu_subsystem(&fs::read_to_string("/proc/self/cgroup").ok()?)?;
    let (root, mount_point) = cpu_mount(&fs::read_to_string("/proc/self/mountinfo").ok()?, version)?;
    let relative = Path::new(&base).strip_prefix(&root).ok()?;
    let mut directory = PathBuf::from(mount_point);
    directory.push(relative);
    let (quota, period) = match version {
        Version::One => (parameter(&directory, "cpu.cfs_quota_us")?, parameter(&directory, "cpu.cfs_period_us")?),
        Version::Two => {
            let max = fs::read_to_string(directory.join("cpu.max")).ok()?;
            let mut fields = max.lines().next()?.split(' ');
            let quota: usize = fields.next()?.parse().ok()?;
            let period: usize = fields.next()?.parse().ok()?;
            (quota, period)
        }
    };
    if period == 0 {
        return None;
    }
    Some(quota.div_ceil(period))
}

fn parameter(directory: &Path, name: &str) -> Option<usize> {
    fs::read_to_string(directory.join(name)).ok()?.trim().parse().ok()
}

fn cpu_subsystem(cgroup: &str) -> Option<(Version, String)> {
    let mut found: Option<(Version, String)> = None;
    for line in cgroup.lines() {
        let mut fields = line.split(':');
        let Some(subsystems) = fields.nth(1) else {
            continue;
        };
        let version = if subsystems.is_empty() { Version::Two } else { Version::One };
        if version == Version::One && !subsystems.split(',').any(|name| name == "cpu") {
            continue;
        }
        let Some(path) = fields.next() else {
            continue;
        };
        if found.is_some() && version == Version::Two {
            continue;
        }
        found = Some((version, path.to_string()));
    }
    found
}

fn cpu_mount(mountinfo: &str, version: Version) -> Option<(String, String)> {
    for line in mountinfo.lines() {
        let mut fields = line.split(' ');
        let (Some(root), Some(mount_point)) = (fields.nth(3), fields.next()) else {
            continue;
        };
        if !fields.any(|field| field == "-") {
            continue;
        }
        let kind = match fields.next() {
            Some("cgroup") => Version::One,
            Some("cgroup2") => Version::Two,
            _ => continue,
        };
        if kind == Version::One {
            let Some(options) = fields.nth(1) else {
                continue;
            };
            if !options.split(',').any(|option| option == "cpu") {
                continue;
            }
        }
        if kind == version {
            return Some((root.to_string(), mount_point.to_string()));
        }
    }
    None
}
