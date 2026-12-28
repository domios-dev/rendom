use super::disk::{DEFAULT_DISK, Disk};
use rendom_core::Digest;
use serde_json::{Value, json};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Default)]
pub struct Settings {
    pub path: Option<PathBuf>,
    pub disk_bytes: Option<u64>,
    pub memory_bytes: Option<u64>,
}

impl Settings {
    pub fn file() -> PathBuf {
        std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("XDG_CONFIG_HOME"))
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|path| PathBuf::from(path).join(".config")))
            .unwrap_or_else(std::env::temp_dir)
            .join("rendom")
            .join("frame-cache.json")
    }

    pub fn read() -> io::Result<Self> {
        let bytes = match fs::read(Self::file()) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(error) => return Err(error),
        };
        let value: Value = serde_json::from_slice(&bytes)?;
        Ok(Self {
            path: value["path"].as_str().map(PathBuf::from),
            disk_bytes: value["disk_bytes"].as_u64(),
            memory_bytes: value["memory_bytes"].as_u64(),
        })
    }

    pub fn write(&self) -> io::Result<()> {
        let file = Self::file();
        if let Some(dir) = file.parent() {
            fs::create_dir_all(dir)?;
        }
        let bytes = serde_json::to_vec_pretty(&json!({
            "path": self.path, "disk_bytes": self.disk_bytes, "memory_bytes": self.memory_bytes
        }))?;
        rendom_store::atomic_write(&file, &bytes).map_err(io::Error::other)
    }

    pub fn disk(&self) -> Disk {
        let base = std::env::var_os("RENDOM_FRAME_CACHE_DIR")
            .map(PathBuf::from)
            .or_else(|| self.path.clone())
            .filter(|path| path.is_absolute())
            .unwrap_or_else(|| {
                if cfg!(windows) && Path::new("B:/").is_dir() {
                    PathBuf::from("B:/rendom-cache")
                } else {
                    Self::file().with_file_name("cache")
                }
            });
        Disk {
            root: base.join("frames-v1"),
            limit: env_bytes("RENDOM_FRAME_CACHE_DISK_BYTES")
                .or(self.disk_bytes)
                .unwrap_or(DEFAULT_DISK),
        }
    }

    pub fn memory_limit(&self) -> u64 {
        env_bytes("RENDOM_FRAME_CACHE_MEMORY_BYTES")
            .or(self.memory_bytes)
            .unwrap_or_else(|| free_memory() / 4)
    }
}

fn env_bytes(name: &str) -> Option<u64> {
    std::env::var(name).ok()?.parse().ok()
}

pub fn scene_id(path: &Path) -> io::Result<Digest> {
    let path = path.canonicalize()?;
    Ok(Digest::of(path.as_os_str().as_encoded_bytes()))
}

pub fn disk_for_scene(disk: Disk, scene: &Path) -> Option<(Disk, Digest)> {
    let scene_key = scene_id(scene).ok()?;
    let folder = scene.canonicalize().ok()?.parent()?.to_path_buf();
    // Resolve the closest existing ancestor so a junction cannot hide the scene folder.
    let mut existing = disk.root.as_path();
    while !existing.exists() {
        existing = existing.parent()?;
    }
    let root = existing
        .canonicalize()
        .ok()?
        .join(disk.root.strip_prefix(existing).ok()?);
    if root.starts_with(folder) {
        return None;
    }
    Some((Disk { root, ..disk }, scene_key))
}

#[cfg(windows)]
fn free_memory() -> u64 {
    #[repr(C)]
    struct MemoryStatus {
        length: u32,
        load: u32,
        total_physical: u64,
        available_physical: u64,
        total_page_file: u64,
        available_page_file: u64,
        total_virtual: u64,
        available_virtual: u64,
        reserved: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
    }
    let mut status = MemoryStatus {
        length: size_of::<MemoryStatus>() as u32,
        load: 0,
        total_physical: 0,
        available_physical: 0,
        total_page_file: 0,
        available_page_file: 0,
        total_virtual: 0,
        available_virtual: 0,
        reserved: 0,
    };
    // SAFETY: this is a writable MEMORYSTATUSEX with its length set.
    if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
        status.available_physical
    } else {
        0
    }
}

#[cfg(not(windows))]
fn free_memory() -> u64 {
    fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| {
            text.lines().find_map(|line| {
                line.strip_prefix("MemAvailable:")?
                    .split_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()
            })
        })
        .unwrap_or(0)
        .saturating_mul(1024)
}
