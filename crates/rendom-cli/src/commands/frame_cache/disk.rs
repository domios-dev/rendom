use super::raster::{Pixels, Raster};
use rendom_core::Digest;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

const MAGIC: &[u8; 8] = b"RENFCHE1";
const HEADER_BYTES: usize = 8 + 32 + 1 + 4 + 4 + 4;
pub const MIN_FREE: u64 = 40_000_000_000;
pub const DEFAULT_DISK: u64 = 20_000_000_000;
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

/// Eviction order on disk: lowest variants are evicted first.
/// Full quick frames go first, then full final frames (while the 20 GB limit lasts),
/// while showing forms of the whole shot and tiny previews stay kept.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Kind {
    Quick,
    Final,
    ShowingQuick,
    ShowingFinal,
    Preview,
}

impl Kind {
    pub fn full(final_ready: bool) -> Self {
        if final_ready {
            Self::Final
        } else {
            Self::Quick
        }
    }

    pub fn showing(final_ready: bool) -> Self {
        if final_ready {
            Self::ShowingFinal
        } else {
            Self::ShowingQuick
        }
    }

    pub fn is_showing(self) -> bool {
        matches!(self, Self::ShowingQuick | Self::ShowingFinal)
    }

    pub fn is_full(self) -> bool {
        matches!(self, Self::Quick | Self::Final)
    }

    fn extension(self) -> &'static str {
        match self {
            Self::Quick => "quick",
            Self::Final => rendom_render::Quality::FILM,
            Self::ShowingQuick => "show",
            Self::ShowingFinal => "showf",
            Self::Preview => "preview",
        }
    }

    fn from_extension(name: &str) -> Option<Self> {
        match name {
            "quick" => Some(Self::Quick),
            "show" => Some(Self::ShowingQuick),
            "showf" => Some(Self::ShowingFinal),
            "preview" => Some(Self::Preview),
            other if other == rendom_render::Quality::FILM => Some(Self::Final),
            _ => None,
        }
    }

    fn accepts_pixels(self, pixels: Pixels) -> bool {
        match self {
            Self::Preview => pixels == Pixels::Rgb8,
            Self::ShowingQuick | Self::ShowingFinal => pixels == Pixels::Rgba8,
            Self::Quick | Self::Final => matches!(pixels, Pixels::Rgba8 | Pixels::Rgba16),
        }
    }
}

#[derive(Clone, Default)]
pub struct Inventory {
    files: BTreeMap<(Digest, Kind), u64>,
}

impl Inventory {
    pub fn contains(&self, key: Digest, kind: Kind) -> bool {
        self.files.contains_key(&(key, kind))
    }

    pub fn remove(&mut self, key: Digest, kind: Kind) {
        self.files.remove(&(key, kind));
    }

    pub fn level(&self, preview: bool, limit: u64) -> Value {
        if preview {
            let (frames, bytes) = self
                .files
                .iter()
                .filter(|((_, kind), _)| *kind == Kind::Preview)
                .fold((0u64, 0u64), |(n, bytes), (_, len)| (n + 1, bytes + len));
            return json!({"frames": frames, "bytes": bytes, "limit_bytes": limit});
        }
        let mut full_frames = 0u64;
        let mut full_bytes = 0u64;
        let mut showing_frames = 0u64;
        let mut showing_bytes = 0u64;
        let mut unique = std::collections::BTreeSet::new();
        for ((key, kind), len) in &self.files {
            if kind.is_full() {
                full_frames += 1;
                full_bytes += len;
                unique.insert(*key);
            } else if kind.is_showing() {
                showing_frames += 1;
                showing_bytes += len;
                unique.insert(*key);
            }
        }
        json!({
            "frames": unique.len(),
            "bytes": full_bytes + showing_bytes,
            "limit_bytes": limit,
            "showing_frames": showing_frames,
            "showing_bytes": showing_bytes,
            "full_frames": full_frames,
            "full_bytes": full_bytes,
        })
    }
}

struct Entry {
    path: PathBuf,
    key: Digest,
    kind: Kind,
    bytes: u64,
    modified: SystemTime,
}

#[derive(Clone)]
pub struct Disk {
    pub root: PathBuf,
    pub limit: u64,
}

impl Disk {
    fn scene_dir(&self, scene: Digest) -> PathBuf {
        self.root.join(scene.to_string())
    }

    fn file(&self, scene: Digest, key: Digest, kind: Kind) -> PathBuf {
        self.scene_dir(scene)
            .join(format!("{key}.{}", kind.extension()))
    }

    fn entries(&self, scene: Option<Digest>) -> io::Result<Vec<Entry>> {
        let mut entries = Vec::new();
        if let Some(scene) = scene {
            self.scan(&self.scene_dir(scene), &mut entries)?;
        } else {
            for dir in children(&self.root)? {
                let dir = dir?;
                if dir.file_type()?.is_dir() && digest_name(&dir.file_name()) {
                    self.scan(&dir.path(), &mut entries)?;
                }
            }
        }
        Ok(entries)
    }

    fn scan(&self, dir: &Path, entries: &mut Vec<Entry>) -> io::Result<()> {
        if fs::symlink_metadata(dir).is_ok_and(|m| !m.file_type().is_dir()) {
            return Ok(());
        }
        for file in children(dir)? {
            let file = file?;
            if !file.file_type()?.is_file() {
                continue;
            }
            let path = file.path();
            let Some(kind) = path
                .extension()
                .and_then(|s| Kind::from_extension(s.to_str()?))
            else {
                continue;
            };
            let Some(key) = path.file_stem().and_then(|name| digest(name.to_str()?)) else {
                continue;
            };
            let meta = file.metadata()?;
            entries.push(Entry {
                path,
                key,
                kind,
                bytes: meta.len(),
                modified: meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
            });
        }
        Ok(())
    }

    pub fn inventory(&self, scene: Digest) -> io::Result<Inventory> {
        Ok(Inventory {
            files: self
                .entries(Some(scene))?
                .into_iter()
                .map(|entry| ((entry.key, entry.kind), entry.bytes))
                .collect(),
        })
    }

    pub fn show(
        &self,
        scene: Option<Digest>,
        older: Option<Duration>,
        clear: bool,
    ) -> io::Result<Value> {
        let _guard = if clear { Some(self.lock_wait()?) } else { None };
        let now = SystemTime::now();
        let mut frames = 0u64;
        let mut showing_frames = 0u64;
        let mut full_frames = 0u64;
        let mut previews = 0u64;
        let mut bytes = 0u64;
        for entry in self.entries(scene)? {
            if older.is_some_and(|age| now.duration_since(entry.modified).unwrap_or_default() < age)
            {
                continue;
            }
            if clear {
                fs::remove_file(&entry.path)?;
                if let Some(parent) = entry.path.parent() {
                    let _ = fs::remove_dir(parent);
                }
            }
            if entry.kind == Kind::Preview {
                previews += 1;
            } else {
                frames += 1;
                if entry.kind.is_showing() {
                    showing_frames += 1;
                } else {
                    full_frames += 1;
                }
            }
            bytes += entry.bytes;
        }
        Ok(json!({
            "path": self.root, "frames": frames, "full_frames": full_frames,
            "showing_frames": showing_frames, "previews": previews, "bytes": bytes,
            "limit_bytes": self.limit, "minimum_free_bytes": MIN_FREE,
            "free_bytes": available_space_near(&self.root),
        }))
    }

    fn lock_file(&self) -> io::Result<File> {
        fs::create_dir_all(&self.root)?;
        OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(self.root.join("cache.lock"))
    }

    fn lock(&self) -> io::Result<File> {
        let lock = self.lock_file()?;
        lock.try_lock()
            .map_err(|error| io::Error::new(io::ErrorKind::WouldBlock, error))?;
        Ok(lock)
    }

    fn lock_wait(&self) -> io::Result<File> {
        let lock = self.lock_file()?;
        lock.lock()?;
        Ok(lock)
    }

    pub fn read(&self, scene: Digest, key: Digest, kind: Kind) -> Option<Raster> {
        let path = self.file(scene, key, kind);
        let file = File::open(&path).ok()?;
        match read_raster(file, key, kind) {
            Ok(raster) => Some(raster),
            Err(error) => {
                if error.kind() == io::ErrorKind::InvalidData
                    || error.kind() == io::ErrorKind::UnexpectedEof
                {
                    // Another process may have replaced the entry since our read.
                    if let Ok(_guard) = self.lock()
                        && let Ok(current) = File::open(&path)
                        && read_raster(current, key, kind).is_err_and(|e| {
                            matches!(
                                e.kind(),
                                io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
                            )
                        })
                    {
                        let _ = fs::remove_file(&path);
                    }
                }
                None
            }
        }
    }

    pub fn write(&self, scene: Digest, key: Digest, kind: Kind, raster: &Raster) -> io::Result<()> {
        self.write_with_space(scene, key, kind, raster, true, |path| {
            fs2::available_space(path)
        })
    }

    pub(crate) fn write_playback(
        &self,
        scene: Digest,
        key: Digest,
        kind: Kind,
        raster: &Raster,
    ) -> io::Result<()> {
        // Playback entries are regenerable. Publish a complete file atomically
        // and let the OS flush it instead of forcing the volume on window close.
        self.write_with_space(scene, key, kind, raster, false, |path| {
            fs2::available_space(path)
        })
    }

    fn write_with_space(
        &self,
        scene: Digest,
        key: Digest,
        kind: Kind,
        raster: &Raster,
        sync_to_disk: bool,
        free_space: impl Fn(&Path) -> io::Result<u64>,
    ) -> io::Result<()> {
        let bytes = (HEADER_BYTES + raster.data.len()) as u64;
        if bytes > self.limit || !kind.accepts_pixels(raster.pixels) {
            return Ok(());
        }
        let _guard = self.lock_wait()?;
        let path = self.file(scene, key, kind);
        let existing_bytes = fs::metadata(&path).ok().map(|meta| meta.len());
        if let Some(old_len) = existing_bytes {
            // Full frames and previews for a digest are immutable; showing forms are replaced
            // when the window grows and requests a larger showing size.
            if !kind.is_showing() || old_len >= bytes {
                return Ok(());
            }
        }
        let extra = bytes.saturating_sub(existing_bytes.unwrap_or(0));
        if free_space(&self.root)? < MIN_FREE + bytes {
            return Ok(());
        }
        let mut entries = self.entries(None)?;
        let mut used: u64 = entries.iter().map(|entry| entry.bytes).sum();
        entries.sort_by_key(|entry| (entry.kind, entry.modified));
        for victim in entries {
            if used <= self.limit - extra {
                break;
            }
            if victim.path == path {
                continue;
            }
            // Prefer keeping showing forms and tiny previews over full forms, and
            // never let a preview push out a full Final or showing frame.
            if victim.kind > kind || (kind == Kind::Preview && victim.kind != Kind::Quick) {
                return Ok(());
            }
            fs::remove_file(&victim.path)?;
            used -= victim.bytes;
        }
        let dir = self.scene_dir(scene);
        fs::create_dir_all(&dir)?;
        if !dir.canonicalize()?.starts_with(self.root.canonicalize()?) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "cache scene directory leaves the cache",
            ));
        }
        // A killed writer can leave one temporary file. No other writer owns this directory now.
        let temp = dir.join(format!(
            ".frame-{}-{}.tmp",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        for old in fs::read_dir(&dir)? {
            let old = old?;
            if old.file_type()?.is_file()
                && old
                    .file_name()
                    .to_str()
                    .is_some_and(|name| name.starts_with(".frame-") && name.ends_with(".tmp"))
            {
                fs::remove_file(old.path())?;
            }
        }
        let result = (|| {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp)?;
            write_raster(&mut file, key, raster)?;
            if sync_to_disk {
                file.sync_all()?;
            }
            drop(file);
            fs::rename(&temp, path)
        })();
        if result.is_err() {
            let _ = fs::remove_file(temp);
        }
        result
    }
}

fn available_space_near(path: &Path) -> Option<u64> {
    let mut probe = Some(path);
    while let Some(dir) = probe {
        if dir.exists() {
            return fs2::available_space(dir).ok();
        }
        probe = dir.parent();
    }
    None
}

fn children(path: &Path) -> io::Result<impl Iterator<Item = io::Result<fs::DirEntry>>> {
    match fs::read_dir(path) {
        Ok(entries) => Ok(Some(entries).into_iter().flatten()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None.into_iter().flatten()),
        Err(error) => Err(error),
    }
}

fn digest_name(name: &std::ffi::OsStr) -> bool {
    name.to_str().and_then(digest).is_some()
}

fn digest(value: &str) -> Option<Digest> {
    (value.len() == 64)
        .then(|| Digest::try_from(value.to_owned()).ok())
        .flatten()
}

fn write_raster(file: &mut File, key: Digest, raster: &Raster) -> io::Result<()> {
    let mut header = [0; HEADER_BYTES];
    header[..8].copy_from_slice(MAGIC);
    header[8..40].copy_from_slice(&key.0);
    header[40] = raster.pixels.code();
    header[41..45].copy_from_slice(&raster.size[0].to_le_bytes());
    header[45..49].copy_from_slice(&raster.size[1].to_le_bytes());
    let checksum = checksum(&header[..49], &raster.data);
    header[49..].copy_from_slice(&checksum.to_le_bytes());
    file.write_all(&header)?;
    file.write_all(&raster.data)
}

fn read_raster(mut file: File, key: Digest, kind: Kind) -> io::Result<Raster> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "damaged cache frame");
    let mut header = [0; HEADER_BYTES];
    file.read_exact(&mut header)?;
    if &header[..8] != MAGIC || header[8..40] != key.0 {
        return Err(invalid());
    }
    let pixels = Pixels::from_code(header[40]).ok_or_else(invalid)?;
    let size = [
        u32::from_le_bytes(header[41..45].try_into().unwrap()),
        u32::from_le_bytes(header[45..49].try_into().unwrap()),
    ];
    let len = pixels.length(size).ok_or_else(invalid)?;
    if !kind.accepts_pixels(pixels) || file.metadata()?.len() != (HEADER_BYTES + len) as u64 {
        return Err(invalid());
    }
    let mut data = Vec::with_capacity(len);
    file.take(len as u64 + 1).read_to_end(&mut data)?;
    let expected = u32::from_le_bytes(header[49..].try_into().unwrap());
    if checksum(&header[..49], &data) != expected {
        return Err(invalid());
    }
    Raster::new(size, pixels, data)
}

fn checksum(header: &[u8], data: &[u8]) -> u32 {
    let mut sum = crc32fast::Hasher::new();
    sum.update(header);
    sum.update(data);
    sum.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raster() -> Raster {
        Raster::new([2, 1], Pixels::Rgba16, (0..16).collect()).unwrap()
    }

    fn key(value: u8) -> Digest {
        Digest::of(&[value])
    }

    fn ample(_: &Path) -> io::Result<u64> {
        Ok(MIN_FREE + 1024 * 1024)
    }

    #[test]
    fn cache_damaged_and_moved_frames_miss() {
        let root = tempfile::tempdir().unwrap();
        let disk = Disk {
            root: root.path().to_path_buf(),
            limit: 1_000,
        };
        let raster = raster();
        disk.write_with_space(key(1), key(2), Kind::Final, &raster, true, ample)
            .unwrap();
        assert_eq!(
            &*disk.read(key(1), key(2), Kind::Final).unwrap().data,
            &*raster.data
        );
        let source = disk.file(key(1), key(2), Kind::Final);
        let wrong_key = disk.file(key(1), key(3), Kind::Final);
        fs::copy(&source, &wrong_key).unwrap();
        assert!(disk.read(key(1), key(3), Kind::Final).is_none());
        assert!(!wrong_key.exists());
        let mut bytes = fs::read(&source).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&source, bytes).unwrap();
        assert!(disk.read(key(1), key(2), Kind::Final).is_none());
        assert!(!source.exists());
    }

    #[test]
    fn cache_keeps_the_limit_and_final_frames_and_skips_a_full_drive() {
        let root = tempfile::tempdir().unwrap();
        let disk = Disk {
            root: root.path().to_path_buf(),
            limit: 2 * (HEADER_BYTES as u64 + 16),
        };
        let raster = raster();
        let scene = key(1);
        disk.write_with_space(scene, key(2), Kind::Final, &raster, true, ample)
            .unwrap();
        disk.write_with_space(scene, key(3), Kind::Quick, &raster, true, ample)
            .unwrap();
        disk.write_with_space(scene, key(4), Kind::Final, &raster, true, ample)
            .unwrap();
        assert!(disk.read(scene, key(3), Kind::Quick).is_none());
        assert!(disk.read(scene, key(2), Kind::Final).is_some());
        assert!(disk.read(scene, key(4), Kind::Final).is_some());
        disk.write_with_space(scene, key(5), Kind::Final, &raster, true, |_| Ok(MIN_FREE))
            .unwrap();
        assert!(disk.read(scene, key(5), Kind::Final).is_none());
        assert_eq!(
            disk.show(Some(scene), Some(Duration::from_secs(86_400)), true)
                .unwrap()["frames"],
            0
        );
        let shown = disk.show(Some(scene), None, false).unwrap();
        assert_eq!(shown["frames"], 2);
        assert_eq!(shown["bytes"], disk.limit);
        assert_eq!(disk.show(Some(scene), None, true).unwrap()["frames"], 2);
        assert_eq!(disk.show(Some(scene), None, false).unwrap()["bytes"], 0);
    }

    #[test]
    fn cache_disk_keeps_showing_forms_over_full_and_replaces_when_window_grows() {
        let root = tempfile::tempdir().unwrap();
        let full = Raster::new([2, 2], Pixels::Rgba16, vec![7u8; 32]).unwrap();
        let small_show = Raster::new([1, 1], Pixels::Rgba8, vec![1, 2, 3, 255]).unwrap();
        let bigger_show = Raster::new([2, 1], Pixels::Rgba8, vec![1, 2, 3, 255, 4, 5, 6, 255]).unwrap();
        let full_len = HEADER_BYTES as u64 + 32;
        let small_len = HEADER_BYTES as u64 + 4;
        let bigger_len = HEADER_BYTES as u64 + 8;
        let disk = Disk {
            root: root.path().to_path_buf(),
            limit: full_len + bigger_len,
        };
        let scene = key(9);
        // Write a Full Final frame and a Showing frame.
        disk.write_with_space(scene, key(1), Kind::Final, &full, true, ample)
            .unwrap();
        disk.write_with_space(scene, key(1), Kind::ShowingFinal, &small_show, true, ample)
            .unwrap();
        // A second Full Final frame must NOT evict the Showing form!
        disk.write_with_space(scene, key(2), Kind::Final, &full, true, ample)
            .unwrap();
        assert!(disk.read(scene, key(1), Kind::ShowingFinal).is_some());
        assert_eq!(disk.read(scene, key(1), Kind::ShowingFinal).unwrap().size, [1, 1]);
        assert!(disk.read(scene, key(1), Kind::Final).is_none());
        assert!(disk.read(scene, key(2), Kind::Final).is_some());
        // Growing the window replaces the smaller Showing form atomically.
        disk.write_with_space(scene, key(1), Kind::ShowingFinal, &bigger_show, true, ample)
            .unwrap();
        assert_eq!(disk.read(scene, key(1), Kind::ShowingFinal).unwrap().size, [2, 1]);
        // Adding a Showing form evicts Full forms when disk is tight.
        let tight = Disk {
            root: root.path().to_path_buf(),
            limit: bigger_len + small_len,
        };
        tight
            .write_with_space(scene, key(2), Kind::ShowingFinal, &small_show, true, ample)
            .unwrap();
        assert!(tight.read(scene, key(2), Kind::Final).is_none());
        assert!(tight.read(scene, key(1), Kind::ShowingFinal).is_some());
        assert!(tight.read(scene, key(2), Kind::ShowingFinal).is_some());
    }
}
