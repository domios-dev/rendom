use super::disk::{Disk, Inventory, Kind, real_free_space};
use super::raster::{Pixels, Raster};
use rendom_core::Digest;
use rendom_image::{ColorSpace, Frame, PixelFormat};
use std::io;
use std::path::Path;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

enum Job {
    Native {
        key: Digest,
        full_kind: Kind,
        full: Raster,
        showing_kind: Kind,
        showing: Raster,
        preview: Raster,
    },
    Showing(Digest, Kind, Raster),
    Film(Digest, [u32; 2], Vec<u16>),
    Preview(Digest, Raster),
    Close,
}

struct Queued {
    bytes: u64,
    preview: bool,
    job: Job,
}

#[derive(Default)]
pub(crate) struct Pending {
    bytes: u64,
    picture: bool,
    preview: bool,
}

impl Pending {
    fn slot(&mut self, preview: bool) -> &mut bool {
        if preview {
            &mut self.preview
        } else {
            &mut self.picture
        }
    }

    fn claim(&mut self, bytes: u64, limit: u64, interactive: bool, preview: bool) -> bool {
        let Some(total) = self.bytes.checked_add(bytes).filter(|used| *used <= limit) else {
            return false;
        };
        if interactive {
            let slot = self.slot(preview);
            if *slot {
                return false;
            }
            *slot = true;
        }
        self.bytes = total;
        true
    }

    fn release(&mut self, bytes: u64, interactive: bool, preview: bool) {
        self.bytes -= bytes;
        if interactive {
            *self.slot(preview) = false;
        }
    }
}

#[derive(Clone)]
pub struct Publisher {
    send: Sender<Queued>,
    pending: Arc<Mutex<Pending>>,
    limit: u64,
    interactive: bool,
}

impl Publisher {
    fn push(&self, bytes: u64, preview: bool, job: impl FnOnce() -> Job) {
        if !self
            .pending
            .lock()
            .unwrap()
            .claim(bytes, self.limit, self.interactive, preview)
        {
            return;
        }
        if self
            .send
            .send(Queued {
                bytes,
                preview,
                job: job(),
            })
            .is_err()
        {
            self.pending
                .lock()
                .unwrap()
                .release(bytes, self.interactive, preview);
        }
    }

    /// The output has passed the sequence renderer's checks. Its PNG16 RGB values
    /// are the same quantized sRGB values the film-view GPU pack pass writes.
    pub fn film_png(&self, identity: &[u8], frame: &Frame) {
        let Some((key, engine)) = identity.split_at_checked(32) else {
            return;
        };
        if engine != rendom_render::ENGINE.as_bytes() {
            return;
        }
        let Some(layer) = frame.color() else { return };
        let image = layer.image();
        if image.format() != PixelFormat::Rgb16 || image.color_space() != ColorSpace::Srgb {
            return;
        }
        let Some(rgb) = image.pixels().as_u16() else {
            return;
        };
        let size = image.size();
        let key = Digest(key.try_into().expect("resume digest size"));
        self.push((rgb.len() * 2) as u64, false, || {
            Job::Film(key, [size.width, size.height], rgb.to_vec())
        });
    }
}

/// A byte-bounded queue. Render callers never wait for disk I/O or for queue capacity.
pub struct Writer {
    send: Option<Publisher>,
    inventory: Receiver<Inventory>,
    thread: Option<JoinHandle<()>>,
}

impl Writer {
    pub fn start(disk: Disk, scene: Digest, shot_buffer: u64) -> Option<Self> {
        Self::with_budget(disk, scene, shot_buffer, None, real_free_space)
    }

    #[cfg(test)]
    pub(crate) fn start_with_space(
        disk: Disk,
        scene: Digest,
        shot_buffer: u64,
        free_space: fn(&Path) -> io::Result<u64>,
    ) -> Option<Self> {
        Self::with_budget(disk, scene, shot_buffer, None, free_space)
    }

    /// Bound the backlog across all scene revisions. A queued thumbnail
    /// uses a separate slot so it cannot starve the frame being shown.
    pub(crate) fn start_interactive(
        disk: Disk,
        scene: Digest,
        shot_buffer: u64,
        pending: Arc<Mutex<Pending>>,
    ) -> Option<Self> {
        Self::with_budget(disk, scene, shot_buffer, Some(pending), real_free_space)
    }

    fn with_budget(
        disk: Disk,
        scene: Digest,
        shot_buffer: u64,
        pending: Option<Arc<Mutex<Pending>>>,
        free_space: fn(&Path) -> io::Result<u64>,
    ) -> Option<Self> {
        if disk.limit == 0 {
            return None;
        }
        let limit = shot_buffer.max(256 * 1024 * 1024).min(disk.limit);
        let (send, jobs) = mpsc::channel::<Queued>();
        let (report, inventory) = mpsc::sync_channel(1);
        let interactive = pending.is_some();
        let sync_to_disk = !interactive;
        let pending = pending.unwrap_or_default();
        let queued = Arc::clone(&pending);
        let thread = thread::Builder::new()
            .name("rendom frame cache disk".into())
            .spawn(move || {
                let write = |disk: &Disk, scene, key, kind, raster: &Raster| {
                    disk.write_with_space(scene, key, kind, raster, sync_to_disk, free_space)
                };
                while let Ok(Queued {
                    bytes,
                    preview,
                    job,
                }) = jobs.recv()
                {
                    match job {
                        Job::Close => break,
                        Job::Native {
                            key,
                            full_kind,
                            full,
                            showing_kind,
                            showing,
                            preview,
                        } => {
                            // Persist the compact showing form and tiny preview first so the
                            // whole shot stays fast after reopen, then keep full forms while
                            // the disk budget lasts.
                            let _ = write(&disk, scene, key, showing_kind, &showing);
                            let _ = write(&disk, scene, key, Kind::Preview, &preview);
                            let _ = write(&disk, scene, key, full_kind, &full);
                        }
                        Job::Showing(key, showing_kind, showing) => {
                            let _ = write(&disk, scene, key, showing_kind, &showing);
                        }
                        Job::Preview(key, preview) => {
                            let _ = write(&disk, scene, key, Kind::Preview, &preview);
                        }
                        Job::Film(key, size, rgb) => {
                            if let Some(len) = Pixels::Rgba16.length(size) {
                                let mut rgba = Vec::with_capacity(len);
                                for pixel in rgb.chunks_exact(3) {
                                    for channel in pixel {
                                        rgba.extend_from_slice(&channel.to_le_bytes());
                                    }
                                    rgba.extend_from_slice(&[255, 255]);
                                }
                                if let Ok(picture) = Raster::new(size, Pixels::Rgba16, rgba) {
                                    let _ = write(&disk, scene, key, Kind::Final, &picture);
                                    let _ = write(
                                        &disk,
                                        scene,
                                        key,
                                        Kind::Preview,
                                        &picture.preview(192),
                                    );
                                }
                            }
                        }
                    }
                    queued.lock().unwrap().release(bytes, interactive, preview);
                    if let Ok(kept) = disk.inventory(scene) {
                        let _ = report.try_send(kept);
                    }
                }
            })
            .ok()?;
        let publisher = Publisher {
            send,
            pending,
            limit,
            interactive,
        };
        Some(Self {
            send: Some(publisher),
            inventory,
            thread: Some(thread),
        })
    }

    pub fn publisher(&self) -> Publisher {
        self.send.as_ref().expect("open writer").clone()
    }

    pub fn push(
        &self,
        key: Digest,
        full_kind: Kind,
        full: Raster,
        showing_kind: Kind,
        showing: Raster,
        preview: Raster,
    ) {
        if let Some(send) = &self.send {
            let bytes = (full.data.len() + showing.data.len() + preview.data.len()) as u64;
            send.push(bytes, false, || Job::Native {
                key,
                full_kind,
                full,
                showing_kind,
                showing,
                preview,
            });
        }
    }

    pub fn showing(&self, key: Digest, showing_kind: Kind, showing: Raster) {
        if let Some(send) = &self.send {
            send.push(showing.data.len() as u64, false, || {
                Job::Showing(key, showing_kind, showing)
            });
        }
    }

    pub fn preview(&self, key: Digest, preview: Raster) {
        if let Some(send) = &self.send {
            send.push(preview.data.len() as u64, true, || {
                Job::Preview(key, preview)
            });
        }
    }

    pub fn inventory(&self) -> Option<Inventory> {
        self.inventory.try_recv().ok()
    }

    pub fn finish(mut self) {
        if let Some(send) = self.send.take() {
            let _ = send.send.send(Queued {
                bytes: 0,
                preview: false,
                job: Job::Close,
            });
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;

    #[test]
    fn closing_after_reload_drains_only_one_interactive_capture() {
        let folder = tempfile::tempdir().unwrap();
        let disk = Disk {
            root: folder.path().to_owned(),
            limit: 1_000_000,
        };
        let scene = Digest::of(b"scene");
        let revised = Digest::of(b"revised scene");
        let before = Digest::of(b"before");
        let after = Digest::of(b"after");
        let pending = Arc::new(Mutex::new(Pending::default()));
        let old = Writer::start_interactive(disk.clone(), scene, 0, Arc::clone(&pending)).unwrap();
        let new =
            Writer::start_interactive(disk.clone(), revised, 0, Arc::clone(&pending)).unwrap();

        // Delay the first write without racing a sleep against the worker.
        let cache_lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(folder.path().join("cache.lock"))
            .unwrap();
        cache_lock.lock().unwrap();
        let raster = Raster::new([2, 1], Pixels::Rgba8, vec![1; 8]).unwrap();
        let thumb = Digest::of(b"thumb");
        old.preview(
            thumb,
            Raster::new([2, 1], Pixels::Rgb8, vec![1; 6]).unwrap(),
        );
        old.showing(before, Kind::ShowingQuick, raster.clone());
        new.showing(after, Kind::ShowingQuick, raster);
        let admitted = pending.lock().unwrap().bytes;
        let (closed, done) = mpsc::channel();
        let retiring = thread::spawn(move || {
            new.finish();
            let _ = closed.send(());
        });
        let closed_while_disk_busy = done.recv_timeout(std::time::Duration::from_secs(2)).is_ok();
        drop(cache_lock);

        old.finish();
        retiring.join().unwrap();
        assert!(
            closed_while_disk_busy,
            "the second writer waited for a capture it should not admit"
        );
        assert_eq!(
            admitted, 14,
            "a thumbnail and one capture may be pending across all scene revisions"
        );
        // The lock and admission checks also run when disk space is below the write floor.
        if fs2::available_space(folder.path()).unwrap_or(0) >= super::super::disk::MIN_FREE + 1024 {
            assert!(disk.read(scene, thumb, Kind::Preview).is_some());
            assert!(disk.read(scene, before, Kind::ShowingQuick).is_some());
        }
        assert!(disk.read(revised, after, Kind::ShowingQuick).is_none());
        assert_eq!(pending.lock().unwrap().bytes, 0);
    }
}
