use super::disk::{Disk, Inventory, Kind};
use super::raster::{Pixels, Raster};
use rendom_core::Digest;
use rendom_image::{ColorSpace, Frame, PixelFormat};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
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
    job: Job,
}

#[derive(Clone)]
pub struct Publisher {
    send: Sender<Queued>,
    queued_bytes: Arc<AtomicU64>,
    limit: u64,
}

impl Publisher {
    fn push(&self, bytes: u64, job: impl FnOnce() -> Job) {
        if self
            .queued_bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes).filter(|used| *used <= self.limit)
            })
            .is_err()
        {
            return;
        }
        if self.send.send(Queued { bytes, job: job() }).is_err() {
            self.queued_bytes.fetch_sub(bytes, Ordering::Release);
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
        self.push((rgb.len() * 2) as u64, || {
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
        if disk.limit == 0 {
            return None;
        }
        let limit = shot_buffer.max(256 * 1024 * 1024).min(disk.limit);
        let (send, jobs) = mpsc::channel::<Queued>();
        let (report, inventory) = mpsc::sync_channel(1);
        let queued_bytes = Arc::new(AtomicU64::new(0));
        let queued = queued_bytes.clone();
        let thread = thread::Builder::new()
            .name("rendom frame cache disk".into())
            .spawn(move || {
                while let Ok(Queued { bytes, job }) = jobs.recv() {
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
                            let _ = disk.write(scene, key, showing_kind, &showing);
                            let _ = disk.write(scene, key, Kind::Preview, &preview);
                            let _ = disk.write(scene, key, full_kind, &full);
                        }
                        Job::Showing(key, showing_kind, showing) => {
                            let _ = disk.write(scene, key, showing_kind, &showing);
                        }
                        Job::Preview(key, preview) => {
                            let _ = disk.write(scene, key, Kind::Preview, &preview);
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
                                    let _ = disk.write(scene, key, Kind::Final, &picture);
                                    let _ = disk.write(
                                        scene,
                                        key,
                                        Kind::Preview,
                                        &picture.preview(192),
                                    );
                                }
                            }
                        }
                    }
                    queued.fetch_sub(bytes, Ordering::Release);
                    if let Ok(kept) = disk.inventory(scene) {
                        let _ = report.try_send(kept);
                    }
                }
            })
            .ok()?;
        let publisher = Publisher {
            send,
            queued_bytes,
            limit,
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
            send.push(bytes, || Job::Native {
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
            send.push(showing.data.len() as u64, || {
                Job::Showing(key, showing_kind, showing)
            });
        }
    }

    pub fn preview(&self, key: Digest, preview: Raster) {
        if let Some(send) = &self.send {
            send.push(preview.data.len() as u64, || Job::Preview(key, preview));
        }
    }

    pub fn inventory(&self) -> Option<Inventory> {
        self.inventory.try_recv().ok()
    }

    pub fn finish(mut self) {
        if let Some(send) = self.send.take() {
            let _ = send.send.send(Queued {
                bytes: 0,
                job: Job::Close,
            });
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
