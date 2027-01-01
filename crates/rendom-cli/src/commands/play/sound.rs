//! Feeds the speaker from the last successfully decoded playback file.
use super::{Asked, PlayClock, log, player::placement_path};
use rendom_core::{TICKS_PER_SECOND, Tick};
use rendom_sound::Sample;
use rendom_speaker::{Generation, Heard, Speaker};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const TICKS: f64 = TICKS_PER_SECOND as f64;
const FEED: usize = 2048;
const SCRUB: i64 = TICKS_PER_SECOND / 12;
const FADE: i64 = 192;

#[derive(Clone, Copy)]
pub(super) struct PictureTime {
    pub epoch: Instant,
    pub generation: Option<Generation>,
    pub slot: Option<u64>,
    pub phase: f64,
    pub fps: f64,
}

#[derive(Clone, Copy)]
struct Playback {
    epoch: Instant,
    first: u32,
    last: u32,
    frame: u32,
    slot: u64,
    fps: f64,
    speed: f64,
    looping: bool,
    paused: bool,
    scrub: bool,
    gain: f32,
}

impl Playback {
    fn tick(self, frame: u64) -> Tick {
        Tick((frame as f64 * TICKS / self.fps).ceil() as i64)
    }

    fn end_tick(self) -> Tick {
        self.tick(u64::from(self.last) + 1)
    }
}

/// A device anchor with the corresponding unwrapped film slot.
#[derive(Clone, Copy)]
pub(super) struct Reading {
    pub epoch: Instant,
    pub heard: Heard,
    slot: u64,
    origin: Tick,
    fps: f64,
}

impl Reading {
    pub fn slot_at(self, at: Instant) -> f64 {
        let tick = self.heard.tick_at(at);
        self.slot as f64 + (tick.0 - self.origin.0) as f64 * self.fps / TICKS
    }

    pub fn wall_of(self, slot: u64, speed: f64) -> Instant {
        let before = (self.slot_at(self.heard.instant) - slot as f64) / (self.fps * speed);
        if before >= 0.0 {
            self.heard.instant - Duration::from_secs_f64(before)
        } else {
            self.heard.instant + Duration::from_secs_f64(-before)
        }
    }
}

pub(super) struct Sound {
    pub volume: f32,
    sent: Option<(Instant, f32, bool)>,
    trace: bool,
    paused: bool,
    last_frame: u32,
    commands: mpsc::Sender<Playback>,
    pub monitor: Arc<Mutex<Option<Reading>>>,
    worker: JoinHandle<()>,
}

impl Sound {
    pub fn open(asked: &Asked) -> Option<Self> {
        let path = asked.sound.clone()?;
        let volume = placement_path()
            .and_then(|path| std::fs::read_to_string(path.with_file_name("play-volume.json")).ok())
            .and_then(|v| serde_json::from_str::<f32>(&v).ok())
            .filter(|gain| gain.is_finite())
            .unwrap_or(1.0)
            .clamp(0.0, 1.0);
        let (commands, rx) = mpsc::channel();
        let monitor = Arc::new(Mutex::new(None));
        let position = Arc::clone(&monitor);
        let worker = thread::spawn(move || output(path, rx, position));
        Some(Self {
            volume,
            sent: None,
            trace: std::env::var_os("RENDOM_SOUND_TRACE").is_some(),
            paused: false,
            last_frame: 0,
            commands,
            monitor,
            worker,
        })
    }

    pub fn reading(&self) -> Option<Reading> {
        *self.monitor.lock().expect("sound position")
    }

    pub fn picture_time(&self, clock: &PlayClock, slot: Option<u64>, frame: u32) -> PictureTime {
        let generation = self
            .reading()
            .filter(|reading| reading.epoch == clock.transport_epoch && reading.heard.ready)
            .map(|reading| reading.heard.generation);
        let phase = slot.map_or(0.0, |slot| {
            slot as f64 + f64::from(frame) - f64::from(clock.frame_for_slot(slot))
        });
        PictureTime {
            epoch: clock.transport_epoch,
            generation,
            slot,
            phase,
            fps: clock.fps,
        }
    }

    pub fn sync(&mut self, clock: &mut PlayClock) {
        let Some((volume, muted)) = clock.monitor else {
            return;
        };
        let epoch = clock.transport_epoch;
        if self.sent != Some((epoch, volume, muted)) {
            let (first, last) = clock.range();
            let paused = clock.is_paused();
            let scrub = paused
                && self.sent.is_some_and(|(previous, _, _)| previous != epoch)
                && (self.paused || clock.current_frame() != self.last_frame);
            let frame = if paused {
                clock.current_frame()
            } else {
                clock.frame_for_slot(clock.anchor_slot)
            };
            let _ = self.commands.send(Playback {
                epoch,
                first,
                last,
                frame,
                slot: clock.anchor_slot,
                fps: clock.fps,
                speed: clock.speed,
                looping: clock.looping,
                paused,
                scrub,
                gain: if muted { 0.0 } else { volume },
            });
            self.paused = paused;
            self.sent = Some((epoch, volume, muted));
        }
        self.last_frame = clock.current_frame();
        if let Some(reading) = self.reading()
            && reading.epoch == epoch
            && reading.heard.ready
            && !reading.heard.failed
            && !clock.is_paused()
        {
            clock.anchor_wall = reading.wall_of(clock.anchor_slot, clock.speed);
        }
    }

    pub fn shown(&self, clock: &PlayClock, frame: u32, at: Instant) {
        if self.trace
            && !clock.is_paused()
            && let Some(reading) = self.reading()
            && reading.epoch == clock.transport_epoch
            && reading.heard.ready
            && !reading.heard.failed
        {
            let position = reading.slot_at(at);
            let len = clock.playback_len() as f64;
            let offset = (position + clock.range().0 as f64 - f64::from(frame) + len / 2.0)
                .rem_euclid(len)
                - len / 2.0;
            eprintln!(
                "sound-sync {frame} {position:.4} {:.3}",
                1000.0 * offset / clock.fps
            );
        }
    }

    pub fn finish(self, clock: &PlayClock) {
        drop(self.commands);
        let _ = self.worker.join();
        if let Some((volume, _)) = clock.monitor
            && let Some(path) = placement_path()
        {
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let _ = std::fs::write(path.with_file_name("play-volume.json"), volume.to_string());
        }
    }
}

fn stamp(path: &Path) -> Option<(std::time::SystemTime, u64)> {
    let metadata = path.metadata().ok()?;
    Some((metadata.modified().ok()?, metadata.len()))
}

fn media_path(path: &Path) -> Result<PathBuf, String> {
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
    {
        let file: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).map_err(|error| error.to_string())?)
                .map_err(|error| error.to_string())?;
        let name = file["file"]
            .as_str()
            .ok_or("Expected a file path in sound JSON")?;
        Ok(path.with_file_name(name))
    } else {
        Ok(path.to_owned())
    }
}

fn watch(path: PathBuf, decoded: mpsc::Sender<Vec<Sample>>, stop: mpsc::Receiver<()>) {
    let mut stamp_seen = None;
    let mut target = path.clone();
    loop {
        let current = (stamp(&path), stamp(&target));
        if stamp_seen != Some(current) {
            stamp_seen = Some(current);
            let pcm = media_path(&path).and_then(|file| {
                target = file;
                let before = stamp(&target);
                stamp_seen = Some((current.0, before));
                rendom_sound::decode(&target)
            });
            match pcm {
                Ok(samples) => {
                    if decoded.send(samples).is_err() {
                        break;
                    }
                }
                Err(error) => {
                    log(
                        "sound",
                        format!("{}: {error}. Keeping the last good sound.", path.display()),
                    );
                }
            }
        }
        if !matches!(
            stop.recv_timeout(Duration::from_millis(300)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ) {
            break;
        }
    }
}

struct Queue {
    generation: Generation,
    origin: Tick,
    next: Tick,
    slot: u64,
}

impl Queue {
    fn begin(speaker: &mut Speaker, t: Playback, at: Tick, slot: u64) -> Self {
        Self {
            generation: speaker.begin(at, t.speed),
            origin: at,
            next: at,
            slot,
        }
    }
}

fn output(
    path: PathBuf,
    commands: mpsc::Receiver<Playback>,
    position: Arc<Mutex<Option<Reading>>>,
) {
    let Ok(mut t) = commands.recv() else { return };
    let mut speaker = if std::env::var_os("RENDOM_SOUND_NULL").is_some() {
        Speaker::silent()
    } else {
        match Speaker::open() {
            Ok(speaker) => speaker,
            Err(error) => {
                log(
                    "sound",
                    format!("{} Continuing on the wall clock.", error.message),
                );
                return;
            }
        }
    };
    let (decoded, samples) = mpsc::channel();
    let (stop, watch_stop) = mpsc::channel();
    let loader = thread::spawn(move || watch(path, decoded, watch_stop));
    let mut pcm = Vec::new();
    let mut queue = Queue::begin(&mut speaker, t, t.tick(t.frame.into()), t.slot);
    let mut buffer = [[0.0; 2]; FEED];
    speaker.volume(t.gain);
    loop {
        if let Some(next) = samples.try_iter().last() {
            pcm = next;
            let heard = speaker.heard();
            if heard.ready && !t.paused {
                let at = heard.tick_at(Instant::now());
                let slots = ((at.0 - queue.origin.0) as f64 * t.fps / TICKS).floor() as u64;
                let frame =
                    t.first + ((queue.slot + slots) % (u64::from(t.last - t.first) + 1)) as u32;
                queue = Queue::begin(&mut speaker, t, t.tick(frame.into()), queue.slot + slots);
            }
        }
        let heard = speaker.heard();
        if heard.failed {
            log(
                "sound",
                "The output device stopped. Continuing on the wall clock.",
            );
        }
        let reading = Reading {
            epoch: t.epoch,
            heard,
            slot: queue.slot,
            origin: queue.origin,
            fps: t.fps,
        };
        *position.lock().expect("sound position") = Some(reading);
        if heard.failed {
            break;
        }
        if !pcm.is_empty() && (!t.paused || t.scrub) {
            let now = Instant::now();
            let end = if t.scrub {
                Tick(queue.origin.0 + SCRUB)
            } else {
                t.end_tick()
            };
            if heard.ready && heard.tick_at(now) >= end {
                if t.paused || !t.looping {
                    speaker.stop();
                    t.scrub = false;
                    if !t.paused {
                        break;
                    }
                } else {
                    let len = u64::from(t.last - t.first) + 1;
                    let slot = (queue.slot / len + 1) * len;
                    queue = Queue::begin(&mut speaker, t, t.tick(t.first.into()), slot);
                }
            }
            if !t.paused || t.scrub {
                for _ in 0..8 {
                    let count = fill(
                        &pcm,
                        &mut buffer,
                        queue.next,
                        end,
                        t.scrub.then_some(queue.origin),
                    );
                    let taken = speaker.feed(queue.generation, &buffer[..count]);
                    queue.next.0 += taken as i64;
                    if taken != count || count < FEED {
                        break;
                    }
                }
            }
        }
        match commands.recv_timeout(Duration::from_millis(3)) {
            Ok(next) => {
                let next = commands.try_iter().last().unwrap_or(next);
                if next.epoch != t.epoch {
                    queue =
                        Queue::begin(&mut speaker, next, next.tick(next.frame.into()), next.slot);
                }
                speaker.volume(next.gain);
                t = next;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
    let heard = speaker.heard();
    log(
        "sound",
        format!(
            "{} gaps, longest device turn {:?}",
            heard.gaps, heard.longest_turn
        ),
    );
    drop(speaker);
    let _ = stop.send(());
    let _ = loader.join();
}

fn fill(
    pcm: &[Sample],
    buffer: &mut [Sample],
    from: Tick,
    end: Tick,
    scrub: Option<Tick>,
) -> usize {
    // At fractional output rates the resampler needs the sample immediately after the boundary.
    let count = (end.0.saturating_add(1) - from.0).clamp(0, buffer.len() as i64) as usize;
    for (offset, sample) in buffer[..count].iter_mut().enumerate() {
        let pos = from.0 + offset as i64;
        let gain = match scrub {
            Some(start) => {
                let age = pos - start.0;
                age.min(SCRUB - age).clamp(0, FADE) as f32 / FADE as f32
            }
            None if pos < end.0 => 1.0,
            None => 0.0,
        };
        *sample = usize::try_from(pos)
            .ok()
            .and_then(|index| pcm.get(index))
            .copied()
            .unwrap_or_default()
            .map(|channel| channel * gain);
    }
    count
}
