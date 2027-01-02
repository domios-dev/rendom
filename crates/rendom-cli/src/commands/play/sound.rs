//! Feeds the speaker from the last successfully decoded playback file.
use super::{Asked, PlayClock, log, player::placement_path};
use rendom_core::{TICKS_PER_SECOND, Tick};
use rendom_sound::{Block, BlockSource, Mix, Sample};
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
    pub speed: f64,
    pub loop_len: Option<u64>,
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
    wall: Instant,
}

impl Playback {
    fn tick(self, frame: u64) -> Tick {
        Tick((frame as f64 * TICKS / self.fps).ceil() as i64)
    }

    fn end_tick(self) -> Tick {
        self.tick(u64::from(self.last) + 1)
    }

    fn loop_ticks(self) -> Option<(Tick, Tick)> {
        (self.looping && !self.paused).then(|| {
            let first = self.tick(self.first.into());
            (first, self.end_tick().max(Tick(first.0 + 1)))
        })
    }

    fn wall_position(self, now: Instant) -> f64 {
        let seconds = if self.paused { 0.0 } else { now.saturating_duration_since(self.wall).as_secs_f64() };
        self.slot as f64 + seconds * self.fps * self.speed
    }

    fn tick_at_slot(self, phase: f64) -> f64 {
        let slot = phase.floor() as u64;
        let frame = if self.paused {
            self.frame
        } else if self.looping {
            self.first + (slot % self.len()) as u32
        } else {
            self.first.saturating_add(slot.min(self.len()) as u32)
        };
        self.tick(frame.into()).0 as f64 + phase.fract() * TICKS / self.fps
    }

    fn len(self) -> u64 {
        u64::from(self.last - self.first) + 1
    }
}

/// A device anchor with the corresponding unwrapped film slot.
#[derive(Clone, Copy)]
pub(super) struct Reading {
    pub epoch: Instant,
    pub heard: Heard,
    slot: f64,
    origin: f64,
    fps: f64,
    loop_range: Option<(Tick, Tick, u64)>,
}

impl Reading {
    pub fn slot_at(self, at: Instant) -> f64 {
        let tick = self.heard.position_at(at);
        if let Some((first, end, len)) = self.loop_range
            && tick >= end.0 as f64
        {
            let ticks = (end.0 - first.0) as f64;
            let extra = tick - end.0 as f64;
            let len = len as f64;
            let before = self.slot + len - self.slot.rem_euclid(len);
            return before + (extra / ticks).floor() * len
                + extra.rem_euclid(ticks) * self.fps / TICKS;
        }
        self.slot + (tick - self.origin) * self.fps / TICKS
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

#[derive(Clone, Copy)]
pub(super) enum Status {
    Loading,
    Running(Option<Reading>),
    Unavailable,
}

impl Status {
    pub fn reading(self) -> Option<Reading> {
        match self { Self::Running(reading) => reading, _ => None }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Loading => "loading",
            Self::Running(_) => "running",
            Self::Unavailable => "unavailable",
        }
    }
}

pub(super) struct Sound {
    pub volume: f32,
    sent: Option<(Instant, f32, bool)>,
    trace: bool,
    paused: bool,
    last_frame: u32,
    active_generation: Option<Generation>,
    commands: mpsc::Sender<Playback>,
    pub monitor: Arc<Mutex<Status>>,
    worker: JoinHandle<Result<(), rendom_core::Error>>,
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
        let monitor = Arc::new(Mutex::new(Status::Loading));
        let position = Arc::clone(&monitor);
        let worker = thread::spawn(move || output(path, rx, position));
        Some(Self {
            volume,
            sent: None,
            trace: std::env::var_os("RENDOM_SOUND_TRACE").is_some(),
            paused: false,
            last_frame: 0,
            active_generation: None,
            commands,
            monitor,
            worker,
        })
    }

    pub fn status(&self) -> Status {
        *self.monitor.lock().expect("sound position")
    }

    pub fn reading(&self) -> Option<Reading> {
        self.status().reading()
    }

    pub fn picture_time(&self, clock: &PlayClock, slot: Option<u64>, frame: u32) -> PictureTime {
        let generation = self
            .reading()
            .filter(|reading| reading.epoch == clock.transport_epoch && reading.heard.ready && !reading.heard.failed)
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
            speed: clock.speed,
            loop_len: (clock.looping && !clock.is_paused()).then(|| clock.playback_len()),
        }
    }

    pub fn sync(&mut self, clock: &mut PlayClock) {
        let status = self.status();
        clock.sound_status = Some(status.label());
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
                wall: clock.anchor_wall,
            });
            self.paused = paused;
            self.sent = Some((epoch, volume, muted));
        }
        self.last_frame = clock.current_frame();
        let reading = status.reading().filter(|reading| reading.epoch == epoch && reading.heard.ready && !reading.heard.failed);
        let generation = reading.map(|reading| reading.heard.generation);
        if self.active_generation != generation {
            self.active_generation = generation;
            clock.reconsider_requested();
        }
        if let Some(reading) = reading
            && !clock.is_paused()
        {
            clock.anchor_wall = reading.wall_of(clock.anchor_slot, clock.speed);
        }
    }

    pub fn shown(&self, frame: u32, timing: Option<PictureTime>, age_ms: Option<f64>) {
        if self.trace
            && let Some((timing, age_ms)) = timing.zip(age_ms)
        {
            let position = timing.phase + age_ms * timing.fps / 1000.0;
            eprintln!("sound-sync {frame} {position:.4} {age_ms:.3}");
        }
    }

    pub fn finish(self, clock: &PlayClock) -> Result<(), rendom_core::Error> {
        drop(self.commands);
        let stopped = self.worker.join()
            .unwrap_or_else(|_| Err(super::player::shutdown_error("The audio worker stopped unexpectedly")));
        let saved = clock.monitor.zip(placement_path()).map_or(Ok(()), |((volume, _), path)| {
            save_volume(&path.with_file_name("play-volume.json"), volume)
        });
        stopped.and(saved)
    }
}

fn save_volume(path: &Path, volume: f32) -> Result<(), rendom_core::Error> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(super::player::shutdown_error)?;
    }
    rendom_store::atomic_write(path, volume.to_string().as_bytes()).map_err(super::player::shutdown_error)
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

fn stable_decode(
    manifest: &Path,
    read: impl FnOnce(&Path) -> Result<Vec<Sample>, String>,
) -> Option<Result<Mix, String>> {
    let manifest_before = stamp(manifest);
    let target = match media_path(manifest) {
        Ok(target) => target,
        Err(error) => return (manifest_before == stamp(manifest)).then_some(Err(error)),
    };
    let before = stamp(&target);
    let decoded = read(&target).map(Mix);
    (manifest_before == stamp(manifest) && before == stamp(&target)).then_some(decoded)
}

type Source = Box<dyn BlockSource + Send>;

fn watch(path: PathBuf, decoded: mpsc::Sender<Result<Source, String>>, stop: mpsc::Receiver<()>) {
    let mut stamp_seen = None;
    loop {
        let current = (stamp(&path), media_path(&path).ok().and_then(|target| stamp(&target)));
        if stamp_seen != Some(current) {
            let mut running = true;
            let result = stable_decode(&path, |target| rendom_sound::decode_while(target, || {
                running = matches!(stop.try_recv(), Err(mpsc::TryRecvError::Empty));
                running
            }));
            if !running {
                break;
            }
            if let Some(result) = result {
                if decoded.send(result.map(|mix| Box::new(mix) as Source)).is_err() {
                    break;
                }
                stamp_seen = Some(current);
            }
        }
        if !matches!(stop.recv_timeout(Duration::from_millis(100)), Err(mpsc::RecvTimeoutError::Timeout)) {
            break;
        }
    }
}

struct Queue {
    generation: Generation,
    origin: f64,
    next: i64,
    slot: f64,
}

impl Queue {
    fn begin(speaker: &mut Speaker, t: Playback, at: f64, slot: f64) -> Self {
        Self {
            generation: speaker.begin_at(at, t.speed),
            origin: at,
            next: at.floor() as i64,
            slot,
        }
    }

    fn reading(&self, t: Playback, heard: Heard) -> Reading {
        Reading {
            epoch: t.epoch,
            heard,
            slot: self.slot,
            origin: self.origin,
            fps: t.fps,
            loop_range: t.loop_ticks().map(|(first, end)| (first, end, t.len())),
        }
    }

    fn reload_position(&self, t: Playback, heard: Heard, now: Instant) -> (f64, f64) {
        let tick = heard.position_at(now);
        let phase = self.reading(t, heard).slot_at(now);
        let tick = match t.loop_ticks() {
            Some((first, end)) if tick >= end.0 as f64 => {
                first.0 as f64 + (tick - end.0 as f64).rem_euclid((end.0 - first.0) as f64)
            }
            _ => tick,
        };
        (tick, phase)
    }
}

fn open_speaker() -> Result<Speaker, rendom_core::Error> {
    if std::env::var_os("RENDOM_SOUND_NULL").is_some() {
        Ok(Speaker::silent())
    } else {
        Speaker::open()
    }
}

fn output(path: PathBuf, commands: mpsc::Receiver<Playback>, position: Arc<Mutex<Status>>) -> Result<(), rendom_core::Error> {
    let Ok(t) = commands.recv() else { return Ok(()) };
    let (decoded, samples) = mpsc::channel();
    let (stop, watch_stop) = mpsc::channel();
    let watched = path.clone();
    let loader = thread::spawn(move || watch(watched, decoded, watch_stop));
    play_blocks(&path, t, commands, samples, position, |speaker| {
        match speaker {
            Some(speaker) => speaker.reopen(),
            None => open_speaker().map(|opened| { *speaker = Some(opened); }),
        }
    });
    let _ = stop.send(());
    loader.join().map_err(|_| super::player::shutdown_error("The mix loader panicked"))
}

fn play_blocks(
    path: &Path,
    mut t: Playback,
    commands: mpsc::Receiver<Playback>,
    samples: mpsc::Receiver<Result<Source, String>>,
    position: Arc<Mutex<Status>>,
    mut open: impl FnMut(&mut Option<Speaker>) -> Result<(), rendom_core::Error>,
) {
    let mut pcm: Option<Source> = None;
    let mut speaker: Option<Speaker> = None;
    let mut queue: Option<Queue> = None;
    let mut buffer = [[0.0; 2]; FEED];
    let mut attempted = false;
    let mut try_device = Instant::now();
    let mut refresh_device = false;
    let mut device_notice = false;
    let mut finished = false;
    let mut pending = None;
    loop {
        if let Some(first) = pending.take() {
            let next: Playback = commands.try_iter().last().unwrap_or(first);
            if t.paused && !next.paused {
                // A default endpoint can change while no paused stream is open.
                refresh_device = true;
                try_device = Instant::now();
            }
            if next.epoch != t.epoch {
                if let Some(speaker) = &mut speaker { speaker.stop(); }
                queue = None;
                finished = false;
                super::trace::event("sound-transport", format_args!("frame={}", next.frame));
            }
            t = next;
        }
        let now = Instant::now();
        for result in samples.try_iter() {
            attempted = true;
            match result {
                Ok(mix) => {
                    if let Some(speaker) = &mut speaker
                        && let Some(previous) = &queue
                    {
                        let heard = speaker.heard();
                        queue = if heard.ready && !heard.failed && !t.paused {
                            let (tick, slot) = previous.reload_position(t, heard, now);
                            Some(Queue::begin(speaker, t, tick, slot))
                        } else { None };
                    }
                    pcm = Some(mix);
                }
                Err(error) => log("sound", if pcm.is_some() {
                    format!("{}: {error}. Keeping the last good sound.", path.display())
                } else {
                    format!("{}: {error}. Playing silently.", path.display())
                }),
            }
        }
        if speaker.as_ref().is_some_and(|speaker| speaker.heard().failed) {
            if let Some(reading) = position.lock().expect("sound position").reading() {
                if reading.epoch == t.epoch && !t.paused {
                    t.wall = reading.wall_of(t.slot, t.speed);
                }
            }
            queue = None;
            refresh_device = true;
        }
        if pcm.is_some() && (speaker.is_none() || refresh_device) && now >= try_device && !finished {
            if let Some(speaker) = &mut speaker { speaker.stop(); }
            queue = None;
            *position.lock().expect("sound position") = Status::Unavailable;
            let opened = open(&mut speaker);
            try_device = Instant::now() + Duration::from_millis(350);
            refresh_device = opened.is_err();
            if let Err(error) = opened {
                if !device_notice {
                    log("sound", format!("{} Playing silently until output is available.", error.message));
                }
                device_notice = true;
            } else {
                device_notice = false;
            }
        }
        match commands.try_recv() {
            Ok(next) => {
                pending = Some(next);
                continue;
            }
            Err(mpsc::TryRecvError::Disconnected) => break,
            Err(mpsc::TryRecvError::Empty) => {}
        }
        let now = Instant::now();
        let mut status = if attempted { Status::Unavailable } else { Status::Loading };
        if let Some((pcm, speaker)) = pcm.as_ref().zip(speaker.as_mut())
            && !refresh_device && !speaker.heard().failed
        {
            status = Status::Running(None);
            if !finished && (!t.paused || t.scrub) {
                let slot = t.wall_position(now);
                let q = queue.get_or_insert_with(|| Queue::begin(speaker, t, t.tick_at_slot(slot), slot));
                speaker.volume(t.gain);
                let end = if t.scrub { q.origin.round() as i64 + SCRUB } else { t.end_tick().0 };
                let heard = speaker.heard();
                if (t.paused || !t.looping) && ((heard.ready && heard.position_at(now) >= end as f64) || q.origin >= end as f64) {
                    // Keep the last running anchor until the window recognizes film end.
                    if !t.paused && heard.ready {
                        status = Status::Running(Some(q.reading(t, heard)));
                    }
                    speaker.stop();
                    finished = true;
                } else {
                    let looping = t.loop_ticks().map(|(first, last)| (first.0, last.0));
                    let tail = if looping.is_none() { FEED as i64 } else { 1 };
                    for _ in 0..8 {
                        let count = pcm.block(&mut buffer, Block {
                            from: q.next, end, tail,
                            scrub: t.scrub.then_some((q.origin.floor() as i64, SCRUB, FADE)),
                            looping,
                        });
                        let taken = speaker.feed(q.generation, &buffer[..count]);
                        q.next += taken as i64;
                        if taken != count || count < FEED { break; }
                    }
                    let heard = speaker.heard();
                    if heard.ready && !heard.failed {
                        status = Status::Running(Some(q.reading(t, heard)));
                    }
                }
            }
        }
        *position.lock().expect("sound position") = status;
        match commands.recv_timeout(Duration::from_millis(3)) {
            Ok(next) => pending = Some(next),
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
    if let Some(speaker) = speaker {
        let heard = speaker.heard();
        log("sound", format!("{} gaps, longest device turn {:?}", heard.gaps, heard.longest_turn));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_replaces_its_file_and_reports_that_a_directory_cannot_be_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("volume.json");
        save_volume(&file, 0.3).unwrap();
        save_volume(&file, 0.7).unwrap();
        assert_eq!(std::fs::read_to_string(file).unwrap(), "0.7");
        assert!(save_volume(dir.path(), 0.2).is_err());
    }

    fn playback(now: Instant) -> Playback {
        Playback {
            epoch: now, first: 0, last: 47, frame: 0, slot: 0, fps: 24.0, speed: 1.0,
            looping: false, paused: false, scrub: false, gain: 1.0, wall: now,
        }
    }

    #[test]
    fn a_late_mix_joins_the_running_film_and_reload_keeps_a_partial_tick() {
        let now = Instant::now();
        let playback = playback(now);
        let start = now + Duration::from_nanos(1_000_010_000);
        let slot = playback.wall_position(start);
        assert!(slot > 24.0);
        let tick = playback.tick_at_slot(slot);
        assert!((tick - 48_000.48).abs() < 0.0001);
        let mut speaker = Speaker::silent();
        let queue = Queue::begin(&mut speaker, playback, tick, slot);
        let heard = speaker.heard();
        assert!((queue.reload_position(playback, heard, heard.instant).0 - tick).abs() < 0.0001);
    }

    #[test]
    fn loading_and_unavailable_allow_wall_clock_pictures_and_pause_accepts_the_new_frame() {
        use super::super::present::matches_time;
        let now = Instant::now();
        for state in [Status::Loading, Status::Unavailable] {
            assert!(matches_time(None, state.reading(), now, false, now, now));
        }
        let playback = playback(now);
        let mut speaker = Speaker::silent();
        let queue = Queue::begin(&mut speaker, playback, 0.0, 0.0);
        speaker.feed(queue.generation, &[[0.0; 2]; 480]);
        let reading = queue.reading(playback, speaker.heard());
        assert!(matches_time(None, Some(reading), now, true, now, now));
        let timed = PictureTime {
            epoch: now, generation: Some(queue.generation), slot: Some(0), phase: 0.0,
            fps: 24.0, speed: 1.0, loop_len: None,
        };
        assert!(matches_time(Some(timed), Some(reading), now, false, now, now));
        assert!(!matches_time(Some(timed), None, now, false, now, now));
        let wall = PictureTime { generation: None, ..timed };
        assert!(matches_time(Some(wall), None, now, false, now, now));
    }

    #[test]
    fn device_retry_uses_the_time_and_latest_transport_after_opening() {
        struct Probe(mpsc::Sender<(i64, Instant)>);
        impl BlockSource for Probe {
            fn block(&self, out: &mut [Sample], block: Block) -> usize {
                let _ = self.0.send((block.from, Instant::now()));
                out.fill([0.0; 2]);
                out.len()
            }
        }

        for seek in [false, true] {
            let original = playback(Instant::now());
            let (send, commands) = mpsc::channel();
            let (decoded, samples) = mpsc::channel::<Result<Source, String>>();
            let (observe, blocks) = mpsc::channel();
            decoded.send(Ok(Box::new(Probe(observe)))).unwrap();
            let (opening, attempts) = mpsc::channel();
            let (allow, wait) = mpsc::channel();
            let (finished, opened) = mpsc::channel();
            let status = Arc::new(Mutex::new(Status::Loading));
            let position = Arc::clone(&status);
            let worker = thread::spawn(move || {
                let mut attempt = 0;
                play_blocks(Path::new("probe"), original, commands, samples, position, |speaker| {
                    attempt += 1;
                    opening.send(attempt).unwrap();
                    if attempt == 1 {
                        return Err(super::super::player::shutdown_error("Planted device failure"));
                    }
                    wait.recv_timeout(Duration::from_secs(2)).unwrap();
                    thread::sleep(Duration::from_millis(180));
                    *speaker = Some(Speaker::silent());
                    finished.send(Instant::now()).unwrap();
                    Ok(())
                });
            });
            assert_eq!(attempts.recv_timeout(Duration::from_secs(2)).unwrap(), 1);
            assert_eq!(attempts.recv_timeout(Duration::from_secs(2)).unwrap(), 2);
            assert_eq!(status.lock().unwrap().label(), "unavailable");
            assert!(blocks.try_recv().is_err());
            let expected = if seek {
                let epoch = Instant::now();
                send.send(Playback { epoch, wall: epoch, slot: 10, frame: 10, ..original }).unwrap();
                let latest = Playback { epoch, wall: epoch, slot: 20, frame: 20, gain: 0.0, ..original };
                send.send(latest).unwrap();
                latest
            } else {
                original
            };
            allow.send(()).unwrap();
            let ready = opened.recv_timeout(Duration::from_secs(2)).unwrap();
            let (from, at) = blocks.recv_timeout(Duration::from_secs(2)).unwrap();
            let first = expected.tick_at_slot(expected.wall_position(ready)).floor() as i64;
            let last = expected.tick_at_slot(expected.wall_position(at)).ceil() as i64;
            drop(send);
            worker.join().unwrap();
            assert!((first..=last).contains(&from), "first block {from}, expected {first}..={last}");
        }
    }

    #[test]
    fn changing_the_manifest_or_media_during_decode_discards_and_retries_the_mix() {
        let dir = tempfile::tempdir().unwrap();
        let manifest = dir.path().join("mix.json");
        let wav = dir.path().join("a.wav");
        std::fs::write(&manifest, br#"{"file":"a.wav"}"#).unwrap();
        std::fs::write(&wav, b"before").unwrap();
        assert!(stable_decode(&manifest, |path| {
            std::fs::write(path, b"media changed").unwrap();
            Ok(vec![[0.1; 2]])
        }).is_none());
        assert!(stable_decode(&manifest, |_| {
            std::fs::write(&manifest, br#"{"file":"other.wav"}"#).unwrap();
            Ok(vec![[0.2; 2]])
        }).is_none());
        std::fs::write(dir.path().join("other.wav"), b"new mix").unwrap();
        let decoded = stable_decode(&manifest, |_| Ok(vec![[0.3; 2]])).unwrap().unwrap();
        assert_eq!(decoded.0, vec![[0.3; 2]]);
    }

    #[test]
    fn a_planned_loop_feeds_the_head_immediately_after_the_tail() {
        let pcm = Mix(vec![[0.0; 2], [0.1; 2], [0.2; 2], [0.3; 2], [0.4; 2]]);
        let mut out = [[0.0; 2]; 5];
        let count = pcm.block(&mut out, Block {
            from: 4, end: 5, tail: 1, scrub: None, looping: Some((2, 5)),
        });
        assert_eq!(count, out.len());
        assert_eq!(out, [[0.4; 2], [0.2; 2], [0.3; 2], [0.4; 2], [0.2; 2]]);
    }
}
