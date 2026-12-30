//! Device-independent stereo film samples. File IO and rate conversion run on a loader thread.
use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};
#[cfg(windows)]
mod device;

pub type Sample = [f32; 2];
pub const RATE: usize = 48000;
const BLOCK: usize = 480;
const DEPTH: usize = 6;

pub fn decode(path: &Path) -> Result<Vec<Sample>, String> {
    let file = path
        .canonicalize()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let format = match path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "wav" => "wav",
        "flac" => "flac",
        _ => return Err("Expected WAV or FLAC".into()),
    };
    let mut cmd = Command::new("ffmpeg");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let out = cmd
        .args([
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "1",
            "-protocol_whitelist",
            "file",
            "-f",
            format,
            "-i",
        ])
        .arg(file)
        .args(["-ac", "2", "-ar", "48000", "-f", "f32le", "pipe:1"])
        .output()
        .map_err(|e| format!("ffmpeg: {e}"))?;
    if !out.status.success() || out.stdout.is_empty() {
        return Err(format!(
            "{}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(out
        .stdout
        .chunks_exact(8)
        .map(|p| {
            std::array::from_fn(|i| {
                let v = f32::from_le_bytes(p[i * 4..i * 4 + 4].try_into().unwrap());
                if v.is_finite() { v } else { 0. }
            })
        })
        .collect())
}

fn stamp(p: &Path) -> Option<(std::time::SystemTime, u64)> {
    let m = p.metadata().ok()?;
    Some((m.modified().ok()?, m.len()))
}

fn watch(path: PathBuf, tx: mpsc::Sender<(f64, Vec<Sample>)>, stop: mpsc::Receiver<f64>) {
    let mut wav = path.clone();
    let mut last = None;
    let mut speed = 1.;
    let mut original = Vec::new();
    let mut dirty = false;
    loop {
        let current = (stamp(&path), stamp(&wav));
        if last != Some(current) {
            let read = || -> Result<PathBuf, String> {
                let json: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&path).map_err(|e| e.to_string())?)
                        .map_err(|e| e.to_string())?;
                Ok(path
                    .parent()
                    .unwrap_or(Path::new(""))
                    .join(json["file"].as_str().ok_or("expected file")?))
            };
            let result = read().and_then(|file| {
                wav = file;
                decode(&wav)
            });
            last = Some((current.0, stamp(&wav)));
            match result {
                Ok(samples) => {
                    original = samples;
                    dirty = true
                }
                Err(e) => eprintln!(
                    "Sound {}: {e}. Keeping previous sound or wall clock.",
                    path.display()
                ),
            }
        }
        if dirty && !original.is_empty() {
            if tx.send((speed, resample(&original, speed))).is_err() {
                break;
            }
            dirty = false;
        }
        match stop.recv_timeout(Duration::from_millis(300)) {
            Ok(next) => {
                if speed != next {
                    speed = next;
                    dirty = true;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(_) => {}
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transport {
    pub first: u32,
    pub last: u32,
    pub frame: u32,
    pub fps: f64,
    pub speed: f64,
    pub looping: bool,
    pub paused: bool,
    pub scrub: bool,
}
impl Transport {
    fn sample(self, f: u64) -> usize {
        (f as f64 * RATE as f64 / self.fps / self.speed).round() as usize
    }
    fn fill(self, pcm: &[Sample], offset: usize, gain: f32, block: &mut [Sample]) {
        let start = self.sample(self.frame as u64);
        let first = self.sample(self.first as u64);
        let end = self.sample(self.last as u64 + 1);
        for (i, dest) in block.iter_mut().enumerate() {
            let n = offset + i;
            let mut pos = start + n;
            let mut level = gain;
            if self.paused {
                let len = RATE / 12;
                level *= if self.scrub && n < len {
                    n.min(len - n).min(192) as f32 / 192.
                } else {
                    0.
                };
            } else if pos >= end && self.looping {
                pos = first + (pos - first) % (end - first).max(1);
            } else if pos >= end {
                level = 0.
            }
            *dest = pcm
                .get(pos)
                .copied()
                .unwrap_or_default()
                .map(|s| (s * level).clamp(-1., 1.));
        }
    }
}

pub struct Player {
    commands: mpsc::Sender<(Instant, Transport, f32)>,
    positions: mpsc::Receiver<(Instant, Instant, u64)>,
    speed: mpsc::Sender<f64>,
    worker: Option<thread::JoinHandle<()>>,
}
impl Player {
    pub fn open(path: PathBuf) -> Self {
        let (load, decoded) = mpsc::channel();
        let (speed, stop) = mpsc::channel();
        let (commands, rx) = mpsc::channel();
        let (tx, positions) = mpsc::sync_channel(64);
        thread::spawn(move || watch(path, load, stop));
        let worker = thread::spawn(move || {
            if let Err(e) = output(rx, decoded, tx) {
                eprintln!("Sound unavailable ({e}). Continuing on the wall clock.");
            }
        });
        Self {
            commands,
            positions,
            speed,
            worker: Some(worker),
        }
    }
    pub fn set(&self, id: Instant, t: Transport, gain: f32) {
        let _ = self.speed.send(t.speed);
        let _ = self.commands.send((id, t, gain));
    }
    pub fn anchor(&self, id: Instant) -> Option<Instant> {
        self.positions
            .try_iter()
            .filter(|(epoch, _, _)| *epoch == id)
            .last()
            .map(|(_, at, n)| at - Duration::from_secs_f64(n as f64 / RATE as f64))
    }
    pub fn finish(mut self) {
        drop(self.commands);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

trait Sink {
    fn reset(&mut self) -> Result<(), String>;
    fn played(&mut self) -> Result<u64, String>;
    fn write(&mut self, block: &[Sample; BLOCK]) -> Result<(), String>;
}
struct Silent(Instant, u64);
impl Sink for Silent {
    fn reset(&mut self) -> Result<(), String> {
        self.0 = Instant::now();
        self.1 = 0;
        Ok(())
    }
    fn played(&mut self) -> Result<u64, String> {
        Ok(((self.0.elapsed().as_secs_f64() * RATE as f64) as u64).min(self.1))
    }
    fn write(&mut self, _: &[Sample; BLOCK]) -> Result<(), String> {
        if self.1 == 0 {
            self.0 = Instant::now();
        }
        self.1 += BLOCK as u64;
        Ok(())
    }
}
fn sink() -> Result<Box<dyn Sink>, String> {
    if std::env::var_os("RENDOM_SOUND_NULL").is_some() {
        return Ok(Box::new(Silent(Instant::now(), 0)));
    }
    #[cfg(windows)]
    {
        Ok(Box::new(device::Wave::open()?))
    }
    #[cfg(not(windows))]
    {
        Err("no backend for this platform".into())
    }
}

// The device queue owns six 10 ms blocks. No driver callback is installed.
// Only fill() runs on the sample path. The feeder also handles control messages
// between blocks, independently of presentation and file loading.
fn output(
    rx: mpsc::Receiver<(Instant, Transport, f32)>,
    decoded: mpsc::Receiver<(f64, Vec<Sample>)>,
    tx: mpsc::SyncSender<(Instant, Instant, u64)>,
) -> Result<(), String> {
    let Ok((mut epoch, mut t, mut gain)) = rx.recv() else {
        return Ok(());
    };
    let mut device = sink()?;
    let mut queued = 0u64;
    let mut pcm = Vec::new();
    let mut underruns = 0;
    let mut longest = Duration::ZERO;
    let mut reset = true;
    let mut base = 0;
    let mut rate = 1.;
    loop {
        match rx.recv_timeout(Duration::from_millis(3)) {
            Ok((id, next, volume)) => {
                if id != epoch {
                    reset = true;
                    epoch = id;
                }
                t = next;
                gain = volume;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(_) => {}
        }
        if let Some((speed, data)) = decoded.try_iter().last() {
            rate = speed;
            pcm = data;
        }
        if reset {
            device.reset()?;
            queued = 0;
            base = 0;
            reset = false;
        }
        if pcm.is_empty() || rate != t.speed {
            continue;
        }
        let played = device.played()?;
        if queued > 0 && played >= queued && !t.paused {
            underruns += 1;
        }
        if queued == 0 && !t.paused {
            // Preserve the attack on ordinary starts and seeks. If a replacement
            // takes longer to load, join the already running fallback clock.
            let delay = epoch.elapsed();
            if delay > Duration::from_millis(32) {
                base = (delay.as_secs_f64() * RATE as f64) as u64;
            }
        }
        if !t.paused {
            let _ = tx.try_send((epoch, Instant::now(), base + played));
        }
        while queued < played / BLOCK as u64 * BLOCK as u64 + (DEPTH * BLOCK) as u64
            && (!t.paused || t.scrub && queued < (RATE / 12) as u64)
        {
            let mut block = [[0.; 2]; BLOCK];
            let started = Instant::now();
            t.fill(&pcm, (base + queued) as usize, gain, &mut block);
            device.write(&block)?;
            longest = longest.max(started.elapsed());
            queued += BLOCK as u64;
        }
    }
    eprintln!("Sound: {underruns} underruns, longest fill and submit {longest:?}");
    Ok(())
}

fn resample(input: &[Sample], speed: f64) -> Vec<Sample> {
    if speed == 1. {
        return input.to_vec();
    }
    (0..(input.len() as f64 / speed).ceil() as usize)
        .map(|i| {
            let p = i as f64 * speed;
            let a = input[p as usize];
            let b = input.get(p as usize + 1).unwrap_or(&a);
            std::array::from_fn(|c| a[c] + (b[c] - a[c]) * p.fract() as f32)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seek_loop_scrub_and_speed() {
        let mut t = Transport {
            first: 1,
            last: 2,
            frame: 2,
            fps: 24.,
            speed: 1.,
            looping: true,
            paused: false,
            scrub: false,
        };
        let tone: Vec<_> = (0..6000).map(|i| [(i as f32 / 50.).sin(); 2]).collect();
        let mut block = [[0.; 2]; 2];
        t.fill(&tone, 1999, 1., &mut block);
        assert_eq!(block, [tone[5999], tone[2000]]);
        t.looping = false;
        t.fill(&tone, 1999, 1., &mut block);
        assert_eq!(block[1], [0.; 2]);
        t.paused = true;
        t.scrub = true;
        t.frame = 1;
        t.fill(&tone, 200, 1., &mut block);
        assert_eq!(block[0], tone[2200]);
        t.fill(&tone, 4000, 1., &mut block);
        assert_eq!(block, [[0.; 2]; 2]);
        t.speed = 2.;
        t.paused = false;
        t.fill(&resample(&tone, 2.), 0, 1., &mut block);
        assert_eq!(block, [tone[2000], tone[2002]]);
    }
}
