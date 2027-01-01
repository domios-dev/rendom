//! Plays stereo film samples and reports their time at the output device.
//!
//! ```
//! use rendom_core::Tick;
//! use rendom_speaker::Speaker;
//!
//! let mut speaker = Speaker::silent();
//! let generation = speaker.begin(Tick(48_000), 1.0);
//! let samples = [[0.0; 2]; 480];
//! assert_eq!(speaker.feed(generation, &samples), 480);
//! assert_eq!(speaker.heard().generation, generation);
//! ```

use rendom_core::{Error, Failure, TICKS_PER_SECOND, Tick};
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[cfg(any(windows, target_os = "macos"))]
mod device;

const CAPACITY: u64 = 8192;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Generation(u64);

/// An output clock anchor. Playback for a new generation starts at `instant` or later.
#[derive(Clone, Copy, Debug)]
pub struct Heard {
    pub generation: Generation,
    pub tick: Tick,
    pub instant: Instant,
    pub gaps: u64,
    pub ready: bool,
    pub failed: bool,
    pub longest_turn: Duration,
    speed: f64,
    start: f64,
    position: f64,
}

impl Heard {
    pub fn tick_at(self, instant: Instant) -> Tick {
        Tick(self.position_at(instant).round() as i64)
    }

    pub fn position_at(self, instant: Instant) -> f64 {
        let elapsed = if instant >= self.instant {
            (instant - self.instant).as_secs_f64()
        } else {
            -(self.instant - instant).as_secs_f64()
        };
        let ticks = elapsed * self.speed * TICKS_PER_SECOND as f64;
        (self.position + ticks).max(self.start)
    }
}

/// A single producer writes ahead of the device. Only the callback consumes the real ring.
struct Ring {
    samples: Box<[AtomicU64]>,
    written: AtomicU64,
    read: AtomicU64,
    gain: AtomicU32,
    gaps: AtomicU64,
    longest_ns: AtomicU64,
    failed: AtomicBool,
    origin: Instant,
    // The callback publishes the device frame and its predicted playback instant together.
    clock_version: AtomicU64,
    clock_frame: AtomicU64,
    clock_nanos: AtomicU64,
}

impl Ring {
    fn new() -> Self {
        Self {
            samples: (0..CAPACITY).map(|_| AtomicU64::new(0)).collect(),
            written: AtomicU64::new(0),
            read: AtomicU64::new(0),
            gain: AtomicU32::new(1.0_f32.to_bits()),
            gaps: AtomicU64::new(0),
            longest_ns: AtomicU64::new(0),
            failed: AtomicBool::new(false),
            origin: Instant::now(),
            clock_version: AtomicU64::new(0),
            clock_frame: AtomicU64::new(0),
            clock_nanos: AtomicU64::new(0),
        }
    }

    fn reset(&self) {
        self.written.store(0, Ordering::Relaxed);
        self.read.store(0, Ordering::Relaxed);
        self.clock_version.store(0, Ordering::SeqCst);
        self.failed.store(false, Ordering::Relaxed);
    }

    fn put(&self, frame: u64, [left, right]: [f32; 2]) {
        let bits = u64::from(left.to_bits()) | (u64::from(right.to_bits()) << 32);
        self.samples[(frame % CAPACITY) as usize].store(bits, Ordering::Relaxed);
    }

    #[cfg(any(test, windows, target_os = "macos"))]
    fn get(&self, frame: u64) -> [f32; 2] {
        let bits = self.samples[(frame % CAPACITY) as usize].load(Ordering::Relaxed);
        [
            f32::from_bits(bits as u32),
            f32::from_bits((bits >> 32) as u32),
        ]
    }

    #[cfg(any(test, windows, target_os = "macos"))]
    fn publish(&self, frame: u64, at: Instant) {
        self.clock_version.fetch_add(1, Ordering::SeqCst);
        self.clock_frame.store(frame, Ordering::SeqCst);
        self.clock_nanos.store(
            at.saturating_duration_since(self.origin).as_nanos() as u64,
            Ordering::SeqCst,
        );
        self.clock_version.fetch_add(1, Ordering::SeqCst);
    }

    fn anchor(&self) -> Option<(u64, Instant)> {
        loop {
            let version = self.clock_version.load(Ordering::SeqCst);
            if version == 0 {
                return None;
            }
            if version % 2 == 0 {
                let frame = self.clock_frame.load(Ordering::SeqCst);
                let nanos = self.clock_nanos.load(Ordering::SeqCst);
                if version == self.clock_version.load(Ordering::SeqCst) {
                    return Some((frame, self.origin + Duration::from_nanos(nanos)));
                }
            }
            std::hint::spin_loop();
        }
    }
}

#[cfg(any(test, windows, target_os = "macos"))]
#[derive(Default)]
struct Callback {
    in_gap: bool,
}

#[cfg(any(test, windows, target_os = "macos"))]
impl Callback {
    fn consume(&mut self, ring: &Ring, frames: usize, mut put: impl FnMut([f32; 2])) -> u64 {
        let first = ring.read.load(Ordering::Relaxed);
        let written = ring.written.load(Ordering::Acquire);
        let gap = written.saturating_sub(first) < frames as u64;
        if gap && !self.in_gap {
            ring.gaps.fetch_add(1, Ordering::Relaxed);
        }
        self.in_gap = gap;
        for frame in first..first + frames as u64 {
            put(if frame < written { ring.get(frame) } else { [0.0; 2] });
        }
        // The device has consumed these positions even when it had to output silence.
        ring.read.store(first + frames as u64, Ordering::Release);
        first
    }
}

enum Output {
    Silent(Cell<Option<Instant>>),
    #[cfg(test)]
    Fake { channels: usize },
    #[cfg(any(windows, target_os = "macos"))]
    Device(device::Device),
}

pub struct Speaker {
    output: Output,
    ring: Arc<Ring>,
    generation: Generation,
    start: f64,
    speed: f64,
    rate: u32,
    phase: f64,
    silent_in_gap: Cell<bool>,
}

impl Speaker {
    pub fn open() -> Result<Self, Error> {
        #[cfg(any(windows, target_os = "macos"))]
        {
            let device = device::Device::open()?;
            let rate = device.rate();
            Ok(Self::with_output(Output::Device(device), rate))
        }
        #[cfg(not(any(windows, target_os = "macos")))]
        Err(device_error("No output backend for this platform"))
    }

    pub fn silent() -> Self {
        Self::with_output(Output::Silent(Cell::new(None)), TICKS_PER_SECOND as u32)
    }

    fn with_output(output: Output, rate: u32) -> Self {
        Self {
            output,
            ring: Arc::new(Ring::new()),
            generation: Generation::default(),
            start: 0.0,
            speed: 1.0,
            rate,
            phase: 0.0,
            silent_in_gap: Cell::new(false),
        }
    }

    /// Retire the device stream before discarding its generation's software queue.
    pub fn begin(&mut self, at: Tick, speed: f64) -> Generation {
        self.begin_at(at.0 as f64, speed)
    }

    /// Begin from a fractional 48 kHz sample position.
    pub fn begin_at(&mut self, at: f64, speed: f64) -> Generation {
        match &mut self.output {
            Output::Silent(start) => start.set(None),
            #[cfg(test)]
            Output::Fake { .. } => (),
            #[cfg(any(windows, target_os = "macos"))]
            Output::Device(device) => device.clear(),
        }
        self.ring.reset();
        self.silent_in_gap.set(false);
        self.generation.0 += 1;
        self.start = at;
        self.speed = if speed.is_finite() && speed > 0.0 {
            speed
        } else {
            1.0
        };
        self.phase = at.fract();
        self.generation
    }

    /// Stop output immediately, including any queued frames.
    pub fn stop(&mut self) {
        self.begin_at(self.start, self.speed);
    }

    /// Reopen the current default endpoint off the callback. Begin a new generation
    /// before feeding again so the old format and queue cannot cross the switch.
    pub fn reopen(&mut self) -> Result<(), Error> {
        #[cfg(any(windows, target_os = "macos"))]
        if matches!(self.output, Output::Device(_)) {
            let device = device::Device::open()?;
            let rate = device.rate();
            self.replace_output(Output::Device(device), rate);
        }
        Ok(())
    }

    #[cfg(any(test, windows, target_os = "macos"))]
    fn replace_output(&mut self, output: Output, rate: u32) {
        self.output = output;
        self.rate = rate;
        self.begin_at(self.start, self.speed);
    }

    /// Apply the listener's gain as frames leave the queue.
    pub fn volume(&mut self, gain: f32) {
        let gain = if gain.is_finite() {
            gain.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.ring.gain.store(gain.to_bits(), Ordering::Relaxed);
    }

    /// Take a prefix of contiguous 48 kHz samples. Feed the remainder next.
    pub fn feed(&mut self, of: Generation, samples: &[[f32; 2]]) -> usize {
        if of != self.generation || of == Generation::default() || samples.is_empty() {
            return 0;
        }
        if self.ring.failed.load(Ordering::Relaxed) {
            return 0;
        }
        self.silent_position(Instant::now());
        let mut written = self.ring.written.load(Ordering::Relaxed);
        let read = self.ring.read.load(Ordering::Acquire);
        let limit = read + CAPACITY;
        let step = self.speed * TICKS_PER_SECOND as f64 / f64::from(self.rate);
        if written < read {
            self.phase += (read - written) as f64 * step;
            written = read;
            self.ring.written.store(written, Ordering::Release);
        }
        let first = written;
        while written < limit {
            let index = self.phase as usize;
            let Some(&sample) = samples.get(index) else {
                break;
            };
            let mix = self.phase.fract() as f32;
            let sample = if mix == 0.0 {
                sample
            } else {
                let Some(&after) = samples.get(index + 1) else {
                    break;
                };
                std::array::from_fn(|i| sample[i] + (after[i] - sample[i]) * mix)
            };
            self.ring.put(written, sample);
            written += 1;
            self.phase += step;
        }
        let taken = (self.phase as usize).min(samples.len());
        self.phase -= taken as f64;
        if written > first {
            self.ring.written.store(written, Ordering::Release);
            match &mut self.output {
                #[cfg(test)]
                Output::Fake { .. } => (),
                Output::Silent(start) => {
                    let now = Instant::now();
                    if start.get().is_none() {
                        start.set(Some(now));
                    }
                }
                #[cfg(any(windows, target_os = "macos"))]
                Output::Device(device) => {
                    if device.start(&self.ring).is_err() {
                        self.ring.failed.store(true, Ordering::Release);
                    }
                }
            }
        }
        taken
    }

    pub fn heard(&self) -> Heard {
        let now = Instant::now();
        let anchor = match &self.output {
            #[cfg(test)]
            Output::Fake { .. } => self.ring.anchor(),
            Output::Silent(start) => {
                self.silent_position(now);
                start.get().map(|at| {
                    let frame = self.ring.read.load(Ordering::Relaxed);
                    (
                        frame,
                        at + Duration::from_secs_f64(frame as f64 / f64::from(self.rate)),
                    )
                })
            }
            #[cfg(any(windows, target_os = "macos"))]
            Output::Device(_) => self.ring.anchor(),
        };
        let (frame, instant) = anchor.unwrap_or((0, now));
        let offset = frame as f64 * self.speed * TICKS_PER_SECOND as f64 / f64::from(self.rate);
        let position = self.start + offset;
        Heard {
            generation: self.generation,
            tick: Tick(position.round() as i64),
            instant,
            gaps: self.ring.gaps.load(Ordering::Relaxed),
            ready: anchor.is_some(),
            failed: self.ring.failed.load(Ordering::Acquire),
            longest_turn: Duration::from_nanos(self.ring.longest_ns.load(Ordering::Relaxed)),
            speed: self.speed,
            start: self.start,
            position,
        }
    }

    fn silent_position(&self, now: Instant) {
        if let Output::Silent(start) = &self.output
            && let Some(at) = start.get()
        {
            let elapsed = now.saturating_duration_since(at).as_secs_f64();
            let frame = (elapsed * f64::from(self.rate)) as u64;
            let available = self.ring.written.load(Ordering::Relaxed);
            self.ring.read.store(frame, Ordering::Relaxed);
            let gap = frame > available;
            if gap && !self.silent_in_gap.replace(gap) {
                self.ring.gaps.fetch_add(1, Ordering::Relaxed);
            }
            if !gap {
                self.silent_in_gap.set(false);
            }
        }
    }
}

fn device_error(message: impl std::fmt::Display) -> Error {
    Error::new(
        Failure::Engine,
        "sound.device",
        format!("Audio output failed ({message})."),
        "Check the default output device.",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_skips_the_audio_under_an_empty_callback_at_both_speeds() {
        for speed in [1.0, 2.0] {
            let mut speaker = Speaker::with_output(Output::Fake { channels: 2 }, 48_000);
            let generation = speaker.begin(Tick(0), speed);
            let mut output = Callback::default();
            output.consume(&speaker.ring, 4_800, |sample| assert_eq!(sample, [0.0; 2]));
            let pcm: Vec<_> = (0..20_000).map(|tick| [tick as f32; 2]).collect();
            speaker.feed(generation, &pcm);
            let mut resumed = [0.0; 2];
            let frame = output.consume(&speaker.ring, 1, |sample| resumed = sample);
            speaker.ring.publish(frame, Instant::now());
            assert_eq!(speaker.heard().tick, Tick((4800.0 * speed) as i64));
            assert_eq!(resumed, [speaker.heard().tick.0 as f32; 2]);
            assert_eq!(speaker.heard().gaps, 1);
        }
    }

    #[test]
    fn reopening_a_fake_endpoint_uses_its_new_rate_and_retires_the_queue() {
        let mut speaker = Speaker::with_output(Output::Fake { channels: 2 }, 48_000);
        let old = speaker.begin(Tick(0), 1.0);
        speaker.feed(old, &[[0.0; 2]; 480]);
        speaker.replace_output(Output::Fake { channels: 1 }, 96_000);
        let new = speaker.begin(Tick(1200), 1.0);
        assert_eq!(speaker.feed(old, &[[1.0; 2]; 480]), 0);
        assert_eq!(speaker.feed(new, &[[0.25, 0.75]; 480]), 479);
        assert_eq!(speaker.ring.written.load(Ordering::Relaxed), 959);
        assert!(speaker.heard().tick >= Tick(1200));
        let Output::Fake { channels } = speaker.output else { unreachable!() };
        assert_eq!(channels, 1);
        #[cfg(any(windows, target_os = "macos"))]
        {
            let mut frame = vec![0.0; channels];
            Callback::default().consume(&speaker.ring, 1, |sample| {
                device::write_output(&mut frame, sample, 1.0);
            });
            assert_eq!(frame, [0.5]);
        }
    }

    #[test]
    fn begin_discards_samples_and_rejects_the_previous_generation() {
        let mut speaker = Speaker::silent();
        let first = speaker.begin(Tick(24), 1.0);
        assert_eq!(speaker.feed(first, &[[0.25, 0.75]; 480]), 480);
        let second = speaker.begin(Tick(400), 2.0);
        assert!(!speaker.heard().ready);
        assert_eq!(speaker.heard().tick, Tick(400));
        assert_eq!(speaker.ring.written.load(Ordering::Relaxed), 0);
        assert_eq!(speaker.feed(first, &[[1.0; 2]; 480]), 0);
        assert_eq!(speaker.feed(second, &[[0.0; 2]; 480]), 480);
        assert_eq!(speaker.ring.written.load(Ordering::Relaxed), 240);
        assert_eq!(speaker.heard().generation, second);
    }

    #[test]
    fn conversion_keeps_fraction_when_a_feed_ends() {
        let mut speaker = Speaker::with_output(Output::Silent(Cell::new(None)), 96_000);
        let generation = speaker.begin(Tick(0), 1.0);
        assert_eq!(speaker.feed(generation, &[[0.0; 2], [1.0; 2]]), 1);
        assert_eq!(speaker.ring.written.load(Ordering::Relaxed), 3);
        assert_eq!(speaker.feed(generation, &[[1.0; 2], [0.0; 2]]), 1);
        let middle = speaker.ring.samples[3].load(Ordering::Relaxed);
        assert_eq!(
            [
                f32::from_bits(middle as u32),
                f32::from_bits((middle >> 32) as u32)
            ],
            [0.5; 2]
        );
    }
}
