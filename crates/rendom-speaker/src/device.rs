//! CPAL output. Queue construction, resampling, and stream replacement are on the producer.
use super::{Callback, Ring, device_error};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample};
use rendom_core::Error;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

pub(super) struct Device {
    endpoint: cpal::Device,
    config: cpal::StreamConfig,
    format: SampleFormat,
    stream: Option<cpal::Stream>,
}

impl Device {
    pub(super) fn open() -> Result<Self, Error> {
        let endpoint = cpal::default_host()
            .default_output_device()
            .ok_or_else(|| device_error("No default output device"))?;
        let config = endpoint.default_output_config().map_err(device_error)?;
        Ok(Self {
            endpoint,
            config: config.config(),
            format: config.sample_format(),
            stream: None,
        })
    }

    pub(super) fn rate(&self) -> u32 {
        self.config.sample_rate
    }

    pub(super) fn clear(&mut self) {
        // CPAL joins its WASAPI worker and releases the audio client when the stream is dropped.
        self.stream = None;
    }

    pub(super) fn start(&mut self, source: &Arc<Ring>) -> Result<(), Error> {
        if self.stream.is_some() {
            return Ok(());
        }
        let clocks = Arc::new(OnceLock::new());
        let stream = match self.format {
            SampleFormat::I8 => self.build::<i8>(source, &clocks),
            SampleFormat::I16 => self.build::<i16>(source, &clocks),
            SampleFormat::I24 => self.build::<cpal::I24>(source, &clocks),
            SampleFormat::I32 => self.build::<i32>(source, &clocks),
            SampleFormat::I64 => self.build::<i64>(source, &clocks),
            SampleFormat::U8 => self.build::<u8>(source, &clocks),
            SampleFormat::U16 => self.build::<u16>(source, &clocks),
            SampleFormat::U24 => self.build::<cpal::U24>(source, &clocks),
            SampleFormat::U32 => self.build::<u32>(source, &clocks),
            SampleFormat::U64 => self.build::<u64>(source, &clocks),
            SampleFormat::F32 => self.build::<f32>(source, &clocks),
            SampleFormat::F64 => self.build::<f64>(source, &clocks),
            format => {
                return Err(device_error(format!(
                    "Unsupported output sample format {format}"
                )));
            }
        }
        .map_err(device_error)?;
        let before = Instant::now();
        let host = stream.now();
        let _ = clocks.set((before + before.elapsed() / 2, host));
        stream.play().map_err(device_error)?;
        self.stream = Some(stream);
        Ok(())
    }

    fn build<T: SizedSample + FromSample<f32>>(
        &self,
        source: &Arc<Ring>,
        clocks: &Arc<OnceLock<(Instant, cpal::StreamInstant)>>,
    ) -> Result<cpal::Stream, cpal::Error> {
        let channels = usize::from(self.config.channels);
        let queue = Arc::clone(source);
        let errors = Arc::clone(source);
        let clocks = Arc::clone(clocks);
        let mut callback = Callback::default();
        self.endpoint.build_output_stream(
            self.config,
            move |samples: &mut [T], info| {
                let began = Instant::now();
                let frames = samples.len() / channels;
                let gain = f32::from_bits(queue.gain.load(Ordering::Relaxed));
                let mut out = samples.chunks_exact_mut(channels);
                let submitted = callback.consume(&queue, frames, |sample| {
                    write_output(out.next().expect("one output slice per frame"), sample, gain);
                });
                if let Some(&(wall, host)) = clocks.get() {
                    let at = wall + info.timestamp().playback.duration_since(host);
                    queue.publish(submitted, at);
                }
                queue
                    .longest_ns
                    .fetch_max(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            },
            move |error| match error.kind() {
                cpal::ErrorKind::Xrun => {
                    errors.gaps.fetch_add(1, Ordering::Relaxed);
                }
                cpal::ErrorKind::RealtimeDenied => {}
                _ => errors.failed.store(true, Ordering::Release),
            },
            Some(Duration::from_secs(2)),
        )
    }
}

pub(super) fn write_output<T: SizedSample + FromSample<f32>>(out: &mut [T], [left, right]: [f32; 2], gain: f32) {
    if let [mono] = out {
        *mono = T::from_sample((0.5 * (left + right) * gain).clamp(-1.0, 1.0));
    } else {
        out[0] = T::from_sample((left * gain).clamp(-1.0, 1.0));
        out[1] = T::from_sample((right * gain).clamp(-1.0, 1.0));
        out[2..].fill(T::EQUILIBRIUM);
    }
}
