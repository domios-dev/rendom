//! Polled WinMM output. Prepared storage stays pinned until returned by the driver.
use super::{BLOCK, DEPTH, RATE, Sample, Sink};
use windows_sys::Win32::Media::{Audio::*, MMTIME, TIME_BYTES, TIME_MS, TIME_SAMPLES};

const SIZE: u32 = size_of::<WAVEHDR>() as u32;
struct Buffer {
    header: WAVEHDR,
    data: [Sample; BLOCK],
}
pub(super) struct Wave {
    handle: HWAVEOUT,
    buffers: Vec<*mut Buffer>,
    next: usize,
    last: u32,
    total: u64,
}

fn check(code: u32) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("Windows audio error {code}"))
    }
}

impl Wave {
    pub fn open() -> Result<Self, String> {
        let mut handle = std::ptr::null_mut();
        let fmt = WAVEFORMATEX {
            wFormatTag: 3,
            nChannels: 2,
            nSamplesPerSec: RATE as u32,
            nAvgBytesPerSec: RATE as u32 * 8,
            nBlockAlign: 8,
            wBitsPerSample: 32,
            cbSize: 0,
        };
        // SAFETY: synchronous open with no callback. The device is confined to this thread.
        unsafe {
            check(waveOutOpen(&mut handle, WAVE_MAPPER, &fmt, 0, 0, 0))?;
        }
        let mut out = Self {
            handle,
            buffers: Vec::with_capacity(DEPTH),
            next: 0,
            last: 0,
            total: 0,
        };
        for _ in 0..DEPTH {
            let mut b = Box::new(Buffer {
                header: WAVEHDR::default(),
                data: [[0.; 2]; BLOCK],
            });
            b.header.lpData = b.data.as_mut_ptr().cast();
            b.header.dwBufferLength = (BLOCK * 8) as u32;
            let ptr = Box::into_raw(b);
            // SAFETY: heap address remains valid until unprepare in Drop.
            unsafe {
                if let Err(e) = check(waveOutPrepareHeader(handle, &raw mut (*ptr).header, SIZE)) {
                    drop(Box::from_raw(ptr));
                    return Err(e);
                }
            }
            out.buffers.push(ptr);
        }
        Ok(out)
    }
}
impl Sink for Wave {
    fn reset(&mut self) -> Result<(), String> {
        self.next = 0;
        self.total = 0;
        self.last = 0;
        unsafe { check(waveOutReset(self.handle)) }
    }
    fn played(&mut self) -> Result<u64, String> {
        let mut time = MMTIME {
            wType: TIME_SAMPLES,
            ..Default::default()
        };
        // SAFETY: read only the union member selected by the returned type.
        let now = unsafe {
            check(waveOutGetPosition(
                self.handle,
                &mut time,
                size_of::<MMTIME>() as u32,
            ))?;
            match time.wType {
                TIME_SAMPLES => time.u.sample,
                TIME_BYTES => time.u.cb / 8,
                TIME_MS => time.u.ms.wrapping_mul(48),
                _ => return Err("unsupported device clock".into()),
            }
        };
        let delta = now.wrapping_sub(self.last);
        if delta < i32::MAX as u32 {
            self.total += delta as u64;
            self.last = now;
        }
        Ok(self.total)
    }
    fn write(&mut self, block: &[Sample; BLOCK]) -> Result<(), String> {
        let ptr = self.buffers[self.next];
        // SAFETY: unprepare confirms ownership before any writes to a recycled block.
        unsafe {
            let hdr = &raw mut (*ptr).header;
            check(waveOutUnprepareHeader(self.handle, hdr, SIZE))?;
            (*ptr).data = *block;
            check(waveOutPrepareHeader(self.handle, hdr, SIZE))?;
            check(waveOutWrite(self.handle, hdr, SIZE))?;
        }
        self.next = (self.next + 1) % DEPTH;
        Ok(())
    }
}
impl Drop for Wave {
    fn drop(&mut self) {
        // SAFETY: reset returns pending buffers. Never free driver-owned memory on error.
        unsafe {
            waveOutReset(self.handle);
            for ptr in self.buffers.drain(..) {
                if waveOutUnprepareHeader(self.handle, &raw mut (*ptr).header, SIZE) == 0 {
                    drop(Box::from_raw(ptr));
                }
            }
            waveOutClose(self.handle);
        }
    }
}
