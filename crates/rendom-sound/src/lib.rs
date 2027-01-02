//! Decode a finished mix into 48 kHz stereo film samples.
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

pub type Sample = [f32; 2];

pub fn decode(path: &Path) -> Result<Vec<Sample>, String> {
    decode_while(path, || true)
}

/// Decode off the playback thread and reap the decoder when the owner stops waiting.
pub fn decode_while(path: &Path, mut keep: impl FnMut() -> bool) -> Result<Vec<Sample>, String> {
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
    let mut child = cmd
        .args([
            "-nostdin",
            "-v",
            "error",
            "-xerror",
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
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ffmpeg: {e}"))?;
    fn read_all(mut pipe: impl Read + Send + 'static) -> thread::JoinHandle<std::io::Result<Vec<u8>>> {
        thread::spawn(move || {
            let mut bytes = Vec::new();
            pipe.read_to_end(&mut bytes)?;
            Ok(bytes)
        })
    }
    let stdout = read_all(child.stdout.take().expect("decoder stdout"));
    let stderr = read_all(child.stderr.take().expect("decoder stderr"));
    let status = loop {
        if !keep() {
            let _ = child.kill();
            let _ = child.wait();
            break Err("Audio decoding stopped".to_owned());
        }
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => thread::sleep(Duration::from_millis(10)),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                break Err(error.to_string());
            }
        }
    };
    let finish = |read: thread::JoinHandle<std::io::Result<Vec<u8>>>| {
        read.join().map_err(|_| "Audio decoder pipe stopped".to_owned())?
            .map_err(|error| error.to_string())
    };
    let output = finish(stdout);
    let errors = finish(stderr);
    let status = status?;
    let output = output?;
    let errors = errors?;
    if !status.success() || output.is_empty() || output.len() % 8 != 0 {
        return Err(format!(
            "{}: {}",
            path.display(),
            String::from_utf8_lossy(&errors)
        ));
    }
    Ok(output
        .chunks_exact(8)
        .map(|p| {
            std::array::from_fn(|i| {
                let v = f32::from_le_bytes(p[i * 4..i * 4 + 4].try_into().unwrap());
                if v.is_finite() { v } else { 0. }
            })
        })
        .collect())
}

/// Source of contiguous 48 kHz stereo blocks for a film position.
pub trait BlockSource {
    fn block(&self, out: &mut [Sample], request: Block) -> usize;
}

pub struct Block {
    pub from: i64,
    pub end: i64,
    pub tail: i64,
    pub scrub: Option<(i64, i64, i64)>,
    pub looping: Option<(i64, i64)>,
}

pub struct Mix(pub Vec<Sample>);

impl BlockSource for Mix {
    fn block(&self, out: &mut [Sample], block: Block) -> usize {
        let count = if block.looping.is_some() {
            out.len()
        } else {
            (block.end.saturating_add(block.tail) - block.from).clamp(0, out.len() as i64) as usize
        };
        for (offset, sample) in out[..count].iter_mut().enumerate() {
            let time = block.from + offset as i64;
            let pos = match block.looping {
                Some((first, stop)) if time >= stop => first + (time - stop) % (stop - first),
                _ => time,
            };
            let gain = match block.scrub {
                Some((start, len, fade)) => {
                    let age = pos - start;
                    age.min(len - age).clamp(0, fade) as f32 / fade as f32
                }
                None if pos < block.end => 1.0,
                None => 0.0,
            };
            *sample = usize::try_from(pos).ok().and_then(|i| self.0.get(i)).copied()
                .unwrap_or_default().map(|channel| channel * gain);
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_decode_rejects_truncated_media_and_owned_decode_can_cancel() {
        let path = std::env::temp_dir().join(format!("rendom-incomplete-audio-{}.wav", std::process::id()));
        let mut wav = b"RIFF".to_vec();
        wav.extend_from_slice(&192_036_u32.to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes());
        wav.extend_from_slice(&48_000_u32.to_le_bytes());
        wav.extend_from_slice(&192_000_u32.to_le_bytes());
        wav.extend_from_slice(&4_u16.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&192_000_u32.to_le_bytes());
        wav.resize(19_244, 0);
        std::fs::write(&path, &wav).unwrap();
        let truncated = decode(&path);
        wav.resize(192_044, 0);
        std::fs::write(&path, &wav).unwrap();
        let cancelled = decode_while(&path, || false);
        let whole = decode(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(whole.unwrap().len(), 48_000);
        assert!(truncated.is_err());
        assert_eq!(cancelled.unwrap_err(), "Audio decoding stopped");
    }
}
pub mod film;
