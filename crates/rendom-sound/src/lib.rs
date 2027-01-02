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

/// Maximum decoded storage per mix, also the default for a single recording.
pub const DECODED_LIMIT: usize = 512_000_000;

/// Decode off the playback thread and reap the decoder when the owner stops waiting.
pub fn decode_while(path: &Path, keep: impl FnMut() -> bool) -> Result<Vec<Sample>, String> {
    decode_bounded(path, DECODED_LIMIT / std::mem::size_of::<Sample>(), keep)
}

/// Decode at most `max_frames` frames. A mono source is duplicated at unity;
/// stereo and multichannel sources use FFmpeg's normal stereo conversion.
pub fn decode_bounded(
    path: &Path,
    max_frames: usize,
    mut keep: impl FnMut() -> bool,
) -> Result<Vec<Sample>, String> {
    let file = path
        .canonicalize()
        .map_err(|_| "Recording could not be opened")?;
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
    let mut probe = audio_command("ffprobe");
    let channels = probe
        .args([
            "-v",
            "error",
            "-f",
            format,
            "-protocol_whitelist",
            "file",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=channels",
            "-of",
            "csv=p=0",
        ])
        .arg(&file)
        .output()
        .map_err(|_| "Could not start ffprobe")?;
    if !channels.status.success() {
        return Err("Invalid or unreadable recording".into());
    }
    let mono = channels.stdout.starts_with(b"1\r") || channels.stdout.starts_with(b"1\n");
    let mut cmd = audio_command("ffmpeg");
    cmd.args([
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
    .args(["-map", "0:a:0"]);
    if mono {
        cmd.args(["-af", "pan=stereo|c0=c0|c1=c0"]);
    }
    let mut child = cmd
        .args(["-ac", "2", "-ar", "48000", "-f", "f32le", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| "Could not start ffmpeg")?;
    let stdout = child.stdout.take().expect("decoder stdout");
    let decode = thread::spawn(move || {
        let mut reader = stdout;
        let mut samples = Vec::new();
        let mut bytes = [0; 32_768];
        let mut carry = 0;
        loop {
            let count = reader
                .read(&mut bytes[carry..])
                .map_err(|_| "Could not read decoded samples")?;
            if count == 0 {
                if carry != 0 {
                    return Err("Truncated decoded samples");
                }
                break;
            }
            let end = carry + count;
            let aligned = end - end % 8;
            let needed = samples.len() + aligned / 8;
            if needed > max_frames {
                return Err("Decoded audio exceeds the 512 MB mix limit");
            }
            if needed > samples.capacity() {
                let capacity = samples
                    .capacity()
                    .saturating_mul(2)
                    .max(16_384)
                    .max(needed)
                    .min(max_frames);
                samples.reserve_exact(capacity - samples.len());
            }
            samples.extend(bytes[..aligned].chunks_exact(8).map(|frame| {
                std::array::from_fn(|channel| {
                    let offset = channel * 4;
                    let value = f32::from_le_bytes(frame[offset..offset + 4].try_into().unwrap());
                    if value.is_finite() { value } else { 0.0 }
                })
            }));
            bytes.copy_within(aligned..end, 0);
            carry = end - aligned;
        }
        Ok(samples)
    });
    let status = loop {
        if !keep() {
            let _ = child.kill();
            let _ = child.wait();
            break Err("Audio decoding stopped");
        }
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => thread::sleep(Duration::from_millis(10)),
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break Err("Could not wait for ffmpeg");
            }
        }
    };
    let samples = decode.join().map_err(|_| "Audio decoder pipe stopped")?;
    let status = status?;
    let samples = samples?;
    if !status.success() || samples.is_empty() {
        return Err("Invalid, empty or truncated recording".into());
    }
    Ok(samples)
}

fn audio_command(program: &str) -> Command {
    let command = Command::new(program);
    #[cfg(windows)]
    let command = {
        use std::os::windows::process::CommandExt;
        let mut command = command;
        command.creation_flags(0x08000000);
        command
    };
    command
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
            *sample = usize::try_from(pos)
                .ok()
                .and_then(|i| self.0.get(i))
                .copied()
                .unwrap_or_default()
                .map(|channel| channel * gain);
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mono_decodes_at_unity_and_the_decode_budget_refuses_large_output() {
        let path = std::env::temp_dir().join(format!("rendom-mono-{}.wav", std::process::id()));
        let mut wav = b"RIFF".to_vec();
        let frames = 100_u32;
        wav.extend_from_slice(&(36 + 4 * frames).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt \x10\0\0\0\x03\0\x01\0");
        wav.extend_from_slice(&48_000_u32.to_le_bytes());
        wav.extend_from_slice(&192_000_u32.to_le_bytes());
        wav.extend_from_slice(b"\x04\0\x20\0data");
        wav.extend_from_slice(&(4 * frames).to_le_bytes());
        for _ in 0..frames {
            wav.extend_from_slice(&0.3_f32.to_le_bytes());
        }
        std::fs::write(&path, wav).unwrap();
        let decoded = decode(&path);
        let refused = decode_bounded(&path, 12, || true);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(decoded.unwrap(), vec![[0.3; 2]; frames as usize]);
        assert!(refused.unwrap_err().contains("512 MB"));
    }

    #[test]
    fn strict_decode_rejects_truncated_media_and_owned_decode_can_cancel() {
        let path = std::env::temp_dir().join(format!(
            "rendom-incomplete-audio-{}.wav",
            std::process::id()
        ));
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
pub mod ear;
pub mod film;
pub mod place;
pub mod room;
pub mod settings;
pub(crate) mod stage;
