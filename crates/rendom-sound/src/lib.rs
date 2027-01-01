//! Decode a finished mix into 48 kHz stereo film samples.
use std::{path::Path, process::Command};

pub type Sample = [f32; 2];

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
