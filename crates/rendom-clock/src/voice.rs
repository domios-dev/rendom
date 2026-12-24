use crate::model::{DEFAULT_PREROLL_TICKS, WordTiming};
use rendom_core::{Error, Failure, TICKS_PER_SECOND, Tick};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Entry parsed from a `lines.json` file.
#[derive(Debug, Clone, PartialEq)]
pub struct LineSpec {
    pub id: String,
    pub start_seconds: f64,
    pub text: String,
}

/// Character-level voice alignment JSON produced by the voice tool.
#[derive(Debug, Deserialize)]
struct CharAlignmentJson {
    characters: Vec<String>,
    character_start_times_seconds: Vec<f64>,
    character_end_times_seconds: Vec<f64>,
}

/// Extracted spoken text and word timings from a character-alignment take JSON.
#[derive(Debug, Clone)]
pub struct ExtractedTakeWords {
    /// Start time of the first spoken character in the original audio (seconds).
    pub first_spoken_sec: f64,
    /// End time of the last character in the alignment JSON (seconds).
    pub last_char_end_sec: f64,
    /// Spoken text (with any leading `[style]` direction stripped).
    pub text: String,
    /// Words relative to `first_spoken_sec`.
    pub words: Vec<WordTiming>,
}

/// Parse `lines.json` in either the tuple array form (`[[start_sec, id, text], ...]`,
/// as in `domios-promo/film/hogwarts/sound/r4/lines.json` and `sound/lines.json`)
/// or an array of objects (`[{"id": "...", "text": "...", "start": 0.3}, ...]`).
pub fn parse_lines_json(path: &Path) -> Result<Vec<LineSpec>, Error> {
    let bytes = fs::read(path).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "clock.io",
            format!("cannot read lines file {}: {e}", path.display()),
            "check the path to lines.json and retry",
        )
    })?;
    let val: Value = serde_json::from_slice(&bytes).map_err(|e| {
        Error::new(
            Failure::Refused,
            "clock.invalid_json",
            format!("invalid JSON in {}: {e}", path.display()),
            "fix the JSON syntax in lines.json",
        )
    })?;
    let arr = val.as_array().ok_or_else(|| {
        Error::new(
            Failure::Refused,
            "clock.invalid_json",
            format!("{} must be a JSON array of lines", path.display()),
            "provide [[start_sec, id, text], ...] in lines.json",
        )
    })?;

    let mut out = Vec::with_capacity(arr.len());
    for (idx, entry) in arr.iter().enumerate() {
        match entry {
            Value::Array(items) if items.len() >= 3 => {
                let start_seconds = items[0].as_f64().ok_or_else(|| {
                    Error::new(
                        Failure::Refused,
                        "clock.invalid_json",
                        format!("line entry {idx} has non-numeric start time"),
                        "each tuple must be [start_seconds, id, text]",
                    )
                })?;
                let id = items[1]
                    .as_str()
                    .ok_or_else(|| {
                        Error::new(
                            Failure::Refused,
                            "clock.invalid_json",
                            format!("line entry {idx} has non-string id"),
                            "each tuple must be [start_seconds, id, text]",
                        )
                    })?
                    .to_string();
                let text = items[2]
                    .as_str()
                    .ok_or_else(|| {
                        Error::new(
                            Failure::Refused,
                            "clock.invalid_json",
                            format!("line entry {idx} has non-string text"),
                            "each tuple must be [start_seconds, id, text]",
                        )
                    })?
                    .to_string();
                out.push(LineSpec {
                    id,
                    start_seconds,
                    text,
                });
            }
            Value::Object(map) => {
                let id = map
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        Error::new(
                            Failure::Refused,
                            "clock.invalid_json",
                            format!("line entry {idx} is missing string 'id'"),
                            "include 'id' and 'text' on every line entry",
                        )
                    })?
                    .to_string();
                let text = map
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        Error::new(
                            Failure::Refused,
                            "clock.invalid_json",
                            format!("line entry {idx} is missing string 'text'"),
                            "include 'id' and 'text' on every line entry",
                        )
                    })?
                    .to_string();
                let start_seconds = map.get("start").and_then(Value::as_f64).unwrap_or(0.0);
                out.push(LineSpec {
                    id,
                    start_seconds,
                    text,
                });
            }
            _ => {
                return Err(Error::new(
                    Failure::Refused,
                    "clock.invalid_json",
                    format!("unsupported line entry at index {idx} in {}", path.display()),
                    "use [start_seconds, id, text] or {\"id\", \"text\", \"start\"}",
                ));
            }
        }
    }
    Ok(out)
}

/// Extract word timings from ElevenLabs-style character alignment JSON bytes.
///
/// Mirrors the council's `clock.py`: skips any leading `[style]` tag and following spaces,
/// measures every word relative to the first spoken character, and strips `.,?!` separators.
pub fn extract_words_from_char_alignment(
    take_label: &str,
    json_bytes: &[u8],
) -> Result<ExtractedTakeWords, Error> {
    let parsed: CharAlignmentJson = serde_json::from_slice(json_bytes).map_err(|e| {
        Error::new(
            Failure::Refused,
            "clock.no_words",
            format!("take '{take_label}' has no valid character word times: {e}"),
            format!("re-export word times for take '{take_label}' before running rendom clock import"),
        )
    })?;

    let n = parsed.characters.len();
    if n == 0
        || parsed.character_start_times_seconds.len() != n
        || parsed.character_end_times_seconds.len() != n
    {
        return Err(Error::new(
            Failure::Refused,
            "clock.no_words",
            format!("take '{take_label}' has empty or mismatched character timing arrays"),
            format!("generate character word times for take '{take_label}'"),
        ));
    }

    // Find start of spoken text: if a leading `[...]` tag exists, skip past `]` and spaces.
    let after_tag = if parsed.characters.first().map(String::as_str) == Some("[") {
        match parsed.characters.iter().position(|c| c == "]") {
            Some(close_idx) => close_idx + 1,
            None => 0,
        }
    } else {
        0
    };

    let p = (after_tag..n)
        .find(|&q| parsed.characters[q] != " ")
        .ok_or_else(|| {
            Error::new(
                Failure::Refused,
                "clock.no_words",
                format!("take '{take_label}' contains no spoken characters"),
                format!("check take '{take_label}' and re-record or re-align word times"),
            )
        })?;

    let p0 = parsed.character_start_times_seconds[p];
    let last_char_end_sec = *parsed.character_end_times_seconds.last().unwrap();
    let text: String = parsed.characters[p..].concat();

    // Scan contiguous runs of characters that are not whitespace and not in `.,?!`.
    let mut words = Vec::new();
    let mut i = p;
    while i < n {
        if is_word_sep(&parsed.characters[i]) {
            i += 1;
            continue;
        }
        let start_idx = i;
        let mut word = String::new();
        while i < n && !is_word_sep(&parsed.characters[i]) {
            word.push_str(&parsed.characters[i]);
            i += 1;
        }
        let end_idx = i - 1;
        let start_tick = Tick::from_seconds(parsed.character_start_times_seconds[start_idx] - p0);
        let end_tick = Tick::from_seconds(parsed.character_end_times_seconds[end_idx] - p0);
        words.push(WordTiming::new(word, start_tick, end_tick));
    }

    if words.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "clock.no_words",
            format!("take '{take_label}' yielded 0 spoken words"),
            format!("check the alignment JSON for take '{take_label}'"),
        ));
    }

    Ok(ExtractedTakeWords {
        first_spoken_sec: p0,
        last_char_end_sec,
        text,
        words,
    })
}

fn is_word_sep(ch: &str) -> bool {
    ch.chars()
        .all(|c| c.is_whitespace() || matches!(c, '.' | ',' | '?' | '!'))
}

/// Parse a standalone word-list JSON file (e.g. `[["By", 0, 7680], ...]`, like `a08_later.json`
/// and `a08_long.json`), OR fall back to character-alignment JSON if an object is provided.
pub fn parse_words_file(path: &Path) -> Result<(Vec<WordTiming>, Option<ExtractedTakeWords>), Error> {
    let take_label = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("take")
        .to_string();
    let bytes = fs::read(path).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "clock.no_words",
            format!("cannot read word times file {}: {e}", path.display()),
            format!("ensure word times JSON exists for '{take_label}'"),
        )
    })?;
    let val: Value = serde_json::from_slice(&bytes).map_err(|e| {
        Error::new(
            Failure::Refused,
            "clock.no_words",
            format!("invalid JSON in word times file {}: {e}", path.display()),
            format!("fix or regenerate word times for '{take_label}'"),
        )
    })?;

    if val.is_array() {
        let words: Vec<WordTiming> = serde_json::from_value(val).map_err(|e| {
            Error::new(
                Failure::Refused,
                "clock.no_words",
                format!("take '{take_label}' word list is invalid: {e}"),
                "expected [[word, start_tick, end_tick], ...]",
            )
        })?;
        if words.is_empty() {
            return Err(Error::new(
                Failure::Refused,
                "clock.no_words",
                format!("take '{take_label}' has an empty word list"),
                format!("provide at least one timed word for '{take_label}'"),
            ));
        }
        Ok((words, None))
    } else {
        let extracted = extract_words_from_char_alignment(&take_label, &bytes)?;
        let words = extracted.words.clone();
        Ok((words, Some(extracted)))
    }
}

/// Compute `sha256(audio_bytes || words_json_bytes)` as a 64-char lowercase hex string.
pub fn hash_take_files(audio_path: &Path, words_path: &Path) -> Result<String, Error> {
    let audio = fs::read(audio_path).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "clock.io",
            format!("cannot read audio file {}: {e}", audio_path.display()),
            "check that the voice take audio file exists",
        )
    })?;
    let words = fs::read(words_path).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "clock.no_words",
            format!("cannot read word times file {}: {e}", words_path.display()),
            "generate word times JSON beside the audio take",
        )
    })?;
    let mut hasher = Sha256::new();
    hasher.update(&audio);
    hasher.update(&words);
    Ok(hex_lower(&hasher.finalize()))
}

/// Compute SHA-256 of a single file (e.g. the approved audio mix).
pub fn hash_single_file(path: &Path) -> Result<String, Error> {
    let bytes = fs::read(path).map_err(|e| {
        Error::new(
            Failure::NotFound,
            "clock.io",
            format!("cannot read file {}: {e}", path.display()),
            "check the file path and retry",
        )
    })?;
    Ok(hex_lower(&Sha256::digest(&bytes)))
}

/// Check whether `actual_full_hex` matches a stored `expected_hex` (supporting both full 64-char
/// hashes and the 16-char shortened hashes used in the council's trial `clock.json`).
pub fn hash_matches(expected_hex: &str, actual_full_hex: &str) -> bool {
    expected_hex.len() >= 16 && actual_full_hex.starts_with(expected_hex)
}

/// Compute the line's `[lead, tail]` span from its audio sample count (at 48 kHz) and alignment.
///
/// Mirrors `clock.py`:
/// `cut = max(0, T(p0) - 1920)`
/// `span = [-1920, max(audio_samples_48k - cut - 1920, T(last_char_end - p0))]`
pub fn compute_span(audio_samples_48k: i64, extracted: &ExtractedTakeWords) -> [Tick; 2] {
    let p0_ticks = Tick::from_seconds(extracted.first_spoken_sec).0;
    let cut = (p0_ticks - DEFAULT_PREROLL_TICKS).max(0);
    let audio_tail = audio_samples_48k - cut - DEFAULT_PREROLL_TICKS;
    let text_tail = Tick::from_seconds(extracted.last_char_end_sec - extracted.first_spoken_sec).0;
    [Tick(-DEFAULT_PREROLL_TICKS), Tick(audio_tail.max(text_tail))]
}

/// Return the number of 48,000 Hz mono samples in `audio_path`.
///
/// Parses uncompressed PCM `.wav` headers directly (zero subprocess cost in tests) and decodes
/// `.mp3` or other compressed formats via `ffmpeg -v error -i <path> -ac 1 -ar 48000 -f s16le -`,
/// matching the council's `clock.py`.
pub fn audio_duration_samples_48k(audio_path: &Path) -> Result<i64, Error> {
    if audio_path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
        && let Ok(samples) = wav_duration_samples_48k(audio_path) {
            return Ok(samples);
        }

    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            &audio_path.to_string_lossy(),
            "-ac",
            "1",
            "-ar",
            &TICKS_PER_SECOND.to_string(),
            "-f",
            "s16le",
            "-",
        ])
        .output()
        .map_err(|e| {
            Error::new(
                Failure::Engine,
                "clock.ffmpeg",
                format!("failed to run ffmpeg on {}: {e}", audio_path.display()),
                "ensure ffmpeg is installed and on PATH",
            )
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(Error::new(
            Failure::Engine,
            "clock.ffmpeg",
            format!(
                "ffmpeg could not decode {}: {}",
                audio_path.display(),
                stderr.trim()
            ),
            "verify the audio file is readable and not corrupted",
        ));
    }

    Ok((output.stdout.len() / 2) as i64)
}

/// Fast pure-Rust RIFF/WAVE duration reader for PCM WAV files.
fn wav_duration_samples_48k(path: &Path) -> Result<i64, ()> {
    let bytes = fs::read(path).map_err(|_| ())?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(());
    }
    let mut offset = 12usize;
    let mut sample_rate: Option<u32> = None;
    let mut block_align: Option<u16> = None;
    let mut data_len: Option<u32> = None;

    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap());
        let body_start = offset + 8;
        let body_end = body_start.saturating_add(size as usize);
        if body_end > bytes.len() {
            return Err(());
        }
        if id == b"fmt " && size >= 16 {
            let sr = u32::from_le_bytes(bytes[body_start + 4..body_start + 8].try_into().unwrap());
            let ba = u16::from_le_bytes(bytes[body_start + 12..body_start + 14].try_into().unwrap());
            sample_rate = Some(sr);
            block_align = Some(ba);
        } else if id == b"data" {
            data_len = Some(size);
        }
        offset = body_end + (size as usize % 2);
    }

    let (Some(sr), Some(ba), Some(dlen)) = (sample_rate, block_align, data_len) else {
        return Err(());
    };
    if sr == 0 || ba == 0 {
        return Err(());
    }
    let native_frames = dlen as i128 / ba as i128;
    let samples_48k =
        ((native_frames * i128::from(TICKS_PER_SECOND)) + i128::from(sr) / 2) / i128::from(sr);
    Ok(samples_48k as i64)
}

/// Locate the audio file (`<take>.mp3` or `<take>.wav`) and word JSON (`<take>.json`) in `takes_dir`.
pub fn resolve_take_files(takes_dir: &Path, take_name: &str) -> Result<(PathBuf, PathBuf), Error> {
    let words_path = takes_dir.join(format!("{take_name}.json"));
    if !words_path.exists() {
        return Err(Error::new(
            Failure::Refused,
            "clock.no_words",
            format!(
                "take '{take_name}' has no word times file ({})",
                words_path.display()
            ),
            format!("generate {}.json beside the voice take", take_name),
        ));
    }

    for ext in ["mp3", "wav", "flac", "ogg", "m4a"] {
        let candidate = takes_dir.join(format!("{take_name}.{ext}"));
        if candidate.exists() {
            return Ok((candidate, words_path));
        }
    }

    Err(Error::new(
        Failure::NotFound,
        "clock.io",
        format!(
            "no audio file found for take '{take_name}' in {}",
            takes_dir.display()
        ),
        format!("place {take_name}.mp3 or {take_name}.wav in {}", takes_dir.display()),
    ))
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}
