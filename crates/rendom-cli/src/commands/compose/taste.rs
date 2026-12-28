//! Persistent, human-readable taste learning from composition choices.
//!
//! Stored as a plain JSON-lines file beside the project (never inside a git repository by
//! default). Orders future searches softly while ALWAYS preserving 2–3 outsiders on every sheet.

use crate::commands::compose::metrics::FrameFeatures;
use rendom_core::{Error, Failure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::Write;
use std::path::{Path, PathBuf};

/// One recorded user/agent selection from a composition sheet.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChoiceEntry {
    pub timestamp_s: u64,
    pub scene: String,
    pub subject: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mood: Option<String>,
    pub chosen_index: usize,
    pub chosen: FrameFeatures,
    pub alternatives: Vec<FrameFeatures>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Pairwise preference statistics on one interpretable axis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AxisPref {
    pub axis: String,
    pub label_high: String,
    pub label_low: String,
    pub pairs: usize,
    pub high_wins: usize,
    pub low_wins: usize,
    /// Signed preference weight in `[-1, +1]` (`+1` prefers high, `-1` prefers low).
    pub weight: f64,
    pub summary: String,
}

/// Readable taste learned from recorded choices.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TasteProfile {
    pub choices: usize,
    pub axes: Vec<AxisPref>,
    pub sentences: Vec<String>,
}

/// Resolves the default taste file path outside any git repository so choices never pollute git.
pub fn default_taste_path(scene_path: &Path) -> PathBuf {
    if let Ok(env_path) = std::env::var("RENDOM_COMPOSE_TASTE")
        && !env_path.trim().is_empty()
    {
        return PathBuf::from(env_path);
    }
    let abs = std::path::absolute(scene_path).unwrap_or_else(|_| scene_path.to_path_buf());
    let dir = abs.parent().unwrap_or(Path::new("."));
    if !inside_git_repo(dir) {
        return dir.join("compose_taste.jsonl");
    }
    // Inside a git repo: store in user's local app/home folder, never inside the working tree.
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        return PathBuf::from(home).join(".rendom").join("compose_taste.jsonl");
    }
    std::env::temp_dir().join("rendom_compose_taste.jsonl")
}

fn inside_git_repo(mut dir: &Path) -> bool {
    loop {
        if dir.join(".git").exists() {
            return true;
        }
        match dir.parent() {
            Some(parent) => dir = parent,
            None => return false,
        }
    }
}

/// Loads all recorded choices from `path` (empty list if file does not exist yet).
pub fn load_choices(path: &Path) -> Result<Vec<ChoiceEntry>, Error> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text = std::fs::read_to_string(path).map_err(|e| {
        Error::new(
            Failure::Engine,
            "compose.taste_io",
            format!("cannot read taste file {}: {e}", path.display()),
            "check path permissions or pass --taste FILE",
        )
    })?;
    let mut entries = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(entry) = serde_json::from_str::<ChoiceEntry>(trimmed) {
            entries.push(entry);
        }
    }
    Ok(entries)
}

/// Appends one choice entry to `path` (creating parent directories if needed).
pub fn append_choice(path: &Path, entry: &ChoiceEntry) -> Result<(), Error> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            Error::new(
                Failure::Engine,
                "compose.taste_io",
                format!("cannot create folder for taste file {}: {e}", path.display()),
                "pass a writable path with --taste FILE",
            )
        })?;
    }
    let line = serde_json::to_string(entry).map_err(|e| {
        Error::new(
            Failure::Engine,
            "compose.taste_io",
            format!("cannot serialize choice: {e}"),
            "retry compose choose",
        )
    })?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| {
            Error::new(
                Failure::Engine,
                "compose.taste_io",
                format!("cannot open taste file {}: {e}", path.display()),
                "pass a writable path with --taste FILE",
            )
        })?;
    writeln!(file, "{line}").map_err(|e| {
        Error::new(
            Failure::Engine,
            "compose.taste_io",
            format!("cannot write taste file {}: {e}", path.display()),
            "check free disk space",
        )
    })?;
    Ok(())
}

struct AxisSpec {
    axis: &'static str,
    label_high: &'static str,
    label_low: &'static str,
    min_gap: f64,
    extract: fn(&FrameFeatures) -> f64,
}

const AXES: &[AxisSpec] = &[
    AxisSpec {
        axis: "camera_height",
        label_high: "higher camera",
        label_low: "lower camera",
        min_gap: 0.20,
        extract: |f| f.eye_z_rel,
    },
    AxisSpec {
        axis: "lens_width",
        label_high: "wider lens",
        label_low: "longer telephoto lens",
        min_gap: 6.0,
        extract: |f| f.vfov,
    },
    AxisSpec {
        axis: "off_center",
        label_high: "off-center subject",
        label_low: "centered subject",
        min_gap: 5.0,
        extract: |f| (f.subject_x - 50.0).abs(),
    },
    AxisSpec {
        axis: "horizon_level",
        label_high: "lower horizon (more sky)",
        label_low: "higher horizon (more ground)",
        min_gap: 6.0,
        extract: |f| f.horizon_y,
    },
    AxisSpec {
        axis: "subject_size",
        label_high: "tighter framing",
        label_low: "wider environmental framing",
        min_gap: 7.0,
        extract: |f| f.subject_height,
    },
    AxisSpec {
        axis: "side_light",
        label_high: "side/raking light",
        label_low: "front/even light",
        min_gap: 0.18,
        extract: |f| f.light_side,
    },
    AxisSpec {
        axis: "value_contrast",
        label_high: "stronger value contrast",
        label_low: "softer tonal range",
        min_gap: 0.08,
        extract: |f| f.luma_range,
    },
    AxisSpec {
        axis: "rest_space",
        label_high: "calmer negative space",
        label_low: "denser frame",
        min_gap: 0.08,
        extract: |f| f.rest_share,
    },
];

impl TasteProfile {
    /// Summarizes all recorded choices into readable pairwise preference ratios and soft weights.
    pub fn from_entries(entries: &[ChoiceEntry]) -> Self {
        let mut axes = Vec::new();
        let mut sentences = Vec::new();

        for spec in AXES {
            let mut pairs = 0usize;
            let mut high_wins = 0usize;
            let mut low_wins = 0usize;
            for entry in entries {
                let c_val = (spec.extract)(&entry.chosen);
                // Compare against the mean of alternatives that clearly differ on this axis
                let mut alt_higher = 0usize;
                let mut alt_lower = 0usize;
                for alt in &entry.alternatives {
                    let a_val = (spec.extract)(alt);
                    if c_val - a_val >= spec.min_gap {
                        alt_lower += 1;
                    } else if a_val - c_val >= spec.min_gap {
                        alt_higher += 1;
                    }
                }
                if alt_lower > alt_higher && alt_lower > 0 {
                    pairs += 1;
                    high_wins += 1;
                } else if alt_higher > alt_lower && alt_higher > 0 {
                    pairs += 1;
                    low_wins += 1;
                }
            }
            if pairs == 0 {
                continue;
            }
            // Laplace-smoothed signed preference in [-1, 1]
            let raw = (high_wins as f64 - low_wins as f64) / (pairs as f64 + 1.5);
            let (pref_label, wins) = if high_wins >= low_wins {
                (spec.label_high, high_wins)
            } else {
                (spec.label_low, low_wins)
            };
            let summary = format!("of {pairs} pairs, chose {pref_label} {wins} times");
            if raw.abs() >= 0.15 || pairs >= 2 {
                sentences.push(summary.clone());
            }
            axes.push(AxisPref {
                axis: spec.axis.to_owned(),
                label_high: spec.label_high.to_owned(),
                label_low: spec.label_low.to_owned(),
                pairs,
                high_wins,
                low_wins,
                weight: (raw * 1000.0).round() / 1000.0,
                summary,
            });
        }

        Self {
            choices: entries.len(),
            axes,
            sentences,
        }
    }

    /// Soft ordering bonus for one candidate relative to a population of candidates (never a hard filter).
    pub fn order_bonus(&self, cand: &FrameFeatures, population: &[FrameFeatures]) -> f64 {
        if self.choices == 0 || population.is_empty() {
            return 0.0;
        }
        let mut bonus = 0.0;
        for pref in &self.axes {
            let Some(spec) = AXES.iter().find(|s| s.axis == pref.axis) else {
                continue;
            };
            let vals: Vec<f64> = population.iter().map(|f| (spec.extract)(f)).collect();
            let mean = vals.iter().sum::<f64>() / vals.len().max(1) as f64;
            let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len().max(1) as f64;
            let std = var.sqrt();
            if std < 1e-5 {
                continue;
            }
            let z = (((spec.extract)(cand) - mean) / std).clamp(-2.0, 2.0);
            bonus += pref.weight * z;
        }
        bonus
    }

    pub fn to_json(&self, path: &Path) -> Value {
        json!({
            "taste_file": path.to_string_lossy().replace('\\', "/"),
            "choices": self.choices,
            "summary": self.sentences,
            "axes": self.axes,
        })
    }
}
