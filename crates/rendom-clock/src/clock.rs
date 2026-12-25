use crate::lock::{DEFAULT_LOCK_TIMEOUT, lock_exclusive, lock_path_for, lock_shared_if_exists};
use crate::model::{
    CLOCK_SCHEMA, Clash, Clock, ClockLine, FixedStrikeNotice, LineShift, MixPin, RetakeOptions,
    RetakeResult, StrikeBinding, StrikeEdge, StrikeMovement, StrikeRow, WordTiming,
};
use crate::voice::{
    audio_duration_samples_48k, compute_span, extract_words_from_char_alignment, hash_matches,
    hash_single_file, hash_take_files, parse_lines_json, parse_words_file, resolve_take_files,
};
use rendom_core::{Error, Failure, FilmTime, FrameRate, Name, Strikes, TICKS_PER_SECOND, Tick};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static CLOCK_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

impl Clock {
    /// Create an empty clock with the given frame rate and film length.
    pub fn new(fps: FrameRate, end: Tick) -> Self {
        Self {
            schema: CLOCK_SCHEMA.to_string(),
            fps,
            end,
            mix: None,
            lines: Vec::new(),
            strikes: BTreeMap::new(),
        }
    }

    /// Load `clock.json` from disk under a shared OS lock (if locked) and verify its schema tag.
    pub fn load(path: &Path) -> Result<Self, Error> {
        let _guard = lock_shared_if_exists(path, DEFAULT_LOCK_TIMEOUT)?;
        Self::load_unlocked(path)
    }

    fn load_unlocked(path: &Path) -> Result<Self, Error> {
        let bytes = fs::read(path).map_err(|e| {
            Error::new(
                Failure::NotFound,
                "clock.io",
                format!("cannot read clock file {}: {e}", path.display()),
                "create it with: rendom clock import <lines.json> <takes>",
            )
        })?;
        let clock: Self = serde_json::from_slice(&bytes).map_err(|e| {
            Error::new(
                Failure::Refused,
                "clock.invalid_json",
                format!("invalid clock JSON in {}: {e}", path.display()),
                "check clock.json syntax or re-import with: rendom clock import",
            )
        })?;
        if clock.schema != CLOCK_SCHEMA {
            return Err(Error::new(
                Failure::Refused,
                "clock.bad_schema",
                format!(
                    "unsupported clock schema '{}' (expected '{CLOCK_SCHEMA}')",
                    clock.schema
                ),
                format!("migrate clock.json to schema '{CLOCK_SCHEMA}'"),
            ));
        }
        Ok(clock)
    }

    /// Write `clock.json` atomically under an exclusive OS file lock
    /// (temporary file in same folder, `sync_all`, rename).
    ///
    /// Bound strikes contain only their bindings, never computed times.
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        let _guard = lock_exclusive(path, DEFAULT_LOCK_TIMEOUT)?;
        self.save_unlocked(path)
    }

    fn save_unlocked(&self, path: &Path) -> Result<(), Error> {
        let mut bytes = serde_json::to_vec_pretty(self).map_err(|e| {
            Error::new(
                Failure::Engine,
                "clock.invalid_json",
                format!("failed to serialize clock: {e}"),
                "check clock fields and retry",
            )
        })?;
        bytes.push(b'\n');
        atomic_write_clock(path, &bytes)
    }

    /// Read, modify, and atomically save `clock.json` as one unit across processes
    /// under an exclusive OS file lock.
    pub fn update<R, F>(path: &Path, f: F) -> Result<R, Error>
    where
        F: FnOnce(&mut Self) -> Result<R, Error>,
    {
        ClockStore::open(path).update(f)
    }

    /// Import voice lines from `lines.json` and take files in `takes_dir` (`<id>_t1.{mp3,wav,json}`).
    ///
    /// Optional `start_overrides` overrides the start tick for specific line IDs (used when
    /// `lines.json` leaves starts at `0`, as in the castle draft's `sound/r4/lines.json`).
    pub fn import_takes(
        lines_json_path: &Path,
        takes_dir: &Path,
        fps: FrameRate,
        end: Tick,
        start_overrides: Option<&BTreeMap<String, Tick>>,
    ) -> Result<Self, Error> {
        let specs = parse_lines_json(lines_json_path)?;
        let mut lines = Vec::with_capacity(specs.len());

        for spec in specs {
            let take_name = format!("{}_t1", spec.id);
            let (audio_path, words_path) = resolve_take_files(takes_dir, &take_name)?;
            let words_bytes = fs::read(&words_path).map_err(|e| {
                Error::new(
                    Failure::Refused,
                    "clock.no_words",
                    format!("cannot read word times for '{take_name}': {e}"),
                    format!("generate {take_name}.json in {}", takes_dir.display()),
                )
            })?;
            let extracted = extract_words_from_char_alignment(&take_name, &words_bytes)?;
            let audio_samples = audio_duration_samples_48k(&audio_path)?;
            let span = compute_span(audio_samples, &extracted);
            let sha256 = hash_take_files(&audio_path, &words_path)?;
            let start = start_overrides
                .and_then(|m| m.get(&spec.id).copied())
                .unwrap_or_else(|| Tick::from_seconds(spec.start_seconds));

            lines.push(ClockLine {
                id: spec.id,
                text: extracted.text,
                take: take_name,
                sha256,
                start,
                span,
                words: extracted.words,
            });
        }

        Ok(Self {
            schema: CLOCK_SCHEMA.to_string(),
            fps,
            end,
            mix: None,
            lines,
            strikes: BTreeMap::new(),
        })
    }

    /// Resolve a single strike's current tick from its binding (never cached on disk).
    pub fn resolve_strike(&self, name: &Name) -> Result<Tick, Error> {
        let binding = self.strikes.get(name).ok_or_else(|| {
            let known: Vec<&str> = self.strikes.keys().map(Name::as_str).collect();
            Error::new(
                Failure::NotFound,
                "clock.unknown_strike",
                format!("no strike \"{name}\"; known: {}", known.join(", ")),
                "rendom clock show",
            )
        })?;
        self.resolve_binding(binding)
    }

    /// Resolve any [`StrikeBinding`] against the current lines.
    pub fn resolve_binding(&self, binding: &StrikeBinding) -> Result<Tick, Error> {
        match binding {
            StrikeBinding::Fixed { at } => Ok(*at),
            StrikeBinding::Bound {
                line,
                words,
                edge,
                nth,
                offset,
            } => {
                let ln = self.find_line(line)?;
                let base = find_words_tick(ln, words, *edge, *nth)?;
                Ok(ln.start + base + *offset)
            }
        }
    }

    /// Compute the plain `Name -> Tick` strike table (`rendom_core::Strikes`) for the renderer
    /// and for frame checks.
    pub fn strikes_table(&self) -> Result<Strikes, Error> {
        let mut table = BTreeMap::new();
        for (name, binding) in &self.strikes {
            let tick = self.resolve_binding(binding)?;
            table.insert(name.clone(), tick);
        }
        Ok(Strikes(table))
    }

    /// Compute the full [`FilmTime`] (`rate`, `end`, `strikes`) for the renderer and checks.
    pub fn film_time(&self) -> Result<FilmTime, Error> {
        Ok(FilmTime {
            rate: self.fps,
            end: self.end,
            strikes: self.strikes_table()?,
        })
    }

    /// Resolve all strikes into ticks, seconds, and frames (`rendom clock show`).
    pub fn show(&self) -> Result<Vec<StrikeRow>, Error> {
        let mut rows = Vec::with_capacity(self.strikes.len());
        for (name, binding) in &self.strikes {
            let tick = self.resolve_binding(binding)?;
            rows.push(StrikeRow {
                name: name.clone(),
                tick,
                seconds: tick.seconds(),
                frame: self.fps.tick_to_frame(tick),
                bound: matches!(binding, StrikeBinding::Bound { .. }),
            });
        }
        Ok(rows)
    }

    /// Verify every take's SHA-256 on disk and then return all resolved strikes (`rendom clock show`).
    ///
    /// Refuses with `clock.changed_file` if any audio or word-timing file has different bytes
    /// under the same take name.
    pub fn show_verified(&self, takes_dir: &Path) -> Result<Vec<StrikeRow>, Error> {
        self.verify_takes(takes_dir)?;
        self.show()
    }

    /// Verify that every line's audio + word JSON files in `takes_dir` match the pinned `sha256`.
    pub fn verify_takes(&self, takes_dir: &Path) -> Result<(), Error> {
        for line in &self.lines {
            let (audio_path, words_path) = resolve_take_files(takes_dir, &line.take)?;
            let actual = hash_take_files(&audio_path, &words_path)?;
            if !hash_matches(&line.sha256, &actual) {
                return Err(Error::new(
                    Failure::Refused,
                    "clock.changed_file",
                    format!(
                        "take '{}' for line '{}' changed on disk (pinned {}, got {})",
                        line.take,
                        line.id,
                        line.sha256,
                        &actual[..16]
                    ),
                    format!("rendom clock retake {} {}", line.id, line.take),
                ));
            }
        }
        Ok(())
    }

    /// Verify that the pinned approved mix (if set) matches its SHA-256 on disk.
    pub fn verify_mix(&self, base_dir: &Path) -> Result<(), Error> {
        let Some(mix) = &self.mix else {
            return Ok(());
        };
        let path = if Path::new(&mix.file).is_absolute() {
            Path::new(&mix.file).to_path_buf()
        } else {
            base_dir.join(&mix.file)
        };
        let actual = hash_single_file(&path)?;
        if !hash_matches(&mix.sha256, &actual) {
            return Err(Error::new(
                Failure::Refused,
                "clock.changed_file",
                format!(
                    "approved mix '{}' changed on disk (pinned {}, got {})",
                    mix.file,
                    mix.sha256,
                    &actual[..16]
                ),
                format!("rendom clock set mix {}", mix.file),
            ));
        }
        Ok(())
    }

    /// Check that `tick` lies within the film `[0, end)`. Refuses with `clock.outside` otherwise.
    pub fn check_in_bounds(&self, tick: Tick) -> Result<(), Error> {
        if tick.0 < 0 || tick.0 >= self.end.0 {
            return Err(Error::new(
                Failure::Refused,
                "clock.outside",
                format!(
                    "time {:.3} s (tick {}) is outside the film length 0.000..{:.3} s",
                    tick.seconds(),
                    tick.0,
                    self.end.seconds()
                ),
                format!(
                    "choose a time inside 0.000..{:.3} s (frames 0..{})",
                    self.end.seconds(),
                    self.fps.tick_to_frame(self.end)
                ),
            ));
        }
        Ok(())
    }

    /// Set a fixed strike (`rendom clock set <strike> --at <tick>`).
    pub fn set_fixed_strike(&mut self, name: &str, at: Tick) -> Result<StrikeRow, Error> {
        let name = Name::new(name)?;
        self.check_in_bounds(at)?;
        self.strikes
            .insert(name.clone(), StrikeBinding::Fixed { at });
        Ok(StrikeRow {
            name,
            tick: at,
            seconds: at.seconds(),
            frame: self.fps.tick_to_frame(at),
            bound: false,
        })
    }

    /// Set a word-bound strike (`rendom clock set <strike> --on line:"words" [--edge] [--nth] [--add]`).
    ///
    /// Validates the binding immediately, stores ONLY the binding (never the computed tick),
    /// and returns the resolved [`StrikeRow`].
    pub fn set_bound_strike(
        &mut self,
        name: &str,
        line: &str,
        words: &str,
        edge: StrikeEdge,
        nth: Option<usize>,
        offset: Tick,
    ) -> Result<StrikeRow, Error> {
        let name = Name::new(name)?;
        let binding = StrikeBinding::Bound {
            line: line.to_string(),
            words: words.to_string(),
            edge,
            nth,
            offset,
        };
        let tick = self.resolve_binding(&binding)?;
        self.strikes.insert(name.clone(), binding);
        Ok(StrikeRow {
            name,
            tick,
            seconds: tick.seconds(),
            frame: self.fps.tick_to_frame(tick),
            bound: true,
        })
    }

    /// Move a line's start time (`rendom clock set <line> --start <tick>`).
    /// Refuses with `clock.overrun` if the new start causes any line overlap or runs past `end`.
    pub fn set_line_start(&mut self, line_id: &str, start: Tick) -> Result<Vec<StrikeMovement>, Error> {
        let idx = self.find_line_index(line_id)?;
        let before_strikes = self.strikes_table()?;

        let before_clashes = self.clashes();
        let mut candidate = self.clone();
        candidate.lines[idx].start = start;
        let clashes = new_or_grown_clashes(&before_clashes, &candidate.clashes());
        if let Some(first) = clashes.first() {
            return Err(Error::new(
                Failure::Refused,
                "clock.overrun",
                format!(
                    "{} runs {} ms into {}",
                    first.line_id,
                    first.overrun_ms(),
                    first.into
                ),
                format!(
                    "choose an earlier start for {line_id} or shift later lines first"
                ),
            ));
        }

        self.lines[idx].start = start;
        let after_strikes = self.strikes_table()?;
        Ok(self.collect_bound_movements(&before_strikes, &after_strikes))
    }

    /// Pin the approved audio mix file by computing its SHA-256 (`rendom clock set mix <file>`).
    pub fn set_mix(&mut self, file: &Path, revision: Option<u64>) -> Result<MixPin, Error> {
        let sha256 = hash_single_file(file)?;
        let pin = MixPin {
            file: file.to_string_lossy().replace('\\', "/"),
            revision,
            sha256,
        };
        self.mix = Some(pin.clone());
        Ok(pin)
    }

    /// Replace a line's take from real audio + character-alignment JSON files (`rendom clock retake`).
    pub fn retake_from_take_files(
        &mut self,
        line_id: &str,
        take_name: &str,
        audio_path: &Path,
        words_path: &Path,
        options: RetakeOptions,
    ) -> Result<RetakeResult, Error> {
        let words_bytes = fs::read(words_path).map_err(|e| {
            Error::new(
                Failure::Refused,
                "clock.no_words",
                format!("cannot read word times for '{take_name}': {e}"),
                format!("generate word times JSON for '{take_name}'"),
            )
        })?;
        let extracted = extract_words_from_char_alignment(take_name, &words_bytes)?;
        let audio_samples = audio_duration_samples_48k(audio_path)?;
        let new_span = compute_span(audio_samples, &extracted);
        let new_sha = hash_take_files(audio_path, words_path)?;

        self.apply_retake(
            line_id,
            take_name,
            Some(extracted.text),
            extracted.words,
            new_span,
            Some(new_sha),
            options,
        )
    }

    /// Replace a line's word timings from a JSON file (either `[["word", s, e], ...]` as in
    /// `a08_later.json`/`a08_long.json` or an ElevenLabs character-alignment JSON).
    pub fn retake_from_words_file(
        &mut self,
        line_id: &str,
        words_path: &Path,
        options: RetakeOptions,
    ) -> Result<RetakeResult, Error> {
        let idx = self.find_line_index(line_id)?;
        let old_line = &self.lines[idx];
        let (new_words, maybe_extracted) = parse_words_file(words_path)?;
        let new_span = if let Some(ref ext) = maybe_extracted {
            let old_text_tail = old_line.words.last().map(|w| w.end.0).unwrap_or(0);
            let new_text_tail = new_words.last().map(|w| w.end.0).unwrap_or(0);
            let char_tail =
                Tick::from_seconds(ext.last_char_end_sec - ext.first_spoken_sec).0;
            let tail = (old_line.span[1].0 + new_text_tail - old_text_tail).max(char_tail);
            [old_line.span[0], Tick(tail)]
        } else {
            let old_last = old_line.words.last().map(|w| w.end.0).unwrap_or(0);
            let new_last = new_words.last().map(|w| w.end.0).unwrap_or(0);
            [old_line.span[0], Tick(old_line.span[1].0 + new_last - old_last)]
        };
        let take_label = words_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("retake")
            .to_string();
        let new_sha = match words_path
            .parent()
            // Of a bare file name the folder is the one where the command runs.
            .map(|dir| if dir.as_os_str().is_empty() { Path::new(".") } else { dir })
            .and_then(|dir| resolve_take_files(dir, &take_label).ok())
        {
            Some((audio_path, _)) => hash_take_files(&audio_path, words_path)?,
            None => hash_single_file(words_path)?,
        };
        let new_text = maybe_extracted.map(|e| e.text);

        self.apply_retake(
            line_id,
            &take_label,
            new_text,
            new_words,
            new_span,
            Some(new_sha),
            options,
        )
    }

    /// Replace a line's word timings directly in memory (preserving span tail delta).
    pub fn retake_from_words(
        &mut self,
        line_id: &str,
        take_name: &str,
        new_words: Vec<WordTiming>,
        new_sha256: Option<String>,
        options: RetakeOptions,
    ) -> Result<RetakeResult, Error> {
        if new_words.is_empty() {
            return Err(Error::new(
                Failure::Refused,
                "clock.no_words",
                format!("take '{take_name}' has 0 words"),
                "provide at least one timed word",
            ));
        }
        let idx = self.find_line_index(line_id)?;
        let old_line = &self.lines[idx];
        let old_last = old_line.words.last().map(|w| w.end.0).unwrap_or(0);
        let new_last = new_words.last().map(|w| w.end.0).unwrap_or(0);
        let new_span = [
            old_line.span[0],
            Tick(old_line.span[1].0 + new_last - old_last),
        ];

        self.apply_retake(
            line_id,
            take_name,
            None,
            new_words,
            new_span,
            new_sha256,
            options,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_retake(
        &mut self,
        line_id: &str,
        take_name: &str,
        new_text: Option<String>,
        new_words: Vec<WordTiming>,
        new_span: [Tick; 2],
        new_sha256: Option<String>,
        options: RetakeOptions,
    ) -> Result<RetakeResult, Error> {
        let idx = self.find_line_index(line_id)?;
        let before_strikes = self.strikes_table()?;
        let before_lines = self.lines.clone();

        let mut candidate = self.clone();
        candidate.lines[idx].take = take_name.to_string();
        if let Some(txt) = new_text {
            candidate.lines[idx].text = txt;
        }
        if let Some(sha) = new_sha256 {
            candidate.lines[idx].sha256 = sha;
        }
        candidate.lines[idx].words = new_words;
        candidate.lines[idx].span = new_span;

        // Verify all bound strikes still resolve against the new take's words!
        let _ = candidate.strikes_table()?;

        let before_clashes = self.clashes();
        let clashes = new_or_grown_clashes(&before_clashes, &candidate.clashes());
        let mut rippled_by = Tick(0);
        let mut moved_lines = Vec::new();

        if let Some(first) = clashes.first() {
            if !options.ripple {
                return Err(Error::new(
                    Failure::Refused,
                    "clock.overrun",
                    format!(
                        "{} runs {} ms into {}",
                        first.line_id,
                        first.overrun_ms(),
                        first.into
                    ),
                    format!(
                        "rendom clock retake {line_id} {take_name} --ripple --dry-run (or record a shorter take)"
                    ),
                ));
            }
            // Shift all later lines by the overrun so their relative spacing stays intact.
            let shift = first.overrun;
            rippled_by = shift;
            for line in candidate.lines.iter_mut().skip(idx + 1) {
                let old_start = line.start;
                line.start = line.start + shift;
                moved_lines.push(LineShift {
                    id: line.id.clone(),
                    old_start,
                    new_start: line.start,
                });
            }

            // Re-check clashes after ripple (e.g. if the last line now runs past film `end`).
            let post_clashes = new_or_grown_clashes(&before_clashes, &candidate.clashes());
            if let Some(post) = post_clashes.first() {
                return Err(Error::new(
                    Failure::Refused,
                    "clock.overrun",
                    format!(
                        "{} runs {} ms into {} even after --ripple",
                        post.line_id,
                        post.overrun_ms(),
                        post.into
                    ),
                    "extend the film end time or use a shorter take",
                ));
            }
        }

        let after_strikes = candidate.strikes_table()?;
        let bound_strikes = candidate.collect_bound_movements(&before_strikes, &after_strikes);
        let fixed_strike_notices = candidate.detect_fixed_strike_notices(
            &before_lines,
            &candidate.lines,
            &before_strikes,
            &after_strikes,
        );

        *self = candidate;
        Ok(RetakeResult {
            line_id: line_id.to_string(),
            take: take_name.to_string(),
            rippled_by,
            moved_lines,
            bound_strikes,
            fixed_strike_notices,
        })
    }

    /// Return all line-to-line or line-to-end overlaps.
    pub fn clashes(&self) -> Vec<Clash> {
        let mut out = Vec::new();
        for pair in self.lines.windows(2) {
            let a = &pair[0];
            let b = &pair[1];
            let a_end = a.start.0 + a.span[1].0;
            let b_start = b.start.0 + b.span[0].0;
            if a_end > b_start {
                out.push(Clash {
                    line_id: a.id.clone(),
                    into: b.id.clone(),
                    overrun: Tick(a_end - b_start),
                });
            }
        }
        if let Some(last) = self.lines.last() {
            let last_end = last.start.0 + last.span[1].0;
            if last_end > self.end.0 {
                out.push(Clash {
                    line_id: last.id.clone(),
                    into: "end".to_string(),
                    overrun: Tick(last_end - self.end.0),
                });
            }
        }
        out
    }

    /// Export SubRip (`.srt`) subtitles computed directly from `lines` and their word times.
    pub fn export_srt(&self) -> String {
        let mut cues: Vec<(Tick, Tick, String)> = Vec::new();
        for line in &self.lines {
            if line.words.is_empty() {
                continue;
            }
            let sentences = split_sentences(&line.text);
            let sentence_word_counts: Vec<usize> = sentences.iter().map(|s| count_words(s)).collect();
            let total_sentence_words: usize = sentence_word_counts.iter().sum();

            if sentences.len() > 1 && total_sentence_words == line.words.len() {
                let mut cursor = 0usize;
                for (sent, count) in sentences.into_iter().zip(sentence_word_counts) {
                    if count == 0 {
                        continue;
                    }
                    let slice = &line.words[cursor..cursor + count];
                    cursor += count;
                    let start = line.start + slice.first().unwrap().start;
                    let end = line.start + slice.last().unwrap().end;
                    cues.push((start, end, sent));
                }
            } else {
                let start = line.start + line.words.first().unwrap().start;
                let end = line.start + line.words.last().unwrap().end;
                cues.push((start, end, line.text.trim().to_string()));
            }
        }

        // Prevent consecutive cues from overlapping.
        for i in 0..cues.len().saturating_sub(1) {
            let next_start = cues[i + 1].0;
            if cues[i].1 > next_start {
                cues[i].1 = next_start;
            }
        }

        let mut out = String::new();
        for (idx, (start, end, text)) in cues.into_iter().enumerate() {
            use std::fmt::Write;
            let _ = writeln!(
                &mut out,
                "{}\n{} --> {}\n{}\n",
                idx + 1,
                format_srt_time(start),
                format_srt_time(end),
                text
            );
        }
        out
    }

    fn find_line(&self, id: &str) -> Result<&ClockLine, Error> {
        self.lines.iter().find(|l| l.id == id).ok_or_else(|| {
            let known: Vec<&str> = self.lines.iter().map(|l| l.id.as_str()).collect();
            Error::new(
                Failure::NotFound,
                "clock.unknown_line",
                format!("unknown line '{id}'; known: {}", known.join(", ")),
                "rendom clock show",
            )
        })
    }

    fn find_line_index(&self, id: &str) -> Result<usize, Error> {
        self.lines.iter().position(|l| l.id == id).ok_or_else(|| {
            let known: Vec<&str> = self.lines.iter().map(|l| l.id.as_str()).collect();
            Error::new(
                Failure::NotFound,
                "clock.unknown_line",
                format!("unknown line '{id}'; known: {}", known.join(", ")),
                "rendom clock show",
            )
        })
    }

    fn collect_bound_movements(&self, before: &Strikes, after: &Strikes) -> Vec<StrikeMovement> {
        let mut out = Vec::new();
        for (name, binding) in &self.strikes {
            if matches!(binding, StrikeBinding::Bound { .. })
                && let (Some(&old_tick), Some(&new_tick)) = (before.0.get(name), after.0.get(name)) {
                    out.push(StrikeMovement {
                        name: name.clone(),
                        old_tick,
                        new_tick,
                        old_frame: self.fps.tick_to_frame(old_tick),
                        new_frame: self.fps.tick_to_frame(new_tick),
                    });
                }
        }
        out
    }

    /// Detect fixed strikes whose ordering or spacing against moved lines/strikes changed.
    fn detect_fixed_strike_notices(
        &self,
        before_lines: &[ClockLine],
        after_lines: &[ClockLine],
        before_strikes: &Strikes,
        after_strikes: &Strikes,
    ) -> Vec<FixedStrikeNotice> {
        let mut notices = Vec::new();
        for (fixed_name, binding) in &self.strikes {
            let StrikeBinding::Fixed { at } = *binding else {
                continue;
            };
            let mut notes = Vec::new();

            // Check relative order / shift against moved bound strikes.
            for (other_name, other_binding) in &self.strikes {
                if matches!(other_binding, StrikeBinding::Bound { .. })
                    && let (Some(&b), Some(&a)) =
                        (before_strikes.0.get(other_name), after_strikes.0.get(other_name))
                        && b != a && (at.cmp(&b) != at.cmp(&a)) {
                            notes.push(format!(
                                "crossed bound strike '{other_name}' ({:.3} s -> {:.3} s)",
                                b.seconds(),
                                a.seconds()
                            ));
                        }
            }

            // Check relative order / containment against moved lines.
            for (bl, al) in before_lines.iter().zip(after_lines.iter()) {
                let b_start = bl.start;
                let a_start = al.start;
                let b_end = Tick(bl.start.0 + bl.span[1].0);
                let a_end = Tick(al.start.0 + al.span[1].0);
                if b_start != a_start || b_end != a_end {
                    let crossed_start = at.0.cmp(&b_start.0) != at.0.cmp(&a_start.0);
                    let crossed_end = at.0.cmp(&b_end.0) != at.0.cmp(&a_end.0);
                    if crossed_start || crossed_end {
                        notes.push(format!(
                            "changed position relative to line '{}' ({:.3}..{:.3} s -> {:.3}..{:.3} s)",
                            al.id,
                            b_start.seconds(),
                            b_end.seconds(),
                            a_start.seconds(),
                            a_end.seconds()
                        ));
                    }
                }
            }

            if !notes.is_empty() {
                notices.push(FixedStrikeNotice {
                    name: fixed_name.clone(),
                    tick: at,
                    frame: self.fps.tick_to_frame(at),
                    note: notes.join("; "),
                });
            }
        }
        notices
    }
}

fn find_words_tick(
    line: &ClockLine,
    query: &str,
    edge: StrikeEdge,
    nth: Option<usize>,
) -> Result<Tick, Error> {
    let q: Vec<String> = query
        .split_whitespace()
        .map(|w| w.trim_matches(|c| matches!(c, '.' | ',' | '?' | '!')).to_lowercase())
        .filter(|w| !w.is_empty())
        .collect();

    if q.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "clock.words",
            format!("empty word query for line '{}': {}", line.id, line.text),
            "pass one or more words from the line",
        ));
    }

    let w_lower: Vec<String> = line.words.iter().map(|w| w.word.to_lowercase()).collect();
    let hits: Vec<usize> = if q.len() <= w_lower.len() {
        (0..=w_lower.len() - q.len())
            .filter(|&i| w_lower[i..i + q.len()] == q[..])
            .collect()
    } else {
        Vec::new()
    };

    if hits.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "clock.words",
            format!(
                "'{query}' found 0 times in {}: {}",
                line.id, line.text
            ),
            format!("pick words from {}: \"{}\"", line.id, line.text),
        ));
    }

    if hits.len() > 1 && nth.is_none() {
        return Err(Error::new(
            Failure::Refused,
            "clock.words",
            format!(
                "'{query}' found {} times in {}: {}",
                hits.len(),
                line.id,
                line.text
            ),
            format!("disambiguate with --nth 1..={}", hits.len()),
        ));
    }

    let pick = nth.unwrap_or(1);
    if pick == 0 || pick > hits.len() {
        return Err(Error::new(
            Failure::Refused,
            "clock.words",
            format!(
                "'{query}' found {} times in {}, but --nth {pick} is out of range",
                hits.len(),
                line.id
            ),
            format!("use --nth 1..={}", hits.len()),
        ));
    }

    let i = hits[pick - 1];
    let tick = match edge {
        StrikeEdge::Start => line.words[i].start,
        StrikeEdge::End => line.words[i + q.len() - 1].end,
    };
    Ok(tick)
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        cur.push(ch);
        if matches!(ch, '.' | '?' | '!') {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
            cur.clear();
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

fn count_words(text: &str) -> usize {
    let mut count = 0usize;
    let mut in_word = false;
    for ch in text.chars() {
        let sep = ch.is_whitespace() || matches!(ch, '.' | ',' | '?' | '!');
        if sep {
            in_word = false;
        } else if !in_word {
            count += 1;
            in_word = true;
        }
    }
    count
}

fn format_srt_time(tick: Tick) -> String {
    let t = tick.0.max(0) as u128;
    let total_ms = (t * 1_000 + (TICKS_PER_SECOND as u128 / 2)) / TICKS_PER_SECOND as u128;
    let ms = total_ms % 1_000;
    let total_s = total_ms / 1_000;
    let s = total_s % 60;
    let total_m = total_s / 60;
    let m = total_m % 60;
    let h = total_m / 60;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

fn new_or_grown_clashes(before: &[Clash], after: &[Clash]) -> Vec<Clash> {
    after
        .iter()
        .filter(|c| {
            let prev = before
                .iter()
                .find(|b| b.line_id == c.line_id && b.into == c.into);
            match prev {
                None => true,
                Some(b) => c.overrun.0 > b.overrun.0,
            }
        })
        .cloned()
        .collect()
}

fn atomic_write_clock(target: &Path, bytes: &[u8]) -> Result<(), Error> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| {
        Error::new(
            Failure::Engine,
            "clock.io",
            format!("cannot create directory {}: {e}", parent.display()),
            "check directory permissions and retry",
        )
    })?;
    let name = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("clock.json");
    let pid = std::process::id();
    let seq = CLOCK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{name}.tmp.{pid}.{seq}"));

    let res = (|| -> Result<(), std::io::Error> {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.flush()?;
        f.sync_all()?;
        drop(f);
        rendom_files::replace(&tmp, target)?;
        Ok(())
    })();

    if let Err(err) = res {
        let _ = fs::remove_file(&tmp);
        return Err(Error::new(
            Failure::Engine,
            "clock.io",
            format!("failed to write {}: {err}", target.display()),
            "check disk space and file permissions, then retry",
        ));
    }
    Ok(())
}

/// Handle to a `clock.json` file that serializes read-modify-write updates across processes
/// using an operating-system file lock with a bounded wait timeout (`clock.busy`).
#[derive(Debug, Clone)]
pub struct ClockStore {
    path: PathBuf,
    lock_timeout: Duration,
}

impl ClockStore {
    /// Bind a handle to `path` without touching disk.
    pub fn open(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            lock_timeout: DEFAULT_LOCK_TIMEOUT,
        }
    }

    /// Configure the upper bound for waiting on another writer's OS file lock
    /// before failing with `clock.busy`.
    pub fn with_lock_timeout(mut self, timeout: Duration) -> Self {
        self.lock_timeout = timeout;
        self
    }

    /// Path to `clock.json`.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Path to the companion OS lock file beside `clock.json`.
    pub fn lock_path(&self) -> PathBuf {
        lock_path_for(&self.path)
    }

    /// Load `clock.json` under a shared OS lock (if the lock file exists).
    pub fn load(&self) -> Result<Clock, Error> {
        let _guard = lock_shared_if_exists(&self.path, self.lock_timeout)?;
        Clock::load_unlocked(&self.path)
    }

    /// Save `clock.json` atomically under an exclusive OS lock.
    pub fn save(&self, clock: &Clock) -> Result<(), Error> {
        let _guard = lock_exclusive(&self.path, self.lock_timeout)?;
        clock.save_unlocked(&self.path)
    }

    /// Read, modify, and atomically save `clock.json` as one unit across processes.
    ///
    /// If `f` returns an error, `clock.json` is left untouched and the lock is released.
    pub fn update<R, F>(&self, f: F) -> Result<R, Error>
    where
        F: FnOnce(&mut Clock) -> Result<R, Error>,
    {
        let _guard = lock_exclusive(&self.path, self.lock_timeout)?;
        let mut clock = Clock::load_unlocked(&self.path)?;
        let result = f(&mut clock)?;
        clock.save_unlocked(&self.path)?;
        Ok(result)
    }
}
