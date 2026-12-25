use rendom_clock::{Clock, ClockStore, RetakeOptions, StrikeEdge};
use rendom_core::{Failure, FrameRate, Name, Tick};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;
use tempfile::TempDir;

/// Lines about nothing, letter times and the clock they give, all made by `make_voice.py` beside them.
fn voice(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/voice")
        .join(name)
}

fn json(name: &str) -> Value {
    serde_json::from_slice(&fs::read(voice(name)).unwrap()).unwrap()
}

/// Samples a second of the takes.
const RATE: u32 = 8_000;

/// The takes as a voice tool leaves them: letter times beside a sound. No voice was recorded: a tone sounds where a word
/// stands, and the rest is silence. `clock.json` holds the digests of exactly these bytes.
fn takes() -> TempDir {
    let dir = TempDir::new().unwrap();
    let samples = json("samples.json");
    let clock = json("clock.json");
    for line in clock["lines"].as_array().unwrap() {
        let take = line["take"].as_str().unwrap();
        let bytes = fs::read(voice("takes").join(format!("{take}.json"))).unwrap();
        fs::write(dir.path().join(format!("{take}.json")), &bytes).unwrap();
        let letters: Value = serde_json::from_slice(&bytes).unwrap();
        // behind a direction such as [calm] the first letter that is spoken
        let all: Vec<&str> = letters["characters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c.as_str().unwrap())
            .collect();
        let behind = all.iter().position(|c| *c == "]").map_or(0, |n| n + 1);
        let first = behind + all[behind..].iter().position(|c| *c != " ").unwrap();
        let zero = (letters["character_start_times_seconds"][first]
            .as_f64()
            .unwrap()
            * 48_000.0)
            .round() as i64;
        let mut sound = vec![0_i16; samples[take].as_u64().unwrap() as usize];
        for word in line["words"].as_array().unwrap() {
            let [from, to] = [1, 2]
                .map(|n| (zero + word[n].as_i64().unwrap()) as usize * RATE as usize / 48_000);
            let end = to.min(sound.len());
            for (n, sample) in sound[..end].iter_mut().enumerate().skip(from) {
                *sample = if n / 20 % 2 == 0 { 6_000 } else { -6_000 };
            }
        }
        write_wav(&dir.path().join(format!("{take}.wav")), RATE, &sound);
    }
    dir
}

fn starts() -> BTreeMap<String, Tick> {
    let starts: BTreeMap<String, f64> = serde_json::from_value(json("starts.json")).unwrap();
    starts
        .into_iter()
        .map(|(line, seconds)| (line, Tick::from_seconds(seconds)))
        .collect()
}

fn import(takes: &Path) -> Clock {
    let fps = FrameRate::new(24, 1).unwrap();
    let end = Tick::from_seconds(62.0);
    let mut clock =
        Clock::import_takes(&voice("lines.json"), takes, fps, end, Some(&starts())).unwrap();
    clock
        .set_fixed_strike("lamp.on", Tick::from_seconds(1.0))
        .unwrap();
    clock
        .set_fixed_strike("lamp.off", Tick::from_seconds(4.0))
        .unwrap();
    clock
        .set_bound_strike(
            "bowl.rings",
            "l08",
            "blue bowl",
            StrikeEdge::Start,
            None,
            Tick::from_seconds(0.2),
        )
        .unwrap();
    clock
        .set_bound_strike(
            "door.shuts",
            "l08",
            "walk by",
            StrikeEdge::Start,
            None,
            Tick(0),
        )
        .unwrap();
    clock
}

fn imported() -> Clock {
    import(takes().path())
}

#[test]
fn section_8_worked_example_and_all_four_take_rows() {
    let mut clock = imported();
    let bowl_rings = Name::new("bowl.rings").unwrap();
    let door_shuts = Name::new("door.shuts").unwrap();
    let lamp_on = Name::new("lamp.on").unwrap();
    let lamp_off = Name::new("lamp.off").unwrap();

    // Row 1 (now): l08 begins at 36.000 s, "blue" 2.450 s and "walk" 4.700 s after its first letter.
    let table = clock.strikes_table().unwrap();
    assert_eq!(table.get(&bowl_rings).unwrap(), Tick(1_855_200));
    assert!((table.get(&bowl_rings).unwrap().seconds() - 38.650).abs() < 1e-9);
    assert_eq!(clock.fps.tick_to_frame(Tick(1_855_200)), 928);

    assert_eq!(table.get(&door_shuts).unwrap(), Tick(1_953_600));
    assert!((table.get(&door_shuts).unwrap().seconds() - 40.700).abs() < 1e-9);
    assert_eq!(clock.fps.tick_to_frame(Tick(1_953_600)), 977);

    assert_eq!(table.get(&lamp_on).unwrap(), Tick(48_000));
    assert_eq!(clock.fps.tick_to_frame(Tick(48_000)), 24);
    assert_eq!(table.get(&lamp_off).unwrap(), Tick(192_000));
    assert_eq!(clock.fps.tick_to_frame(Tick(192_000)), 96);

    let l09_now = clock.lines.iter().find(|l| l.id == "l09").unwrap().start;
    assert_eq!(l09_now, Tick(2_040_000)); // 42.500 s

    // FilmTime carries exact rate, end, and plain Strikes table.
    let film_time = clock.film_time().unwrap();
    assert_eq!(film_time.rate, FrameRate::new(24, 1).unwrap());
    assert_eq!(film_time.end, Tick(2_976_000));
    assert_eq!(film_time.strikes.get(&bowl_rings).unwrap(), Tick(1_855_200));

    // Row 2: "find one blue ..." comes 125 ms later (l08_later.json).
    let mut clock_row2 = clock.clone();
    let r2 = clock_row2
        .retake_from_words_file(
            "l08",
            &voice("l08_later.json"),
            RetakeOptions { ripple: false },
        )
        .unwrap();
    assert_eq!(r2.rippled_by, Tick(0));
    assert!(r2.moved_lines.is_empty());
    let t2_hit = clock_row2.resolve_strike(&bowl_rings).unwrap();
    let t2_fall = clock_row2.resolve_strike(&door_shuts).unwrap();
    assert_eq!(t2_hit, Tick(1_861_200));
    assert!((t2_hit.seconds() - 38.775).abs() < 1e-9);
    assert_eq!(clock_row2.fps.tick_to_frame(t2_hit), 931);
    assert_eq!(t2_fall, Tick(1_959_600));
    assert!((t2_fall.seconds() - 40.825).abs() < 1e-9);
    assert_eq!(clock_row2.fps.tick_to_frame(t2_fall), 980);
    assert_eq!(
        clock_row2
            .lines
            .iter()
            .find(|l| l.id == "l09")
            .unwrap()
            .start,
        Tick(2_040_000),
        "l09 must stay at 42.500 s"
    );

    // Row 3: 1,105 ms later (l08_long.json) WITHOUT --ripple -> REFUSED (runs 140 ms into l09).
    let before_refused = clock.clone();
    let err = clock
        .retake_from_words_file(
            "l08",
            &voice("l08_long.json"),
            RetakeOptions { ripple: false },
        )
        .unwrap_err();
    assert_eq!(err.code, "clock.overrun");
    assert_eq!(err.failure, Failure::Refused);
    assert!(
        err.message.contains("l08")
            && err.message.contains("140 ms")
            && err.message.contains("l09"),
        "unexpected overrun message: {}",
        err.message
    );
    assert!(err.next.contains("--ripple"));
    assert_eq!(
        clock, before_refused,
        "refused retake must not mutate clock"
    );

    // Add a fixed strike at 42.550 s (just after l09's original start) to verify fixed strikes
    // NEVER move with --ripple and are reported in fixed_strike_notices!
    clock
        .set_fixed_strike("cue.fixed", Tick::from_seconds(42.550))
        .unwrap();

    // Row 4: 1,105 ms later (l08_long.json) WITH --ripple -> shifts l09..l12 by 140 ms (6720 ticks).
    let r4 = clock
        .retake_from_words_file(
            "l08",
            &voice("l08_long.json"),
            RetakeOptions { ripple: true },
        )
        .unwrap();
    assert_eq!(r4.rippled_by, Tick(6_720)); // 140 ms
    assert_eq!(r4.moved_lines.len(), 4); // l09, l10, l11, l12
    assert_eq!(r4.moved_lines[0].id, "l09");
    assert_eq!(r4.moved_lines[0].old_start, Tick(2_040_000));
    assert_eq!(r4.moved_lines[0].new_start, Tick(2_046_720)); // 42.640 s

    let t4_hit = clock.resolve_strike(&bowl_rings).unwrap();
    let t4_fall = clock.resolve_strike(&door_shuts).unwrap();
    assert_eq!(t4_hit, Tick(1_908_240));
    assert!((t4_hit.seconds() - 39.755).abs() < 1e-9);
    assert_eq!(clock.fps.tick_to_frame(t4_hit), 955);
    assert_eq!(t4_fall, Tick(2_006_640));
    assert!((t4_fall.seconds() - 41.805).abs() < 1e-9);
    assert_eq!(clock.fps.tick_to_frame(t4_fall), 1004);

    // Verify all later lines moved by exactly +140 ms (+6,720 ticks).
    let starts = starts();
    for id in ["l09", "l10", "l11", "l12"] {
        let ln = clock.lines.iter().find(|l| l.id == id).unwrap();
        assert_eq!(ln.start, starts[id] + Tick(6_720));
    }

    // Verify fixed strike did NOT move and was reported as shifted relative to l09!
    assert_eq!(
        clock
            .resolve_strike(&Name::new("cue.fixed").unwrap())
            .unwrap(),
        Tick::from_seconds(42.550)
    );
    assert_eq!(r4.fixed_strike_notices.len(), 1);
    assert_eq!(r4.fixed_strike_notices[0].name.as_str(), "cue.fixed");
    assert!(r4.fixed_strike_notices[0].note.contains("l09"));

    // Verify bound_strikes report carries old and new frames.
    let hit_mv = r4
        .bound_strikes
        .iter()
        .find(|m| m.name == bowl_rings)
        .unwrap();
    assert_eq!(hit_mv.old_frame, 928);
    assert_eq!(hit_mv.new_frame, 955);
}

#[test]
fn twelve_imported_lines_agree_exactly_with_a_clock_calculated_by_other_code() {
    let takes = takes();
    let imported = import(takes.path());
    let right = Clock::load(&voice("clock.json")).unwrap();
    assert_eq!(imported.lines.len(), 12);
    for (line, right) in imported.lines.iter().zip(&right.lines) {
        assert_eq!(line, right, "{}", right.id);
        assert_eq!(line.sha256.len(), 64);
    }
    assert_eq!(imported, right);
    assert_eq!(
        imported.strikes_table().unwrap(),
        right.strikes_table().unwrap()
    );
    assert!(imported.clashes().is_empty());
    // A direction is not spoken, and one take ends before its last letter does.
    assert_eq!(imported.lines[1].text, "Rain begins, and nobody minds.");
    let late = &imported.lines[4];
    assert!(late.span[1] >= late.words.last().unwrap().end);

    // The digests hold on the disk, and so do short ones of 16 letters.
    imported.verify_takes(takes.path()).unwrap();
    let mut short = right.clone();
    short
        .lines
        .iter_mut()
        .for_each(|line| line.sha256.truncate(16));
    short.verify_takes(takes.path()).unwrap();

    // Lines that have their starts already need none beside them.
    let rate = FrameRate::new(24, 1).unwrap();
    let timed = Clock::import_takes(
        &voice("lines_with_starts.json"),
        takes.path(),
        rate,
        right.end,
        None,
    )
    .unwrap();
    assert_eq!(timed.lines, right.lines[..3]);
}

/// A sound that is not a plain WAV is decoded by ffmpeg, to the same length.
#[test]
fn a_packed_take_gives_the_same_line() {
    let (plain, packed) = (takes(), takes());
    let wav = packed.path().join("l03_t1.wav");
    let done = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&wav)
        .arg(packed.path().join("l03_t1.flac"))
        .status()
        .unwrap();
    assert!(done.success());
    fs::remove_file(&wav).unwrap();
    let [plain, packed] = [plain, packed].map(|takes| import(takes.path()).lines[2].clone());
    assert_eq!(plain.words, packed.words);
    let apart = (plain.span[1].0 - packed.span[1].0).abs();
    assert!(apart <= 48, "{apart} ticks");
    assert_ne!(plain.sha256, packed.sha256);
}

#[test]
fn bound_strike_time_never_stored_in_clock_json_and_hand_edit_moves_strike() {
    let dir = TempDir::new().unwrap();
    let clock_path = dir.path().join("clock.json");
    let clock = imported();
    clock.save(&clock_path).unwrap();

    // Raw text inspection: computed times of bound strikes must NOT appear in clock.json!
    let raw = fs::read_to_string(&clock_path).unwrap();
    assert!(
        !raw.contains("1855200") && !raw.contains("1953600"),
        "computed bound strike ticks must never appear in clock.json"
    );
    let json_val: Value = serde_json::from_str(&raw).unwrap();
    let bowl_rings_obj = json_val["strikes"]["bowl.rings"].as_object().unwrap();
    assert!(bowl_rings_obj.contains_key("line"));
    assert!(bowl_rings_obj.contains_key("words"));
    assert!(!bowl_rings_obj.contains_key("at"));
    assert!(!bowl_rings_obj.contains_key("tick"));
    assert!(!bowl_rings_obj.contains_key("seconds"));
    assert!(!bowl_rings_obj.contains_key("frame"));

    let door_shuts_obj = json_val["strikes"]["door.shuts"].as_object().unwrap();
    assert_eq!(door_shuts_obj.len(), 2); // only "line" and "words"

    // Hand-edit one word time ("blue" in l08 shifted by +24,000 ticks = +0.500 s)
    // and verify reloading moves bowl.rings automatically!
    let mut edited = json_val;
    let words = edited["lines"][7]["words"].as_array_mut().unwrap();
    assert_eq!(words[8][0], Value::String("blue".to_string()));
    let old_start = words[8][1].as_i64().unwrap();
    assert_eq!(old_start, 117_600);
    words[8][1] = Value::from(old_start + 24_000);
    fs::write(&clock_path, serde_json::to_vec_pretty(&edited).unwrap()).unwrap();

    let reloaded = Clock::load(&clock_path).unwrap();
    let moved_tick = reloaded
        .resolve_strike(&Name::new("bowl.rings").unwrap())
        .unwrap();
    assert_eq!(moved_tick, Tick(1_855_200 + 24_000));
    assert_eq!(reloaded.fps.tick_to_frame(moved_tick), 940);
}

#[test]
fn tampered_audio_word_json_or_mix_file_is_refused_with_changed_file() {
    let dir = TempDir::new().unwrap();
    let takes_dir = dir.path().join("takes");
    fs::create_dir_all(&takes_dir).unwrap();

    // l08_t1 alone in a folder of its own.
    let made = takes();
    let src_wav = made.path().join("l08_t1.wav");
    let src_json = made.path().join("l08_t1.json");
    let dst_wav = takes_dir.join("l08_t1.wav");
    let dst_json = takes_dir.join("l08_t1.json");
    fs::copy(&src_wav, &dst_wav).unwrap();
    fs::copy(&src_json, &dst_json).unwrap();

    let lines_path = dir.path().join("lines.json");
    fs::write(
        &lines_path,
        r#"[[36.0, "l08", "On a warm day the birds find one blue bowl. Later two quiet cats walk by."]]"#,
    )
    .unwrap();

    let mut clock = Clock::import_takes(
        &lines_path,
        &takes_dir,
        FrameRate::new(24, 1).unwrap(),
        Tick::from_seconds(62.0),
        None,
    )
    .unwrap();
    clock
        .set_bound_strike(
            "bowl.rings",
            "l08",
            "blue bowl",
            StrikeEdge::Start,
            None,
            Tick::from_seconds(0.2),
        )
        .unwrap();

    // Clean files pass verification.
    assert_eq!(clock.show_verified(&takes_dir).unwrap().len(), 1);

    // Tamper with 1 byte of the audio file under the same name -> MUST be refused!
    let mut wav_bytes = fs::read(&dst_wav).unwrap();
    let last = wav_bytes.len() - 1;
    wav_bytes[last] ^= 0xFF;
    fs::write(&dst_wav, &wav_bytes).unwrap();

    let err = clock.show_verified(&takes_dir).unwrap_err();
    assert_eq!(err.code, "clock.changed_file");
    assert_eq!(err.failure, Failure::Refused);
    assert!(err.next.contains("clock retake"));

    // Restore audio, tamper with word JSON -> MUST also be refused!
    fs::copy(&src_wav, &dst_wav).unwrap();
    let mut json_bytes = fs::read(&dst_json).unwrap();
    json_bytes.push(b' ');
    fs::write(&dst_json, &json_bytes).unwrap();
    let err2 = clock.verify_takes(&takes_dir).unwrap_err();
    assert_eq!(err2.code, "clock.changed_file");

    // Approved mix pinning & tamper refusal.
    let mix_path = dir.path().join("mix.wav");
    fs::write(&mix_path, b"RIFFfake-mix-bytes-v1").unwrap();
    let pin = clock.set_mix(&mix_path, Some(3)).unwrap();
    assert_eq!(pin.revision, Some(3));
    clock.verify_mix(dir.path()).unwrap();

    fs::write(&mix_path, b"RIFFfake-mix-bytes-v2").unwrap();
    let err_mix = clock.verify_mix(dir.path()).unwrap_err();
    assert_eq!(err_mix.code, "clock.changed_file");
    assert!(err_mix.next.contains("clock set mix"));
}

#[test]
fn all_section_8_errors_have_code_and_next_plus_edge_nth_and_srt() {
    let dir = TempDir::new().unwrap();
    let mut clock = imported();

    // 1. clock.no_words: missing word JSON file beside audio.
    let bad_takes = dir.path().join("bad_takes");
    fs::create_dir_all(&bad_takes).unwrap();
    fs::copy(
        takes().path().join("l08_t1.wav"),
        bad_takes.join("l08_t1.wav"),
    )
    .unwrap();
    let one_line = dir.path().join("one.json");
    fs::write(&one_line, r#"[[36.0, "l08", "On a warm day"]]"#).unwrap();
    let err = Clock::import_takes(
        &one_line,
        &bad_takes,
        FrameRate::new(24, 1).unwrap(),
        Tick::from_seconds(62.0),
        None,
    )
    .unwrap_err();
    assert_eq!(err.code, "clock.no_words");
    assert_eq!(err.failure, Failure::Refused);
    assert!(!err.next.is_empty());

    // 2. clock.words: 0 matches -> includes line text.
    let err = clock
        .set_bound_strike(
            "bad.zero",
            "l08",
            "green fire",
            StrikeEdge::Start,
            None,
            Tick(0),
        )
        .unwrap_err();
    assert_eq!(err.code, "clock.words");
    assert_eq!(err.failure, Failure::Refused);
    assert!(err.message.contains("found 0 times") && err.message.contains("blue bowl"));
    assert!(!err.next.is_empty());

    // 3. clock.words: ambiguous (>1 match without --nth) -> suggests --nth!
    // The word "the" stands twice in l04.
    let err = clock
        .set_bound_strike("bad.ambig", "l04", "the", StrikeEdge::Start, None, Tick(0))
        .unwrap_err();
    assert_eq!(err.code, "clock.words");
    assert!(err.message.contains("found 2 times"));
    assert!(err.next.contains("--nth"));

    // Disambiguated with --nth 2 and --edge end succeeds!
    let nth_row = clock
        .set_bound_strike("rain.the", "l04", "the", StrikeEdge::End, Some(2), Tick(0))
        .unwrap();
    // l04 starts at 14.000 s, and its second "the" ends 3.473 s later
    assert_eq!(nth_row.tick, Tick(672_000 + 166_704));

    // Out-of-range --nth fails with clock.words.
    let err = clock
        .set_bound_strike("bad.nth", "l04", "the", StrikeEdge::Start, Some(5), Tick(0))
        .unwrap_err();
    assert_eq!(err.code, "clock.words");

    // 4. clock.unknown_line
    let err = clock
        .set_bound_strike("bad.line", "z99", "hello", StrikeEdge::Start, None, Tick(0))
        .unwrap_err();
    assert_eq!(err.code, "clock.unknown_line");
    assert_eq!(err.failure, Failure::NotFound);
    assert!(!err.next.is_empty());

    // 5. clock.unknown_strike
    let err = clock
        .resolve_strike(&Name::new("does.not_exist").unwrap())
        .unwrap_err();
    assert_eq!(err.code, "clock.unknown_strike");
    assert_eq!(err.failure, Failure::NotFound);
    assert!(err.next.contains("clock show"));

    // 6. clock.outside
    let err = clock.check_in_bounds(Tick::from_seconds(70.0)).unwrap_err();
    assert_eq!(err.code, "clock.outside");
    assert_eq!(err.failure, Failure::Refused);
    assert!(err.message.contains("62.000"));
    assert!(!err.next.is_empty());

    let err = clock
        .set_fixed_strike("too.late", Tick::from_seconds(62.0))
        .unwrap_err();
    assert_eq!(err.code, "clock.outside");

    // 7. clock.overrun on set_line_start
    let err = clock
        .set_line_start("l08", Tick::from_seconds(37.1))
        .unwrap_err();
    assert_eq!(err.code, "clock.overrun");
    assert_eq!(err.failure, Failure::Refused);
    assert!(!err.next.is_empty());

    // 8. SRT export reflects line starts & moves on --ripple!
    let srt_before = clock.export_srt();
    assert!(srt_before.contains("00:00:00,500 --> "));
    assert!(srt_before.contains("Morning is a quiet hour."));
    assert!(srt_before.contains("00:00:42,500 --> "));
    assert!(srt_before.contains("By evening every cup is back on its shelf."));

    clock
        .retake_from_words_file(
            "l08",
            &voice("l08_long.json"),
            RetakeOptions { ripple: true },
        )
        .unwrap();
    let srt_after = clock.export_srt();
    assert!(
        srt_after.contains("00:00:42,640 --> "),
        "l09 subtitle must shift by +140 ms after ripple"
    );

    // 9. clock.overrun into `end` even with --ripple (when film end is too short).
    let mut short_clock = imported();
    short_clock.end = Tick(2_841_000); // l12 ends at 2_838_006, and 6_720 later with the ripple
    let err = short_clock
        .retake_from_words_file(
            "l08",
            &voice("l08_long.json"),
            RetakeOptions { ripple: true },
        )
        .unwrap_err();
    assert_eq!(err.code, "clock.overrun");
    assert!(err.message.contains("end"));

    // 10. clock.bad_rate via rendom_core::FrameRate and clock.bad_schema on load.
    let err_rate = FrameRate::new(0, 1).unwrap_err();
    assert_eq!(err_rate.code, "clock.bad_rate");
    let bad_schema = dir.path().join("bad_schema.json");
    fs::write(
        &bad_schema,
        r#"{"schema":"rendom.clock/99","fps":[24,1],"end":48000,"lines":[],"strikes":{}}"#,
    )
    .unwrap();
    let err_schema = Clock::load(&bad_schema).unwrap_err();
    assert_eq!(err_schema.code, "clock.bad_schema");
}

/// Writes one channel of 16 bit samples.
fn write_wav(path: &Path, rate: u32, samples: &[i16]) {
    let body: Vec<u8> = samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect();
    let mut file = Vec::with_capacity(44 + body.len());
    file.extend_from_slice(b"RIFF");
    file.extend_from_slice(&(36 + body.len() as u32).to_le_bytes());
    file.extend_from_slice(b"WAVEfmt ");
    file.extend_from_slice(&16_u32.to_le_bytes());
    for short in [1_u16, 1] {
        file.extend_from_slice(&short.to_le_bytes()); // plain samples, one channel
    }
    file.extend_from_slice(&rate.to_le_bytes());
    file.extend_from_slice(&(2 * rate).to_le_bytes());
    for short in [2_u16, 16] {
        file.extend_from_slice(&short.to_le_bytes()); // bytes and bits of a sample
    }
    file.extend_from_slice(b"data");
    file.extend_from_slice(&(body.len() as u32).to_le_bytes());
    file.extend(body);
    fs::write(path, file).unwrap();
}

#[test]
fn retake_from_audio_and_alignment_files_updates_hash_and_moves_bound_strike() {
    let dir = TempDir::new().unwrap();
    let takes_dir = dir.path().join("takes");
    fs::create_dir_all(&takes_dir).unwrap();

    // Take 1: "Go now." where "now" starts at 0.50 s (relative to "G" at 0.10 s -> 0.40 s = 19,200 ticks).
    let wav1 = takes_dir.join("l01_t1.wav");
    let json1 = takes_dir.join("l01_t1.json");
    write_wav(&wav1, 48_000, &vec![0; 96_000]); // 2.0 s
    fs::write(
        &json1,
        r#"{
          "characters": ["G","o"," ","n","o","w","."],
          "character_start_times_seconds": [0.10, 0.20, 0.30, 0.50, 0.60, 0.70, 0.80],
          "character_end_times_seconds":   [0.20, 0.30, 0.50, 0.60, 0.70, 0.80, 0.90]
        }"#,
    )
    .unwrap();

    let lines_json = dir.path().join("lines.json");
    fs::write(&lines_json, r#"[[1.0, "l01", "Go now."]]"#).unwrap();

    let mut clock = Clock::import_takes(
        &lines_json,
        &takes_dir,
        FrameRate::new(24, 1).unwrap(),
        Tick::from_seconds(10.0),
        None,
    )
    .unwrap();
    clock
        .set_bound_strike("hit.now", "l01", "now", StrikeEdge::Start, None, Tick(0))
        .unwrap();
    // 1.0 s + 0.40 s = 1.40 s = 67,200 ticks
    let hit = Name::new("hit.now").unwrap();
    assert_eq!(clock.resolve_strike(&hit).unwrap(), Tick(67_200));
    clock.verify_takes(&takes_dir).unwrap();

    // Take 2: "now" starts 250 ms later (at 0.75 s -> relative 0.65 s = 31,200 ticks).
    let wav2 = takes_dir.join("l01_t2.wav");
    let json2 = takes_dir.join("l01_t2.json");
    write_wav(&wav2, 48_000, &vec![0; 120_000]); // 2.5 s
    fs::write(
        &json2,
        r#"{
          "characters": ["G","o"," ","n","o","w","."],
          "character_start_times_seconds": [0.10, 0.20, 0.30, 0.75, 0.85, 0.95, 1.05],
          "character_end_times_seconds":   [0.20, 0.30, 0.75, 0.85, 0.95, 1.05, 1.15]
        }"#,
    )
    .unwrap();

    let report = clock
        .retake_from_take_files(
            "l01",
            "l01_t2",
            &wav2,
            &json2,
            RetakeOptions { ripple: false },
        )
        .unwrap();
    assert_eq!(report.bound_strikes.len(), 1);
    assert_eq!(report.bound_strikes[0].old_tick, Tick(67_200));
    assert_eq!(report.bound_strikes[0].new_tick, Tick(79_200)); // 1.65 s
    clock.verify_takes(&takes_dir).unwrap();
}

// ---------------------------------------------------------------------------
// Cross-process OS file-lock tests for clock.json
// ---------------------------------------------------------------------------

#[test]
fn clock_conc_worker_entry() {
    if std::env::var("RENDOM_CLOCK_CONC_WORKER").ok().as_deref() != Some("1") {
        return;
    }
    let clock_path = PathBuf::from(std::env::var("RENDOM_CLOCK_PATH").unwrap());
    let mode = std::env::var("RENDOM_CLOCK_MODE").unwrap();
    let store = ClockStore::open(&clock_path);

    if mode == "hold_lock" {
        let _ = store.update(|_clock| {
            println!("HOLDING_CLOCK_LOCK");
            let _ = std::io::stdout().flush();
            std::thread::sleep(Duration::from_secs(30));
            Ok(())
        });
        return;
    }

    println!("READY");
    let _ = std::io::stdout().flush();
    let mut go = String::new();
    std::io::stdin().read_line(&mut go).unwrap();

    match mode.as_str() {
        "strikes" => {
            for i in 1..=20u32 {
                let sname = format!("beat.s{i:02}");
                store
                    .update(|c| {
                        c.set_bound_strike(
                            &sname,
                            "l08",
                            "blue bowl",
                            StrikeEdge::Start,
                            None,
                            Tick(i as i64 * 48),
                        )?;
                        Ok(())
                    })
                    .unwrap_or_else(|e| panic!("strike worker {i} failed: {e}"));
            }
            println!("DONE|strikes");
        }
        "line_starts" => {
            for i in 1..=20u32 {
                // Shift l08 start incrementally up to +50 ms (36.000 -> 36.050 s, well below l09).
                let start = Tick::from_seconds(36.0) + Tick(i as i64 * 120);
                store
                    .update(|c| {
                        c.set_line_start("l08", start)?;
                        Ok(())
                    })
                    .unwrap_or_else(|e| panic!("line_start worker {i} failed: {e}"));
            }
            println!("DONE|line_starts");
        }
        other => panic!("unknown worker mode {other}"),
    }
    let _ = std::io::stdout().flush();
}

fn kill_exact_pid(pid: u32) {
    #[cfg(windows)]
    {
        let status = Command::new("taskkill")
            .args(["/F", "/PID", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("failed to invoke taskkill");
        assert!(status.success(), "taskkill failed for PID {pid}");
    }
    #[cfg(not(windows))]
    {
        let status = Command::new("kill")
            .args(["-9", &pid.to_string()])
            .status()
            .expect("failed to invoke kill");
        assert!(status.success(), "kill -9 failed for PID {pid}");
    }
}

fn wait_for_clock_line(reader: &mut BufReader<impl std::io::Read>, expected: &str) {
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap() > 0 {
        if line.trim() == expected {
            return;
        }
        line.clear();
    }
    panic!("child exited before printing '{expected}'");
}

#[test]
fn two_processes_updating_clock_preserve_both_strikes_and_line_starts_and_recover_killed_lock() {
    let dir = TempDir::new().unwrap();
    let clock_path = dir.path().join("clock.json");
    let initial = imported();
    let store = ClockStore::open(&clock_path);
    store.save(&initial).unwrap();
    let exe = std::env::current_exe().unwrap();

    // Part A: two real processes concurrently updating strikes vs line starts (20 updates each).
    let spawn_mode = |mode: &str| {
        Command::new(&exe)
            .args(["--exact", "clock_conc_worker_entry", "--nocapture"])
            .env("RENDOM_CLOCK_CONC_WORKER", "1")
            .env("RENDOM_CLOCK_PATH", &clock_path)
            .env("RENDOM_CLOCK_MODE", mode)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn clock worker")
    };

    let mut c1 = spawn_mode("strikes");
    let mut c2 = spawn_mode("line_starts");

    let mut r1 = BufReader::new(c1.stdout.take().unwrap());
    let mut r2 = BufReader::new(c2.stdout.take().unwrap());
    wait_for_clock_line(&mut r1, "READY");
    wait_for_clock_line(&mut r2, "READY");

    writeln!(c1.stdin.as_mut().unwrap(), "GO").unwrap();
    writeln!(c2.stdin.as_mut().unwrap(), "GO").unwrap();
    drop(c1.stdin.take());
    drop(c2.stdin.take());

    wait_for_clock_line(&mut r1, "DONE|strikes");
    wait_for_clock_line(&mut r2, "DONE|line_starts");
    assert!(c1.wait().unwrap().success());
    assert!(c2.wait().unwrap().success());

    let final_clock = store.load().unwrap();
    // Line l08 must have process 2's final start (+2400 ticks = +50 ms).
    let expected_start = Tick::from_seconds(36.0) + Tick(2_400);
    let l08 = final_clock.lines.iter().find(|l| l.id == "l08").unwrap();
    assert_eq!(l08.start, expected_start);

    // Every single one of process 1's 20 bound strikes must be present and resolve against l08's new start!
    for i in 1..=20u32 {
        let name = Name::new(&format!("beat.s{i:02}")).unwrap();
        let resolved = final_clock.resolve_strike(&name).unwrap();
        assert_eq!(
            resolved,
            expected_start + Tick(117_600) + Tick(i as i64 * 48)
        );
    }

    // Part B: killed lock holder produces `clock.busy` while alive and does not block after death.
    let mut holder = Command::new(&exe)
        .args(["--exact", "clock_conc_worker_entry", "--nocapture"])
        .env("RENDOM_CLOCK_CONC_WORKER", "1")
        .env("RENDOM_CLOCK_PATH", &clock_path)
        .env("RENDOM_CLOCK_MODE", "hold_lock")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn clock lock holder");
    let pid = holder.id();
    let mut rh = BufReader::new(holder.stdout.take().unwrap());
    wait_for_clock_line(&mut rh, "HOLDING_CLOCK_LOCK");

    let busy_err = ClockStore::open(&clock_path)
        .with_lock_timeout(Duration::from_millis(120))
        .update(|c| {
            c.set_fixed_strike("after.kill", Tick::from_seconds(1.0))?;
            Ok(())
        })
        .unwrap_err();
    assert_eq!(busy_err.code, "clock.busy");
    assert_eq!(busy_err.failure, Failure::Conflict);
    assert!(!busy_err.next.is_empty());

    kill_exact_pid(pid);
    assert!(!holder.wait().unwrap().success());

    // Immediately succeeds once holder is dead.
    ClockStore::open(&clock_path)
        .with_lock_timeout(Duration::from_millis(500))
        .update(|c| {
            c.set_fixed_strike("after.kill", Tick::from_seconds(1.0))?;
            Ok(())
        })
        .unwrap();
    let reloaded = store.load().unwrap();
    assert_eq!(
        reloaded
            .resolve_strike(&Name::new("after.kill").unwrap())
            .unwrap(),
        Tick::from_seconds(1.0)
    );
}
