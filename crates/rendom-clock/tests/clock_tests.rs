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

const R4_LINES: &str = "C:/Developer/domios-promo/film/hogwarts/sound/r4/lines.json";
const R4_TAKES: &str = "C:/Developer/domios-promo/film/hogwarts/sound/r4/vo/takes";
const OLD_LINES: &str = "C:/Developer/domios-promo/film/hogwarts/sound/lines.json";
const OLD_TAKES: &str = "C:/Developer/domios-promo/film/hogwarts/sound/vo/takes";
const COUNCIL_CLOCK: &str = "C:/Developer/art-engine-refs/council/trial/clock.json";
const A08_LATER: &str = "C:/Developer/art-engine-refs/council/trial/a08_later.json";
const A08_LONG: &str = "C:/Developer/art-engine-refs/council/trial/a08_long.json";

fn castle_starts() -> BTreeMap<String, Tick> {
    [
        ("a01", 0.3),
        ("a02", 4.7),
        ("a03", 8.35),
        ("a04", 16.1),
        ("a05", 21.7),
        ("a06", 25.9),
        ("a07", 31.0),
        ("a08", 39.4),
        ("a09", 45.5),
        ("a10", 49.9),
        ("a11", 55.1),
        ("a12", 61.2),
    ]
    .into_iter()
    .map(|(k, s)| (k.to_string(), Tick::from_seconds(s)))
    .collect()
}

fn import_castle_clock() -> Clock {
    let fps = FrameRate::new(24, 1).unwrap();
    let end = Tick::from_seconds(65.0);
    let starts = castle_starts();
    let mut clock = Clock::import_takes(
        Path::new(R4_LINES),
        Path::new(R4_TAKES),
        fps,
        end,
        Some(&starts),
    )
    .unwrap();
    clock
        .set_fixed_strike("light.on", Tick::from_seconds(0.8))
        .unwrap();
    clock
        .set_fixed_strike("light.off", Tick::from_seconds(4.3))
        .unwrap();
    clock
        .set_bound_strike(
            "tower.hit",
            "a08",
            "tall tower",
            StrikeEdge::Start,
            None,
            Tick::from_seconds(0.2),
        )
        .unwrap();
    clock
        .set_bound_strike(
            "towers.fall",
            "a08",
            "come down",
            StrikeEdge::Start,
            None,
            Tick(0),
        )
        .unwrap();
    clock
}

#[test]
fn section_8_worked_example_and_all_four_take_rows() {
    let mut clock = import_castle_clock();
    let tower_hit = Name::new("tower.hit").unwrap();
    let towers_fall = Name::new("towers.fall").unwrap();
    let light_on = Name::new("light.on").unwrap();
    let light_off = Name::new("light.off").unwrap();

    // Row 1 (now): exact section 8 worked example numbers.
    let table = clock.strikes_table().unwrap();
    assert_eq!(table.get(&tower_hit).unwrap(), Tick(2_016_000));
    assert!((table.get(&tower_hit).unwrap().seconds() - 42.000).abs() < 1e-9);
    assert_eq!(clock.fps.tick_to_frame(Tick(2_016_000)), 1008);

    assert_eq!(table.get(&towers_fall).unwrap(), Tick(2_125_440));
    assert!((table.get(&towers_fall).unwrap().seconds() - 44.280).abs() < 1e-9);
    assert_eq!(clock.fps.tick_to_frame(Tick(2_125_440)), 1063);

    assert_eq!(table.get(&light_on).unwrap(), Tick(38_400));
    assert_eq!(clock.fps.tick_to_frame(Tick(38_400)), 20);
    assert_eq!(table.get(&light_off).unwrap(), Tick(206_400));
    assert_eq!(clock.fps.tick_to_frame(Tick(206_400)), 104);

    let a09_now = clock.lines.iter().find(|l| l.id == "a09").unwrap().start;
    assert_eq!(a09_now, Tick(2_184_000)); // 45.500 s

    // FilmTime carries exact rate, end, and plain Strikes table.
    let film_time = clock.film_time().unwrap();
    assert_eq!(film_time.rate, FrameRate::new(24, 1).unwrap());
    assert_eq!(film_time.end, Tick(3_120_000));
    assert_eq!(film_time.strikes.get(&tower_hit).unwrap(), Tick(2_016_000));

    // Row 2: "the story ..." comes 125 ms later (a08_later.json).
    let mut clock_row2 = clock.clone();
    let r2 = clock_row2
        .retake_from_words_file("a08", Path::new(A08_LATER), RetakeOptions { ripple: false })
        .unwrap();
    assert_eq!(r2.rippled_by, Tick(0));
    assert!(r2.moved_lines.is_empty());
    let t2_hit = clock_row2.resolve_strike(&tower_hit).unwrap();
    let t2_fall = clock_row2.resolve_strike(&towers_fall).unwrap();
    assert_eq!(t2_hit, Tick(2_022_000));
    assert!((t2_hit.seconds() - 42.125).abs() < 1e-9);
    assert_eq!(clock_row2.fps.tick_to_frame(t2_hit), 1011);
    assert_eq!(t2_fall, Tick(2_131_440));
    assert!((t2_fall.seconds() - 44.405).abs() < 1e-9);
    assert_eq!(clock_row2.fps.tick_to_frame(t2_fall), 1066);
    assert_eq!(
        clock_row2.lines.iter().find(|l| l.id == "a09").unwrap().start,
        Tick(2_184_000),
        "a09 must stay at 45.500 s"
    );

    // Row 3: 600 ms later (a08_long.json) WITHOUT --ripple -> REFUSED (runs 140 ms into a09).
    let before_refused = clock.clone();
    let err = clock
        .retake_from_words_file("a08", Path::new(A08_LONG), RetakeOptions { ripple: false })
        .unwrap_err();
    assert_eq!(err.code, "clock.overrun");
    assert_eq!(err.failure, Failure::Refused);
    assert!(
        err.message.contains("a08") && err.message.contains("140 ms") && err.message.contains("a09"),
        "unexpected overrun message: {}",
        err.message
    );
    assert!(err.next.contains("--ripple"));
    assert_eq!(clock, before_refused, "refused retake must not mutate clock");

    // Add a fixed strike at 45.550 s (just after a09's original start) to verify fixed strikes
    // NEVER move with --ripple and are reported in fixed_strike_notices!
    clock
        .set_fixed_strike("cue.fixed", Tick::from_seconds(45.550))
        .unwrap();

    // Row 4: 600 ms later (a08_long.json) WITH --ripple -> shifts a09..a12 by 140 ms (6720 ticks).
    let r4 = clock
        .retake_from_words_file("a08", Path::new(A08_LONG), RetakeOptions { ripple: true })
        .unwrap();
    assert_eq!(r4.rippled_by, Tick(6_720)); // 140 ms
    assert_eq!(r4.moved_lines.len(), 4); // a09, a10, a11, a12
    assert_eq!(r4.moved_lines[0].id, "a09");
    assert_eq!(r4.moved_lines[0].old_start, Tick(2_184_000));
    assert_eq!(r4.moved_lines[0].new_start, Tick(2_190_720)); // 45.640 s

    let t4_hit = clock.resolve_strike(&tower_hit).unwrap();
    let t4_fall = clock.resolve_strike(&towers_fall).unwrap();
    assert_eq!(t4_hit, Tick(2_044_800));
    assert!((t4_hit.seconds() - 42.600).abs() < 1e-9);
    assert_eq!(clock.fps.tick_to_frame(t4_hit), 1023);
    assert_eq!(t4_fall, Tick(2_154_240));
    assert!((t4_fall.seconds() - 44.880).abs() < 1e-9);
    assert_eq!(clock.fps.tick_to_frame(t4_fall), 1078);

    // Verify all later lines moved by exactly +140 ms (+6,720 ticks).
    let starts = castle_starts();
    for id in ["a09", "a10", "a11", "a12"] {
        let ln = clock.lines.iter().find(|l| l.id == id).unwrap();
        assert_eq!(ln.start, starts[id] + Tick(6_720));
    }

    // Verify fixed strike did NOT move and was reported as shifted relative to a09!
    assert_eq!(
        clock.resolve_strike(&Name::new("cue.fixed").unwrap()).unwrap(),
        Tick::from_seconds(45.550)
    );
    assert_eq!(r4.fixed_strike_notices.len(), 1);
    assert_eq!(r4.fixed_strike_notices[0].name.as_str(), "cue.fixed");
    assert!(r4.fixed_strike_notices[0].note.contains("a09"));

    // Verify bound_strikes report carries old and new frames.
    let hit_mv = r4
        .bound_strikes
        .iter()
        .find(|m| m.name == tower_hit)
        .unwrap();
    assert_eq!(hit_mv.old_frame, 1008);
    assert_eq!(hit_mv.new_frame, 1023);
}

#[test]
fn twelve_real_castle_lines_agree_exactly_with_council_clock_py() {
    let imported = import_castle_clock();
    let council = Clock::load(Path::new(COUNCIL_CLOCK)).unwrap();

    assert_eq!(imported.lines.len(), 12);
    assert_eq!(council.lines.len(), 12);
    assert_eq!(imported.fps, council.fps);
    assert_eq!(imported.end, council.end);

    for (imp, ref_ln) in imported.lines.iter().zip(council.lines.iter()) {
        assert_eq!(imp.id, ref_ln.id, "line id mismatch");
        assert_eq!(imp.text, ref_ln.text, "text mismatch on {}", imp.id);
        assert_eq!(imp.take, ref_ln.take, "take mismatch on {}", imp.id);
        assert_eq!(imp.start, ref_ln.start, "start mismatch on {}", imp.id);
        assert_eq!(imp.span, ref_ln.span, "span mismatch on {}", imp.id);
        assert_eq!(imp.words, ref_ln.words, "words mismatch on {}", imp.id);
        assert!(
            imp.sha256.starts_with(&ref_ln.sha256),
            "sha256 prefix mismatch on {}: imported {} vs council {}",
            imp.id,
            imp.sha256,
            ref_ln.sha256
        );
        assert_eq!(imp.sha256.len(), 64, "imported hash should be full 64-char sha256");
    }

    // Strikes agree bit-for-bit with council's clock.json.
    assert_eq!(imported.strikes_table().unwrap(), council.strikes_table().unwrap());
    assert!(imported.clashes().is_empty());

    // Both council's 16-char hashes and our 64-char hashes verify cleanly against disk!
    council.verify_takes(Path::new(R4_TAKES)).unwrap();
    imported.verify_takes(Path::new(R4_TAKES)).unwrap();

    // Also verify the 10-line older draft (`sound/lines.json` + `sound/vo/takes/`) imports cleanly.
    let old_clock = Clock::import_takes(
        Path::new(OLD_LINES),
        Path::new(OLD_TAKES),
        FrameRate::new(24, 1).unwrap(),
        Tick::from_seconds(65.0),
        None,
    )
    .unwrap();
    assert_eq!(old_clock.lines.len(), 10);
    assert_eq!(old_clock.lines[0].id, "h1");
    assert_eq!(old_clock.lines[0].start, Tick::from_seconds(0.3));
}

#[test]
fn bound_strike_time_never_stored_in_clock_json_and_hand_edit_moves_strike() {
    let dir = TempDir::new().unwrap();
    let clock_path = dir.path().join("clock.json");
    let clock = import_castle_clock();
    clock.save(&clock_path).unwrap();

    // Raw text inspection: computed times of bound strikes must NOT appear in clock.json!
    let raw = fs::read_to_string(&clock_path).unwrap();
    assert!(
        !raw.contains("2016000") && !raw.contains("2125440"),
        "computed bound strike ticks must never appear in clock.json"
    );
    let json_val: Value = serde_json::from_str(&raw).unwrap();
    let tower_hit_obj = json_val["strikes"]["tower.hit"].as_object().unwrap();
    assert!(tower_hit_obj.contains_key("line"));
    assert!(tower_hit_obj.contains_key("words"));
    assert!(!tower_hit_obj.contains_key("at"));
    assert!(!tower_hit_obj.contains_key("tick"));
    assert!(!tower_hit_obj.contains_key("seconds"));
    assert!(!tower_hit_obj.contains_key("frame"));

    let towers_fall_obj = json_val["strikes"]["towers.fall"].as_object().unwrap();
    assert_eq!(towers_fall_obj.len(), 2); // only "line" and "words"

    // Hand-edit one word time ("tall" in a08 shifted by +24,000 ticks = +0.500 s)
    // and verify reloading moves tower.hit automatically!
    let mut edited = json_val;
    let a08_words = edited["lines"][7]["words"].as_array_mut().unwrap();
    assert_eq!(a08_words[7][0], Value::String("tall".to_string()));
    let old_tall_start = a08_words[7][1].as_i64().unwrap();
    assert_eq!(old_tall_start, 115_200);
    a08_words[7][1] = Value::from(old_tall_start + 24_000);
    fs::write(&clock_path, serde_json::to_vec_pretty(&edited).unwrap()).unwrap();

    let reloaded = Clock::load(&clock_path).unwrap();
    let moved_tick = reloaded
        .resolve_strike(&Name::new("tower.hit").unwrap())
        .unwrap();
    assert_eq!(moved_tick, Tick(2_016_000 + 24_000));
    assert_eq!(reloaded.fps.tick_to_frame(moved_tick), 1020);
}

#[test]
fn tampered_audio_word_json_or_mix_file_is_refused_with_changed_file() {
    let dir = TempDir::new().unwrap();
    let takes_dir = dir.path().join("takes");
    fs::create_dir_all(&takes_dir).unwrap();

    // Copy a08_t1.mp3 and a08_t1.json into our temp folder.
    let src_mp3 = Path::new(R4_TAKES).join("a08_t1.mp3");
    let src_json = Path::new(R4_TAKES).join("a08_t1.json");
    let dst_mp3 = takes_dir.join("a08_t1.mp3");
    let dst_json = takes_dir.join("a08_t1.json");
    fs::copy(&src_mp3, &dst_mp3).unwrap();
    fs::copy(&src_json, &dst_json).unwrap();

    let lines_path = dir.path().join("lines.json");
    fs::write(
        &lines_path,
        r#"[[39.4, "a08", "By film six, the story needs one tall tower. So two old ones come down."]]"#,
    )
    .unwrap();

    let mut clock = Clock::import_takes(
        &lines_path,
        &takes_dir,
        FrameRate::new(24, 1).unwrap(),
        Tick::from_seconds(65.0),
        None,
    )
    .unwrap();
    clock
        .set_bound_strike(
            "tower.hit",
            "a08",
            "tall tower",
            StrikeEdge::Start,
            None,
            Tick::from_seconds(0.2),
        )
        .unwrap();

    // Clean files pass verification.
    assert_eq!(clock.show_verified(&takes_dir).unwrap().len(), 1);

    // Tamper with 1 byte of the audio file under the same name -> MUST be refused!
    let mut mp3_bytes = fs::read(&dst_mp3).unwrap();
    let last = mp3_bytes.len() - 1;
    mp3_bytes[last] ^= 0xFF;
    fs::write(&dst_mp3, &mp3_bytes).unwrap();

    let err = clock.show_verified(&takes_dir).unwrap_err();
    assert_eq!(err.code, "clock.changed_file");
    assert_eq!(err.failure, Failure::Refused);
    assert!(err.next.contains("clock retake"));

    // Restore audio, tamper with word JSON -> MUST also be refused!
    fs::copy(&src_mp3, &dst_mp3).unwrap();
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
    let mut clock = import_castle_clock();

    // 1. clock.no_words: missing word JSON file beside audio.
    let bad_takes = dir.path().join("bad_takes");
    fs::create_dir_all(&bad_takes).unwrap();
    fs::copy(
        Path::new(R4_TAKES).join("a08_t1.mp3"),
        bad_takes.join("a08_t1.mp3"),
    )
    .unwrap();
    let one_line = dir.path().join("one.json");
    fs::write(&one_line, r#"[[39.4, "a08", "By film six"]]"#).unwrap();
    let err = Clock::import_takes(
        &one_line,
        &bad_takes,
        FrameRate::new(24, 1).unwrap(),
        Tick::from_seconds(65.0),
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
            "a08",
            "dragon fire",
            StrikeEdge::Start,
            None,
            Tick(0),
        )
        .unwrap_err();
    assert_eq!(err.code, "clock.words");
    assert_eq!(err.failure, Failure::Refused);
    assert!(err.message.contains("found 0 times") && err.message.contains("tall tower"));
    assert!(!err.next.is_empty());

    // 3. clock.words: ambiguous (>1 match without --nth) -> suggests --nth!
    // In a04: "They copied its walls, added a hall like the one in Oxford, and Scotland gave the lake."
    // The word "the" occurs twice!
    let err = clock
        .set_bound_strike("bad.ambig", "a04", "the", StrikeEdge::Start, None, Tick(0))
        .unwrap_err();
    assert_eq!(err.code, "clock.words");
    assert!(err.message.contains("found 2 times"));
    assert!(err.next.contains("--nth"));

    // Disambiguated with --nth 2 and --edge end succeeds!
    let nth_row = clock
        .set_bound_strike(
            "lake.the",
            "a04",
            "the",
            StrikeEdge::End,
            Some(2),
            Tick(0),
        )
        .unwrap();
    // a04 start = 772_800; 2nd "the" end = 218_880 -> 991_680
    assert_eq!(nth_row.tick, Tick(772_800 + 218_880));

    // Out-of-range --nth fails with clock.words.
    let err = clock
        .set_bound_strike("bad.nth", "a04", "the", StrikeEdge::Start, Some(5), Tick(0))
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
    assert!(err.message.contains("65.000"));
    assert!(!err.next.is_empty());

    let err = clock
        .set_fixed_strike("too.late", Tick::from_seconds(65.0))
        .unwrap_err();
    assert_eq!(err.code, "clock.outside");

    // 7. clock.overrun on set_line_start
    let err = clock
        .set_line_start("a08", Tick::from_seconds(40.5))
        .unwrap_err();
    assert_eq!(err.code, "clock.overrun");
    assert_eq!(err.failure, Failure::Refused);
    assert!(!err.next.is_empty());

    // 8. SRT export reflects line starts & moves on --ripple!
    let srt_before = clock.export_srt();
    assert!(srt_before.contains("00:00:00,300 --> "));
    assert!(srt_before.contains("Hogwarts was a model."));
    assert!(srt_before.contains("00:00:45,500 --> "));
    assert!(srt_before.contains("By the last film, every trace of that real place was gone."));

    clock
        .retake_from_words_file("a08", Path::new(A08_LONG), RetakeOptions { ripple: true })
        .unwrap();
    let srt_after = clock.export_srt();
    assert!(
        srt_after.contains("00:00:45,640 --> "),
        "a09 subtitle must shift by +140 ms after ripple"
    );

    // 9. clock.overrun into `end` even with --ripple (when film end is too short).
    let mut short_clock = import_castle_clock();
    short_clock.end = Tick(3_025_000); // a12 ends at 3_022_080; +6720 ripple -> 3_028_800 > 3_025_000
    let err = short_clock
        .retake_from_words_file("a08", Path::new(A08_LONG), RetakeOptions { ripple: true })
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

/// Write a minimal valid 48 kHz mono 16-bit PCM WAV file of `num_samples` silent samples.
fn write_pcm_wav(path: &Path, num_samples: u32) {
    let data_bytes = num_samples * 2;
    let riff_size = 36 + data_bytes;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&48_000u32.to_le_bytes()); // sample rate
    buf.extend_from_slice(&96_000u32.to_le_bytes()); // byte rate
    buf.extend_from_slice(&2u16.to_le_bytes()); // block align
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    buf.resize(44 + data_bytes as usize, 0);
    fs::write(path, buf).unwrap();
}

#[test]
fn retake_from_real_audio_and_alignment_files_updates_hash_and_moves_bound_strike() {
    let dir = TempDir::new().unwrap();
    let takes_dir = dir.path().join("takes");
    fs::create_dir_all(&takes_dir).unwrap();

    // Take 1: "Go now." where "now" starts at 0.50 s (relative to "G" at 0.10 s -> 0.40 s = 19,200 ticks).
    let wav1 = takes_dir.join("l01_t1.wav");
    let json1 = takes_dir.join("l01_t1.json");
    write_pcm_wav(&wav1, 96_000); // 2.0 s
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
    write_pcm_wav(&wav2, 120_000); // 2.5 s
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
        .retake_from_take_files("l01", "l01_t2", &wav2, &json2, RetakeOptions { ripple: false })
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
                            "a08",
                            "tall tower",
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
                // Shift a08 start incrementally up to +50 ms (39.400 -> 39.450 s, well below a09).
                let start = Tick::from_seconds(39.4) + Tick(i as i64 * 120);
                store
                    .update(|c| {
                        c.set_line_start("a08", start)?;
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
    let initial = import_castle_clock();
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
    // Line a08 must have process 2's final start (+2400 ticks = +50 ms).
    let expected_a08_start = Tick::from_seconds(39.4) + Tick(2_400);
    let a08 = final_clock.lines.iter().find(|l| l.id == "a08").unwrap();
    assert_eq!(a08.start, expected_a08_start);

    // Every single one of process 1's 20 bound strikes must be present and resolve against a08's new start!
    for i in 1..=20u32 {
        let name = Name::new(&format!("beat.s{i:02}")).unwrap();
        let resolved = final_clock.resolve_strike(&name).unwrap();
        assert_eq!(resolved, expected_a08_start + Tick(115_200) + Tick(i as i64 * 48));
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
