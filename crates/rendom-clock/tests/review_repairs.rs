use rendom_clock::{Clock, ClockLine, RetakeOptions, StrikeEdge, WordTiming};
use rendom_core::{FrameRate, Tick};
use std::fs;

fn make_zero_start_clock() -> Clock {
    let ln = |id: &str, words: &[&str]| ClockLine {
        id: id.into(),
        text: words.join(" "),
        take: format!("{id}_t1"),
        sha256: "0".repeat(64),
        start: Tick(0),
        span: [Tick(-1920), Tick(96_000)],
        words: words
            .iter()
            .enumerate()
            .map(|(i, w)| WordTiming::new(*w, Tick(i as i64 * 1000), Tick(i as i64 * 1000 + 900)))
            .collect(),
    };
    let mut clock = Clock::new(FrameRate::new(24, 1).unwrap(), Tick(48_000 * 60));
    clock.lines = vec![
        ln("a", &["Go"]),
        ln("b", &["and", "now"]),
        ln("c", &["the", "end"]),
    ];
    clock
}

#[cfg(windows)]
#[test]
fn finding_5_clock_save_waits_for_short_hold() {
    use std::os::windows::fs::OpenOptionsExt;
    use std::thread;
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("clock.json");
    let clock = make_zero_start_clock();
    clock.save(&path).unwrap();

    let hold = fs::OpenOptions::new()
        .read(true)
        .share_mode(1 | 2)
        .open(&path)
        .unwrap();
    let release = thread::spawn(move || {
        thread::sleep(Duration::from_millis(300));
        drop(hold);
    });

    clock
        .save(&path)
        .expect("clock.save must wait through a 300 ms transient hold");
    release.join().unwrap();
}

#[test]
fn finding_13_phrase_longer_than_line_returns_clear_error_not_panic() {
    let mut clock = make_zero_start_clock();
    let err = clock
        .set_bound_strike("hit", "a", "go now", StrikeEdge::Start, None, Tick(0))
        .unwrap_err();
    assert_eq!(err.code, "clock.words");
    assert!(!err.next.is_empty());

    // Also test a retake that replaces a 2-word line with a 1-word line while a 2-word strike is bound.
    clock.lines[1].start = Tick(48_000 * 5);
    clock.lines[2].start = Tick(48_000 * 10);
    clock
        .set_bound_strike("hit.two", "b", "and now", StrikeEdge::Start, None, Tick(0))
        .unwrap();
    let retake_err = clock
        .retake_from_words(
            "b",
            "b_t2",
            vec![WordTiming::new("and", Tick(0), Tick(900))],
            None,
            RetakeOptions::default(),
        )
        .unwrap_err();
    assert_eq!(retake_err.code, "clock.words");
}

#[test]
fn finding_14_imported_clock_with_zero_starts_can_be_ordered_line_by_line() {
    let mut clock = make_zero_start_clock();
    clock.set_line_start("c", Tick(48_000 * 10)).unwrap();
    clock.set_line_start("b", Tick(48_000 * 5)).unwrap();
    clock.set_line_start("a", Tick(48_000 / 2)).unwrap();
    assert!(clock.clashes().is_empty());

    // Introducing a new overlap must still be refused.
    let err = clock.set_line_start("a", Tick(48_000 * 4)).unwrap_err();
    assert_eq!(err.code, "clock.overrun");
}

#[test]
fn finding_14_show_verified_accepts_fresh_words_file_retake() {
    let dir = tempfile::tempdir().unwrap();
    let mut clock = make_zero_start_clock();
    clock.lines.truncate(1);
    clock.lines[0].start = Tick(48_000);
    clock
        .set_bound_strike("hit.go", "a", "go", StrikeEdge::Start, None, Tick(0))
        .unwrap();

    let words_path = dir.path().join("a_t2.json");
    let audio_path = dir.path().join("a_t2.mp3");
    fs::write(&words_path, r#"[["Go", 0, 900]]"#).unwrap();
    fs::write(&audio_path, b"sound-bytes-v1").unwrap();

    clock
        .retake_from_words_file("a", &words_path, RetakeOptions::default())
        .unwrap();
    let rows = clock
        .show_verified(dir.path())
        .expect("show_verified must accept a retake that has just been made");
    assert_eq!(rows.len(), 1);

    // Tampering the audio file afterwards must still be caught.
    fs::write(&audio_path, b"sound-bytes-tampered").unwrap();
    let err = clock.show_verified(dir.path()).unwrap_err();
    assert_eq!(err.code, "clock.changed_file");
}
