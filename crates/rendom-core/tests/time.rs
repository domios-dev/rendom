//! Contract 3 of the council: ticks, frames and strikes.

use rendom_core::{FilmTime, FrameRate, Strikes, Tick, When};

#[test]
fn frame_1008_is_the_tower_strike() {
    let rate = FrameRate::new(24, 1).unwrap();
    assert_eq!(rate.frame_to_tick(1008), Tick(2_016_000));
    assert_eq!(rate.tick_to_frame(Tick(2_016_000)), 1008);
}

#[test]
fn frames_and_ticks_agree_at_every_rate() {
    for (frames, seconds) in [
        (24, 1),
        (25, 1),
        (30, 1),
        (60, 1),
        (24000, 1001),
        (30000, 1001),
    ] {
        let rate = FrameRate::new(frames, seconds).unwrap();
        for frame in -50..5000 {
            let tick = rate.frame_to_tick(frame);
            // Rounded up: the tick is not before the true moment, and less than one tick after it.
            let late = tick.0 * i64::from(frames) - frame * 48_000 * i64::from(seconds);
            assert!(
                (0..i64::from(frames)).contains(&late),
                "{frames}/{seconds} frame {frame}"
            );
            assert_eq!(rate.tick_to_frame(tick), frame, "{frames}/{seconds}");
            assert_eq!(
                rate.tick_to_frame(Tick(tick.0 + 1)),
                frame + 1,
                "{frames}/{seconds}"
            );
        }
    }
}

#[test]
fn a_frame_rate_of_zero_is_refused() {
    assert_eq!(FrameRate::new(0, 1).unwrap_err().code, "clock.bad_rate");
    assert!(serde_json::from_str::<FrameRate>("[24, 0]").is_err());
}

#[test]
fn a_mistake_in_a_time_file_names_file_and_line() {
    let good = "{\"rate\": [24, 1],\n \"end\": 240000,\n \"strikes\": {\"box.hit\": 48000}}";
    assert_eq!(
        FilmTime::read("time.json", good).unwrap().end,
        Tick(240_000)
    );
    let marked = format!("\u{feff}{good}");
    assert!(FilmTime::read("time.json", &marked).is_ok());
    for (from, to, code, line) in [
        ("240000", "\"long\"", "clock.invalid_value", 2),
        ("\"end\"", "\"ende\"", "clock.invalid_value", 2),
        ("box.hit", "Box", "clock.invalid_value", 3),
        ("240000,", "240000", "clock.invalid_json", 3),
    ] {
        let error = FilmTime::read("time.json", &good.replace(from, to)).unwrap_err();
        let place = error.place.clone().unwrap();
        assert_eq!(
            (error.code.as_str(), place.file.as_str(), place.line),
            (code, "time.json", line),
            "{error}"
        );
        assert!(!error.next.is_empty());
    }
}

#[test]
fn a_time_is_written_as_strike_and_seconds() {
    let time: FilmTime = serde_json::from_str(
        r#"{"rate": [24, 1], "end": 3120000, "strikes": {"tower.hit": 2016000}}"#,
    )
    .unwrap();
    let resolve = |text: &str| {
        let when: When = serde_json::from_str(text).unwrap();
        assert_eq!(
            serde_json::from_str::<When>(&serde_json::to_string(&when).unwrap()).unwrap(),
            when
        );
        when.resolve(&time.strikes)
    };
    assert_eq!(resolve("\"tower.hit\"").unwrap(), Tick(2_016_000));
    assert_eq!(resolve("\"tower.hit+0.2\"").unwrap(), Tick(2_025_600));
    assert_eq!(resolve("\"tower.hit-1\"").unwrap(), Tick(1_968_000));
    assert_eq!(resolve("0.8").unwrap(), Tick(38_400));
    let error = resolve("\"tower.fall\"").unwrap_err();
    assert_eq!(error.code, "clock.unknown_strike");
    assert!(error.message.contains("tower.hit"));
    // The card counts in 32 bits: the last tick is good, the one after it is refused.
    let last = |plus| When {
        strike: Some(rendom_core::Name::new("tower.hit").unwrap()),
        plus: Tick(i64::from(i32::MAX) - 2_016_000 + plus),
    };
    assert_eq!(last(0).resolve(&time.strikes), Ok(Tick(2_147_483_647)));
    assert_eq!(
        last(1).resolve(&time.strikes).unwrap_err().code,
        "clock.outside"
    );
    for far in ["1e300", "-1e300", "50000", "\"tower.hit+1e300\""] {
        let error = resolve(far).unwrap_err();
        assert_eq!(error.code, "clock.outside", "{far}");
    }
    for wrong in ["\"tower.hit+\"", "\"Tower\"", "\"\"", "\"tower.hit+inf\""] {
        assert!(serde_json::from_str::<When>(wrong).is_err(), "{wrong}");
    }
    assert!(Strikes::default().0.is_empty());
}
