//! Castle film clock worked example (`docs/AGENT_WORKFLOW.md`, section 8).
//!
//! Imports the twelve real castle draft lines (read-only), binds `tower.hit` and `towers.fall`,
//! runs the longer take of `a08` without and with `--ripple`, saves `clock.json` and writes an SRT
//! subtitle file. Also supports `--show <clock.json>` so a reviewer can hand-edit one word time in
//! `clock.json` and immediately observe the bound strike move.

use rendom_clock::{Clock, RetakeOptions, StrikeEdge};
use rendom_core::{FrameRate, Tick};
use std::collections::BTreeMap;
use std::path::Path;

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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 3 && args[1] == "--show" {
        let clock = Clock::load(Path::new(&args[2]))?;
        for row in clock.show()? {
            println!(
                "{:<12} {:>8} ticks  {:>7.3} s  frame {}",
                row.name, row.tick.0, row.seconds, row.frame
            );
        }
        return Ok(());
    }

    let lines_json = Path::new("C:/Developer/domios-promo/film/hogwarts/sound/r4/lines.json");
    let takes_dir = Path::new("C:/Developer/domios-promo/film/hogwarts/sound/r4/vo/takes");
    let a08_long = Path::new("C:/Developer/art-engine-refs/council/trial/a08_long.json");

    let fps = FrameRate::new(24, 1)?;
    let end = Tick::from_seconds(65.0);
    let starts = castle_starts();

    let mut clock = Clock::import_takes(lines_json, takes_dir, fps, end, Some(&starts))?;
    clock.set_fixed_strike("light.on", Tick::from_seconds(0.8))?;
    clock.set_fixed_strike("light.off", Tick::from_seconds(4.3))?;
    clock.set_bound_strike(
        "tower.hit",
        "a08",
        "tall tower",
        StrikeEdge::Start,
        None,
        Tick::from_seconds(0.2),
    )?;
    clock.set_bound_strike(
        "towers.fall",
        "a08",
        "come down",
        StrikeEdge::Start,
        None,
        Tick(0),
    )?;

    let out_dir = args
        .get(1)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let clock_path = out_dir.join("rendom_castle_clock.json");
    clock.save(&clock_path)?;

    println!("=== Initial strikes (castle draft) ===");
    for row in clock.show_verified(takes_dir)? {
        println!(
            "{:<12} {:>8} ticks  {:>7.3} s  frame {}",
            row.name, row.tick.0, row.seconds, row.frame
        );
    }
    println!("Saved clock.json to {}", clock_path.display());

    println!("\n=== Retake a08 with a08_long.json (no --ripple) ===");
    match clock.retake_from_words_file("a08", a08_long, RetakeOptions { ripple: false }) {
        Ok(_) => return Err("expected clock.overrun without --ripple".into()),
        Err(err) => println!("REFUSED [{}]: {} (next: {})", err.code, err.message, err.next),
    }

    println!("\n=== Retake a08 with a08_long.json (--ripple) ===");
    let report = clock.retake_from_words_file("a08", a08_long, RetakeOptions { ripple: true })?;
    println!(
        "rippled later lines by {} ticks ({:.0} ms)",
        report.rippled_by.0,
        report.rippled_by.0 as f64 / 48.0
    );
    for row in clock.show()? {
        println!(
            "{:<12} {:>8} ticks  {:>7.3} s  frame {}",
            row.name, row.tick.0, row.seconds, row.frame
        );
    }
    let a09 = clock.lines.iter().find(|l| l.id == "a09").unwrap();
    println!(
        "line a09 start: {:.3} s ({} ticks)",
        a09.start.seconds(),
        a09.start.0
    );

    let srt = clock.export_srt();
    let srt_path = out_dir.join("rendom_castle_clock.srt");
    std::fs::write(&srt_path, &srt)?;
    println!(
        "\n=== Wrote SRT ({} bytes, {} cues) to {} ===",
        srt.len(),
        srt.matches(" --> ").count(),
        srt_path.display()
    );
    for line in srt.lines().take(12) {
        println!("{line}");
    }
    Ok(())
}
