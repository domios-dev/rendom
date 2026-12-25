//! Example from `docs/AGENT_WORKFLOW.md` sections 3 to 7.
//!
//! Solves the opening shot of the castle film, prints the solved camera and `scene show` summary,
//! then deliberately moves the person to screen x = 108 and lifts the castle by 1 m to show both
//! are caught with actionable next steps.

use rendom_core::{FilmTime, FrameRate, Name, Strikes, Tick, When};
use rendom_layout::{LayoutScene, check_layout, probe_at, solve, summarize};
use std::collections::BTreeMap;

fn extract_doc_scene() -> String {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/AGENT_WORKFLOW.md");
    let doc = std::fs::read_to_string(path).expect("read docs/AGENT_WORKFLOW.md");
    let after = doc
        .split("<!-- trial:scene -->")
        .nth(1)
        .expect("trial:scene marker");
    let json = after
        .split("```json")
        .nth(1)
        .expect("json block start")
        .split("```")
        .next()
        .expect("json block end");
    json.trim().to_owned()
}

fn castle_time() -> FilmTime {
    let mut strikes = BTreeMap::new();
    strikes.insert(Name::new("light.on").unwrap(), Tick(38_400)); // 0.8 s
    strikes.insert(Name::new("light.off").unwrap(), Tick(206_400)); // 4.3 s
    FilmTime {
        rate: FrameRate::new(24, 1).unwrap(),
        end: Tick(3_120_000),
        strikes: Strikes(strikes),
    }
}

fn main() {
    let text = extract_doc_scene();
    let time = castle_time();
    let layout = LayoutScene::read("docs/AGENT_WORKFLOW.md", &text).expect("parse section 3 scene");
    let solved = solve(&layout, &time.strikes).expect("solve section 3 scene");

    let shot_name = Name::new("model_shot").unwrap();
    let cam = &solved.camera_reports[&shot_name][0];
    println!(
        "camera solve: pos={:?} target={:?} vfov={:.1}",
        cam.pos.map(|v| (v * 100.0).round() / 100.0),
        cam.target.map(|v| (v * 100.0).round() / 100.0),
        cam.vfov
    );
    for w in &cam.wishes {
        println!(
            "  wish {}: asked={:.1} got={:.2} missing={:+.3}",
            w.what, w.asked, w.got, w.missing
        );
    }

    let check = check_layout(&solved, &time.strikes);
    println!(
        "scene check: {} errors, {} warnings",
        check.errors.len(),
        check.warnings.len()
    );

    let summary = summarize(&solved, &time.strikes, None, None).expect("summarize");
    println!("scene show ({} objects):", summary.objects.len());
    for obj in &summary.objects {
        println!(
            "  {:12} at={:?} size={:?} real={:?} screen={:?}",
            obj.name,
            obj.at.map(|v| (v * 100.0).round() / 100.0),
            obj.size.map(|v| (v * 100.0).round() / 100.0),
            obj.real.map(|v| (v * 10.0).round() / 10.0),
            obj.screen
        );
    }

    // Deliberate faults from the test plan:
    // 1) Move the person to screen x = 108 and 2) lift the castle by 1 m.
    let mut damaged = layout.clone();
    for o in &mut damaged.objects {
        if o.name.as_str() == "person"
            && let Some(ref mut s) = o.screen
        {
            s.x = 108.0;
        }
        if matches!(
            o.name.as_str(),
            "west_tower" | "hall" | "main_tower" | "gate"
        ) {
            o.lift = Some(1.0);
        }
    }
    let solved_damaged = solve(&damaged, &time.strikes).expect("solve damaged scene");
    let probe = probe_at(
        &solved_damaged,
        &time.strikes,
        &When::parse("light.on").unwrap(),
        Some("light.on"),
        Some(time.rate),
        &["person"],
    )
    .expect("probe damaged scene");
    let person_probe = &probe[&Name::new("person").unwrap()];
    println!(
        "\ndamaged person probe: in_frame={:?} inside_share={:.2} screen={:?} next={:?}",
        person_probe.in_frame, person_probe.inside_share, person_probe.screen, person_probe.next
    );

    let damaged_check = check_layout(&solved_damaged, &time.strikes);
    println!(
        "damaged scene check ({} errors):",
        damaged_check.errors.len()
    );
    for err in &damaged_check.errors {
        println!("  [{}] {} -> next: {}", err.code, err.message, err.next);
    }
}
