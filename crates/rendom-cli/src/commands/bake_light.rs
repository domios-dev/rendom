//! `rendom bake light`: bakes named 3D light zones (`.rlight`) on request, reports freshness,
//! and proposes candidate zones with estimated memory and bake time.

use crate::commands::draw::{film_time, open_gpu};
use crate::commands::probe::{SCENE, TIME};
use crate::commands::words::Words;
use crate::load;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure};
use rendom_jobs::{
    JobEntry, JobKind, JobStage, JobState, now_unix_ms, remove_external_job_file,
    scene_jobs_dir, write_external_job_file,
};
use rendom_layout::nearest_names;
use rendom_render::{
    Quality, Renderer, ZoneState, check_light_zones, propose_light_zones,
};
use serde_json::{Value, json};
use std::path::Path;

type Answer = Result<(Value, Vec<String>), Error>;

pub const COMMANDS: &[Command] = &[Command {
    path: &["bake", "light"],
    topic: "looking",
    summary: "Bake 3D light zones on request, check stale zones, or propose zones with memory and time estimates.",
    usage: "rendom bake light [ZONE] [--dry-run] [--propose] [--force] [--scene FILE] [--time FILE]",
    args: &[
        Arg {
            name: "<zone>",
            value: "",
            required: false,
            unit: "name of a light zone",
            default: "all stale or missing zones",
            about: "Bake only this named zone.",
        },
        Arg {
            name: "--dry-run",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Report zone states (fresh, stale, missing), probe counts, VRAM bytes, and estimated bake seconds without writing.",
        },
        Arg {
            name: "--propose",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Propose candidate light zones for this scene with estimated memory and bake seconds.",
        },
        Arg {
            name: "--force",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Rebake even zones that are already fresh.",
        },
        SCENE,
        TIME,
    ],
    example: Example {
        command: "rendom bake light --dry-run",
        needs_gpu: false,
        expect: "Returns zones with state (fresh/stale/missing), probe counts, VRAM bytes, and estimated bake seconds.",
    },
    errors: &[
        ErrorDoc {
            code: "scene.missing",
            failure: Failure::NotFound,
            when: "There is no such scene file.",
        },
        ErrorDoc {
            code: "light.unknown_zone",
            failure: Failure::NotFound,
            when: "No light zone of the scene has this name; the answer gives the nearest.",
        },
        ErrorDoc {
            code: "light.write",
            failure: Failure::Engine,
            when: "The .rlight cache file could not be written.",
        },
    ],
    next: "Draw with the baked zones: `rendom frame --quality fast --at 0f`.",
    needs_gpu: true,
    run: Action::Json(run),
}];

fn run(rest: &[String]) -> Envelope {
    let command = &COMMANDS[0];
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), answer(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn answer(words: &Words) -> Answer {
    if words.plain.len() > 1 {
        return Err(words.wrong("give one zone name, or none for all"));
    }
    let path = words.scene();
    let strikes = words.strikes()?;
    let loaded = load::scene(&path, || Ok(strikes.clone()))?;
    let scene = &loaded.scene;
    let folder = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));

    if words.has("--propose") {
        let proposed = propose_light_zones(scene);
        return Ok((
            json!({
                "proposed": proposed,
                "existing_zones": scene.light_zones.len(),
            }),
            vec!["Add desired zones to `light_zones` in the scene, then run `rendom bake light`.".into()],
        ));
    }

    let filter = words.plain.first().map(String::as_str);
    if let Some(want) = filter
        && !scene.light_zones.iter().any(|z| z.name.as_str() == want)
    {
        let names: Vec<&str> = scene.light_zones.iter().map(|z| z.name.as_str()).collect();
        let near = nearest_names(want, names.iter().copied(), 3);
        let hint = if near.is_empty() {
            "add a zone to `light_zones` (or run `rendom bake light --propose`)".to_owned()
        } else {
            format!("nearest: {}", near.join(", "))
        };
        return Err(Error::new(
            Failure::NotFound,
            "light.unknown_zone",
            format!("no light zone \"{want}\""),
            hint,
        ));
    }

    let statuses = check_light_zones(scene, folder);
    if words.has("--dry-run") || scene.light_zones.is_empty() {
        let note = if scene.light_zones.is_empty() {
            Some("no light zones authored in this scene; run `rendom bake light --propose` to inspect candidates")
        } else {
            None
        };
        return Ok((
            json!({
                "dry_run": true,
                "zones": statuses,
                "note": note,
            }),
            Vec::new(),
        ));
    }

    let force = words.has("--force");
    let to_bake: Vec<String> = statuses
        .iter()
        .filter(|s| filter.is_none_or(|w| s.name == w))
        .filter(|s| force || s.state != ZoneState::Fresh)
        .map(|s| s.name.clone())
        .collect();

    if to_bake.is_empty() {
        return Ok((
            json!({
                "baked": [],
                "skipped_fresh": statuses.len(),
                "zones": statuses,
            }),
            Vec::new(),
        ));
    }

    let named = words.get("--time").map(Path::new);
    let time = film_time(&path, named, words.usage, scene)?;
    if let Some(error) = Error::all(scene.check_time(&time)) {
        return Err(error);
    }
    let gpu = open_gpu()?;
    let snapshot = crate::load::snapshot(scene, &time, folder, Some(&path))?;
    let film = snapshot.film();
    let quality = Quality::named(Quality::FAST)?.for_frame(scene.frame);
    let mut renderer = Renderer::new(&gpu, film, &quality)?;
    let jobs_dir = scene_jobs_dir(&path);
    let job_id = match filter {
        Some(name) => format!("light:{name}"),
        None => "light:all".to_owned(),
    };
    let job_what = match filter {
        Some(name) => format!("{name} light"),
        None => "light zones".to_owned(),
    };
    let mut entry = JobEntry::new_local(
        &job_id,
        &job_what,
        filter.map(str::to_owned),
        JobKind::MapBake,
        JobStage::Full,
        to_bake.len() as u64,
    );
    entry.scene = Some(path.to_string_lossy().replace('\\', "/"));
    entry.state = JobState::Running;

    let mut final_statuses = statuses;
    for (idx, zone_name) in to_bake.iter().enumerate() {
        entry.done = idx as u64;
        entry.updated_at_ms = now_unix_ms();
        entry.detail = Some(format!("zone {zone_name} ({}/{})", idx + 1, to_bake.len()));
        let _ = write_external_job_file(&jobs_dir, &entry);
        match renderer.bake_light_zones(0, Some(zone_name)) {
            Ok(st) => final_statuses = st,
            Err(err) => {
                entry.state = JobState::Failed {
                    message: err.message.clone(),
                    last_good_kept: true,
                };
                entry.updated_at_ms = now_unix_ms();
                let _ = write_external_job_file(&jobs_dir, &entry);
                return Err(err);
            }
        }
    }
    remove_external_job_file(&jobs_dir, &job_id);
    Ok((
        json!({
            "baked": to_bake,
            "zones": final_statuses,
        }),
        Vec::new(),
    ))
}
