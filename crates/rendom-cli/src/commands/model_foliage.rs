//! `rendom model foliage`: bake plant wind maps and multi-level LODs (middle clusters,
//! prefiltered anisotropic voxels, and optional octahedral impostors) into one self-contained `.glb`.

use super::model::ERRORS;
use super::shown;
use super::words::Words;
use crate::table::{Action, Arg, Command, Example};
use rendom_core::{Envelope, Error};
use rendom_mesh::PlantKind;
use rendom_model::{FoliageOptions, build_foliage};
use serde_json::{Value, json};
use std::path::Path;

type Answer = Result<(Value, Vec<String>), Error>;

pub const COMMANDS: &[Command] = &[Command {
    path: &["model", "foliage"],
    topic: "foliage",
    summary: "Build a plant wind map (from bones or centre-lines) and middle/far voxel or impostor LODs in one GLB.",
    usage: "rendom model foliage IN.glb --out OUT.glb [--kind tree|shrub|grass|fern|moss|lichen|hedge] [--wood NAME] [--stiffness F] [--trunk-stiffness F] [--bough-stiffness F] [--twig-stiffness F] [--damping F] [--flutter-hz F] [--tear-speed M_S] [--pale-underside F] [--voxel-grid N] [--middle-ratio F] [--no-middle] [--no-voxels] [--impostor] [--impostor-grid N] [--impostor-tile N] [--rebuild-wind]",
    args: &[
        Arg {
            name: "<input>",
            value: "",
            required: true,
            unit: "path",
            default: "none (required)",
            about: "Near plant GLB (tree, shrub, grass, fern, moss, hanging lichen, or hedge).",
        },
        Arg {
            name: "--out",
            value: "PATH",
            required: true,
            unit: "path",
            default: "none (required)",
            about: "Output self-contained plant GLB with wind map and LODs.",
        },
        Arg {
            name: "--kind",
            value: "KIND",
            required: false,
            unit: "tree|shrub|grass|fern|moss|lichen|hedge",
            default: "tree",
            about: "Plant habit controlling wind hierarchy, hanging role, and character brushing.",
        },
        Arg {
            name: "--wood",
            value: "NAME",
            required: false,
            unit: "label",
            default: "generic",
            about: "Wood or species name stored in foliage metadata (e.g. olive, larch, spruce, birch).",
        },
        Arg {
            name: "--stiffness",
            value: "F",
            required: false,
            unit: "0.05..5.0",
            default: "1.0",
            about: "Species stiffness multiplier (0.2 supple grass/birch, 1.0 olive, 1.3 stiff spruce).",
        },
        Arg {
            name: "--trunk-stiffness",
            value: "F",
            required: false,
            unit: "0.1..5.0",
            default: "1.0",
            about: "Stiffness multiplier for the trunk (level 0).",
        },
        Arg {
            name: "--bough-stiffness",
            value: "F",
            required: false,
            unit: "0.1..5.0",
            default: "1.0",
            about: "Stiffness multiplier for primary boughs (level 1).",
        },
        Arg {
            name: "--twig-stiffness",
            value: "F",
            required: false,
            unit: "0.1..5.0",
            default: "1.0",
            about: "Stiffness multiplier for twigs and outer shoots (level >= 2).",
        },
        Arg {
            name: "--damping",
            value: "F",
            required: false,
            unit: "0.05..1.0",
            default: "0.35",
            about: "Branch oscillation damping ratio.",
        },
        Arg {
            name: "--flutter-hz",
            value: "F",
            required: false,
            unit: "Hz",
            default: "5.5",
            about: "Base leaf or needle flutter frequency.",
        },
        Arg {
            name: "--tear-speed",
            value: "M_S",
            required: false,
            unit: "m/s",
            default: "22.0",
            about: "Storm wind speed above which loose leaves tear off (0 disables tearing).",
        },
        Arg {
            name: "--pale-underside",
            value: "F",
            required: false,
            unit: "0..1",
            default: "0.35",
            about: "Underside brightness lift when gusts twist leaves.",
        },
        Arg {
            name: "--voxel-grid",
            value: "N",
            required: false,
            unit: "cells",
            default: "24",
            about: "Fine prefiltered voxel grid resolution along the longest axis (8..48).",
        },
        Arg {
            name: "--middle-ratio",
            value: "F",
            required: false,
            unit: "0.1..0.85",
            default: "0.30",
            about: "Target triangle/card fraction for area-preserving middle clusters.",
        },
        Arg {
            name: "--no-middle",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Skip generating the middle cluster LOD.",
        },
        Arg {
            name: "--no-voxels",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Skip generating the far prefiltered voxel LOD.",
        },
        Arg {
            name: "--impostor",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Also bake an octahedral impostor atlas for side-by-side comparison against voxels.",
        },
        Arg {
            name: "--impostor-grid",
            value: "N",
            required: false,
            unit: "views",
            default: "8",
            about: "Octahedral impostor grid side (N x N views, 4..12).",
        },
        Arg {
            name: "--impostor-tile",
            value: "N",
            required: false,
            unit: "pixels",
            default: "64",
            about: "Pixel resolution per octahedral impostor tile (32..256).",
        },
        Arg {
            name: "--rebuild-wind",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Recompute the wind map even if the input GLB already carries _RENDOM_WIND attributes.",
        },
    ],
    example: Example {
        command: "rendom model foliage meshes/stone.glb --kind tree --wood olive --voxel-grid 12 --out foliage.glb",
        needs_gpu: false,
        expect: "branch counts, middle/far area ratios, and voxel footprint",
    },
    errors: ERRORS,
    next: "rendom guide wind",
    needs_gpu: false,
    run: Action::Json(run_foliage),
}];

fn run_foliage(rest: &[String]) -> Envelope {
    let command = &COMMANDS[0];
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), exec_foliage(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn exec_foliage(words: &Words) -> Answer {
    let [input] = words.plain.as_slice() else {
        return Err(words.wrong("give one input plant GLB"));
    };
    let out_str = words
        .get("--out")
        .ok_or_else(|| words.wrong("give an output path with --out"))?;
    let out_path = Path::new(out_str);
    if out_path
        .extension()
        .and_then(|s| s.to_str())
        .is_none_or(|s| !s.eq_ignore_ascii_case("glb"))
    {
        return Err(words.wrong("--out needs a .glb path"));
    }

    let mut opts = FoliageOptions::default();
    if let Some(k) = words.get("--kind") {
        opts.kind = PlantKind::from_str_lossy(k);
    }
    if let Some(w) = words.get("--wood") {
        opts.wood = w.to_owned();
        // Species defaults (overridden by any explicit flags below).
        match w.to_ascii_lowercase().as_str() {
            "larch" => { opts.stiffness = 0.95; opts.damping = 0.35; opts.flutter_hz = 5.5; }
            "spruce" => { opts.stiffness = 1.20; opts.damping = 0.42; opts.flutter_hz = 4.5; }
            "pine" | "stone_pine" => { opts.stiffness = 1.15; opts.damping = 0.40; opts.flutter_hz = 4.2; }
            "birch" => { opts.stiffness = 0.55; opts.damping = 0.25; opts.flutter_hz = 6.8; opts.pale_underside = 0.45; }
            "olive" => { opts.stiffness = 0.85; opts.damping = 0.38; opts.flutter_hz = 5.8; opts.pale_underside = 0.55; }
            "fern" => { opts.stiffness = 0.35; opts.damping = 0.30; opts.flutter_hz = 6.0; }
            "grass" => { opts.stiffness = 0.28; opts.damping = 0.25; opts.flutter_hz = 7.5; }
            _ => {}
        }
    }
    if let Some(v) = words.number::<f32>("--stiffness")? {
        opts.stiffness = v;
    }
    if let Some(v) = words.number::<f32>("--trunk-stiffness")? {
        opts.trunk_stiffness = v;
    }
    if let Some(v) = words.number::<f32>("--bough-stiffness")? {
        opts.bough_stiffness = v;
    }
    if let Some(v) = words.number::<f32>("--twig-stiffness")? {
        opts.twig_stiffness = v;
    }
    if let Some(v) = words.number::<f32>("--damping")? {
        opts.damping = v;
    }
    if let Some(v) = words.number::<f32>("--flutter-hz")? {
        opts.flutter_hz = v;
    }
    if let Some(v) = words.number::<f32>("--tear-speed")? {
        opts.tear_speed = v;
    }
    if let Some(v) = words.number::<f32>("--pale-underside")? {
        opts.pale_underside = v;
    }
    if let Some(v) = words.number::<u32>("--voxel-grid")? {
        opts.voxel_grid = v;
    }
    if let Some(v) = words.number::<f32>("--middle-ratio")? {
        opts.middle_ratio = v;
    }
    opts.build_middle = !words.has("--no-middle");
    opts.build_voxels = !words.has("--no-voxels");
    opts.build_impostor = words.has("--impostor");
    if let Some(v) = words.number::<u32>("--impostor-grid")? {
        opts.impostor_grid = v;
    }
    if let Some(v) = words.number::<u32>("--impostor-tile")? {
        opts.impostor_tile = v;
    }
    opts.rebuild_wind = words.has("--rebuild-wind");

    let mesh = rendom_mesh::Mesh::read(Path::new(input))?;
    let (built, report) = build_foliage(&mesh, &opts);
    rendom_model::write(out_path, &built)?;

    let next = vec![
        format!("rendom scene mesh show {:?}", shown(out_path)),
        "rendom guide wind".to_owned(),
    ];
    Ok((
        json!({
            "input": shown(Path::new(input)),
            "output": shown(out_path),
            "report": report,
        }),
        next,
    ))
}
