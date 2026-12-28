//! `rendom model body SPEC.body.json`: build a closed, star-free, rigged living form
//! (near + optional far LOD, diagnostic silhouette/clay/wire+bend sheets) from one skeleton file.

use super::shown;
use super::words::Words;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure};
use rendom_model::{
    BodyOptions, build_body, read_any, read_body_spec, render_clay_sheet, render_silhouettes_sheet,
    render_wire_bend_sheet, rig_external_mesh, write_skinned_glb,
};
use serde_json::{Value, json};
use std::path::Path;

type Answer = Result<(Value, Vec<String>), Error>;

const ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "model.body",
        failure: Failure::Refused,
        when: "The body specification is invalid or could not be read.",
    },
    ErrorDoc {
        code: "model.write",
        failure: Failure::Engine,
        when: "An output GLB or diagnostic PNG could not be written.",
    },
    ErrorDoc {
        code: "model.png",
        failure: Failure::Engine,
        when: "A diagnostic sheet could not be encoded.",
    },
];

pub const COMMANDS: &[Command] = &[Command {
    path: &["model", "body"],
    topic: "meshes",
    summary: "Build one closed, rigged living skin from a skeleton-and-volumes JSON file.",
    usage: "rendom model body SPEC.body.json --out OUT.glb [--mesh IN.glb] [--with-eyes] [--far FAR.glb] [--triangles N] [--far-triangles N] [--cell M] [--passes N] [--atlas-size N] [--clay-only] [--no-fur-tufts] [--silhouettes PNG] [--clay PNG] [--wire-bends PNG]",
    args: &[
        Arg {
            name: "<spec>",
            value: "",
            required: true,
            unit: "path",
            default: "none (required)",
            about: "Skeleton-and-volumes body specification (*.body.json).",
        },
        Arg {
            name: "--mesh",
            value: "PATH",
            required: false,
            unit: "path",
            default: "none",
            about: "Optional existing GLB mesh to bind onto this skeleton with anatomical weights instead of generating skin.",
        },
        Arg {
            name: "--with-eyes",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "When used with --mesh, also append the spec's glossy slit-pupil eyeballs and eyelid rings.",
        },
        Arg {
            name: "--out",
            value: "PATH",
            required: true,
            unit: "path",
            default: "none (required)",
            about: "Output rigged GLB path (near budget).",
        },
        Arg {
            name: "--far",
            value: "PATH",
            required: false,
            unit: "path",
            default: "none",
            about: "Optional output path for the rigged far LOD GLB.",
        },
        Arg {
            name: "--triangles",
            value: "N",
            required: false,
            unit: "triangles",
            default: "12000",
            about: "Target triangle budget for the near body skin (0 skips remeshing).",
        },
        Arg {
            name: "--far-triangles",
            value: "N",
            required: false,
            unit: "triangles",
            default: "2000",
            about: "Target triangle budget for --far.",
        },
        Arg {
            name: "--cell",
            value: "M",
            required: false,
            unit: "metres",
            default: "from spec (0.0045)",
            about: "Override dual-contouring cell size in metres.",
        },
        Arg {
            name: "--passes",
            value: "N",
            required: false,
            unit: "iterations",
            default: "6",
            about: "Number of adaptive retopology passes.",
        },
        Arg {
            name: "--atlas-size",
            value: "N",
            required: false,
            unit: "pixels",
            default: "1024",
            about: "Square atlas size for procedural coat & fur normal maps.",
        },
        Arg {
            name: "--clay-only",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Skip retopology, UV coat, fur tufts, and whiskers for rapid silhouette/clay sculpting.",
        },
        Arg {
            name: "--no-fur-tufts",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Disable fur-only silhouette volumes.",
        },
        Arg {
            name: "--silhouettes",
            value: "PNG",
            required: false,
            unit: "path",
            default: "none",
            about: "Write a 6-view pure-black silhouette sheet.",
        },
        Arg {
            name: "--clay",
            value: "PNG",
            required: false,
            unit: "path",
            default: "none",
            about: "Write a 6-view warm studio clay sheet.",
        },
        Arg {
            name: "--wire-bends",
            value: "PNG",
            required: false,
            unit: "path",
            default: "none",
            about: "Write a wireframe + live skinned bend-test sheet.",
        },
    ],
    example: Example {
        command: "rendom model body cat.body.json --out cat.glb --far cat-far.glb --silhouettes silhouettes.png --clay clay.png",
        needs_gpu: false,
        expect: "triangle counts, star counts, weight normalization error, clip list, and build seconds",
    },
    errors: ERRORS,
    next: "rendom model check cat.glb",
    needs_gpu: false,
    run: Action::Json(run_body),
}];

fn run_body(rest: &[String]) -> Envelope {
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
    let [spec_path] = words.exactly("one *.body.json spec file")?;
    let out_path = Path::new(
        words
            .get("--out")
            .ok_or_else(|| words.wrong("give an output path with --out OUT.glb"))?,
    );
    let far_path = words.get("--far").map(Path::new);
    let clay_only = words.has("--clay-only");
    let cell_m = words.number::<f32>("--cell")?;
    let passes = words.number::<u32>("--passes")?.unwrap_or(6);
    let atlas_size = words.number::<u32>("--atlas-size")?.unwrap_or(1024);
    let near_tris = words.number::<usize>("--triangles")?;
    let far_tris = words.number::<usize>("--far-triangles")?.unwrap_or(2000);

    let spec = read_body_spec(Path::new(spec_path))?;
    if let Some(ext_mesh_path) = words.get("--mesh") {
        let external = read_any(Path::new(ext_mesh_path))?;
        let (rigged, report) = rig_external_mesh(&spec, &external, words.has("--with-eyes"), !clay_only)?;
        write_skinned_glb(out_path, &rigged)?;
        let silhouettes_out = words.get("--silhouettes").map(Path::new);
        if let Some(p) = silhouettes_out {
            render_silhouettes_sheet(&rigged, p)?;
        }
        let clay_out = words.get("--clay").map(Path::new);
        if let Some(p) = clay_out {
            render_clay_sheet(&rigged, p)?;
        }
        let wire_out = words.get("--wire-bends").map(Path::new);
        if let Some(p) = wire_out {
            render_wire_bend_sheet(&rigged, p)?;
        }
        let bytes = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
        let data = json!({
            "file": shown(out_path),
            "source_mesh": ext_mesh_path,
            "bytes": bytes,
            "silhouettes": silhouettes_out.map(shown),
            "clay_sheet": clay_out.map(shown),
            "wire_bends": wire_out.map(shown),
            "report": report,
        });
        return Ok((data, vec![format!("rendom model check {:?}", shown(out_path))]));
    }
    let target_triangles = if clay_only {
        near_tris.filter(|&n| n > 0)
    } else {
        match near_tris {
            Some(0) => None,
            Some(n) => Some(n),
            None => Some(12_000),
        }
    };
    let options = BodyOptions {
        cell_m,
        target_triangles,
        far_triangles: far_path.map(|_| far_tris),
        remesh_passes: passes,
        enable_fur_tufts: !clay_only && !words.has("--no-fur-tufts"),
        include_parts: !clay_only,
        include_coat: !clay_only,
        include_motions: !clay_only,
        atlas_size,
    };

    let built = build_body(&spec, &options)?;
    write_skinned_glb(out_path, &built.near)?;
    if let (Some(fp), Some(fm)) = (far_path, &built.far) {
        write_skinned_glb(fp, fm)?;
    }

    let silhouettes_out = words.get("--silhouettes").map(Path::new);
    if let Some(p) = silhouettes_out {
        render_silhouettes_sheet(&built.near, p)?;
    }
    let clay_out = words.get("--clay").map(Path::new);
    if let Some(p) = clay_out {
        render_clay_sheet(&built.near, p)?;
    }
    let wire_out = words.get("--wire-bends").map(Path::new);
    if let Some(p) = wire_out {
        render_wire_bend_sheet(&built.near, p)?;
    }

    let bytes = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    let data = json!({
        "file": shown(out_path),
        "bytes": bytes,
        "far": far_path.map(shown),
        "silhouettes": silhouettes_out.map(shown),
        "clay_sheet": clay_out.map(shown),
        "wire_bends": wire_out.map(shown),
        "report": built.report,
    });
    Ok((data, vec![format!("rendom model check {:?}", shown(out_path))]))
}
