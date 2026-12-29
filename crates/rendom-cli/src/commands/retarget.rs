//! Map chains between rigs and bake clips from skeleton animation or joint observations.

use crate::commands::shown;
use crate::commands::words::{Words, tidy};
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Digest, Envelope, Error, Failure};
use rendom_mesh::{Bytes, Mesh, RetargetMap, RetargetSession, audit_clip_motion, bake_clip_to_glb};
use serde_json::{Value, json};
use std::path::Path;
use std::time::Instant;

type Answer = Result<(Value, Vec<String>), Error>;

const CLI: ErrorDoc = ErrorDoc {
    code: "cli.usage",
    failure: Failure::Usage,
    when: "A word is missing, unknown or given twice.",
};

const NO_FILE: ErrorDoc = ErrorDoc {
    code: "cli.no_file",
    failure: Failure::NotFound,
    when: "An input file cannot be read.",
};

const MESH_FILE: ErrorDoc = ErrorDoc {
    code: "mesh.file",
    failure: Failure::Refused,
    when: "A .glb or .gltf file is missing, damaged or unsupported.",
};

const NO_SKELETON: ErrorDoc = ErrorDoc {
    code: "retarget.no_skeleton",
    failure: Failure::Refused,
    when: "Source or target mesh has no skeleton.",
};

const UNKNOWN_BONE: ErrorDoc = ErrorDoc {
    code: "retarget.unknown_bone",
    failure: Failure::NotFound,
    when: "Named bone missing from skeleton.",
};

const UNKNOWN_CLIP: ErrorDoc = ErrorDoc {
    code: "retarget.unknown_clip",
    failure: Failure::NotFound,
    when: "Clip missing from source skeleton.",
};

const INVALID: ErrorDoc = ErrorDoc {
    code: "retarget.invalid",
    failure: Failure::Refused,
    when: "Retarget map, override or .glb is invalid.",
};

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["retarget", "map"],
        topic: "meshes",
        summary: "Map bone chains between two rigs.",
        usage: "rendom retarget map SRC.glb TGT.glb --out MAP.json [--override FILE]",
        args: &[
            Arg {
                name: "<src>",
                value: "",
                required: true,
                unit: "path to source .glb/.gltf",
                default: "none (required)",
                about: "Source rigged mesh holding the animation clips.",
            },
            Arg {
                name: "<tgt>",
                value: "",
                required: true,
                unit: "path to target .glb/.gltf",
                default: "none (required)",
                about: "Target rigged mesh receiving the animation.",
            },
            Arg {
                name: "--out",
                value: "FILE",
                required: true,
                unit: "path to map JSON",
                default: "none (required)",
                about: "Where to write the retarget map JSON.",
            },
            Arg {
                name: "--override",
                value: "FILE",
                required: false,
                unit: "path to override JSON",
                default: "none",
                about: "Optional JSON forcing or renaming chains and IK settings.",
            },
        ],
        example: Example {
            command: "rendom retarget map meshes/src.glb meshes/tgt.glb --out maps/src_to_tgt.json",
            needs_gpu: false,
            expect: "data.chains, data.unmapped_source, data.unmapped_target, data.hip_height_ratio.",
        },
        errors: &[CLI, NO_FILE, MESH_FILE, NO_SKELETON, UNKNOWN_CLIP, UNKNOWN_BONE, INVALID],
        next: "Bake a clip with `rendom retarget clip SRC.glb CLIP --to TGT.glb --map MAP.json --out OUT.glb`.",
        needs_gpu: false,
        run: Action::Json(|rest| run(0, rest, map_cmd)),
    },
    Command {
        path: &["retarget", "clip"],
        topic: "meshes",
        summary: "Bake a retargeted clip onto a .glb.",
        usage: "rendom retarget clip SRC.glb CLIP --to TGT.glb --out OUT.glb [--map MAP.json] [--fps N] [--name NAME] [--relax-hands]",
        args: &[
            Arg {
                name: "<src>",
                value: "",
                required: true,
                unit: "path to source .glb/.gltf",
                default: "none (required)",
                about: "Source rigged mesh containing CLIP.",
            },
            Arg {
                name: "<clip>",
                value: "",
                required: true,
                unit: "clip name",
                default: "none (required)",
                about: "Animation clip name in SRC.glb.",
            },
            Arg {
                name: "--to",
                value: "FILE",
                required: true,
                unit: "path to target .glb",
                default: "none (required)",
                about: "Target rigged .glb whose mesh, skin and other clips are kept bit-identical.",
            },
            Arg {
                name: "--out",
                value: "FILE",
                required: true,
                unit: "path to output .glb",
                default: "none (required)",
                about: "Where to write the baked .glb.",
            },
            Arg {
                name: "--map",
                value: "FILE",
                required: false,
                unit: "path to map JSON",
                default: "auto-mapped from bone names",
                about: "Retarget map from `rendom retarget map`.",
            },
            Arg {
                name: "--fps",
                value: "N",
                required: false,
                unit: "frames per second",
                default: "24",
                about: "Bake sample rate in frames per second.",
            },
            Arg {
                name: "--name",
                value: "NAME",
                required: false,
                unit: "clip name",
                default: "same as CLIP",
                about: "Optional name for the baked clip inside OUT.glb.",
            },
            Arg {
                name: "--relax-hands",
                value: "",
                required: false,
                unit: "switch",
                default: "off",
                about: "Gently curl unmapped target fingers into a half-closed resting hand.",
            },
        ],
        example: Example {
            command: "rendom retarget clip meshes/src.glb walk --to meshes/tgt.glb --out meshes/tgt_walk.glb --fps 24",
            needs_gpu: false,
            expect: "data.out, data.digest, data.frames, data.bake_ms, data.metrics.",
        },
        errors: &[
            CLI,
            NO_FILE,
            MESH_FILE,
            NO_SKELETON,
            UNKNOWN_CLIP,
            UNKNOWN_BONE,
            INVALID,
        ],
        next: "Add the baked mesh with `rendom scene mesh add` or play live with `rendom scene retarget set`.",
        needs_gpu: false,
        run: Action::Json(|rest| run(1, rest, clip_cmd)),
    },
    Command {
        path: &["retarget", "joints"],
        topic: "joints",
        summary: "Fit a rig to named joint positions and bake a .glb clip.",
        usage: "rendom retarget joints TABLE --to TARGET.glb --out OUT.glb [--map FILE] [--pose CLIP] [--mirror] [--arm-out M] [--person N] [--fps N] [--lock-feet] [--ground SCENE.json] [--ground-object NAMES] [--ground-align] [--name NAME]",
        args: &[
            Arg { name: "<table>", value: "", required: true, unit: "path to JSON", default: "none", about: "Joint table JSON or scene JSON with recorded cr* joint tracks." },
            Arg { name: "--to", value: "FILE", required: true, unit: "path to GLB", default: "none", about: "Target rigged GLB." },
            Arg { name: "--out", value: "FILE", required: true, unit: "path to GLB", default: "none", about: "Output GLB with the new clip." },
            Arg { name: "--map", value: "FILE", required: false, unit: "path to JSON", default: "match names", about: "Map observation names to different target bone names or to local markers." },
            Arg { name: "--pose", value: "CLIP", required: false, unit: "clip name", default: "rest", about: "Keep unmapped bones (such as closed hands) from this clip on TARGET.glb." },
            Arg { name: "--mirror", value: "", required: false, unit: "switch", default: "off", about: "Mirror X and swap left/right when reading recorded scene tracks." },
            Arg { name: "--arm-out", value: "M", required: false, unit: "metres", default: "0", about: "Shift the right forearm and hand outward in +X so a held prop clears the coat." },
            Arg { name: "--person", value: "N", required: false, unit: "zero-based index", default: "0", about: "Person in the table." },
            Arg { name: "--fps", value: "N", required: false, unit: "samples per second", default: "source times", about: "Add interpolated keys at this rate while retaining source keys." },
            Arg { name: "--lock-feet", value: "", required: false, unit: "switch", default: "off", about: "Pin detected support to ground heights and turn weight-bearing ground slides into lifted steps." },
            Arg { name: "--ground", value: "SCENE.json", required: false, unit: "path to scene JSON", default: "table ground", about: "Sample real tread and floor heights from the scene so soles never dip below a surface." },
            Arg { name: "--ground-object", value: "NAMES", required: false, unit: "comma-separated object names", default: "all solid, piece and plane objects", about: "Restrict --ground height queries to specific scene objects (e.g. st_st)." },
            Arg { name: "--ground-align", value: "", required: false, unit: "switch", default: "off", about: "Rotate tilted ground pieces into their own Z-up gravity frame to match gravity-space joint tables." },
            Arg { name: "--name", value: "NAME", required: false, unit: "clip name", default: "joints", about: "Name for the new clip. Choose a name unused in the target." },
        ],
        example: Example {
            command: "rendom retarget joints motion.json --to actor.glb --out actor_motion.glb",
            needs_gpu: false,
            expect: "data.out, data.digest, data.clip, data.metrics.",
        },
        errors: &[CLI, NO_FILE, MESH_FILE, NO_SKELETON, UNKNOWN_BONE, INVALID],
        next: "Add the resulting rig with `rendom scene mesh add`.",
        needs_gpu: false,
        run: Action::Json(|rest| run(2, rest, joints_cmd)),
    },
    Command {
        path: &["retarget", "check"],
        topic: "meshes",
        summary: "Check a baked clip for floating, sliding, knees and joint range.",
        usage: "rendom retarget check FILE.glb CLIP [--fps N]",
        args: &[
            Arg { name: "<file>", value: "", required: true, unit: "path to .glb/.gltf", default: "none", about: "Rigged mesh containing CLIP." },
            Arg { name: "<clip>", value: "", required: true, unit: "clip name", default: "none", about: "Animation clip to audit." },
            Arg { name: "--fps", value: "N", required: false, unit: "frames per second", default: "24", about: "Audit sample rate." },
        ],
        example: Example {
            command: "rendom retarget check meshes/actor_walk.glb walk",
            needs_gpu: false,
            expect: "data.accepted, data.verdict (sole gap mm, penetration mm, slide mm, knee angles, issues and cures).",
        },
        errors: &[CLI, NO_FILE, MESH_FILE, NO_SKELETON, UNKNOWN_CLIP],
        next: "Fix any refused issue listed in data.verdict.issues before rendering.",
        needs_gpu: false,
        run: Action::Json(|rest| run(3, rest, check_cmd)),
    },
];

fn run(index: usize, rest: &[String], work: fn(&Words) -> Answer) -> Envelope {
    let command = &COMMANDS[index];
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), work(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn read_skeleton(path: &Path, label: &str) -> Result<(Bytes, rendom_mesh::Skeleton, Vec<[u32; 3]>), Error> {
    let bytes = Bytes::read(path)?;
    let mesh = Mesh::of(&bytes)?;
    let skel = mesh.skeleton.ok_or_else(|| {
        Error::new(
            Failure::Refused,
            "retarget.no_skeleton",
            format!("{label} mesh \"{}\" has no skeleton", shown(path)),
            "use a rigged .glb/.gltf mesh with a skin",
        )
    })?;
    Ok((bytes, skel, mesh.triangles))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| {
            Error::new(
                Failure::Engine,
                "cli.no_file",
                format!("cannot create directory {}: {e}", shown(parent)),
                "check write permissions for --out",
            )
        })?;
    }
    let tmp = path.with_extension(format!(
        "{}.tmp.{}",
        path.extension().and_then(|e| e.to_str()).unwrap_or("out"),
        std::process::id()
    ));
    std::fs::write(&tmp, bytes).map_err(|e| {
        Error::new(
            Failure::Engine,
            "cli.no_file",
            format!("cannot write {}: {e}", shown(path)),
            "check disk space and write permissions",
        )
    })?;
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(Error::new(
            Failure::Engine,
            "cli.no_file",
            format!("cannot replace {}: {e}", shown(path)),
            "close any process holding the output file open",
        ));
    }
    Ok(())
}

fn map_cmd(words: &Words) -> Answer {
    let [src_str, tgt_str] = words.exactly("SRC.glb TGT.glb")?;
    let out_str = words
        .get("--out")
        .ok_or_else(|| words.wrong("missing required --out MAP.json"))?;

    let src_path = Path::new(src_str);
    let tgt_path = Path::new(tgt_str);
    let out_path = Path::new(out_str);

    let (_, src_skel, _) = read_skeleton(src_path, "source")?;
    let (_, tgt_skel, _) = read_skeleton(tgt_path, "target")?;

    let override_cfg = match words.get("--override") {
        Some(ov_str) => {
            let text = crate::commands::read_text(Path::new(ov_str), words.usage)?;
            Some(RetargetMap::parse_override(&text)?)
        }
        None => None,
    };

    let map = RetargetMap::build(&src_skel, &tgt_skel, override_cfg.as_ref())?;
    let mut text = serde_json::to_string_pretty(&map).expect("RetargetMap serializes");
    text.push('\n');
    write_atomic(out_path, text.as_bytes())?;

    let data = json!({
        "out": shown(out_path),
        "source": shown(src_path),
        "target": shown(tgt_path),
        "source_bones": src_skel.bone_names().len(),
        "target_bones": tgt_skel.bone_names().len(),
        "source_canonical": map.source_canonical,
        "target_canonical": map.target_canonical,
        "source_hip_height": map.source_hip_height,
        "target_hip_height": map.target_hip_height,
        "hip_height_ratio": map.hip_height_ratio,
        "facing_yaw_deg": map.facing_yaw_deg,
        "chains": map.chains,
        "unmapped_source": map.unmapped_source,
        "unmapped_target": map.unmapped_target,
        "ik": map.ik,
    });
    let next = vec![format!(
        "rendom retarget clip {} CLIP --to {} --map {} --out OUT.glb",
        shown(src_path),
        shown(tgt_path),
        shown(out_path)
    )];
    Ok((tidy(data), next))
}

fn clip_cmd(words: &Words) -> Answer {
    let [src_str, clip_name] = words.exactly("SRC.glb CLIP")?;
    let to_str = words
        .get("--to")
        .ok_or_else(|| words.wrong("missing required --to TGT.glb"))?;
    let out_str = words
        .get("--out")
        .ok_or_else(|| words.wrong("missing required --out OUT.glb"))?;
    let fps = words.number::<f32>("--fps")?.unwrap_or(24.0);
    if !fps.is_finite() || fps <= 0.0 || fps > 480.0 {
        return Err(words.wrong(format!("--fps {fps}: expected a number in (0, 480]")));
    }
    let out_clip_name = words.get("--name");

    let src_path = Path::new(src_str);
    let tgt_path = Path::new(to_str);
    let out_path = Path::new(out_str);

    let start = Instant::now();
    let (_, src_skel, _) = read_skeleton(src_path, "source")?;
    let (tgt_bytes, tgt_skel, triangles) = read_skeleton(tgt_path, "target")?;

    let mut map = match words.get("--map") {
        Some(map_str) => {
            let text = crate::commands::read_text(Path::new(map_str), words.usage)?;
            RetargetMap::from_json(&text)?
        }
        None => RetargetMap::build(&src_skel, &tgt_skel, None)?,
    };
    if words.has("--relax-hands") {
        map.ik.relax_hands = true;
    }

    let clip_idx = src_skel.clip_index(clip_name).ok_or_else(|| {
        let available: Vec<&str> = src_skel.clips.iter().map(|c| c.name.as_str()).collect();
        Error::new(
            Failure::NotFound,
            "retarget.unknown_clip",
            format!(
                "source \"{}\" has no clip \"{clip_name}\"; available: {}",
                shown(src_path),
                if available.is_empty() {
                    "(none)".to_owned()
                } else {
                    available.join(", ")
                }
            ),
            "pick one of the available clips listed above",
        )
    })?;

    let session = RetargetSession::with_target_triangles(src_skel, tgt_skel, &map, clip_idx, &triangles)?;
    let out_glb = bake_clip_to_glb(&session, &tgt_bytes.file, fps, out_clip_name)?;
    let bake_ms = start.elapsed().as_secs_f64() * 1e3;
    let metrics = session.measure(&map, fps);
    let verdict = session.judge(&metrics, fps);
    let digest = Digest::of(&out_glb);
    write_atomic(out_path, &out_glb)?;

    let data = json!({
        "out": shown(out_path),
        "digest": digest,
        "source": shown(src_path),
        "target": shown(tgt_path),
        "clip": out_clip_name.unwrap_or_else(|| session.clip_name()),
        "source_clip": session.clip_name(),
        "duration": session.duration(),
        "fps": fps,
        "frames": metrics.frames,
        "bake_ms": (bake_ms * 100.0).round() / 100.0,
        "accepted": verdict.accepted,
        "verdict": verdict,
        "metrics": metrics,
        "unmapped_source": map.unmapped_source,
        "unmapped_target": map.unmapped_target,
    });
    let mut next: Vec<String> = verdict.issues.iter().map(|i| i.cure.clone()).collect();
    if next.is_empty() {
        next.push(format!(
            "rendom scene mesh add actor {} on=ground --by NAME",
            shown(out_path)
        ));
    }
    Ok((tidy(data), next))
}

fn q_inv_d(q: [f64; 4]) -> [f64; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

fn q_mul_d(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

fn q_rot_d(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let tx = 2.0 * (q[1] * v[2] - q[2] * v[1]);
    let ty = 2.0 * (q[2] * v[0] - q[0] * v[2]);
    let tz = 2.0 * (q[0] * v[1] - q[1] * v[0]);
    [
        v[0] + q[3] * tx + (q[1] * tz - q[2] * ty),
        v[1] + q[3] * ty + (q[2] * tx - q[0] * tz),
        v[2] + q[3] * tz + (q[0] * ty - q[1] * tx),
    ]
}

fn load_ground_surface(
    scene_path: &Path,
    objects_filter: Option<&str>,
    align: bool,
    usage: &str,
) -> Result<rendom_mesh::retarget::joints::GroundSurface, Error> {
    use rendom_mesh::retarget::joints::{GroundBox, GroundSurface};
    use rendom_scene::{Build, Scene};

    let text = crate::commands::read_text(scene_path, usage)?;
    let folder = scene_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let label = shown(scene_path);
    let scene = Scene::load_bytes(&label, &text, |rel| {
        std::fs::read(folder.join(rel)).map_err(|e| e.to_string())
    })?;
    let wanted: Option<Vec<&str>> = objects_filter.map(|s| {
        s.split(',')
            .map(str::trim)
            .filter(|n| !n.is_empty())
            .collect()
    });
    if let Some(names) = &wanted {
        for &name in names {
            if scene.object(name).is_none() {
                return Err(Error::new(
                    Failure::NotFound,
                    "retarget.invalid",
                    format!("ground object \"{name}\" not found in \"{label}\""),
                    "check object names with `rendom scene show`",
                ));
            }
        }
    }
    let mut raw: Vec<([f64; 3], [f64; 4], [f64; 3])> = Vec::new();
    for object in &scene.objects {
        if let Some(names) = &wanted
            && !names.contains(&object.name.as_str())
        {
            continue;
        }
        match &object.build {
            Build::Plane { .. } => {
                let top = f64::from(object.at[2]) + 0.5 * f64::from(object.size[2]);
                raw.push((
                    [f64::from(object.at[0]), f64::from(object.at[1]), top - 0.5],
                    [0.0, 0.0, 0.0, 1.0],
                    [
                        f64::from(object.size[0]).max(1e5) * 0.5,
                        f64::from(object.size[1]).max(1e5) * 0.5,
                        0.5,
                    ],
                ));
            }
            Build::Pieces { .. } | Build::Solid { .. } => {
                if let Some((table, _)) = object.pieces() {
                    for piece in table.pieces(object.id())? {
                        raw.push((
                            piece.rest_place.map(f64::from),
                            piece.rest_turn.map(f64::from),
                            piece.full_size.map(|v| 0.5 * f64::from(v).abs()),
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    let align_inv = if align {
        raw.first().map(|(_, q, _)| q_inv_d(*q))
    } else {
        None
    };
    let boxes = raw
        .into_iter()
        .map(|(center, turn, half)| {
            if let Some(inv) = align_inv {
                let c = q_rot_d(inv, center);
                let rel_turn = q_mul_d(inv, turn);
                GroundBox {
                    center: c,
                    inv_turn: q_inv_d(rel_turn),
                    half,
                }
            } else {
                GroundBox {
                    center,
                    inv_turn: q_inv_d(turn),
                    half,
                }
            }
        })
        .collect();
    Ok(GroundSurface { boxes })
}

fn recorded_scene_to_table(
    raw: &Value,
    person: usize,
    mirror: bool,
    arm_out: f64,
) -> Result<Option<rendom_mesh::retarget::joints::JointTable>, Error> {
    if raw.get("schema").and_then(Value::as_str) != Some("rendom.scene/1") {
        return Ok(None);
    }
    let Some(tracks) = raw.get("tracks").and_then(Value::as_object) else {
        return Ok(None);
    };
    let base = person * 100;
    let key0 = format!("cr{base:03}");
    let Some(first) = tracks.get(&key0).and_then(Value::as_array) else {
        return Ok(None);
    };
    if first.is_empty() {
        return Ok(None);
    }
    let mut times = Vec::with_capacity(first.len());
    for entry in first {
        let Some(at) = entry.get("at").and_then(Value::as_f64) else {
            return Err(Error::new(
                Failure::Refused,
                "retarget.invalid",
                format!("recorded track {key0} has a non-numeric timestamp"),
                "supply numeric seconds on cr* tracks",
            ));
        };
        times.push(at);
    }
    let sample = |track_idx: usize, fi: usize| -> Result<f64, Error> {
        let k = format!("cr{:03}", base + track_idx);
        tracks
            .get(&k)
            .and_then(Value::as_array)
            .and_then(|arr| arr.get(fi).or_else(|| arr.last()))
            .and_then(|v| v.get("value"))
            .and_then(Value::as_f64)
            .ok_or_else(|| {
                Error::new(
                    Failure::Refused,
                    "retarget.invalid",
                    format!("missing recorded joint track {k} for person {person}"),
                    "check --person N or supply a motion.json joint table",
                )
            })
    };
    let smoothstep = |e0: f64, e1: f64, x: f64| {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let mut frames_raw: Vec<[[f64; 3]; 20]> = Vec::with_capacity(times.len());
    let mut min_foot_z = f64::INFINITY;
    for fi in 0..times.len() {
        let mut g = [[0.0_f64; 3]; 20];
        for j in 0..19 {
            g[j] = [
                sample(j * 3, fi)?,
                sample(j * 3 + 1, fi)?,
                sample(j * 3 + 2, fi)?,
            ];
        }
        // g[17] = gHip[0], g[18] = gFace -> derive gHip[1] and gaze point
        let hip0 = g[17];
        let hip1 = [
            2.0 * g[0][0] - hip0[0],
            2.0 * g[0][1] - hip0[1],
            2.0 * g[0][2] - hip0[2],
        ];
        let f = g[18];
        let flen = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt().max(1e-6);
        let gaze = [
            g[4][0] + 0.2 * f[0] / flen,
            g[4][1] + 0.2 * f[1] / flen,
            g[4][2] + 0.2 * f[2] / flen,
        ];
        let mut all = [[0.0_f64; 3]; 20];
        all[..18].copy_from_slice(&g[..18]);
        all[18] = hip1;
        all[19] = gaze;
        let x_sign = if mirror { -1.0 } else { 1.0 };
        for p in &mut all {
            let sx = 0.83 + (0.93 - 0.83) * smoothstep(1.42, 1.54, p[2]);
            p[0] *= x_sign * sx;
            p[1] *= 0.90;
        }
        let order: [usize; 20] = if mirror {
            [0, 1, 2, 3, 4, 19, 8, 9, 10, 5, 6, 7, 18, 14, 15, 16, 17, 11, 12, 13]
        } else {
            [0, 1, 2, 3, 4, 19, 5, 6, 7, 8, 9, 10, 17, 11, 12, 13, 18, 14, 15, 16]
        };
        let mut ordered = [[0.0_f64; 3]; 20];
        for (dst_i, &src_i) in order.iter().enumerate() {
            ordered[dst_i] = all[src_i];
        }
        if arm_out != 0.0 {
            // Indices 10 = forearm_R, 11 = hand_R
            ordered[10][0] += 0.55 * arm_out;
            ordered[11][0] += arm_out;
        }
        // Track lowest foot/toe height (14=foot_L, 15=toe_L, 18=foot_R, 19=toe_R)
        for &fi_idx in &[14usize, 15, 18, 19] {
            min_foot_z = min_foot_z.min(ordered[fi_idx][2]);
        }
        frames_raw.push(ordered);
    }
    let z_shift = if min_foot_z.is_finite() { -min_foot_z } else { 0.0 };
    let positions: Vec<Vec<[f64; 3]>> = frames_raw
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|p| [p[0], p[1], p[2] + z_shift])
                .collect()
        })
        .collect();
    let table_json = json!({
        "names": [
            "pelvis", "spine_mid", "chest", "neck", "head", "gaze",
            "upper_arm_L", "forearm_L", "hand_L",
            "upper_arm_R", "forearm_R", "hand_R",
            "thigh_L", "shin_L", "foot_L", "toe_L",
            "thigh_R", "shin_R", "foot_R", "toe_R"
        ],
        "parents": [
            null, 0, 1, 2, 3, 4,
            2, 6, 7,
            2, 9, 10,
            0, 12, 13, 14,
            0, 16, 17, 18
        ],
        "times": times,
        "people": [{ "positions": positions }],
        "limbs": [
            ["upper_arm_L", "forearm_L", "hand_L"],
            ["upper_arm_R", "forearm_R", "hand_R"]
        ]
    });
    let parsed: rendom_mesh::retarget::joints::JointTable =
        serde_json::from_value(table_json).map_err(|e| {
            Error::new(
                Failure::Refused,
                "retarget.invalid",
                format!("failed to build joint table from scene tracks: {e}"),
                "check recorded cr* tracks in the scene file",
            )
        })?;
    Ok(Some(parsed))
}

fn joints_cmd(words: &Words) -> Answer {
    let [table] = words.exactly("TABLE")?;
    let target = Path::new(words.get("--to").ok_or_else(|| words.wrong("missing required --to TARGET.glb"))?);
    let out = Path::new(words.get("--out").ok_or_else(|| words.wrong("missing required --out OUT.glb"))?);
    let fps = words.number::<f32>("--fps")?;
    let person = words.number::<usize>("--person")?.unwrap_or(0);
    let clip = words.get("--name").unwrap_or("joints");
    let mirror = words.has("--mirror");
    let arm_out = words.number::<f64>("--arm-out")?.unwrap_or(0.0);
    if !arm_out.is_finite() || arm_out.abs() > 0.4 {
        return Err(words.wrong("--arm-out expects a finite number in -0.4..=0.4 metres"));
    }
    let bad_json = |error: serde_json::Error| {
        Error::new(Failure::Refused, "retarget.invalid", error.to_string(), "see rendom guide joints for the joint table and map format")
    };
    let raw_text = crate::commands::read_text(Path::new(table), words.usage)?;
    let raw_val: Value = serde_json::from_str(&raw_text).map_err(bad_json)?;
    let (table, effective_person, from_scene_tracks) = if let Some(scene_table) =
        recorded_scene_to_table(&raw_val, person, mirror, arm_out)?
    {
        (scene_table, 0usize, true)
    } else {
        (serde_json::from_value(raw_val).map_err(bad_json)?, person, false)
    };
    let mut map: rendom_mesh::retarget::joints::JointMap = match words.get("--map") {
        Some(path) => serde_json::from_str(&crate::commands::read_text(Path::new(path), words.usage)?).map_err(bad_json)?,
        None => rendom_mesh::retarget::joints::JointMap::default(),
    };
    if from_scene_tracks {
        map = map.with_marker("gaze", "head", [0.0, 0.2, 0.0]);
    }
    if let Some(pose_clip) = words.get("--pose") {
        map = map.with_pose(pose_clip, 0.0);
    }
    let ground = match words.get("--ground") {
        Some(path) => Some(load_ground_surface(
            Path::new(path),
            words.get("--ground-object"),
            words.has("--ground-align"),
            words.usage,
        )?),
        None => None,
    };
    let (bytes, skeleton, _) = read_skeleton(target, "target")?;
    let (glb, metrics) = rendom_mesh::retarget::joints::bake_with_ground(
        &table,
        &skeleton,
        &bytes.file,
        &map,
        effective_person,
        fps,
        words.has("--lock-feet"),
        ground.as_ref(),
        clip,
    )?;
    let baked_mesh = Mesh::of(&Bytes {
        name: shown(out),
        file: glb.clone(),
        beside: Default::default(),
    })?;
    let verdict = baked_mesh
        .skeleton
        .as_ref()
        .and_then(|sk| sk.clip_index(clip).map(|ci| audit_clip_motion(sk, ci, fps.unwrap_or(24.0), Some(&metrics))))
        .unwrap_or(rendom_mesh::RetargetVerdict {
            accepted: false,
            summary: "refused: baked clip missing from output".into(),
            max_sole_gap_mm: metrics.max_ground_error_mm,
            max_sole_penetration_mm: metrics.max_ground_penetration_mm,
            max_foot_slide_mm: metrics.max_foot_slide_mm,
            min_knee_bend_l_deg: None,
            min_knee_bend_r_deg: None,
            max_trunk_roll_error_deg: None,
            issues: vec![],
        });
    write_atomic(out, &glb)?;
    let next: Vec<String> = verdict.issues.iter().map(|i| i.cure.clone()).collect();
    Ok((json!({
        "out": shown(out), "digest": Digest::of(&glb), "clip": clip,
        "person": person, "accepted": verdict.accepted, "verdict": verdict, "metrics": metrics,
    }), next))
}

fn check_cmd(words: &Words) -> Answer {
    let [file_str, clip_name] = words.exactly("FILE.glb CLIP")?;
    let fps = words.number::<f32>("--fps")?.unwrap_or(24.0);
    if !fps.is_finite() || fps <= 0.0 || fps > 480.0 {
        return Err(words.wrong(format!("--fps {fps}: expected a number in (0, 480]")));
    }
    let path = Path::new(file_str);
    let (_, skel, _) = read_skeleton(path, "target")?;
    let clip_idx = skel.clip_index(clip_name).ok_or_else(|| {
        let available: Vec<&str> = skel.clips.iter().map(|c| c.name.as_str()).collect();
        Error::new(
            Failure::NotFound,
            "retarget.unknown_clip",
            format!(
                "mesh \"{}\" has no clip \"{clip_name}\"; available: {}",
                shown(path),
                if available.is_empty() {
                    "(none)".to_owned()
                } else {
                    available.join(", ")
                }
            ),
            "pick one of the available clips listed above",
        )
    })?;
    let verdict = audit_clip_motion(&skel, clip_idx, fps, None);
    let next: Vec<String> = verdict.issues.iter().map(|i| i.cure.clone()).collect();
    Ok((
        tidy(json!({
            "file": shown(path),
            "clip": skel.clips[clip_idx].name,
            "duration": skel.clips[clip_idx].duration,
            "fps": fps,
            "accepted": verdict.accepted,
            "verdict": verdict,
        })),
        next,
    ))
}
