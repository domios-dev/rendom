//! `rendom size sheet <name>`: orthographic scale sheet (front, side, top + 1.75 m reference
//! person(s) + optional stone vs 0.1 m hand panel) with matching JSON facts (`docs/SCALE.md`, 5).

use crate::commands::probe::{SCENE, TIME};
use crate::commands::words::{Words, file, tidy};
use crate::load::Laid;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure, Name};
use rendom_layout::nearest_names;
use rendom_scene::Build;
use rendom_sheet::{
    ScaleBox, ScaleSheetInput, ScaleSheetOptions, StoneSpec, build_scale_sheet, write_sheet_png,
};
use serde_json::{Value, json};
use std::path::PathBuf;

type Answer = Result<(Value, Vec<String>), Error>;

pub const COMMANDS: &[Command] = &[Command {
    path: &["size", "sheet"],
    topic: "sizes",
    summary: "Draw front, side and top views beside a 1.75 m person, with scene and real metres.",
    usage: "rendom size sheet NAME [--out FILE] [--scene FILE] [--time FILE]",
    args: &[
        Arg {
            name: "<name>",
            value: "",
            required: true,
            unit: "object, group, part use, or repeat name",
            default: "none (required)",
            about: "What to draw on the scale sheet.",
        },
        Arg {
            name: "--out",
            value: "FILE",
            required: false,
            unit: "path (.png)",
            default: "out/size_<name>.png",
            about: "Output PNG path for the scale sheet.",
        },
        SCENE,
        TIME,
    ],
    example: Example {
        command: "rendom size sheet still_box --out out/size_still_box.png",
        needs_gpu: false,
        expect: "JSON envelope with data.file, scene_size_m, real_size_m, scale, persons, and summary_line.",
    },
    errors: &[
        ErrorDoc {
            code: "cli.usage",
            failure: Failure::Usage,
            when: "Missing object name, unknown flag, or invalid --out extension.",
        },
        ErrorDoc {
            code: "scene.missing",
            failure: Failure::NotFound,
            when: "The scene file does not exist.",
        },
        ErrorDoc {
            code: "scene.unknown_name",
            failure: Failure::NotFound,
            when: "No object or group has this name; the answer gives the nearest names.",
        },
        ErrorDoc {
            code: "size.missing",
            failure: Failure::Refused,
            when: "The object has a missing, zero, or negative size.",
        },
        ErrorDoc {
            code: "output.io_error",
            failure: Failure::Engine,
            when: "The PNG file cannot be written.",
        },
    ],
    next: "Inspect data.file alongside data.summary_line, then run `rendom probe <name>`.",
    needs_gpu: false,
    run: Action::Json(run_size_sheet),
}];

fn run_size_sheet(rest: &[String]) -> Envelope {
    let command = &COMMANDS[0];
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), size_sheet(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn size_sheet(words: &Words) -> Answer {
    let [name] = words.exactly("one object or group name")?;
    let path = words.scene();
    let strikes = words.strikes()?;
    let laid = Laid::read(&path, &strikes)?;

    let out_path = match words.get("--out") {
        Some(raw) => {
            let p = PathBuf::from(raw);
            if !p
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("png"))
            {
                return Err(words.wrong(format!("--out \"{raw}\" must end with .png")));
            }
            p
        }
        None => PathBuf::from(format!("out/size_{}.png", sanitize_slug(name))),
    };

    // Collect every solved scene object belonging to `name` (single object, group, repeat, or part).
    let member_names = laid
        .solved
        .group_members
        .iter()
        .find(|(g, _)| g.as_str() == name)
        .map(|(_, members)| members.as_slice());

    let belongs = |obj_name: &Name| match member_names {
        Some(members) => members.contains(obj_name),
        None => obj_name.as_str() == name || laid.owner(obj_name.as_str()) == name,
    };

    let objects: Vec<&rendom_scene::Object> = laid
        .solved
        .scene
        .objects
        .iter()
        .filter(|o| belongs(&o.name))
        .collect();

    if objects.is_empty() {
        let mut known: Vec<&str> = laid
            .solved
            .scene
            .objects
            .iter()
            .map(|o| laid.owner(o.name.as_str()))
            .collect();
        for g in &laid.solved.scene.groups {
            known.push(g.name.as_str());
        }
        known.sort_unstable();
        known.dedup();
        let near = nearest_names(name, known, 4);
        return Err(Error::new(
            Failure::NotFound,
            "scene.unknown_name",
            format!("no object or group \"{name}\" in the scene"),
            format!("nearest names: {}", near.join(", ")),
        ));
    }

    let mut boxes = Vec::with_capacity(objects.len());
    for obj in &objects {
        let wb = rendom_layout::object_world_box(obj);
        let size = wb.size.map(f64::from);
        if size.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            return Err(Error::new(
                Failure::Refused,
                "size.missing",
                format!("\"{}\" has non-positive size {:?}", obj.name, size),
                "give every object positive [width, depth, height] in metres",
            ));
        }
        let center = wb.middle.map(f64::from);
        boxes.push(ScaleBox::at(obj.name.to_string(), size, center));
    }

    // Class: use the shared class if uniform, otherwise the tallest member's class.
    let class_name = if objects.iter().all(|o| o.class == objects[0].class) {
        objects[0].class.clone()
    } else {
        objects
            .iter()
            .max_by(|a, b| a.size[2].total_cmp(&b.size[2]))
            .map(|o| o.class.clone())
            .unwrap_or_else(|| "free".to_owned())
    };

    // Model scale: check if this group or any enclosing group carries a `scale`.
    let scale = find_scale_for(&laid, name, &objects);

    // Optional stone spec if any member is built of pieces.
    let stone = typical_stone(&objects);

    let input = ScaleSheetInput {
        name: name.to_owned(),
        class_name,
        allowed_range: None,
        scale,
        boxes,
        stone,
    };
    let sheet = build_scale_sheet(&input, &ScaleSheetOptions::default())?;
    write_sheet_png(&sheet.image, &out_path)?;

    let mut data = serde_json::to_value(&sheet.data).unwrap_or_else(|_| json!({}));
    if let Some(map) = data.as_object_mut() {
        map.insert("file".into(), file(&out_path));
    }
    Ok((tidy(data), vec![format!("rendom probe {name}")]))
}

fn find_scale_for(laid: &Laid, name: &str, objects: &[&rendom_scene::Object]) -> f64 {
    for group in &laid.solved.scene.groups {
        let Some(scale) = group.scale else {
            continue;
        };
        if group.name.as_str() == name {
            return f64::from(scale);
        }
        if let Some((_, members)) = laid
            .solved
            .group_members
            .iter()
            .find(|(g, _)| **g == group.name)
            && objects.iter().any(|o| members.contains(&o.name))
        {
            return f64::from(scale);
        }
    }
    1.0
}

fn typical_stone(objects: &[&rendom_scene::Object]) -> Option<StoneSpec> {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut zs = Vec::new();
    for obj in objects {
        if let Build::Pieces { table, .. } = &obj.build
            && let Some(sizes) = table.vec3s("full_size")
        {
            for &[x, y, z] in sizes {
                if x > 0.0 && y > 0.0 && z > 0.0 {
                    xs.push(f64::from(x));
                    ys.push(f64::from(y));
                    zs.push(f64::from(z));
                }
            }
        }
    }
    if xs.is_empty() {
        return None;
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    Some(StoneSpec::new(
        median(&mut xs),
        median(&mut ys),
        median(&mut zs),
    ))
}

fn sanitize_slug(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() { "object".into() } else { s }
}
