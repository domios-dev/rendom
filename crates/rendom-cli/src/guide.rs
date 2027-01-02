//! The built-in manual for AI agents: `rendom`, `rendom guide`, `rendom guide list`, and `rendom help`.
//!
//! Plain readable text on stdout by default (no ANSI colour codes), and the standard JSON
//! `Envelope` when `--json` is passed. Live lists are generated directly from the engine.

use crate::table::{self, Command, Output, edit_distance};
use rendom_core::{Envelope, Error, Failure, Knob};
use rendom_layout::CLASSES;
use rendom_look::styles::STYLES;
use rendom_look::{KINDS as LOOK_KINDS, LookKind, knobs as look_knobs};
use rendom_motion::evaluate::engine_operators;
use rendom_motion::operator::ParameterKind;
use rendom_render::{FileFormat, Quality};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// One section of the manual, grouping related topics in reading order.
pub struct Section {
    pub name: &'static str,
    pub summary: &'static str,
}

/// All manual sections, in reading order.
pub const SECTIONS: &[Section] = &[
    Section {
        name: "begin",
        summary: "First still and full shot walkthrough",
    },
    Section {
        name: "recipes",
        summary: "Five \"he says -> you do\" task recipes",
    },
    Section {
        name: "scenes",
        summary: "Schema, sizes, places, parts, tables, edits, teams",
    },
    Section {
        name: "timing",
        summary: "Camera shots, ticks, tracks, and voice clock",
    },
    Section {
        name: "models",
        summary: "Model paths, meshes, named shapes, and 3D text",
    },
    Section {
        name: "motion",
        summary: "Motions, joint tables, wind, cloth, breaking, falls",
    },
    Section {
        name: "lighting",
        summary: "Key/rim lights, sky, moon, fog, backlight, dust",
    },
    Section {
        name: "looks",
        summary: "Materials, screens, finish, styles, and shaders",
    },
    Section {
        name: "watching",
        summary: "Stills, live play window, cache, sheets, variants",
    },
    Section {
        name: "output",
        summary: "Qualities, rendering, export, speed, and errors",
    },
];

/// One manual topic compiled into the binary from `docs/guide/<name>.md`.
pub struct Topic {
    pub name: &'static str,
    pub section: &'static str,
    pub summary: &'static str,
    pub markdown: &'static str,
    pub picture: &'static [u8],
}

/// All manual topics, in section reading order.
pub const TOPICS: &[Topic] = &[
    // begin
    Topic {
        name: "start",
        section: "begin",
        summary: "Your first film: begin by command, first still, first clip",
        markdown: include_str!("../../../docs/guide/start.md"),
        picture: include_bytes!("../../../docs/guide/pictures/start.png"),
    },
    Topic {
        name: "style",
        section: "begin",
        summary: "A shot in our style from an empty folder to a clip in ten steps",
        markdown: include_str!("../../../docs/guide/style.md"),
        picture: include_bytes!("../../../docs/guide/pictures/style.png"),
    },
    Topic {
        name: "film",
        section: "begin",
        summary: "End-to-end shot: character, baked set, motion, flat look, preview, final",
        markdown: include_str!("../../../docs/guide/film.md"),
        picture: include_bytes!("../../../docs/guide/pictures/film.png"),
    },
    // recipes
    Topic {
        name: "chair",
        section: "recipes",
        summary: "Recipe: build a chair from parts, check scale, place a row",
        markdown: include_str!("../../../docs/guide/chair.md"),
        picture: include_bytes!("../../../docs/guide/pictures/chair.png"),
    },
    Topic {
        name: "walk",
        section: "recipes",
        summary: "Recipe: move a rigged person across a scene and inspect frames",
        markdown: include_str!("../../../docs/guide/walk.md"),
        picture: include_bytes!("../../../docs/guide/pictures/walk.png"),
    },
    Topic {
        name: "window",
        section: "recipes",
        summary: "Recipe: open and steer a moment in the owner's play window",
        markdown: include_str!("../../../docs/guide/window.md"),
        picture: include_bytes!("../../../docs/guide/pictures/window.png"),
    },
    Topic {
        name: "faster",
        section: "recipes",
        summary: "Recipe: measure a slow scene, bake forms, apply verified wins",
        markdown: include_str!("../../../docs/guide/faster.md"),
        picture: include_bytes!("../../../docs/guide/pictures/faster.png"),
    },
    Topic {
        name: "clip",
        section: "recipes",
        summary: "Recipe: render frames, check the sequence, export a verified MP4",
        markdown: include_str!("../../../docs/guide/clip.md"),
        picture: include_bytes!("../../../docs/guide/pictures/clip.png"),
    },
    // scenes
    Topic {
        name: "scene",
        section: "scenes",
        summary: "Scene JSON schema (rendom.scene/1), build kinds, external tables",
        markdown: include_str!("../../../docs/guide/scene.md"),
        picture: include_bytes!("../../../docs/guide/pictures/scene.png"),
    },
    Topic {
        name: "sizes",
        section: "scenes",
        summary: "Metres, full box sizes, size classes, model scale",
        markdown: include_str!("../../../docs/guide/sizes.md"),
        picture: include_bytes!("../../../docs/guide/pictures/sizes.png"),
    },
    Topic {
        name: "places",
        section: "scenes",
        summary: "Relations (on, left_of, front_of), screen placement, yaw, at",
        markdown: include_str!("../../../docs/guide/places.md"),
        picture: include_bytes!("../../../docs/guide/pictures/places.png"),
    },
    Topic {
        name: "parts",
        section: "scenes",
        summary: "Reusable parts with knobs, rows and rings (repeat), split",
        markdown: include_str!("../../../docs/guide/parts.md"),
        picture: include_bytes!("../../../docs/guide/pictures/parts.png"),
    },
    Topic {
        name: "tables",
        section: "scenes",
        summary: "Built-in stone walls and snow scatter, Python scripts, hanging lines",
        markdown: include_str!("../../../docs/guide/tables.md"),
        picture: include_bytes!("../../../docs/guide/pictures/tables.png"),
    },
    Topic {
        name: "plant",
        section: "scenes",
        summary: "Ecological forests and undergrowth on terrain (.rtab copy tables)",
        markdown: include_str!("../../../docs/guide/plant.md"),
        picture: include_bytes!("../../../docs/guide/pictures/plant.png"),
    },
    Topic {
        name: "changing",
        section: "scenes",
        summary: "Read and change a scene by commands: show, set, scale, apply, dry-run",
        markdown: include_str!("../../../docs/guide/changing.md"),
        picture: include_bytes!("../../../docs/guide/pictures/changing.png"),
    },
    Topic {
        name: "script",
        section: "scenes",
        summary: "Edit a scene with Luau in one revision",
        markdown: include_str!("../../../docs/guide/script.md"),
        picture: include_bytes!("../../../docs/guide/pictures/script.png"),
    },
    Topic {
        name: "film-scripts",
        section: "scenes",
        summary: "Direct movement, light, and camera timing with Luau",
        markdown: include_str!("../../../docs/guide/film-scripts.md"),
        picture: include_bytes!("../../../docs/guide/pictures/film-scripts.png"),
    },
    Topic {
        name: "together",
        section: "scenes",
        summary: "Several at once in one scene: names, conflicts, holds, log, undo",
        markdown: include_str!("../../../docs/guide/together.md"),
        picture: include_bytes!("../../../docs/guide/pictures/together.png"),
    },
    // timing
    Topic {
        name: "camera",
        section: "timing",
        summary: "Framing by wishes or keyframes, lens, round, shutter",
        markdown: include_str!("../../../docs/guide/camera.md"),
        picture: include_bytes!("../../../docs/guide/pictures/camera.png"),
    },
    Topic {
        name: "composition",
        section: "timing",
        summary: "Search diverse views, check rules without a beauty score, learn taste, and build from a picture",
        markdown: include_str!("../../../docs/guide/composition.md"),
        picture: include_bytes!("../../../docs/guide/pictures/composition.png"),
    },
    Topic {
        name: "time",
        section: "timing",
        summary: "Ticks (48,000/s), time.json, strikes, --at forms, tracks",
        markdown: include_str!("../../../docs/guide/time.md"),
        picture: include_bytes!("../../../docs/guide/pictures/time.png"),
    },
    Topic {
        name: "clock",
        section: "timing",
        summary: "clock.json: lines, words, strikes on words, retakes, subtitles",
        markdown: include_str!("../../../docs/guide/clock.md"),
        picture: include_bytes!("../../../docs/guide/pictures/clock.png"),
    },
    // models
    Topic {
        name: "making",
        section: "models",
        summary: "Which way for which thing: parts, formula, or .glb; bevel and star rules",
        markdown: include_str!("../../../docs/guide/making.md"),
        picture: include_bytes!("../../../docs/guide/pictures/making.png"),
    },
    Topic {
        name: "workshop",
        section: "models",
        summary: "Build bevelled multi-part models, simplify skins, fit parts, and check meshes",
        markdown: include_str!("../../../docs/guide/workshop.md"),
        picture: include_bytes!("../../../docs/guide/pictures/workshop.png"),
    },
    Topic {
        name: "textures",
        section: "models",
        summary: "Unwrap UV atlases, bake normal and grain maps, export views, and paint",
        markdown: include_str!("../../../docs/guide/textures.md"),
        picture: include_bytes!("../../../docs/guide/pictures/textures.png"),
    },
    Topic {
        name: "from-pictures",
        section: "models",
        summary: "Turnaround views to closed mesh, de-lit maps, high-frequency normals, raking check",
        markdown: include_str!("../../../docs/guide/from-pictures.md"),
        picture: include_bytes!("../../../docs/guide/pictures/from-pictures.png"),
    },
    Topic {
        name: "rounds",
        section: "models",
        summary: "Compare methods, mix/edit regions or parts, tune, recall, and turn light",
        markdown: include_str!("../../../docs/guide/rounds.md"),
        picture: include_bytes!("../../../docs/guide/pictures/rounds.png"),
    },
    Topic {
        name: "meshes",
        section: "models",
        summary: "Triangle models from .glb/.gltf, copies, shaders, IK, and retargeting",
        markdown: include_str!("../../../docs/guide/meshes.md"),
        picture: include_bytes!("../../../docs/guide/pictures/meshes.png"),
    },
    Topic {
        name: "foliage",
        section: "models",
        summary: "Wind maps, sway, grass brush, voxels",
        markdown: include_str!("../../../docs/guide/foliage.md"),
        picture: include_bytes!("../../../docs/guide/pictures/foliage.png"),
    },
    Topic {
        name: "rig",
        section: "models",
        summary: "Bind any mesh with geodesic weights, edit joints and weights, judge bends",
        markdown: include_str!("../../../docs/guide/rig.md"),
        picture: include_bytes!("../../../docs/guide/pictures/rig.png"),
    },
    Topic {
        name: "land",
        section: "models",
        summary: "Procedural landscapes: dunes, mountains, erosion, masks, maps and scatter",
        markdown: include_str!("../../../docs/guide/land.md"),
        picture: include_bytes!("../../../docs/guide/pictures/land.png"),
    },
    Topic {
        name: "grow",
        section: "models",
        summary: "Grow unique trees, vines, roots, and plants with built-in wind attributes",
        markdown: include_str!("../../../docs/guide/grow.md"),
        picture: include_bytes!("../../../docs/guide/pictures/grow.png"),
    },
    Topic {
        name: "shapes",
        section: "models",
        summary: "Named shapes (tower, rock, arch, column, dome); bake solid ones to models",
        markdown: include_str!("../../../docs/guide/shapes.md"),
        picture: include_bytes!("../../../docs/guide/pictures/shapes.png"),
    },
    Topic {
        name: "letters",
        section: "models",
        summary: "Words as solid 3D text or flat signs, with readability warnings",
        markdown: include_str!("../../../docs/guide/letters.md"),
        picture: include_bytes!("../../../docs/guide/pictures/letters.png"),
    },
    // motion
    Topic {
        name: "acts",
        section: "motion",
        summary: "Send a thing somewhere and use its arrival in the rest of the film",
        markdown: include_str!("../../../docs/guide/acts.md"),
        picture: include_bytes!("../../../docs/guide/pictures/acts.png"),
    },
    Topic {
        name: "motions",
        section: "motion",
        summary: "Move boxes, groups, parts, and stones by command (scene motion)",
        markdown: include_str!("../../../docs/guide/motions.md"),
        picture: include_bytes!("../../../docs/guide/pictures/motions.png"),
    },
    Topic {
        name: "keys",
        section: "motion",
        summary: "Animate objects by keyframes, splines, and path strips",
        markdown: include_str!("../../../docs/guide/keys.md"),
        picture: include_bytes!("../../../docs/guide/pictures/keys.png"),
    },
    Topic {
        name: "joints",
        section: "motion",
        summary: "Fit a rig to world-space joint tables, lock feet, and bake a clip",
        markdown: include_str!("../../../docs/guide/joints.md"),
        picture: include_bytes!("../../../docs/guide/pictures/joints.png"),
    },
    Topic {
        name: "wind",
        section: "motion",
        summary: "Scene wind, gusts, cloth on skinned meshes, and held lamps",
        markdown: include_str!("../../../docs/guide/wind.md"),
        picture: include_bytes!("../../../docs/guide/pictures/wind.png"),
    },
    Topic {
        name: "hold",
        section: "motion",
        summary: "Hands that reach, close on real surfaces, carry, follow, and hand off",
        markdown: include_str!("../../../docs/guide/hold.md"),
        picture: include_bytes!("../../../docs/guide/pictures/hold.png"),
    },
    Topic {
        name: "breaking",
        section: "motion",
        summary: "Break a thing, flow round shapes, attract parts, strew on surfaces",
        markdown: include_str!("../../../docs/guide/breaking.md"),
        picture: include_bytes!("../../../docs/guide/pictures/breaking.png"),
    },
    Topic {
        name: "simulate",
        section: "motion",
        summary: "Stones that come loose, collide, and pile up; baked once",
        markdown: include_str!("../../../docs/guide/simulate.md"),
        picture: include_bytes!("../../../docs/guide/pictures/simulate.png"),
    },
    Topic {
        name: "puffs",
        section: "motion",
        summary: "Dust that rises where stones of a baked fall strike",
        markdown: include_str!("../../../docs/guide/puffs.md"),
        picture: include_bytes!("../../../docs/guide/pictures/puffs.png"),
    },
    // lighting
    Topic {
        name: "lights",
        section: "lighting",
        summary: "Key light, curved rim, spotlight cones, small lamps, area shadows",
        markdown: include_str!("../../../docs/guide/lights.md"),
        picture: include_bytes!("../../../docs/guide/pictures/lights.png"),
    },
    Topic {
        name: "rim",
        section: "lighting",
        summary: "Thin pixel-width rim line inside a mesh's lit silhouette",
        markdown: include_str!("../../../docs/guide/rim.md"),
        picture: include_bytes!("../../../docs/guide/pictures/rim.png"),
    },
    Topic {
        name: "sky",
        section: "lighting",
        summary: "Sky backdrop, moon disc, and night-to-dawn transition",
        markdown: include_str!("../../../docs/guide/sky.md"),
        picture: include_bytes!("../../../docs/guide/pictures/sky.png"),
    },
    Topic {
        name: "fog",
        section: "lighting",
        summary: "Ground mist, distance haze, cloud bands, backlit air",
        markdown: include_str!("../../../docs/guide/fog.md"),
        picture: include_bytes!("../../../docs/guide/pictures/fog.png"),
    },
    Topic {
        name: "air",
        section: "lighting",
        summary: "Volumetric valley fog, shadowed clouds, smoke, and blown sand ribbons",
        markdown: include_str!("../../../docs/guide/air.md"),
        picture: include_bytes!("../../../docs/guide/pictures/air.png"),
    },
    Topic {
        name: "backlight",
        section: "lighting",
        summary: "Moon behind a tower, shafts in fog, edges, lights that find a thing",
        markdown: include_str!("../../../docs/guide/backlight.md"),
        picture: include_bytes!("../../../docs/guide/pictures/backlight.png"),
    },
    Topic {
        name: "dust",
        section: "lighting",
        summary: "Millions of lit points in air: dust, snow, sparks, embers, spray",
        markdown: include_str!("../../../docs/guide/dust.md"),
        picture: include_bytes!("../../../docs/guide/pictures/dust.png"),
    },
    // looks
    Topic {
        name: "materials",
        section: "looks",
        summary: "Surface materials, presets, wetness, snow, glowing panes",
        markdown: include_str!("../../../docs/guide/materials.md"),
        picture: include_bytes!("../../../docs/guide/pictures/materials.png"),
    },
    Topic {
        name: "water",
        section: "looks",
        summary: "Build a moving pool and probe its height, normal and depth",
        markdown: include_str!("../../../docs/guide/water.md"),
        picture: include_bytes!("../../../docs/guide/pictures/water.png"),
    },
    Topic {
        name: "screens",
        section: "looks",
        summary: "A picture, numbered frames, or a video on the front of a thing",
        markdown: include_str!("../../../docs/guide/screens.md"),
        picture: include_bytes!("../../../docs/guide/pictures/screens.png"),
    },
    Topic {
        name: "finish",
        section: "looks",
        summary: "Tone curve, exposure, contrast, bloom, grain, calm sampling",
        markdown: include_str!("../../../docs/guide/finish.md"),
        picture: include_bytes!("../../../docs/guide/pictures/finish.png"),
    },
    Topic {
        name: "pictures",
        section: "looks",
        summary: "Gouache in three palettes, ink and wash, pencil, print; custom last pass",
        markdown: include_str!("../../../docs/guide/pictures.md"),
        picture: include_bytes!("../../../docs/guide/pictures/pictures.png"),
    },
    Topic {
        name: "paint",
        section: "looks",
        summary: "Brushes, cutout stamps, simulated watercolour, and semantic model painting",
        markdown: include_str!("../../../docs/guide/paint.md"),
        picture: include_bytes!("../../../docs/guide/pictures/paint.png"),
    },
    Topic {
        name: "shot-paint",
        section: "looks",
        summary: "Paint over a rendered frame and project strokes onto 3D meshes across camera moves",
        markdown: include_str!("../../../docs/guide/shot-paint.md"),
        picture: include_bytes!("../../../docs/guide/pictures/shot-paint.png"),
    },
    Topic {
        name: "shaders",
        section: "looks",
        summary: "Film Slang shaders (surface, light, air, distance, post) and operators",
        markdown: include_str!("../../../docs/guide/shaders.md"),
        picture: include_bytes!("../../../docs/guide/pictures/shaders.png"),
    },
    // watching
    Topic {
        name: "looking",
        section: "watching",
        summary: "Checked stills, view modes, pass timings, watch, serve, film check",
        markdown: include_str!("../../../docs/guide/looking.md"),
        picture: include_bytes!("../../../docs/guide/pictures/looking.png"),
    },
    Topic {
        name: "sound",
        section: "watching",
        summary: "Place cues, duck music under voice, and check the film mix",
        markdown: include_str!("../../../docs/guide/sound.md"),
        picture: include_bytes!("../../../docs/guide/pictures/sound.png"),
    },
    Topic {
        name: "play",
        section: "watching",
        summary: "Scrub the timeline, view modes, and live controls in a window",
        markdown: include_str!("../../../docs/guide/play.md"),
        picture: include_bytes!("../../../docs/guide/pictures/play.png"),
    },
    Topic {
        name: "cache",
        section: "watching",
        summary: "Kept showing and full playback frames, disk and memory limits",
        markdown: include_str!("../../../docs/guide/cache.md"),
        picture: include_bytes!("../../../docs/guide/pictures/cache.png"),
    },
    Topic {
        name: "sheets",
        section: "watching",
        summary: "Choosing with the eyes: knob sheets, contact strips, compare, variants",
        markdown: include_str!("../../../docs/guide/sheets.md"),
        picture: include_bytes!("../../../docs/guide/pictures/sheets.png"),
    },
    // output
    Topic {
        name: "rendering",
        section: "output",
        summary: "Qualities, Fast raster, resuming jobs, and exporting checked MP4s",
        markdown: include_str!("../../../docs/guide/rendering.md"),
        picture: include_bytes!("../../../docs/guide/pictures/rendering.png"),
    },
    Topic {
        name: "speed",
        section: "output",
        summary: "One word (auto/exact), frame budgets, and what gains most (rendom speed)",
        markdown: include_str!("../../../docs/guide/speed.md"),
        picture: include_bytes!("../../../docs/guide/pictures/speed.png"),
    },
    Topic {
        name: "errors",
        section: "output",
        summary: "JSON envelopes, exit codes (0, 2..6), and error lookup",
        markdown: include_str!("../../../docs/guide/errors.md"),
        picture: include_bytes!("../../../docs/guide/pictures/errors.png"),
    },
];

/// One live list kind for `rendom guide list <kind>`.
pub struct ListKind {
    pub name: &'static str,
    pub summary: &'static str,
}

/// All live list kinds, each derived directly from engine code.
pub const LIST_KINDS: &[ListKind] = &[
    ListKind {
        name: "commands",
        summary: "Every CLI command available in this binary",
    },
    ListKind {
        name: "operators",
        summary: "Built-in motion operators (pass a name for knobs)",
    },
    ListKind {
        name: "materials",
        summary: "Built-in materials, lights, sky, fog, and finish (pass a name for knobs)",
    },
    ListKind {
        name: "presets",
        summary: "Named starting points for materials and lights (pass a name for values)",
    },
    ListKind {
        name: "pictures",
        summary: "Styles for film.picture (pass a name for knobs)",
    },
    ListKind {
        name: "tables",
        summary: "Walls and scattered things that rendom table make builds itself (pass a name for knobs)",
    },
    ListKind {
        name: "stones",
        summary: "Stones of a mason for the list \"shapes\" of an object: corbel, voussoir, slate (pass a name for knobs)",
    },
    ListKind {
        name: "shapes",
        summary: "Named shapes for kind \"field\" (tower, rock, arch, column, dome); bake solid ones with rendom bake form",
    },
    ListKind {
        name: "classes",
        summary: "Real-world size classes and allowed metre ranges",
    },
    ListKind {
        name: "qualities",
        summary: "Render quality presets: resolution, samples, file format",
    },
    ListKind {
        name: "errors",
        summary: "Documented error codes, exit codes, and commands",
    },
];

/// Built-in CLI errors from dispatch and the guide itself (included in `guide list errors`).
pub(crate) const EXTRA_ERRORS: &[(&str, Failure, &str, &str)] = &[
    (
        "cli.unknown_command",
        Failure::Usage,
        "rendom help",
        "Unknown command name (exit 2 on dispatch, exit 3 in rendom help).",
    ),
    (
        "cli.unknown_topic",
        Failure::NotFound,
        "rendom guide",
        "Unknown guide topic name; answer lists the nearest topic names.",
    ),
    (
        "cli.unknown_list",
        Failure::NotFound,
        "rendom guide list",
        "Unknown list kind; answer lists the nearest list kinds.",
    ),
    (
        "cli.unknown_item",
        Failure::NotFound,
        "rendom guide list",
        "Unknown item name inside a list; answer lists the nearest item names.",
    ),
    (
        "operator.input",
        Failure::Refused,
        "rendom frame / render",
        "An operator node names an input node that does not come earlier in the chain.",
    ),
    (
        "operator.missing_attribute",
        Failure::Refused,
        "rendom frame / render",
        "An operator requires a static piece attribute that is missing from extra/table.",
    ),
    (
        "operator.unused",
        Failure::Refused,
        "rendom frame / render",
        "An operator node does not feed the final node of the chain.",
    ),
];

/// Returns the section name owning a topic.
pub fn section_of_topic(topic_name: &str) -> Option<&'static str> {
    TOPICS
        .iter()
        .find(|t| t.name == topic_name)
        .map(|t| t.section)
}

/// Returns all topics belonging to a section, in reading order.
pub fn topics_in_section(section: &str) -> Vec<&'static Topic> {
    TOPICS.iter().filter(|t| t.section == section).collect()
}

/// Returns all registered commands belonging to a section, ordered by topic then command order.
pub fn commands_in_section(section: &str) -> Vec<&'static Command> {
    let topic_names: Vec<&str> = topics_in_section(section).iter().map(|t| t.name).collect();
    let all = table::all();
    let mut out = Vec::new();
    for topic in topic_names {
        for &cmd in &all {
            if cmd.topic == topic {
                out.push(cmd);
            }
        }
    }
    out
}

/// Renders the one-screen section contents for `rendom`, `rendom --help`, and `rendom guide`.
pub fn overview(json_mode: bool) -> Output {
    let commands = table::all();
    let mut text = String::new();
    writeln!(
        text,
        "RENDOM - offline art film engine (metres, Z up, 48,000 ticks/s)"
    )
    .ok();
    writeln!(text).ok();
    writeln!(text, "YOU WANT -> DO THIS").ok();
    writeln!(text, "  tree or wood      -> rendom model tree / scene plant       (guide grow, plant)").ok();
    writeln!(text, "  ground, cliff     -> rendom model land                     (guide land)").ok();
    writeln!(text, "  sea or river      -> plane with material.water             (guide materials)").ok();
    writeln!(text, "  walking person    -> rigged .glb + tracks / walk           (guide walk, making)").ok();
    writeln!(text, "  hand holds prop   -> rendom scene hold hero prop           (guide hold)").ok();
    writeln!(text, "  scarf, coat, flag -> rendom scene cloth dress / add        (guide wind)").ok();
    writeln!(text, "  fog, clouds, dust -> air.volume, air.cloud, ribbon         (guide air, fog)").ok();
    writeln!(text, "  room lit by lamps -> light_zones + rendom bake light       (guide lights)").ok();
    writeln!(text, "  painted look      -> film.picture gouache|ink, paint model (guide pictures, paint)").ok();
    writeln!(text, "  from a picture    -> rendom model from-views / clean       (guide from-pictures)").ok();
    writeln!(text, "  motion (no rig)   -> tracks, wind, cloth, camera keys      (guide time, wind, camera)").ok();
    writeln!(text, "  clip (MP4)        -> rendom render fast --video out/a.mp4  (guide style, clip)").ok();
    writeln!(text).ok();
    writeln!(
        text,
        "SECTIONS (run `rendom guide <section>` for reading order, or `rendom guide <topic>`)"
    )
    .ok();
    let mut sections_json = Vec::with_capacity(SECTIONS.len());
    for sec in SECTIONS {
        let names: Vec<&str> = topics_in_section(sec.name)
            .iter()
            .map(|t| t.name)
            .collect();
        writeln!(
            text,
            "  {:<9} {} — {}",
            sec.name,
            sec.summary,
            names.join(", ")
        )
        .ok();
        sections_json.push(json!({
            "name": sec.name,
            "summary": sec.summary,
            "topics": names,
        }));
    }
    writeln!(text).ok();
    writeln!(text, "STEPS OF WORK").ok();
    writeln!(
        text,
        "  1. Check card and disk (`rendom doctor`, touches the card); start (`rendom scene new --name shot --by anna`)."
    )
    .ok();
    writeln!(
        text,
        "  2. Make solid 3D models (`model land`, `model tree`, `model make` — never build solid things from boxes)."
    )
    .ok();
    writeln!(
        text,
        "  3. Edit by commands (`rendom guide changing`), frame stills (`rendom frame --at 0f`), or watch live (`rendom play`)."
    )
    .ok();
    writeln!(
        text,
        "  4. Render and export (`rendom render fast --video`, `rendom render final`, `rendom film check`, `rendom export clip`)."
    )
    .ok();
    writeln!(text).ok();
    writeln!(
        text,
        "FIND:  `rendom guide find <words>` (pages, commands, keys, errors)"
    )
    .ok();
    let list_names: Vec<&str> = LIST_KINDS.iter().map(|k| k.name).collect();
    writeln!(
        text,
        "LISTS: `rendom guide list <kind> [name]`: {}",
        list_names.join(", ")
    )
    .ok();
    writeln!(
        text,
        "HELP:  `rendom help [section|command]` or `rendom <command> --help` (add `--json` for JSON)"
    )
    .ok();
    writeln!(
        text,
        "SKILL: `rendom skill` (print) or `rendom skill install --to DIR` (install built-in agent skill)"
    )
    .ok();

    if !json_mode {
        return Output::Text { text, exit: 0 };
    }

    let cmd_json: Vec<Value> = commands
        .iter()
        .map(|c| {
            json!({
                "name": c.name(),
                "topic": c.topic,
                "section": section_of_topic(c.topic).unwrap_or("begin"),
                "summary": c.summary,
                "usage": c.usage,
                "needs_gpu": c.needs_gpu,
            })
        })
        .collect();
    let topics_json: Vec<Value> = TOPICS
        .iter()
        .map(|t| json!({"name": t.name, "section": t.section, "summary": t.summary}))
        .collect();
    let lists_json: Vec<Value> = LIST_KINDS
        .iter()
        .map(|k| json!({"name": k.name, "summary": k.summary}))
        .collect();
    let data = json!({
        "topic": "overview",
        "sections": sections_json,
        "commands": cmd_json,
        "topics": topics_json,
        "lists": lists_json,
        "text": text,
    });
    let next = vec![
        "rendom guide begin".into(),
        "rendom guide recipes".into(),
        "rendom guide find bevel".into(),
    ];
    Output::Json(Envelope {
        command: "guide".into(),
        result: Ok((data, next)),
    })
}

/// Renders one section's topics in reading order (`rendom guide <section>`).
fn section_view(sec: &Section, json_mode: bool) -> Output {
    let topics = topics_in_section(sec.name);
    let mut text = String::new();
    writeln!(text, "SECTION: {} — {}", sec.name, sec.summary).ok();
    writeln!(text).ok();
    writeln!(text, "READ IN ORDER").ok();
    let mut topics_json = Vec::with_capacity(topics.len());
    for (idx, t) in topics.iter().enumerate() {
        writeln!(text, "  {}. {:<12} {}", idx + 1, t.name, t.summary).ok();
        topics_json.push(json!({
            "order": idx + 1,
            "name": t.name,
            "summary": t.summary,
        }));
    }
    writeln!(text).ok();
    writeln!(
        text,
        "Read a page: `rendom guide <topic>` (add `--picture` for its image)."
    )
    .ok();
    writeln!(text, "Section commands: `rendom help {}`", sec.name).ok();

    if !json_mode {
        return Output::Text { text, exit: 0 };
    }
    let mut next = Vec::new();
    if let Some(first) = topics.first() {
        next.push(format!("rendom guide {}", first.name));
    }
    next.push(format!("rendom help {}", sec.name));
    Output::Json(Envelope {
        command: "guide".into(),
        result: Ok((
            json!({
                "section": sec.name,
                "summary": sec.summary,
                "topics": topics_json,
                "text": text,
            }),
            next,
        )),
    })
}

/// Entry point for `rendom guide [section|topic] [--picture [FILE]]`.
pub fn run_guide(args: &[String], json_mode: bool) -> Output {
    if args.is_empty() {
        return overview(json_mode);
    }

    let mut topic_arg: Option<&str> = None;
    let mut want_picture = false;
    let mut picture_out: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--picture" {
            if want_picture {
                return error_output(
                    "guide",
                    Error::new(
                        Failure::Usage,
                        "cli.usage",
                        "duplicate flag \"--picture\" for rendom guide",
                        "use `rendom guide <topic> --picture [FILE]`",
                    ),
                    json_mode,
                );
            }
            want_picture = true;
            if let Some(next) = args.get(i + 1)
                && !next.starts_with('-')
                && (topic_arg.is_some() || args.len() > i + 2)
            {
                picture_out = Some(next.as_str());
                i += 1;
            }
        } else if arg.starts_with('-') {
            return error_output(
                "guide",
                Error::new(
                    Failure::Usage,
                    "cli.usage",
                    format!("unknown flag \"{arg}\" for rendom guide"),
                    "use `rendom guide [section|topic] [--picture [FILE]] [--json]`",
                ),
                json_mode,
            );
        } else if topic_arg.is_none() {
            topic_arg = Some(arg);
        } else if want_picture && picture_out.is_none() {
            picture_out = Some(arg);
        } else {
            return error_output(
                "guide",
                Error::new(
                    Failure::Usage,
                    "cli.usage",
                    format!("expected one section or topic name, got \"{}\"", args.join(" ")),
                    "use `rendom guide <section|topic>` or `rendom guide find <words>`",
                ),
                json_mode,
            );
        }
        i += 1;
    }

    let Some(asked) = topic_arg else {
        return error_output(
            "guide",
            Error::new(
                Failure::Usage,
                "cli.usage",
                "--picture requires a topic name",
                "use `rendom guide <topic> --picture [FILE]`",
            ),
            json_mode,
        );
    };

    if let Some(sec) = SECTIONS.iter().find(|s| s.name == asked) {
        if want_picture {
            return error_output(
                "guide",
                Error::new(
                    Failure::Usage,
                    "cli.usage",
                    format!("\"{asked}\" is a section, not a topic; --picture requires a topic name"),
                    format!("run `rendom guide {asked}` to list its topics"),
                ),
                json_mode,
            );
        }
        return section_view(sec, json_mode);
    }

    let Some(topic) = TOPICS.iter().find(|t| t.name == asked) else {
        let near = nearest_from(
            asked,
            SECTIONS
                .iter()
                .map(|s| s.name)
                .chain(TOPICS.iter().map(|t| t.name)),
            3,
        );
        return error_output(
            "guide",
            Error::new(
                Failure::NotFound,
                "cli.unknown_topic",
                format!("no guide section or topic \"{asked}\""),
                format!(
                    "nearest names: {}; run `rendom guide` for sections or `rendom guide find {asked}`",
                    near.join(", ")
                ),
            ),
            json_mode,
        );
    };

    if want_picture {
        return write_topic_picture(topic, picture_out, json_mode);
    }

    let rendered = render_markdown(topic.markdown);
    let related: Vec<&'static Command> = table::all()
        .into_iter()
        .filter(|c| c.topic == topic.name)
        .collect();

    if !json_mode {
        return Output::Text {
            text: rendered,
            exit: 0,
        };
    }

    let commands_json: Vec<String> = related.iter().map(|c| c.name()).collect();
    let data = json!({
        "topic": topic.name,
        "section": topic.section,
        "summary": topic.summary,
        "commands": commands_json,
        "has_picture": !topic.picture.is_empty(),
        "text": rendered,
    });
    Output::Json(Envelope {
        command: "guide".into(),
        result: Ok((data, vec![format!("rendom guide {}", topic.section)])),
    })
}

fn write_topic_picture(topic: &Topic, out_arg: Option<&str>, json_mode: bool) -> Output {
    let bytes = topic.picture;
    let file_name = out_arg
        .map(str::to_owned)
        .unwrap_or_else(|| format!("{}.png", topic.name));
    let path = std::path::Path::new(&file_name);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(err) = std::fs::create_dir_all(parent)
    {
        return error_output(
            "guide",
            Error::new(
                Failure::Engine,
                "output.io_error",
                format!("cannot create folder for \"{file_name}\": {err}"),
                "choose a writable path after --picture",
            ),
            json_mode,
        );
    }
    if let Err(err) = std::fs::write(path, bytes) {
        return error_output(
            "guide",
            Error::new(
                Failure::Engine,
                "output.io_error",
                format!("cannot write picture \"{file_name}\": {err}"),
                "choose a writable path after --picture",
            ),
            json_mode,
        );
    }
    let rendered = render_markdown(topic.markdown);
    if !json_mode {
        return Output::Text {
            text: format!("wrote {file_name} ({} bytes)\n\n{rendered}", bytes.len()),
            exit: 0,
        };
    }
    let data = json!({
        "topic": topic.name,
        "summary": topic.summary,
        "file": file_name,
        "bytes": bytes.len(),
        "text": rendered,
    });
    Output::Json(Envelope {
        command: "guide".into(),
        result: Ok((data, vec![format!("rendom guide {}", topic.name)])),
    })
}

/// Entry point for `rendom guide list [kind] [name]`.
pub fn run_list(args: &[String], json_mode: bool) -> Output {
    if let Some(flag) = args.iter().find(|a| a.starts_with('-')) {
        return error_output(
            "guide list",
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!("unknown flag \"{flag}\" for rendom guide list"),
                "use `rendom guide list [kind] [name] [--json]`",
            ),
            json_mode,
        );
    }
    if args.is_empty() {
        let mut text = String::new();
        writeln!(text, "LIVE LISTS (run `rendom guide list <kind> [name]`)").ok();
        writeln!(text).ok();
        for kind in LIST_KINDS {
            writeln!(text, "  {:<12} {}", kind.name, kind.summary).ok();
        }
        if !json_mode {
            return Output::Text { text, exit: 0 };
        }
        let items: Vec<Value> = LIST_KINDS
            .iter()
            .map(|k| json!({"name": k.name, "summary": k.summary}))
            .collect();
        return Output::Json(Envelope {
            command: "guide list".into(),
            result: Ok((
                json!({"kind": "lists", "items": items, "text": text}),
                vec!["rendom guide list materials".into()],
            )),
        });
    }
    // The name of a command has two words: `guide list errors scene set`.
    if args.len() > 2 && args[0] == "errors" {
        return run_list_detail("errors", &args[1..].join(" "), json_mode);
    }
    if args.len() > 2 {
        return error_output(
            "guide list",
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!(
                    "expected a list kind and optional item name, got \"{}\"",
                    args.join(" ")
                ),
                "use `rendom guide list <kind> [name]`",
            ),
            json_mode,
        );
    }

    let asked = args[0].as_str();
    if args.len() == 2 {
        return run_list_detail(asked, args[1].as_str(), json_mode);
    }

    let (text, items, next) = match asked {
        "commands" => list_commands(),
        "operators" => list_operators(),
        "materials" => list_materials(),
        "presets" => list_presets(),
        "pictures" => list_pictures(),
        "tables" => list_tables(),
        "stones" => list_stones(),
        "shapes" => list_shapes(),
        "classes" => list_classes(),
        "qualities" => list_qualities(),
        "errors" => list_errors(),
        _ => {
            let near = nearest_from(asked, LIST_KINDS.iter().map(|k| k.name), 3);
            return error_output(
                "guide list",
                Error::new(
                    Failure::NotFound,
                    "cli.unknown_list",
                    format!("no list kind \"{asked}\""),
                    format!(
                        "nearest list kinds: {}; run `rendom guide list` to see all",
                        near.join(", ")
                    ),
                ),
                json_mode,
            );
        }
    };

    if !json_mode {
        return Output::Text { text, exit: 0 };
    }
    Output::Json(Envelope {
        command: "guide list".into(),
        result: Ok((json!({"kind": asked, "items": items, "text": text}), next)),
    })
}

fn run_list_detail(kind: &str, name: &str, json_mode: bool) -> Output {
    let result = match kind {
        "commands" => return help_by_words(&[name.to_owned()], json_mode),
        "materials" => detail_material(name),
        "presets" => detail_preset(name),
        "pictures" => detail_picture(name),
        "operators" => detail_operator(name),
        "tables" => detail_table(name),
        "stones" => detail_stone(name),
        "shapes" => detail_shape(name),
        "classes" => detail_class(name),
        "qualities" => detail_quality(name),
        "errors" => detail_error(name),
        _ => {
            let near = nearest_from(kind, LIST_KINDS.iter().map(|k| k.name), 3);
            return error_output(
                "guide list",
                Error::new(
                    Failure::NotFound,
                    "cli.unknown_list",
                    format!("no list kind \"{kind}\""),
                    format!(
                        "nearest list kinds: {}; run `rendom guide list` to see all",
                        near.join(", ")
                    ),
                ),
                json_mode,
            );
        }
    };
    match result {
        Ok((text, item, next)) => {
            if !json_mode {
                Output::Text { text, exit: 0 }
            } else {
                Output::Json(Envelope {
                    command: "guide list".into(),
                    result: Ok((
                        json!({"kind": kind, "name": name, "item": item, "text": text}),
                        next,
                    )),
                })
            }
        }
        Err(err) => error_output("guide list", err, json_mode),
    }
}

/// Entry point for `rendom help [command...]`.
pub fn run_help(args: &[String], json_mode: bool) -> Output {
    if let Some(flag) = args.iter().find(|a| a.starts_with('-')) {
        return error_output(
            "help",
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!("unknown flag \"{flag}\" for rendom help"),
                "use `rendom help [command] [--json]`",
            ),
            json_mode,
        );
    }
    if args.is_empty() {
        return list_all_help(json_mode);
    }
    help_by_words(args, json_mode)
}

/// Renders help for a word sequence (exact command, subcommand group, section, or unknown -> exit 3).
pub fn help_by_words(words: &[String], json_mode: bool) -> Output {
    // `help "scene set"` means the same as `help scene set`.
    let refs: Vec<&str> = words.iter().flat_map(|word| word.split_whitespace()).collect();
    if let Some(cmd) = table::by_name(&refs) {
        return command_help(cmd, json_mode);
    }
    let group = table::under(&refs);
    if !group.is_empty() {
        let prefix = refs.join(" ");
        let mut text = String::new();
        writeln!(text, "Commands under `rendom {prefix}`:").ok();
        writeln!(text).ok();
        for cmd in &group {
            writeln!(text, "  rendom {:<18} {}", cmd.name(), cmd.summary).ok();
        }
        writeln!(text).ok();
        shared_help(&group, &mut text);
        writeln!(
            text,
            "Run `rendom help <command>` for arguments, example, and errors."
        )
        .ok();
        if !json_mode {
            return Output::Text { text, exit: 0 };
        }
        let items: Vec<Value> = group
            .iter()
            .map(|c| json!({"name": c.name(), "summary": c.summary, "usage": c.usage}))
            .collect();
        return Output::Json(Envelope {
            command: "help".into(),
            result: Ok((
                json!({"group": prefix, "commands": items, "text": text}),
                group
                    .first()
                    .map(|c| format!("rendom help {}", c.name()))
                    .into_iter()
                    .collect(),
            )),
        });
    }

    if refs.len() == 1
        && let Some(sec) = SECTIONS.iter().find(|s| s.name == refs[0])
    {
        return section_help(sec, json_mode);
    }

    let asked = refs.join(" ");
    let mut candidates: Vec<String> = table::all().into_iter().map(|c| c.name()).collect();
    candidates.extend(SECTIONS.iter().map(|s| s.name.to_owned()));
    let near = nearest_from(&asked, candidates.iter().map(String::as_str), 3);
    error_output(
        "help",
        Error::new(
            Failure::NotFound,
            "cli.unknown_command",
            format!("no command or section \"{asked}\""),
            format!(
                "nearest: {}; run `rendom help` to list commands by section",
                near.join(", ")
            ),
        ),
        json_mode,
    )
}

fn section_help(sec: &Section, json_mode: bool) -> Output {
    let cmds = commands_in_section(sec.name);
    let mut text = String::new();
    writeln!(text, "HELP: {} — {}", sec.name, sec.summary).ok();
    writeln!(text).ok();
    if cmds.is_empty() {
        writeln!(
            text,
            "  No dedicated commands in this section; configure via `rendom scene set` and `rendom table make`."
        )
        .ok();
        writeln!(text, "  Read the guide: `rendom guide {}`", sec.name).ok();
    } else {
        for cmd in &cmds {
            let gpu = if cmd.needs_gpu { " [GPU]" } else { "" };
            writeln!(text, "  {:<20} {}{}", cmd.name(), cmd.summary, gpu).ok();
        }
        writeln!(text).ok();
        writeln!(
            text,
            "Run `rendom help <command>` for flags and examples, or `rendom guide {}` for topics.",
            sec.name
        )
        .ok();
    }

    if !json_mode {
        return Output::Text { text, exit: 0 };
    }
    let items: Vec<Value> = cmds
        .iter()
        .map(|c| {
            json!({
                "name": c.name(),
                "topic": c.topic,
                "summary": c.summary,
                "usage": c.usage,
                "needs_gpu": c.needs_gpu,
            })
        })
        .collect();
    let mut next = vec![format!("rendom guide {}", sec.name)];
    if let Some(first) = cmds.first() {
        next.insert(0, format!("rendom help {}", first.name()));
    }
    Output::Json(Envelope {
        command: "help".into(),
        result: Ok((
            json!({
                "section": sec.name,
                "summary": sec.summary,
                "commands": items,
                "text": text,
            }),
            next,
        )),
    })
}

/// Renders full help for one registered command (arguments with unit & default, example, errors, next).
/// Flags and errors that all commands which change a scene or a clock have in common. They are
/// said once, in the help of the noun.
const SHARED_FLAGS: [&str; 6] = ["--by", "--base-rev", "--expect-rev", "--dry-run", "--scene", "--time"];
const SHARED_ERRORS: [&str; 6] = [
    "cli.no_name",
    "scene.not_found",
    "scene.conflict",
    "scene.rev_conflict",
    "scene.held",
    "scene.locked",
];

/// The errors of a command alone, and the names of the flags that it shares with others.
fn own_and_shared(cmd: &Command) -> (Vec<&'static table::ErrorDoc>, Vec<&'static str>) {
    let changes = ["scene", "clock"].contains(&cmd.path[0]) && cmd.args.iter().any(|arg| arg.name == "--by");
    if !changes {
        return (cmd.errors.iter().collect(), Vec::new());
    }
    let own = cmd.errors.iter().filter(|error| !SHARED_ERRORS.contains(&error.code));
    let shared = cmd.args.iter().map(|arg| arg.name).filter(|name| SHARED_FLAGS.contains(name));
    (own.collect(), shared.collect())
}

/// What the commands of one noun share, once.
fn shared_help(group: &[&'static Command], text: &mut String) {
    let changing: Vec<&&Command> = group.iter().filter(|cmd| !own_and_shared(cmd).1.is_empty()).collect();
    if changing.len() < 2 {
        return;
    }
    writeln!(text, "FLAGS OF EVERY CHANGE").ok();
    for name in SHARED_FLAGS {
        if let Some(arg) = changing.iter().flat_map(|cmd| cmd.args).find(|arg| arg.name == name) {
            let label = format!("{} {}", arg.name, arg.value);
            writeln!(text, "  {label:<17} {} (default: {})", arg.about, arg.default).ok();
        }
    }
    writeln!(text).ok();
    writeln!(text, "ERRORS OF EVERY CHANGE").ok();
    for code in SHARED_ERRORS {
        if let Some(error) = changing.iter().flat_map(|cmd| cmd.errors).find(|error| error.code == code) {
            writeln!(text, "  {code:<20} exit {}  {}", error.failure.exit_code(), error.when).ok();
        }
    }
    writeln!(text).ok();
}

pub fn command_help(cmd: &Command, json_mode: bool) -> Output {
    let name = cmd.name();
    let mut text = String::new();
    writeln!(text, "rendom {name} - {}", cmd.summary).ok();
    writeln!(text).ok();
    writeln!(text, "USAGE").ok();
    writeln!(text, "  {}", cmd.usage).ok();
    writeln!(text).ok();
    writeln!(text, "ARGUMENTS").ok();
    if cmd.args.is_empty() {
        writeln!(text, "  (none)").ok();
    } else {
        let shared: Vec<&str> = own_and_shared(cmd).1;
        if !shared.is_empty() {
            writeln!(text, "  {}", shared.join(" ")).ok();
            writeln!(text, "    the same in every command: rendom help {}", cmd.path[0]).ok();
        }
        for arg in cmd.args.iter().filter(|arg| !shared.contains(&arg.name)) {
            let req = if arg.required { "required" } else { "optional" };
            let label = if arg.value.is_empty() {
                arg.name.to_owned()
            } else {
                format!("{} {}", arg.name, arg.value)
            };
            writeln!(text, "  {label} ({req})").ok();
            writeln!(text, "    unit: {} | default: {}", arg.unit, arg.default).ok();
            writeln!(text, "    {}", arg.about).ok();
        }
    }
    writeln!(text).ok();
    if name == "clock import" {
        writeln!(
            text,
            "  Take JSON keys: characters, character_start_times_seconds, character_end_times_seconds."
        )
        .ok();
        writeln!(text).ok();
    } else if name == "clock retake" {
        writeln!(text, "  Also reports data.scene_faults when moved strikes break a scene.").ok();
        writeln!(text).ok();
    }
    let gpu_note = if cmd.example.needs_gpu {
        " (needs GPU card)"
    } else {
        ""
    };
    writeln!(text, "EXAMPLE{gpu_note}").ok();
    writeln!(text, "  {}", cmd.example.command).ok();
    writeln!(text, "  -> {}", cmd.example.expect).ok();
    writeln!(text).ok();
    writeln!(text, "ERRORS").ok();
    let (own, _) = own_and_shared(cmd);
    if own.len() < cmd.errors.len() {
        writeln!(text, "  those of every change: rendom help {}", cmd.path[0]).ok();
    }
    for err in own {
        writeln!(
            text,
            "  {:<24} exit {}  {}",
            err.code,
            err.failure.exit_code(),
            err.when
        )
        .ok();
    }
    writeln!(text).ok();
    writeln!(text, "NEXT").ok();
    writeln!(text, "  {}", cmd.next).ok();

    if !json_mode {
        return Output::Text { text, exit: 0 };
    }

    let args_json: Vec<Value> = cmd
        .args
        .iter()
        .map(|a| {
            json!({
                "name": a.name,
                "value": a.value,
                "required": a.required,
                "unit": a.unit,
                "default": a.default,
                "about": a.about,
            })
        })
        .collect();
    let errors_json: Vec<Value> = cmd
        .errors
        .iter()
        .map(|e| {
            json!({
                "code": e.code,
                "exit": e.failure.exit_code(),
                "when": e.when,
            })
        })
        .collect();
    let data = json!({
        "name": name,
        "topic": cmd.topic,
        "summary": cmd.summary,
        "usage": cmd.usage,
        "needs_gpu": cmd.needs_gpu,
        "args": args_json,
        "example": {
            "command": cmd.example.command,
            "needs_gpu": cmd.example.needs_gpu,
            "expect": cmd.example.expect,
        },
        "errors": errors_json,
        "next": cmd.next,
        "text": text,
    });
    Output::Json(Envelope {
        command: "help".into(),
        result: Ok((data, vec![format!("rendom guide {}", cmd.topic)])),
    })
}

fn format_command_names(cmds: &[&'static Command]) -> String {
    let mut order: Vec<&str> = Vec::new();
    let mut by_noun: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    for &cmd in cmds {
        let noun = cmd.path[0];
        if !by_noun.contains_key(noun) {
            order.push(noun);
        }
        let rest = if cmd.path.len() > 1 {
            cmd.path[1..].join(" ")
        } else {
            String::new()
        };
        by_noun.entry(noun).or_default().push(rest);
    }
    let mut parts = Vec::with_capacity(order.len());
    for noun in order {
        let verbs = &by_noun[noun];
        if verbs.len() == 1 {
            if verbs[0].is_empty() {
                parts.push(noun.to_owned());
            } else {
                parts.push(format!("{noun} {}", verbs[0]));
            }
        } else {
            let clean: Vec<&str> = verbs
                .iter()
                .map(|v| if v.is_empty() { "(run)" } else { v.as_str() })
                .collect();
            parts.push(format!("{noun} ({})", clean.join(", ")));
        }
    }
    parts.join(", ")
}

fn list_all_help(json_mode: bool) -> Output {
    let commands = table::all();
    let mut text = String::new();
    writeln!(
        text,
        "RENDOM COMMANDS BY SECTION — run `rendom help <section>` or `rendom help <command>`"
    )
    .ok();
    writeln!(text).ok();
    let mut sections_json = Vec::new();
    let mut config_only = Vec::new();
    for sec in SECTIONS {
        let cmds = commands_in_section(sec.name);
        let cmd_names: Vec<String> = cmds.iter().map(|c| c.name()).collect();
        sections_json.push(json!({
            "name": sec.name,
            "summary": sec.summary,
            "commands": cmd_names,
        }));
        if cmds.is_empty() {
            config_only.push(sec.name);
        } else {
            writeln!(text, "  {:<9} {}", sec.name, format_command_names(&cmds)).ok();
        }
    }
    writeln!(text).ok();
    if !config_only.is_empty() {
        writeln!(
            text,
            "Config/recipe sections ({}): see `rendom guide <section>`.",
            config_only.join(", ")
        )
        .ok();
    }
    writeln!(
        text,
        "Run `rendom help <section>` for one-line descriptions, or `rendom help <command>` for flags and examples."
    )
    .ok();
    writeln!(
        text,
        "Agent skill: `rendom skill` (print) or `rendom skill install --to DIR` (install)."
    )
    .ok();

    if !json_mode {
        return Output::Text { text, exit: 0 };
    }
    let items: Vec<Value> = commands
        .iter()
        .map(|c| {
            json!({
                "name": c.name(),
                "topic": c.topic,
                "section": section_of_topic(c.topic).unwrap_or("begin"),
                "summary": c.summary,
                "usage": c.usage,
                "needs_gpu": c.needs_gpu,
            })
        })
        .collect();
    Output::Json(Envelope {
        command: "help".into(),
        result: Ok((
            json!({"sections": sections_json, "commands": items, "text": text}),
            vec![
                "rendom help watching".into(),
                "rendom help frame".into(),
                "rendom guide".into(),
            ],
        )),
    })
}

fn list_commands() -> (String, Value, Vec<String>) {
    let commands = table::all();
    let mut text = String::new();
    writeln!(text, "COMMANDS ({}) — run `rendom <command>`", commands.len()).ok();
    writeln!(text).ok();
    let mut grouped: BTreeMap<&str, Vec<&'static Command>> = BTreeMap::new();
    for &cmd in &commands {
        grouped.entry(cmd.path[0]).or_default().push(cmd);
    }
    for (noun, group) in &grouped {
        if group.len() <= 3 {
            for &cmd in group {
                let gpu = if cmd.needs_gpu { " [GPU]" } else { "" };
                writeln!(text, "{} [{}] {}{}", cmd.name(), cmd.topic, cmd.summary, gpu).ok();
            }
        } else {
            let verbs: Vec<String> = group
                .iter()
                .map(|c| {
                    let tail = if c.path.len() > 1 {
                        c.path[1..].join(" ")
                    } else {
                        "(run)".into()
                    };
                    if c.needs_gpu { format!("{tail}*") } else { tail }
                })
                .collect();
            writeln!(text, "{noun}: {}  (`rendom help {noun}`)", verbs.join(" | ")).ok();
        }
    }
    writeln!(text, "\n* = uses GPU.").ok();
    let items: Vec<Value> = commands
        .iter()
        .map(|c| {
            json!({
                "name": c.name(),
                "topic": c.topic,
                "summary": c.summary,
                "usage": c.usage,
                "needs_gpu": c.needs_gpu,
                "example": {
                    "command": c.example.command,
                    "needs_gpu": c.example.needs_gpu,
                    "expect": c.example.expect,
                },
            })
        })
        .collect();
    (text, Value::Array(items), vec!["rendom help frame".into()])
}

fn list_operators() -> (String, Value, Vec<String>) {
    let ops = engine_operators();
    let mut text = String::new();
    writeln!(
        text,
        "MOTION OPERATORS ({}) — run `rendom guide list operators <name>` for knobs",
        ops.len()
    )
    .ok();
    writeln!(text).ok();
    let mut items = Vec::with_capacity(ops.len());
    for op in &ops {
        let knobs: Vec<&str> = op.knobs.iter().map(|k| k.name.as_ref()).collect();
        writeln!(
            text,
            "  {:<10} {} ({})",
            op.name,
            op.about,
            knobs.join(", ")
        )
        .ok();
        let params_json: Vec<Value> = op
            .knobs
            .iter()
            .map(|knob| {
                let kind = op.parameters.iter().find(|(n, _)| n.as_str() == knob.name);
                json!({
                    "name": knob.name,
                    "kind": kind.map(|(_, kind)| param_kind_name(*kind)),
                    "unit": knob.unit,
                    "range": knob.allowed(),
                    "default": knob.default,
                    "see": knob.see,
                    "fine": knob.fine,
                })
            })
            .collect();
        items.push(json!({
            "name": op.name.as_str(),
            "about": op.about,
            "parameters": params_json,
        }));
    }
    writeln!(text).ok();
    writeln!(
        text,
        "Raw scene JSON graphs also support `extra`, `inputs`, and static columns (`anchor_place`, `anchor_turn`, `pattern_offset`, `rest_radius`)."
    )
    .ok();
    (
        text,
        Value::Array(items),
        vec![
            "rendom guide list operators arrival".into(),
            "rendom guide motions".into(),
        ],
    )
}

fn detail_operator(name: &str) -> Result<(String, Value, Vec<String>), Error> {
    let ops = engine_operators();
    let Some(op) = ops.iter().find(|o| o.name.as_str() == name) else {
        let near = nearest_from(name, ops.iter().map(|o| o.name.as_str()), 3);
        return Err(Error::new(
            Failure::NotFound,
            "cli.unknown_item",
            format!("no built-in operator \"{name}\""),
            format!(
                "nearest operators: {}; run `rendom guide list operators` to see all",
                near.join(", ")
            ),
        ));
    };
    let mut text = String::new();
    writeln!(text, "operator: {} - {}", op.name, op.about).ok();
    writeln!(text).ok();
    writeln!(text, "KNOBS (omitted knobs use their default)").ok();
    // Primary knobs first, fine tuning after them.
    let ordered: Vec<_> = op
        .knobs
        .iter()
        .filter(|k| !k.fine)
        .chain(op.knobs.iter().filter(|k| k.fine))
        .collect();
    let mut params_json = Vec::with_capacity(ordered.len());
    for knob in ordered {
        let default = knob
            .default
            .as_ref()
            .map_or("required".to_owned(), |value| value.to_string());
        let tier = if knob.fine { " (fine tuning)" } else { "" };
        writeln!(
            text,
            "  {:<10} {:<24} default: {:<14} {}{}",
            knob.name,
            knob.allowed(),
            default,
            knob.see,
            tier
        )
        .ok();
        let kind = op.parameters.iter().find(|(n, _)| n.as_str() == knob.name);
        params_json.push(json!({
            "name": knob.name,
            "kind": kind.map(|(_, kind)| param_kind_name(*kind)),
            "unit": knob.unit,
            "range": knob.allowed(),
            "default": knob.default,
            "see": knob.see,
            "fine": knob.fine,
        }));
    }
    let reads: Vec<String> = op
        .reads
        .iter()
        .map(|p| format!("{}: {:?}", p.name, p.kind).to_lowercase())
        .collect();
    let writes: Vec<String> = op
        .writes
        .iter()
        .map(|p| format!("{}: {:?}", p.name, p.kind).to_lowercase())
        .collect();
    writeln!(text).ok();
    writeln!(text, "  reads:  {}", reads.join(", ")).ok();
    writeln!(text, "  writes: {}", writes.join(", ")).ok();
    let item = json!({
        "name": op.name.as_str(),
        "about": op.about,
        "parameters": params_json,
        "reads": reads,
        "writes": writes,
    });
    Ok((text, item, vec!["rendom guide motions".into()]))
}

fn find_look_kind(asked: &str) -> Option<&'static LookKind> {
    LOOK_KINDS.iter().find(|k| {
        k.name == asked
            || k.name
                .split_once('.')
                .is_some_and(|(_, short)| short == asked)
    })
}

fn list_materials() -> (String, Value, Vec<String>) {
    let mut text = String::new();
    writeln!(
        text,
        "MATERIALS, LIGHTS, SKY, FOG, AND FINISH ({}) — run `rendom guide list materials <name>` for knobs",
        LOOK_KINDS.len()
    )
    .ok();
    writeln!(text).ok();
    let mut items = Vec::with_capacity(LOOK_KINDS.len());
    for k in &LOOK_KINDS {
        let first = if k.first.is_empty() {
            String::new()
        } else {
            format!(" [{}]", k.first.join(", "))
        };
        writeln!(text, "  {:<16} {}{}", k.name, k.about, first).ok();
        items.push(json!({
            "name": k.name,
            "about": k.about,
            "first": k.first,
        }));
    }
    (
        text,
        Value::Array(items),
        vec![
            "rendom guide list materials slate".into(),
            "rendom guide materials".into(),
        ],
    )
}

fn detail_material(asked: &str) -> Result<(String, Value, Vec<String>), Error> {
    let Some(k) = find_look_kind(asked) else {
        let near = nearest_from(asked, LOOK_KINDS.iter().map(|k| k.name), 3);
        return Err(Error::new(
            Failure::NotFound,
            "cli.unknown_item",
            format!("no look kind \"{asked}\""),
            format!(
                "nearest look kinds: {}; run `rendom guide list materials` to see all",
                near.join(", ")
            ),
        ));
    };
    let knobs = look_knobs(k.name);
    let mut text = String::new();
    writeln!(text, "{} - {}", k.name, k.about).ok();
    if knobs.is_empty() {
        writeln!(
            text,
            "  Uses a custom Slang file (`\"surface\": \"file.slang\"`) and optional `\"values\"`."
        )
        .ok();
    } else {
        let primary_count = knobs.iter().filter(|knob| !knob.fine).count();
        writeln!(text).ok();
        if primary_count > 0 {
            writeln!(text, "MAIN KNOBS").ok();
        }
        let mut in_fine = false;
        for knob in &knobs {
            let primary = !knob.fine;
            if primary_count > 0 && !primary && !in_fine {
                in_fine = true;
                writeln!(text).ok();
                writeln!(text, "FINE TUNING").ok();
            }
            let range = format_knob_range(&knob.range);
            let default = knob
                .default
                .as_ref()
                .map_or_else(|| "none".to_owned(), ToString::to_string);
            writeln!(
                text,
                "  {}: {}, {}, default {} — {}",
                knob.name, knob.unit, range, default, knob.see
            )
            .ok();
        }
    }

    let params_json: Vec<Value> = knobs
        .iter()
        .map(|knob| {
            json!({
                "name": knob.name,
                "unit": knob.unit,
                "range": format_knob_range(&knob.range),
                "default": knob.default.as_ref().map_or_else(|| "none".to_owned(), ToString::to_string),
                "meaning": knob.see,
                "primary": !knob.fine,
            })
        })
        .collect();
    let item = json!({
        "name": k.name,
        "about": k.about,
        "first": k.first,
        "parameters": params_json,
    });
    Ok((text, item, vec!["rendom guide materials".into()]))
}

fn format_knob_range(range: &rendom_core::Range) -> String {
    match range {
        rendom_core::Range::Numbers([a, b]) => format!("{a} to {b}"),
        rendom_core::Range::Words(words) => words.iter().map(AsRef::as_ref).collect::<Vec<_>>().join(" | "),
        rendom_core::Range::Open => "any".to_owned(),
    }
}

fn list_presets() -> (String, Value, Vec<String>) {
    let presets = rendom_shading::presets::PRESETS;
    let mut text = String::new();
    writeln!(
        text,
        "PRESETS ({}) — use \"preset\": \"<name>\" in looks; run `rendom guide list presets <name>` for values",
        presets.len()
    )
    .ok();
    writeln!(text).ok();
    let mut items = Vec::with_capacity(presets.len());
    for p in presets {
        writeln!(text, "  {:<16} {:<16} {}", p.name, p.kind, p.about).ok();
        items.push(json!({
            "name": p.name,
            "kind": p.kind,
            "category": p.category,
            "about": p.about,
            "values": p.values_json(),
        }));
    }
    (
        text,
        Value::Array(items),
        vec![
            "rendom guide list presets wet_slate".into(),
            "rendom guide materials".into(),
        ],
    )
}

fn detail_preset(asked: &str) -> Result<(String, Value, Vec<String>), Error> {
    let Some(p) = rendom_shading::presets::find(asked) else {
        let near = rendom_shading::presets::nearest(asked, 3);
        return Err(Error::new(
            Failure::NotFound,
            "cli.unknown_item",
            format!("no preset \"{asked}\""),
            format!(
                "nearest presets: {}; run `rendom guide list presets` to see all",
                near.join(", ")
            ),
        ));
    };
    let mut text = String::new();
    writeln!(text, "preset: {} ({}) - {}", p.name, p.kind, p.about).ok();
    writeln!(text).ok();
    writeln!(text, "VALUES (override any of them beside \"preset\" or under \"values\")").ok();
    for &(k, v) in p.values {
        writeln!(text, "  {:<16} {}", k, v.to_json()).ok();
    }
    writeln!(text).ok();
    writeln!(
        text,
        "Example: {{\"preset\": \"{}\", \"values\": {{}}}}",
        p.name
    )
    .ok();
    let item = json!({
        "name": p.name,
        "kind": p.kind,
        "category": p.category,
        "about": p.about,
        "values": p.values_json(),
    });
    Ok((
        text,
        item,
        vec![
            format!("rendom guide list materials {}", p.kind),
            "rendom guide sheets".into(),
        ],
    ))
}

fn list_pictures() -> (String, Value, Vec<String>) {
    let mut text = format!(
        "STYLES FOR film.picture ({}) — run `rendom guide list pictures <name>` for knobs\n\n",
        STYLES.len()
    );
    let mut items = Vec::new();
    for style in &STYLES {
        writeln!(text, "  {:<12} {}", style.name, style.about).ok();
        items.push(json!({"name": style.name, "about": style.about}));
    }
    let next = ["rendom guide list pictures wash", "rendom guide pictures"];
    (text, Value::Array(items), next.map(String::from).to_vec())
}

fn detail_picture(asked: &str) -> Result<(String, Value, Vec<String>), Error> {
    let Some(style) = STYLES.iter().find(|style| style.name == asked) else {
        let near = nearest_from(asked, STYLES.iter().map(|style| style.name), 3);
        return Err(Error::new(
            Failure::NotFound,
            "cli.unknown_item",
            format!("no style \"{asked}\""),
            format!(
                "nearest styles: {}; run `rendom guide list pictures` to see all",
                near.join(", ")
            ),
        ));
    };
    let mut text = format!("{} - {}\n\nMAIN KNOBS\n", style.name, style.about);
    let mut rows = Vec::new();
    for fine in [false, true] {
        if fine {
            text += "\nFINE TUNING\n";
        }
        for knob in style.knobs.iter().filter(|knob| knob.fine == fine) {
            let default = style.default_of(knob);
            let shown = default.as_ref().map_or("none".into(), |d| d.to_string());
            let (name, allowed, see) = (&knob.name, knob.allowed(), &knob.see);
            writeln!(text, "  {name}: {allowed}, default {shown} — {see}").ok();
            rows.push(json!({
                "name": name,
                "unit": knob.unit,
                "range": knob.range,
                "default": default,
                "meaning": see,
                "primary": !fine,
            }));
        }
    }
    let item = json!({"name": style.name, "about": style.about, "parameters": rows});
    Ok((text, item, vec!["rendom guide pictures".into()]))
}

fn list_tables() -> (String, Value, Vec<String>) {
    let mut text = String::from("BUILT-IN TABLES — run `rendom guide list tables <name>` for knobs\n\n");
    let mut items = Vec::new();
    for table in &rendom_parts::BUILTINS {
        writeln!(text, "  {:<12} {}", table.name, table.about).ok();
        items.push(json!({"name": table.name, "about": table.about}));
    }
    for (name, about, _) in makers() {
        writeln!(text, "  {name:<12} {about}").ok();
        items.push(json!({"name": name, "about": about}));
    }
    let next = ["rendom guide list tables wall", "rendom help table make"];
    (text, Value::Array(items), next.map(String::from).to_vec())
}

/// Makers that need another thing: name, what they do, and their knobs.
pub(crate) fn makers() -> [(&'static str, &'static str, Vec<Knob>); 2] {
    [
        (
            "lie",
            "Small things on the surface of another thing: table make NAME --builtin scatter with.on=THING",
            rendom_motion::scatter::knobs(),
        ),
        (
            "break",
            "A thing falls into parts that fit exactly: scene motion add NAME break at=T KNOB=VALUE",
            rendom_motion::fracture::knobs(),
        ),
    ]
}

fn detail_table(asked: &str) -> Result<(String, Value, Vec<String>), Error> {
    let (name, about, set, knobs) = match makers().into_iter().find(|(name, ..)| *name == asked) {
        Some((name, about, knobs)) => (name, about, if name == "break" { "KNOB=VALUE" } else { "with.KNOB=VALUE" }, knobs),
        None => {
            let table = rendom_parts::Builtin::named(asked)
                .map_err(|error| Error { code: "cli.unknown_item".into(), ..error })?;
            (table.name, table.about, "with.KNOB=VALUE", table.knobs())
        }
    };
    let mut text = format!("{name} - {about}\n\nKNOBS, set with {set}\n");
    let mut rows = Vec::new();
    for knob in knobs {
        let default = knob.default.as_ref().map_or("none".into(), |default| default.to_string());
        let tier = if knob.fine { " (fine tuning)" } else { "" };
        writeln!(text, "  {}: {}, default {default} — {}{tier}", knob.name, knob.allowed(), knob.see).ok();
        rows.push(json!({
            "name": knob.name, "unit": knob.unit, "range": knob.range, "default": knob.default,
            "meaning": knob.see, "primary": !knob.fine,
        }));
    }
    let item = json!({"name": name, "about": about, "parameters": rows});
    Ok((text, item, vec!["rendom help table make".into()]))
}

fn list_stones() -> (String, Value, Vec<String>) {
    let mut text = String::from("STONES — in \"build\": {\"shapes\": [{\"stone\": \"corbel\"}]}; run `rendom guide list stones <name>` for knobs\n\n");
    let mut items = Vec::new();
    for stone in &rendom_parts::STONES {
        writeln!(text, "  {:<12} {}", stone.name, stone.about).ok();
        items.push(json!({"name": stone.name, "about": stone.about}));
    }
    let next = ["rendom guide list stones corbel", "rendom guide list tables window_frame", "rendom guide parts"];
    (text, Value::Array(items), next.map(String::from).to_vec())
}

fn detail_stone(asked: &str) -> Result<(String, Value, Vec<String>), Error> {
    let stone = rendom_parts::Mason::named(asked)
        .map_err(|error| Error { code: "cli.unknown_item".into(), ..error })?;
    let mut text = format!("{} - {}\n\nKNOBS, beside \"stone\"\n", stone.name, stone.about);
    let mut rows = Vec::new();
    for knob in stone.knobs() {
        let default = knob.default.as_ref().map_or("none".into(), |default| default.to_string());
        writeln!(text, "  {}: {}, default {default} — {}", knob.name, knob.allowed(), knob.see).ok();
        rows.push(json!({
            "name": knob.name, "unit": knob.unit, "range": knob.range, "default": knob.default,
            "meaning": knob.see, "primary": !knob.fine,
        }));
    }
    text += "\nEDGES, if they differ from those of the material\n";
    for (name, see) in rendom_parts::EDGES {
        writeln!(text, "  {name}: {see}").ok();
        rows.push(json!({"name": name, "default": null, "meaning": see, "primary": false}));
    }
    let item = json!({"name": stone.name, "about": stone.about, "parameters": rows});
    Ok((text, item, vec!["rendom guide parts".into()]))
}

fn list_shapes() -> (String, Value, Vec<String>) {
    let mut text = String::from(
        "For trees use `rendom model tree` (`guide grow`), for ground `rendom model land` (`guide land`), for people `guide making` / `guide walk`; shapes are for buildings and small things.\nSHAPES — in \"build\": {\"kind\": \"field\", \"shape\": \"rock\", \"set\": {...}} (bake solid ones with `rendom bake form`); run `rendom guide list shapes <name>` for values\n\n",
    );
    let mut items = Vec::new();
    for shape in rendom_kit::shapes() {
        writeln!(text, "  {:<12} {}", shape.name, shape.about).ok();
        items.push(json!({"name": shape.name, "about": shape.about}));
    }
    let next = ["rendom guide list shapes rock", "rendom guide shapes"];
    (text, Value::Array(items), next.map(String::from).to_vec())
}

fn detail_shape(asked: &str) -> Result<(String, Value, Vec<String>), Error> {
    let shapes = rendom_kit::shapes();
    let Some(shape) = shapes.iter().find(|shape| shape.name.as_str() == asked) else {
        let near = nearest_from(asked, shapes.iter().map(|shape| shape.name.as_str()), 3);
        return Err(Error::new(
            Failure::NotFound,
            "cli.unknown_item",
            format!("no shape \"{asked}\""),
            format!("nearest shapes: {}; run `rendom guide list shapes` to see all", near.join(", ")),
        ));
    };
    let mut text = format!("{} - {}\n\nVALUES, in \"set\", or moved by a track NAME.VALUE\n", shape.name, shape.about);
    let mut rows = Vec::new();
    for knob in &shape.values {
        let default = knob.default.as_ref().map_or("none".into(), |default| default.to_string());
        writeln!(text, "  {}: {}, default {default} — {}", knob.name, knob.allowed(), knob.see).ok();
        rows.push(json!({
            "name": knob.name, "unit": knob.unit, "range": knob.range, "default": knob.default,
            "meaning": knob.see, "primary": !knob.fine,
        }));
    }
    let item = json!({"name": shape.name, "about": shape.about, "parameters": rows});
    Ok((text, item, vec!["rendom guide shapes".into()]))
}

fn list_classes() -> (String, Value, Vec<String>) {
    let mut text = String::new();
    writeln!(
        text,
        "SIZE CLASSES ({}, real metres) — run `rendom guide list classes <name>` for details",
        CLASSES.len()
    )
    .ok();
    writeln!(text).ok();
    writeln!(
        text,
        "  {:<16} {:<12} {:<16} {:<16} {}",
        "CLASS", "ALIAS", "HEIGHT (m)", "LONGEST SIDE (m)", "NOTES"
    )
    .ok();

    let mut items = Vec::with_capacity(CLASSES.len());
    for cls in CLASSES {
        let alias = cls.alias.unwrap_or("-");
        let height = format_range(cls.height);
        let side = format_range(cls.side);
        let mut notes = Vec::new();
        if cls.is_reference {
            notes.push("reference");
        }
        if cls.needs_reason {
            notes.push("requires size_reason");
        }
        writeln!(
            text,
            "  {:<16} {:<12} {:<16} {:<16} {}",
            cls.name,
            alias,
            height,
            side,
            notes.join(", ")
        )
        .ok();
        items.push(json!({
            "name": cls.name,
            "alias": cls.alias,
            "height_m": cls.height.map(|(lo, hi)| [lo, hi]),
            "side_m": cls.side.map(|(lo, hi)| [lo, hi]),
            "needs_reason": cls.needs_reason,
            "is_reference": cls.is_reference,
        }));
    }
    writeln!(text).ok();
    writeln!(
        text,
        "Note: outside its range a thing needs size_reason; without it rendom scene check, every scene command that changes something, and drawing a scene with relations refuse it (size.outside_class). Only a scene in plain form is drawn without this check."
    )
    .ok();
    (text, Value::Array(items), vec!["rendom guide sizes".into()])
}

fn detail_class(name: &str) -> Result<(String, Value, Vec<String>), Error> {
    let Some(cls) = CLASSES
        .iter()
        .find(|c| c.name == name || c.alias == Some(name))
    else {
        let near = nearest_from(name, CLASSES.iter().map(|c| c.name), 3);
        return Err(Error::new(
            Failure::NotFound,
            "cli.unknown_item",
            format!("no size class \"{name}\""),
            format!(
                "nearest classes: {}; run `rendom guide list classes` to see all",
                near.join(", ")
            ),
        ));
    };
    let mut text = String::new();
    writeln!(text, "size class: {}", cls.name).ok();
    if let Some(alias) = cls.alias {
        writeln!(text, "  alias:        {alias}").ok();
    }
    writeln!(text, "  height (m):   {}", format_range(cls.height)).ok();
    writeln!(text, "  longest side: {} m, of width, depth and height", format_range(cls.side)).ok();
    writeln!(text, "  reference:    {}", cls.is_reference).ok();
    writeln!(
        text,
        "  size_reason:  {}",
        if cls.needs_reason {
            "required"
        } else {
            "optional (needed outside range)"
        }
    )
    .ok();
    writeln!(
        text,
        "  enforced:     outside its range a thing needs size_reason; without it rendom scene check, every scene command that changes something, and drawing a scene with relations refuse it (size.outside_class). Only a scene in plain form is drawn without this check."
    )
    .ok();
    let item = json!({
        "name": cls.name,
        "alias": cls.alias,
        "height_m": cls.height.map(|(lo, hi)| [lo, hi]),
        "side_m": cls.side.map(|(lo, hi)| [lo, hi]),
        "needs_reason": cls.needs_reason,
        "is_reference": cls.is_reference,
    });
    Ok((text, item, vec!["rendom guide sizes".into()]))
}

fn list_qualities() -> (String, Value, Vec<String>) {
    let mut text = String::new();
    writeln!(
        text,
        "RENDER QUALITIES ({}, default: {}) — run `rendom guide list qualities <name>` for details",
        Quality::NAMES.len(),
        Quality::DEFAULT
    )
    .ok();
    writeln!(text).ok();
    writeln!(
        text,
        "  {:<10} {:<12} {:<10} {:<12} {:<9} {}",
        "NAME", "SIZE (px)", "SAMPLES", "FORMAT", "DENOISE", "DEFAULT"
    )
    .ok();

    let mut items = Vec::with_capacity(Quality::NAMES.len());
    for name in Quality::NAMES {
        let q = Quality::named(name).expect("Quality::NAMES entries are valid");
        let is_default = name == Quality::DEFAULT;
        let fmt = file_format_name(q.file);
        let size_str = format!("{}x{}", q.size[0], q.size[1]);
        writeln!(
            text,
            "  {:<10} {:<12} {:<10} {:<12} {:<9} {}",
            name,
            size_str,
            q.samples,
            fmt,
            q.denoise,
            if is_default { "yes" } else { "no" }
        )
        .ok();
        items.push(json!({
            "name": name,
            "default": is_default,
            "size": q.size,
            "samples": q.samples,
            "half_size": q.half_size,
            "denoise": q.denoise,
            "file": fmt,
        }));
    }
    (
        text,
        Value::Array(items),
        vec!["rendom guide rendering".into(), "rendom help frame".into()],
    )
}

fn detail_quality(name: &str) -> Result<(String, Value, Vec<String>), Error> {
    let Ok(q) = Quality::named(name) else {
        let near = nearest_from(name, Quality::NAMES.iter().copied(), 3);
        return Err(Error::new(
            Failure::NotFound,
            "cli.unknown_item",
            format!("no quality \"{name}\""),
            format!(
                "nearest qualities: {}; run `rendom guide list qualities` to see all",
                near.join(", ")
            ),
        ));
    };
    let is_default = name == Quality::DEFAULT;
    let fmt = file_format_name(q.file);
    let mut text = String::new();
    writeln!(
        text,
        "quality: {name}{}",
        if is_default { " (default)" } else { "" }
    )
    .ok();
    writeln!(text, "  size:     {}x{} px", q.size[0], q.size[1]).ok();
    writeln!(text, "  samples:  {} per pixel", q.samples).ok();
    writeln!(text, "  format:   {fmt} (.png)").ok();
    writeln!(text, "  denoise:  {}", q.denoise).ok();
    let item = json!({
        "name": name,
        "default": is_default,
        "size": q.size,
        "samples": q.samples,
        "half_size": q.half_size,
        "denoise": q.denoise,
        "file": fmt,
    });
    Ok((text, item, vec!["rendom guide rendering".into()]))
}

fn list_errors() -> (String, Value, Vec<String>) {
    let mut by_code: BTreeMap<&'static str, (BTreeSet<i32>, BTreeSet<String>, &'static str)> =
        BTreeMap::new();
    for cmd in table::all() {
        let cmd_name = format!("rendom {}", cmd.name());
        for err in cmd.errors {
            let entry = by_code
                .entry(err.code)
                .or_insert_with(|| (BTreeSet::new(), BTreeSet::new(), err.when));
            entry.0.insert(err.failure.exit_code());
            entry.1.insert(cmd_name.clone());
        }
    }
    for &(code, failure, who, when) in EXTRA_ERRORS {
        let entry = by_code
            .entry(code)
            .or_insert_with(|| (BTreeSet::new(), BTreeSet::new(), when));
        entry.0.insert(failure.exit_code());
        entry.1.insert(who.to_owned());
    }

    let mut families: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for code in by_code.keys() {
        if let Some((family, rest)) = code.split_once('.') {
            families.entry(family).or_default().push(rest);
        }
    }

    let mut text = format!(
        "ERRORS ({}) — run `rendom guide list errors <code|command>` for details\n\n",
        by_code.len(),
    );
    for (family, rest) in &families {
        if *family == "operator" {
            // Spelled out so engine-only operator errors remain directly searchable.
            let full: Vec<String> = rest.iter().map(|r| format!("operator.{r}")).collect();
            writeln!(text, "  {}", full.join(" ")).ok();
        } else {
            writeln!(text, "  {family}.{}", rest.join("|")).ok();
        }
    }
    writeln!(
        text,
        "\nInspect one command's errors: `rendom guide list errors <command>` (e.g. `scene set`)."
    )
    .ok();

    let mut items = Vec::with_capacity(by_code.len());
    for (code, (exits, cmds, when)) in &by_code {
        let first_exit = *exits.iter().next().unwrap_or(&5);
        let cmds_vec: Vec<&str> = cmds.iter().map(String::as_str).collect();
        items.push(json!({
            "code": code,
            "exit": first_exit,
            "exits": exits.iter().copied().collect::<Vec<i32>>(),
            "commands": cmds_vec,
            "when": when,
        }));
    }
    (
        text,
        Value::Array(items),
        vec!["rendom guide errors".into()],
    )
}

fn detail_error(code: &str) -> Result<(String, Value, Vec<String>), Error> {
    let (_, items, _) = list_errors();
    let arr = items.as_array().expect("items is array");
    if let Some(command) = table::all().into_iter().find(|command| command.name() == code) {
        let mut text = format!("errors of rendom {code}\n\n");
        let mut own = Vec::new();
        for error in command.errors {
            let exit = error.failure.exit_code();
            writeln!(text, "  {} (exit {exit}): {}", error.code, error.when).ok();
            own.push(json!({"code": error.code, "exit": exit, "when": error.when}));
        }
        return Ok((text, json!({"command": code, "errors": own}), vec![format!("rendom help {code}")]));
    }
    let Some(found) = arr.iter().find(|e| e["code"].as_str() == Some(code)) else {
        let commands: Vec<String> = table::all().into_iter().map(|command| command.name()).collect();
        let codes = arr.iter().filter_map(|e| e["code"].as_str());
        let near = nearest_from(code, codes.chain(commands.iter().map(String::as_str)), 3);
        return Err(Error::new(
            Failure::NotFound,
            "cli.unknown_item",
            format!("no documented error code and no command \"{code}\""),
            format!(
                "nearest: {}; run `rendom guide list errors` to see all",
                near.join(", ")
            ),
        ));
    };
    let exits: Vec<String> = found["exits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.to_string())
        .collect();
    let cmds: Vec<&str> = found["commands"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let mut text = String::new();
    writeln!(text, "error: {code}").ok();
    writeln!(text, "  exit:     {}", exits.join(" or ")).ok();
    writeln!(text, "  commands: {}", cmds.join(", ")).ok();
    writeln!(text, "  when:     {}", found["when"].as_str().unwrap_or("")).ok();
    Ok((text, found.clone(), vec!["rendom guide errors".into()]))
}

pub(crate) fn error_output(command: &str, error: Error, json_mode: bool) -> Output {
    let exit = error.failure.exit_code();
    if json_mode {
        return Output::Json(Envelope {
            command: command.into(),
            result: Err(error),
        });
    }
    let text = format!(
        "error [{}] (exit {exit}): {}\nnext: {}\n",
        error.code, error.message, error.next
    );
    Output::Text { text, exit }
}

fn nearest_from<'a>(
    asked: &str,
    candidates: impl Iterator<Item = &'a str>,
    limit: usize,
) -> Vec<String> {
    let query = asked.trim().to_ascii_lowercase();
    let mut ranked: Vec<(usize, &str)> = candidates
        .map(|name| (edit_distance(name, &query), name))
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    ranked
        .into_iter()
        .take(limit)
        .map(|(_, name)| name.to_owned())
        .collect()
}

fn param_kind_name(kind: ParameterKind) -> &'static str {
    match kind {
        ParameterKind::Number => "number",
        ParameterKind::Vector => "vector",
        ParameterKind::Time => "time",
        ParameterKind::Span => "span (s)",
    }
}

fn file_format_name(format: FileFormat) -> &'static str {
    match format {
        FileFormat::Png8Fast => "png8_fast",
        FileFormat::Png16Small => "png16_small",
        FileFormat::Exr => "exr",
    }
}

fn format_range(range: Option<(f64, f64)>) -> String {
    match range {
        None => "any".into(),
        Some((lo, hi)) => format!("{lo}..{hi}"),
    }
}

/// Cleans test-only fence tags (`gpu`, `expect`, `scene`, `time`, `fail=N`) to standard Markdown.
pub(crate) fn render_markdown(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("```") {
            let trimmed = rest.trim();
            let cleaned = match trimmed {
                s if s.starts_with("sh ") => "sh",
                s if s.starts_with("json ") => "json",
                s if s.starts_with("text ") => "text",
                s if s.starts_with("slang ") => "slang",
                other => other,
            };
            writeln!(out, "```{cleaned}").ok();
        } else {
            writeln!(out, "{line}").ok();
        }
    }
    out
}
