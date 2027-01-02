//! Quality has five fields, and the identity of a frame notices every change.

#[path = "contract/binding_names.rs"]
mod binding_names;

use rendom_core::{Column, Digest, FilmTime, Table, Tick};
use rendom_render::{FrameInputs, Quality};
use rendom_scene::{Build, Scene};
use rendom_sim::Bake;

const FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/first");

/// A stored simulation that has begun before the film.
fn bake(text: &[u8]) -> Bake {
    Bake {
        digest: Digest::of(text),
        at: Tick(-1),
        end: Tick(9),
        objects: Vec::new(),
    }
}

fn fixture() -> (Scene, FilmTime) {
    let text = |file: &str| std::fs::read_to_string(format!("{FOLDER}/{file}")).unwrap();
    let scene = Scene::read("scene.json", &text("scene.json")).unwrap();
    (scene, serde_json::from_str(&text("time.json")).unwrap())
}

#[test]
fn quality_has_exactly_five_fields() {
    let value = serde_json::to_value(Quality::named("draft").unwrap()).unwrap();
    let mut fields: Vec<_> = value.as_object().unwrap().keys().cloned().collect();
    fields.sort();
    assert_eq!(fields, ["denoise", "file", "half_size", "samples", "size"]);
    assert_eq!(Quality::named("best").unwrap_err().code, "quality.unknown");
}

/// The search of `docs/ARCHITECTURE.md`, section 3, point 5, taken from there.
#[test]
fn nobody_else_asks_which_quality_is_drawn() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let document = std::fs::read_to_string(format!("{root}/docs/ARCHITECTURE.md")).unwrap();
    let start = document.find("git grep -nE").unwrap();
    let command = document[start..].split('`').next().unwrap();
    let words: Vec<&str> = command
        .split(' ')
        .map(|word| word.trim_matches('\''))
        .collect();
    let search = |words: &[&str]| {
        let mut git = std::process::Command::new("git");
        let output = git.args(words).current_dir(root).output().unwrap();
        String::from_utf8(output.stdout).unwrap()
    };
    assert_eq!(search(&words[1..]), "");
    // Without the exception it finds the one file, so it does look somewhere.
    let all = search(&words[1..words.len() - 2]);
    assert!(all.contains("crates/rendom-render/src/quality.rs:"));
    assert!(all.contains("crates/rendom-render/src/view.rs:"));
    assert!(
        all.lines().all(|line| line.starts_with("crates/rendom-render/src/quality.rs:")
            || line.starts_with("crates/rendom-render/src/view.rs:")),
        "{all}"
    );
}

#[test]
fn a_quality_must_fit_the_shape_of_the_scene() {
    let (scene, _) = fixture();
    for name in Quality::NAMES {
        assert!(
            Quality::named(name).unwrap().check(&scene).is_empty(),
            "{name}"
        );
    }
    let wrong = Quality {
        size: [1920, 1080],
        samples: 0,
        ..Quality::named("draft").unwrap()
    };
    let codes: Vec<_> = wrong.check(&scene).into_iter().map(|e| e.code).collect();
    assert_eq!(codes, ["quality.wrong_shape", "quality.no_samples"]);
}

#[test]
fn the_engine_is_named_by_its_source() {
    let (version, source) = rendom_render::ENGINE.split_once(' ').unwrap();
    assert_eq!(version, env!("CARGO_PKG_VERSION"));
    assert!(source.len() == 16 && source.chars().all(|c| c.is_ascii_hexdigit()));
}

#[test]
fn every_change_gives_another_identity() {
    let (scene, time) = fixture();
    let quality = Quality::named("final").unwrap();
    let shaders = [("film.slang".to_owned(), Digest::of(b"a"))];
    let caches = [bake(b"bake")];
    let first = FrameInputs {
        frame: 7,
        scene: &scene,
        time: &time,
        shaders: &shaders,
        quality: &quality,
        caches: &caches,
        pictures: rendom_render::Pictures::none(),
        engine: "0.1.0 abc",
        tracing: "instances, rebuild, query",
    };
    assert_eq!(first.identity(), first.identity());

    let mut other_scene = scene.clone();
    let stone = other_scene.looks.values_mut().next().unwrap();
    stone.values.values_mut().next().unwrap()[0] += 0.001;
    let mut other_time = time.clone();
    *other_time.strikes.0.values_mut().next().unwrap() = Tick(48_001);
    let other_quality = Quality {
        samples: 65,
        ..quality.clone()
    };
    let other_shaders = [("film.slang".to_owned(), Digest::of(b"b"))];
    let other_caches = [bake(b"new bake")];
    let changed = [
        FrameInputs { frame: 8, ..first },
        FrameInputs {
            scene: &other_scene,
            ..first
        },
        FrameInputs {
            time: &other_time,
            ..first
        },
        FrameInputs {
            quality: &other_quality,
            ..first
        },
        FrameInputs {
            shaders: &other_shaders,
            ..first
        },
        FrameInputs {
            caches: &other_caches,
            ..first
        },
        FrameInputs {
            engine: "0.1.0 abd",
            ..first
        },
        FrameInputs {
            tracing: "instances, refit, query",
            ..first
        },
    ];
    for inputs in &changed {
        assert_eq!(inputs.film().frame(inputs.frame), inputs.identity());
    }
    let mut all: Vec<_> = changed.iter().map(FrameInputs::identity).collect();
    all.push(first.identity());
    all.sort();
    all.dedup();
    assert_eq!(all.len(), 9);

    let longer = FilmTime {
        end: Tick(999_999),
        ..time.clone()
    };
    assert_eq!(
        FrameInputs {
            time: &longer,
            ..first
        }
        .identity(),
        first.identity()
    );
}

/// Each frame wrote the whole scene anew before: minutes for a film of 100,000 pieces.
#[test]
fn the_identities_of_a_long_film_take_less_than_a_second() {
    const PIECES: usize = 100_000;
    let (mut scene, time) = fixture();
    let some = |seed: usize| move |i: usize| ((i * 7919 + seed) % 100_003) as f32 * 0.00137;
    let vec3 = |seed: usize| {
        let row = |i| [some(seed)(i), some(seed + 1)(i), some(seed + 2)(i)];
        Column::Vec3((0..PIECES).map(row).collect())
    };
    let table = Table::default()
        .with("id", Column::U32((0..PIECES as u32).collect()))
        .with("rest_place", vec3(1))
        .with("full_size", vec3(4))
        .with("start_place", vec3(7))
        .with("spin", vec3(10))
        .with("lift", Column::F32((0..PIECES).map(some(13)).collect()))
        .with("arrive", Column::I32((0..PIECES as i32).collect()));
    scene.objects[4].build = Build::Pieces {
        table,
        shapes: vec![],
        operators: Default::default(),
    };
    let quality = Quality::named("final").unwrap();
    let inputs = FrameInputs {
        frame: 0,
        scene: &scene,
        time: &time,
        shaders: &[],
        quality: &quality,
        caches: &[],
        pictures: rendom_render::Pictures::none(),
        engine: rendom_render::ENGINE,
        tracing: "instances, rebuild, query",
    };
    let start = std::time::Instant::now();
    let film = inputs.film();
    let all: std::collections::BTreeSet<_> = (0..2_600).map(|frame| film.frame(frame)).collect();
    let took = start.elapsed();
    println!("{took:?}");
    assert_eq!(all.len(), 2_600);
    // Without optimisation the same takes many times longer and says nothing.
    assert!(
        cfg!(debug_assertions) || took.as_secs_f64() < 1.0,
        "{took:?}"
    );
    // One value of one piece changes them all.
    let mut other = scene.clone();
    let Build::Pieces { table, .. } = &mut other.objects[4].build else {
        unreachable!()
    };
    let Some(Column::F32(lift)) = table
        .columns
        .values_mut()
        .find(|c| matches!(c, Column::F32(_)))
    else {
        unreachable!()
    };
    lift[77_777] += 0.001;
    let inputs = FrameInputs {
        scene: &other,
        ..inputs
    };
    assert_ne!(inputs.film(), film);
}

#[test]
fn progressive_final_matches_the_still_and_stops_at_a_cancelled_checkpoint() {
    use rendom_gpu::{Device, DeviceOptions, Memory};
    use rendom_render::{Film, PictureOut, Renderer, for_file};
    use std::path::Path;

    let (scene, time) = fixture();
    let film = Film { scene: &scene, time: &time, folder: Path::new(FOLDER), rows: None };
    let gpu = Device::new(DeviceOptions::default()).unwrap();
    let mut quality = Quality::named(Quality::FILM).unwrap();
    quality.size = [90, 160];
    let mut still = Renderer::new(&gpu, film, &quality).unwrap();
    still.remember(0);
    let frame = still.start(8).unwrap();
    let drawn = still.finish(frame).unwrap();
    let png = for_file(&drawn, quality.file).unwrap();
    let expected = png.color().unwrap().image().pixels().as_u16().unwrap();

    let mut play = Renderer::new(&gpu, film, &quality).unwrap();
    play.remember(0);
    play.set_picture_out(PictureOut::GpuImage).unwrap();
    let mut seen = Vec::new();
    let cancelled = play.start_progressive(8, |preview| {
        if let Some((samples, _)) = preview {
            seen.push(samples);
            return false;
        }
        true
    });
    assert!(matches!(cancelled, Err(error) if error.code == "render.cancelled"));
    assert_eq!(seen, [1]);
    let frame = play.start_progressive(8, |preview| {
        if let Some((samples, _)) = preview {
            seen.push(samples);
        }
        true
    }).unwrap();
    let (picture, _) = play.finish_gpu_image(frame).unwrap();
    assert!(seen.ends_with(&[1, 2, 4, 8, 16, 24]), "{seen:?}");
    assert_eq!(picture.desc().format, rendom_gpu::Format::Rgba16Unorm);
    let read = gpu.buffer("progressive parity", picture.desc().bytes(), Memory::Readback).unwrap();
    let mut commands = gpu.commands().unwrap();
    commands.copy_image_to_buffer(&picture, &read).unwrap();
    let flight = gpu.submit(commands).unwrap();
    gpu.wait(&flight, "progressive parity").unwrap();
    let rgba = read.read().unwrap();
    let rgb: Vec<u16> = rgba.chunks_exact(8).flat_map(|pixel| {
        [0, 2, 4].map(|i| u16::from_le_bytes([pixel[i], pixel[i + 1]]))
    }).collect();
    let mismatch = rgb.iter().zip(expected).enumerate()
        .find(|(_, (render, still))| render != still);
    assert_eq!(mismatch, None);
    assert_eq!(rgb.len(), expected.len());
}

fn metal_highest_buffer(msl: &str) -> Option<u32> {
    msl.split("[[buffer(")
        .skip(1)
        .filter_map(|attr| attr.split_once(')')?.0.trim().parse::<u32>().ok())
        .max()
}

fn check_metal_buffer_limit(
    compiler: &rendom_shader::Compiler,
    label: &str,
    source: &rendom_shader::ShaderSource,
) -> Result<(rendom_shader::Shader, Option<u32>), String> {
    let shader = compiler
        .compile(source)
        .map_err(|e| format!("{label}: Metal Slang compile failed: {e}"))?;
    let msl = shader
        .metal_source()
        .ok_or_else(|| format!("{label}: missing Metal source"))?;
    let highest = metal_highest_buffer(msl);
    if let Some(slot) = highest
        && slot > 30
    {
        return Err(format!(
            "{label}: Metal highest buffer index is {slot}, exceeding Apple's 0..=30 direct limit"
        ));
    }
    Ok((shader, highest))
}

#[test]
fn fast_shaders_stay_within_metals_30_buffer_limit() {
    use rendom_look::with_library;
    use rendom_shader::{Compiler, ShaderSource, Stage, Target};
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::Path;

    let compiler = Compiler::new()
        .include_dir(rendom_core::SLANG_FOLDER)
        .include_dir(rendom_motion::SLANG_FOLDER)
        .target(Target::Metal);

    // Prove the guard itself catches an overflowing shader (>= 31 direct buffers).
    let mut overflow = String::new();
    for i in 0..31 {
        overflow.push_str(&format!("StructuredBuffer<uint> b{i};\n"));
    }
    overflow.push_str("RWStructuredBuffer<uint> out_buf;\n");
    overflow.push_str("[shader(\"compute\")] [numthreads(1,1,1)] void main() { uint s = 0u;\n");
    for i in 0..31 {
        overflow.push_str(&format!("  s += b{i}[0];\n"));
    }
    overflow.push_str("  out_buf[0] = s;\n}\n");
    let err = check_metal_buffer_limit(
        &compiler,
        "planted-overflow",
        &ShaderSource::text("metal_overflow_guard.slang", overflow),
    )
    .expect_err("32 direct buffers must be rejected");
    assert!(err.contains("31"), "{err}");

    let fast = |file: &str| {
        with_library(ShaderSource::file(format!("<rendom>/render/fast/{file}")))
            .include_dir(rendom_core::SLANG_FOLDER)
            .include_dir(rendom_dust::SLANG_FOLDER)
    };

    let mut covered: BTreeSet<String> = BTreeSet::from(["receiver_area_pass.slang".into()]);
    let mut cases: Vec<(String, ShaderSource)> = Vec::new();
    let mut push = |file: &str, label: String, src: ShaderSource| {
        covered.insert(file.to_owned());
        cases.push((label, src));
    };

    // 1. resolve_hits.slang: all 32 mixes of real switches from `resolve_source`, plus EDGE_REPLAY / POOL_MESHES.
    for bits in 0..32u32 {
        let b = |i: u32| (bits >> i) & 1;
        let mut s = fast("resolve_hits.slang")
            .define("MESHES", 1)
            .define("SKINS", b(0))
            .define("PATTERNS", b(1))
            .define("LOD_MESHLETS", b(2))
            .define("LOD_PARTS", b(3));
        if b(4) == 1 {
            s = s.define("COPY_BITS", 1);
        }
        push(
            "resolve_hits.slang",
            format!("resolve_hits s{} p{} l{} lp{} c{}", b(0), b(1), b(2), b(3), b(4)),
            s,
        );
    }
    push(
        "resolve_hits.slang",
        "resolve_hits edge_replay pool worst".into(),
        fast("resolve_hits.slang")
            .define("MESHES", 1)
            .define("SKINS", 1)
            .define("PATTERNS", 1)
            .define("LOD_MESHLETS", 1)
            .define("LOD_PARTS", 1)
            .define("COPY_BITS", 1)
            .define("POOL_MESHES", 1)
            .define("EDGE_REPLAY", 1),
    );

    // 2. light_grid_bake.slang: all 3 passes x all 8 mixes of MESHES, CUTS, COPY_BITS.
    for pass in 0..3u32 {
        for bits in 0..8u32 {
            let b = |i: u32| (bits >> i) & 1;
            let mut s = fast("light_grid_bake.slang")
                .define("LG_PASS", pass)
                .define("MESHES", b(0))
                .define("CUTS", b(1))
                .define("FILM_LIGHT", 0)
                .define("SHAPES", 1)
                .define("SHAFTS", 0);
            if b(2) == 1 {
                s = s.define("COPY_BITS", 1);
            }
            push(
                "light_grid_bake.slang",
                format!("light_grid_bake pass{pass} m{} cut{} c{}", b(0), b(1), b(2)),
                s,
            );
        }
    }

    // 3. shade.slang (and receiver_area_pass.slang included when AREA_SAMPLE_PASS=1).
    let shade_base = || {
        fast("shade.slang")
            .define("FILM_LIGHT", 0)
            .define("FILM_AIR", 0)
            .define("SHAFTS", 0)
            .define("REFLECTED_LAYER_FOG", 0)
            .define("SHAPES", 1)
            .define("MESHES", 1)
            .define("SKINS", 1)
            .define("SOFT_SHADOWS", 1)
            .define("FOLIAGE_COVERAGE", 1)
            .define("CUTS", 1)
            .define("COPY_BITS", 1)
            .define("USE_LIGHT_GRID", 1)
            .define("KEY_SHAFT_GRID", 1)
            .define("COLD_COLUMNS", 1)
            .define("FROXEL_SPOT_BEAMS", 1)
            .define("RULES_TWO", 1)
    };
    push(
        "shade.slang",
        "shade primary all+points".into(),
        shade_base()
            .define("WATER_REFLECTION", 1)
            .define("CLEAR_SCREEN_TRACE", 1)
            .define("POINTS", 1)
            .define("SEPARATE_AREA", 0)
            .define("EDGE_PASS", 0),
    );
    push(
        "shade.slang",
        "shade edge all".into(),
        shade_base()
            .define("WATER_REFLECTION", 1)
            .define("CLEAR_SCREEN_TRACE", 1)
            .define("SEPARATE_AREA", 0)
            .define("EDGE_PASS", 1),
    );
    for (flag, edge) in [
        ("SHARP_MIRRORS", 0),
        ("SHARP_MIRRORS", 1),
        ("AREA_SAMPLE_PASS", 0),
        ("AREA_SAMPLE_PASS", 1),
        ("SEPARATE_AREA", 0),
        ("SEPARATE_AREA", 1),
        ("LIGHT_VIEW", 0),
    ] {
        push(
            "shade.slang",
            format!("shade {flag} edge{edge}"),
            shade_base()
                .define("WATER_REFLECTION", 1)
                .define("EDGE_PASS", edge)
                .define(flag, 1),
        );
    }

    // 4. mirror.slang: overpaint, cloud shadow, water hit, surface bounce, plus edge pass.
    for (overpaint, cloud, edge) in [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)] {
        push(
            "mirror.slang",
            format!("mirror op{overpaint} cloud{cloud} edge{edge}"),
            fast("mirror.slang")
                .define("FILM_LIGHT", 0)
                .define("FILM_AIR", 0)
                .define("SHAFTS", 0)
                .define("REFLECTED_LAYER_FOG", 0)
                .define("SHAPES", 1)
                .define("MESHES", 1)
                .define("SKINS", 1)
                .define("PATTERNS", 1)
                .define("SOFT_SHADOWS", 1)
                .define("FOLIAGE_COVERAGE", 1)
                .define("CUTS", 1)
                .define("COPY_BITS", 1)
                .define("USE_LIGHT_GRID", 1)
                .define("MIRROR_WATER_HIT", 1)
                .define("TRACE_SURFACE_BOUNCE", 1)
                .define("HAS_OVERPAINT", overpaint)
                .define("STYLE_OVERPAINT", 0)
                .define("REFLECTED_FILM_SURFACES", 0)
                .define("REFLECTED_CLOUD_SHADOW", cloud)
                .define("EDGE_PASS", edge),
        );
    }

    // 5. bounce_columns.slang and bounce_tints.slang.
    push(
        "bounce_columns.slang",
        "bounce_columns filter".into(),
        fast("bounce_columns.slang").define("BOUNCE_FILTER", 1),
    );
    for bits in 0..8u32 {
        let b = |i: u32| (bits >> i) & 1;
        let mut s = fast("bounce_columns.slang")
            .define("BOUNCE_FILTER", 0)
            .define("MESHES", 1)
            .define("CUTS", 1)
            .define("TRACE_SURFACE_BOUNCE", b(0))
            .define("USE_LIGHT_GRID", b(1));
        if b(2) == 1 {
            s = s.define("COPY_BITS", 1);
        }
        push(
            "bounce_columns.slang",
            format!("bounce_columns trace sb{} lg{} c{}", b(0), b(1), b(2)),
            s,
        );
    }
    push(
        "bounce_tints.slang",
        "bounce_tints".into(),
        fast("bounce_tints.slang").define("BUILD_BOUNCE_TINTS", 1),
    );

    // 6. soft_shadow_grid.slang and area_coverage.slang.
    push(
        "soft_shadow_grid.slang",
        "soft_shadow_grid filter".into(),
        fast("soft_shadow_grid.slang").define("FILTER_GRID", 1),
    );
    for bits in 0..8u32 {
        let b = |i: u32| (bits >> i) & 1;
        let mut s = fast("soft_shadow_grid.slang")
            .define("FILTER_GRID", 0)
            .define("MESHES", 1)
            .define("CUTS", b(0))
            .define("COPY_BITS", b(1));
        if b(2) == 1 {
            s = s.define("AREA_COVERAGE", 1);
        }
        push(
            "soft_shadow_grid.slang",
            format!("soft_shadow_grid cut{} c{} cov{}", b(0), b(1), b(2)),
            s,
        );
    }
    for rows in [0, 1] {
        push(
            "area_coverage.slang",
            format!("area_coverage rows{rows}"),
            fast("area_coverage.slang").define("COVERAGE_ROWS", rows),
        );
    }

    // 7. surface_fast.slang: all mixes of PATTERNS, LOD_MESHLETS, LOD_PARTS, plus EDGE_PASS=1 worst-case.
    for bits in 0..8u32 {
        let b = |i: u32| (bits >> i) & 1;
        push(
            "surface_fast.slang",
            format!("surface_fast p{} l{} lp{} edge0", b(0), b(1), b(2)),
            fast("surface_fast.slang")
                .define("MESHES", 1)
                .define("PATTERNS", b(0))
                .define("LOD_MESHLETS", b(1))
                .define("LOD_PARTS", b(2))
                .define("COPY_BITS", 1)
                .define("FAMILY", 7)
                .define("SHAPES", 1)
                .define("FAMILY_NUMBER", "1001u")
                .define("EDGE_PASS", 0),
        );
    }
    push(
        "surface_fast.slang",
        "surface_fast p1 l1 lp1 edge1".into(),
        fast("surface_fast.slang")
            .define("MESHES", 1)
            .define("PATTERNS", 1)
            .define("LOD_MESHLETS", 1)
            .define("LOD_PARTS", 1)
            .define("COPY_BITS", 1)
            .define("FAMILY", 7)
            .define("SHAPES", 1)
            .define("FAMILY_NUMBER", "1001u")
            .define("EDGE_PASS", 1),
    );

    // 8. raster.slang, edge_overflow.slang, fast_indirect.slang, cull_copies.slang, hidden.slang.
    for (mode, entry, stage) in [
        (0, "vs_mesh", Stage::Vertex),
        (1, "vs_boxes", Stage::Vertex),
        (2, "vs_planes", Stage::Vertex),
        (3, "fs_vis", Stage::Fragment),
        (4, "vs_mesh_lod", Stage::Vertex),
        (5, "vs_mesh_instanced", Stage::Vertex),
        (6, "vs_mesh_cutout", Stage::Vertex),
        (7, "vs_mesh_instanced_cutout", Stage::Vertex),
        (8, "fs_vis_cutout", Stage::Fragment),
    ] {
        push(
            "raster.slang",
            format!("raster mode{mode} {entry}"),
            fast("raster.slang").define("MODE", mode).entry(entry).stage(stage),
        );
    }
    for mode in 0..3u32 {
        push(
            "edge_overflow.slang",
            format!("edge_overflow mode{mode}"),
            fast("edge_overflow.slang").define("MODE", mode),
        );
    }
    push("fast_indirect.slang", "fast_indirect".into(), fast("fast_indirect.slang"));
    for (mode, entry) in [
        (0, "cull_reset"),
        (1, "cull_cells"),
        (2, "cull_instances"),
        (3, "cull_finalize"),
        (4, "cull_compact"),
    ] {
        let s = fast("cull_copies.slang").define("MODE", mode).entry(entry);
        push("cull_copies.slang", format!("cull_copies {entry}"), s.clone());
        if mode == 1 || mode == 2 {
            push(
                "cull_copies.slang",
                format!("cull_copies {entry} hidden+diag"),
                s.define("HIDDEN_QUERY", 1).define("HIDDEN_DIAGNOSTICS", 1),
            );
        }
    }
    push(
        "hidden.slang",
        "hidden depth_only".into(),
        fast("hidden.slang").entry("depth_only").stage(Stage::Fragment),
    );
    push(
        "hidden.slang",
        "hidden reduce_base".into(),
        fast("hidden.slang").define("HIDDEN_REDUCE_BASE", 1).entry("reduce_base"),
    );
    push(
        "hidden.slang",
        "hidden reduce_level".into(),
        fast("hidden.slang").define("HIDDEN_REDUCE_LEVEL", 1).entry("reduce_level"),
    );
    push(
        "hidden.slang",
        "hidden cull_meshes".into(),
        fast("hidden.slang")
            .define("HIDDEN_QUERY", 1)
            .define("HIDDEN_MESHES", 1)
            .define("HIDDEN_DIAGNOSTICS", 1)
            .entry("cull_meshes"),
    );
    push(
        "hidden.slang",
        "hidden show_hidden".into(),
        fast("hidden.slang").define("HIDDEN_VIEW", 1).entry("show_hidden"),
    );

    // 9. foliage shaders.
    push("foliage_cull.slang", "foliage_cull main".into(), fast("foliage_cull.slang"));
    push(
        "foliage_cull.slang",
        "foliage_cull compact".into(),
        fast("foliage_cull.slang").define("FOLIAGE_COMPACT", 1).entry("compact"),
    );
    push("foliage_indirect.slang", "foliage_indirect".into(), fast("foliage_indirect.slang"));
    for ws in [0, 1] {
        push(
            "foliage_composite.slang",
            format!("foliage_composite ws{ws}"),
            fast("foliage_composite.slang").define("WRITE_STYLE", ws),
        );
    }
    for (shadow, ws) in [(0, 1), (1, 0)] {
        for (entry, stage) in [
            ("vs_foliage_mesh", Stage::Vertex),
            ("fs_foliage_mesh", Stage::Fragment),
        ] {
            push(
                "foliage_mesh.slang",
                format!("foliage_mesh {entry} s{shadow} ws{ws}"),
                fast("foliage_mesh.slang")
                    .define("SHADOW_PASS", shadow)
                    .define("WRITE_STYLE", ws)
                    .entry(entry)
                    .stage(stage),
            );
        }
    }
    for (file, vs, fs_name) in [
        ("foliage_voxel.slang", "vs_foliage_voxel", "fs_foliage_voxel"),
        ("foliage_impostor.slang", "vs_foliage_impostor", "fs_foliage_impostor"),
    ] {
        for (entry, stage) in [(vs, Stage::Vertex), (fs_name, Stage::Fragment)] {
            push(
                file,
                format!("{file} {entry}"),
                fast(file)
                    .define("SHADOW_PASS", 0)
                    .define("WRITE_STYLE", 1)
                    .entry(entry)
                    .stage(stage),
            );
        }
    }

    // 10. air, froxel, cloud, terrain, shafts, cold_fog, composite.
    push(
        "air_ribbons.slang",
        "air_ribbons vs".into(),
        fast("air_ribbons.slang").define("RIBBON_STAGE", 0).entry("vs_ribbon").stage(Stage::Vertex),
    );
    push(
        "air_ribbons.slang",
        "air_ribbons fs".into(),
        fast("air_ribbons.slang").define("RIBBON_STAGE", 1).entry("fs_ribbon").stage(Stage::Fragment),
    );
    push(
        "froxel_inject.slang",
        "froxel_inject".into(),
        fast("froxel_inject.slang").define("FOG_WIND", 1),
    );
    for lg in [0, 1] {
        for spot in [0, 1] {
            push(
                "froxel_light.slang",
                format!("froxel_light lg{lg} spot{spot}"),
                fast("froxel_light.slang")
                    .define("FOG_WIND", 1)
                    .define("USE_LIGHT_GRID", lg)
                    .define("FROXEL_SPOT_BEAMS", spot),
            );
        }
    }
    push("froxel_filter.slang", "froxel_filter".into(), fast("froxel_filter.slang"));
    push("froxel_march.slang", "froxel_march".into(), fast("froxel_march.slang"));
    for pass in [0, 1] {
        push(
            "cloud_noise.slang",
            format!("cloud_noise pass{pass}"),
            fast("cloud_noise.slang").define("NOISE_PASS", pass),
        );
    }
    push("cloud_shadow.slang", "cloud_shadow".into(), fast("cloud_shadow.slang").define("FOG_WIND", 1));
    push("cloud_march.slang", "cloud_march".into(), fast("cloud_march.slang").define("FOG_WIND", 1));
    push("cloud_filter.slang", "cloud_filter".into(), fast("cloud_filter.slang"));
    push(
        "terrain_height.slang",
        "terrain_height trace".into(),
        fast("terrain_height.slang").define("TERRAIN_HOLLOW", 0).define("FOG_WIND", 1),
    );
    push(
        "terrain_height.slang",
        "terrain_height hollow".into(),
        fast("terrain_height.slang").define("TERRAIN_HOLLOW", 1),
    );
    push(
        "shafts.slang",
        "shafts march".into(),
        fast("shafts.slang")
            .define("SHAFT_FILTER", 0)
            .define("CUTS", 0)
            .define("COPY_BITS", 1)
            .define("FOG_WIND", 1),
    );
    push(
        "shafts.slang",
        "shafts filter".into(),
        fast("shafts.slang").define("SHAFT_FILTER", 1),
    );
    for bounds in [0, 1] {
        push(
            "cold_fog.slang",
            format!("cold_fog bounds{bounds}"),
            fast("cold_fog.slang").define("COLD_BOUNDS", bounds).define("FOG_WIND", 1),
        );
    }
    push(
        "composite.slang",
        "composite".into(),
        fast("composite.slang").define("COMPOSITE", 1),
    );
    push(
        "composite.slang",
        "composite finish_u8".into(),
        fast("composite.slang").define("COMPOSITE", 0).define("FINISH_U8", 1),
    );

    // Every entry-point file in `slang/fast/` must appear in the table above.
    let fast_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("slang/fast");
    let mut uncovered = Vec::new();
    for entry in fs::read_dir(&fast_dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "slang") {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap();
        if text.contains("[shader(") {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if !covered.contains(&name) {
                uncovered.push(name);
            }
        }
    }
    assert!(
        uncovered.is_empty(),
        "Fast entry-point shaders missing from Metal 30-buffer contract table: {uncovered:?}"
    );

    let mut failures = Vec::new();
    let mut compiled = Vec::with_capacity(cases.len());
    for (label, source) in &cases {
        match check_metal_buffer_limit(&compiler, label, source) {
            Ok((shader, _highest)) => compiled.push((label.as_str(), shader)),
            Err(err) => failures.push(err),
        }
    }
    assert!(
        failures.is_empty(),
        "Fast Metal buffer-limit violations ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );

    let mut fast_args_layout: Option<(&str, Vec<(String, u64, u64)>)> = None;
    let mut resolve_args_layout: Option<(&str, Vec<(String, u64, u64)>)> = None;
    let read_pb = |label: &str, shader: &rendom_shader::Shader, block_name: &str| {
        let refl: serde_json::Value =
            serde_json::from_str(shader.metal_reflection().unwrap()).unwrap();
        let pb = refl["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["name"] == block_name)
            .unwrap_or_else(|| panic!("{label}: missing shared {block_name} ParameterBlock"));
        let byte_size = pb["type"]["elementType"]["sizes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["kind"] == "uniform")
            .unwrap()["value"]
            .as_u64()
            .unwrap();
        let fields: Vec<(String, u64, u64)> = pb["type"]["elementType"]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| {
                (
                    f["name"].as_str().unwrap().to_owned(),
                    f["binding"]["offset"].as_u64().unwrap(),
                    f["binding"]["size"].as_u64().unwrap(),
                )
            })
            .collect();
        (byte_size, fields)
    };
    for (label, shader) in &compiled {
        if *label == "bounce_tints" {
            let msl = shader.metal_source().unwrap();
            assert!(
                !msl.contains("packed_uint4"),
                "bounce_tints must use scalar uint atomics, not uint4 vectors"
            );
            assert!(msl.contains("atomic_fetch_add_explicit"), "{msl}");
        }
        if label.starts_with("shade ")
            || label.starts_with("mirror ")
            || label.starts_with("bounce_columns ")
            || label.starts_with("light_grid_bake pass1")
            || label.starts_with("light_grid_bake pass2")
        {
            let (byte_size, fields) = read_pb(label, shader, "fast_args");
            assert_eq!(byte_size, 376, "{label}");
            assert_eq!(fields.len(), 47, "{label}");
            if let Some((prev_label, prev_fields)) = &fast_args_layout {
                assert_eq!(
                    &fields, prev_fields,
                    "{label} fast_args layout differs from {prev_label}"
                );
            } else {
                fast_args_layout = Some((*label, fields));
            }
        }
        if label.starts_with("resolve_hits ") {
            let (byte_size, fields) = read_pb(label, shader, "resolve_args");
            assert_eq!(byte_size, 120, "{label}");
            assert_eq!(fields.len(), 15, "{label}");
            if let Some((prev_label, prev_fields)) = &resolve_args_layout {
                assert_eq!(
                    &fields, prev_fields,
                    "{label} resolve_args layout differs from {prev_label}"
                );
            } else {
                resolve_args_layout = Some((*label, fields));
            }
        }
    }
    assert!(fast_args_layout.is_some());
    assert!(resolve_args_layout.is_some());

    // Prove Metal `Layout::params` exposes the exact same live parameter names and kinds as Vulkan
    // (ignoring target-specific `ConstantBuffer` byte padding such as Metal's 16-byte `float3`).
    let kind_shape = |k: rendom_shader::ParamKind| match k {
        rendom_shader::ParamKind::Push { .. } => "push",
        rendom_shader::ParamKind::Constants { .. } => "constants",
        rendom_shader::ParamKind::Buffer { writable: true, .. } => "rw_buffer",
        rendom_shader::ParamKind::Buffer { writable: false, .. } => "ro_buffer",
        rendom_shader::ParamKind::Image => "image",
        rendom_shader::ParamKind::Texture => "texture",
        rendom_shader::ParamKind::Sampler => "sampler",
        rendom_shader::ParamKind::Accel => "accel",
    };
    let vk_compiler = Compiler::new()
        .include_dir(rendom_core::SLANG_FOLDER)
        .include_dir(rendom_motion::SLANG_FOLDER)
        .target(Target::Vulkan);
    for (label, source) in cases.iter().filter(|(l, _)| {
        matches!(
            l.as_str(),
            "shade primary all+points"
                | "mirror op1 cloud1 edge0"
                | "bounce_columns trace sb1 lg1 c1"
                | "light_grid_bake pass1 m1 cut1 c1"
                | "resolve_hits s1 p1 l1 lp1 c1"
        )
    }) {
        let vk = vk_compiler.compile(source).unwrap();
        let mtl = compiled
            .iter()
            .find(|(l, _)| *l == label.as_str())
            .unwrap()
            .1
            .layout
            .clone();
        let vk_map: std::collections::BTreeMap<&str, &str> = vk
            .layout
            .params
            .iter()
            .map(|p| (p.name.as_str(), kind_shape(p.kind)))
            .collect();
        let mtl_map: std::collections::BTreeMap<&str, &str> = mtl
            .params
            .iter()
            .map(|p| (p.name.as_str(), kind_shape(p.kind)))
            .collect();
        assert_eq!(
            mtl_map, vk_map,
            "{label}: Metal Layout::params must match Vulkan live params identically"
        );
    }
}
