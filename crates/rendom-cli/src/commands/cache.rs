use crate::commands::words::Words;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Envelope, Error, Failure};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::Duration;

#[path = "frame_cache/disk.rs"]
pub(super) mod disk;
#[path = "frame_cache/raster.rs"]
pub(super) mod raster;
#[path = "frame_cache/settings.rs"]
pub(super) mod settings;

const FILTERS: &[Arg] = &[
    Arg {
        name: "--scene",
        value: "FILE",
        required: false,
        unit: "scene path",
        default: "all scenes",
        about: "Include only entries for this scene file.",
    },
    Arg {
        name: "--older",
        value: "DAYS",
        required: false,
        unit: "days since written",
        default: "any age",
        about: "Include only entries at least this old.",
    },
];

const LIMITS: &[Arg] = &[
    Arg {
        name: "--path",
        value: "DIR",
        required: false,
        unit: "absolute path",
        default: "current",
        about: "Use this directory for playback disk cache files on the next launch.",
    },
    Arg {
        name: "--disk",
        value: "GB",
        required: false,
        unit: "decimal gigabytes",
        default: "current",
        about: "Set the disk limit for new writes. Zero disables writes.",
    },
    Arg {
        name: "--memory",
        value: "GB",
        required: false,
        unit: "decimal gigabytes",
        default: "current",
        about: "Set the memory limit for the next window. Zero disables this level.",
    },
];

const ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "cli.usage",
        failure: Failure::Usage,
        when: "A flag or value is invalid.",
    },
    ErrorDoc {
        code: "cache.io",
        failure: Failure::Engine,
        when: "The cache or settings could not be accessed.",
    },
];

pub const COMMANDS: &[Command] = &[
    Command {
        path: &["cache", "show"],
        topic: "cache",
        summary: "Show playback frames and previews kept on disk.",
        usage: "rendom cache show [--scene FILE] [--older DAYS]",
        args: FILTERS,
        example: Example {
            command: "rendom cache show",
            needs_gpu: false,
            expect: "Disk path, counts, bytes and limit.",
        },
        errors: ERRORS,
        next: "Use rendom play state for the running window's levels.",
        needs_gpu: false,
        run: Action::Json(show),
    },
    Command {
        path: &["cache", "clear"],
        topic: "cache",
        summary: "Clear finished playback frames and previews from disk.",
        usage: "rendom cache clear [--scene FILE] [--older DAYS]",
        args: FILTERS,
        example: Example {
            command: "rendom cache clear --older 14",
            needs_gpu: false,
            expect: "Counts and bytes removed.",
        },
        errors: ERRORS,
        next: "Use rendom cache show to see what remains.",
        needs_gpu: false,
        run: Action::Json(clear),
    },
    Command {
        path: &["cache", "limit"],
        topic: "cache",
        summary: "Read or set playback cache limits and path.",
        usage: "rendom cache limit [--disk GB] [--memory GB] [--path DIR]",
        args: LIMITS,
        example: Example {
            command: "rendom cache limit",
            needs_gpu: false,
            expect: "Effective disk and memory limits.",
        },
        errors: ERRORS,
        next: "Open rendom play to apply the settings.",
        needs_gpu: false,
        run: Action::Json(limit),
    },
];

fn show(rest: &[String]) -> Envelope {
    run(&COMMANDS[0], rest, |words| filter(words, false))
}

fn clear(rest: &[String]) -> Envelope {
    run(&COMMANDS[1], rest, |words| filter(words, true))
}

fn limit(rest: &[String]) -> Envelope {
    run(&COMMANDS[2], rest, |words| {
        let path = words.get("--path").map(PathBuf::from);
        if path.as_ref().is_some_and(|path| !path.is_absolute()) {
            return Err(words.wrong("--path needs an absolute directory"));
        }
        let disk = gigabytes(words, "--disk")?;
        let memory = gigabytes(words, "--memory")?;
        let mut settings = settings::Settings::read().map_err(of_io)?;
        if path.is_some() || disk.is_some() || memory.is_some() {
            settings.path = path.or(settings.path);
            settings.disk_bytes = disk.or(settings.disk_bytes);
            settings.memory_bytes = memory.or(settings.memory_bytes);
            settings.write().map_err(of_io)?;
        }
        let disk = settings.disk();
        Ok(json!({
            "path": disk.root, "disk_limit_bytes": disk.limit,
            "memory_limit_bytes": settings.memory_limit(), "settings": settings::Settings::file(),
        }))
    })
}

fn gigabytes(words: &Words, flag: &str) -> Result<Option<u64>, Error> {
    words
        .number::<u64>(flag)?
        .map(|gb| {
            gb.checked_mul(1_000_000_000)
                .ok_or_else(|| words.wrong(format!("{flag} is too large")))
        })
        .transpose()
}

fn filter(words: &Words, clear: bool) -> Result<Value, Error> {
    let scene = words
        .get("--scene")
        .map(|path| settings::scene_id(std::path::Path::new(path)).map_err(of_io))
        .transpose()?;
    let older = words
        .number::<u64>("--older")?
        .map(|days| {
            days.checked_mul(86_400)
                .map(Duration::from_secs)
                .ok_or_else(|| words.wrong("--older is too large"))
        })
        .transpose()?;
    settings::Settings::read()
        .map_err(of_io)?
        .disk()
        .show(scene, older, clear)
        .map_err(of_io)
}

fn run(
    command: &Command,
    rest: &[String],
    operation: impl FnOnce(&Words) -> Result<Value, Error>,
) -> Envelope {
    Envelope {
        command: command.name(),
        result: Words::read(command, rest).and_then(|words| {
            words.exactly::<0>("no positional arguments")?;
            operation(&words).map(|value| (value, vec![]))
        }),
    }
}

pub(super) fn of_io(error: std::io::Error) -> Error {
    Error::new(
        Failure::Engine,
        "cache.io",
        error.to_string(),
        "check the cache directory and try again",
    )
}

#[path = "frame_cache/writer.rs"]
pub(super) mod writer;

#[cfg(test)]
mod tests {
    use super::disk::{Disk, Inventory, Kind, MIN_FREE};
    use super::raster::{Pixels, Raster, for_view};
    use super::settings::disk_for_scene;
    use super::writer::Writer;
    use crate::commands::drawn;
    use rendom_core::{Digest, FilmTime};
    use rendom_image::{ColorSpace, Extent2D, Frame, FrameMetadata, Image, PixelFormat};
    use rendom_render::{ENGINE, FrameInputs, Pictures, Quality, View};
    use rendom_scene::Scene;
    use serde_json::{Value, json};

    fn sample_scene_and_time() -> (Value, Value) {
        let wall = json!({
            "id": {"u32": [1, 2]},
            "rest_place": {"vec3": [[-0.4, 0.0, 0.0], [0.4, 0.0, 0.0]]},
            "full_size": {"vec3": [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]},
            "colour": {"vec3": [[1.0, 1.0, 1.0], [0.8, 0.9, 1.0]]}
        });
        let mesh_digest = Digest::of(b"mesh-v1");
        let scene = json!({
            "schema": "rendom.scene/1",
            "name": "cache_test",
            "frame": [16, 9],
            "seed": 7,
            "film": {},
            "objects": [
                {
                    "name": "wall",
                    "class": "wall",
                    "size": [1.8, 0.6, 0.9],
                    "at": [0.0, 0.0, 0.45],
                    "look": "paint",
                    "build": {"kind": "pieces", "table": wall}
                },
                {
                    "name": "rock",
                    "class": "free",
                    "size": [0.5, 0.5, 0.5],
                    "at": [1.0, 0.0, 0.25],
                    "look": "paint",
                    "build": {"kind": "mesh", "file": "stone.glb", "digest": mesh_digest}
                }
            ],
            "looks": {
                "paint": {"kind": "material.plain", "values": {"colour": [0.5, 0.2, 0.1]}},
                "key": {"kind": "light.key", "values": {"direction": [-0.6, -0.8, 0.7], "strength": 1.0}}
            },
            "shots": [
                {
                    "name": "a",
                    "from": 0,
                    "to": 1,
                    "shutter": 0.5,
                    "camera": [
                        {"at": 0, "pos": [0, -5, 1.5], "target": [0, 0, 0.5], "vfov": 38, "focus": 5},
                        {"at": "cue", "pos": [0.5, -5, 1.5], "target": [0, 0, 0.5], "vfov": 38, "focus": 5}
                    ]
                }
            ]
        });
        let time = json!({"rate": [24, 1], "end": 48000, "strikes": {"cue": 24000}});
        (scene, time)
    }

    fn key_for(
        scene_json: &Value,
        time_json: &Value,
        shaders: &[(String, Digest)],
        quality: &Quality,
        view: View,
        engine: &str,
        frame: u32,
    ) -> Digest {
        let scene = Scene::read("scene.json", &scene_json.to_string()).unwrap();
        let time = FilmTime::read("time.json", &time_json.to_string()).unwrap();
        let inputs = FrameInputs {
            frame: 0,
            scene: &scene,
            time: &time,
            shaders,
            quality,
            caches: &[],
            pictures: Pictures::none(),
            engine,
            tracing: "simple, instances, rebuild, query",
        };
        let keys = inputs.identities(frame..frame + 1).unwrap();
        for_view(keys[0], view)
    }

    #[test]
    fn cache_key_changes_with_every_input_and_undo_hits() {
        let (base_scene, base_time) = sample_scene_and_time();
        let base_shaders = vec![("main.slang".to_owned(), Digest::of(b"shader-v1"))];
        let base_quality = Quality {
            size: [16, 9],
            samples: 4,
            ..Quality::named(Quality::FAST).unwrap()
        };
        let base_key = key_for(
            &base_scene,
            &base_time,
            &base_shaders,
            &base_quality,
            View::Film,
            ENGINE,
            0,
        );

        // 1. Scene content (seed / material)
        let mut s = base_scene.clone();
        s["looks"]["paint"]["values"]["colour"] = json!([0.9, 0.2, 0.1]);
        assert_ne!(
            key_for(&s, &base_time, &base_shaders, &base_quality, View::Film, ENGINE, 0),
            base_key,
            "scene material change must miss"
        );

        // 2. Table content
        let mut s = base_scene.clone();
        s["objects"][0]["build"]["table"]["rest_place"]["vec3"][0][0] = json!(-0.2);
        assert_ne!(
            key_for(&s, &base_time, &base_shaders, &base_quality, View::Film, ENGINE, 0),
            base_key,
            "table change must miss"
        );

        // 3. Mesh content (digest)
        let mut s = base_scene.clone();
        s["objects"][1]["build"]["digest"] = json!(Digest::of(b"mesh-v2"));
        assert_ne!(
            key_for(&s, &base_time, &base_shaders, &base_quality, View::Film, ENGINE, 0),
            base_key,
            "mesh change must miss"
        );

        // 4. Shader content
        let other_shaders = vec![("main.slang".to_owned(), Digest::of(b"shader-v2"))];
        assert_ne!(
            key_for(&base_scene, &base_time, &other_shaders, &base_quality, View::Film, ENGINE, 0),
            base_key,
            "shader change must miss"
        );

        // 5. Camera
        let mut s = base_scene.clone();
        s["shots"][0]["camera"][0]["pos"] = json!([0.1, -5, 1.5]);
        assert_ne!(
            key_for(&s, &base_time, &base_shaders, &base_quality, View::Film, ENGINE, 0),
            base_key,
            "camera change must miss"
        );

        // 6. Quality (way)
        let final_quality = Quality {
            size: [16, 9],
            samples: 4,
            ..Quality::named(Quality::FILM).unwrap()
        };
        assert_ne!(
            key_for(&base_scene, &base_time, &base_shaders, &final_quality, View::Film, ENGINE, 0),
            base_key,
            "quality change must miss"
        );

        // 7. Samples
        let more_samples = Quality {
            samples: 8,
            ..base_quality.clone()
        };
        assert_ne!(
            key_for(&base_scene, &base_time, &base_shaders, &more_samples, View::Film, ENGINE, 0),
            base_key,
            "samples change must miss"
        );

        // 8. Size
        let bigger = Quality {
            size: [32, 18],
            ..base_quality.clone()
        };
        assert_ne!(
            key_for(&base_scene, &base_time, &base_shaders, &bigger, View::Film, ENGINE, 0),
            base_key,
            "size change must miss"
        );

        // 9. View
        assert_ne!(
            key_for(&base_scene, &base_time, &base_shaders, &base_quality, View::Clay, ENGINE, 0),
            base_key,
            "view change must miss"
        );

        // 10. Time (strike) and frame number
        let mut other_time = base_time.clone();
        other_time["strikes"]["cue"] = json!(12000);
        assert_ne!(
            key_for(&base_scene, &other_time, &base_shaders, &base_quality, View::Film, ENGINE, 0),
            base_key,
            "time strike change must miss"
        );
        assert_ne!(
            key_for(&base_scene, &base_time, &base_shaders, &base_quality, View::Film, ENGINE, 1),
            base_key,
            "frame number change must miss"
        );

        // 11. Engine build
        assert_ne!(
            key_for(&base_scene, &base_time, &base_shaders, &base_quality, View::Film, "0.1.0 otherbuild", 0),
            base_key,
            "engine build change must miss"
        );

        // Undo back to original inputs must hit byte-identical pixels on disk (and across restart).
        let dir = tempfile::tempdir().unwrap();
        let disk = Disk {
            root: dir.path().to_path_buf(),
            limit: 1024 * 1024,
        };
        let scene_id = Digest::of(b"scene-path");
        let original = Raster::new([2, 1], Pixels::Rgba8, vec![10, 20, 30, 255, 40, 50, 60, 255]).unwrap();
        disk.write_with_space(scene_id, base_key, Kind::Quick, &original, true, ample)
            .unwrap();
        let edited_key = key_for(&base_scene, &base_time, &other_shaders, &base_quality, View::Film, ENGINE, 0);
        assert!(disk.read(scene_id, edited_key, Kind::Quick).is_none());
        let undo_key = key_for(&base_scene, &base_time, &base_shaders, &base_quality, View::Film, ENGINE, 0);
        assert_eq!(undo_key, base_key);
        let recovered = disk.read(scene_id, undo_key, Kind::Quick).unwrap();
        assert_eq!(&*recovered.data, &*original.data);
    }

    #[test]
    fn cache_never_writes_beside_scene() {
        let dir = tempfile::tempdir().unwrap();
        let scene_dir = dir.path().join("shot");
        let cache_dir = dir.path().join("cache");
        std::fs::create_dir_all(&scene_dir).unwrap();
        std::fs::create_dir_all(&cache_dir).unwrap();
        let scene_file = scene_dir.join("one.scene.json");
        std::fs::write(&scene_file, "{}").unwrap();

        let beside = Disk {
            root: scene_dir.join("frames-v1"),
            limit: 1024 * 1024,
        };
        assert!(
            disk_for_scene(beside, &scene_file).is_none(),
            "cache inside scene directory must be refused"
        );

        let separate = Disk {
            root: cache_dir.join("frames-v1"),
            limit: 1024 * 1024,
        };
        assert!(
            disk_for_scene(separate, &scene_file).is_some(),
            "separate cache directory must be allowed"
        );
    }

    #[test]
    fn cache_render_final_png16_reused_by_playback_store() {
        let dir = tempfile::tempdir().unwrap();
        let disk = Disk {
            root: dir.path().to_path_buf(),
            limit: 1024 * 1024,
        };
        let scene = Digest::of(b"final-scene");
        let key = Digest::of(b"final-frame-0");
        let other_key = Digest::of(b"other-engine-frame");
        let rgb16: Vec<u16> = vec![100, 2000, 65000, 1234, 5678, 9012];
        let image = Image::from_u16(
            Extent2D::new(2, 1).unwrap(),
            PixelFormat::Rgb16,
            ColorSpace::Srgb,
            rgb16.clone(),
        )
        .unwrap();
        let frame = Frame::from_color(FrameMetadata::new(0), image).unwrap();

        let writer = Writer::start_with_space(disk.clone(), scene, 1024 * 1024, ample).unwrap();
        let publisher = writer.publisher();
        publisher.film_png(&drawn::kept(&key), &frame);
        let mut wrong_engine = other_key.0.to_vec();
        wrong_engine.extend_from_slice(b"0.1.0 foreign");
        publisher.film_png(&wrong_engine, &frame);
        drop(publisher);
        writer.finish();

        // Only the matching engine build is kept, and its RGBA16 pixels match byte-for-byte.
        assert!(disk.read(scene, other_key, Kind::Final).is_none());
        let kept = disk.read(scene, key, Kind::Final).expect("final frame on disk");
        assert_eq!(kept.size, [2, 1]);
        assert!(kept.pixels == Pixels::Rgba16);
        let mut expected = Vec::new();
        for pixel in rgb16.chunks_exact(3) {
            for c in pixel {
                expected.extend_from_slice(&c.to_le_bytes());
            }
            expected.extend_from_slice(&[255, 255]);
        }
        assert_eq!(&*kept.data, &expected);
        assert!(disk.read(scene, key, Kind::Preview).is_some());
        let inv: Inventory = disk.inventory(scene).unwrap();
        assert!(inv.contains(key, Kind::Final));
        assert!(inv.contains(key, Kind::Preview));
        assert_eq!(MIN_FREE, 40_000_000_000);
    }

    fn ample(_: &std::path::Path) -> std::io::Result<u64> {
        Ok(MIN_FREE + 1024 * 1024)
    }
}
