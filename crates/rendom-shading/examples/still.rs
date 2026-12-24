//! Blocks and spheres of every material under one key light and one rim light.
//!
//! `cargo run --release -p rendom-shading --example still -- --scene slate --out slate.png`
#[path = "studio/mod.rs"]
mod studio;

use rendom_gpu::{Error, Speed};
use rendom_shading::{Look, ParamSet, params};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};
use studio::{SCENES, Studio, StudioSet, scene};

const HELP: &str = "still: one block, a stack or spheres under one key light and one rim light
  --scene NAME     (slate) see below
  --params FILE    values that differ from the defaults, as JSON: {\"look\": {\"slate\": {\"roughness\": 0.8}}, \"studio\": {}}
  --out FILE       (still.png)
  --size WxH       (540x960)
  --samples N      paths for each pixel (16)
  --frames N       a clip: out_0000.png and so on, 24 for each second; ripples run, and the camera leaves the wall of `away`
  --watch          stay, and draw again each time the file of parameters changes
  --table          print the table of all parameters
  --defaults       print a file with all defaults
  --gentle         short submissions and low priority";

struct Args {
    scene: String,
    params: Option<PathBuf>,
    out: PathBuf,
    size: (u32, u32),
    samples: u32,
    frames: u32,
    watch: bool,
    gentle: bool,
}

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;

fn bad(message: String) -> Error {
    Error::new("ARGUMENT", message, format!("{HELP}\n  scenes: {SCENES}"))
}

fn args() -> Result<Args, Error> {
    let mut a = Args {
        scene: "slate".into(),
        params: None,
        out: "still.png".into(),
        size: (540, 960),
        samples: 16,
        frames: 0,
        watch: false,
        gentle: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut next = || it.next().ok_or_else(|| bad(format!("{k} needs a value")));
        match k.as_str() {
            "--scene" => a.scene = next()?,
            "--params" => a.params = Some(next()?.into()),
            "--out" => a.out = next()?.into(),
            "--samples" => {
                let v = next()?;
                a.samples = v
                    .parse()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or_else(|| bad(format!("{v} is no number of samples")))?
            }
            "--size" => {
                let v = next()?;
                a.size = v
                    .split_once('x')
                    .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
                    .filter(|(w, h)| (1..=8192).contains(w) && (1..=8192).contains(h))
                    .ok_or_else(|| bad(format!("{v} is no size")))?
            }
            "--frames" => {
                let v = next()?;
                a.frames = v
                    .parse()
                    .map_err(|_| bad(format!("{v} is no number of frames")))?
            }
            "--watch" => a.watch = true,
            "--gentle" => a.gentle = true,
            "--table" => {
                print!(
                    "{}\n## Studio of the examples\n\n{}",
                    params::table::<Look>(),
                    params::table::<StudioSet>()
                );
                std::process::exit(0)
            }
            "--defaults" => {
                let all = serde_json::json!({"look": Look::default().to_json(), "studio": StudioSet::default().to_json()});
                println!("{all:#}");
                std::process::exit(0)
            }
            "--help" => {
                println!("{HELP}\n  scenes: {SCENES}");
                std::process::exit(0)
            }
            _ => return Err(bad(format!("unknown argument {k}"))),
        }
    }
    Ok(a)
}

/// Defaults plus the file.
fn read(file: Option<&Path>) -> Outcome<(Look, StudioSet)> {
    let (mut look, mut studio) = (Look::default(), StudioSet::default());
    if let Some(f) = file {
        let text =
            std::fs::read_to_string(f).map_err(|e| format!("Cannot read {}: {e}", f.display()))?;
        let parts: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", f.display()))?;
        for (part, values) in parts {
            match part.as_str() {
                "look" => look.read_json(&values.to_string())?,
                "studio" => studio.read_json(&values.to_string())?,
                _ => {
                    return Err(
                        format!("{}: '{part}' is neither look nor studio", f.display()).into(),
                    );
                }
            }
        }
    }
    Ok((look, studio))
}

fn changed(file: &Path) -> Option<SystemTime> {
    std::fs::metadata(file).and_then(|m| m.modified()).ok()
}

fn run(a: &Args) -> Outcome<()> {
    let start = Instant::now();
    let mut shot = scene(&a.scene).ok_or_else(|| bad(format!("There is no scene {}", a.scene)))?;
    (shot.size, shot.samples) = (a.size, a.samples);
    // mistakes in the file are told before the card is opened
    let (mut look, mut light) = read(a.params.as_deref())?;
    let mut studio = Studio::open(if a.gentle { Speed::Gentle } else { Speed::Full }, None)?;
    if a.frames > 0 {
        let name = a.out.with_extension("");
        for f in 0..a.frames {
            let mut s = shot.clone();
            (s.time, s.film_frame) = (f as f32 / 24.0, f);
            if a.scene.starts_with("away") {
                // the same share further with each frame, 16 times in all
                s = s.away(16f32.powf(f as f32 / a.frames as f32));
            }
            let file = format!("{}_{f:04}.png", name.display());
            studio
                .draw(&s, &look, &light, false)?
                .save(Path::new(&file))?;
        }
        println!(
            "{}",
            serde_json::json!({"frames": a.frames, "first": format!("{}_0000.png", name.display()), "ms": start.elapsed().as_secs_f64() * 1e3})
        );
        return Ok(());
    }
    let mut begun = start;
    let mut seen = a.params.as_deref().and_then(changed);
    loop {
        let compiled = studio.compiled;
        let picture = studio.draw(&shot, &look, &light, false)?;
        picture.save(&a.out)?;
        println!(
            "{}",
            serde_json::json!({
                "out": a.out, "scene": a.scene, "size": [a.size.0, a.size.1], "samples": a.samples,
                "ms": begun.elapsed().as_secs_f64() * 1e3, "gpu_ms": picture.report.gpu_ms,
                "compiled": if begun == start { studio.compiled } else { studio.compiled - compiled },
                "brightest": picture.pixels.iter().map(|p| p[0].max(p[1]).max(p[2])).max(),
            })
        );
        let Some(file) = a.params.as_deref().filter(|_| a.watch) else {
            return Ok(());
        };
        loop {
            std::thread::sleep(Duration::from_millis(10));
            let now = changed(file);
            if now.is_none() || now == seen {
                continue;
            }
            seen = now;
            begun = Instant::now();
            match read(Some(file)) {
                Ok(v) => {
                    (look, light) = v;
                    break;
                }
                // half written or wrong: keep the picture, say why, wait for the next change
                Err(e) => eprintln!("{e}"),
            }
        }
    }
}

fn main() -> std::process::ExitCode {
    match args().map_err(Into::into).and_then(|a| run(&a)) {
        Ok(()) => 0.into(),
        Err(e) => {
            eprintln!("{e}");
            1.into()
        }
    }
}
