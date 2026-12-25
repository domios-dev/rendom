//! Stills and clips of the scenes in `examples/scenes`.
//!
//! `cargo run --release -p rendom-look --example stills -- tower --frame 112 --quality final --out out/look`
#[path = "stage/mod.rs"]
mod stage;

use rendom_image::{ColorSpace, Extent2D, Image, PixelFormat};
use rendom_output::{PngWriteOptions, write_png};
use rendom_render::Quality;
use stage::{Any, Player, card, load};
use std::path::PathBuf;
use std::time::Instant;

const HELP: &str = "stills SCENE [options]
  SCENE           a file of examples/scenes without .json: tower, stone, window, water, lights, beam, many, opening, opening_water, shafts;
                  or the path of a scene of a film without .json, with time.json beside it
  --quality NAME  draft or final (draft)
  --size WxH      another size
  --samples N     another number of samples
  --frame N       first frame (0)
  --frames N      so many frames, one file each (1)
  --set L.V=N     another value of a look, as often as you like: fog.dense=0.1, moon.colour=1,0.8,0.5
  --watch         draw again whenever the scene file changes
  --share         also write the share of light at what is seen, as share_NAME.png
  --times         time of each pass; with --repeat N the median of N frames
  --repeat N      draw the same frame N times
  --values        print all kinds of looks and their values
  --out DIR       folder for the PNG files (out/look)
  --name TEXT     name of the files (that of the scene)";

struct Args {
    scene: String,
    size: [u32; 2],
    samples: u32,
    frame: u32,
    frames: u32,
    set: Vec<String>,
    watch: bool,
    share: bool,
    times: bool,
    repeat: u32,
    out: PathBuf,
    name: String,
}

fn args() -> Any<Args> {
    let mut words = std::env::args().skip(1);
    let scene = words.next().unwrap_or("--help".into());
    if scene == "--values" {
        println!("{}", rendom_look::table());
        std::process::exit(0);
    }
    if scene.starts_with('-') {
        println!("{HELP}");
        std::process::exit(if scene == "--help" { 0 } else { 2 });
    }
    let q = Quality::named("draft")?;
    let mut a = Args {
        name: scene.clone(),
        scene,
        size: q.size,
        samples: q.samples,
        frame: 0,
        frames: 1,
        set: vec![],
        watch: false,
        share: false,
        times: false,
        repeat: 1,
        out: "out/look".into(),
    };
    while let Some(word) = words.next() {
        let mut next = || words.next().ok_or(format!("{word} needs a value"));
        match word.as_str() {
            "--quality" => {
                let q = Quality::named(&next()?)?;
                (a.size, a.samples) = (q.size, q.samples);
            }
            "--size" => {
                let text = next()?;
                let (w, h) = text.split_once('x').ok_or("--size is WxH")?;
                a.size = [w.parse()?, h.parse()?];
            }
            "--samples" => a.samples = next()?.parse()?,
            "--frame" => a.frame = next()?.parse()?,
            "--frames" => a.frames = next()?.parse()?,
            "--repeat" => a.repeat = next()?.parse()?,
            "--set" => a.set.push(next()?),
            "--watch" => a.watch = true,
            "--share" => a.share = true,
            "--times" => a.times = true,
            "--out" => a.out = next()?.into(),
            "--name" => a.name = next()?,
            other => return Err(format!("unknown word {other}\n{HELP}").into()),
        }
    }
    if a.size.contains(&0) || a.samples == 0 || a.frames == 0 || a.repeat == 0 {
        return Err("size, samples, frames and repeat must be above 0".into());
    }
    Ok(a)
}

fn median(mut v: Vec<f64>) -> [f64; 2] {
    v.sort_by(f64::total_cmp);
    [0.5, 0.95].map(|p| v[((v.len() - 1) as f64 * p).round() as usize])
}

fn run(a: &Args) -> Any<()> {
    std::fs::create_dir_all(&a.out)?;
    let gpu = card()?;
    let file = stage::scenes().join(format!("{}.json", a.scene));
    let changed = || std::fs::metadata(&file).and_then(|m| m.modified()).ok();
    loop {
        let seen = changed();
        let start = Instant::now();
        let play = load(&a.scene, &a.set)?;
        let mut player = Player::new(&gpu, &play)?;
        eprintln!("ready after {:.0} ms", start.elapsed().as_secs_f64() * 1e3);
        for frame in a.frame..a.frame + a.frames {
            let mut reports = vec![];
            for n in 0..a.repeat {
                let picture = player.draw(frame, a.size, a.samples)?;
                if n + 1 == a.repeat {
                    let name = if a.frames > 1 {
                        format!("{}_{frame:04}.png", a.name)
                    } else {
                        format!("{}.png", a.name)
                    };
                    write_png(
                        &a.out.join(&name),
                        &picture.image()?,
                        PngWriteOptions::default(),
                    )?;
                    if a.share {
                        let grey = picture.share.iter().map(|v| (v * 255.0 + 0.5) as u8);
                        let size = Extent2D::new(a.size[0], a.size[1])?;
                        let image = Image::from_u8(
                            size,
                            PixelFormat::R8,
                            ColorSpace::Data,
                            grey.collect(),
                        )?;
                        write_png(
                            &a.out.join(format!("share_{name}")),
                            &image,
                            PngWriteOptions::default(),
                        )?;
                    }
                    eprintln!(
                        "{name}: card {:.0} ms, {:.0} ms since the start",
                        picture.report.gpu_ms,
                        start.elapsed().as_secs_f64() * 1e3
                    );
                }
                reports.push(picture.report);
            }
            if a.times {
                let samples = f64::from(a.samples);
                println!(
                    "| Pass | ms per frame, median | 95 % | ms per sample |\n|---|---|---|---|"
                );
                // The first frame also places what it holds, so passes are met by name.
                for pass in &reports[0].passes {
                    let time = |r: &rendom_graph::Report| {
                        let found = r.passes.iter().find(|p| p.name == pass.name);
                        found.map_or(0.0, |p| p.ms)
                    };
                    let [m, high] = median(reports.iter().map(time).collect());
                    println!(
                        "| {} | {m:.2} | {high:.2} | {:.3} |",
                        pass.name,
                        m / samples
                    );
                }
                let [m, high] = median(reports.iter().map(|r| r.gpu_ms).collect());
                println!("| **all** | {m:.1} | {high:.1} | {:.3} |", m / samples);
            }
        }
        if !a.watch {
            return Ok(());
        }
        while changed() == seen {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
}

fn main() -> std::process::ExitCode {
    match args().and_then(|a| run(&a)) {
        Ok(()) => 0.into(),
        Err(e) => {
            eprintln!("{e}");
            1.into()
        }
    }
}
