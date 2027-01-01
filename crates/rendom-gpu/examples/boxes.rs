//! Falling boxes through a ray query: the whole path from Slang source to pixels in main memory.
//!
//! `cargo run --release -p rendom-gpu --example boxes -- --boxes 200 --out boxes.ppm`
use rendom_gpu::{Device, DeviceOptions, Error, Format, ImageDesc, Result, ShapeRef, ShapeTable, Speed};
use rendom_graph::{Graph, Runner};
use rendom_shader::{Compiler, ShaderSource};
use sha2::{Digest, Sha256};
use std::time::Instant;

const HELP: &str = "boxes: falling boxes, drawn with ray queries
  --boxes N      how many boxes (200)
  --samples N    time samples for each frame (4)
  --frames N     frames to draw; the last one is written (3)
  --size WxH     (540x960)
  --time S       film time of the first frame in seconds (1.5)
  --target MS    planned length of one submission
  --share S      largest share of the card, 0 to 1
  --gentle       short submissions and low priority
  --validate     with the validation layer
  --out FILE     write the last frame as PPM
  --json         one JSON object for each frame";

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Params {
    width: u32,
    height: u32,
    boxes: u32,
    sample: u32,
    samples: u32,
    time: f32,
    shape: ShapeRef,
}

struct Args {
    boxes: u32,
    samples: u32,
    frames: u32,
    size: (u32, u32),
    time: f32,
    target: Option<f64>,
    share: Option<f64>,
    gentle: bool,
    validate: bool,
    json: bool,
    out: Option<String>,
}

fn args() -> Result<Args> {
    let mut a = Args {
        boxes: 200,
        samples: 4,
        frames: 3,
        size: (540, 960),
        time: 1.5,
        target: None,
        share: None,
        gentle: false,
        validate: false,
        json: false,
        out: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let bad = |v: &str| Error::new("ARGUMENT", format!("'{v}' does not fit {k}"), HELP);
        let mut next = || it.next().ok_or_else(|| bad("nothing"));
        match k.as_str() {
            "--boxes" => a.boxes = next().and_then(|v| v.parse().map_err(|_| bad(&v)))?,
            "--samples" => a.samples = next().and_then(|v| v.parse().map_err(|_| bad(&v)))?,
            "--frames" => a.frames = next().and_then(|v| v.parse().map_err(|_| bad(&v)))?,
            "--time" => a.time = next().and_then(|v| v.parse().map_err(|_| bad(&v)))?,
            "--size" => {
                a.size = next().and_then(|v| {
                    v.split_once('x')
                        .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
                        .ok_or_else(|| bad(&v))
                })?
            }
            "--target" => a.target = Some(next().and_then(|v| v.parse().map_err(|_| bad(&v)))?),
            "--share" => a.share = Some(next().and_then(|v| v.parse().map_err(|_| bad(&v)))?),
            "--out" => a.out = Some(next()?),
            "--gentle" => a.gentle = true,
            "--validate" => a.validate = true,
            "--json" => a.json = true,
            "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            _ => {
                return Err(Error::new(
                    "ARGUMENT",
                    format!("unknown argument {k}"),
                    HELP,
                ));
            }
        }
    }
    Ok(a)
}

fn draw(a: &Args) -> Result<()> {
    let start = Instant::now();
    let gpu = Device::new(DeviceOptions {
        speed: if a.gentle { Speed::Gentle } else { Speed::Full },
        validation: a.validate,
        ..Default::default()
    })?;
    let opened = start.elapsed();
    let compiler = Compiler::new();
    let kernel = |file: &str| -> Result<_> {
        let s = compiler.compile(&ShaderSource::file(format!(
            "{}/examples/shaders/{file}",
            env!("CARGO_MANIFEST_DIR")
        )))?;
        let k = gpu.kernel(&s)?;
        eprintln!(
            "{}: Slang {:.1} ms{}, driver {:.1} ms{}",
            s.name,
            s.time.as_secs_f64() * 1e3,
            if s.from_cache { " (cache)" } else { "" },
            k.time().as_secs_f64() * 1e3,
            if k.from_cache() { " (cache)" } else { "" }
        );
        Ok(k)
    };
    let start = Instant::now();
    let (place, trace) = (kernel("move.slang")?, kernel("trace.slang")?);
    eprintln!(
        "{}, driver {}, open in {:.0} ms, shaders ready in {:.1} ms",
        gpu.info().name,
        gpu.info().driver,
        opened.as_secs_f64() * 1e3,
        start.elapsed().as_secs_f64() * 1e3
    );

    let shape = gpu.unit_box()?;
    let shapes = ShapeTable::from_shapes(vec![shape]);
    let shape_ref = shapes.reference(0);
    let shape_table = gpu.upload_shapes(shapes)?;
    let scene = gpu.scene_accel("boxes", a.boxes, &shape_table)?;
    let mut runner = Runner::new(&gpu);
    let mut pace = runner.pace();
    pace.target_ms = a.target.unwrap_or(pace.target_ms);
    pace.share = a.share.unwrap_or(pace.share);
    runner.set_pace(pace);
    let (mut gpu_ms, mut wall_ms, mut longest) = (vec![], vec![], vec![]);
    let (w, h) = a.size;
    let mut last = vec![];
    for f in 0..a.frames {
        let mut g = Graph::new(format!("frame {f}"));
        let instances = g.temp_instances("instances", a.boxes);
        let shape_table = g.buffer(shape_table.buffer());
        let sum = g.temp_image("sum", ImageDesc::new(w, h, Format::Rgba32Float));
        let scene = g.accel(&scene);
        for s in 0..a.samples {
            let time = a.time + (f as f32 + 0.5 * s as f32 / a.samples as f32) / 24.0;
            let p = Params {
                width: w,
                height: h,
                boxes: a.boxes,
                sample: s,
                samples: a.samples,
                time,
                shape: shape_ref,
            };
            g.pass("move", &place)
                .constants("params", &p)
                .read("shape_table", shape_table)
                .write("instances", instances)
                .threads([a.boxes, 1, 1]);
            g.build_scene("build", scene, instances, a.boxes);
            let pass = g
                .pass("trace", &trace)
                .constants("params", &p)
                .read("scene", scene);
            // the first sample writes every pixel, the others add
            if s == 0 {
                pass.write("sum", sum)
            } else {
                pass.update("sum", sum)
            }
            .threads([w, h, 1]);
        }
        let pixels = g.read_back(sum);
        let done = runner.run(g)?;
        let r = &done.report;
        let hash: String = Sha256::digest(done.bytes(pixels)?)
            .iter()
            .take(8)
            .map(|b| format!("{b:02x}"))
            .collect();
        if a.json {
            println!(
                "{{\"pixels\":\"{hash}\",\"report\":{}}}",
                serde_json::to_string(r).unwrap_or_default()
            );
        } else {
            let passes: Vec<_> = r
                .passes
                .iter()
                .map(|p| format!("{} {:.3}", p.name, p.ms))
                .collect();
            println!(
                "{}: GPU {:.3} ms ({}), wall {:.1} ms, {} submissions, longest {:.2} ms, pixels {hash}",
                r.frame,
                r.gpu_ms,
                passes.join(", "),
                r.wall_ms,
                r.submissions,
                r.longest_submission_ms
            );
        }
        gpu_ms.push(r.gpu_ms);
        wall_ms.push(r.wall_ms);
        longest.push(r.longest_submission_ms);
        last = done.values::<[f32; 4]>(pixels)?;
    }
    let show = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        let at = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
        format!("{:.2} / {:.2} / {:.2}", at(0.5), at(0.95), at(1.0))
    };
    if a.frames > 0 {
        eprintln!(
            "{} frames, median / 95th / largest in ms: GPU {}, wall {}, longest submission {}",
            a.frames,
            show(gpu_ms),
            show(wall_ms),
            show(longest)
        );
    }
    if let Some(out) = &a.out {
        let mut file = format!("P6\n{w} {h}\n255\n").into_bytes();
        file.extend(last.iter().flat_map(|p| {
            [0, 1, 2].map(|c| ((p[c] / p[3]).clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8)
        }));
        std::fs::write(out, file).map_err(|e| {
            Error::new(
                "FILE",
                format!("Cannot write {out}: {e}"),
                "Give --out a path that can be written.",
            )
        })?;
        eprintln!("wrote {out}");
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    let a = match args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return 2.into();
        }
    };
    match draw(&a) {
        Ok(()) => 0.into(),
        Err(e) if a.json => {
            println!(
                "{{\"error\":{}}}",
                serde_json::to_string(&e).unwrap_or_default()
            );
            1.into()
        }
        Err(e) => {
            eprintln!("{e}");
            1.into()
        }
    }
}
