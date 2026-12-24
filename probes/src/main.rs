//! Throwaway probes behind docs/measurements.md. Never imported by the engine.
mod compile;
mod crowd;
mod render;
mod shader;
mod vk;
mod wg;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use render::*;
use serde_json::{Value, json};
use sha2::Digest;
use std::collections::HashMap;
use std::time::{Duration, Instant};
use vk::{Priority, QueueKind};

#[derive(Parser)]
struct Cli { #[command(subcommand)] cmd: Cmd }

#[derive(Args, Clone)]
struct Common {
    #[arg(long, default_value_t = 3000)] boxes: u32,
    #[arg(long, default_value_t = 8)] time_samples: u32,
    /// measured repeats after the warm-up
    #[arg(long, default_value_t = 60)] repeats: usize,
    /// seconds of warm-up: this card needs about 6 s of work to reach its full clock
    #[arg(long, default_value_t = 7.0)] warm: f64,
    /// run with the Khronos validation layer; exits 3 if it complains
    #[arg(long)] validate: bool,
    /// compact JSON (always JSON; without this it is indented)
    #[arg(long)] json: bool,
}
#[derive(Subcommand)]
enum Cmd {
    /// Draws one frame to a PNG
    Still { #[command(flatten)] c: Common, #[arg(long)] out: String, #[arg(long, value_enum, default_value = "inst")] kind: Kind, #[arg(long, value_enum, default_value = "query")] api: Api, #[arg(long, value_enum, default_value = "shader")] field: Field, #[arg(long)] glsl: bool, #[arg(long, default_value_t = FILM_TIME)] time: f32 },
    /// Question 1: the same frame on raw Vulkan and on wgpu
    Api { #[command(flatten)] c: Common, /// also write the pictures here
        #[arg(long)] out: Option<String> },
    /// Question 2: how pieces enter the acceleration structure
    Accel { #[command(flatten)] c: Common },
    /// Question 3: ray query or ray tracing pipeline
    Pipeline { #[command(flatten)] c: Common },
    /// Question 4: the field in the shader or in the acceleration structure
    Field { #[command(flatten)] c: Common },
    /// Question 5: Slang and GLSL, compile and reload times, error messages
    Compile { #[command(flatten)] c: Common, /// about this many lines per shader
        #[arg(long, default_value_t = 1000)] lines: usize },
    /// Question 6: do the passes add up
    Timing { #[command(flatten)] c: Common },
    /// Question 7: short submissions, next to a second process that wants the card 60 times a second
    Gentle { #[command(flatten)] c: Common, /// how many submissions may wait on the card
        #[arg(long, default_value_t = 1)] depth: usize, /// rounds through all settings
        #[arg(long, default_value_t = 5)] rounds: usize, /// frames per setting and round
        #[arg(long, default_value_t = 4)] frames: usize },
    /// Question 8: is the picture the same
    Same { #[command(flatten)] c: Common },
    /// Question 9a: up to a million pieces, and pieces that have landed
    Pieces { #[command(flatten)] c: Common },
    /// Question 9b, 9c: two million dust points, drawn as splats or put into the ray structure
    Dust { #[command(flatten)] c: Common, #[arg(long, default_value_t = 2_000_000)] points: u32, /// pictures go here
        #[arg(long)] out: Option<String> },
    /// One frame, printed as a hash (question 8 starts this as a second process)
    Hash { #[command(flatten)] c: Common, #[arg(long, default_value_t = FILM_TIME)] time: f32 },
    /// A tiny piece of GPU work 60 times a second (question 7 starts this)
    Ping { /// 0: until stdin closes
        #[arg(long, default_value_t = 3.0)] seconds: f64 },
    /// Proves that the validation layer is there: makes one deliberate mistake
    Fault,
}

pub fn stat(v: &[f64]) -> Value {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let at = |q: f64| s[((s.len() as f64 * q).ceil() as usize).clamp(1, s.len()) - 1];
    let r = |x: f64| (x * 1e4).round() / 1e4;
    json!({ "median": r(at(0.5)), "p95": r(at(0.95)), "min": r(s[0]), "max": r(*s.last().unwrap()), "n": s.len() })
}

type Draw<'a> = Box<dyn FnMut() -> Result<Times> + 'a>;
struct Variant<'a> { name: String, extra: Value, draw: Draw<'a> }
fn variant(name: impl Into<String>, r: &Renderer, n: u32) -> Variant<'_> {
    Variant { name: name.into(), extra: json!({ "memory_bytes": r.memory }), draw: Box::new(move || r.frame(FILM_TIME, n, Marks::Passes)) }
}

/// Repeats the frame of every variant in turn (so that a change of clock or a busy desktop hits all of them alike)
/// and reports every pass per time sample, and the whole.
fn bench(mut vs: Vec<Variant>, c: &Common) -> Result<Vec<Value>> {
    let mut all: Vec<Vec<Times>> = vs.iter().map(|_| vec![]).collect();
    let warm = Instant::now();
    while warm.elapsed().as_secs_f64() < c.warm { for v in &mut vs { (v.draw)()?; } }
    for _ in 0..c.repeats { for (i, v) in vs.iter_mut().enumerate() { all[i].push((v.draw)()?); } }
    let n = c.time_samples as f64;
    Ok(vs.iter().zip(&all).map(|(v, all)| {
        let col = |f: &dyn Fn(&Times) -> f64| stat(&all.iter().map(f).collect::<Vec<_>>());
        let mut o = json!({
            "variant": v.name,
            "ms_per_time_sample": { "move": col(&|t| t.sum("move") / n), "build": col(&|t| (t.sum("blas") + t.sum("tlas") + t.sum("build")) / n), "trace": col(&|t| t.sum("trace") / n) },
            "passes_ms_per_frame": all[0].passes.keys().map(|k| (k.to_string(), col(&|t| t.sum(k)))).collect::<serde_json::Map<_, _>>(),
            "frame_gpu_ms": col(&|t| t.gpu), "frame_wall_ms": col(&|t| t.wall), "cpu_record_ms": col(&|t| t.record),
        });
        if let Some(e) = v.extra.as_object() { for (k, x) in e { o[k] = x.clone(); } }
        eprintln!("{:30} build {:>7} trace {:>7} per sample, frame {:>8} p95 {:>8}, wall {:>8}, record {:>7}", v.name, o["ms_per_time_sample"]["build"]["median"], o["ms_per_time_sample"]["trace"]["median"], o["frame_gpu_ms"]["median"], o["frame_gpu_ms"]["p95"], o["frame_wall_ms"]["median"], o["cpu_record_ms"]["median"]);
        o
    }).collect())
}

pub fn png(path: &str, w: u32, h: u32, raw: &[u8], n: u32) -> Result<()> {
    let px: Vec<u8> = raw.chunks_exact(16).flat_map(|p| {
        [0, 4, 8].map(|o| {
            let x = f32::from_le_bytes(p[o..o + 4].try_into().unwrap()) / n as f32 * 1.6;
            let y = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
            (y.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8
        })
    }).collect();
    if let Some(d) = std::path::Path::new(path).parent() { std::fs::create_dir_all(d)?; }
    let mut e = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(path)?), w, h);
    e.set_color(png::ColorType::Rgb);
    Ok(e.write_header()?.write_image_data(&px)?)
}
fn hash(raw: &[u8]) -> String { sha2::Sha256::digest(raw).iter().map(|b| format!("{b:02x}")).collect() }
/// How far two pictures are apart: pixels that differ, and the largest difference of a colour (of the mean over the samples).
fn apart(a: &[u8], b: &[u8], n: u32) -> Value {
    let f = |x: &[u8]| f32::from_le_bytes(x.try_into().unwrap());
    let (mut px, mut seen, mut worst) = (0, 0, 0f32);
    for (p, q) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        if p != q { px += 1; let d = [0, 4, 8].map(|o| (f(&p[o..o + 4]) - f(&q[o..o + 4])).abs() / n as f32).into_iter().fold(0.0, f32::max); worst = worst.max(d); seen += (d > 1.0 / 255.0) as u32; }
    }
    json!({ "pixels": px, "by_more_than_1/255": seen, "largest": worst })
}
fn say(c: &Common, v: Value) { println!("{}", if c.json { v.to_string() } else { serde_json::to_string_pretty(&v).unwrap() }) }
/// seconds on the clock both processes share
fn now() -> f64 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64() }
fn myself(args: &[String]) -> Result<std::process::Child> { Ok(std::process::Command::new(std::env::current_exe()?).args(args).stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).spawn()?) }

/// wgpu passes the messages of the validation layer to `log`: count them like our own.
struct Ear;
impl log::Log for Ear {
    fn enabled(&self, _: &log::Metadata) -> bool { true }
    fn log(&self, r: &log::Record) {
        let t = r.args().to_string();
        if r.level() <= log::Level::Warn && !t.contains("oader Message") && !t.contains("loader_") && !t.starts_with("\tobjects: (type: INSTANCE") { vk::COMPLAINTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed); eprintln!("{} {}: {t}", r.level(), r.target()); }
    }
    fn flush(&self) {}
}

fn main() -> Result<()> {
    log::set_logger(&Ear).ok();
    log::set_max_level(log::LevelFilter::Warn);
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Still { c, out, kind, api, field, glsl, time } => {
            vk::environment(c.validate);
            let r = Renderer::new(Config { kind, api, field, glsl, validate: c.validate, ..Config::new(c.boxes) })?;
            let t = r.frame(time, c.time_samples, Marks::Passes)?;
            png(&out, r.cfg.w, r.cfg.h, &r.picture()?, c.time_samples)?;
            say(&c, json!({ "out": out, "gpu_ms": t.gpu }));
        }
        Cmd::Api { c, out } => {
            vk::environment(c.validate);
            let n = c.time_samples;
            let base = Config { validate: c.validate, ..Config::new(c.boxes) };
            let vks = [Kind::Inst, Kind::Mesh].map(|kind| Renderer::new(Config { kind, ..base }));
            let [a, b] = vks; let vks = [("ash inst (GPU)", a?), ("ash mesh", b?)];
            let fl = wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD;
            let mut wgs = vec![];
            for (kind, code) in [(Kind::Inst, wg::Code::Spirv), (Kind::Mesh, wg::Code::Spirv), (Kind::Mesh, wg::Code::WgslChecked), (Kind::Mesh, wg::Code::WgslUnchecked), (Kind::Inst, wg::Code::WgslChecked)] {
                let how = if kind == Kind::Inst { "inst (CPU)" } else { "mesh" };
                wgs.push((format!("wgpu {how} {code:?}").to_lowercase(), wg::Wg::new(c.boxes, base.w, base.h, kind, code, fl, c.validate)?));
            }
            let mut vs: Vec<Variant> = vks.iter().map(|(s, r)| variant(*s, r, n)).collect();
            vs.extend(wgs.iter_mut().map(|(s, w)| Variant { name: s.clone(), extra: json!({}), draw: Box::new(move || w.frame(FILM_TIME, n)) }));
            let rows = bench(vs, &c)?;
            let first = [vks[0].1.picture()?, vks[1].1.picture()?];
            let mut diffs = vec![];
            for (s, w) in &wgs {
                let p = w.picture()?;
                diffs.push(json!({ "variant": s, "against the same strategy on ash": apart(&first[s.contains("mesh") as usize], &p, n) }));
                if let Some(d) = &out { png(&format!("{d}/{}.png", s.replace(' ', "_")), base.w, base.h, &p, n)?; }
            }
            say(&c, json!({ "question": 1, "boxes": c.boxes, "time_samples": n, "variants": rows, "pictures": diffs }));
        }
        Cmd::Accel { c } => {
            vk::environment(c.validate);
            let mut rs = vec![];
            for kind in [Kind::Inst, Kind::Mesh, Kind::Aabb] {
                for mode in [Mode::FastBuild, Mode::FastTrace, Mode::Refit] {
                    rs.push((format!("{kind:?}/{mode:?}").to_lowercase(), Renderer::new(Config { kind, mode, validate: c.validate, ..Config::new(c.boxes) })?));
                }
            }
            let rows = bench(rs.iter().map(|(s, r)| variant(s.clone(), r, c.time_samples)).collect(), &c)?;
            say(&c, json!({ "question": 2, "boxes": c.boxes, "time_samples": c.time_samples, "variants": rows }));
        }
        Cmd::Pipeline { c } => {
            vk::environment(c.validate);
            let mut rs = vec![];
            for kind in [Kind::Inst, Kind::Mesh] { for api in [Api::Query, Api::Pipeline, Api::Reorder] {
                rs.push((format!("{kind:?} {api:?}").to_lowercase(), Renderer::new(Config { kind, api, validate: c.validate, ..Config::new(c.boxes) })?));
            } }
            let rows = bench(rs.iter().map(|(s, r)| variant(s.clone(), r, c.time_samples)).collect(), &c)?;
            say(&c, json!({ "question": 3, "boxes": c.boxes, "time_samples": c.time_samples, "variants": rows }));
        }
        Cmd::Field { c } => {
            vk::environment(c.validate);
            let mut rs = vec![];
            for kind in [Kind::Inst, Kind::Mesh, Kind::Aabb] { for field in [Field::Shader, Field::Accel] {
                rs.push((format!("{kind:?}, field in {field:?}").to_lowercase(), Renderer::new(Config { kind, field, validate: c.validate, ..Config::new(c.boxes) })?));
            } }
            let rows = bench(rs.iter().map(|(s, r)| variant(s.clone(), r, c.time_samples)).collect(), &c)?;
            let d = apart(&rs[0].1.picture()?, &rs[1].1.picture()?, c.time_samples);
            say(&c, json!({ "question": 4, "boxes": c.boxes, "time_samples": c.time_samples, "variants": rows, "inst: shader against accel": d }));
        }
        Cmd::Compile { c, lines } => { vk::environment(c.validate); say(&c, compile::run(c.repeats.min(20), lines, c.validate)?); }
        Cmd::Timing { c } => {
            vk::environment(c.validate);
            let r = Renderer::new(Config { validate: c.validate, ..Config::new(c.boxes) })?;
            let warm = Instant::now();
            while warm.elapsed().as_secs_f64() < c.warm { r.frame(FILM_TIME, c.time_samples, Marks::Passes)?; }
            let (mut a, mut b, mut w) = (vec![], vec![], vec![]);
            for _ in 0..c.repeats {
                a.push(r.frame(FILM_TIME, c.time_samples, Marks::Passes)?);
                b.push(r.frame(FILM_TIME, c.time_samples, Marks::Ends)?);
                w.push(r.frame(FILM_TIME, c.time_samples, Marks::None)?);
            }
            let col = |v: &[Times], f: &dyn Fn(&Times) -> f64| stat(&v.iter().map(f).collect::<Vec<_>>());
            let passes: serde_json::Map<_, _> = ["clear", "move", "tlas", "trace"].iter().map(|k| (k.to_string(), col(&a, &|t| t.sum(k)))).collect();
            say(&c, json!({ "question": 6, "boxes": c.boxes, "time_samples": c.time_samples, "passes_ms": passes,
                "sum_of_passes_ms": col(&a, &|t| t.all()), "whole_with_two_timestamps_only_ms": col(&b, &|t| t.gpu),
                "wall_with_all_timestamps_ms": col(&a, &|t| t.wall), "wall_with_two_ms": col(&b, &|t| t.wall), "wall_without_timestamps_ms": col(&w, &|t| t.wall), "wall_minus_gpu_ms": col(&b, &|t| t.wall - t.gpu) }));
        }
        Cmd::Gentle { c, depth, rounds, frames } => {
            vk::environment(c.validate);
            // the settings take turns, round after round; the second process runs all the time and notes when it asked
            let ping = |s: f64| myself(&["ping".into(), "--seconds".into(), s.to_string()]);
            let samples = |p: std::process::Child| -> Result<Vec<(f64, f64)>> { Ok(serde_json::from_slice(&p.wait_with_output()?.stdout)?) };
            let idle: Vec<f64> = samples(ping(3.0)?)?.iter().map(|x| x.1).collect();
            let mut rs = vec![];
            for (queue, prio) in [(QueueKind::Graphics, Priority::Default), (QueueKind::Graphics, Priority::Low), (QueueKind::Compute, Priority::Default), (QueueKind::Compute, Priority::Low)] {
                rs.push(Renderer::new(Config { queue, prio, validate: c.validate, ..Config::new(c.boxes) })?);
            }
            #[derive(Default)]
            struct Row { costs: HashMap<Unit, f64>, wall: Vec<f64>, longest: Vec<f64>, slices: Vec<f64>, count: Vec<f64>, spans: Vec<(f64, f64)> }
            let targets = [f64::INFINITY, 16.0, 8.0, 4.0];
            let mut rows: Vec<Row> = (0..rs.len() * targets.len()).map(|_| Row::default()).collect();
            let one = |i: usize, costs: &mut HashMap<Unit, f64>| -> Result<(f64, Vec<f64>)> {
                let (r, target) = (&rs[i / targets.len()], targets[i % targets.len()]);
                if target.is_finite() { r.gentle(FILM_TIME, c.time_samples, target, depth, costs) }
                else { let t = r.frame(FILM_TIME, c.time_samples, Marks::Ends)?; Ok((t.wall, vec![t.gpu])) }
            };
            let warm = Instant::now();
            let mut k = 0;
            while warm.elapsed().as_secs_f64() < c.warm || k < 3 { for (i, r) in rows.iter_mut().enumerate() { one(i, &mut r.costs)?; } k += 1; }
            let mut p = myself(&["ping".into(), "--seconds".into(), "0".into()])?;
            std::thread::sleep(Duration::from_millis(700));
            for _ in 0..rounds {
                for (i, r) in rows.iter_mut().enumerate() {
                    let a = now();
                    for _ in 0..frames {
                        let (wall, l) = one(i, &mut r.costs)?;
                        r.wall.push(wall); r.longest.push(l.iter().copied().fold(0.0, f64::max)); r.count.push(l.len() as f64); r.slices.extend(l);
                    }
                    r.spans.push((a, now()));
                }
            }
            drop(p.stdin.take());                         // tells the second process to stop
            let late = samples(p)?;
            let mut out = vec![];
            for (i, r) in rows.iter().enumerate() {
                let (cfg, target) = (&rs[i / targets.len()].cfg, targets[i % targets.len()]);
                let l: Vec<f64> = late.iter().filter(|(t, _)| r.spans.iter().any(|(a, b)| t >= a && t < b)).map(|x| x.1).collect();
                let v = json!({ "queue": format!("{:?}", cfg.queue), "priority": format!("{:?}", cfg.prio), "target_ms": if target.is_finite() { json!(target) } else { json!("whole") },
                    "frame_wall_ms": stat(&r.wall), "submissions": stat(&r.count), "submission_ms": stat(&r.slices), "longest_submission_ms": stat(&r.longest), "second_process_ms": stat(&l) });
                let m = |k: &str, q: &str| v[k][q].as_f64().unwrap();
                eprintln!("{:8} {:7} {target:>4}: frame {:7.1} p95 {:7.1} | submissions {:4} longest median {:6.1} max {:6.1} | second process median {:5.2} p95 {:5.2} max {:5.2}", format!("{:?}", cfg.queue), format!("{:?}", cfg.prio),
                    m("frame_wall_ms", "median"), m("frame_wall_ms", "p95"), m("submissions", "median"), m("longest_submission_ms", "median"), m("longest_submission_ms", "max"), m("second_process_ms", "median"), m("second_process_ms", "p95"), m("second_process_ms", "max"));
                out.push(v);
            }
            say(&c, json!({ "question": 7, "boxes": c.boxes, "time_samples": c.time_samples, "depth": depth, "second_process_alone_ms": stat(&idle), "settings": out }));
        }
        Cmd::Same { c } => {
            vk::environment(c.validate);
            let n = c.time_samples;
            let t = |f: u32| FILM_TIME + f as f32 / 24.0;
            let base = Config { validate: c.validate, ..Config::new(c.boxes) };
            let draw = |r: &Renderer, f: u32| -> Result<Vec<u8>> { r.frame(t(f), n, Marks::None)?; r.picture() };
            let r = Renderer::new(base)?;
            let first = draw(&r, 0)?;
            let mut rows = vec![json!({ "case": "reference: film time 2.0, whole", "sha256": hash(&first) })];
            let mut add = |case: &str, p: &[u8]| {
                rows.push(json!({ "case": case, "sha256": hash(p), "identical": p == first, "apart": apart(&first, p, n) }));
                eprintln!("{case}: {}", if p == first { "identical" } else { "NOT identical" });
            };
            add("1 drawn twice in one process", &draw(&r, 0)?);
            let mut a = vec!["hash".to_string(), "--boxes".into(), c.boxes.to_string(), "--time-samples".into(), n.to_string()];
            if c.validate { a.push("--validate".into()) }
            let other: Value = serde_json::from_slice(&myself(&a)?.wait_with_output()?.stdout)?;
            let two = other["sha256"].as_str().context("no hash from the second process")? == hash(&first);
            eprintln!("second process: {two}");
            for f in [3, 1, 2] { draw(&r, f)?; }
            add("3a after frames 3, 1, 2 (another order of frames)", &draw(&r, 0)?);
            let units = Renderer::units(n, base.h, 64);
            let mut back = vec![];
            for s in 0..n { back.push(Unit::Build(s)); back.extend(units.iter().filter(|u| matches!(u, Unit::Trace(k, ..) if *k == s)).rev()); }
            r.run(&[vec![Unit::Clear], back], t(0), n, Marks::None)?;
            add("3b bands from bottom to top", &r.picture()?);
            let slices: Vec<Vec<Unit>> = units.chunks(5).map(|c| c.to_vec()).collect();
            r.run(&slices, t(0), n, Marks::None)?;
            add(&format!("4 in {} submissions of bands of 64 rows", slices.len()), &r.picture()?);
            r.gentle(t(0), n, 4.0, 2, &mut HashMap::new())?;
            add("4b cut by time, two submissions waiting", &r.picture()?);
            let fresh = Renderer::new(base)?;
            add("5 acceleration structures (and device) made anew", &draw(&fresh, 0)?);
            // beyond the five: what must NOT change between two drawings of a frame
            let mut rev = vec![Unit::Clear];
            for s in (0..n).rev() { rev.push(Unit::Build(s)); rev.push(Unit::Trace(s, 0, base.h)); }
            r.run(&[rev], t(0), n, Marks::None)?;
            add("extra: time samples summed in reverse", &r.picture()?);
            for (s, cfg) in [("fast trace build", Config { mode: Mode::FastTrace, ..base }), ("refit within the frame", Config { mode: Mode::Refit, ..base }), ("mesh instead of instances", Config { kind: Kind::Mesh, ..base }),
                ("ray tracing pipeline", Config { api: Api::Pipeline, ..base }), ("GLSL instead of Slang", Config { glsl: true, ..base }), ("compute queue", Config { queue: QueueKind::Compute, ..base })] {
                add(&format!("extra: {s}"), &draw(&Renderer::new(cfg)?, 0)?);
            }
            let fit = [Renderer::new(Config { mode: Mode::Refit, ..base })?, Renderer::new(Config { mode: Mode::Refit, ..base })?];
            let one = draw(&fit[0], 0)?;
            draw(&fit[1], 3)?;
            let two_ = draw(&fit[1], 0)?;
            rows.push(json!({ "case": "extra: refit against refit, new device, after another frame", "sha256": hash(&two_), "identical": one == two_, "apart": apart(&one, &two_, n) }));
            rows.insert(2, json!({ "case": "2 in a second process", "sha256": other["sha256"], "identical": two }));
            say(&c, json!({ "question": 8, "boxes": c.boxes, "time_samples": n, "cases": rows }));
        }
        Cmd::Pieces { c } => {
            vk::environment(c.validate);
            use crowd::*;
            let n = c.time_samples;
            let mut rows = vec![];
            let mut diffs = vec![];
            for boxes in [100_000, 300_000, 1_000_000] {
                let mut st = vec![];
                for landed in [Landed::Rebuilt, Landed::Second, Landed::Mesh] {
                    st.push(Stage::new(Crowd { boxes, still: boxes / 10 * 9, landed, dust: Dust::None, points: 0, validate: c.validate })?);
                }
                let vs = st.iter().map(|s| Variant { name: format!("{boxes} {:?}", s.cfg.landed).to_lowercase(), extra: json!({ "boxes": boxes, "memory_bytes": s.memory, "still_built_once_ms": s.still_build_ms }), draw: Box::new(move || s.frame(FILM_TIME, n, 1, n)) }).collect();
                rows.extend(bench(vs, &c)?);
                // at a time when all have landed the three must show the same castle
                let p = st.iter().map(|s| { s.frame(100.0, 1, 1, 1)?; s.picture() }).collect::<Result<Vec<_>>>()?;
                diffs.push(json!({ "boxes": boxes, "second": apart(&p[0], &p[1], 1), "mesh": apart(&p[0], &p[2], 1) }));
            }
            say(&c, json!({ "question": "9a", "time_samples": n, "variants": rows, "all landed, against rebuilt": diffs }));
        }
        Cmd::Dust { c, points, out } => {
            vk::environment(c.validate);
            use crowd::*;
            let n = c.time_samples;
            let st = [Dust::None, Dust::Splat, Dust::Accel].into_iter().map(|dust| Stage::new(Crowd { boxes: c.boxes, still: 0, landed: Landed::Rebuilt, dust, points, validate: c.validate })).collect::<Result<Vec<_>>>()?;
            let vs = st.iter().map(|s| Variant { name: format!("dust {:?}", s.cfg.dust).to_lowercase(), extra: json!({ "memory_bytes": s.memory }), draw: Box::new(move || s.frame(FILM_TIME, n, 1, n)) }).collect();
            let rows = bench(vs, &c)?;
            // noise: the same frame with another seed, against 128 samples of the same way. What differs from frame to frame flickers.
            let lum = |raw: &[u8], n: u32| -> Vec<f64> { raw.chunks_exact(16).map(|p| { let f = |o: usize| f32::from_le_bytes(p[o..o + 4].try_into().unwrap()) as f64; (0.2126 * f(0) + 0.7152 * f(4) + 0.0722 * f(8)) / n as f64 }).collect() };
            let mut looks = vec![];
            for s in &st {
                s.frame(FILM_TIME, n, 1, n)?; let a = s.picture()?;
                s.frame(FILM_TIME, n, 1, n)?; let twice = a == s.picture()?;
                if let Some(d) = &out { png(&format!("{d}/dust_{:?}_{n}.png", s.cfg.dust).to_lowercase(), 1080, 1920, &a, n)?; }
                s.frame(FILM_TIME, n, 2, n)?; let b = lum(&s.picture()?, n);
                s.frame(FILM_TIME, 128, 3, 8)?; let r = s.picture()?;
                if let Some(d) = &out { png(&format!("{d}/dust_{:?}_128.png", s.cfg.dust).to_lowercase(), 1080, 1920, &r, 128)?; }
                let (a, r) = (lum(&a, n), lum(&r, 128));
                let rms = |x: &[f64], y: &[f64]| (x.iter().zip(y).map(|(p, q)| (p - q).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
                looks.push(json!({ "dust": format!("{:?}", s.cfg.dust), "drawn_twice_identical": twice, "mean_brightness": r.iter().sum::<f64>() / r.len() as f64, "rms_between_two_seeds": rms(&a, &b), "rms_against_128_samples": rms(&a, &r) }));
            }
            say(&c, json!({ "question": "9b, 9c", "boxes": c.boxes, "points": points, "time_samples": n, "variants": rows, "looks": looks }));
        }
        Cmd::Hash { c, time } => {
            vk::environment(c.validate);
            let r = Renderer::new(Config { validate: c.validate, ..Config::new(c.boxes) })?;
            r.frame(time, c.time_samples, Marks::None)?;
            println!("{}", json!({ "sha256": hash(&r.picture()?) }));
        }
        Cmd::Ping { seconds } => {
            vk::environment(false);
            let v = vk::Vk::new(false, QueueKind::Graphics, Priority::Default, false)?;
            let b = v.buffer(4096, false)?;
            let (c, f) = (v.cmd()?, v.fence()?);
            let (mut ms, start) = (vec![], Instant::now());
            let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            if seconds == 0.0 { let s = stop.clone(); std::thread::spawn(move || { std::io::stdin().read_line(&mut String::new()).ok(); s.store(true, std::sync::atomic::Ordering::Relaxed); }); }
            for i in 0.. {
                let due = Duration::from_secs_f64(i as f64 / 60.0);
                if (seconds > 0.0 && due.as_secs_f64() > seconds) || stop.load(std::sync::atomic::Ordering::Relaxed) { break }
                if let Some(d) = due.checked_sub(start.elapsed()) { std::thread::sleep(d); }
                let (a, asked) = (Instant::now(), now());
                v.begin(c)?;
                unsafe { v.dev.cmd_fill_buffer(c, b.buf, 0, ash::vk::WHOLE_SIZE, i); v.dev.end_command_buffer(c)?; }
                v.submit(c, f)?; v.wait(f)?;
                if i >= 5 { ms.push((asked, a.elapsed().as_secs_f64() * 1e3)); }
            }
            println!("{}", json!(ms));
        }
        Cmd::Fault => {
            vk::environment(true);
            let v = vk::Vk::new(true, QueueKind::Graphics, Priority::Default, false)?;
            let b = v.buffer(4096, false)?;
            v.once(|c| { unsafe { v.dev.cmd_fill_buffer(c, b.buf, 2, 4096, 0) }; Ok(()) })?;
        }
    }
    let n = vk::COMPLAINTS.load(std::sync::atomic::Ordering::Relaxed);
    if n > 0 { eprintln!("{n} validation messages"); std::process::exit(3) }
    Ok(())
}
/// pcg of scene.inc
pub fn shader_hash(v: u32) -> u32 { let s = v.wrapping_mul(747796405).wrapping_add(2891336453); let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737); (w >> 22) ^ w }
