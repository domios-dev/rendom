//! What the motion of very many pieces costs on the card.
//!
//! `cargo run --release -p rendom-motion --features gpu --example measure -- --json`
#[path = "../tests/common/mod.rs"]
mod common;

use rendom_core::Tick;
use rendom_gpu::{Device, DeviceOptions, Memory};
use rendom_graph::{Graph as Frame, Kernels, Runner};
use rendom_motion::card::{Film, Joined, Mover};
use rendom_motion::{Motion, pieces_at};
use rendom_shader::Compiler;
use std::time::Instant;

const HELP: &str = "measure: GPU time of the motion for each time sample
  --pieces N,N   counts (3000,100000,1000000)
  --repeats N    measured frames after 5 for warming up (40)
  --samples N    time samples in each frame (16)
  --graphs A,B   graphs of the tests by name (arrival,fall,noise,everything)
  --json         one JSON object";

/// Median and 95th percentile.
fn spread(mut values: Vec<f64>) -> [f64; 2] {
    values.sort_by(f64::total_cmp);
    let at = |share: f64| values[((values.len() - 1) as f64 * share).round() as usize];
    [at(0.5), at(0.95)]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut counts, mut repeats, mut samples) = (vec![3_000, 100_000, 1_000_000], 40, 16);
    let mut json = false;
    let mut names: Vec<String> = ["arrival", "fall", "noise", "everything"].map(Into::into).into();
    let mut words = std::env::args().skip(1);
    while let Some(word) = words.next() {
        let mut next = || words.next().ok_or(HELP);
        match word.as_str() {
            "--pieces" => {
                let list = next()?;
                counts = list.split(',').map(str::parse).collect::<Result<_, _>>()?;
            }
            "--repeats" => repeats = next()?.parse::<usize>()?.max(1),
            "--samples" => samples = next()?.parse::<i64>()?.max(1),
            "--graphs" => names = next()?.split(',').map(Into::into).collect(),
            "--json" => json = true,
            _ => return Err(HELP.into()),
        }
    }
    let gpu = Device::new(DeviceOptions::default())?;
    let mut kernels = Kernels::new(&gpu, Compiler::new());
    let mut runner = Runner::new(&gpu);
    let strikes = common::strikes();
    let mut results = vec![];
    for rows in counts {
        let table = common::pieces(rows);
        let object = common::object();
        let still = table.pieces(object)?;
        let rest = gpu.upload("rest", &still)?;
        let now = gpu.buffer("now", 48 * rows as u64, Memory::Device)?;
        let graphs = common::graphs();
        for name in &names {
            let graph = &graphs.iter().find(|(n, _)| n == name).ok_or("no graph")?.1;
            let mover = Mover::new(&gpu, &table, graph, &Film::default())?;
            let kernel = kernels.add(mover.source().clone())?;
            let motion = Motion::new(&table, graph, &strikes)?;
            // The busiest moment: most pieces are on their way.
            let open = common::HIT + if name == "arrival" { -210_000 } else { 60_000 };
            let (mut gpu_ms, mut hand_ms) = (vec![], vec![]);
            for repeat in 0..repeats + 5 {
                let start = Instant::now();
                let mut frame = Frame::new("measure");
                let to = Joined {
                    rest: frame.buffer(&rest),
                    now: frame.buffer(&now),
                    rows: mover.rows(),
                    first: 0,
                    values: &[],
                };
                for sample in 0..samples {
                    let tick = Tick(open + repeat as i64 * 97 + sample * 60);
                    mover.pass(
                        &mut frame,
                        kernels.get(kernel),
                        &to,
                        &strikes,
                        tick,
                        0..mover.rows(),
                    )?;
                }
                hand_ms.push(start.elapsed().as_secs_f64() * 1e3 / samples as f64);
                let done = runner.run(frame)?;
                gpu_ms.push(done.report.passes[0].ms / samples as f64);
            }
            let landed: Vec<f64> = (0..repeats)
                .map(|repeat| {
                    let start = Instant::now();
                    std::hint::black_box(motion.landed(Tick(repeat as i64 * 9_000), Tick(700_000)));
                    start.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            let start = Instant::now();
            pieces_at(&table, object, graph, &strikes, Tick(open))?;
            results.push(serde_json::json!({
                "pieces": rows,
                "graph": name,
                "gpu_ms_per_sample": spread(gpu_ms.split_off(5)),
                "declare_ms_per_sample": spread(hand_ms.split_off(5)),
                "landed_rows_ms": spread(landed),
                "plain_version_ms": start.elapsed().as_secs_f64() * 1e3,
                "memory_mb": {
                    "at_rest": rest.size() as f64 / 1e6,
                    "columns": mover.bytes() as f64 / 1e6,
                    "one_time_sample": now.size() as f64 / 1e6,
                },
            }));
        }
    }
    let info = gpu.info();
    let all = serde_json::json!({
        "card": info.name, "driver": info.driver, "repeats": repeats, "samples": samples,
        "values": "median, 95th percentile", "results": results,
    });
    if json {
        println!("{all:#}");
        return Ok(());
    }
    println!(
        "{}, driver {}; median / 95th percentile",
        info.name, info.driver
    );
    for r in &results {
        let ms = |key: &str| {
            let [a, b] = [0, 1].map(|i| r[key][i].as_f64().unwrap_or(f64::NAN));
            format!("{a:.4} / {b:.4}")
        };
        println!(
            "{:>9} {:<10} GPU {} ms per sample, landed rows {} ms, MB {}",
            r["pieces"].to_string(),
            r["graph"].as_str().unwrap_or_default(),
            ms("gpu_ms_per_sample"),
            ms("landed_rows_ms"),
            r["memory_mb"],
        );
    }
    Ok(())
}
