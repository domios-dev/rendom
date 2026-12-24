//! The card against the plain version. Needs a graphics card: `--features gpu`.
#![cfg(feature = "gpu")]

mod common;

use common::*;
use rendom_core::{PieceNow, PieceRest, Strikes, Table, Tick};
use rendom_gpu::{Device, DeviceOptions, Memory};
use rendom_graph::{Graph as Frame, Kernels, Runner};
use rendom_motion::card::{Film, Joined, Mover};
use rendom_motion::{Graph, pieces_at};
use rendom_shader::Compiler;
use std::sync::{LazyLock, Mutex, MutexGuard};

static GPU: LazyLock<Device> = LazyLock::new(|| {
    Device::new(DeviceOptions {
        validation: true,
        ..Default::default()
    })
    .unwrap()
});
static ONE: Mutex<()> = Mutex::new(());

fn gpu() -> (MutexGuard<'static, ()>, &'static Device) {
    (ONE.lock().unwrap_or_else(|e| e.into_inner()), &GPU)
}

/// All pieces at several ticks, each tick a frame of its own.
fn on_card(
    gpu: &Device,
    table: &Table,
    graph: &Graph,
    strikes: &Strikes,
    ticks: &[Tick],
) -> Vec<Vec<PieceNow>> {
    let mover = Mover::new(gpu, table, graph, &Film::default()).unwrap();
    let mut kernels = Kernels::new(gpu, Compiler::new());
    let kernel = kernels.add(mover.source().clone()).unwrap();
    let rest = gpu
        .upload("rest", &table.pieces(object()).unwrap())
        .unwrap();
    let mut runner = Runner::new(gpu);
    let one = |tick: &Tick| {
        let mut frame = Frame::new("test");
        let to = Joined {
            rest: frame.buffer(&rest),
            now: frame.temp_buffer("now", 48 * u64::from(mover.rows())),
            rows: mover.rows(),
            first: 0,
            values: &[],
        };
        let kernel = kernels.get(kernel);
        mover
            .pass(&mut frame, kernel, &to, strikes, *tick, 0..mover.rows())
            .unwrap();
        let back = frame.read_back(to.now);
        runner.run(frame).unwrap().values(back).unwrap()
    };
    ticks.iter().map(one).collect()
}

/// The angle between two turns. The sine of its half is exact where the cosine is not.
fn angle(a: [f32; 4], b: [f32; 4]) -> f64 {
    let gap = |sign: f64| {
        let parts = a.iter().zip(b);
        let sum: f64 = parts
            .map(|(a, b)| (f64::from(*a) - sign * f64::from(b)).powi(2))
            .sum();
        sum.sqrt()
    };
    4.0 * (gap(1.0).min(gap(-1.0)) / 2.0).min(1.0).asin()
}

fn apart(a: [f32; 3], b: [f32; 3]) -> f64 {
    let parts = a.iter().zip(b);
    parts
        .map(|(a, b)| (f64::from(*a) - f64::from(b)).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn the_card_agrees_with_the_plain_version() {
    let (_one, gpu) = gpu();
    let table = pieces(10_000);
    let ticks = ticks(40);
    for (name, graph) in graphs() {
        let card = on_card(gpu, &table, &graph, &strikes(), &ticks);
        let plain: Vec<_> = std::thread::scope(|scope| {
            let (table, graph) = (&table, &graph);
            let one = |tick: &Tick| {
                let tick = *tick;
                scope.spawn(move || pieces_at(table, object(), graph, &strikes(), tick).unwrap())
            };
            let all: Vec<_> = ticks.iter().map(one).collect();
            all.into_iter().map(|one| one.join().unwrap()).collect()
        });
        let (mut place, mut turn, mut size, mut resting) = (0.0_f64, 0.0_f64, 0.0_f64, 0);
        for (plain, card) in plain.iter().zip(&card) {
            assert_eq!(plain.len(), card.len());
            for (plain, card) in plain.iter().zip(card) {
                assert_eq!(
                    (plain.row, plain.at_rest),
                    (card.row, card.at_rest),
                    "{name}"
                );
                if plain.at_rest == 1 {
                    assert_eq!(
                        bytemuck::bytes_of(plain),
                        bytemuck::bytes_of(card),
                        "{name}"
                    );
                    resting += 1;
                }
                place = place.max(apart(plain.place, card.place));
                turn = turn.max(angle(plain.turn, card.turn));
                size = size.max(apart(plain.size, card.size));
            }
        }
        println!(
            "{name}: place {:.4} mm, turn {turn:.7} rad, size {:.4} mm, {resting} at rest",
            place * 1e3,
            size * 1e3
        );
        assert!(
            place <= 0.25e-3 && turn <= 1e-4 && size <= 0.25e-3,
            "{name}"
        );
    }
}

#[test]
fn objects_share_joined_buffers_and_only_the_asked_rows_are_written() {
    let (_one, gpu) = gpu();
    let (a, b) = (pieces(300), pieces(500));
    let graph = &graphs()[1].1;
    let movers = [&a, &b].map(|table| Mover::new(gpu, table, graph, &Film::default()).unwrap());
    assert_eq!(movers[0].source(), movers[1].source());
    let mut kernels = Kernels::new(gpu, Compiler::new());
    let kernel = kernels.add(movers[0].source().clone()).unwrap();
    let mut rest: Vec<PieceRest> = a.pieces(object()).unwrap();
    rest.extend(b.pieces(object()).unwrap());
    let rest = gpu.upload("rest", &rest).unwrap();
    let now = gpu.buffer("now", 48 * 800, Memory::Device).unwrap();
    let mut frame = Frame::new("joined");
    let to = |first, frame: &mut Frame| Joined {
        rest: frame.buffer(&rest),
        now: frame.buffer(&now),
        rows: 800,
        first,
        values: &[],
    };
    let (first, second) = (to(0, &mut frame), to(300, &mut frame));
    frame.fill(first.now, 0xffff_ffff);
    let kernel = kernels.get(kernel);
    let tick = Tick(HIT - 200_000);
    let mut pass = |mover: &Mover, to: &Joined, rows| {
        mover.pass(&mut frame, kernel, to, &strikes(), tick, rows)
    };
    pass(&movers[0], &first, 0..300).unwrap();
    pass(&movers[1], &second, 100..500).unwrap();
    pass(&movers[1], &second, 500..500).unwrap();
    assert_eq!(
        pass(&movers[1], &second, 0..501).unwrap_err().code,
        "operator.rows"
    );
    let back = frame.read_back(first.now);
    let all: Vec<PieceNow> = Runner::new(gpu).run(frame).unwrap().values(back).unwrap();
    let plain = pieces_at(&b, object(), graph, &strikes(), tick).unwrap();
    for (row, now) in all.iter().enumerate() {
        if (300..400).contains(&row) {
            assert_eq!(now.row, u32::MAX);
        } else {
            assert_eq!(now.row as usize, row);
        }
        if row >= 400 {
            assert!(apart(now.place, plain[row - 300].place) < 0.25e-3);
        }
    }
}
