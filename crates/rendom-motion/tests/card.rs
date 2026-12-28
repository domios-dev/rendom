//! The card against the plain version. Needs a graphics card: `--features gpu`.
#![cfg(feature = "gpu")]

mod common;

use common::*;
use rendom_core::{Column, Name, PieceNow, PieceRest, Strikes, Table, Tick};
use rendom_gpu::{Device, DeviceOptions, Memory};
use rendom_graph::{Graph as Frame, Kernels, Runner};
use rendom_motion::card::{Film, Joined, Mover};
use rendom_motion::{Graph, Motion, pieces_at};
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
        // An edge decides between two ways round: a stone that slides there and starts a tenth of a millimetre beside lands
        // up to 18 mm beside, on the processor alone. What the flight before brings along is magnified the same way. So
        // such a graph may be farther apart than the limit where the plain version is just as far from itself.
        let slides = name.starts_with("slide");
        let mut magnified = std::collections::BTreeMap::new();
        for ((plain, card), tick) in plain.iter().zip(&card).zip(&ticks) {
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
                // `max` would pass over what is no number.
                assert!(
                    apart(plain.place, card.place).is_finite(),
                    "{name}: {card:?}"
                );
                let off = apart(plain.place, card.place);
                if slides && off > 0.25e-3 {
                    magnified.entry((tick.0, plain.row)).or_insert(off);
                    continue;
                }
                place = place.max(off);
                turn = turn.max(angle(plain.turn, card.turn));
                size = size.max(apart(plain.size, card.size));
            }
        }
        if !magnified.is_empty() {
            let mut spread: std::collections::BTreeMap<(i64, u32), f64> = Default::default();
            let asked: std::collections::BTreeSet<i64> = magnified.keys().map(|(tick, _)| *tick).collect();
            for (axis, by) in [(0, 1e-4), (0, -1e-4), (1, 1e-4), (1, -1e-4), (2, 1e-4), (2, -1e-4)] {
                let mut start = table.vec3s("start_place").unwrap().to_vec();
                start.iter_mut().for_each(|place| place[axis] += by);
                let beside = table.clone().with("start_place", rendom_core::Column::Vec3(start));
                for tick in &asked {
                    let at = |table| pieces_at(table, object(), &graph, &strikes(), Tick(*tick)).unwrap();
                    for (a, b) in at(&table).iter().zip(at(&beside)) {
                        let own = spread.entry((*tick, a.row)).or_default();
                        *own = own.max(apart(a.place, b.place));
                    }
                }
            }
            let rows: std::collections::BTreeSet<u32> = magnified.keys().map(|(_, row)| *row).collect();
            let worst = magnified.values().copied().fold(0.0, f64::max);
            println!("{name}: {} of {} pieces more than 0.25 mm apart, at most {:.2} mm, all where an edge magnifies", rows.len(), table.rows(), worst * 1e3);
            assert!(rows.len() <= table.rows() / 1_000, "{name}: {rows:?}");
            for (at, off) in &magnified {
                assert!(*off <= spread[at], "{name}: {at:?} {off} but the plain version only {}", spread[at]);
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

/// The card counts in 32 bits. Where strike, arrival and tick lie far apart their difference does
/// not fit into them, and the card has to agree all the same.
#[test]
fn the_card_agrees_at_the_ends_of_its_ticks() {
    let (_one, gpu) = gpu();
    const FAR: i32 = 1_209_600_000; // seven hours
    let rows = 64;
    let spread = |i: i32| match i % 8 {
        0 => i32::MIN,
        1 => -FAR,
        2 => -100_000,
        3 => -1,
        4 => 0,
        5 => 20_000,
        6 => FAR,
        _ => i32::MAX,
    };
    let mut arrive: Vec<i32> = (0..rows).map(spread).collect();
    arrive.sort();
    let table = pieces(rows as usize)
        .with("arrive", Column::I32(arrive))
        .with("fall_after", Column::I32((0..rows).map(spread).collect()));
    let ends = [i32::MIN, -FAR, 0, FAR, i32::MAX].map(i64::from);
    let mut ticks: Vec<Tick> = Vec::new();
    for end in ends {
        for near in [-20_000, -100, -1, 0, 1, 100, 20_000] {
            let tick = end + near;
            if i32::try_from(tick).is_ok() {
                ticks.push(Tick(tick));
            }
        }
    }
    let one = |operator: &str, set: &str| {
        graph(&format!(
            r#"[{{"name": "a", "operator": "{operator}", "set": {{{set}}}}}]"#
        ))
    };
    for (operator, set) in [
        ("arrival", r#""land": "end""#),
        ("arrival", r#""land": "end", "flight": 600"#),
        ("hang", r#""at": "end""#),
        ("hang", r#""at": "end", "period": 600, "rise": 60"#),
        ("strike", r#""land": "end""#),
        ("stop", r#""at": "end""#),
        ("fall", r#""at": "end", "floor": -150"#),
        ("swap", r#""land": "end""#),
        ("grow", r#""land": "end""#),
        ("noise", r#""period": 0.05"#),
        ("noise", r#""period": 599.9"#),
    ] {
        let mut graph = one(operator, set);
        if operator == "arrival" {
            // The same with something before it, which it follows until it takes off.
            let before = one("noise", "").nodes.remove(0);
            graph.nodes[0].name = Name::new("b").unwrap();
            graph.nodes[0].inputs = vec![before.name.clone()];
            graph.nodes.insert(0, before);
        }
        for end in ends {
            let strikes = Strikes([(Name::new("end").unwrap(), Tick(end))].into());
            let card = on_card(gpu, &table, &graph, &strikes, &ticks);
            for (tick, card) in ticks.iter().zip(&card) {
                let plain = pieces_at(&table, object(), &graph, &strikes, *tick).unwrap();
                // Whoever is counted as landed is not built again: bit for bit at rest here, too.
                let motion = Motion::new(&table, &graph, &strikes).unwrap();
                let landed = motion.landed(*tick, *tick);
                assert!(
                    card[..landed].iter().all(|card| card.at_rest == 1),
                    "{operator} {set}"
                );
                for (plain, card) in plain.iter().zip(card) {
                    let off = (
                        apart(plain.place, card.place),
                        angle(plain.turn, card.turn),
                        apart(plain.size, card.size),
                    );
                    assert!(
                        off.0 <= 0.25e-3 && off.1 <= 2e-4 && off.2 <= 0.25e-3,
                        "{operator} {set} end {end} {tick:?}: {off:?}\n{plain:?}\n{card:?}"
                    );
                }
            }
        }
    }
}

/// The wind writes no place but the lean of a copy, a value of the film.
#[test]
fn the_wind_of_the_card_is_that_of_the_plain_version() {
    let (_one, gpu) = gpu();
    let rows = 10_000;
    let leans: Vec<_> = (0..rows).map(|n| [0.001 * (n % 300) as f32 - 0.15, 0.1, 0.0]).collect();
    let table = pieces(rows).with("lean", Column::Vec3(leans.clone()));
    let nodes = r#"[{"name": "wind", "operator": "sway", "set": {"wind": [3, -2, 1], "strength": 0.2, "which": 7}}]"#;
    let mover = Mover::new(gpu, &table, &graph(nodes), &Film::default()).unwrap();
    assert_eq!(mover.values()[0].name.as_str(), "lean");
    let mut kernels = Kernels::new(gpu, Compiler::new());
    let kernel = kernels.add(mover.source().clone()).unwrap();
    let at_rest = table.pieces(object()).unwrap();
    let rest = gpu.upload("rest", &at_rest).unwrap();
    let mut runner = Runner::new(gpu);
    let wind = rendom_motion::sway::Wind {
        wind: [3.0, -2.0, 1.0],
        strength: 0.2,
        gusts: 0.9,
        swirl: 3.0,
        flutter: 0.025,
        quick: 33_600,
        which: 7.0,
    };
    let (mut worst, mut changed, mut before) = (0.0_f64, 0, vec![[0.0; 3]; rows]);
    for tick in [-70_001, 0, 143_999, 144_000, 1_000_003, 5_000_000] {
        let mut frame = Frame::new("wind");
        let lean = frame.temp_buffer("lean", 12 * rows as u64);
        let to = Joined {
            rest: frame.buffer(&rest),
            now: frame.temp_buffer("now", 48 * rows as u64),
            rows: rows as u32,
            first: 0,
            values: &[lean],
        };
        mover.pass(&mut frame, kernels.get(kernel), &to, &strikes(), Tick(tick), 0..rows as u32).unwrap();
        let (now, lean) = (frame.read_back(to.now), frame.read_back(lean));
        let done = runner.run(frame).unwrap();
        assert!(done.values::<PieceNow>(now).unwrap().iter().all(|now| now.at_rest == 1));
        let card = done.values::<[f32; 3]>(lean).unwrap();
        for (row, card) in card.iter().enumerate() {
            worst = worst.max(apart(wind.lean(&at_rest[row], leans[row], tick as i32), *card));
            changed += usize::from(apart(before[row], *card) > 1e-3);
        }
        before = card.to_vec();
    }
    println!("{worst} apart, {changed} changed");
    assert!(worst < 2e-4 && changed > 49 * rows / 10, "{worst}, {changed}");
}

#[test]
fn keyed_scene_wind_vortex_and_front_match_slang() {
    use rendom_motion::wind::{Field, Key, PositionKey, Preset, Settings, Source, WakeTrack, ObjectNames};
    use rendom_shader::ShaderSource;

    let (_one, gpu) = gpu();
    let wind = Field::with_objects(Settings {
        seed: 9732,
        keys: vec![
            Key { at: 2.0, speed: Some(11.0), direction: Some(135.0), gust_strength: None },
            Key { at: 5.0, speed: Some(2.0), direction: None, gust_strength: Some(0.9) },
        ],
        sources: vec![Source::Vortex {
            position: [1.0, 0.0, 0.8],
            keys: vec![PositionKey { at: 4.0, position: [0.0, -0.5, 1.0] }],
            axis: [0.0, 0.0, 1.0],
            radius: 3.0, height: 4.0, spin: 3.2, pull: 0.2, lift: 0.8,
        }, Source::GustFront {
            position: [-2.0, 0.0, 0.0], direction: 14.0, width: 3.2,
            speed: 2.3, strength: 4.8,
        }, Source::Wake { object: "runner".into(), strength: 1.0 },
           Source::Wake { object: ObjectNames::Many(vec!["tower".into(), "sill".into()]), strength: 1.0 },
           Source::Shelter { object: "wall".into() }],
        ..Preset::WindyRidge.settings()
    }, vec![
        WakeTrack::new(0.0, 1.0, vec![
            ([-1.0, 0.0, 0.28], [0.8, 0.55, 1.7]),
            ([2.0, 0.0, 0.28], [0.8, 0.55, 1.7]),
        ], 0.0),
        WakeTrack::new(0.0, 1.0, vec![
            ([0.0, 0.0, 0.9], [3.7, 3.2, 5.0]),
            ([0.0, 0.0, 4.1], [3.7, 3.2, 5.0]),
        ], 0.0),
        WakeTrack::new(0.0, 0.05, (0..101).map(|row| {
            let z = ((row as f32 * 0.05 - 1.0).clamp(0.0, 1.0)) * 3.2;
            ([0.0, -0.25, z], [2.4, 0.50, 0.14])
        }).collect(), 0.0),
    ], vec![([-1.0, -0.5, 1.0], [0.2, 1.2, 1.0])]).unwrap();
    assert_eq!(wind.source_count(), 6);
    let times = [-2.0, -0.1, 0.0, 0.41, 1.4, 1.9999, 2.0, 2.0001, 2.28, 2.7, 4.35, 5.0, 18.5];
    let places = [[0.0, 0.0, 0.0], [1.0, -0.5, 0.8], [-7.0, 12.0, 4.4], [-0.5, 0.25, 1.5],
        [-0.57,-0.75,2.95], [0.53, -0.66, 3.50]];
    let after_stop = wind.wake_samples(2.05).nth(2).unwrap();
    let settled = wind.wake_samples(4.5).nth(2).unwrap();
    assert_eq!(after_stop.speeds[3], 3.0);
    assert!(after_stop.speeds[2] > 0.5);
    assert!(settled.speeds[2].abs() < 0.05);
    let mut args = Vec::<f32>::new();
    let mut sources = Vec::new();
    let mut expected = Vec::new();
    for time in times {
        let span = wind.span_at(time);
        let s = &wind.settings;
        for place in places {
            args.extend(place);
            args.extend([time, span.at, span.seconds]);
            args.extend(span.travel);
            args.extend(span.constant);
            args.extend(span.linear);
            args.extend(span.quadratic);
            args.extend(span.scalar);
            args.extend(span.gust);
            args.extend([s.gust_size, s.irregularity, s.turbulence, s.ground, s.reference_height, s.height_exponent, f32::from_bits(s.seed)]);
            sources.extend(wind.source_samples(time));
            expected.push(wind.velocity(place, time));
        }
    }
    let source = ShaderSource::text("wind_check.slang", r#"
import wind;
StructuredBuffer<float> args;
StructuredBuffer<WindVortex> sources;
RWStructuredBuffer<float4> result;

float3 triple(uint i) { return float3(args[i], args[i + 1], args[i + 2]); }

[shader("compute")]
[numthreads(8, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = 29 * id.x;
    float3 place = triple(i);
    WindSpan w;
    w.at = args[i + 4];
    w.seconds = args[i + 5];
    w.travel = triple(i + 6);
    w.constantVelocity = triple(i + 9);
    w.linearVelocity = triple(i + 12);
    w.quadraticVelocity = triple(i + 15);
    w.scalar = float2(args[i + 18], args[i + 19]);
    w.gust = float2(args[i + 20], args[i + 21]);
    SceneWind s;
    s.gustSize = args[i + 22];
    s.irregularity = args[i + 23];
    s.turbulence = args[i + 24];
    s.ground = args[i + 25];
    s.referenceHeight = args[i + 26];
    s.heightExponent = args[i + 27];
    s.seed = asuint(args[i + 28]);
    result[id.x] = float4(wind(place, args[i + 3], s, w, sources, id.x * 6, 6), 0);
}
"#).include_dir(rendom_motion::SLANG_FOLDER).include_dir(rendom_core::SLANG_FOLDER);
    let kernel = gpu.kernel(&Compiler::new().compile(&source).unwrap()).unwrap();
    let args = gpu.upload("wind arguments", &args).unwrap();
    let sources = gpu.upload("wind sources", &sources).unwrap();
    let mut graph = Frame::new("wind parity");
    let read = graph.buffer(&args);
    let vortex = graph.buffer(&sources);
    let result = graph.temp_buffer("wind result", 16 * expected.len() as u64);
    graph.pass("scene wind", &kernel).read("args", read).read("sources", vortex).write("result", result).threads([expected.len() as u32, 1, 1]);
    let back = graph.read_back(result);
    let output = Runner::new(gpu).run(graph).unwrap().values::<[f32; 4]>(back).unwrap();
    assert_eq!(output.len(), expected.len());
    for (got, want) in output.iter().zip(expected) {
        for i in 0..3 {
            assert!((got[i] - want[i]).abs() < 0.00015, "{got:?} != {want:?}");
        }
    }
}
