//! A film brings its own attribute and its own operator: `tests/fixtures/motion/`. The engine knows
//! nothing of either.

mod common;

use common::graph;
use rendom_core::{FilmTime, Tick};
use rendom_motion::{Motion, pieces_at};
use rendom_scene::Scene;
use std::path::{Path, PathBuf};

fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/motion")
}

fn film() -> (Scene, FilmTime) {
    let read = |file: &str| std::fs::read_to_string(folder().join(file)).unwrap();
    let scene = Scene::read("motion.scene.json", &read("motion.scene.json")).unwrap();
    (scene, serde_json::from_str(&read("time.json")).unwrap())
}

#[test]
fn the_scene_takes_the_films_operator_and_says_what_only_the_card_can_do() {
    let (scene, time) = film();
    let object = scene.object("banners").unwrap();
    let (table, graph) = object.pieces().unwrap();
    let error = pieces_at(&table, object.id(), graph, &time.strikes, Tick(0)).unwrap_err();
    assert_eq!(error.code, "operator.no_cpu_version");
    assert!(error.message.contains("gust"));
    // Until the stop nobody can promise that a piece the film moves stands still.
    let motion = Motion::new(&table, graph, &time.strikes).unwrap();
    let landed = |tick| motion.landed(Tick(tick), Tick(tick));
    assert_eq!([landed(0), landed(143_999), landed(144_000)], [0, 0, 3]);
    // The film's declaration and graph survive text, too.
    let text = serde_json::to_string(&scene).unwrap();
    assert_eq!(Scene::read("again", &text).unwrap(), scene);
}

#[test]
fn a_film_cannot_write_what_never_changes() {
    let (mut scene, _) = film();
    scene.film.operators[0].writes[0].name = rendom_core::Name::new("anchor_place").unwrap();
    let codes: Vec<_> = scene.check().into_iter().map(|error| error.code).collect();
    assert!(
        codes.contains(&"operator.writes_static".into()),
        "{codes:?}"
    );
}

#[cfg(feature = "gpu")]
mod card {
    use super::*;
    use rendom_core::{Column, PieceNow, PointNow, Table};
    use rendom_gpu::{Device, DeviceOptions};
    use rendom_graph::{Graph as Frame, Kernels, Runner};
    use rendom_motion::card::{Film, Joined, Mover, translate};
    use rendom_motion::points_at;
    use rendom_shader::Compiler;

    /// One test, because a process has one device.
    #[test]
    fn the_films_operator_runs_and_its_mistakes_name_file_and_line() {
        let gpu = Device::new(DeviceOptions {
            validation: true,
            ..Default::default()
        })
        .unwrap();
        runs(&gpu);
        mistakes(&gpu);
        points(&gpu);
        shared_air_rolls_puffs_from_birth(&gpu);
        careless(&gpu);
    }

    fn shared_air_rolls_puffs_from_birth(gpu: &Device) {
        use rendom_motion::{card_air, wind};
        let place = [0.6, 0.0, 0.25];
        let table = Table::default()
            .with("id", Column::U32(vec![1]))
            .with("rest_place", Column::Vec3(vec![place]))
            .with("rest_radius", Column::F32(vec![0.05]))
            .with("born", Column::I32(vec![8_137]))
            .with("lasts", Column::F32(vec![1.0]))
            .with("throw", Column::Vec3(vec![[0.0; 3]]));
        let puff = graph(r#"[{"name":"sand","operator":"puff","set":{"at":0,"life":4,"sink":0}}]"#);
        let own = graph(r#"[{"name":"sand","operator":"puff","set":{"at":0,"life":4,"wind":[1,0,0]}}]"#);
        let film = Film::default();
        let stock = Mover::new(gpu, &table, &own, &film).unwrap();
        let explicit = Mover::new_windy(gpu, &table, &own, &film).unwrap();
        assert_eq!(stock.source(), explicit.source());

        let field = wind::Wind::Defined(wind::Settings {
            sources: vec![wind::Source::Vortex {
                position: [0.0, 0.0, 1.0],
                axis: [0.0, 0.0, 1.0],
                radius: 2.5, height: 5.0, spin: 14.0, pull: 0.5, lift: 12.0,
                keys: Vec::new(),
            }],
            ..Default::default()
        });
        let air = card_air::Air::new(gpu, &field).unwrap();
        let mover = Mover::new_windy(gpu, &table, &puff, &film).unwrap();
        let mut kernels = Kernels::new(gpu, Compiler::new());
        let bake = kernels.add(card_air::bake_source()).unwrap();
        let main = kernels.add(mover.source().clone()).unwrap();
        let rest = gpu.upload("rest", &table.points(common::object()).unwrap()).unwrap();
        let draw = |tick: i64, mover: &Mover| {
            let tick = Tick(tick);
            let mut passes = Frame::new("one grain in shared air");
            let sources = air.sample(&mut passes, tick);
            let to = Joined {
                rest: passes.buffer(&rest), now: passes.temp_buffer("now", 16),
                rows: 1, first: 0, values: &[],
            };
            mover.pass_in_air(
                &mut passes, kernels.get(main), &to, &common::strikes(), tick, None,
                &card_air::At { air: &air, sources, shot: Tick(0)..Tick(192_000), bake: Some(kernels.get(bake)) }, Some(&rest),
            ).unwrap();
            let back = passes.read_back(to.now);
            let point: Vec<PointNow> = Runner::new(gpu).run(passes).unwrap().values(back).unwrap();
            point[0]
        };
        let raised = draw(43_777, &mover);
        assert!(raised.place[2] > place[2] + 0.1, "{raised:?}");
        assert!(raised.radius > 0.0);
        assert_eq!(draw(8_136, &mover).radius, 0.0);
        assert_eq!(draw(43_777, &mover), raised);
        let isolated = Mover::new_windy(gpu, &table, &puff, &film).unwrap();
        assert_eq!(draw(43_777, &isolated), raised);
    }

    /// What somebody in a hurry gives it: an answer each time, never a crash or a wrong picture.
    fn careless(gpu: &Device) {
        let strikes = common::strikes();
        let none = Table::default()
            .with("id", Column::U32(vec![]))
            .with("rest_place", Column::Vec3(vec![]))
            .with("full_size", Column::Vec3(vec![]));
        let one = Table::default()
            .with("id", Column::U32(vec![1]))
            .with("rest_place", Column::Vec3(vec![[1.0; 3]]))
            .with("full_size", Column::Vec3(vec![[1.0; 3]]));
        let new = |table: &Table, graph| Mover::new(gpu, table, graph, &Film::default());
        let stop = graph(r#"[{"name": "a", "operator": "stop", "set": {"at": "no.such"}}]"#);
        let rest = gpu
            .upload("rest", &one.pieces(common::object()).unwrap())
            .unwrap();
        let mut kernels = Kernels::new(gpu, Compiler::new());
        let mover = new(&one, &stop).unwrap();
        let kernel = kernels.add(mover.source().clone()).unwrap();
        let mut frame = Frame::new("careless");
        let to = Joined {
            rest: frame.buffer(&rest),
            now: frame.temp_buffer("now", 48),
            rows: 1,
            first: 0,
            values: &[],
        };
        let kernel = kernels.get(kernel);
        // An unknown strike, a time outside, no rows, a row too many.
        let mut pass = |mover: &Mover, tick, rows| {
            let done = mover.pass(&mut frame, kernel, &to, &strikes, Tick(tick), rows);
            done.map_err(|error| error.code)
        };
        assert_eq!(pass(&mover, 0, 0..1).unwrap_err(), "clock.unknown_strike");
        assert_eq!(pass(&mover, 1 << 40, 0..1).unwrap_err(), "clock.outside");
        assert_eq!(pass(&mover, 0, 1..2).unwrap_err(), "operator.rows");
        assert_eq!(pass(&new(&none, &stop).unwrap(), 0, 0..0), Ok(()));
        // The kernel of another graph is refused when the frame is started.
        let other = graph(
            r#"[{"name": "a", "operator": "fall", "set": {"at": 0, "gravity": 9, "drag": 0, "floor": 0}}]"#,
        );
        let missing = new(&one, &other).err().unwrap();
        assert_eq!(missing.code, "operator.missing_attribute");
        let full = one
            .with("fall_after", Column::I32(vec![0]))
            .with("fall_speed", Column::Vec3(vec![[0.0; 3]]))
            .with("tumble", Column::Vec3(vec![[0.0; 3]]));
        pass(&new(&full, &other).unwrap(), 0, 0..1).unwrap();
        frame.read_back(to.now);
        assert_eq!(
            Runner::new(gpu).run(frame).err().unwrap().code,
            "graph.binding"
        );
        // More nodes than the shader has room for.
        let many: Vec<String> = (0..200)
            .map(|i| {
                let inputs = if i == 0 {
                    String::new()
                } else {
                    format!(r#""inputs": ["n{}"],"#, i - 1)
                };
                format!(r#"{{"name": "n{i}", "operator": "stop", {inputs} "set": {{"at": 1}}}}"#)
            })
            .collect();
        let many = graph(&format!("[{}]", many.join(",")));
        assert_eq!(new(&full, &many).err().unwrap().code, "operator.too_many");
        // A parameter that is a word of Slang shows in the film's file, not in nowhere.
        let (mut scene, _) = film();
        let operator = &mut scene.film.operators[0];
        let kind = operator
            .parameters
            .remove(&"at".to_owned().try_into().unwrap())
            .unwrap();
        operator
            .parameters
            .insert("struct".to_owned().try_into().unwrap(), kind);
        let (table, mut graph) = {
            let (table, graph) = scene.object("banners").unwrap().pieces().unwrap();
            (table, graph.clone())
        };
        let set = &mut graph.nodes[0].set;
        let at = set.remove(&"at".to_owned().try_into().unwrap()).unwrap();
        set.insert("struct".to_owned().try_into().unwrap(), at);
        let ours = Film {
            operators: &scene.film.operators,
            folder: &folder(),
        };
        let mover = Mover::new(gpu, &table, &graph, &ours).unwrap();
        let error = Compiler::new()
            .compile(mover.source())
            .map_err(translate)
            .unwrap_err();
        println!("{error}\n    {:?}", error.place);
        assert!(error.place.unwrap().file.ends_with("gust.slang"));
    }

    fn runs(gpu: &Device) {
        let (scene, time) = film();
        let object = scene.object("banners").unwrap();
        let (table, graph) = object.pieces().unwrap();
        let film = Film {
            operators: &scene.film.operators,
            folder: &folder(),
        };
        let mover = Mover::new(gpu, &table, graph, &film).unwrap();
        assert_eq!(mover.values()[0].name.as_str(), "warmth");
        let mut kernels = Kernels::new(gpu, Compiler::new());
        let kernel = kernels.add(mover.source().clone()).unwrap();
        let rest = gpu
            .upload("rest", &table.pieces(object.id()).unwrap())
            .unwrap();
        let mut runner = Runner::new(gpu);
        let mut at = |tick| {
            let mut frame = Frame::new("film");
            let warmth = [frame.temp_buffer("warmth", 16)];
            let to = Joined {
                rest: frame.buffer(&rest),
                now: frame.temp_buffer("now", 48 * 3),
                rows: 3,
                first: 0,
                values: &warmth,
            };
            let kernel = kernels.get(kernel);
            mover
                .pass(&mut frame, kernel, &to, &time.strikes, Tick(tick), 0..3)
                .unwrap();
            let (now, warm) = (frame.read_back(to.now), frame.read_back(warmth[0]));
            let done = runner.run(frame).unwrap();
            let warm = done.values::<f32>(warm).unwrap()[..3].to_vec();
            (done.values::<PieceNow>(now).unwrap(), warm)
        };
        let (still, cold) = at(48_000);
        assert!(still.iter().all(|now| now.at_rest == 1));
        assert_eq!(cold, [0.0, 0.0, 0.5]);
        // Half way: the lightest is pushed most, and the film's value has changed with it.
        let (now, warm) = at(96_000);
        for (row, lean) in [1.0, 0.5, 0.25].into_iter().enumerate() {
            assert!((now[row].place[1] - lean).abs() < 1e-5, "{now:?}");
            assert!((warm[row] - cold[row] - lean).abs() < 1e-5, "{warm:?}");
        }
        assert!(at(144_000).0.iter().all(|now| now.at_rest == 1));
    }

    fn mistakes(gpu: &Device) {
        let (scene, _) = film();
        let (table, graph) = scene.object("banners").unwrap().pieces().unwrap();
        let good = std::fs::read_to_string(folder().join("gust.slang")).unwrap();
        let place = std::env::temp_dir().join(format!("rendom-motion-{}", std::process::id()));
        std::fs::create_dir_all(&place).unwrap();
        let compile = |text: &str| {
            std::fs::write(place.join("gust.slang"), text).unwrap();
            let film = Film {
                operators: &scene.film.operators,
                folder: &place,
            };
            let mover = Mover::new(gpu, &table, graph, &film).unwrap();
            let compiler = Compiler::new().cache_dir(None);
            compiler.compile(mover.source()).map_err(translate)
        };
        assert!(compile(&good).is_ok());
        let line = 1 + good
            .lines()
            .position(|line| line.contains("float blow"))
            .unwrap();
        for (from, to, line) in [
            ("my.weight", "my.wieght", line),
            ("float blow", "flot blow", line),
            ("import motion;", "import motoin;", 3),
            // The function is not there at all: the file itself is named.
            ("GustOut gust(", "GustOut gusts(", 1),
        ] {
            let error = compile(&good.replace(from, to)).unwrap_err();
            let at = error.place.clone().unwrap();
            println!("{error}\n    at {}:{}", at.file, at.line);
            assert_eq!(error.code, "shader.compile");
            assert!(at.file.ends_with("gust.slang"), "{at:?}");
            assert_eq!(at.line as usize, line, "{error}");
        }
        std::fs::remove_file(place.join("gust.slang")).unwrap();
        let film = Film {
            operators: &scene.film.operators,
            folder: &place,
        };
        let error = Mover::new(gpu, &table, graph, &film).err().unwrap();
        assert_eq!(error.code, "operator.file_missing");
        std::fs::remove_dir(&place).unwrap();
    }

    /// Dust from strikes is where the processor says, and before and after its life it is so to the bit: the identity of a
    /// frame relies on that.
    fn same_points(gpu: &Device, table: &Table, graph: &rendom_motion::Graph) {
        let (object, strikes) = (common::object(), common::strikes());
        let rows = table.rows() as u32;
        let mover = Mover::new(gpu, table, graph, &Film::default()).unwrap();
        let mut kernels = Kernels::new(gpu, Compiler::new());
        let kernel = kernels.add(mover.source().clone()).unwrap();
        let rest = gpu.upload("rest", &table.points(object).unwrap()).unwrap();
        for tick in [0, 100_000, 250_000, 700_000].map(Tick) {
            let mut frame = Frame::new("puffs");
            let now = frame.temp_buffer("now", 16 * u64::from(rows));
            let to = Joined { rest: frame.buffer(&rest), now, rows, first: 0, values: &[] };
            mover.pass(&mut frame, kernels.get(kernel), &to, &strikes, tick, 0..rows).unwrap();
            let back = frame.read_back(now);
            let card: Vec<PointNow> = Runner::new(gpu).run(frame).unwrap().values(back).unwrap();
            let plain = points_at(table, object, graph, &strikes, tick).unwrap();
            let there = plain.iter().filter(|now| now.radius > 0.0).count();
            assert!(there == 0 || there > 100, "{there}");
            let (born, lasts) = (table.i32s("born").unwrap(), table.f32s("lasts").unwrap());
            for (row, (card, plain)) in card.iter().zip(&plain).enumerate() {
                let since = tick.0 - 24_000 - i64::from(born[row]);
                if since <= 0 || since >= (240_000.0 * lasts[row]) as i64 {
                    assert_eq!(card, plain);
                    assert_eq!(card.radius, 0.0);
                    continue;
                }
                assert!((card.radius - plain.radius).abs() < 1e-5, "{card:?} {plain:?}");
                let off = rendom_core::math::sub(card.place, plain.place);
                assert!(off.iter().all(|x| x.abs() < 1e-3), "{off:?}");
            }
        }
    }

    /// Points go the same way through the card.
    fn points(gpu: &Device) {
        let rows = 5_000;
        let mut dice = common::Dice(1);
        let births = (0..rows).map(|i| if i % 5 == 0 { 90_000 } else { 0 });
        let table = Table::default()
            .with("id", Column::U32((0..rows).collect()))
            .with("birth", Column::I32(births.collect()))
            .with(
                "rest_radius",
                Column::F32((0..rows).map(|_| dice.unit()).collect()),
            )
            .with(
                "rest_place",
                Column::Vec3((0..rows).map(|_| dice.vec3(-200.0, 200.0)).collect()),
            );
        let table = table
            .with(
                "air_place",
                Column::Vec3(vec![[3.0, -8.0, 20.0]; rows as usize]),
            )
            .with("born", Column::I32((0..rows).map(|i| 80 * i as i32 - 100_000).collect()))
            .with("throw", Column::Vec3((0..rows).map(|_| dice.vec3(-6.0, 6.0)).collect()))
            .with("lasts", Column::F32((0..rows).map(|_| 0.4 + dice.unit()).collect()));
        let puffs = graph(r#"[{"name": "puff", "operator": "puff", "set": {"at": 0.5, "life": 5, "curl": 1.5}}]"#);
        same_points(gpu, &table, &puffs);
        let graph = graph(
            r#"[{"name": "wind", "operator": "drift", "set": {"wind": [3, -1.5, -9], "air": [90, 60, 70], "edge": 5}},
                {"name": "swirl", "operator": "noise", "inputs": ["wind"], "set": {"amount": 3, "swirl": 12, "period": 4, "which": 2}}]"#,
        );
        let object = common::object();
        let strikes = common::strikes();
        let mover = Mover::new(gpu, &table, &graph, &Film::default()).unwrap();
        let mut kernels = Kernels::new(gpu, Compiler::new());
        let kernel = kernels.add(mover.source().clone()).unwrap();
        let rest = gpu.upload("rest", &table.points(object).unwrap()).unwrap();
        for tick in [0, 77_777, 400_001].map(Tick) {
            let mut frame = Frame::new("points");
            let to = Joined {
                rest: frame.buffer(&rest),
                now: frame.temp_buffer("now", 16 * u64::from(rows)),
                rows,
                first: 0,
                values: &[],
            };
            mover
                .pass(
                    &mut frame,
                    kernels.get(kernel),
                    &to,
                    &strikes,
                    tick,
                    0..rows,
                )
                .unwrap();
            let back = frame.read_back(to.now);
            let card: Vec<PointNow> = Runner::new(gpu).run(frame).unwrap().values(back).unwrap();
            let plain = points_at(&table, object, &graph, &strikes, tick).unwrap();
            for (card, plain) in card.iter().zip(&plain) {
                // near a side of the box a thousandth of a millimetre of the place is one of the radius
                assert!((card.radius - plain.radius).abs() < 0.1e-3);
                let mut off = rendom_core::math::sub(card.place, plain.place);
                // at the very side one of them may be back at the other side already; there both have no size
                if plain.radius < 1e-3 {
                    for (off, air) in off.iter_mut().zip([90.0, 60.0, 70.0]) {
                        *off -= air * (*off / air).round();
                    }
                }
                assert!(
                    off.iter().map(|x| x * x).sum::<f32>().sqrt() < 0.25e-3,
                    "{off:?}"
                );
            }
        }
    }
}
