use rendom_core::math::Vec3;
use rendom_core::{Column, Digest, FilmTime, FrameRate, Hit, Name, Ray, Strikes, Table, Tick};
use rendom_geometry::{
    EVERYWHERE, Geometry, HIT_BYTES, Moment, PIECE_BYTES, Pieces, RAY_BYTES, Seen, Shapes, World,
    water,
};
use rendom_gpu::{Device, DeviceOptions};
use rendom_graph::{Graph, Kernels, Runner};
use rendom_scene::{Build, Scene, Snapshot};
use rendom_shader::Compiler;
use rendom_water::Water;
use std::path::Path;
use std::sync::Arc;

#[test]
#[ignore = "uses the card for pool vertex readback and ray masks"]
fn pool_card_vertices_and_rays_match_the_query() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../rendom-solid/tests/fixtures");
    let mut scene = Scene::load_file(folder.join("scene.json")).unwrap();
    scene.film.rules = Some(2);
    let mut pool = scene.object("slope").unwrap().clone();
    pool.name = Name::new("pool").unwrap();
    pool.pitch = 0.0;
    pool.yaw = 37.0;
    pool.size = [7.03, 4.12, 1.0];
    pool.build = Build::Water {
        waves: 0.17,
        length: 1.0,
        wind: 19.0,
        cell: Some(0.13),
        bed: None,
    };
    scene.objects.push(pool.clone());
    let clock = FilmTime {
        rate: FrameRate::new(24, 1).unwrap(),
        end: Tick(96_000),
        strikes: Strikes::default(),
    };
    let snapshot = Snapshot::unperformed(scene, clock, &folder, 0).unwrap();
    let water = Arc::new(Water::prepare(snapshot.film(), &pool.name).unwrap());
    let mesh = water::mesh(&water, pool.size[2]);
    let rest = Table::default()
        .with("id", Column::U32(vec![1]))
        .with("rest_place", Column::Vec3(vec![pool.at]))
        .with("rest_turn", Column::Turn(vec![pool.turn()]))
        .with("full_size", Column::Vec3(vec![pool.size]))
        .pieces(pool.id())
        .unwrap();
    let key = Digest::of(b"test pool mesh");
    let world = World {
        pieces: vec![Pieces {
            rest: &rest,
            stone: None,
            seen: Seen::Both,
            casts: false,
            copies: None,
            shapes: Shapes {
                mesh: Some(&mesh),
                mesh_key: Some(key),
                ..Shapes::default()
            },
        }],
        ..World::default()
    };
    let pools = [water::Pool {
        mesh: key,
        water: Arc::clone(&water),
    }];
    let gpu = Device::new(DeviceOptions {
        validation: true,
        ..Default::default()
    })
    .unwrap();
    let mut kernels = Kernels::new(&gpu, Compiler::new());
    let mut geometry =
        Geometry::new_with_pools(&gpu, &mut kernels, &world, &pools, false, false, None).unwrap();
    let mut runner = Runner::new(&gpu);
    let grid = water.grid();
    let rays: Vec<_> = (0..5_000_u32)
        .map(|i| {
            let [x, y] = grid.world_xy([
                grid.size[0] * ((i * 43 % 5003) as f32 + 0.5) / 5003.0,
                grid.size[1] * ((i * 79 % 5009) as f32 + 0.5) / 5009.0,
            ]);
            Ray {
                from: [x, y, pool.at[2] + 1.0],
                farthest: 2.0,
                way: [0.0, 0.0, -1.0],
                travelled: 0.0,
            }
        })
        .collect();
    let size = [100, 50];
    for tick in [Tick(48_000), Tick(3 * 60 * 60 * 48_000)] {
        let mut graph = Graph::new("water vertex and ray proof");
        let now = graph.temp_buffer("pool pose", PIECE_BYTES);
        graph.upload(now, &[rest[0].resting(0)]);
        let mut sample = geometry.frame(&mut graph, &[0]).unwrap();
        sample
            .sample(
                &mut graph,
                Some(now),
                Moment {
                    tick,
                    frame: 0,
                    field: EVERYWHERE,
                    pixel: 0.001,
                    values: None,
                    lean: None,
                },
            )
            .unwrap();
        let corners = sample
            .mesh_buffers()
            .into_iter()
            .find(|(name, _)| *name == "mesh_corners")
            .unwrap()
            .1;
        let corners = graph.read_back(corners);
        let directions = graph.temp_buffer("pool rays", RAY_BYTES * rays.len() as u64);
        graph.upload(directions, &rays);
        let hit_bytes = HIT_BYTES * rays.len() as u64;
        let direct = graph.temp_buffer("camera hits", hit_bytes);
        let mirror = graph.temp_buffer("mirror hits", hit_bytes);
        let free = graph.temp_buffer("shadow answers", 4 * rays.len() as u64);
        sample.trace(&mut graph, directions, direct, size, false);
        sample.trace(&mut graph, directions, mirror, size, true);
        sample.shadow(&mut graph, directions, free, size, 1);
        let (direct, mirror, free) = (
            graph.read_back(direct),
            graph.read_back(mirror),
            graph.read_back(free),
        );
        sample.end(&mut graph);
        let done = runner.run(graph).unwrap();
        geometry.finish(&done, sample).unwrap();
        let gpu_corners = done.values::<Vec3>(corners).unwrap();
        let waves = water.waves_at(tick);
        let mut vertex_error = 0.0_f32;
        for (i, vertex) in gpu_corners.into_iter().take(mesh.corners.len()).enumerate() {
            let world_z = pool.at[2] + (pool.size[2] * 0.5) * vertex[2];
            vertex_error = vertex_error.max((world_z - water.vertex(i as u32, &waves)[2]).abs());
        }
        let direct = done.values::<Hit>(direct).unwrap();
        let mirror = done.values::<Hit>(mirror).unwrap();
        let free = done.values::<u32>(free).unwrap();
        let mut ray_error = 0.0_f32;
        for (i, ray) in rays.iter().enumerate() {
            let [x, y, _] = ray.from;
            let surface = water.at([x, y], tick).unwrap();
            for hit in [direct[i], mirror[i]] {
                assert!(hit.distance > 0.0);
                assert_eq!(hit.object, pool.id().0);
                ray_error = ray_error.max((surface.height - hit.place[2]).abs());
            }
            assert_eq!(free[i], 1, "the pool must leave shadow rays free");
        }
        println!(
            "tick {}: maximum vertex error {vertex_error:.8} m; ray error {ray_error:.8} m",
            tick.0
        );
        assert!(vertex_error <= 0.001 && ray_error <= 0.001);
    }
}
