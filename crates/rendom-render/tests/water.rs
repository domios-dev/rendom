use rendom_core::math::dot;
use rendom_core::{FilmTime, FrameRate, Name, Strikes, Tick};
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Drawn, FileFormat, Quality, Renderer};
use rendom_scene::{Scene, Snapshot};
use rendom_water::Water;
use std::path::Path;

#[test]
#[ignore = "uses the card for the fast raster and clay ray depth comparison"]
fn same_pool_depth_through_the_cut_and_at_three_hours() {
    let scene: Scene = serde_json::from_str(r#"{
        "schema":"rendom.scene/1", "name":"water_proof", "seed":1, "frame":[160,90],
        "film":{"rules":2},
        "objects":[
            {"name":"bed", "class":"block", "size":[5,4,0.2], "at":[0,0,-0.23],
                "pitch":5,"look":"stone"},
            {"name":"pool", "class":"block", "size":[4.5,2.7,1], "at":[0,0,0],
                "yaw":7,"look":"stone",
                "build":{"kind":"water","waves":0.08,"length":1.1,"wind":19,"cell":0.13,"bed":"bed"}}
        ],
        "looks":{"stone":{"kind":"material.plain","values":{"colour":[0.45,0.5,0.53]}}},
        "shots":[
            {"name":"first", "from":0, "to":1, "shutter":0,
             "camera":[{"at":0, "pos":[0,-0.8,4], "target":[0,0,0], "vfov":42}]},
            {"name":"cut", "from":1, "to":10801, "shutter":0,
             "camera":[{"at":1, "pos":[0.1,-0.6,4], "target":[0,0,0], "vfov":42}]}
        ]
    }"#).unwrap();
    let time = FilmTime {
        rate: FrameRate::new(24, 1).unwrap(),
        end: Tick::from_seconds(10801.0),
        strikes: Strikes::default(),
    };
    let snapshot = Snapshot::unperformed(scene, time, Path::new("."), 0).unwrap();
    let film = snapshot.film();
    let name = Name::new("pool").unwrap();
    let pool_id = name.object_id().0;
    let water = Water::prepare(film, &name).unwrap();
    let gpu = Device::new(DeviceOptions {
        validation: true,
        ..Default::default()
    })
    .unwrap();
    let late = 3 * 60 * 60 * 24;
    for preset in [Quality::CLAY, Quality::FAST] {
        let quality = Quality {
            size: film.scene.frame,
            samples: 1,
            file: FileFormat::Png16Small,
            ..Quality::named(preset).unwrap()
        };
        let [width, height] = quality.size;
        let draw = |renderer: &mut Renderer, number| -> Drawn {
            let started = renderer.start(number).unwrap();
            renderer.finish(started).unwrap()
        };
        let mut renderer = Renderer::new(&gpu, film, &quality).unwrap();
        let mut queries = 0;
        let mut worst = 0.0_f32;
        let mut late_picture = Vec::new();
        for number in [23, 24, late] {
            let frame = draw(&mut renderer, number);
            let tick = film.time.rate.frame_to_tick(i64::from(number));
            let camera = film.state_at(tick).unwrap().camera;
            let forward = camera.axes()[1];
            let ids = frame
                .frame
                .layer("ids")
                .unwrap()
                .image()
                .pixels()
                .as_u32()
                .unwrap();
            let depth = frame
                .frame
                .layer("depth")
                .unwrap()
                .image()
                .pixels()
                .as_f32()
                .unwrap();
            let samples: &[[f32; 2]] = if preset == Quality::FAST {
                // Fast resolves a coherent pixel at the centre, with sample zero at an edge.
                &[[0.5, 0.5], [0.375, 0.125]]
            } else {
                &[[0.375, 0.125]]
            };
            for (pixel, &depth) in depth.iter().enumerate() {
                if ids[2 * pixel] != pool_id {
                    continue;
                }
                let [x, y] = [(pixel as u32 % width) as f32, (pixel as u32 / width) as f32];
                let error = samples
                    .iter()
                    .filter_map(|&[dx, dy]| {
                        let uv = [(x + dx) / width as f32, (y + dy) / height as f32];
                        let way = camera.direction(uv, width as f32 / height as f32);
                        let distance = depth / dot(way, forward);
                        let place: [f32; 3] =
                            std::array::from_fn(|axis| camera.pos[axis] + way[axis] * distance);
                        water
                            .at([place[0], place[1]], tick)
                            .map(|surface| (place[2] - surface.height).abs())
                    })
                    .fold(f32::INFINITY, f32::min);
                worst = worst.max(error);
                queries += 1;
            }
            if number == late {
                late_picture = frame.picture.pixels().to_le_bytes();
            }
        }
        println!("{preset}: {queries} pool pixels, worst depth error {worst:.8} m");
        assert!(queries >= 10_000 && worst <= 0.001);
        drop(renderer);
        let mut alone = Renderer::new(&gpu, film, &quality).unwrap();
        assert_eq!(
            draw(&mut alone, late).picture.pixels().to_le_bytes(),
            late_picture
        );
    }
}
