use rendom_core::math::{dot, sub};
use rendom_core::{FilmTime, FrameRate, Name, Strikes, Tick};
use rendom_scene::{Build, Scene, Snapshot};
use rendom_solid::Solid;
use rendom_water::Water;
use std::path::{Path, PathBuf};

fn pool_scene(bed: Option<&str>) -> (Scene, PathBuf, Name) {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../rendom-solid/tests/fixtures");
    let mut scene = Scene::load_file(folder.join("scene.json")).unwrap();
    scene.film.rules = Some(2);
    let mut pool = scene.object("slope").unwrap().clone();
    let name = Name::new("pool").unwrap();
    pool.name = name.clone();
    pool.size = [4.23, 3.17, 4.0];
    pool.at = [-2.2, -1.7, 0.8];
    pool.yaw = 33.0;
    pool.pitch = 0.0;
    pool.roll = 0.0;
    pool.build = Build::Water {
        waves: 0.19,
        length: 1.8,
        wind: -15.0,
        cell: Some(0.27),
        bed: bed.map(|name| Name::new(name).unwrap()),
    };
    scene.objects.push(pool);
    (scene, folder, name)
}

fn snapshot(scene: Scene, folder: &Path) -> Snapshot {
    let time = FilmTime {
        rate: FrameRate::new(24, 1).unwrap(),
        end: Tick(96_000),
        strikes: Strikes::default(),
    };
    Snapshot::unperformed(scene, time, folder, 0).unwrap()
}

#[test]
fn answers_on_the_emitted_triangles_at_early_and_late_ticks() {
    let (scene, folder, name) = pool_scene(None);
    let snapshot = snapshot(scene, &folder);
    let solid = Solid::prepare(&snapshot).unwrap();
    let water = Water::prepare(&snapshot, &name, &solid).unwrap();
    let triangles: Vec<_> = water.grid().triangles().collect();
    for tick in [Tick(48_000), Tick(48_000 * 60 * 60 * 3)] {
        let waves = water.waves_at(tick);
        let mut worst = 0.0_f32;
        for i in 0..5_000 {
            let triangle = triangles[(i * 73 + 17) % triangles.len()];
            let [a, b, c] = triangle.map(|index| water.vertex(index, &waves));
            let u = (i % 79 + 1) as f32 / 81.0;
            let v = (1.0 - u) * (i % 97 + 1) as f32 / 99.0;
            let point: [f32; 3] = std::array::from_fn(|axis| {
                a[axis] + u * (b[axis] - a[axis]) + v * (c[axis] - a[axis])
            });
            let hit = water.at([point[0], point[1]], tick).unwrap();
            worst = worst.max((point[2] - hit.height).abs());
            assert!(dot(hit.up, sub(b, a)).abs() < 0.00001);
            assert!(dot(hit.up, sub(c, a)).abs() < 0.00001);
        }
        assert!(
            worst <= 0.001,
            "worst error at tick {} was {worst} m",
            tick.0
        );
    }
    assert!(water.at([100.0, 100.0], Tick(0)).is_none());
}

#[test]
fn named_bed_is_sampled_in_world_space() {
    let (scene, folder, name) = pool_scene(Some("slope"));
    let snapshot = snapshot(scene, &folder);
    let solid = Solid::prepare(&snapshot).unwrap();
    let water = Water::prepare(&snapshot, &name, &solid).unwrap();
    let bed = water.bed();
    assert!(bed.iter().any(|&z| z != bed[0]));
    let query = water.at([-2.2, -1.7], Tick(0)).unwrap();
    assert!(query.depth < 2.0);
}

#[test]
fn rejects_moving_beds_overlapping_pools_and_oversized_grids() {
    let (scene, folder, name) = pool_scene(Some("turning"));
    let error = |scene| {
        let snapshot = snapshot(scene, &folder);
        let solid = Solid::prepare(&snapshot).unwrap();
        Water::prepare(&snapshot, &name, &solid).err().unwrap()
    };
    assert_eq!(error(scene.clone()).code, "water.bed_moves");

    let mut overlapping = scene.clone();
    let mut duplicate = overlapping.object(name.as_str()).unwrap().clone();
    duplicate.name = Name::new("other_pool").unwrap();
    duplicate.yaw = 123.0;
    overlapping.objects.push(duplicate);
    assert_eq!(error(overlapping).code, "water.overlap");

    let mut fine = scene.clone();
    let Build::Water { cell, .. } = &mut fine.objects.last_mut().unwrap().build else {
        unreachable!()
    };
    *cell = Some(0.001);
    let failure = error(fine);
    assert_eq!(failure.code, "water.too_fine");
    assert!(failure.next.contains("0.008261719"));

    let mut old = scene;
    old.film.rules = None;
    assert!(old.check().iter().any(|error| error.code == "water.rules"));
}
