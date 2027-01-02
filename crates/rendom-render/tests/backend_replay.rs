#[allow(dead_code)]
mod common {
    pub mod film;
}

use rendom_core::FilmTime;
use rendom_gpu::DeviceOptions;
use rendom_render::{Film, Quality, Renderer};
use rendom_scene::Scene;

#[test]
fn a_fast_frame_replays_with_a_reader_wait_across_submissions() {
    let gpu = rendom_render::open_device(DeviceOptions::default()).unwrap();
    let fixture = common::film::film();
    let folder = fixture.folder();
    let scene = Scene::read("scene.json", &fixture.scene.to_string()).unwrap();
    let time = FilmTime::read("time.json", &fixture.time.to_string()).unwrap();
    let film = Film {
        scene: &scene,
        time: &time,
        folder: folder.path(),
        rows: None,
    };
    let quality = Quality {
        size: scene.frame.map(|side| side * 8),
        ..Quality::named("fast").unwrap()
    };
    let mut renderer = Renderer::new(&gpu, film, &quality).unwrap();
    let replay = rendom_graph::proof::fast_frame(4, || {
        let frame = renderer.start(4).unwrap();
        renderer.finish(frame).unwrap();
    })
    .unwrap();
    assert!(
        replay
            .frame
            .passes
            .iter()
            .any(|pass| pass.name == "raster vis")
    );
    assert!(
        replay
            .frame
            .passes
            .iter()
            .any(|pass| pass.name == "read back")
    );
    assert!(!replay.reader.is_empty() && !replay.buffer.is_empty());
    assert_eq!(replay.planted_error, "fake.missing_wait");
}
