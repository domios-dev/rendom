#[allow(dead_code)]
mod common {
    pub mod film;
}

use rendom_core::FilmTime;
use rendom_gpu::{Device, DeviceOptions};
use rendom_render::{Film, PictureOut, Quality, Renderer};
use rendom_scene::Scene;

#[test]
fn fast_finish_omits_padding_at_odd_sizes() {
    let fixture = common::film::film();
    let folder = fixture.folder();
    let time = FilmTime::read("time.json", &fixture.time.to_string()).unwrap();
    let device = Device::new(DeviceOptions::default()).unwrap();
    for size in [[97, 61], [271, 483]] {
        let mut scene = fixture.scene.clone();
        scene["frame"] = serde_json::json!(size);
        let scene = Scene::read("scene.json", &scene.to_string()).unwrap();
        let film = Film {
            scene: &scene,
            time: &time,
            folder: folder.path(),
            rows: None,
        };
        let quality = Quality {
            size,
            ..Quality::named(Quality::FAST).unwrap()
        };
        let mut renderer = Renderer::new(&device, film, &quality).unwrap();
        let frame = renderer.start(0).unwrap();
        let drawn = renderer.finish(frame).unwrap();
        let pixels = drawn.picture.pixels().as_u8().unwrap();
        assert_eq!(pixels.len(), (size[0] * size[1] * 3) as usize);

        renderer.set_picture_out(PictureOut::Rgba8).unwrap();
        let frame = renderer.start(0).unwrap();
        let mut rgba = Vec::new();
        renderer.finish_rgba8(frame, &mut rgba).unwrap();
        assert_eq!(rgba.len(), (size[0] * size[1] * 4) as usize);
        assert!(
            pixels
                .chunks_exact(3)
                .zip(rgba.chunks_exact(4))
                .all(|(rgb, rgba)| rgb == &rgba[..3])
        );
    }
}
