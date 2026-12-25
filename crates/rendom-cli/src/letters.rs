//! What a finished frame says of the words in it: are some cut off, or too weak to be read?

use rendom_core::math::{Vec3, add, dot, rotate_back, scale, sub};
use rendom_core::{Camera, Error, FilmTime, Tick};
use rendom_image::{ColorSpace, Image, PixelFormat};
use rendom_letters::{
    ContrastConfig, DistanceLayer, FramingSeverity, LetteringPlacement, PlacedWord, check_contrast,
    check_framing,
};
use rendom_render::Drawn;
use rendom_scene::{Build, Scene, WorldBox, state_at};
use serde_json::{Value, json};
use std::path::Path;

/// The part of the picture at each side that some screens hide.
const SAFE: f32 = 0.05;
/// Fewer pixels than this are no words that somebody has to read here.
const LEAST_PIXELS: usize = 60;

/// The words of a layer in metres from the middle of the box they fill.
fn words_in(layer: &DistanceLayer, space: &WorldBox) -> Vec<PlacedWord> {
    let [left, low, right, top] = layer.ink_bounds;
    let grown = [space.size[0] / (right - left), space.size[2] / (top - low)];
    let middle = [0.5 * (left + right), 0.5 * (low + top)];
    let place = |i: usize, x: f32| (x - middle[i % 2]) * grown[i % 2];
    let words = layer.words.iter().map(|word| PlacedWord {
        bounds: std::array::from_fn(|i| place(i, word.bounds[i])),
        ..word.clone()
    });
    words.collect()
}

/// In a mask: a face that is read, and the sides of solid letters. Those are neither word nor ground.
const READ: u8 = 255;
const SIDE: u8 = 51;

/// Does a place on the words belong to the face that whoever stands at `eye` reads? `room`: metres it may lie deeper.
fn is_read(space: &WorldBox, eye: Vec3, place: Vec3, room: f32) -> bool {
    let own = |at: Vec3| rotate_back(space.turn, sub(at, space.middle))[1];
    let side = if own(eye) < 0.0 { -1.0 } else { 1.0 };
    side * own(place) >= 0.5 * space.size[1] - room
}

/// The places of the picture, row by row, from their depth along the view axis.
fn places(camera: &Camera, [width, height]: [u32; 2], depths: &[f32]) -> impl Iterator<Item = Vec3> {
    let forward = camera.axes()[1];
    let aspect = width as f32 / height as f32;
    depths.iter().enumerate().map(move |(at, depth)| {
        let [x, y] = [at as u32 % width, at as u32 / width];
        let screen = [(x as f32 + 0.5) / width as f32, (y as f32 + 0.5) / height as f32];
        let way = camera.direction(screen, aspect);
        add(camera.pos, scale(way, depth / dot(way, forward)))
    })
}

/// Where the words of an object are seen, as a mask of one channel; `None`: hardly anywhere. `space`: where they stand,
/// if it is known; then their sides are told from the face that is read.
fn mask(drawn: &Drawn, object: u32, camera: &Camera, space: Option<(WorldBox, f32)>) -> Option<Image> {
    let ids = drawn.frame.layer("ids")?.image().pixels().as_u32()?;
    let depths = drawn.frame.layer("depth")?.image().pixels().as_f32()?;
    let size = drawn.picture.size();
    let pixels = [size.width, size.height];
    let seen = ids.chunks_exact(2).zip(places(camera, pixels, depths)).zip(depths);
    let mut seen: Vec<u8> = seen
        .map(|((id, place), depth)| match &space {
            _ if id[0] != object => 0,
            Some((space, bevel)) => {
                // the first ray of a pixel does not go through its middle
                let room = bevel + 1e-3 + 2.0 * camera.pixel_size(*depth, size.height);
                if is_read(space, camera.pos, place, room) { READ } else { SIDE }
            }
            None => READ,
        })
        .collect();
    let count = |seen: &[u8], what: u8| seen.iter().filter(|x| **x == what).count();
    if count(&seen, READ) + count(&seen, SIDE) < LEAST_PIXELS {
        return None;
    }
    if count(&seen, READ) < LEAST_PIXELS {
        // whoever looks along the words sees only sides, and these are all there is to judge
        for one in &mut seen {
            *one = if *one > 0 { READ } else { 0 };
        }
    }
    Image::from_u8(size, PixelFormat::R8, ColorSpace::Data, seen).ok()
}

/// One entry for each object made of words that this frame shows. Empty: it shows none.
pub fn judge(
    scene: &Scene,
    time: &FilmTime,
    folder: &Path,
    tick: Tick,
    drawn: &Drawn,
) -> Result<Vec<Value>, Error> {
    let mut all = Vec::new();
    let words = |object: &&rendom_scene::Object| matches!(object.build, Build::Letters { .. });
    if !scene.objects.iter().any(|object| words(&object)) {
        return Ok(all);
    }
    let state = state_at(scene, &time.strikes, tick)?;
    let size = drawn.picture.size();
    for (object, at) in scene.objects.iter().zip(&state.objects) {
        let Build::Letters { layer, bevel, .. } = &object.build else {
            continue;
        };
        // where only the card knows the place, the picture alone is judged
        let framing = match at.space() {
            Err(_) => None,
            Ok(space) if space.size[0] <= 0.0 || space.size[2] <= 0.0 => continue,
            Ok(space) => {
                let layer = DistanceLayer::load(&folder.join(&layer.file), Some(layer.digest))?;
                let placement = LetteringPlacement {
                    at: space.middle,
                    turn: space.turn,
                    thickness: space.size[1],
                };
                let words = words_in(&layer, &space);
                let pixels = [size.width, size.height];
                Some(check_framing(&words, &placement, &state.camera, pixels, SAFE, tick))
            }
        };
        let space = at.space().ok().map(|space| (space, *bevel));
        let mask = mask(drawn, object.id().0, &state.camera, space);
        let inside = |b: [f32; 4]| b[0] < 1.0 && b[1] < 1.0 && b[2] > 0.0 && b[3] > 0.0;
        let shown = framing.as_ref().is_some_and(|f| f.text_screen_box.is_some_and(inside));
        if mask.is_none() && !shown {
            continue; // they belong to another shot
        }
        let mut warnings = Vec::new();
        for word in framing.iter().flat_map(|framing| &framing.warnings) {
            let what = match word.severity {
                FramingSeverity::OutsideFrame => "cut_off",
                _ => "near_edge",
            };
            warnings.push(json!({"code": what, "word": word.word, "message": word.message}));
        }
        let mut entry = json!({"object": object.name});
        if let Some(mask) = mask {
            let report = check_contrast(&drawn.picture, &mask, ContrastConfig::default())?;
            entry["contrast"] = json!((f64::from(report.contrast_ratio) * 100.0).round() / 100.0);
            if report.too_weak {
                warnings.push(json!({"code": "too_weak", "message": report.message}));
            }
        } else {
            warnings.push(json!({"code": "hidden", "message": "the words stand in the picture, but something hides them or they are too small to read"}));
        }
        entry["warnings"] = json!(warnings);
        all.push(entry);
    }
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_core::math::{rotate, turn_around};

    /// A pixel on the front of turned words is read, one on their side is not; from behind it is the back.
    #[test]
    fn the_face_that_is_read_is_told_from_the_sides() {
        let space = WorldBox {
            middle: [1.0, 2.0, 1.5],
            turn: turn_around([0.0, 0.0, 1.0], 0.5),
            size: [3.0, 0.2, 1.0],
        };
        let camera = |pos: Vec3| Camera {
            pos,
            target: space.middle,
            vfov: 30.0,
            focus: 8.0,
            aperture: 0.0,
            shift: [0.0, 0.0],
        };
        let size = [270, 480];
        let aspect = size[0] as f32 / size[1] as f32;
        for (eye, front) in [([3.0, -8.0, 2.0], -0.1), ([-2.0, 12.0, 2.0], 0.1)] {
            let camera = camera(eye);
            // where the pixel of a place on the words says it is
            let seen = |own: Vec3| {
                let place = add(space.middle, rotate(space.turn, own));
                let (screen, depth) = camera.screen(place, aspect).unwrap();
                let at = [0, 1].map(|i| (screen[i] * size[i] as f32) as u32);
                let mut depths = vec![1.0; (size[0] * size[1]) as usize];
                let at = (at[1] * size[0] + at[0]) as usize;
                depths[at] = depth;
                let found = places(&camera, size, &depths).nth(at).unwrap();
                let room = 0.005 + 1e-3 + 2.0 * camera.pixel_size(depth, size[1]);
                is_read(&space, camera.pos, found, room)
            };
            assert!(seen([0.7, front, 0.2]));
            assert!(seen([-0.9, front, -0.3]));
            assert!(!seen([0.7, 0.0, 0.2]), "the middle of a side");
            assert!(!seen([0.7, -front, 0.2]), "the far edge of a side");
        }
    }
}
