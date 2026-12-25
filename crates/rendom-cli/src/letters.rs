//! What a finished frame says of the words in it: are some cut off, or too weak to be read?

use rendom_core::{Error, FilmTime, Tick};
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

/// Where the object is seen, as a mask of one channel; `None`: hardly anywhere.
fn mask(drawn: &Drawn, object: u32) -> Option<Image> {
    let ids = drawn.frame.layer("ids")?.image().pixels().as_u32()?;
    let seen: Vec<u8> = ids
        .chunks_exact(2)
        .map(|id| if id[0] == object { 255 } else { 0 })
        .collect();
    if seen.iter().filter(|x| **x > 0).count() < LEAST_PIXELS {
        return None;
    }
    Image::from_u8(drawn.picture.size(), PixelFormat::R8, ColorSpace::Data, seen).ok()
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
        let Build::Letters { layer, .. } = &object.build else {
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
        let mask = mask(drawn, object.id().0);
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
