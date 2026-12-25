//! Screens: where the picture of a `material.screen` lies on its thing. The picture itself comes from the caller
//! ([`Pictures`]) and knows nothing of screens. Shader: slang/screen.slang.

use crate::kinds;
use bytemuck::{NoUninit, Pod, Zeroable};
use rendom_core::math::{Turn, Vec3, add, rotate, rotate_back, scale, sub};
use rendom_core::{Error, Name, PieceRest};
use rendom_graph::BufferId;
use rendom_scene::{Build, Fit, Object, Scene};
use rendom_shading::Post;

/// The pictures of a frame, one for each look that names one and shows it now.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pictures<'a> {
    /// Their dots one behind the other, a `u32` each: red, green and blue in sRGB from the lowest byte on.
    pub texels: Option<BufferId>,
    /// Where the picture of a look lies in them. A look that is not named shows none.
    pub shown: &'a [(Name, PictureAt)],
}

/// One picture among the dots of a frame. Behind it lie its smaller versions, each half as wide and high.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PictureAt {
    /// Its first dot.
    pub first: u32,
    /// How many versions there are, itself among them.
    pub levels: u32,
    /// Width and height.
    pub size: [u32; 2],
    /// How it lies on a face of another shape.
    pub fit: Fit,
}

/// The same fields as `ScreenAt` in slang/screen.slang.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct ScreenAt {
    place: Vec3,
    first: u32,
    turn: Turn,
    size: Vec3,
    levels: u32,
    picture: [u32; 2],
    whole: u32,
    lies: u32,
    frame: Vec3,
    bright: f32,
    gloss: f32,
    contrast: f32,
    k: f32,
    white: f32,
    saturation: f32,
    fade: f32,
    unused: [f32; 2],
}

const _: () = {
    const fn plain<T: NoUninit>() {}
    plain::<ScreenAt>()
};

/// A thing with a screen, as it rests: the box its picture lies on.
pub(crate) struct Screen {
    pub object: Name,
    pub look: Name,
    lies: bool,
    place: Vec3,
    turn: Turn,
    size: Vec3,
}

/// All things with a screen, in the order of the scene, and behind them those in its models. In a model the box lies in
/// the space of the model.
pub(crate) fn screens(scene: &Scene) -> Result<Vec<Screen>, Error> {
    let mut all = Vec::new();
    for object in scene.objects.iter().chain(scene.model_objects()) {
        let look = scene.looks.get(&object.look);
        if look.is_some_and(|look| look.kind.as_str() == kinds::SCREEN) {
            all.push(screen(object)?);
        }
    }
    Ok(all)
}

fn screen(object: &Object) -> Result<Screen, Error> {
    let rest = match object.pieces() {
        Some((table, _)) => table.pieces(object.id())?,
        None => Vec::new(),
    };
    let (place, turn, size) =
        common(&rest).unwrap_or((object.at, object.turn(), object.size));
    Ok(Screen {
        object: object.name.clone(),
        look: object.look.clone(),
        lies: matches!(object.build, Build::Plane),
        place,
        turn,
        size,
    })
}

/// The box around all pieces along the axes of the block they were cut from. One piece alone is its own block, so a
/// screen may lean; pieces of several blocks have none in common, and the picture lies on the box of their thing.
fn common(rest: &[PieceRest]) -> Option<(Vec3, Turn, Vec3)> {
    let anchor = |r: &PieceRest| {
        let place = add(r.rest_place, rotate(r.rest_turn, r.anchor_place));
        let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        (place, axes.map(|a| rotate(r.rest_turn, rotate(r.anchor_turn, a))))
    };
    let first = rest.first()?;
    let (zero, axes) = anchor(first);
    let turn = product(first.rest_turn, first.anchor_turn);
    let near = |a: Vec3, b: Vec3, by: f32| (0..3).all(|i| (a[i] - b[i]).abs() <= by);
    let (mut low, mut high) = ([f32::MAX; 3], [f32::MIN; 3]);
    for r in rest {
        let (place, own) = anchor(r);
        if !near(place, zero, 1e-3) || !(0..3).all(|i| near(own[i], axes[i], 1e-3)) {
            return None;
        }
        for corner in 0..8 {
            let side = |i: usize| (((corner >> i) & 1) as f32 - 0.5) * r.full_size[i];
            let at = add(r.rest_place, rotate(r.rest_turn, [side(0), side(1), side(2)]));
            let at = rotate_back(turn, sub(at, zero));
            for i in 0..3 {
                (low[i], high[i]) = (low[i].min(at[i]), high[i].max(at[i]));
            }
        }
    }
    let middle = scale(add(low, high), 0.5);
    Some((add(zero, rotate(turn, middle)), turn, sub(high, low)))
}

/// First `b`, then `a`.
fn product(a: Turn, b: Turn) -> Turn {
    let ([ax, ay, az, aw], [bx, by, bz, bw]) = (a, b);
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

impl Screen {
    pub fn at(&self, values: &kinds::Screen, post: &Post, picture: Option<PictureAt>) -> ScreenAt {
        let none = PictureAt {
            first: 0,
            levels: 0,
            size: [1; 2],
            fit: Fit::Fill,
        };
        let picture = picture.unwrap_or(none);
        ScreenAt {
            place: self.place,
            first: picture.first,
            turn: self.turn,
            size: self.size,
            levels: picture.levels,
            picture: picture.size,
            whole: u32::from(picture.fit == Fit::Whole),
            lies: self.lies.into(),
            frame: values.frame,
            bright: values.bright,
            gloss: values.gloss,
            contrast: post.contrast,
            k: post.middle_in.powf(post.contrast) * (1.0 / post.middle_out - 1.0 / post.white),
            white: post.white,
            saturation: post.saturation,
            fade: post.fade_colour,
            unused: [0.0; 2],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn of(object: serde_json::Value) -> Screen {
        let scene = json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 1, "objects": [object],
            "looks": {"film": {"kind": "material.screen", "picture": {"source": "a.png"}}}, "shots": []});
        let scene: Scene = serde_json::from_value(scene).unwrap();
        screens(&scene).unwrap().remove(0)
    }

    fn close(a: Vec3, b: Vec3) {
        assert!((0..3).all(|i| (a[i] - b[i]).abs() < 1e-5), "{a:?} {b:?}");
    }

    /// The halves of a broken screen carry the picture of the whole one; a wall of blocks has one picture for all.
    #[test]
    fn parts_keep_the_picture_of_their_block() {
        let one = of(json!({"name": "s", "class": "free", "size": [2, 0.1, 4], "at": [1, 2, 3], "yaw": 90, "look": "film"}));
        close(one.place, [1.0, 2.0, 3.0]);
        close(one.size, [2.0, 0.1, 4.0]);
        let blocks = |anchor: serde_json::Value| {
            json!({"name": "s", "class": "free", "size": [2, 0.1, 4], "at": [1, 2, 3], "yaw": 90, "look": "film",
            "build": {"kind": "pieces", "table": {"id": {"u32": [1, 2]}, "rest_place": {"vec3": [[0, 0, -1], [0, 0, 1]]},
                "full_size": {"vec3": [[2, 0.1, 2], [2, 0.1, 2]]}, "anchor_place": {"vec3": anchor}}}})
        };
        for anchor in [json!([[0, 0, -1], [0, 0, -3]]), json!([[0, 0, -1], [0, 0, -1]])] {
            let two = of(blocks(anchor));
            close(two.place, one.place);
            close(two.size, one.size);
            close(rotate(two.turn, [1.0, 0.0, 0.0]), rotate(one.turn, [1.0, 0.0, 0.0]));
        }
    }

    /// One piece that leans takes its picture along.
    #[test]
    fn a_piece_that_leans_leans_its_picture() {
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let leans = of(json!({"name": "s", "class": "free", "size": [2, 4, 4], "at": [0, 0, 0], "look": "film",
            "build": {"kind": "pieces", "table": {"id": {"u32": [1]}, "rest_turn": {"turn": [[half, 0, 0, half]]},
                "rest_place": {"vec3": [[0, 0, 0]]}, "full_size": {"vec3": [[2, 0.1, 4]]}}}}));
        close(leans.size, [2.0, 0.1, 4.0]);
        close(rotate(leans.turn, [0.0, 0.0, 1.0]), [0.0, -1.0, 0.0]);
    }
}
