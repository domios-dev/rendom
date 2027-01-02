//! Screens: where the picture of a `material.screen` lies on its thing. The picture itself comes from the caller
//! ([`Pictures`]) and knows nothing of screens. Shader: slang/screen.slang.

use crate::kinds;
use bytemuck::{NoUninit, Pod, Zeroable};
use rendom_core::math::{Turn, Vec3, add, rotate, rotate_back, scale, sub};
use rendom_core::{Error, Failure, Name, PieceRest, Strikes, Tick};
use rendom_graph::BufferId;
use rendom_scene::{Build, Fit, Object, Scene, Seen};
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
    cast: f32,
    offset_x: f32,
    offset_y: f32,
    clear: f32,
    _pad: [f32; 2],
}

const _: () = {
    const fn plain<T: NoUninit>() {}
    plain::<ScreenAt>()
};

/// A thing with a screen, as it rests: the box its picture lies on.
pub(crate) struct Screen {
    pub object: Name,
    pub look: Name,
    pub lies: bool,
    place: Vec3,
    turn: Turn,
    pub size: Vec3,
    /// The pieces whose front it is, and how they move, if they do.
    pub rest: Vec<PieceRest>,
    pub moves: bool,
    /// The parts of its face that shine on what is around it, each with one colour. Empty where it gives no light: in a
    /// mirror only, passed by by light, a plane, or in a model.
    pub cells: Vec<Cell>,
}

/// A part of the face of a screen that counts as one lamp.
#[derive(Clone, Copy)]
pub(crate) struct Cell {
    /// The piece it lies on.
    pub row: usize,
    /// Its middle from the middle of the piece, along the piece's axes.
    pub own: Vec3,
    /// From the axes of the screen to those of the piece.
    pub turn: Turn,
    /// To the right and down from the middle of the screen.
    pub at: [f32; 2],
    /// Width and height.
    pub size: [f32; 2],
    /// The share of it that is there; a part that broke off fills its box only partly.
    pub share: f32,
}

/// A whole screen has about so many cells. Their number does not depend on its size: from two widths away a finer light is
/// not told apart.
const CELLS: f32 = 96.0;
/// A broken one has never more than so many.
const MOST_CELLS: usize = 1024;

/// All things with a screen, in the order of the scene, and behind them those in its models. In a model the box lies in
/// the space of the model.
pub(crate) fn screens(scene: &Scene, strikes: &Strikes, film: Option<rendom_scene::Film<'_>>) -> Result<Vec<Screen>, Error> {
    let mut all = Vec::new();
    // the copies of a model are too many for lamps: their screens are seen, and shine by the light that goes on from there
    let ours = scene.objects.iter().map(|object| (object, true));
    for (object, shines) in ours.chain(scene.model_objects().map(|object| (object, false))) {
        let look = scene.looks.get(&object.look);
        let Some(look) = look.filter(|look| look.kind.as_str() == kinds::SCREEN) else {
            continue;
        };
        let clear_glass = look
            .values
            .iter()
            .any(|(name, v)| name.as_str() == "clear" && v.iter().any(|x| *x > 0.0))
            || crate::look::has_track(scene, film, &format!("{}.clear", object.look));
        let mut screen = screen(object, shines, clear_glass)?;
        // A lamp has to be known here and not only on the card. A screen that an operator of the film moves is seen all the
        // same; only who asks for its light by name hears that there is none.
        if screen.moves
            && !screen.cells.is_empty()
            && let Err(error) = object.pieces_at(strikes, Tick(0))
        {
            let asked = look.values.iter().any(|(name, cast)| name.as_str() == "cast" && cast.iter().any(|x| *x > 0.0));
            if error.code != "operator.no_cpu_version" {
                return Err(error);
            }
            if asked {
                let message = format!(
                    "the look \"{}\" asks for light of the screen \"{}\" (cast), but {}: where it is, is known only on the card",
                    object.look, object.name, error.message
                );
                return Err(Error::new(
                    Failure::Refused,
                    "look.screen_light",
                    message,
                    "leave out `cast`, then the screen only glows; or move it by operators of the engine",
                ));
            }
            screen.cells.clear();
        }
        all.push(screen);
    }
    Ok(all)
}

fn screen(object: &Object, shines: bool, clear_glass: bool) -> Result<Screen, Error> {
    let rest = match object.pieces() {
        Some((table, _)) => table.pieces(object.id())?,
        None => Vec::new(),
    };
    let (place, turn, size) =
        common(&rest).unwrap_or((object.at, object.turn(), object.size));
    let mut screen = Screen {
        object: object.name.clone(),
        look: object.look.clone(),
        lies: matches!(object.build, Build::Plane),
        place,
        turn,
        size,
        moves: object.pieces().is_some_and(|(_, graph)| *graph != Default::default()),
        rest,
        cells: Vec::new(),
    };
    if shines && (object.casts || clear_glass) && object.seen != Seen::Mirror {
        screen.cells = cells(&screen, object)?;
    }
    Ok(screen)
}

/// Cuts the front into cells of one size, those of a piece together as large as its front.
fn cells(screen: &Screen, object: &Object) -> Result<Vec<Cell>, Error> {
    let (of, shapes) = object.shapes();
    let fills = shapes.iter().map(|shape| {
        let body = shape.body()?;
        let [low, high] = body.bounds;
        Ok(body.volume / (0..3).map(|i| high[i] - low[i]).product::<f32>())
    });
    let fills = fills.collect::<Result<Vec<f32>, Error>>()?;
    let mut side = (screen.size[0] * screen.size[2] / CELLS).sqrt();
    loop {
        let mut all = Vec::new();
        for (row, rest) in screen.rest.iter().enumerate() {
            // the axes of the piece in the space of the screen
            let turn = product(back(screen.turn), rest.rest_turn);
            let middle = rotate_back(screen.turn, sub(rest.rest_place, screen.place));
            let half = extent(turn, rest.full_size);
            if middle[1] - half[1] > -0.5 * screen.size[1] + (0.02 * screen.size[1]).max(0.002) {
                continue;
            }
            let share = match of.get(row) {
                Some(shape) if *shape > 0 => fills[*shape as usize - 1],
                _ => 1.0,
            };
            let count = [half[0], half[2]].map(|half| (2.0 * half / side).round().max(1.0));
            let size = [2.0 * half[0] / count[0], 2.0 * half[2] / count[1]];
            for z in 0..count[1] as u32 {
                for x in 0..count[0] as u32 {
                    let right = middle[0] - half[0] + (x as f32 + 0.5) * size[0];
                    let up = middle[2] - half[2] + (z as f32 + 0.5) * size[1];
                    let place = [right, middle[1] - half[1], up];
                    all.push(Cell {
                        row,
                        own: rotate_back(turn, sub(place, middle)),
                        turn: back(turn),
                        at: [right, -up],
                        size,
                        share,
                    });
                }
            }
        }
        if all.len() <= MOST_CELLS || all.len() <= screen.rest.len() {
            return Ok(all);
        }
        side *= 1.5;
    }
}

/// Half the box around a turned box.
fn extent(turn: Turn, size: Vec3) -> Vec3 {
    let mut half = [0.0; 3];
    for (axis, long) in size.iter().enumerate() {
        let mut own = [0.0; 3];
        own[axis] = 0.5 * long;
        let own = rotate(turn, own);
        (0..3).for_each(|i| half[i] += own[i].abs());
    }
    half
}

fn back([x, y, z, w]: Turn) -> Turn {
    [-x, -y, -z, w]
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
pub(crate) fn product(a: Turn, b: Turn) -> Turn {
    let ([ax, ay, az, aw], [bx, by, bz, bw]) = (a, b);
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

#[derive(Clone, Copy)]
pub(crate) struct Lead<'a> {
    object: &'a Object,
    base: rendom_scene::Base,
}

impl<'a> Lead<'a> {
    pub fn from_state(scene: &'a Scene, state: &rendom_scene::FrameState, name: &Name) -> Option<Self> {
        let object = scene.object(name.as_str()).filter(|object| scene.can_perform_base(object))?;
        let base = state.object(name.as_str())?.pose.base?;
        (base.place != object.at || base.turn != object.turn() || base.scale != [1.0; 3])
            .then_some(Self { object, base })
    }

    pub fn place(self, point: Vec3) -> Vec3 {
        use rendom_core::math::rotate_back;
        let local = rotate_back(self.object.turn(), sub(point, self.object.at));
        add(self.base.place, rotate(self.base.turn, self.size(local)))
    }

    pub fn turn(self, turn: Turn) -> Turn {
        product(self.base.turn, product(back(self.object.turn()), turn))
    }

    pub fn size(self, size: Vec3) -> Vec3 {
        std::array::from_fn(|axis| self.base.scale[axis] * size[axis])
    }
}

impl Screen {
    pub fn at(&self, values: &kinds::Screen, post: &Post, picture: Option<PictureAt>, lead: Option<Lead<'_>>) -> ScreenAt {
        let none = PictureAt {
            first: 0,
            levels: 0,
            size: [1; 2],
            fit: Fit::Fill,
        };
        let picture = picture.unwrap_or(none);
        ScreenAt {
            place: lead.map_or(self.place, |lead| lead.place(self.place)),
            first: picture.first,
            turn: lead.map_or(self.turn, |lead| lead.turn(self.turn)),
            size: lead.map_or(self.size, |lead| lead.size(self.size)),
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
            cast: if self.cells.is_empty() { 0.0 } else { values.cast },
            offset_x: values.offset_x,
            offset_y: values.offset_y,
            clear: values.clear,
            _pad: [0.0; 2],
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
        screens(&scene, &Strikes::default(), None).unwrap().remove(0)
    }

    #[test]
    fn a_channel_can_make_a_noncasting_screen_clear() {
        let scene: Scene = serde_json::from_value(json!({
            "schema": "rendom.scene/1", "name": "t", "frame": [9,16], "seed": 1, "shots": [],
            "looks": {"pane": {"kind": "material.screen", "picture": {"source": "a.png"}}},
            "objects": [{"name": "s", "class": "free", "size": [2,0.1,4],
                "at": [0,0,2], "look": "pane", "casts": false}],
        })).unwrap();
        let time: rendom_core::FilmTime = serde_json::from_value(json!({"rate": [24,1], "end": 1, "strikes": {}})).unwrap();
        let channel = rendom_scene::Channel { values: vec![1.0], steps: false };
        let shot = rendom_scene::Performed::new(
            Tick(0), Tick(0), Some(Tick(1)), Default::default(),
            [(Name::new("pane.clear").unwrap(), channel)].into(), Default::default(), Tick(0),
        );
        let rows = rendom_scene::Performance {
            of: rendom_scene::SceneId::of(0, &scene, &time),
            shots: [(Name::new("s1").unwrap(), std::sync::Arc::new(shot))].into(),
        };
        let film = rendom_scene::Film {
            scene: &scene, time: &time, folder: std::path::Path::new("."), rows: Some(&rows),
        };
        assert!(screens(&scene, &time.strikes, None).unwrap()[0].cells.is_empty());
        assert!(!screens(&scene, &time.strikes, Some(film)).unwrap()[0].cells.is_empty());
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

    /// Where an operator of the film moves a screen is known only on the card: it is seen, without light. Who asks for its
    /// light hears which one it is.
    #[test]
    fn a_screen_that_the_film_moves_is_seen_and_gives_no_light() {
        let scene = |values: serde_json::Value| -> Scene {
            serde_json::from_value(json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 1, "shots": [],
                "film": {"operators": [{"name": "sink", "about": "down", "file": "sink.slang", "parameters": {},
                    "reads": [{"name": "place", "kind": "vec3"}], "writes": [{"name": "place", "kind": "vec3"}]}]},
                "looks": {"film": {"kind": "material.screen", "picture": {"source": "a.png"}, "values": values}},
                "objects": [{"name": "s", "class": "free", "size": [2, 0.1, 4], "at": [0, 0, 2], "look": "film",
                    "build": {"kind": "solid", "operators": [{"name": "down", "operator": "sink"}]}}]}))
            .unwrap()
        };
        let quiet = screens(&scene(json!({})), &Strikes::default(), None).unwrap();
        assert!(quiet[0].moves && quiet[0].cells.is_empty());
        assert!(screens(&scene(json!({"cast": [0]})), &Strikes::default(), None).unwrap()[0].cells.is_empty());
        let error = screens(&scene(json!({"cast": [2]})), &Strikes::default(), None).err().unwrap();
        assert_eq!(error.code, "look.screen_light");
        assert!(error.message.contains("\"s\"") && error.message.contains("\"sink\""), "{}", error.message);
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
