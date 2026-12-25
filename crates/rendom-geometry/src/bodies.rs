//! The convex bodies of a film on the card, each different one once.

use crate::forms::{FORM, Forms};
use crate::letters::{LETTERS, Words};
use crate::world::World;
use bytemuck::{Pod, Zeroable};
use rendom_core::math::Vec3;
use rendom_core::shape::Body;
use rendom_core::{Error as Refusal, Shape};
use rendom_gpu::{Buffer, Device, Error, Result};
use std::collections::HashMap;

/// The buffers of shape.slang, in the order of [`Bodies::buffers`].
pub(crate) const NAMES: [&str; 4] = ["shape_of", "shapes", "shape_faces", "shape_cuts"];

/// The same fields as in shape.slang.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShapeRest {
    first_face: u32,
    faces: u32,
    first_cut: u32,
    cuts: u32,
    inner: f32,
    bevel: f32,
    chip_depth: f32,
    chip_share: f32,
    cut: u32,
    thin: u32,
    whole: u32,
    place: Vec3,
    whole_size: Vec3,
    part_size: Vec3,
}

/// This shape is no part of another one.
const NO_PART: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShapeCut {
    faces: u32,
    at: Vec3,
    along: Vec3,
    mask: u32,
}

pub(crate) struct Bodies {
    pub buffers: [Buffer; 4],
    /// The longest way through the box of a piece that has a shape.
    pub widest: f32,
    /// Are there boxes, too?
    pub boxes: bool,
    /// Different shapes.
    pub count: usize,
    /// The words among them.
    pub words: Option<Words>,
    /// The named shapes among them.
    pub forms: Option<Forms>,
}

/// The two outer faces between which a body with cut faces is thinnest: relief must leave a middle between them. A part
/// that has no two such faces is as thick as the stone it was cut from, and nobody knows how thick that is.
fn thin(body: &Body) -> u32 {
    let mut best = (f32::INFINITY, NO_PAIR);
    let outer = |i: usize| body.cut_faces >> i & 1 == 0;
    for (i, a) in body.faces.iter().enumerate().filter(|(i, _)| outer(*i)) {
        for (j, b) in body.faces[..i]
            .iter()
            .enumerate()
            .filter(|(j, _)| outer(*j))
        {
            let along: f32 = (0..3).map(|x| a[x] * b[x]).sum();
            if along < -0.7 && a[3] + b[3] < best.0 {
                best = (a[3] + b[3], i as u32 | (j as u32) << 8);
            }
        }
    }
    best.1
}
const NO_PAIR: u32 = 0xffff;

/// The body in a box that runs from -1 to 1.
fn unit(body: &Body) -> (Vec<[f32; 4]>, Vec<ShapeCut>, f32) {
    let [low, high] = body.bounds;
    let half: Vec3 = std::array::from_fn(|i| 0.5 * (high[i] - low[i]));
    let middle: Vec3 = std::array::from_fn(|i| 0.5 * (high[i] + low[i]));
    let faces: Vec<[f32; 4]> = body
        .faces
        .iter()
        .map(|f| {
            let n = [0, 1, 2].map(|i| f[i] * half[i]);
            let long = n.iter().map(|x| x * x).sum::<f32>().sqrt();
            let d = f[3] - (0..3).map(|i| f[i] * middle[i]).sum::<f32>();
            [n[0] / long, n[1] / long, n[2] / long, d / long]
        })
        .collect();
    // the seed takes nothing off where a cut face ends: the body goes on in the next one
    let mask = |c: &rendom_core::shape::Cut| {
        let faces = &c.faces[..c.count as usize];
        faces.iter().fold(0, |mask, face| mask | 1 << face)
    };
    let taken = body.cuts.iter().filter(|c| mask(c) & body.cut_faces == 0);
    let cuts = taken.map(|c| ShapeCut {
        faces: c.faces[0] | c.faces[1] << 8 | if c.count == 3 { c.faces[2] } else { 255 } << 16,
        at: std::array::from_fn(|i| (c.at[i] - middle[i]) / half[i]),
        along: std::array::from_fn(|i| c.along[i] / half[i]),
        mask: mask(c),
    });
    // a ball around the mean of the corners: not the largest one, but surely inside
    let count = body.corners.len() as f32;
    let heart: Vec3 = std::array::from_fn(|i| {
        body.corners
            .iter()
            .map(|c| (c[i] - middle[i]) / half[i])
            .sum::<f32>()
            / count
    });
    let depth = |f: &[f32; 4]| f[3] - (0..3).map(|i| f[i] * heart[i]).sum::<f32>();
    let inner = faces.iter().map(depth).fold(f32::INFINITY, f32::min);
    (faces, cuts.collect(), inner)
}

/// What makes two shapes the same for the card.
fn key(shape: &Shape) -> Vec<u32> {
    let own = [shape.bevel, shape.chip_depth, shape.chip_share];
    let own = own.map(|x| x.unwrap_or(-1.0).to_bits());
    let faces = shape.faces.iter().flatten().map(|x| x.to_bits());
    let cut = shape.cut.iter().copied();
    let whole = shape
        .of
        .iter()
        .flat_map(|whole| whole.place.iter().chain(&whole.size));
    let whole = whole.map(|x| x.to_bits());
    own.into_iter()
        .chain(faces)
        .chain(cut)
        .chain(whole)
        .collect()
}

/// The errors of the card have codes that live as long as the program.
fn of_card(error: Refusal) -> Error {
    const CODES: [&str; 8] = [
        "shape.open",
        "shape.not_convex",
        "shape.no_volume",
        "shape.too_many_faces",
        "shape.not_a_number",
        "shape.edge",
        "shape.cut",
        "shape.whole",
    ];
    let code = CODES.into_iter().find(|code| *code == error.code);
    Error::new(code.unwrap_or("shape.refused"), error.message, error.next)
}

impl Bodies {
    /// Checks all shapes, those of the models too, and brings them to the card. `None`: everything is a box. Objects are
    /// counted with those of the models behind the others.
    pub fn new(gpu: &Device, world: &World) -> Result<Option<Self>> {
        // Number 0 is the box. Only its parts ask for it, and only for its six faces: its bevels are part of its relief.
        let cube = [0, 1, 2].iter().flat_map(|axis| {
            [-1.0, 1.0].map(|side| {
                let mut face = [0.0, 0.0, 0.0, 1.0f32];
                face[*axis] = side;
                face
            })
        });
        let mut faces: Vec<[f32; 4]> = cube.collect();
        let whole_box = ShapeRest {
            faces: 6,
            inner: 1.0,
            whole: NO_PART,
            ..ShapeRest::zeroed()
        };
        let (mut of, mut shapes) = (Vec::new(), vec![whole_box]);
        let mut cuts: Vec<ShapeCut> = Vec::new();
        let mut known: HashMap<Vec<u32>, u32> = HashMap::new();
        let mut widest = 0.0f32;
        let (letters, words) = Words::new(gpu, world)?;
        let (named, forms) = Forms::new(gpu, world)?;
        // the bodies of the models stand behind the pieces, in the order of `copies::bodies`
        let of_models = world.models.iter().flat_map(|model| &model.pieces);
        // the largest copy of any model
        let copies = world.pieces.iter().filter_map(|pieces| pieces.copies);
        let scales = copies.flat_map(|copies| copies.scale).copied();
        let largest = scales.fold(1.0f32, f32::max);
        for (object, pieces) in world.pieces.iter().chain(of_models).enumerate() {
            let in_model = object >= world.pieces.len();
            let list = pieces.shapes.list;
            let mut numbers = vec![0; list.len() + 1];
            // whole bodies first, so that their parts find them
            let order = |part: bool| (0..list.len()).filter(move |n| list[*n].of.is_some() == part);
            for n in order(false).chain(order(true)) {
                let shape = &list[n];
                let whole = shape.of.map(|whole| {
                    let known = whole.shape == 0
                        || list
                            .get(whole.shape as usize - 1)
                            .is_some_and(|w| w.of.is_none());
                    known.then(|| numbers[whole.shape as usize])
                });
                if whole == Some(None) {
                    return Err(of_card(Refusal::new(
                        rendom_core::Failure::Refused,
                        "shape.whole",
                        format!(
                            "shape {} of object {object} is a part of one that is not there or a part itself",
                            n + 1
                        ),
                        "name the whole stone in the list, counted from 1, or 0 for a box",
                    )));
                }
                let whole = whole.flatten().unwrap_or(NO_PART);
                let mut key = key(shape);
                key.push(whole);
                if let Some(old) = known.get(&key) {
                    numbers[n + 1] = *old;
                    continue;
                }
                let body = shape.body().map_err(|mut error| {
                    let name = match shape.name.as_str() {
                        "" => format!("shape {}", n + 1),
                        name => format!("shape \"{name}\""),
                    };
                    error.message = format!("{name} of object {object}: {}", error.message);
                    of_card(error)
                })?;
                let (own_faces, own_cuts, inner) = unit(&body);
                let number = shapes.len() as u32;
                shapes.push(ShapeRest {
                    first_face: faces.len() as u32,
                    faces: own_faces.len() as u32,
                    first_cut: cuts.len() as u32,
                    cuts: own_cuts.len() as u32,
                    inner,
                    bevel: shape.bevel.unwrap_or(-1.0),
                    chip_depth: shape.chip_depth.unwrap_or(-1.0),
                    chip_share: shape.chip_share.unwrap_or(-1.0),
                    cut: body.cut_faces,
                    thin: thin(&body),
                    whole,
                    place: shape.of.map_or([0.0; 3], |whole| whole.place),
                    whole_size: shape.of.map_or([1.0; 3], |whole| whole.size),
                    part_size: std::array::from_fn(|i| body.bounds[1][i] - body.bounds[0][i]),
                });
                faces.extend(own_faces);
                cuts.extend(own_cuts);
                known.insert(key, number);
                numbers[n + 1] = number;
            }
            for (row, rest) in pieces.rest.iter().enumerate() {
                let n = pieces
                    .shapes
                    .of
                    .get(row)
                    .map_or(0, |n| numbers[*n as usize]);
                let n = letters.get(object).copied().flatten().map_or(n, |word| LETTERS | word);
                let n = named.get(object).copied().flatten().map_or(n, |form| FORM | form);
                of.push(n);
                if n > 0 {
                    let long = rest.full_size.iter().map(|x| x * x).sum::<f32>().sqrt();
                    widest = widest.max(if in_model { largest * long } else { long });
                }
            }
        }
        // a buffer cannot be empty; words have neither
        faces.resize(faces.len().max(1), [0.0; 4]);
        cuts.resize(cuts.len().max(1), ShapeCut::zeroed());
        if of.iter().all(|n| *n == 0) {
            return Ok(None);
        }
        Ok(Some(Self {
            boxes: of.contains(&0),
            count: shapes.len() - 1,
            words,
            forms,
            buffers: [
                gpu.upload("shape of each piece", &of)?,
                gpu.upload("shapes", &shapes)?,
                gpu.upload("faces of shapes", &faces)?,
                gpu.upload("edges of shapes", &cuts)?,
            ],
            // a film may let a piece grow beyond its full size
            widest: 1.5 * widest,
        }))
    }
}
