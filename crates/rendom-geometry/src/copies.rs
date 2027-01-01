//! Models on the card, each stored once, and what the shaders have to know of their copies.
//!
//! A model is one shape for the ray structure: the boxes of its bodies as triangles, twelve for each, so the number of a
//! triangle tells the body. A body with a shape is no box: its triangles, a hair larger than the body, are not opaque, so
//! that a ray asks for the body in them. A copy is one instance of it. `slang/rest.slang` of rendom-core has the way from the row of
//! a hit to the body.

use crate::world::{World, refused};
use bytemuck::{Pod, Zeroable};
use rendom_core::PieceRest;
use rendom_core::math::{Vec3, add, rotate};
use crate::meshes::Meshes;
use rendom_gpu::{Accel, Buffer, Device, Mesh, Result, ShapeTable};
use std::sync::Arc;

const NO_COPY: u32 = u32::MAX;

/// The same fields as in rest.slang.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CopyRest {
    first: u32,
    model: u32,
    scale: f32,
    lean: [f32; 2],
    number: u32,
    row_of: u32,
}

/// Static per-row copy transform info at rest (`first == u32::MAX` when the row is not a copy).
#[derive(Clone, Copy, Debug)]
pub struct CopyRowInfo {
    pub first: u32,
    pub model: u32,
    pub scale: f32,
    pub lean: [f32; 2],
}

pub(crate) struct Copies {
    /// Each row of a hit keeps so many bits for the number of a body.
    pub bits: u32,
    /// `copy_rest`, `copy_models` and `body_objects`.
    pub buffers: [Buffer; 3],
    /// One ray structure for each model.
    pub models: Vec<Accel>,
    /// The row of the first body in the buffer at rest: the number of all pieces.
    pub first_body: u32,
    /// CPU copy of each piece row's copy info (`first == u32::MAX` when not a copy).
    pub row_info: Arc<Vec<CopyRowInfo>>,
}

/// The bodies of all models in the order in which they lie behind the pieces.
pub(crate) fn bodies(world: &World) -> Vec<PieceRest> {
    let models = world.models.iter().flat_map(|model| &model.pieces);
    models.flat_map(|pieces| pieces.rest).copied().collect()
}

/// So much larger is the box round a body with a shape: rounding loses no ray that grazes it, also far from the zero of
/// the world. Its sides are no hits, the body decides.
const MARGIN: f32 = 1e-4;

/// The triangles of a model.
struct Triangles {
    corners: Vec<Vec3>,
    indices: Vec<u32>,
    /// So many opaque ones, and behind them so many that are not.
    opaque: u32,
    asked: u32,
}

/// Twelve for each body, in the order of the sides of its box: -x +x -y +y -z +z. `shaped` tells the bodies that are no
/// boxes.
fn triangles(bodies: &[PieceRest], shaped: &[bool]) -> Triangles {
    let mut corners: Vec<Vec3> = Vec::with_capacity(8 * bodies.len());
    let mut indices: Vec<u32> = Vec::with_capacity(36 * bodies.len());
    for (n, body) in bodies.iter().enumerate() {
        for corner in 0..8 {
            let side = |axis: usize| if corner >> axis & 1 == 1 { 0.5 } else { -0.5 };
            let room = if shaped[n] { 2.0 * MARGIN } else { 0.0 };
            let own = std::array::from_fn(|axis| side(axis) * (body.full_size[axis] + room));
            corners.push(add(body.rest_place, rotate(body.rest_turn, own)));
        }
        indices.extend(rendom_gpu::UNIT_BOX_SIDES.iter().map(|i| 8 * n as u32 + i));
    }
    let opaque = indices.len() as u32 / 3;
    let mut asked = 0;
    if shaped.contains(&true) {
        // Both parts have a place for every body, so a triangle tells the body in either. Where a body is not in a
        // part its triangles have no size there, and the build leaves them out.
        asked = opaque;
        let mut second = indices.clone();
        for (n, shaped) in shaped.iter().enumerate() {
            let other = if *shaped { &mut indices } else { &mut second };
            other[36 * n..36 * (n + 1)].fill(8 * n as u32);
        }
        indices.extend(second);
    }
    Triangles {
        corners,
        indices,
        opaque,
        asked,
    }
}

fn mesh(gpu: &Device, name: &str, bodies: &[PieceRest], shaped: &[bool]) -> Result<Accel> {
    let Triangles {
        corners,
        indices,
        opaque,
        asked,
    } = triangles(bodies, shaped);
    let mesh = Mesh {
        corner_count: corners.len() as u32,
        corners: gpu.upload("corners of a model", &corners)?,
        triangles: opaque,
        asked,
        indices: gpu.upload("triangles of a model", &indices)?,
    };
    let accel = gpu.mesh_accel(name, mesh)?;
    let mut commands = gpu.commands()?;
    commands.build(&accel, None)?;
    gpu.submit(commands)?;
    Ok(accel)
}

/// Bytes of a copy in `copy_rest`.
pub(crate) const BYTES: u64 = size_of::<CopyRest>() as u64;

impl Copies {
    /// `None`: the world has no copies.
    pub fn new(
        gpu: &Device,
        world: &World,
        meshes: Option<&Meshes>,
        shapes: &mut ShapeTable,
    ) -> Result<Option<Self>> {
        if world.pieces.iter().all(|pieces| pieces.copies.is_none()) {
            return Ok(None);
        }
        let rows: usize = world.pieces.iter().map(|pieces| pieces.rest.len()).sum();
        let mut first = Vec::new();
        let (mut next, mut most) = (rows as u32, 1);
        let (mut objects, mut models) = (Vec::new(), Vec::new());
        // the stones of the bodies' objects stand behind those of the pieces
        let mut object = world.pieces.len() as u32;
        for (n, model) in world.models.iter().enumerate() {
            let own: Vec<PieceRest> = model.pieces.iter().flat_map(|p| p.rest).copied().collect();
            for pieces in &model.pieces {
                objects.extend(std::iter::repeat_n(object, pieces.rest.len()));
                object += 1;
            }
            first.push(next);
            next += own.len() as u32;
            most = most.max(own.len());
            let shaped: Vec<bool> = model
                .pieces
                .iter()
                .flat_map(|p| (0..p.rest.len()).map(|row| p.shapes.of.get(row).is_some_and(|n| *n > 0)))
                .collect();
            // a mesh is the only body of its model, and its structure is there already
            let only = model.pieces.iter().find_map(|pieces| pieces.shapes.mesh.map(|m| (m, pieces.shapes.mesh_key)));
            models.push(match (only, meshes) {
                (Some((only, key)), Some(meshes)) => meshes.shape_by_key(key, only),
                _ => mesh(gpu, &format!("model {n}"), &own, &shaped)?,
            });
        }
        let bits = usize::BITS - (most - 1).max(1).leading_zeros();
        let copied = world.pieces.iter().filter(|pieces| pieces.copies.is_some());
        let copied: usize = copied.map(|pieces| pieces.rest.len()).sum();
        if (copied as u64) << bits > 1 << 31 {
            return refused(
                "copies.too_many",
                format!(
                    "{copied} copies beside a model of {most} bodies are too many for one number"
                ),
                "Copy smaller models: a wall and a roof by themselves instead of a whole tower.",
            );
        }
        let none = CopyRest {
            first: NO_COPY,
            model: 0,
            scale: 1.0,
            lean: [0.0; 2],
            number: 0,
            row_of: 0,
        };
        let mut rest: Vec<CopyRest> = Vec::with_capacity(rows);
        // the row of each copy
        let mut numbers: Vec<u32> = Vec::new();
        for pieces in &world.pieces {
            let Some(copies) = &pieces.copies else {
                rest.resize(rest.len() + pieces.rest.len(), none);
                continue;
            };
            let start = rest.len() as u32;
            rest.extend((0..pieces.rest.len()).map(|row| {
                let model = copies.of[copies.variant.get(row).map_or(0, |n| *n as usize)];
                let [x, y, _] = copies.lean.get(row).copied().unwrap_or_default();
                CopyRest {
                    first: first[model],
                    model: model as u32,
                    scale: copies.scale.get(row).copied().unwrap_or(1.0),
                    lean: [x, y],
                    number: numbers.len() as u32 + row as u32,
                    row_of: 0,
                }
            }));
            numbers.extend(start..rest.len() as u32);
        }
        for (entry, row) in rest.iter_mut().zip(&numbers) {
            entry.row_of = *row;
        }
        let row_info: Vec<CopyRowInfo> = rest
            .iter()
            .map(|entry| CopyRowInfo {
                first: entry.first,
                model: entry.model,
                scale: entry.scale,
                lean: entry.lean,
            })
            .collect();
        let references: Vec<_> = models.iter().map(|shape| shapes.push(shape.clone())).collect();
        Ok(Some(Self {
            bits,
            buffers: [
                gpu.upload("copies at rest", &rest)?,
                gpu.upload("models", &references)?,
                gpu.upload("objects of bodies", &objects)?,
            ],
            models,
            first_body: rows as u32,
            row_info: Arc::new(row_info),
        }))
    }

    /// Memory of the models and of what is known of each copy, in bytes, without the records of the bodies.
    pub fn bytes(&self) -> u64 {
        let structures: u64 = self.models.iter().map(Accel::bytes).sum();
        structures + self.buffers.iter().map(Buffer::size).sum::<u64>()
    }
}

#[test]
fn a_triangle_tells_its_body_in_both_parts() {
    let body = |x: f32| PieceRest {
        rest_place: [x, 0.0, 0.0],
        rest_turn: [0.0, 0.0, 0.0, 1.0],
        full_size: [1.0, 1.0, 2.0],
        ..PieceRest::zeroed()
    };
    let bodies = [body(0.0), body(5.0), body(10.0)];
    let there = |of: &[u32]| of.chunks(36).map(|own| own.iter().any(|i| *i != own[0])).collect::<Vec<_>>();
    let all = triangles(&bodies, &[false, true, false]);
    assert_eq!((all.opaque, all.asked, all.indices.len()), (36, 36, 216));
    let (opaque, asked) = all.indices.split_at(108);
    assert_eq!(there(opaque), [true, false, true]);
    assert_eq!(there(asked), [false, true, false]);
    // and every corner that a triangle names belongs to that body
    for (n, own) in opaque.chunks(36).chain(asked.chunks(36)).enumerate() {
        assert!(own.iter().all(|i| *i as usize / 8 == n % 3));
    }
    // the box round a shape is a hair larger than its body
    let high = |n: usize| all.corners[8 * n..8 * (n + 1)].iter().map(|c| c[2]).fold(0.0, f32::max);
    assert_eq!((high(0), high(1)), (1.0, 1.0 + MARGIN));
    // boxes alone have one part, as before
    let plain = triangles(&bodies, &[false; 3]);
    assert_eq!((plain.asked, plain.indices.len()), (0, 108));
}
