//! Models on the card, each stored once, and what the shaders have to know of their copies.
//!
//! A model is one shape for the ray structure: the boxes of its bodies as triangles, twelve for each, so the number of a
//! triangle tells the body. A copy is one instance of it. `slang/rest.slang` of rendom-core has the way from the row of
//! a hit to the body.

use crate::world::{World, refused};
use bytemuck::{Pod, Zeroable};
use rendom_core::PieceRest;
use rendom_core::math::{Vec3, add, rotate};
use rendom_gpu::{Accel, Buffer, Device, Mesh, Result};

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

pub(crate) struct Copies {
    /// Each row of a hit keeps so many bits for the number of a body.
    pub bits: u32,
    /// `copy_rest`, `copy_models` and `body_objects`.
    pub buffers: [Buffer; 3],
    /// One ray structure for each model.
    pub models: Vec<Accel>,
    /// The row of the first body in the buffer at rest: the number of all pieces.
    pub first_body: u32,
}

/// The bodies of all models in the order in which they lie behind the pieces.
pub(crate) fn bodies(world: &World) -> Vec<PieceRest> {
    let models = world.models.iter().flat_map(|model| &model.pieces);
    models.flat_map(|pieces| pieces.rest).copied().collect()
}

/// The triangles of the unit box, in the order of its sides: -x +x -y +y -z +z.
fn mesh(gpu: &Device, name: &str, bodies: &[PieceRest]) -> Result<Accel> {
    let mut corners: Vec<Vec3> = Vec::with_capacity(8 * bodies.len());
    let mut indices: Vec<u32> = Vec::with_capacity(36 * bodies.len());
    for (n, body) in bodies.iter().enumerate() {
        for corner in 0..8 {
            let side = |axis: usize| if corner >> axis & 1 == 1 { 0.5 } else { -0.5 };
            let own = std::array::from_fn(|axis| side(axis) * body.full_size[axis]);
            corners.push(add(body.rest_place, rotate(body.rest_turn, own)));
        }
        indices.extend(rendom_gpu::UNIT_BOX_SIDES.iter().map(|i| 8 * n as u32 + i));
    }
    let mesh = Mesh {
        corner_count: corners.len() as u32,
        corners: gpu.upload("corners of a model", &corners)?,
        triangles: indices.len() as u32 / 3,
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
    pub fn new(gpu: &Device, world: &World) -> Result<Option<Self>> {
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
            models.push(mesh(gpu, &format!("model {n}"), &own)?);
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
        let addresses: Vec<u64> = models.iter().map(Accel::address).collect();
        Ok(Some(Self {
            bits,
            buffers: [
                gpu.upload("copies at rest", &rest)?,
                gpu.upload("models", &addresses)?,
                gpu.upload("objects of bodies", &objects)?,
            ],
            models,
            first_body: rows as u32,
        }))
    }

    /// Memory of the models and of what is known of each copy, in bytes, without the records of the bodies.
    pub fn bytes(&self) -> u64 {
        let structures: u64 = self.models.iter().map(Accel::bytes).sum();
        structures + self.buffers.iter().map(Buffer::size).sum::<u64>()
    }
}
