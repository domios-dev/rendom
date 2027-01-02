//! A pool's ordinary mesh entry and the pass that moves its corners in place.

use bytemuck::{Pod, Zeroable};
use rendom_core::math::Vec3;
use rendom_core::{Digest, Tick};
use rendom_gpu::{Accel, Buffer, Device, Kernel, Mesh as Triangles, Result};
use rendom_graph::{BufferId, Graph};
use rendom_mesh::{Corner, Material, Mesh, Part};
use rendom_shader::ShaderSource;
use rendom_water::Water;
use std::sync::Arc;

/// Mesh in the pool's local axes. The bounds give the instance's scale even at a flat tick.
pub fn mesh(water: &Water, depth: f32) -> Mesh {
    let grid = water.grid();
    let [width, length] = grid.cells;
    let [w, l] = grid.size;
    let corners = (0..=length)
        .flat_map(|y| {
            (0..=width).map(move |x| {
                let [x, y] = grid.local_corner(x, y);
                Corner {
                    place: [x, y, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    ..Corner::default()
                }
            })
        })
        .collect();
    let triangles: Vec<_> = grid.triangles().collect();
    let parts = vec![Part {
        node: "water".into(),
        material: 0,
        first: 0,
        count: triangles.len() as u32,
        cut: false,
    }];
    Mesh {
        corners,
        triangles,
        parts,
        materials: vec![Material::default()],
        pictures: Vec::new(),
        bounds: [[0.0, 0.0, -0.5 * depth], [w, l, 0.5 * depth]],
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        foliage: None,
        ignored: Vec::new(),
    }
}

/// Pair a normal mesh key with its pool, so it remains in the same row and mesh tables.
#[derive(Clone)]
pub struct Pool {
    pub mesh: Digest,
    pub water: Arc<Water>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    size: Vec3,
    cell: f32,
    stride: u32,
    count: u32,
    first: u32,
    _pad: u32,
}

pub(crate) struct Actor {
    water: Arc<Water>,
    params: Params,
    corners: Buffer,
    pub(crate) blas: Accel,
}

impl Actor {
    pub(crate) fn new(
        gpu: &Device,
        pool: &Pool,
        mesh: &Mesh,
        resting: &[Vec3],
        first: u32,
    ) -> Result<Self> {
        let corners = gpu.upload("rest corners of a pool", resting)?;
        let count = resting.len() as u32;
        let blas = gpu.dynamic_mesh_accel(
            "pool",
            Triangles {
                corners: corners.clone(),
                corner_count: count,
                indices: gpu.upload("triangles of a pool", &mesh.triangles)?,
                triangles: mesh.triangles.len() as u32,
                asked: 0,
            },
        )?;
        let grid = pool.water.grid();
        let params = Params {
            size: mesh.size(),
            cell: grid.cell,
            stride: grid.cells[0] + 1,
            count,
            first,
            _pad: 0,
        };
        Ok(Self {
            water: Arc::clone(&pool.water),
            params,
            corners,
            blas,
        })
    }

    pub(crate) fn record(
        &self,
        g: &mut Graph,
        kernel: &Kernel,
        tick: Tick,
        corners: BufferId,
        normals: BufferId,
    ) {
        let vertices = g.buffer(&self.corners);
        let waves = self
            .water
            .waves_at(tick)
            .map(|w| [w.across[0], w.across[1], w.amplitude, w.phase]);
        let phases = g.temp_buffer("pool waves", size_of_val(&waves) as u64);
        g.upload(phases, &waves);
        g.pass("move pool corners", kernel)
            .constants("params", &self.params)
            .read("waves", phases)
            .write("blas_corners", vertices)
            .update("mesh_corners", corners)
            .update("mesh_normals", normals)
            .threads([self.params.count, 1, 1]);
        let blas = g.accel(&self.blas);
        g.refit_mesh("refit pool", blas);
    }

    pub(crate) fn corner_bytes(&self) -> u64 {
        self.corners.size()
    }
}

pub(crate) fn source() -> ShaderSource {
    ShaderSource::file(format!("{}/water.slang", crate::SLANG_FOLDER))
        .include_dir(rendom_core::SLANG_FOLDER)
        .define("WAVE_COUNT", rendom_water::WAVE_COUNT as u32)
}
