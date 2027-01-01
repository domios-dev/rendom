//! What the files of triangles say of their own surface, on the card: `mesh_skin.slang` of rendom-look reads it.

use crate::error::of_card;
use crate::pictures::{Dots, smaller, smaller_rgba};
use bytemuck::{Pod, Zeroable};
use rendom_core::Error;
use rendom_core::math::Vec3;
use rendom_gpu::{Buffer, Device};
use rendom_mesh::{Beyond, Mesh, Paint};

/// The same fields as in mesh_skin.slang, all of them.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Skin {
    first_triangle: u32,
    first_uv: u32,
    first_part: u32,
    parts: u32,
}

const NO_UV: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Part {
    first: u32,
    material: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PaintAt {
    first: u32,
    levels: u32,
    size: [u32; 2],
    beyond: u32,
    light: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Material {
    colour: Vec3,
    roughness: f32,
    glow: Vec3,
    metal: f32,
    colours: PaintAt,
    roughs: PaintAt,
    glows: PaintAt,
    normals: PaintAt,
    normal_scale: f32,
}

/// The dots of all pictures. One picture may stand there twice: as colours and as plain numbers its smaller versions differ.
#[derive(Default)]
struct Texels {
    all: Vec<u32>,
    /// Mesh, picture and `light` with the place they have.
    known: Vec<((usize, u32, u32), PaintAt)>,
}

impl Texels {
    fn paint(&mut self, number: usize, mesh: &Mesh, paint: Option<Paint>, light: u32) -> PaintAt {
        let Some(paint) = paint else {
            return PaintAt::zeroed();
        };
        let key = (number, paint.picture, light);
        let beyond = paint.beyond.map(|how| match how {
            Beyond::Repeat => 0,
            Beyond::Mirror => 1,
            Beyond::Hold => 2,
        });
        let beyond = beyond[0] | beyond[1] << 2;
        if let Some((_, at)) = self.known.iter().find(|(known, _)| *known == key) {
            return PaintAt { beyond, ..*at };
        }
        let picture = &mesh.pictures[paint.picture as usize];
        let dots = picture.pixels.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], 0]));
        let Dots { size, levels, texels } = smaller(picture.size, dots.collect(), light != 0);
        let at = PaintAt {
            first: self.all.len() as u32,
            levels,
            size,
            beyond,
            light,
        };
        self.all.extend(texels);
        self.known.push((key, at));
        at
    }

    fn paint_rgba(&mut self, number: usize, mesh: &Mesh, paint: Option<Paint>) -> PaintAt {
        let Some(paint) = paint else {
            return PaintAt::zeroed();
        };
        let key = (number, paint.picture, 2);
        let beyond = paint.beyond.map(|how| match how {
            Beyond::Repeat => 0,
            Beyond::Mirror => 1,
            Beyond::Hold => 2,
        });
        let beyond = beyond[0] | beyond[1] << 2;
        if let Some((_, at)) = self.known.iter().find(|(known, _)| *known == key) {
            return PaintAt { beyond, ..*at };
        }
        let picture = &mesh.pictures[paint.picture as usize];
        let dots = picture
            .pixels
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        let Dots { size, levels, texels } = smaller_rgba(picture.size, dots.collect());
        let at = PaintAt {
            first: self.all.len() as u32,
            levels,
            size,
            beyond,
            light: 1,
        };
        self.all.extend(texels);
        self.known.push((key, at));
        at
    }
}

/// The buffers by the names the shaders have for them. `meshes`: in the order of their entries on the card
/// (multiple skinned actors sharing one mesh deduplicate UVs, materials, parts and textures).
/// `asked`: a function of the film may ask for uv where the file has no picture.
pub fn skins(gpu: &Device, meshes: &[&Mesh], asked: bool) -> Result<Vec<(&'static str, Buffer)>, Error> {
    let has_overpaint = meshes
        .iter()
        .any(|m| m.materials.iter().any(|mat| mat.paint_picture.is_some()));
    let (mut all, mut parts, mut materials) = (Vec::new(), Vec::new(), Vec::new());
    let mut overpaints: Vec<PaintAt> = Vec::new();
    let (mut uv, mut texels, mut first_triangle) = (Vec::new(), Texels::default(), 0);
    let mut seen: Vec<(*const Mesh, Skin)> = Vec::new();
    for (number, mesh) in meshes.iter().enumerate() {
        if let Some(&(_, cached)) = seen.iter().find(|(ptr, _)| std::ptr::eq(*ptr, *mesh)) {
            all.push(cached);
            continue;
        }
        let first_material = materials.len() as u32;
        for own in &mesh.materials {
            let [red, green, blue, _] = own.colour;
            materials.push(Material {
                colour: [red, green, blue],
                roughness: own.rough,
                glow: own.glow,
                metal: own.metal,
                colours: texels.paint(number, mesh, own.colour_picture, 1),
                roughs: texels.paint(number, mesh, own.rough_picture, 0),
                glows: texels.paint(number, mesh, own.glow_picture, 1),
                normals: texels.paint(number, mesh, own.normal_picture.map(|(paint, _)| paint), 0),
                normal_scale: own.normal_picture.map_or(1.0, |(_, scale)| scale),
            });
            if has_overpaint {
                overpaints.push(texels.paint_rgba(number, mesh, own.paint_picture));
            }
        }
        let has_uv = || mesh.corners.iter().any(|corner| corner.uv != [0.0; 2]);
        let painted = !mesh.pictures.is_empty() || asked && has_uv();
        let skin = Skin {
            first_triangle,
            first_uv: if painted { uv.len() as u32 } else { NO_UV },
            first_part: parts.len() as u32,
            parts: mesh.parts.len() as u32,
        };
        seen.push((std::ptr::from_ref(*mesh), skin));
        all.push(skin);
        parts.extend(mesh.parts.iter().map(|part| Part {
            first: part.first,
            material: first_material + part.material,
        }));
        if painted {
            uv.extend(mesh.corners.iter().map(|corner| corner.uv));
        }
        first_triangle += mesh.triangles.len() as u32;
    }
    // a buffer cannot be empty
    uv.resize(uv.len().max(1), [0.0; 2]);
    texels.all.resize(texels.all.len().max(1), 0);
    let mut bufs = vec![
        ("mesh_skins", gpu.upload("skins of meshes", &all).map_err(of_card)?),
        ("mesh_parts", gpu.upload("parts of meshes", &parts).map_err(of_card)?),
        ("mesh_materials", gpu.upload("materials of meshes", &materials).map_err(of_card)?),
        ("mesh_uv", gpu.upload("uv of meshes", &uv).map_err(of_card)?),
        ("mesh_texels", gpu.upload("pictures of meshes", &texels.all).map_err(of_card)?),
    ];
    if has_overpaint {
        bufs.push((
            "mesh_overpaints",
            gpu.upload("overpaint of meshes", &overpaints).map_err(of_card)?,
        ));
    }
    Ok(bufs)
}
