//! Meshes of triangles on the card, each different one once.

use crate::world::{World, refused};
use bytemuck::{Pod, Zeroable};
use rendom_core::Tick;
use rendom_core::math::Vec3;
use rendom_gpu::{Accel, Buffer, Device, Mesh as Triangles, Result};
use rendom_mesh::{Beyond, Mesh, Picture};

/// The buffers of mesh.slang in rendom-core and of world.slang, in the order of [`Meshes::buffers`]. The passes that place instances read
/// the first two.
pub(crate) const NAMES: [&str; 6] = ["mesh_of", "meshes", "mesh_triangles", "mesh_corners", "mesh_normals", "mesh_colours"];

/// The same fields as in mesh.slang.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshRest {
    shape: u64,
    first_triangle: u32,
    first_corner: u32,
    size: Vec3,
    first_colour: u32,
    solid: u32,
    asks: u32,
}

/// The buffers of what pictures cut out, in the order of [`Cuts::buffers`]. Only trace and shadow read them.
pub(crate) const CUT_NAMES: [&str; 4] = ["cut_meshes", "cut_parts", "cut_uv", "cut_dots"];

/// The buffers of baked `pattern_point`, in the order of [`Patterns::buffers`]. Only trace reads them, and only when present.
pub(crate) const PATTERN_NAMES: [&str; 2] = ["mesh_pattern_first", "mesh_patterns"];

/// This mesh has no baked `pattern_point`.
const NO_PATTERNS: u32 = u32::MAX;

/// Baked `pattern_point` of meshes that carry `_RENDOM_PATTERN`.
struct Patterns {
    buffers: [Buffer; 2],
}

impl Patterns {
    fn new(gpu: &Device, known: &[&Mesh]) -> Result<Option<Self>> {
        if !known.iter().any(|mesh| !mesh.patterns.is_empty()) {
            return Ok(None);
        }
        let mut first: Vec<u32> = Vec::with_capacity(known.len());
        let mut all: Vec<Vec3> = Vec::new();
        for mesh in known {
            if mesh.patterns.is_empty() {
                first.push(NO_PATTERNS);
            } else {
                first.push(all.len() as u32);
                all.extend_from_slice(&mesh.patterns);
            }
        }
        // a buffer cannot be empty
        all.resize(all.len().max(1), [0.0; 3]);
        Ok(Some(Self {
            buffers: [
                gpu.upload("first pattern of each mesh", &first)?,
                gpu.upload("patterns of meshes", &all)?,
            ],
        }))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CutMesh {
    first_triangle: u32,
    first_uv: u32,
    first_part: u32,
    parts: u32,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
struct CutPart {
    first: u32,
    first_dot: u32,
    levels: u32,
    size: [u32; 2],
    beyond: u32,
}

/// What pictures cut out of meshes.
struct Cuts {
    buffers: [Buffer; 4],
}

/// Appends a picture as a shader asks it, and its smaller versions. In the first a half is where the edge runs; all others
/// hold the share of the first that is there.
fn dots_of(all: &mut Vec<u8>, picture: &Picture, share: f32, cut: f32) -> u32 {
    let alpha = || picture.pixels.iter().skip(3).step_by(4).map(|a| f32::from(*a) / 255.0 * share);
    all.extend(alpha().map(|a| (a / cut.max(1e-3) * 127.5).min(255.0).round() as u8));
    let mut dots: Vec<f32> = alpha().map(|a| f32::from(u8::from(a >= cut))).collect();
    let ([mut wide, mut high], mut levels) = (picture.size.map(|side| side as usize), 1);
    while wide > 1 || high > 1 {
        let (w, h) = ((wide / 2).max(1), (high / 2).max(1));
        // an odd side gives its last dots to the last one
        let from = |at: usize, less: usize, more: usize| at * more / less..((at + 1) * more).div_ceil(less).min(more);
        let mean = |x: usize, y: usize| {
            let own = from(y, h, high).flat_map(|v| from(x, w, wide).map(move |u| v * wide + u));
            let (sum, count) = own.fold((0.0, 0.0), |(sum, count), at| (sum + dots[at], count + 1.0));
            sum / count
        };
        let next: Vec<f32> = (0..w * h).map(|at| mean(at % w, at / w)).collect();
        all.extend(next.iter().map(|share| (share * 255.0).round() as u8));
        (dots, wide, high) = (next, w, h);
        levels += 1;
    }
    levels
}

impl Cuts {
    fn new(gpu: &Device, known: &[&Mesh]) -> Result<Option<Self>> {
        if !known.iter().any(|mesh| mesh.parts.iter().any(|part| part.cut)) {
            return Ok(None);
        }
        let (mut meshes, mut parts) = (Vec::new(), Vec::<CutPart>::new());
        let (mut uv, mut dots, mut first_triangle) = (Vec::new(), Vec::<u8>::new(), 0);
        for mesh in known {
            let first_part = parts.len() as u32;
            // each material once, however many parts have it
            let mut done: Vec<(u32, CutPart)> = Vec::new();
            for part in mesh.parts.iter().filter(|part| part.cut) {
                let old = done.iter().find(|(material, _)| *material == part.material).map(|(_, old)| *old);
                let own = old.unwrap_or_else(|| {
                    let material = &mesh.materials[part.material as usize];
                    let paint = material.colour_picture.expect("only a picture cuts through a triangle");
                    let picture = &mesh.pictures[paint.picture as usize];
                    let first_dot = dots.len() as u32;
                    let levels = dots_of(&mut dots, picture, material.colour[3], material.cut.unwrap_or(0.5));
                    let beyond = paint.beyond.map(|how| match how {
                        Beyond::Repeat => 0,
                        Beyond::Mirror => 1,
                        Beyond::Hold => 2,
                    });
                    CutPart { first: 0, first_dot, levels, size: picture.size, beyond: beyond[0] | beyond[1] << 2 }
                });
                done.push((part.material, own));
                parts.push(CutPart { first: part.first, ..own });
            }
            let count = parts.len() as u32 - first_part;
            meshes.push(CutMesh { first_triangle, first_uv: uv.len() as u32, first_part, parts: count });
            if count > 0 {
                uv.extend(mesh.corners.iter().map(|corner| corner.uv));
            }
            first_triangle += mesh.triangles.len() as u32;
        }
        dots.resize(dots.len().next_multiple_of(4), 0);
        Ok(Some(Self {
            buffers: [
                gpu.upload("meshes that are cut", &meshes)?,
                gpu.upload("cut parts", &parts)?,
                gpu.upload("uv of cut meshes", &uv)?,
                gpu.upload("what is cut out", &dots)?,
            ],
        }))
    }
}

pub(crate) struct Meshes {
    pub buffers: [Buffer; 6],
    /// One ray structure for each, and one for each moment of a mesh that changes.
    pub shapes: Vec<Accel>,
    /// What `meshes` holds at the end of the film.
    last: Vec<MeshRest>,
    /// The meshes that change: their number, and from which tick on they are which of these.
    changing: Vec<(usize, Vec<(Tick, MeshRest)>)>,
    cuts: Option<Cuts>,
    patterns: Option<Patterns>,
    /// The number of each mesh of the world: the address where it lies, counted from 0.
    known: Vec<*const Mesh>,
}

/// A direction in two times 16 bits: folded onto an octahedron and that laid flat. No direction is off by more than
/// a hundredth of a degree.
fn fold(n: Vec3) -> u32 {
    let sum = n.iter().map(|x| x.abs()).sum::<f32>().max(1e-20);
    let [x, y, z] = n.map(|a| a / sum);
    let sign = |a: f32| if a >= 0.0 { 1.0 } else { -1.0 };
    let flat = if z >= 0.0 { [x, y] } else { [(1.0 - y.abs()) * sign(x), (1.0 - x.abs()) * sign(y)] };
    let [x, y] = flat.map(|a| (a * 32767.0).round() as i16 as u16);
    u32::from(x) | u32::from(y) << 16
}

/// This mesh has no colours at its corners.
const NO_COLOURS: u32 = u32::MAX;

/// A colour of linear light. Its roots are kept, so that dark ones have steps as fine as the eye.
fn pack([red, green, blue, _]: [f32; 4]) -> u32 {
    let ten = |x: f32| (x.clamp(0.0, 1.0).sqrt() * 1023.0).round() as u32;
    ten(red) | ten(green) << 10 | ten(blue) << 20
}

/// The box of a mesh; one without any thickness gets a little, for nothing can be measured by zero.
fn size(mesh: &Mesh) -> Vec3 {
    let size = mesh.size();
    let least = 1e-3 * size.iter().copied().fold(0.0, f32::max);
    size.map(|x| if x > 0.0 { x } else { least })
}

/// Its corners in the box from -1 to 1.
fn unit(mesh: &Mesh) -> Vec<Vec3> {
    let (middle, size) = (mesh.middle(), size(mesh));
    let into = |place: Vec3| std::array::from_fn(|i| (2.0 * (place[i] - middle[i]) / size[i]).clamp(-1.0, 1.0));
    mesh.corners.iter().map(|corner| into(corner.place)).collect()
}

impl Meshes {
    /// `None`: the world has no meshes. Waits until the card has built them.
    pub fn new(gpu: &Device, world: &World) -> Result<Option<Self>> {
        let of_models = world.models.iter().flat_map(|model| &model.pieces);
        let all = || world.pieces.iter().chain(of_models.clone());
        let mut known: Vec<&Mesh> = Vec::new();
        let mut of: Vec<u32> = Vec::new();
        for pieces in all() {
            let number = pieces.shapes.mesh.map_or(0, |mesh| {
                let place = known.iter().position(|old| std::ptr::eq(*old, mesh));
                place.unwrap_or_else(|| {
                    known.push(mesh);
                    known.len() - 1
                }) as u32
                    + 1
            });
            of.resize(of.len() + pieces.rest.len(), number);
        }
        if known.is_empty() {
            return Ok(None);
        }
        let (corners, triangles) = known.iter().fold((0, 0), |(c, t), mesh| (c + mesh.corners.len(), t + mesh.triangles.len()));
        // the card counts the bytes of a buffer in 32 bits
        if triangles.max(corners) * 12 > u32::MAX as usize {
            return refused(
                "mesh.too_many",
                format!("{} different meshes with {triangles} triangles together", known.len()),
                "Use simpler files, or draw one mesh many times: copies cost no triangles.",
            );
        }
        let mut meshes = Vec::new();
        for (n, mesh) in known.iter().enumerate() {
            let corners = unit(mesh);
            for [first, count, solid] in mesh.forms() {
                // each moment has its own corners, one behind the other
                let own = &mesh.triangles[first as usize..(first + count) as usize];
                let low = own.iter().flatten().copied().min().unwrap_or(0);
                let high = own.iter().flatten().copied().max().unwrap_or(0);
                let own: Vec<[u32; 3]> = own.iter().map(|t| t.map(|n| n - low)).collect();
                let shape = Triangles {
                    corners: gpu.upload("corners of a mesh", &corners[low as usize..=high as usize])?,
                    corner_count: high - low + 1,
                    indices: gpu.upload("triangles of a mesh", &own)?,
                    triangles: solid,
                    asked: count - solid,
                };
                meshes.push((format!("mesh {n}"), shape));
            }
        }
        let shapes = gpu.packed_meshes(meshes)?;
        let (mut first_triangle, mut first_corner) = (0, 0);
        let mut colours: Vec<u32> = Vec::new();
        let (mut last, mut changing) = (Vec::new(), Vec::new());
        let mut built = shapes.iter();
        for (number, mesh) in known.iter().enumerate() {
            let coloured = mesh.corners.iter().any(|corner| corner.colour[..3] != [1.0; 3]);
            let first_colour = if coloured { colours.len() as u32 } else { NO_COLOURS };
            if coloured {
                colours.extend(mesh.corners.iter().map(|corner| pack(corner.colour)));
            }
            let forms: Vec<MeshRest> = mesh
                .forms()
                .into_iter()
                .zip(built.by_ref())
                .map(|([first, count, solid], shape)| MeshRest {
                    shape: shape.address(),
                    first_triangle: first_triangle + first,
                    first_corner,
                    size: size(mesh),
                    first_colour,
                    solid,
                    asks: u32::from(solid < count),
                })
                .collect();
            last.push(*forms.last().expect("each mesh has a form"));
            if forms.len() > 1 {
                changing.push((number, mesh.ticks().into_iter().zip(forms).collect()));
            }
            first_triangle += mesh.triangles.len() as u32;
            first_corner += mesh.corners.len() as u32;
        }
        // a buffer cannot be empty
        colours.resize(colours.len().max(1), 0);
        let corners: Vec<Vec3> = known.iter().flat_map(|mesh| unit(mesh)).collect();
        let normals: Vec<u32> = known.iter().flat_map(|mesh| &mesh.corners).map(|c| fold(c.normal)).collect();
        let triangles: Vec<[u32; 3]> = known.iter().flat_map(|mesh| &mesh.triangles).copied().collect();
        Ok(Some(Self {
            buffers: [
                gpu.upload("mesh of each piece", &of)?,
                gpu.upload("meshes", &last)?,
                gpu.upload("triangles of all meshes", &triangles)?,
                gpu.upload("corners of all meshes", &corners)?,
                gpu.upload("normals of all meshes", &normals)?,
                gpu.upload("colours of all meshes", &colours)?,
            ],
            shapes,
            last,
            changing,
            cuts: Cuts::new(gpu, &known)?,
            patterns: Patterns::new(gpu, &known)?,
            known: known.into_iter().map(std::ptr::from_ref).collect(),
        }))
    }

    /// The buffers of what pictures cut out, if they do.
    pub fn cuts(&self) -> Option<&[Buffer; 4]> {
        self.cuts.as_ref().map(|cuts| &cuts.buffers)
    }

    /// The buffers of baked `pattern_point`, if any mesh carries them.
    pub fn patterns(&self) -> Option<&[Buffer; 2]> {
        self.patterns.as_ref().map(|patterns| &patterns.buffers)
    }

    pub fn number(&self, mesh: &Mesh) -> Option<usize> {
        self.known.iter().position(|old| std::ptr::eq(*old, mesh))
    }

    /// What `meshes` holds at a moment: of each mesh that changes the form it has then. `None`: none of them changes.
    pub fn at(&self, tick: Tick) -> Option<Vec<u8>> {
        if self.changing.is_empty() {
            return None;
        }
        let mut all = self.last.clone();
        for (number, forms) in &self.changing {
            let before = forms.partition_point(|(from, _)| *from <= tick);
            all[*number] = forms[before.saturating_sub(1)].1;
        }
        Some(bytemuck::cast_slice(&all).to_vec())
    }

    /// The structure of one of them, for a model; the instances ask `meshes` for that of the moment.
    pub fn shape(&self, mesh: &Mesh) -> Accel {
        let place = self.number(mesh).expect("it is a mesh of this world");
        let shape = self.shapes.iter().find(|shape| shape.address() == self.last[place].shape);
        shape.expect("each form has a structure").clone()
    }

    /// Memory on the card.
    pub fn bytes(&self) -> u64 {
        let structures: u64 = self.shapes.iter().map(Accel::bytes).sum();
        let cuts = self.cuts.iter().flat_map(|cuts| &cuts.buffers);
        let patterns = self.patterns.iter().flat_map(|patterns| &patterns.buffers);
        structures + self.buffers.iter().chain(cuts).chain(patterns).map(Buffer::size).sum::<u64>()
    }
}

#[test]
fn a_folded_normal_is_nearly_the_same() {
    let unfold = |packed: u32| -> Vec3 {
        let [x, y] = [packed as u16, (packed >> 16) as u16].map(|a| f32::from(a as i16) / 32767.0);
        let z = 1.0 - x.abs() - y.abs();
        let back = (-z).max(0.0);
        let own = |a: f32| if a >= 0.0 { a - back } else { a + back };
        rendom_core::math::normalize([own(x), own(y), z])
    };
    for n in 0..20_000 {
        let (a, b) = (n as f32 * 2.399_963, 1.0 - (n as f32 + 0.5) / 10_000.0);
        let r = (1.0 - b * b).sqrt();
        let normal = [r * a.cos(), r * a.sin(), b];
        let back = unfold(fold(normal));
        let off: f32 = (0..3).map(|i| (back[i] - normal[i]).powi(2)).sum::<f32>().sqrt();
        assert!(off < 1.5e-4, "{normal:?} became {back:?}");
    }
    for axis in 0..3 {
        for side in [-1.0, 1.0] {
            let mut normal = [0.0; 3];
            normal[axis] = side;
            assert_eq!(unfold(fold(normal)), normal);
        }
    }
}
