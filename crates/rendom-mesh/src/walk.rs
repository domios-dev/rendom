//! Through the nodes of a file, to one list of triangles.

use crate::file::{Bytes, Whole, broken};
use crate::picture::picture;
use crate::{Beyond, Corner, Material, Mesh, Moment, Paint, Part, refused};
use gltf::accessor::{DataType as Kind, Dimensions as Many};
use gltf::mesh::Mode;
use rendom_core::{Error, Tick};
use rendom_core::math::{Vec3, cross, dot, sub};
use std::collections::BTreeMap;

/// Column by column, as the file writes it.
type Matrix = [[f64; 4]; 4];

const ONE: Matrix = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

fn after(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|column| std::array::from_fn(|row| (0..4).map(|i| a[i][row] * b[column][i]).sum()))
}

fn place(m: &Matrix, p: Vec3) -> [f64; 3] {
    std::array::from_fn(|row| (0..3).map(|i| m[i][row] * f64::from(p[i])).sum::<f64>() + m[3][row])
}

/// What turns normals: the matrix of the cofactors. It is right for uneven sizes, too, and needs no division; for a
/// mirrored one its sign is turned back, so a normal goes on pointing out.
fn cofactors(m: &Matrix) -> [[f64; 3]; 3] {
    let c = |i: usize| [m[i][0], m[i][1], m[i][2]];
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let all = [cross(c(1), c(2)), cross(c(2), c(0)), cross(c(0), c(1))];
    let volume: f64 = (0..3).map(|i| m[0][i] * all[0][i]).sum();
    all.map(|column| column.map(|x| if volume < 0.0 { -x } else { x }))
}

/// From the axes of the file (Y up, front +Z) to ours (Z up, front -Y).
fn ours(p: [f64; 3]) -> Vec3 {
    [p[0] as f32, -p[2] as f32, p[1] as f32]
}

/// Of length 1, or `None`.
fn unit(v: Vec3) -> Option<Vec3> {
    let long = dot(v, v).sqrt();
    (long > 1e-20 && long.is_finite()).then(|| v.map(|x| x / long))
}

struct Walk<'a> {
    bytes: &'a Bytes,
    whole: &'a Whole,
    /// The matrix of each node, once it is known.
    world: BTreeMap<usize, Matrix>,
    corners: Vec<Corner>,
    /// Optional `_RENDOM_PATTERN` per corner, kept in sync with `corners` only when present in the file.
    patterns: Vec<Vec3>,
    /// By part: node and material, then the triangles, and the moment they belong to.
    parts: Vec<(String, u32, Vec<[u32; 3]>, usize)>,
    /// Nodes with a mesh so far. Of a form that changes each is a moment.
    forms: usize,
    materials: Vec<Material>,
    /// Number of the file, `None` its nameless default, to ours.
    known: BTreeMap<Option<usize>, u32>,
    /// Pictures of the file that are used, in our order.
    pictures: Vec<usize>,
    ignored: BTreeMap<&'static str, u32>,
    flat: u32,
}

pub(crate) fn mesh(bytes: &Bytes, whole: &Whole) -> Result<Mesh, Error> {
    let document = &whole.gltf.document;
    let mut walk = Walk {
        bytes,
        whole,
        world: BTreeMap::new(),
        corners: Vec::new(),
        patterns: Vec::new(),
        parts: Vec::new(),
        forms: 0,
        materials: Vec::new(),
        known: BTreeMap::new(),
        pictures: Vec::new(),
        ignored: BTreeMap::new(),
        flat: 0,
    };
    let scene = document.default_scene().or_else(|| document.scenes().next());
    let roots: Vec<gltf::Node> = match &scene {
        Some(scene) => scene.nodes().collect(),
        // a library without a scene: all that nobody else holds
        None => {
            let held: Vec<usize> = document.nodes().flat_map(|node| node.children().map(|child| child.index()).collect::<Vec<_>>()).collect();
            document.nodes().filter(|node| !held.contains(&node.index())).collect()
        }
    };
    // first where everything is, because a skeleton may stand behind what hangs on it
    let mut order = Vec::new();
    let mut open: Vec<(gltf::Node, Matrix)> = roots.into_iter().rev().map(|node| (node, ONE)).collect();
    while let Some((node, above)) = open.pop() {
        let own = node.transform().matrix().map(|column| column.map(f64::from));
        let world = after(&above, &own);
        if walk.world.insert(node.index(), world).is_some() {
            return Err(broken(&bytes.name, "a node hangs in two places"));
        }
        let children: Vec<gltf::Node> = node.children().collect();
        open.extend(children.into_iter().rev().map(|child| (child, world)));
        order.push(node);
    }
    for node in &order {
        if node.camera().is_some() {
            *walk.ignored.entry("cameras").or_default() += 1;
        }
        if let Some(mesh) = node.mesh() {
            walk.node(node, &mesh)?;
        }
    }
    walk.finish(document)
}

impl Walk<'_> {
    fn node(&mut self, node: &gltf::Node, mesh: &gltf::Mesh) -> Result<(), Error> {
        let name = node.name().or(mesh.name()).map_or_else(|| format!("part_{}", node.index()), str::to_owned);
        let bones = node.skin().map(|skin| self.bones(&skin)).transpose()?;
        // what hangs on a skeleton stands where its bones are, whatever the node says
        let world = if bones.is_some() { ONE } else { self.world[&node.index()] };
        for primitive in mesh.primitives() {
            self.primitive(&name, &world, bones.as_deref(), &primitive)?;
        }
        self.forms += 1;
        Ok(())
    }

    /// For each bone the way from the mesh at rest to where the file leaves it.
    fn bones(&mut self, skin: &gltf::Skin) -> Result<Vec<Matrix>, Error> {
        *self.ignored.entry("skeletons (it stands as the file leaves it)").or_default() += 1;
        let buffers = &self.whole.buffers;
        let reader = skin.reader(|buffer| buffers.get(buffer.index()).map(Vec::as_slice));
        if skin.inverse_bind_matrices().is_some_and(|all| !written(&all, &[Many::Mat4], &[Kind::F32])) {
            return Err(broken(&self.bytes.name, "its skeleton has no matrices"));
        }
        let mut back = reader.read_inverse_bind_matrices();
        let bones = skin.joints().map(|joint| {
            let world = self.world.get(&joint.index());
            let world = world.ok_or_else(|| broken(&self.bytes.name, "a bone of its skeleton is in no scene"))?;
            let back = back.as_mut().and_then(Iterator::next);
            Ok(back.map_or(*world, |back| after(world, &back.map(|column| column.map(f64::from)))))
        });
        bones.collect()
    }

    fn primitive(&mut self, node: &str, world: &Matrix, bones: Option<&[Matrix]>, primitive: &gltf::Primitive) -> Result<(), Error> {
        let file = &self.bytes.name;
        let strip = match primitive.mode() {
            Mode::Triangles => false,
            Mode::TriangleStrip | Mode::TriangleFan => true,
            _ => {
                *self.ignored.entry("parts of points or lines").or_default() += 1;
                return Ok(());
            }
        };
        if primitive.morph_targets().next().is_some() {
            *self.ignored.entry("parts with shape keys (they stand at rest)").or_default() += 1;
        }
        for (semantic, accessor) in primitive.attributes() {
            use gltf::Semantic as S;
            let small = [Kind::U8, Kind::U16, Kind::F32];
            let fits = match semantic {
                S::Positions | S::Normals => written(&accessor, &[Many::Vec3], &[Kind::F32]),
                S::TexCoords(_) => written(&accessor, &[Many::Vec2], &small),
                S::Colors(_) => written(&accessor, &[Many::Vec3, Many::Vec4], &small),
                S::Joints(_) => written(&accessor, &[Many::Vec4], &small[..2]),
                S::Weights(_) => written(&accessor, &[Many::Vec4], &small),
                S::Tangents => true,
                S::Extras(ref name) if name == "RENDOM_PATTERN" || name == "_RENDOM_PATTERN" => {
                    written(&accessor, &[Many::Vec3], &[Kind::F32])
                }
                S::Extras(_) => true,
            };
            if !fits {
                return Err(broken(file, format_args!("{semantic:?} of \"{node}\" are written in a way glTF does not know")));
            }
        }
        if primitive.indices().is_some_and(|list| !written(&list, &[Many::Scalar], &[Kind::U8, Kind::U16, Kind::U32])) {
            return Err(broken(file, format_args!("the list of corners of \"{node}\" is no list of numbers")));
        }
        let whole = self.whole;
        let reader = primitive.reader(|buffer| whole.buffers.get(buffer.index()).map(Vec::as_slice));
        let Some(places) = reader.read_positions() else {
            return Err(broken(file, format_args!("\"{node}\" has triangles without places")));
        };
        let places: Vec<Vec3> = places.collect();
        let count = places.len();
        let material = self.material(&primitive.material())?;
        // which uv its pictures ask for; all of a material use the same one
        let set = self.uv_set(&primitive.material());
        let same = |what: &str, own: usize| match own == count {
            true => Ok(()),
            false => Err(broken(file, format_args!("\"{node}\" has {count} places and {own} {what}"))),
        };
        let normals: Option<Vec<Vec3>> = reader.read_normals().map(Iterator::collect);
        normals.as_ref().map_or(Ok(()), |all| same("normals", all.len()))?;
        let uv: Option<Vec<[f32; 2]>> = reader.read_tex_coords(set.0).map(|all| all.into_f32().collect());
        uv.as_ref().map_or(Ok(()), |all| same("uv", all.len()))?;
        let colours: Option<Vec<[f32; 4]>> = reader.read_colors(0).map(|all| all.into_rgba_f32().collect());
        colours.as_ref().map_or(Ok(()), |all| same("colours", all.len()))?;
        let patterns: Option<Vec<Vec3>> = primitive
            .get(&gltf::Semantic::Extras("RENDOM_PATTERN".into()))
            .or_else(|| primitive.get(&gltf::Semantic::Extras("_RENDOM_PATTERN".into())))
            .and_then(|accessor| gltf::accessor::Iter::<Vec3>::new(accessor, |buffer| whole.buffers.get(buffer.index()).map(Vec::as_slice)))
            .map(Iterator::collect);
        patterns.as_ref().map_or(Ok(()), |all| same("pattern points", all.len()))?;
        let hangs: Option<Vec<([u16; 4], [f32; 4])>> = match (bones, reader.read_joints(0), reader.read_weights(0)) {
            (Some(_), Some(joints), Some(weights)) => Some(joints.into_u16().zip(weights.into_f32()).collect()),
            _ => None,
        };
        hangs.as_ref().map_or(Ok(()), |all| same("weights", all.len()))?;

        let list: Vec<u32> = match reader.read_indices() {
            Some(list) => list.into_u32().collect(),
            None => (0..count as u32).collect(),
        };
        if let Some(wrong) = list.iter().find(|n| **n as usize >= count) {
            return Err(refused(
                "mesh.numbers",
                format!("\"{file}\": \"{node}\" names corner {wrong}, it has {count}"),
                "export it again; the file is damaged",
            ));
        }
        let mut triangles: Vec<[u32; 3]> = match (strip, primitive.mode()) {
            (false, _) => list.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect(),
            (true, Mode::TriangleFan) => list.windows(2).skip(1).map(|t| [list[0], t[0], t[1]]).collect(),
            (true, _) => (list.windows(3).enumerate())
                .map(|(n, t)| if n % 2 == 0 { [t[0], t[1], t[2]] } else { [t[1], t[0], t[2]] })
                .collect(),
        };

        let first = self.corners.len() as u32;
        if patterns.is_some() && self.patterns.is_empty() && !self.corners.is_empty() {
            // earlier primitives had no _RENDOM_PATTERN: fill them with their own place
            self.patterns.extend(self.corners.iter().map(|corner| corner.place));
        }
        let keep_patterns = !self.patterns.is_empty() || patterns.is_some();
        let transform = set.1;
        for (n, own) in places.iter().enumerate() {
            let moved;
            let matrix = match (bones, &hangs) {
                (Some(bones), Some(hangs)) => {
                    moved = between(bones, &hangs[n]).ok_or_else(|| broken(file, format_args!("\"{node}\" hangs on a bone that is not there")))?;
                    &moved
                }
                _ => world,
            };
            let turned = |normal: Vec3| {
                let by = cofactors(matrix);
                unit(ours(std::array::from_fn(|row| (0..3).map(|i| by[i][row] * f64::from(normal[i])).sum())))
            };
            let corner = Corner {
                place: ours(place(matrix, *own)),
                // zero: filled in from the triangles below
                normal: normals.as_ref().and_then(|all| turned(all[n])).unwrap_or_default(),
                uv: uv.as_ref().map_or([0.0; 2], |all| transform.of(all[n])),
                colour: colours.as_ref().map_or([1.0; 4], |all| all[n]),
            };
            let pattern = patterns.as_ref().map(|all| all[n]);
            let numbers = corner.place.iter().chain(&corner.uv).chain(&corner.colour).chain(pattern.iter().flatten());
            if !numbers.copied().all(f32::is_finite) {
                return Err(refused(
                    "mesh.numbers",
                    format!("\"{file}\": corner {n} of \"{node}\" is at {own:?}, which is no place"),
                    "export it again; look for a node whose size is zero or endless",
                ));
            }
            self.corners.push(corner);
            if keep_patterns {
                self.patterns.push(pattern.unwrap_or(corner.place));
            }
        }
        for triangle in &mut triangles {
            *triangle = triangle.map(|n| n + first);
        }
        // a triangle without area shows nothing and has no normal
        let before = triangles.len();
        triangles.retain(|t| {
            let [a, b, c] = t.map(|n| self.corners[n as usize].place);
            unit(cross(sub(b, a), sub(c, a))).is_some()
        });
        self.flat += (before - triangles.len()) as u32;
        self.fill_normals(&mut triangles);

        let moment = if self.whole.ticks.is_empty() { 0 } else { self.forms };
        match self.parts.iter_mut().find(|(own, m, _, at)| own == node && *m == material && *at == moment) {
            Some((_, _, all, _)) => all.extend(triangles),
            None => self.parts.push((node.to_owned(), material, triangles, moment)),
        }
        Ok(())
    }

    /// Corners without a normal get that of their triangle, each triangle its own corners: the file means facets.
    fn fill_normals(&mut self, triangles: &mut [[u32; 3]]) {
        for triangle in triangles {
            if triangle.iter().all(|n| self.corners[*n as usize].normal != [0.0; 3]) {
                continue;
            }
            let own = triangle.map(|n| self.corners[n as usize]);
            let [a, b, c] = own.map(|corner| corner.place);
            let normal = unit(cross(sub(b, a), sub(c, a))).expect("it has an area");
            for (n, mut corner) in triangle.iter_mut().zip(own) {
                if corner.normal == [0.0; 3] {
                    let old = *n as usize;
                    corner.normal = normal;
                    *n = self.corners.len() as u32;
                    self.corners.push(corner);
                    if !self.patterns.is_empty() {
                        self.patterns.push(self.patterns[old]);
                    }
                }
            }
        }
    }

    fn paint(&mut self, info: &gltf::texture::Info) -> Paint {
        use gltf::texture::WrappingMode as W;
        let texture = info.texture();
        let image = texture.source().index();
        let picture = match self.pictures.iter().position(|known| *known == image) {
            Some(known) => known,
            None => {
                self.pictures.push(image);
                self.pictures.len() - 1
            }
        };
        let beyond = [texture.sampler().wrap_s(), texture.sampler().wrap_t()].map(|mode| match mode {
            W::Repeat => Beyond::Repeat,
            W::MirroredRepeat => Beyond::Mirror,
            W::ClampToEdge => Beyond::Hold,
        });
        Paint { picture: picture as u32, beyond }
    }

    /// The set of uv of a material and how it is moved: that of its colour picture, else of any other.
    fn uv_set(&mut self, material: &gltf::Material) -> (u32, Move) {
        let pbr = material.pbr_metallic_roughness();
        let all = [pbr.base_color_texture(), pbr.metallic_roughness_texture(), material.emissive_texture()];
        let all = all.into_iter().flatten().map(|info| {
            let own = info.texture_transform().map(|t| Move { offset: t.offset(), turn: t.rotation(), scale: t.scale(), set: t.tex_coord() });
            let own = own.unwrap_or_default();
            (own.set.unwrap_or(info.tex_coord()), Move { set: None, ..own })
        });
        let all: Vec<(u32, Move)> = all.collect();
        let first = all.first().copied().unwrap_or_default();
        if all.iter().any(|one| *one != first) {
            *self.ignored.entry("second uv of materials (all pictures take the uv of the colour)").or_default() += 1;
        }
        first
    }

    fn material(&mut self, material: &gltf::Material) -> Result<u32, Error> {
        if let Some(known) = self.known.get(&material.index()) {
            return Ok(*known);
        }
        let pbr = material.pbr_metallic_roughness();
        let strength = material.emissive_strength().unwrap_or(1.0);
        let cut = match material.alpha_mode() {
            gltf::material::AlphaMode::Opaque => None,
            gltf::material::AlphaMode::Mask => Some(material.alpha_cutoff().unwrap_or(0.5)),
            gltf::material::AlphaMode::Blend => {
                *self.ignored.entry("half clear materials (cut at one half: there or not)").or_default() += 1;
                Some(0.5)
            }
        };
        for (there, what) in [
            (material.normal_texture().is_some(), "pictures of normals"),
            (material.occlusion_texture().is_some(), "pictures of soft shade (the engine casts its own)"),
        ] {
            if there {
                *self.ignored.entry(what).or_default() += 1;
            }
        }
        let own = Material {
            name: material.name().map_or_else(|| material.index().map_or("plain".into(), |n| format!("material_{n}")), str::to_owned),
            colour: pbr.base_color_factor(),
            rough: pbr.roughness_factor(),
            metal: pbr.metallic_factor(),
            glow: material.emissive_factor().map(|x| x * strength),
            colour_picture: pbr.base_color_texture().map(|info| self.paint(&info)),
            rough_picture: pbr.metallic_roughness_texture().map(|info| self.paint(&info)),
            glow_picture: material.emissive_texture().map(|info| self.paint(&info)),
            cut,
        };
        let numbers = own.colour.iter().chain(&own.glow).chain([&own.rough, &own.metal]);
        if !numbers.copied().all(f32::is_finite) {
            return Err(broken(&self.bytes.name, format_args!("material \"{}\" has a colour that is no number", own.name)));
        }
        self.materials.push(own);
        let number = self.materials.len() as u32 - 1;
        self.known.insert(material.index(), number);
        Ok(number)
    }

    fn finish(self, document: &gltf::Document) -> Result<Mesh, Error> {
        let name = &self.bytes.name;
        let (mut triangles, mut parts) = (Vec::new(), Vec::new());
        let mut moments: Vec<Moment> = Vec::new();
        let ticks = &self.whole.ticks;
        if !ticks.is_empty() && ticks.len() != self.forms {
            return Err(broken(name, format_args!("{} ticks for {} meshes; each tick has one", ticks.len(), self.forms)));
        }
        for (node, material, own, moment) in self.parts.into_iter().filter(|(_, _, own, _)| !own.is_empty()) {
            if let Some(tick) = ticks.get(moment) {
                let (tick, count) = (Tick(*tick), own.len() as u32);
                match moments.last_mut().filter(|last| last.tick == tick) {
                    Some(last) => last.count += count,
                    None => moments.push(Moment { tick, first: triangles.len() as u32, count }),
                }
            }
            parts.push(Part { node, material, first: triangles.len() as u32, count: own.len() as u32, cut: false });
            triangles.extend(own);
        }
        if triangles.is_empty() {
            return Err(refused("mesh.file", format!("\"{name}\" holds no triangles"), "export the thing itself, as a mesh; `rendom scene mesh show` lists what is in a file"));
        }
        // only corners that a triangle uses, in the order of use
        let mut place = vec![u32::MAX; self.corners.len()];
        let mut corners = Vec::new();
        let mut patterns = Vec::new();
        let has_patterns = !self.patterns.is_empty();
        for n in triangles.iter_mut().flatten() {
            let new = &mut place[*n as usize];
            if *new == u32::MAX {
                *new = corners.len() as u32;
                corners.push(self.corners[*n as usize]);
                if has_patterns {
                    patterns.push(self.patterns[*n as usize]);
                }
            }
            *n = *new;
        }
        let of = |i: usize, pick: fn(f32, f32) -> f32| corners.iter().map(|c| c.place[i]).reduce(pick).unwrap_or_default();
        let mut bounds: [Vec3; 2] = [std::array::from_fn(|i| of(i, f32::min)), std::array::from_fn(|i| of(i, f32::max))];
        if moments.len() != ticks.len() {
            return Err(broken(name, "one of its moments has no triangles"));
        }
        if let Some([low, high]) = self.whole.around {
            bounds = [std::array::from_fn(|i| bounds[0][i].min(low[i])), std::array::from_fn(|i| bounds[1][i].max(high[i]))];
        }
        let images: Vec<gltf::image::Image> = document.images().collect();
        let pictures = self.pictures.iter().map(|n| picture(self.bytes, self.whole, &images[*n]));
        let pictures = pictures.collect::<Result<_, _>>()?;
        let mut ignored: Vec<String> = self.ignored.iter().map(|(what, count)| format!("{count} {what}")).collect();
        let clips = document.animations().count();
        if clips > 0 {
            ignored.push(format!("{clips} animations"));
        }
        if self.flat > 0 {
            ignored.push(format!("{} triangles without area", self.flat));
        }
        let mut mesh = Mesh { corners, triangles, parts, materials: self.materials, pictures, bounds, moments, patterns, ignored };
        match crate::cut::sort(&mut mesh) {
            true => Ok(mesh),
            false => Err(refused("mesh.file", format!("\"{name}\" is all clear: its pictures cut out every triangle"), "export its materials as opaque, or with a picture whose alpha is not empty")),
        }
    }
}

/// Are the numbers of this list written as one of these? The library takes it for granted.
fn written(accessor: &gltf::Accessor, many: &[Many], kinds: &[Kind]) -> bool {
    let step = accessor.view().and_then(|view| view.stride()).unwrap_or(accessor.size());
    many.contains(&accessor.dimensions()) && kinds.contains(&accessor.data_type()) && step >= accessor.size()
}

/// The mean of the bones that a corner hangs on.
fn between(bones: &[Matrix], (joints, weights): &([u16; 4], [f32; 4])) -> Option<Matrix> {
    let sum: f64 = weights.iter().map(|w| f64::from(*w)).sum();
    let mut out = [[0.0; 4]; 4];
    for (joint, weight) in joints.iter().zip(weights).filter(|(_, weight)| **weight != 0.0) {
        let bone = bones.get(usize::from(*joint))?;
        for (column, row) in (0..4).flat_map(|c| (0..4).map(move |r| (c, r))) {
            out[column][row] += bone[column][row] * f64::from(*weight) / sum;
        }
    }
    (sum > 0.0).then_some(out)
}

/// How a material moves the uv of its pictures.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Move {
    offset: [f32; 2],
    turn: f32,
    scale: [f32; 2],
    set: Option<u32>,
}

impl Default for Move {
    fn default() -> Self {
        Self { offset: [0.0; 2], turn: 0.0, scale: [1.0; 2], set: None }
    }
}

impl Move {
    fn of(&self, uv: [f32; 2]) -> [f32; 2] {
        let (sin, cos) = self.turn.sin_cos();
        let [u, v] = [uv[0] * self.scale[0], uv[1] * self.scale[1]];
        [cos * u + sin * v + self.offset[0], cos * v - sin * u + self.offset[1]]
    }
}
