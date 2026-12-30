//! Through the nodes of a file, to one list of triangles.

use crate::file::{Bytes, Whole, broken};
use crate::foliage::{
    Foliage, FoliageSpecies, FoliageVoxel, ImpostorLod, MiddleLod, NO_BRANCH, PlantKind, VoxelLod,
    WindBranch, WindCorner, WindRole,
};
use crate::picture::picture;
use crate::skin::{
    BoneMatrix, BoneNode, Channel, Clip, Interpolation, Joint, Skeleton, SkinMode, SkinWeight, Track,
    mat_to_engine, mat4d_to_bone, quat_raw_to_engine, quat_to_engine, scale_to_engine, vec_to_engine,
};
use crate::{Beyond, Corner, Material, Mesh, Moment, Paint, Part, refused};
use gltf::accessor::{DataType as Kind, Dimensions as Many};
use gltf::animation::util::ReadOutputs;
use gltf::mesh::Mode;
use rendom_core::{Error, Tick};
use rendom_core::math::{Vec3, cross, dot, sub};
use std::collections::{BTreeMap, BTreeSet};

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
    whole: &'a Whole<'a>,
    /// The matrix of each node, once it is known.
    world: BTreeMap<usize, Matrix>,
    /// Parent glTF node index of each visited node.
    parent: BTreeMap<usize, Option<usize>>,
    corners: Vec<Corner>,
    /// Optional `_RENDOM_PATTERN` per corner, kept in sync with `corners` only when present in the file.
    patterns: Vec<Vec3>,
    /// Optional `_RENDOM_WIND*` per corner, kept in sync with `corners` only when present in the file.
    wind_corners: Vec<WindCorner>,
    /// Bind-pose places/normals and weights, kept in sync with `corners` once a skin is seen.
    rest_places: Vec<Vec3>,
    rest_normals: Vec<Vec3>,
    weights: Vec<SkinWeight>,
    /// Skin index -> (joint offset in `skin_joints`, default-pose matrices for rest evaluation).
    skins: BTreeMap<usize, (u16, Vec<Matrix>)>,
    /// `(name, gltf_node_index, inverse_bind_engine)` for every joint across all skins.
    skin_joints: Vec<(String, usize, BoneMatrix)>,
    /// Skinning mode declared in `skins[*].extras.rendom.skin` (`Linear` when absent).
    skin_mode: SkinMode,
    /// By part: node and material, then the triangles, and the moment they belong to.
    parts: Vec<(String, u32, Vec<[u32; 3]>, usize)>,
    /// Nodes with a mesh so far. Of a form that changes each is a moment.
    forms: usize,
    /// Exact engine-space bounds contributed by skipped pure-translation moment nodes via accessor min/max.
    skipped_bounds: Option<[Vec3; 2]>,
    materials: Vec<Material>,
    /// Number of the file, `None` its nameless default, to ours.
    known: BTreeMap<Option<usize>, u32>,
    /// Pictures of the file that are used, in our order.
    pictures: Vec<usize>,
    ignored: BTreeMap<&'static str, u32>,
    flat: u32,
}

/// True when `m` is a pure translation (identity upper-left 3x3), so axis-aligned accessor `min`/`max`
/// transforms without overestimation into engine coordinates.
fn is_pure_translation(m: &Matrix) -> bool {
    m[0] == [1.0, 0.0, 0.0, 0.0]
        && m[1] == [0.0, 1.0, 0.0, 0.0]
        && m[2] == [0.0, 0.0, 1.0, 0.0]
        && m[3][3] == 1.0
}

/// Exact engine-space `[min, max]` of a mesh node from JSON `POSITION` accessor `min`/`max`,
/// when the node has no skin, has a pure-translation world matrix, and every triangle primitive carries `min`/`max`.
fn node_json_bounds(node: &gltf::Node, mesh: &gltf::Mesh, world: &Matrix) -> Option<[Vec3; 2]> {
    if node.skin().is_some() || !is_pure_translation(world) {
        return None;
    }
    let mut bounds: Option<[Vec3; 2]> = None;
    for primitive in mesh.primitives() {
        if !matches!(primitive.mode(), Mode::Triangles | Mode::TriangleStrip | Mode::TriangleFan) {
            continue;
        }
        let pos = primitive.get(&gltf::Semantic::Positions)?;
        let min_val = pos.min()?;
        let max_val = pos.max()?;
        let min_arr = min_val.as_array()?;
        let max_arr = max_val.as_array()?;
        if min_arr.len() != 3 || max_arr.len() != 3 {
            return None;
        }
        let lo = [min_arr[0].as_f64()?, min_arr[1].as_f64()?, min_arr[2].as_f64()?];
        let hi = [max_arr[0].as_f64()?, max_arr[1].as_f64()?, max_arr[2].as_f64()?];
        if !lo.iter().chain(&hi).all(|x| x.is_finite()) {
            return None;
        }
        // Under pure translation t and ours([x, y, z]) = [x, -z, y]:
        // x' = x + tx, y' = -(z + tz), z' = y + ty.
        let t = [world[3][0], world[3][1], world[3][2]];
        let eng_lo: Vec3 = [(lo[0] + t[0]) as f32, -(hi[2] + t[2]) as f32, (lo[1] + t[1]) as f32];
        let eng_hi: Vec3 = [(hi[0] + t[0]) as f32, -(lo[2] + t[2]) as f32, (hi[1] + t[1]) as f32];
        bounds = Some(match bounds {
            None => [eng_lo, eng_hi],
            Some([cur_lo, cur_hi]) => [
                std::array::from_fn(|i| cur_lo[i].min(eng_lo[i])),
                std::array::from_fn(|i| cur_hi[i].max(eng_hi[i])),
            ],
        });
    }
    bounds
}

pub(crate) fn mesh(bytes: &Bytes, whole: &Whole<'_>, selected: Option<&BTreeSet<usize>>) -> Result<Mesh, Error> {
    let document = &whole.gltf.document;
    let mut walk = Walk {
        bytes,
        whole,
        world: BTreeMap::new(),
        parent: BTreeMap::new(),
        corners: Vec::new(),
        patterns: Vec::new(),
        wind_corners: Vec::new(),
        rest_places: Vec::new(),
        rest_normals: Vec::new(),
        weights: Vec::new(),
        skins: BTreeMap::new(),
        skin_joints: Vec::new(),
        skin_mode: SkinMode::Linear,
        parts: Vec::new(),
        forms: 0,
        skipped_bounds: None,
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
    let mut open: Vec<(gltf::Node, Matrix, Option<usize>)> = roots.into_iter().rev().map(|node| (node, ONE, None)).collect();
    while let Some((node, above, parent)) = open.pop() {
        let own = node.transform().matrix().map(|column| column.map(f64::from));
        let world = after(&above, &own);
        if walk.world.insert(node.index(), world).is_some() {
            return Err(broken(&bytes.name, "a node hangs in two places"));
        }
        walk.parent.insert(node.index(), parent);
        let children: Vec<gltf::Node> = node.children().collect();
        open.extend(children.into_iter().rev().map(|child| (child, world, Some(node.index()))));
        order.push(node);
    }
    // Only apply selective moment skipping when the file has multiple moments and full-sequence bounds
    // can be preserved exactly (either via `asset.extras.rendom.box` or exact JSON accessor bounds).
    let active_selected = selected.filter(|_| !whole.ticks.is_empty()).and_then(|keep| {
        if whole.around.is_some() {
            return Some(keep);
        }
        let mut form_idx = 0usize;
        for node in &order {
            if let Some(m) = node.mesh() {
                if !keep.contains(&form_idx) && node_json_bounds(node, &m, &walk.world[&node.index()]).is_none() {
                    return None;
                }
                form_idx += 1;
            }
        }
        Some(keep)
    });
    let mut empty_moments = Vec::new();
    for node in &order {
        if node.camera().is_some() {
            *walk.ignored.entry("cameras").or_default() += 1;
        }
        let empty = node.extras().as_ref().is_some_and(|own| {
            serde_json::from_str::<serde_json::Value>(own.get()).is_ok_and(|value| {
                value["rendom_empty_moment"] == true
            })
        });
        if empty {
            if whole.around.is_none() || node.mesh().is_some() || node.children().next().is_some() || node.skin().is_some() {
                return Err(broken(&bytes.name, "an empty mesh moment needs a sequence box, no triangles, no children and no skin"));
            }
            if active_selected.is_none_or(|keep| keep.contains(&walk.forms)) {
                empty_moments.push(walk.forms);
            }
            walk.forms += 1;
        } else if let Some(mesh) = node.mesh() {
            if let Some(keep) = active_selected
                && !keep.contains(&walk.forms)
            {
                if node.skin().is_some() && whole.ticks.len() > 1 {
                    return Err(refused(
                        "mesh.file",
                        format!("\"{}\" carries both a skeleton and {} baked moments", bytes.name, whole.ticks.len()),
                        "use either a skeleton or --frames (one mesh per moment), not both",
                    ));
                }
                if let Some([eng_lo, eng_hi]) = node_json_bounds(node, &mesh, &walk.world[&node.index()]) {
                    walk.skipped_bounds = Some(match walk.skipped_bounds {
                        None => [eng_lo, eng_hi],
                        Some([cur_lo, cur_hi]) => [
                            std::array::from_fn(|i| cur_lo[i].min(eng_lo[i])),
                            std::array::from_fn(|i| cur_hi[i].max(eng_hi[i])),
                        ],
                    });
                }
                walk.forms += 1;
                continue;
            }
            walk.node(node, &mesh)?;
        }
    }
    walk.finish(document, &order, active_selected, &empty_moments)
}

impl Walk<'_> {
    fn node(&mut self, node: &gltf::Node, mesh: &gltf::Mesh) -> Result<(), Error> {
        let name = node.name().or(mesh.name()).map_or_else(|| format!("part_{}", node.index()), str::to_owned);
        let skin_info = node.skin().map(|skin| self.bones(&skin)).transpose()?;
        // what hangs on a skeleton stands where its bones are, whatever the node says
        let world = if skin_info.is_some() { ONE } else { self.world[&node.index()] };
        for primitive in mesh.primitives() {
            self.primitive(&name, &world, skin_info.as_ref().map(|(off, b)| (*off, b.as_slice())), &primitive)?;
        }
        self.forms += 1;
        Ok(())
    }

    /// Registers a skin once, keeping its joints and inverse bind matrices in engine axes,
    /// and returns `(joint_offset, default_pose_matrices)`.
    fn bones(&mut self, skin: &gltf::Skin) -> Result<(u16, Vec<Matrix>), Error> {
        if let Some(existing) = self.skins.get(&skin.index()) {
            return Ok(existing.clone());
        }
        if let Some(extras) = skin.extras()
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(extras.get())
            && let Some(mode_str) = val["rendom"]["skin"].as_str()
            && let Some(mode) = SkinMode::parse(mode_str)
        {
            self.skin_mode = mode;
        }
        let buffers = &self.whole.buffers;
        let reader = skin.reader(|buffer| buffers.get(buffer.index()).map(|b| b.as_ref()));
        if skin.inverse_bind_matrices().is_some_and(|all| !written(&all, &[Many::Mat4], &[Kind::F32])) {
            return Err(broken(&self.bytes.name, "its skeleton has no matrices"));
        }
        let offset = u16::try_from(self.skin_joints.len())
            .map_err(|_| broken(&self.bytes.name, "its skeleton has more than 65,535 bones"))?;
        let mut back = reader.read_inverse_bind_matrices();
        let mut bones = Vec::new();
        let mut joints = Vec::new();
        for (i, joint) in skin.joints().enumerate() {
            let world = self.world.get(&joint.index());
            let world = world.ok_or_else(|| broken(&self.bytes.name, "a bone of its skeleton is in no scene"))?;
            let inv_gltf = back
                .as_mut()
                .and_then(Iterator::next)
                .map_or(ONE, |m| m.map(|col| col.map(f64::from)));
            if !inv_gltf.iter().flatten().all(|x| x.is_finite()) {
                return Err(broken(&self.bytes.name, "a bone inverse bind matrix has non-finite numbers"));
            }
            let inv_engine = mat4d_to_bone(&mat_to_engine(&inv_gltf));
            let joint_name = joint.name().map_or_else(|| format!("joint_{i}"), str::to_owned);
            joints.push((joint_name, joint.index(), inv_engine));
            bones.push(after(world, &inv_gltf));
        }
        if bones.is_empty() {
            return Err(broken(&self.bytes.name, "its skeleton has no bones"));
        }
        if self.skin_joints.len() + joints.len() > usize::from(u16::MAX) {
            return Err(broken(&self.bytes.name, "its skeleton has more than 65,535 bones"));
        }
        self.skin_joints.extend(joints);
        self.skins.insert(skin.index(), (offset, bones.clone()));
        Ok((offset, bones))
    }

    fn primitive(&mut self, node: &str, world: &Matrix, skin: Option<(u16, &[Matrix])>, primitive: &gltf::Primitive) -> Result<(), Error> {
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
                S::Extras(ref name) if name == "RENDOM_WIND" || name == "_RENDOM_WIND" => {
                    written(&accessor, &[Many::Vec4], &[Kind::F32])
                }
                S::Extras(ref name) if name == "RENDOM_WIND_PIVOT" || name == "_RENDOM_WIND_PIVOT" => {
                    written(&accessor, &[Many::Vec3], &[Kind::F32])
                }
                S::Extras(ref name) if name == "RENDOM_WIND_ID" || name == "_RENDOM_WIND_ID" => {
                    written(&accessor, &[Many::Vec4], &[Kind::U8, Kind::U16])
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
        let reader = primitive.reader(|buffer| whole.buffers.get(buffer.index()).map(|b| b.as_ref()));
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
            .and_then(|accessor| gltf::accessor::Iter::<Vec3>::new(accessor, |buffer| whole.buffers.get(buffer.index()).map(|b| b.as_ref())))
            .map(Iterator::collect);
        patterns.as_ref().map_or(Ok(()), |all| same("pattern points", all.len()))?;
        let wind_vec: Option<Vec<[f32; 4]>> = primitive
            .get(&gltf::Semantic::Extras("RENDOM_WIND".into()))
            .or_else(|| primitive.get(&gltf::Semantic::Extras("_RENDOM_WIND".into())))
            .and_then(|accessor| gltf::accessor::Iter::<[f32; 4]>::new(accessor, |buffer| whole.buffers.get(buffer.index()).map(|b| b.as_ref())))
            .map(Iterator::collect);
        wind_vec.as_ref().map_or(Ok(()), |all| same("wind weights", all.len()))?;
        let wind_pivot: Option<Vec<Vec3>> = primitive
            .get(&gltf::Semantic::Extras("RENDOM_WIND_PIVOT".into()))
            .or_else(|| primitive.get(&gltf::Semantic::Extras("_RENDOM_WIND_PIVOT".into())))
            .and_then(|accessor| gltf::accessor::Iter::<Vec3>::new(accessor, |buffer| whole.buffers.get(buffer.index()).map(|b| b.as_ref())))
            .map(Iterator::collect);
        wind_pivot.as_ref().map_or(Ok(()), |all| same("wind pivots", all.len()))?;
        let wind_id: Option<Vec<[u16; 4]>> = primitive
            .get(&gltf::Semantic::Extras("RENDOM_WIND_ID".into()))
            .or_else(|| primitive.get(&gltf::Semantic::Extras("_RENDOM_WIND_ID".into())))
            .and_then(|accessor| {
                let get_buf = |buffer: gltf::Buffer<'_>| whole.buffers.get(buffer.index()).map(|b| b.as_ref());
                match accessor.data_type() {
                    Kind::U16 => gltf::accessor::Iter::<[u16; 4]>::new(accessor, get_buf).map(Iterator::collect),
                    Kind::U8 => gltf::accessor::Iter::<[u8; 4]>::new(accessor, get_buf)
                        .map(|it| it.map(|v| [u16::from(v[0]), u16::from(v[1]), u16::from(v[2]), u16::from(v[3]) * 257]).collect()),
                    _ => None,
                }
            });
        wind_id.as_ref().map_or(Ok(()), |all| same("wind ids", all.len()))?;
        let has_prim_wind = wind_vec.is_some() || wind_pivot.is_some() || wind_id.is_some();
        let bones = skin.map(|(_, b)| b);
        let joint_offset = skin.map_or(0, |(off, _)| off);
        let mut hang_sets: Vec<Vec<([u16; 4], [f32; 4])>> = Vec::new();
        if bones.is_some() {
            for set_idx in 0u32.. {
                match (reader.read_joints(set_idx), reader.read_weights(set_idx)) {
                    (Some(joints), Some(weights)) => {
                        let pairs: Vec<([u16; 4], [f32; 4])> = joints.into_u16().zip(weights.into_f32()).collect();
                        same("weights", pairs.len())?;
                        hang_sets.push(pairs);
                    }
                    _ => break,
                }
            }
        }
        let has_hangs = !hang_sets.is_empty();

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
        if has_prim_wind && self.wind_corners.is_empty() && !self.corners.is_empty() {
            self.wind_corners.resize(self.corners.len(), WindCorner::default());
        }
        let keep_wind = !self.wind_corners.is_empty() || has_prim_wind;
        let is_skinned = bones.is_some() && has_hangs;
        if is_skinned && self.weights.is_empty() && !self.corners.is_empty() {
            // earlier primitives were rigid/unskinned: keep their places and normals untouched by bones
            self.rest_places.extend(self.corners.iter().map(|corner| corner.place));
            self.rest_normals.extend(self.corners.iter().map(|corner| corner.normal));
            self.weights.resize(self.corners.len(), SkinWeight::default());
        }
        let keep_skin = !self.weights.is_empty() || is_skinned;
        let transform = set.1;
        let mut influences: Vec<(u16, f64)> = Vec::new();
        for (n, own) in places.iter().enumerate() {
            let moved;
            let mut corner_is_weighted = false;
            let (matrix, weight) = if let Some(bones) = bones.filter(|_| has_hangs) {
                influences.clear();
                for set in &hang_sets {
                    let (j, w) = set[n];
                    for (&joint, &wk) in j.iter().zip(&w) {
                        if !wk.is_finite() || wk < 0.0 {
                            return Err(refused(
                                "mesh.numbers",
                                format!("\"{file}\": corner {n} of \"{node}\" has invalid bone weight {wk}"),
                                "export it again; bone weights must be finite and non-negative",
                            ));
                        }
                        if wk > 0.0 {
                            if usize::from(joint) >= bones.len() {
                                return Err(broken(file, format_args!("\"{node}\" hangs on a bone that is not there")));
                            }
                            influences.push((joint, f64::from(wk)));
                        }
                    }
                }
                if influences.len() > 4 {
                    influences.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    influences.truncate(4);
                    *self
                        .ignored
                        .entry("corners with more than 4 bone weights (kept the 4 largest)")
                        .or_default() += 1;
                }
                let sum: f64 = influences.iter().map(|(_, w)| *w).sum();
                if sum <= 1e-30 {
                    // Zero-weight (or underflowed subnormal) vertex stays rigidly with the object.
                    (world, SkinWeight::default())
                } else {
                    let mut out_m = [[0.0; 4]; 4];
                    let mut joints = [0u16; 4];
                    let mut weights = [0.0f32; 4];
                    for (slot, &(joint, w)) in influences.iter().enumerate() {
                        let norm = w / sum;
                        let bone = &bones[usize::from(joint)];
                        for c in 0..4 {
                            for r in 0..4 {
                                out_m[c][r] += bone[c][r] * norm;
                            }
                        }
                        joints[slot] = joint.saturating_add(joint_offset);
                        weights[slot] = norm as f32;
                    }
                    moved = out_m;
                    corner_is_weighted = true;
                    (&moved, SkinWeight { joints, weights })
                }
            } else {
                (world, SkinWeight::default())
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
            if keep_wind {
                let wv = wind_vec.as_ref().map_or([0.0, 1.0, 0.0, 0.0], |all| all[n]);
                let wp = wind_pivot.as_ref().map_or([0.0; 3], |all| ours(place(matrix, all[n])));
                let wid = wind_id.as_ref().map_or([NO_BRANCH, 0, 0, 0], |all| all[n]);
                if !wv.iter().chain(&wp).copied().all(f32::is_finite) {
                    return Err(refused(
                        "mesh.numbers",
                        format!("\"{file}\": corner {n} of \"{node}\" has non-finite wind map values"),
                        "export it again with finite _RENDOM_WIND attributes",
                    ));
                }
                self.wind_corners.push(WindCorner {
                    branch_id: wid[0],
                    level: (wid[1] as u8).min(3),
                    role: WindRole::from_u16(wid[2]),
                    branch_along: wv[0].clamp(0.0, 1.0),
                    stiffness: wv[1].clamp(0.0, 1.0),
                    leaf_flutter: wv[2].clamp(0.0, 1.0),
                    phase: wv[3].rem_euclid(1.0),
                    trunk_flex: f32::from(wid[3]) / 65535.0,
                    pivot: wp,
                });
            }
            if keep_skin {
                if corner_is_weighted {
                    let rp = vec_to_engine(*own);
                    let rn = normals.as_ref().and_then(|all| unit(vec_to_engine(all[n]))).unwrap_or_default();
                    if !rp.iter().chain(&rn).chain(&weight.weights).copied().all(f32::is_finite) {
                        return Err(refused(
                            "mesh.numbers",
                            format!("\"{file}\": bind corner {n} of \"{node}\" is not finite"),
                            "export it again",
                        ));
                    }
                    self.rest_places.push(rp);
                    self.rest_normals.push(rn);
                    self.weights.push(weight);
                } else {
                    self.rest_places.push(corner.place);
                    self.rest_normals.push(corner.normal);
                    self.weights.push(SkinWeight::default());
                }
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
            let rest_normal = if !self.rest_places.is_empty() {
                let [ra, rb, rc] = triangle.map(|n| self.rest_places[n as usize]);
                unit(cross(sub(rb, ra), sub(rc, ra))).unwrap_or(normal)
            } else {
                normal
            };
            for (n, mut corner) in triangle.iter_mut().zip(own) {
                if corner.normal == [0.0; 3] {
                    let old = *n as usize;
                    corner.normal = normal;
                    *n = self.corners.len() as u32;
                    self.corners.push(corner);
                    if !self.patterns.is_empty() {
                        self.patterns.push(self.patterns[old]);
                    }
                    if !self.wind_corners.is_empty() {
                        self.wind_corners.push(self.wind_corners[old]);
                    }
                    if !self.weights.is_empty() {
                        self.rest_places.push(self.rest_places[old]);
                        self.rest_normals.push(rest_normal);
                        self.weights.push(self.weights[old]);
                    }
                }
            }
        }
    }

    fn paint(&mut self, texture: gltf::Texture) -> Paint {
        use gltf::texture::WrappingMode as W;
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
        let normal = material.normal_texture().map(|one| (one.tex_coord(), Move::default()));
        let ao = material.occlusion_texture().map(|one| (one.tex_coord(), Move::default()));
        let all: Vec<(u32, Move)> = all.chain(normal).chain(ao).collect();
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
        let paint_picture = material
            .index()
            .and_then(|mi| self.whole.material_paints.get(mi).copied().flatten())
            .and_then(|ti| self.whole.gltf.document.textures().nth(ti))
            .map(|tex| self.paint(tex));
        let own = Material {
            name: material.name().map_or_else(|| material.index().map_or("plain".into(), |n| format!("material_{n}")), str::to_owned),
            colour: pbr.base_color_factor(),
            rough: pbr.roughness_factor(),
            metal: pbr.metallic_factor(),
            glow: material.emissive_factor().map(|x| x * strength),
            colour_picture: pbr.base_color_texture().map(|info| self.paint(info.texture())),
            rough_picture: pbr.metallic_roughness_texture().map(|info| self.paint(info.texture())),
            glow_picture: material.emissive_texture().map(|info| self.paint(info.texture())),
            normal_picture: material.normal_texture().map(|info| (self.paint(info.texture()), info.scale())),
            occlusion_picture: material.occlusion_texture().map(|info| (self.paint(info.texture()), info.strength())),
            paint_picture,
            cut,
        };
        let numbers = own.colour.iter().chain(&own.glow).chain([&own.rough, &own.metal]);
        if !numbers.copied().all(f32::is_finite) || own.normal_picture.is_some_and(|(_, scale)| !scale.is_finite()) {
            return Err(broken(&self.bytes.name, format_args!("material \"{}\" has a colour that is no number", own.name)));
        }
        self.materials.push(own);
        let number = self.materials.len() as u32 - 1;
        self.known.insert(material.index(), number);
        Ok(number)
    }

    fn finish(self, document: &gltf::Document, order: &[gltf::Node], selected: Option<&BTreeSet<usize>>, empty_moments: &[usize]) -> Result<Mesh, Error> {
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
        if triangles.is_empty() && empty_moments.is_empty() {
            return Err(refused("mesh.file", format!("\"{name}\" holds no triangles"), "export the thing itself, as a mesh; `rendom scene mesh show` lists what is in a file"));
        }
        // only corners that a triangle uses, in the order of use
        let mut place = vec![u32::MAX; self.corners.len()];
        let mut corners = Vec::new();
        let mut patterns = Vec::new();
        let mut wind_corners = Vec::new();
        let mut rest_places = Vec::new();
        let mut rest_normals = Vec::new();
        let mut weights = Vec::new();
        let has_patterns = !self.patterns.is_empty();
        let has_wind = !self.wind_corners.is_empty();
        let has_skin = !self.weights.is_empty();
        for n in triangles.iter_mut().flatten() {
            let new = &mut place[*n as usize];
            if *new == u32::MAX {
                *new = corners.len() as u32;
                corners.push(self.corners[*n as usize]);
                if has_patterns {
                    patterns.push(self.patterns[*n as usize]);
                }
                if has_wind {
                    wind_corners.push(self.wind_corners[*n as usize]);
                }
                if has_skin {
                    rest_places.push(self.rest_places[*n as usize]);
                    rest_normals.push(self.rest_normals[*n as usize]);
                    weights.push(self.weights[*n as usize]);
                }
            }
            *n = *new;
        }
        let of = |i: usize, pick: fn(f32, f32) -> f32| corners.iter().map(|c| c.place[i]).reduce(pick).unwrap_or_default();
        let mut bounds: [Vec3; 2] = if corners.is_empty() {
            self.whole.around.expect("empty moments require the sequence box")
        } else {
            [std::array::from_fn(|i| of(i, f32::min)), std::array::from_fn(|i| of(i, f32::max))]
        };
        if let Some([low, high]) = self.skipped_bounds {
            bounds = [std::array::from_fn(|i| bounds[0][i].min(low[i])), std::array::from_fn(|i| bounds[1][i].max(high[i]))];
        }
        moments.extend(empty_moments.iter().filter_map(|&moment| {
            ticks.get(moment).map(|&tick| Moment { tick: Tick(tick), first: 0, count: 0 })
        }));
        moments.sort_by_key(|moment| moment.tick);
        let expected_moments = selected.map_or(ticks.len(), BTreeSet::len);
        if !ticks.is_empty() && moments.len() != expected_moments {
            return Err(broken(name, "one of its moments has no triangles"));
        }
        if has_skin && ticks.len() > 1 {
            return Err(refused(
                "mesh.file",
                format!("\"{name}\" carries both a skeleton and {} baked moments", ticks.len()),
                "use either a skeleton or --frames (one mesh per moment), not both",
            ));
        }
        if let Some([low, high]) = self.whole.around {
            bounds = [std::array::from_fn(|i| bounds[0][i].min(low[i])), std::array::from_fn(|i| bounds[1][i].max(high[i]))];
        }
        let images: Vec<gltf::image::Image> = document.images().collect();
        let pictures = self.pictures.iter().map(|n| picture(self.bytes, self.whole, &images[*n]));
        let pictures = pictures.collect::<Result<_, _>>()?;
        let mut ignored: Vec<String> = self.ignored.iter().map(|(what, count)| format!("{count} {what}")).collect();
        let skeleton = if has_skin {
            let (skel, skipped_clips) = build_skeleton(
                name,
                self.whole,
                document,
                order,
                &self.parent,
                &self.skin_joints,
                rest_places,
                rest_normals,
                weights,
                self.skin_mode,
            )?;
            if skipped_clips > 0 {
                ignored.push(format!("{skipped_clips} animations"));
            }
            Some(skel)
        } else {
            let clips = document.animations().count();
            if clips > 0 {
                ignored.push(format!("{clips} animations"));
            }
            None
        };
        if self.flat > 0 {
            ignored.push(format!("{} triangles without area", self.flat));
        }
        let foliage = if has_wind || self.whole.foliage_json.is_some() {
            let wc = if has_wind {
                wind_corners
            } else {
                vec![WindCorner::default(); corners.len()]
            };
            Some(parse_foliage(self.whole, document, wc))
        } else {
            None
        };
        let mut mesh = Mesh { corners, triangles, parts, materials: self.materials, pictures, bounds, moments, patterns, skeleton, foliage, ignored };
        match crate::cut::sort(&mut mesh) {
            true => Ok(mesh),
            false => Err(refused("mesh.file", format!("\"{name}\" is all clear: its pictures cut out every triangle"), "export its materials as opaque, or with a picture whose alpha is not empty")),
        }
    }
}

/// Builds the ancestor-closed node tree, joints, and animation clips of a skinned mesh in engine axes.
/// Returns `(skeleton, skipped_animation_count)`.
#[allow(clippy::too_many_arguments)]
fn build_skeleton(
    file: &str,
    whole: &Whole,
    document: &gltf::Document,
    order: &[gltf::Node],
    parents: &BTreeMap<usize, Option<usize>>,
    skin_joints: &[(String, usize, BoneMatrix)],
    rest_places: Vec<Vec3>,
    rest_normals: Vec<Vec3>,
    weights: Vec<SkinWeight>,
    skin_mode: SkinMode,
) -> Result<(Skeleton, usize), Error> {
    let mut needed = BTreeSet::new();
    for (_, node_idx, _) in skin_joints {
        let mut cur = Some(*node_idx);
        while let Some(idx) = cur {
            if !needed.insert(idx) {
                break;
            }
            cur = parents.get(&idx).copied().flatten();
        }
    }
    let mut gltf_to_skel: BTreeMap<usize, u32> = BTreeMap::new();
    let mut nodes = Vec::with_capacity(needed.len());
    for node in order {
        if !needed.contains(&node.index()) {
            continue;
        }
        let skel_idx = nodes.len() as u32;
        gltf_to_skel.insert(node.index(), skel_idx);
        let parent = parents
            .get(&node.index())
            .copied()
            .flatten()
            .and_then(|p| gltf_to_skel.get(&p).copied());
        let (t, r, s) = node.transform().decomposed();
        let matrix = match node.transform() {
            gltf::scene::Transform::Matrix { matrix } => {
                let m = mat_to_engine(&matrix.map(|col| col.map(f64::from)));
                Some(m.map(|col| col.map(|x| x as f32)))
            }
            gltf::scene::Transform::Decomposed { .. } => None,
        };
        let translation = vec_to_engine(t);
        let rotation = quat_to_engine(r);
        let scale = scale_to_engine(s);
        if !translation.iter().chain(&rotation).chain(&scale).copied().all(f32::is_finite) {
            return Err(broken(file, "a skeleton node transform has non-finite numbers"));
        }
        let name = node.name().map_or_else(|| format!("node_{}", node.index()), str::to_owned);
        nodes.push(BoneNode { name, parent, translation, rotation, scale, matrix });
    }
    let joints: Vec<Joint> = skin_joints
        .iter()
        .map(|(jname, gltf_node, inverse_bind)| Joint {
            name: jname.clone(),
            node: gltf_to_skel[gltf_node],
            inverse_bind: *inverse_bind,
        })
        .collect();
    let mut clips = Vec::new();
    let mut skipped = 0;
    for (clip_i, anim) in document.animations().enumerate() {
        let mut channels = Vec::new();
        let mut duration = 0.0f32;
        for chan in anim.channels() {
            let Some(&node) = gltf_to_skel.get(&chan.target().node().index()) else {
                continue;
            };
            let prop = chan.target().property();
            if matches!(prop, gltf::animation::Property::MorphTargetWeights) {
                continue;
            }
            let sampler = chan.sampler();
            let input = sampler.input();
            let output = sampler.output();
            if !written(&input, &[Many::Scalar], &[Kind::F32]) {
                return Err(broken(file, "animation times are not float scalars"));
            }
            let ok_out = match prop {
                gltf::animation::Property::Translation | gltf::animation::Property::Scale => {
                    written(&output, &[Many::Vec3], &[Kind::F32])
                }
                gltf::animation::Property::Rotation => {
                    written(&output, &[Many::Vec4], &[Kind::F32, Kind::I8, Kind::U8, Kind::I16, Kind::U16])
                }
                gltf::animation::Property::MorphTargetWeights => false,
            };
            if !ok_out {
                return Err(broken(file, "animation values have an unsupported type"));
            }
            let interpolation = match sampler.interpolation() {
                gltf::animation::Interpolation::Step => Interpolation::Step,
                gltf::animation::Interpolation::Linear => Interpolation::Linear,
                gltf::animation::Interpolation::CubicSpline => Interpolation::CubicSpline,
            };
            let reader = chan.reader(|buffer| whole.buffers.get(buffer.index()).map(|b| b.as_ref()));
            let Some(times) = reader.read_inputs() else {
                return Err(broken(file, "animation channel is missing keyframe times"));
            };
            let times: Vec<f32> = times.collect();
            if times.is_empty() || !times.iter().all(|t| t.is_finite()) || !times.windows(2).all(|w| w[0] <= w[1]) {
                return Err(broken(file, "animation keyframe times are invalid or unsorted"));
            }
            let expected = match interpolation {
                Interpolation::CubicSpline => times.len() * 3,
                Interpolation::Step | Interpolation::Linear => times.len(),
            };
            let Some(outputs) = reader.read_outputs() else {
                return Err(broken(file, "animation channel is missing keyframe values"));
            };
            let values = match outputs {
                ReadOutputs::Translations(iter) => {
                    let v: Vec<Vec3> = iter.map(vec_to_engine).collect();
                    if v.len() != expected || !v.iter().flatten().copied().all(f32::is_finite) {
                        return Err(broken(file, "animation translation values do not match keyframe count"));
                    }
                    Track::Translation(v)
                }
                ReadOutputs::Rotations(iter) => {
                    let v: Vec<[f32; 4]> = match interpolation {
                        Interpolation::CubicSpline => iter.into_f32().map(quat_raw_to_engine).collect(),
                        Interpolation::Step | Interpolation::Linear => iter.into_f32().map(quat_to_engine).collect(),
                    };
                    if v.len() != expected || !v.iter().flatten().copied().all(f32::is_finite) {
                        return Err(broken(file, "animation rotation values do not match keyframe count"));
                    }
                    Track::Rotation(v)
                }
                ReadOutputs::Scales(iter) => {
                    let v: Vec<Vec3> = iter.map(scale_to_engine).collect();
                    if v.len() != expected || !v.iter().flatten().copied().all(f32::is_finite) {
                        return Err(broken(file, "animation scale values do not match keyframe count"));
                    }
                    Track::Scale(v)
                }
                ReadOutputs::MorphTargetWeights(_) => continue,
            };
            if let Some(&last) = times.last() {
                duration = duration.max(last);
            }
            channels.push(Channel { node, interpolation, times, values });
        }
        if channels.is_empty() {
            skipped += 1;
        } else {
            let clip_name = anim.name().map_or_else(|| format!("clip_{clip_i}"), str::to_owned);
            clips.push(Clip { name: clip_name, duration, channels });
        }
    }
    Ok((Skeleton { nodes, joints, rest_places, rest_normals, weights, clips, skin_mode }, skipped))
}

/// Are the numbers of this list written as one of these? The library takes it for granted.
fn written(accessor: &gltf::Accessor, many: &[Many], kinds: &[Kind]) -> bool {
    let step = accessor.view().and_then(|view| view.stride()).unwrap_or(accessor.size());
    many.contains(&accessor.dimensions()) && kinds.contains(&accessor.data_type()) && step >= accessor.size()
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

/// Parses `asset.extras.rendom.foliage` JSON (branches in glTF axes -> engine Z-up, species,
/// and optional binary LOD bufferViews for middle clusters, prefiltered voxels, and octahedral impostors).
fn parse_foliage(whole: &Whole<'_>, document: &gltf::Document, corners: Vec<WindCorner>) -> Foliage {
    let Some(val) = &whole.foliage_json else {
        return Foliage {
            species: FoliageSpecies::default(),
            branches: Vec::new(),
            corners,
            middle: None,
            voxels: None,
            impostor: None,
        };
    };

    let f32_or = |v: &serde_json::Value, d: f32| v.as_f64().map_or(d, |x| x as f32);
    let vec3_gltf = |v: &serde_json::Value, d: Vec3| -> Vec3 {
        v.as_array()
            .filter(|a| a.len() == 3)
            .and_then(|a| Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32]))
            .map_or(d, vec_to_engine)
    };
    let vec3_eng = |v: &serde_json::Value, d: Vec3| -> Vec3 {
        v.as_array()
            .filter(|a| a.len() == 3)
            .and_then(|a| Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32]))
            .unwrap_or(d)
    };
    let u32_list = |v: &serde_json::Value| -> Vec<u32> {
        v.as_array()
            .into_iter()
            .flatten()
            .filter_map(|x| x.as_u64().map(|n| n as u32))
            .collect()
    };

    let def = FoliageSpecies::default();
    let species = FoliageSpecies {
        kind: val["kind"].as_str().map_or(def.kind, PlantKind::from_str_lossy),
        wood: val["wood"].as_str().map_or(def.wood, str::to_owned),
        stiffness: f32_or(&val["stiffness"], def.stiffness).clamp(0.05, 5.0),
        damping: f32_or(&val["damping"], def.damping).clamp(0.05, 1.0),
        flutter_hz: f32_or(&val["flutter_hz"], def.flutter_hz).clamp(0.5, 25.0),
        tear_speed: f32_or(&val["tear_speed"], def.tear_speed).max(0.0),
        pale_underside: f32_or(&val["pale_underside"], def.pale_underside).clamp(0.0, 1.0),
        wood_materials: u32_list(&val["wood_materials"]),
        foliage_materials: u32_list(&val["foliage_materials"]),
    };

    let mut branches = Vec::new();
    if let Some(arr) = val["branches"].as_array() {
        for b in arr {
            let role = b["role"].as_str().map_or(WindRole::Sways, WindRole::from_str_lossy);
            branches.push(WindBranch {
                parent: b["parent"].as_i64().unwrap_or(-1) as i32,
                level: (b["level"].as_u64().unwrap_or(0) as u8).min(3),
                role,
                pivot: vec3_gltf(&b["pivot"], [0.0; 3]),
                tip: vec3_gltf(&b["tip"], [0.0, 0.0, 1.0]),
                radius: f32_or(&b["radius"], 0.08).max(0.001),
                stiffness: f32_or(&b["stiffness"], 0.5).clamp(0.02, 1.0),
                damping: f32_or(&b["damping"], species.damping).clamp(0.05, 1.0),
                phase: f32_or(&b["phase"], 0.0).rem_euclid(1.0),
                drag: f32_or(&b["drag"], 1.0).max(0.05),
            });
        }
    }

    let view_bytes = |view_idx: Option<u64>| -> Option<&[u8]> {
        let idx = view_idx? as usize;
        let view = document.views().nth(idx)?;
        let buf = whole.buffers.get(view.buffer().index())?;
        let start = view.offset();
        let end = start.checked_add(view.length())?;
        buf.get(start..end)
    };

    let lod = &val["lod"];
    let voxels = if lod["voxels"].is_object() {
        let v = &lod["voxels"];
        let dims = [
            v["dims"][0].as_u64().unwrap_or(0) as u32,
            v["dims"][1].as_u64().unwrap_or(0) as u32,
            v["dims"][2].as_u64().unwrap_or(0) as u32,
        ];
        let coarse_dims = [
            v["coarse_dims"][0].as_u64().unwrap_or(0) as u32,
            v["coarse_dims"][1].as_u64().unwrap_or(0) as u32,
            v["coarse_dims"][2].as_u64().unwrap_or(0) as u32,
        ];
        let bounds = [
            vec3_eng(&v["bounds"][0], [0.0; 3]),
            vec3_eng(&v["bounds"][1], [0.0; 3]),
        ];
        let stride = std::mem::size_of::<FoliageVoxel>();
        let decode_voxels = |bytes: Option<&[u8]>| -> Vec<FoliageVoxel> {
            let Some(b) = bytes else { return Vec::new() };
            b.chunks_exact(stride)
                .map(|c| *bytemuck::from_bytes::<FoliageVoxel>(c))
                .collect()
        };
        let fine = decode_voxels(view_bytes(v["bufferView"].as_u64()));
        let coarse = decode_voxels(view_bytes(v["coarseBufferView"].as_u64()));
        if !fine.is_empty() && dims.iter().all(|&d| d > 0) {
            Some(VoxelLod {
                bounds,
                dims,
                voxels: fine,
                coarse_dims,
                coarse_voxels: coarse,
                area_ratio: f32_or(&v["area_ratio"], 1.0),
            })
        } else {
            None
        }
    } else {
        None
    };

    let impostor = if lod["impostor"].is_object() {
        let im = &lod["impostor"];
        let grid = im["grid"].as_u64().unwrap_or(0) as u32;
        let tile_size = im["tile_size"].as_u64().unwrap_or(0) as u32;
        let albedo_alpha = view_bytes(im["albedoBufferView"].as_u64()).map(|b| b.to_vec());
        let normal_depth = view_bytes(im["normalBufferView"].as_u64()).map(|b| b.to_vec());
        let expected = (grid as usize) * (tile_size as usize) * (grid as usize) * (tile_size as usize) * 4;
        if let (Some(aa), Some(nd)) = (albedo_alpha, normal_depth)
            && expected > 0
            && aa.len() == expected
            && nd.len() == expected
        {
            Some(ImpostorLod {
                grid,
                tile_size,
                center: vec3_eng(&im["center"], [0.0; 3]),
                radius: f32_or(&im["radius"], 1.0).max(1e-3),
                hemisphere: im["hemisphere"].as_bool().unwrap_or(true),
                albedo_alpha: aa,
                normal_depth: nd,
            })
        } else {
            None
        }
    } else {
        None
    };

    let middle = if lod["middle"].is_object() {
        let m = &lod["middle"];
        let corners_raw = view_bytes(m["cornersBufferView"].as_u64());
        let tris_raw = view_bytes(m["trianglesBufferView"].as_u64());
        let wind_raw = view_bytes(m["windBufferView"].as_u64());
        if let (Some(cb), Some(tb)) = (corners_raw, tris_raw) {
            // Packed MiddleLod corners: 12 f32s per corner (place:3, normal:3, uv:2, colour:4) = 48 B.
            let m_corners: Vec<Corner> = cb
                .chunks_exact(48)
                .map(|c| {
                    let f: &[f32] = bytemuck::cast_slice(c);
                    Corner {
                        place: [f[0], f[1], f[2]],
                        normal: [f[3], f[4], f[5]],
                        uv: [f[6], f[7]],
                        colour: [f[8], f[9], f[10], f[11]],
                    }
                })
                .collect();
            let m_tris: Vec<[u32; 3]> = tb
                .chunks_exact(12)
                .map(|c| {
                    let u: &[u32] = bytemuck::cast_slice(c);
                    [u[0], u[1], u[2]]
                })
                .collect();
            // Packed MiddleLod wind: 8 f32s + 4 u16s (40 B) per corner.
            let m_wind: Vec<WindCorner> = match wind_raw {
                Some(wb) => wb
                    .chunks_exact(40)
                    .map(|c| {
                        let f: &[f32] = bytemuck::cast_slice(&c[..32]);
                        let u: &[u16] = bytemuck::cast_slice(&c[32..40]);
                        WindCorner {
                            branch_along: f[0],
                            stiffness: f[1],
                            leaf_flutter: f[2],
                            phase: f[3],
                            trunk_flex: f[4],
                            pivot: [f[5], f[6], f[7]],
                            branch_id: u[0],
                            level: (u[1] as u8).min(3),
                            role: WindRole::from_u16(u[2]),
                        }
                    })
                    .collect(),
                None => vec![WindCorner::default(); m_corners.len()],
            };
            let m_parts: Vec<Part> = m["parts"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|p| Part {
                    node: p["node"].as_str().unwrap_or("mid").to_owned(),
                    material: p["material"].as_u64().unwrap_or(0) as u32,
                    first: p["first"].as_u64().unwrap_or(0) as u32,
                    count: p["count"].as_u64().unwrap_or(0) as u32,
                    cut: p["cut"].as_bool().unwrap_or(false),
                })
                .collect();
            if !m_corners.is_empty() && !m_tris.is_empty() {
                Some(MiddleLod {
                    corners: m_corners,
                    triangles: m_tris,
                    parts: m_parts,
                    wind: m_wind,
                    area_ratio: f32_or(&m["area_ratio"], 1.0),
                })
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    Foliage {
        species,
        branches,
        corners,
        middle,
        voxels,
        impostor,
    }
}
