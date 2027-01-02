//! Answers where rigid solid surfaces are at a film tick.
//!
//! ```
//! # fn main() -> Result<(), rendom_core::Error> {
//! use rendom_core::{FilmTime, FrameRate, Strikes, Tick};
//! use rendom_scene::{Scene, Snapshot};
//! use rendom_solid::{Solid, What};
//! use std::path::Path;
//!
//! let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
//! let scene = Scene::load_file(folder.join("scene.json"))?;
//! let time = FilmTime { rate: FrameRate::new(24, 1)?, end: Tick(96_000), strikes: Strikes::default() };
//! let snapshot = Snapshot::unperformed(scene, time, &folder, 0)?;
//! let solid = Solid::prepare(&snapshot)?;
//! let film = snapshot.film();
//! let state = film.state_at(Tick(0))?;
//! let floor = solid.at(film, &state)?.below([-2.2, -1.7, 2.0], 3.0, What::Ground)?;
//! assert_eq!(floor.unwrap().thing, film.scene.object("slope").unwrap().id());
//! # Ok(()) }
//! ```

mod mesh;
mod route;
pub use route::{Route, RouteBlock, route};
pub use sweep::{Capsule, Hit};
mod sweep;

use mesh::Triangles;
use parry3d::bounding_volume::Aabb;
use parry3d::math::Vector;
use parry3d::partitioning::{Bvh, BvhBuildStrategy};
use parry3d::query::{Ray, RayCast};
use rendom_core::math::{Vec3, rotate, rotate_back, sub};
use rendom_core::{Digest, Error, Failure, Name, ObjectId};
use rendom_mesh::{Bytes, Mesh};
use rendom_scene::{Build, Draft, Film, FrameState, ObjectState, Scene, Seen, Snapshot, WorldBox};
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub enum What<'a> {
    /// Upward-facing surfaces.
    Ground,
    /// Anything in the way, including floors and ceilings.
    Walls,
    /// Any surface of the named object.
    Only(&'a Name),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Touch {
    pub place: Vec3,
    pub up: Vec3,
    pub thing: ObjectId,
    pub look: Option<Name>,
    /// Distance travelled along the query in metres before contact.
    pub distance_m: f32,
    /// Share of the requested travel at contact, before any capsule clearance is applied.
    pub share: f32,
}

/// Whether geometry bounds an interior. Open and alpha-cut surfaces still answer surface queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Enclosure {
    /// Bounds an interior with outward-facing authored triangles.
    Closed,
    /// A closed mesh whose authored winding points inward.
    Reversed,
    /// A surface without a reliably defined interior.
    Open,
    /// A surface with an alpha mask that can cut the shell.
    Cut,
}

impl Enclosure {
    fn outward(self) -> Option<f32> {
        match self {
            Self::Closed => Some(1.0),
            Self::Reversed => Some(-1.0),
            Self::Open | Self::Cut => None,
        }
    }
}

enum Shape {
    Box,
    Mesh {
        mesh: usize,
        looks: Vec<Option<Name>>,
    },
}

struct Object {
    row: usize,
    id: ObjectId,
    name: Name,
    look: Option<Name>,
    shape: Shape,
    rest: WorldBox,
}

/// Geometry shared across moments. A mesh has one local tree for all its instances.
pub struct Solid {
    scene: Arc<Scene>,
    objects: Vec<Object>,
    meshes: Vec<Triangles>,
    names: BTreeMap<Name, Option<usize>>,
    groups: BTreeMap<Name, Vec<usize>>,
    left_out: Vec<Name>,
    rest_rows: Vec<usize>,
    rest_tree: Bvh,
}

#[derive(Clone, Copy)]
enum Presence {
    Absent,
    Rest,
    Unavailable,
    There(WorldBox),
}

/// Geometry at one evaluated film moment.
pub struct Here<'a> {
    solid: &'a Solid,
    poses: Vec<Presence>,
    unavailable: Vec<usize>,
    rows: Vec<usize>,
    tree: Bvh,
}

/// One fixed object, prepared from a borrowed film without evaluating its camera or other bodies.
pub struct NamedRest {
    space: WorldBox,
    mesh: Option<Triangles>,
    top: f32,
    bottom: f32,
    digest: Digest,
}

impl NamedRest {
    pub fn prepare(film: Film<'_>, name: &Name) -> Result<Self, Error> {
        let object = film.scene.object(name.as_str()).ok_or_else(|| unknown(name))?;
        if object.hidden || object.seen == Seen::Mirror {
            return Err(cannot(name));
        }
        let moves = || Error::new(
            Failure::Refused, "solid.moves", format!("\"{name}\" needs one fixed shape from tick zero"),
            "name a stationary rigid object with no authored birth or motion",
        );
        if !object.keys.is_empty()
            || film.scene.acts.iter().any(|act| act.who == *name && !matches!(act.deed, rendom_scene::Deed::LookAt { .. }))
            || film.rows.is_some_and(|rows| rows.shots.values().any(|shot| shot.led_bodies().any(|led| led == name)))
        {
            return Err(moves());
        }
        let (mesh, source) = match &object.build {
            Build::Solid { extra, operators } => {
                if !extra.columns.is_empty() || !operators.nodes.is_empty() {
                    return Err(moves());
                }
                (None, None)
            }
            Build::Mesh { file, digest, extra, operators, ticks, hang, .. } => {
                if !extra.columns.is_empty() || !operators.nodes.is_empty() || !ticks.is_empty() || hang.is_some() {
                    return Err(moves());
                }
                let bytes = checked_mesh(film.folder, file, *digest, name)?;
                (Some(Triangles::new(Mesh::of(&bytes)?).ok_or_else(moves)?), Some(*digest))
            }
            _ => return Err(cannot(name)),
        };
        let space = WorldBox { middle: object.at, size: object.body(), turn: object.turn() };
        if !present(space) {
            return Err(cannot(name));
        }
        let heights = space.corners().map(|corner| corner[2]);
        let top = heights.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let bottom = heights.into_iter().fold(f32::INFINITY, f32::min);
        let pose: Vec<_> = space.middle.into_iter().chain(space.size).chain(space.turn)
            .flat_map(f32::to_le_bytes).collect();
        let digest = Digest::of_parts([
            ("pose", pose.as_slice()),
            ("mesh", source.as_ref().map_or(&[][..], |digest| &digest.0)),
        ]);
        Ok(Self { space, mesh, top, bottom, digest })
    }

    pub fn digest(&self) -> Digest {
        self.digest
    }

    /// First bed below the query ceiling. An origin inside closed stone returns the ceiling itself.
    pub fn height(&self, place: [f32; 2], ceiling: f32) -> Option<f32> {
        let above = self.top + precision([place[0], place[1], self.top]);
        let start = ceiling.min(above);
        if start < self.bottom {
            return None;
        }
        let ray = Ray::new([place[0], place[1], start].into(), [0.0, 0.0, -1.0].into());
        let ray = local_ray(&ray, self.space);
        let most = (start - self.bottom).next_up();
        let hit = match &self.mesh {
            Some(mesh) => mesh.ray(&ray, most, self.space, What::Walls),
            None => box_ray(&ray, most, self.space, What::Walls),
        }?;
        // A downward ray first leaving a closed surface began inside it.
        Some(if hit.up[2] < 0.0 { start } else { start - hit.share })
    }
}

impl Solid {
    /// Prepares the rigid geometry and retains the scene allocation through the snapshot.
    pub fn prepare(snapshot: &Snapshot) -> Result<Self, Error> {
        Self::prepare_scene(snapshot.shared_scene(), snapshot.film().folder)
    }

    /// Prepares the same scene allocation before acts have produced the first row.
    pub fn prepare_draft(draft: &Draft) -> Result<Self, Error> {
        Self::prepare_scene(draft.shared_scene(), draft.folder())
    }

    fn prepare_scene(scene: Arc<Scene>, folder: &Path) -> Result<Self, Error> {
        let mut solid = Self {
            scene: Arc::clone(&scene),
            objects: Vec::new(),
            meshes: Vec::new(),
            names: BTreeMap::new(),
            groups: BTreeMap::new(),
            left_out: Vec::new(),
            rest_rows: Vec::new(),
            rest_tree: Bvh::default(),
        };
        let mut by_digest = HashMap::<Digest, Option<usize>>::new();
        let mut checked = HashSet::new();
        for (row, object) in scene.objects.iter().enumerate() {
            if object.hidden || object.seen == Seen::Mirror {
                solid.names.insert(object.name.clone(), None);
                solid.left_out.push(object.name.clone());
                continue;
            }

            let shape = match &object.build {
                Build::Solid { .. } => Some(Shape::Box),
                Build::Mesh {
                    file,
                    digest,
                    parts,
                    hang: None,
                    ..
                } => {
                    let bytes = if checked.insert((file.as_str(), *digest)) {
                        Some(checked_mesh(folder, file, *digest, &object.name)?)
                    } else {
                        None
                    };
                    let index = match by_digest.entry(*digest) {
                        std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            let mesh =
                                Mesh::of(bytes.as_ref().expect("first file for this digest"))?;
                            *entry.insert(Triangles::new(mesh).map(|prepared| {
                                let index = solid.meshes.len();
                                solid.meshes.push(prepared);
                                index
                            }))
                        }
                    };
                    index.map(|mesh| Shape::Mesh {
                        mesh,
                        looks: solid.meshes[mesh]
                            .names
                            .iter()
                            .map(|names| names.iter().find_map(|name| parts.get(name)).cloned())
                            .collect(),
                    })
                }
                _ => None,
            };
            let index = shape.map(|shape| {
                let index = solid.objects.len();
                solid.objects.push(Object {
                    row,
                    id: object.id(),
                    name: object.name.clone(),
                    look: (object.look != rendom_scene::own_colours()).then(|| object.look.clone()),
                    shape,
                    rest: WorldBox {
                        middle: object.at,
                        size: object.body(),
                        turn: object.turn(),
                    },
                });
                index
            });
            solid.names.insert(object.name.clone(), index);
            if index.is_none() {
                solid.left_out.push(object.name.clone());
            }
        }
        solid.groups = prepare_groups(&scene, &solid.names);
        // Keep authored rest bounds across frames. At a tick, only changed poses need new leaves.
        let mut bounds = Vec::with_capacity(solid.objects.len());
        for (row, object) in solid.objects.iter().enumerate() {
            if present(object.rest) {
                solid.rest_rows.push(row);
                bounds.push(world_bounds(object.rest));
            }
        }
        solid.rest_tree = Bvh::from_leaves(BvhBuildStrategy::Binned, &bounds);
        Ok(solid)
    }

    /// Evaluates prepared surfaces with a state from `film` itself. A new row
    /// window may share this scene. A reloaded scene needs a fresh preparation.
    pub fn at(&self, film: Film<'_>, state: &FrameState) -> Result<Here<'_>, Error> {
        self.at_bodies(film.scene, &state.objects)
    }

    /// Queries the draft's named bodies before unrelated cameras and tracks are resolved.
    pub fn at_draft(&self, draft: &Draft, bodies: &[ObjectState]) -> Result<Here<'_>, Error> {
        self.at_bodies(draft.scene(), bodies)
    }

    fn at_bodies(&self, scene: &Scene, bodies: &[ObjectState]) -> Result<Here<'_>, Error> {
        if !std::ptr::eq(scene, self.scene.as_ref()) {
            return Err(Error::new(
                Failure::Refused,
                "solid.other_scene",
                "the film uses a different scene from these prepared surfaces",
                "prepare the solid surfaces again for this snapshot",
            ));
        }
        let mut rows = Vec::with_capacity(self.objects.len());
        let mut bounds = Vec::with_capacity(self.objects.len());
        let mut unavailable = Vec::new();
        let poses = self
            .objects
            .iter()
            .enumerate()
            .map(|(index, object)| {
                let at = bodies.get(object.row)
                    .filter(|at| at.id == object.id);
                let Some(space) = at.and_then(|at| at.space().ok()) else {
                    unavailable.push(index);
                    return Presence::Unavailable;
                };
                if space.size.contains(&0.0) {
                    return Presence::Absent;
                }
                if !present(space) {
                    unavailable.push(index);
                    return Presence::Unavailable;
                }
                if space == object.rest {
                    return Presence::Rest;
                }
                rows.push(index);
                bounds.push(world_bounds(space));
                Presence::There(space)
            })
            .collect();
        Ok(Here {
            solid: self,
            poses,
            unavailable,
            rows,
            tree: Bvh::from_leaves(BvhBuildStrategy::Binned, &bounds),
        })
    }

    /// The named things with no prepared rigid geometry.
    pub fn left_out(&self) -> &[Name] {
        &self.left_out
    }

    /// Describes whether an individual object's geometry supports an inside test.
    pub fn enclosure(&self, name: &Name) -> Result<Enclosure, Error> {
        let row = self.names.get(name).ok_or_else(|| unknown(name))?;
        let row = row.ok_or_else(|| cannot(name))?;
        Ok(match self.objects[row].shape {
            Shape::Box => Enclosure::Closed,
            Shape::Mesh { mesh, .. } => self.meshes[mesh].enclosure(),
        })
    }
}

fn prepare_groups(
    scene: &Scene,
    objects: &BTreeMap<Name, Option<usize>>,
) -> BTreeMap<Name, Vec<usize>> {
    let groups: BTreeMap<_, _> = scene
        .groups
        .iter()
        .map(|group| (&group.name, &group.members))
        .collect();
    groups
        .iter()
        .map(|(&name, &members)| {
            let mut pending: Vec<_> = members.iter().collect();
            let mut seen = HashSet::new();
            let mut rows = Vec::new();
            while let Some(member) = pending.pop() {
                if seen.insert(member) {
                    if let Some(children) = groups.get(member) {
                        pending.extend(children.iter());
                    } else if let Some(Some(row)) = objects.get(member) {
                        rows.push(*row);
                    }
                }
            }
            rows.sort_unstable();
            (name.clone(), rows)
        })
        .collect()
}

fn present(space: WorldBox) -> bool {
    space
        .size
        .iter()
        .all(|side| side.is_finite() && *side > 0.0)
}

fn world_bounds(space: WorldBox) -> Aabb {
    let [x, y, z] = space.size.map(|side| side * 0.5);
    let rotate = |axis| Vector::from_array(rotate(space.turn, axis)).abs();
    let extent = rotate([x, 0.0, 0.0]) + rotate([0.0, y, 0.0]) + rotate([0.0, 0.0, z]);
    let centre = Vector::from_array(space.middle);
    mesh::loosened(Aabb::new(centre - extent, centre + extent))
}

impl Here<'_> {
    /// Bounds of rigid geometry above a height. A point outside these bounds
    /// cannot hit a raised lip with a downward ray.
    pub fn bounds_above(&self, height: f32, ignore: ObjectId) -> impl Iterator<Item = (Vec3, Vec3)> + '_ {
        self.solid.objects.iter().enumerate().filter_map(move |(row, object)| {
            if object.id == ignore {
                return None;
            }
            let bounds = world_bounds(self.space(row)?);
            (bounds.maxs.z > height).then(|| (bounds.mins.into(), bounds.maxs.into()))
        })
    }

    /// Pose of a rigid support in this evaluated world, if it is present.
    pub fn support_space(&self, id: ObjectId) -> Option<WorldBox> {
        let row = self.solid.objects.iter().position(|object| object.id == id)?;
        self.space(row)
    }

    /// Static omissions and rigid objects with unavailable poses at this tick.
    pub fn left_out(&self) -> impl Iterator<Item = &Name> {
        self.solid.left_out.iter().chain(
            self.unavailable
                .iter()
                .map(|&row| &self.solid.objects[row].name),
        )
    }

    fn space(&self, row: usize) -> Option<WorldBox> {
        match self.poses[row] {
            Presence::Rest => Some(self.solid.objects[row].rest),
            Presence::There(space) => Some(space),
            _ => None,
        }
    }

    fn trees(&self) -> impl Iterator<Item = (&Bvh, &[usize], bool)> {
        [
            (&self.solid.rest_tree, self.solid.rest_rows.as_slice(), true),
            (&self.tree, self.rows.as_slice(), false),
        ]
        .into_iter()
    }

    fn active(&self, row: usize, rest_tree: bool) -> bool {
        !rest_tree || matches!(self.poses[row], Presence::Rest)
    }

    /// A point already on a floor can ask for that same floor again. The
    /// endpoints admit small rounding errors based on scene coordinates.
    pub fn below(
        &self,
        place: Vec3,
        most: f32,
        what: What<'_>,
    ) -> Result<Option<Touch>, Error> {
        self.below_filtered(place, most, what, None)
    }

    /// Ground beneath a character's own mesh is queried without that character.
    pub fn ground_below(&self, place: Vec3, most: f32, ignore: ObjectId) -> Result<Option<Touch>, Error> {
        self.below_filtered(place, most, What::Ground, Some(ignore))
    }

    fn below_filtered(
        &self, mut place: Vec3, most: f32, what: What<'_>, ignore: Option<ObjectId>,
    ) -> Result<Option<Touch>, Error> {
        if !most.is_finite() || most < 0.0 {
            return Err(bad_query("give a finite distance of at least zero"));
        }
        let z = place[2];
        place[2] += precision(place).max(0.0001);
        let lift = place[2] - z;
        let hit = self.ray(place, [0.0, 0.0, -1.0], most + 2.0 * lift, what, ignore)?;
        Ok(hit.map(|mut hit| {
            hit.distance_m = (hit.distance_m - lift).clamp(0.0, most);
            hit.share = if most > 0.0 {
                hit.distance_m / most
            } else {
                0.0
            };
            hit
        }))
    }

    pub fn between(&self, from: Vec3, to: Vec3, what: What<'_>) -> Result<Option<Touch>, Error> {
        self.ray(from, sub(to, from), 1.0, what, None)
    }

    fn named(&self, what: What<'_>) -> Result<Option<&[usize]>, Error> {
        let What::Only(name) = what else {
            return Ok(None);
        };
        if let Some(rows) = self.solid.groups.get(name) {
            return if rows.is_empty() {
                Err(cannot(name))
            } else {
                Ok(Some(rows))
            };
        }
        let index = self.solid.names.get(name).ok_or_else(|| unknown(name))?;
        match index {
            Some(index) if !matches!(self.poses[*index], Presence::Unavailable) => {
                Ok(Some(std::slice::from_ref(index)))
            }
            _ => Err(cannot(name)),
        }
    }

    fn ray(
        &self,
        from: Vec3,
        way: Vec3,
        most: f32,
        what: What<'_>,
        ignore: Option<ObjectId>,
    ) -> Result<Option<Touch>, Error> {
        let named = self.named(what)?;
        if !from.into_iter().chain(way).all(f32::is_finite) || !most.is_finite() || most < 0.0 {
            return Err(bad_query(
                "give finite points and a finite distance of at least zero",
            ));
        }
        if way == [0.0; 3] {
            return Ok(None);
        }
        let ray = Ray::new(from.into(), way.into());
        let hit = match named {
            Some(rows) => rows
                .iter()
                .filter_map(|&row| {
                    self.ray_object(row, &ray, most, what)
                        .map(|surface| (row, surface))
                })
                .min_by(|a, b| a.1.share.total_cmp(&b.1.share)),
            None => {
                let best = Cell::new(None::<(usize, Surface)>);
                for (tree, rows, rest) in self.trees() {
                    let limit = best
                        .get()
                        .map_or(most.next_up(), |(_, surface)| surface.share);
                    mesh::cast_tree(tree, &ray, limit, |leaf, limit| {
                        let row = rows[leaf as usize];
                        if !self.active(row, rest) || Some(self.solid.objects[row].id) == ignore {
                            return None;
                        }
                        let surface = self.ray_object(row, &ray, most.min(limit), what)?;
                        if surface.share < limit {
                            best.set(Some((row, surface)));
                        }
                        Some(surface.share)
                    });
                }
                best.into_inner()
            }
        };
        let metres = ray.dir.length();
        Ok(hit.map(|(row, surface)| {
            self.touch(
                row,
                ray.point_at(surface.share),
                surface,
                metres * surface.share,
                if most > 0.0 {
                    surface.share / most
                } else {
                    0.0
                },
            )
        }))
    }

    fn ray_object(&self, row: usize, ray: &Ray, most: f32, what: What<'_>) -> Option<Surface> {
        let Some(space) = self.space(row) else {
            return None;
        };
        let ray = local_ray(ray, space);
        match self.solid.objects[row].shape {
            Shape::Box => box_ray(&ray, most, space, what),
            Shape::Mesh { mesh, .. } => self.solid.meshes[mesh].ray(&ray, most, space, what),
        }
    }

    fn touch(
        &self,
        row: usize,
        place: Vector,
        surface: Surface,
        distance_m: f32,
        share: f32,
    ) -> Touch {
        let object = &self.solid.objects[row];
        let override_look = match (&object.shape, surface.part) {
            (Shape::Mesh { looks, .. }, Some(part)) => looks[part].as_ref(),
            _ => None,
        };
        Touch {
            place: place.into(),
            up: surface.up,
            thing: object.id,
            look: override_look.or(object.look.as_ref()).cloned(),
            distance_m,
            share,
        }
    }
}

fn checked_mesh(folder: &Path, file: &str, digest: Digest, name: &Name) -> Result<Bytes, Error> {
    let bytes = Bytes::read(&folder.join(file))?;
    if rendom_mesh::digest(&bytes) != digest {
        return Err(Error::new(
            Failure::Refused, "solid.mesh_changed",
            format!("mesh \"{file}\" has changed since it was added"),
            format!("check the mesh file on {name}"),
        ));
    }
    Ok(bytes)
}

fn local_ray(ray: &Ray, space: WorldBox) -> Ray {
    let local = |v| Vector::from_array(rotate_back(space.turn, v)) / Vector::from_array(space.size);
    Ray::new(local(sub(ray.origin.into(), space.middle)), local(ray.dir.into()))
}

fn box_ray(ray: &Ray, most: f32, space: WorldBox, what: What<'_>) -> Option<Surface> {
    let bounds = Aabb::from_half_extents(Vector::ZERO, Vector::splat(0.5));
    let hit = bounds.cast_local_ray_and_get_normal(ray, most, false)?;
    let place = ray.point_at(hit.time_of_impact);
    let normal = if place.dot(hit.normal) < 0.0 { -hit.normal } else { hit.normal };
    Surface::new(hit.time_of_impact, normal, space, what, None)
}

fn precision(place: Vec3) -> f32 {
    let largest = place.into_iter().map(f32::abs).fold(0.0, f32::max);
    (2.0 * (largest.next_up() - largest)).max(1.0e-6)
}

#[derive(Clone, Copy)]
struct Surface {
    share: f32,
    up: Vec3,
    part: Option<usize>,
}

impl Surface {
    fn new(
        share: f32,
        normal: Vector,
        space: WorldBox,
        what: What<'_>,
        part: Option<usize>,
    ) -> Option<Self> {
        // Normals transform by inverse transpose under nonuniform scale.
        let local = (normal / Vector::from_array(space.size)).normalize_or_zero();
        let up = rotate(space.turn, local.into());
        (!matches!(what, What::Ground) || up[2] > 0.0).then_some(Self { share, up, part })
    }
}

fn bad_query(message: &str) -> Error {
    Error::new(
        Failure::Refused,
        "solid.bad_query",
        message,
        "check the query dimensions",
    )
}

fn cannot(name: &Name) -> Error {
    Error::new(
        Failure::Refused,
        "solid.cannot",
        format!("\"{name}\" has no rigid surface available at this moment"),
        format!("rendom scene show {name}"),
    )
}

fn unknown(name: &Name) -> Error {
    Error::new(
        Failure::NotFound,
        "solid.unknown",
        format!("no thing named \"{name}\""),
        "rendom scene show",
    )
}
