//! The borders between the crates in a frame: who moves, who answers rays, who lights.
//!
//! The parts meet in buffers whose records are the contract (`docs/ARCHITECTURE.md`, section 7).
//! [`Parts::simple`] is the one place where a part is chosen.

use crate::cache::Cache;
use crate::error::refused;
use crate::names::names;
use crate::shaders::Shaders;
use crate::simple::{geometry, mover};
use crate::values::Value;
use rendom_core::{Camera, Column, Error, Failure, ObjectId, PieceRest, Table, Tick};
use rendom_geometry::{Counts, Now};
use rendom_gpu::Buffer;
use rendom_graph::{BufferId, Finished, Graph as Passes};
use rendom_look::{Look, styles::Last};
use rendom_motion::{Graph, Stored};
use rendom_scene::{FrameState, Scene};
use rendom_sim::Baked;
use std::sync::Arc;

pub use rendom_scene::Film;

/// One sample of a frame. Every part asks this and nothing else for the time.
#[derive(Debug, Clone, Copy)]
pub struct Moment<'a> {
    /// The film.
    pub film: Film<'a>,
    /// Camera, objects and tracks at this very tick.
    pub state: &'a FrameState,
    /// The tick, as the card counts.
    pub tick: i32,
    /// Number of the frame.
    pub frame: u32,
    /// Number of the sample.
    pub sample: u32,
    /// Width and height of the picture in pixels.
    pub size: [u32; 2],
}

impl Moment<'_> {
    /// Rays from the camera in a sample.
    pub fn pixels(&self) -> u32 {
        self.size[0] * self.size[1]
    }

    /// The camera.
    pub fn camera(&self) -> &Camera {
        &self.state.camera
    }

    /// Height of a pixel one metre away, for the fineness of relief. A small picture has the relief
    /// of the final, or a preview would show other stones.
    pub fn pixel_size(&self) -> f32 {
        let rows = self.size[1].max(rendom_look::DETAIL_ROWS);
        self.camera().pixel_size(1.0, rows)
    }
}

/// The pieces of one object.
#[derive(Debug, Clone)]
pub struct Group {
    /// The object.
    pub object: ObjectId,
    /// Its table.
    pub table: Table,
    /// How its pieces move.
    pub graph: Graph,
    /// Its first row in the joined buffers.
    pub first: u32,
    /// Does light notice it?
    pub casts: bool,
    /// Are its rows copies of models?
    pub copies: bool,
    /// Does a line history provide the world poses of these copies?
    pub hanging: Option<ObjectId>,
    /// When its triangles become others, if it is a mesh that changes or copies one ([`Scene::changes`]).
    pub changes: Vec<Tick>,
    /// Is it a mesh of triangles? Then its box says little about its surface.
    pub mesh: bool,
    /// Is it a skinned mesh whose triangles deform over time?
    pub skinned: bool,
    /// Does this object have explicit keyframes over time?
    pub keyed: bool,
    /// Where its pieces are once they are simulated.
    pub stored: Option<Arc<dyn Stored>>,
    /// From this tick on they stand still, because their fall is not baked and nobody waits for it: in clay only.
    pub still: Option<Tick>,
}

impl Group {
    /// Will its triangles become others after this tick?
    pub fn changes_after(&self, tick: Tick) -> bool {
        self.hanging.is_some() || self.keyed || self.changes.last().is_some_and(|last| *last > tick)
    }
}

/// All pieces of the film. The records lie joined, objects in the order of their names ([`Scene::by_name`]).
pub struct World {
    /// `PieceRest` of every piece, and behind them of every body of a model.
    pub rest: Buffer,
    /// The same on this side, until the geometry has taken them: a million pieces are a hundred megabytes.
    pub at_hand: Vec<PieceRest>,
    /// Number of pieces, copies among them.
    pub rows: u32,
    /// The objects made of pieces, in the same order.
    pub groups: Vec<Group>,
}

/// Rows have 24 bits in the ray structure.
const MOST_ROWS: usize = 1 << 24;

impl World {
    /// Joins and uploads the tables of a scene.
    pub fn new(shaders: &Shaders, scene: &Scene) -> Result<Self, Error> {
        Self::make(shaders, scene, |object| scene.can_lead(object))
    }

    /// Builds rest data knowing which bodies can also be led by performed rows.
    pub fn for_film(shaders: &Shaders, film: Film<'_>) -> Result<Self, Error> {
        Self::make(shaders, film.scene, |object| film.can_lead(object))
    }

    fn make(
        shaders: &Shaders,
        scene: &Scene,
        can_lead: impl Fn(&rendom_scene::Object) -> bool,
    ) -> Result<Self, Error> {
        let mut joined: Vec<PieceRest> = Vec::new();
        let mut groups = Vec::new();
        for object in scene.by_name() {
            if object.hidden {
                continue;
            }
            if let rendom_scene::Build::Copies { of, hang: Some(line), .. } = &object.build {
                let variants = std::iter::repeat_n(&of[0], usize::from(line.links))
                    .chain(line.bodies.iter().map(|body| &body.model));
                for (i, model) in variants.enumerate() {
                    for part in &scene.models[model] {
                        let (table, _) = part.pieces().expect("a model part has pieces");
                        let mut rest = table.pieces(part.id())?;
                        if rest.is_empty() {
                            continue;
                        }
                        for piece in &mut rest {
                            piece.seed = rendom_core::random::of_element(piece.seed, i as u32);
                        }
                        let first = joined.len() as u32;
                        joined.extend(rest);
                        groups.push(Group {
                            object: part.id(), table, graph: Graph::default(), first,
                            casts: object.casts && part.casts, copies: false, hanging: Some(object.id()),
                            changes: Vec::new(), mesh: matches!(part.build, rendom_scene::Build::Mesh { .. }),
                            skinned: false, keyed: false, stored: None, still: None,
                        });
                    }
                }
                continue;
            }
            let water = matches!(object.build, rendom_scene::Build::Water { .. });
            let (table, graph) = if water {
                let table = Table::default()
                    .with("id", Column::U32(vec![1]))
                    .with("rest_place", Column::Vec3(vec![object.at]))
                    .with("rest_turn", Column::Turn(vec![object.turn()]))
                    .with("full_size", Column::Vec3(vec![object.size]));
                (table, Graph::default())
            } else {
                let Some((table, graph)) = object.pieces() else { continue };
                (table, graph.clone())
            };
            let first = joined.len() as u32;
            joined.extend(table.pieces(object.id())?);
            if table.rows() > 0 {
                groups.push(Group {
                    object: object.id(),
                    table,
                    graph,
                    first,
                    casts: object.casts && !water,
                    copies: matches!(object.build, rendom_scene::Build::Copies { .. }),
                    hanging: None,
                    changes: scene.changes(object),
                    mesh: water || matches!(object.build, rendom_scene::Build::Mesh { .. }),
                    skinned: water,
                    keyed: !water && can_lead(object),
                    stored: None,
                    still: None,
                });
            }
        }
        let rows = joined.len();
        for object in scene.model_objects() {
            let (table, _) = object.pieces().expect("a model is made of pieces");
            joined.extend(table.pieces(object.id())?);
        }
        if rows > MOST_ROWS {
            return Err(refused(
                "render.too_many_pieces",
                format!("{rows} pieces; the card can tell {MOST_ROWS} apart"),
                "take larger pieces",
            ));
        }
        if joined.is_empty() {
            // Buffers and ray structures cannot be empty. Nobody moves this one, so its size
            // stays 0: it is not there.
            joined.push(bytemuck::Zeroable::zeroed());
        }
        Ok(Self {
            rest: shaders
                .gpu()
                .upload("pieces at rest", &joined)
                .map_err(crate::error::of_card)?,
            at_hand: joined,
            rows: rows.max(1) as u32,
            groups,
        })
    }
}

impl World {
    /// Gives each simulated object its stored places.
    pub fn attach(&mut self, scene: &Scene, baked: &Baked) {
        for group in &mut self.groups {
            let object = scene
                .objects
                .iter()
                .find(|object| object.id() == group.object);
            group.stored = object.and_then(|object| baked.of(&object.name));
            group.still = object.and_then(|object| baked.still(&object.name));
        }
    }
}

/// The joined buffers of all pieces inside one frame.
#[derive(Debug, Clone, Copy)]
pub struct Pieces<'a> {
    /// `PieceRest`, as uploaded.
    pub rest: BufferId,
    /// `PieceNow` of the sample at hand.
    pub now: BufferId,
    /// Their number.
    pub rows: u32,
    /// Values of the film that operators write or looks read, see [`crate::values`].
    pub values: &'a [Value],
}

/// Moves the pieces of one object.
pub trait Mover {
    /// Writes the `PieceNow` of the object's own rows, and no others. `now` starts as zeros. The same goes for the
    /// values of the film that its operators write; all other rows of `values` hold what the tables say.
    fn record(&self, passes: &mut Passes, pieces: Pieces, moment: &Moment) -> Result<(), Error>;
}

/// Answers rays.
pub trait Geometry {
    /// Begins a frame, before its first sample. No piece that rests from `open` to `close`, the
    /// first and last moment of the shutter, moves in it.
    fn begin(
        &mut self,
        passes: &mut Passes,
        film: Film,
        open: Tick,
        close: Tick,
    ) -> Result<(), Error>;
    /// Gets ready for the rays of one sample: ray structures, boxes of planes and fields.
    fn build(&mut self, passes: &mut Passes, pieces: Pieces, moment: &Moment) -> Result<(), Error>;
    /// Positions of lights carried by simulated geometry at this sample.
    fn hanging_lights(&self) -> Option<&std::collections::BTreeMap<rendom_core::Name, rendom_core::math::Vec3>> {
        None
    }
    /// One `Hit` for each ray of a picture. `mirror`: the rays come from a mirror, not from the
    /// camera, and so they meet other objects (`"seen"` in the scene).
    fn trace(&self, passes: &mut Passes, rays: BufferId, moment: &Moment, mirror: bool)
    -> BufferId;
    /// Prepares the optional mesh-edge output of the ray tracer.
    fn prepare_wire(&mut self, _shaders: &mut Shaders) -> Result<(), Error> {
        Err(crate::View::Wire.unavailable())
    }
    /// Returns first hits and mesh-edge coverage for the same camera rays.
    fn trace_wire(&self, passes: &mut Passes, rays: BufferId, moment: &Moment) -> (BufferId, Option<BufferId>) {
        (self.trace(passes, rays, moment, false), None)
    }
    /// One `uint` for each of `count` rays: 1 free, 0 blocked. A ray of length 0 is free.
    fn shadow(&self, passes: &mut Passes, rays: BufferId, count: u32, moment: &Moment) -> BufferId;
    /// As [`Geometry::shadow`] with one ray for each pixel, but only pieces that light does not
    /// notice stand in the way.
    fn unlit(&self, passes: &mut Passes, rays: BufferId, moment: &Moment) -> BufferId;
    /// See [`rendom_look::Rays::skins`] and [`rendom_look::Rays::meshes`].
    fn skins(&self, _hits: BufferId) -> Option<BufferId> {
        None
    }
    fn meshes(&self) -> Vec<(&'static str, BufferId)> {
        Vec::new()
    }
    /// From now on rays meet only what has landed, until this is taken back.
    fn only_landed(&mut self, on: bool);
    /// Which group indices carry a skinned mesh (used so light memory never reuses across bone poses).
    fn skinned_groups(&self) -> Vec<usize> {
        Vec::new()
    }
    /// Resident cache counters from opening this geometry.
    fn cache_stats(&self) -> crate::cache::CacheStats {
        crate::cache::CacheStats::default()
    }
    /// Drops cached CPU meshes and GPU geometry/skins not referenced by this geometry.
    fn retain_in_cache(&self, _cache: &mut Cache) {}
    /// Ends a frame, after its last sample. What it gives belongs to [`Geometry::finish`].
    fn end(&mut self, passes: &mut Passes) -> Option<Now>;
    /// Proves that the finished frame saw its own pieces, and tells what its rays did.
    fn finish(&mut self, done: &Finished, now: Now) -> Result<Counts, Error>;
}

/// The geometry at one moment, as the look asks it.
pub(crate) struct Asked<'a> {
    pub geometry: &'a dyn Geometry,
    pub moment: &'a Moment<'a>,
    /// Points that want to be seen in water.
    pub catch: Option<&'a crate::points::Catch<'a>>,
}

impl rendom_look::Rays for Asked<'_> {
    fn skins(&self, hits: BufferId) -> Option<BufferId> {
        self.geometry.skins(hits)
    }
    fn meshes(&self) -> Vec<(&'static str, BufferId)> {
        self.geometry.meshes()
    }
    fn trace(&self, passes: &mut Passes, rays: BufferId, _: [u32; 2], mirror: bool) -> BufferId {
        self.geometry.trace(passes, rays, self.moment, mirror)
    }
    fn shadow(&self, passes: &mut Passes, rays: BufferId, count: u32) -> BufferId {
        self.geometry.shadow(passes, rays, count, self.moment)
    }
    fn unlit(&self, passes: &mut Passes, rays: BufferId, count: u32) -> BufferId {
        assert_eq!(count, self.moment.pixels(), "one ray for each pixel");
        self.geometry.unlit(passes, rays, self.moment)
    }
    fn between(&self, passes: &mut Passes, between: rendom_look::Between) {
        if let Some(catch) = self.catch {
            catch.between(passes, between, self.moment);
        }
    }
}

/// The parts that draw a film.
pub struct Parts<'a> {
    /// One for each of [`World::groups`].
    pub movers: Vec<Box<dyn Mover>>,
    /// Hits and shadows.
    pub geometry: Box<dyn Geometry>,
    /// Camera, surfaces, light, air and finish.
    pub look: Look<'a>,
    /// The last pass over the finished picture, if the film names one.
    pub last: Option<Last<'a>>,
}

impl<'a> Parts<'a> {
    /// The parts in use. **Here each one is plugged in**: `rendom-motion` in the first line,
    /// `rendom-geometry` in the second, `rendom-look` in the third.
    pub fn simple(shaders: &mut Shaders, world: &World, film: Film<'a>) -> Result<Self, Error> {
        Self::simple_with_cache(shaders, world, film, None)
    }

    /// As [`Parts::simple`], reusing unchanged GPU meshes, static BLASes, and mesh skins from `cache`.
    pub fn simple_with_cache(
        shaders: &mut Shaders,
        world: &World,
        film: Film<'a>,
        cache: Option<&mut Cache>,
    ) -> Result<Self, Error> {
        let own = rendom_look::Film {
            resolved: Some(film),
            scene: film.scene,
            strikes: &film.time.strikes,
            folder: film.folder,
            names,
        };
        let geometry = geometry::Geometry::new_with_cache(shaders, world, film, cache)?;
        let copies = geometry.copies();
        let meshes = geometry.mesh_skins();
        let look = Look::new(own, &mut |sources| shaders.kernels_of(sources))?;
        let last = Last::new(own, &mut |sources| shaders.kernels_of(sources))?;
        Ok(Self {
            movers: mover::movers(shaders, world, film)?,
            geometry: Box::new(geometry),
            look: look.with_copies(copies.clone()).with_meshes(meshes),
            last: last.map(|last| last.with_copies(copies)),
        })
    }
}

/// Ticks have 32 bits on the card, enough for twelve hours.
pub(crate) fn card_tick(tick: Tick) -> Result<i32, Error> {
    i32::try_from(tick.0).map_err(|_| {
        Error::new(
            Failure::Refused,
            "clock.outside",
            format!("tick {} is more than twelve hours from the start", tick.0),
            "rendom clock show",
        )
    })
}
