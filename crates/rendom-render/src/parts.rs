//! The borders between the crates in a frame: who moves, who answers rays, who lights.
//!
//! The parts meet in buffers whose records are the contract (`docs/ARCHITECTURE.md`, section 7).
//! [`Parts::simple`] is the one place where a part is chosen.

use crate::error::refused;
use crate::shaders::Shaders;
use crate::simple::{geometry, look, mover};
use rendom_core::{Camera, Error, Failure, FilmTime, ObjectId, PieceRest, Table, Tick};
use rendom_geometry::{Counts, Now};
use rendom_gpu::Buffer;
use rendom_graph::{BufferId, Finished, Graph as Passes};
use rendom_motion::Graph;
use rendom_scene::{FrameState, Scene};
use std::path::Path;

/// A film as it lies on disk.
#[derive(Debug, Clone, Copy)]
pub struct Film<'a> {
    /// The scene.
    pub scene: &'a Scene,
    /// Frame rate, length and strikes.
    pub time: &'a FilmTime,
    /// The folder of the scene file.
    pub folder: &'a Path,
}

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

/// The same in Slang: `FilmMoment` in `film.slang`.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::NoUninit)]
pub struct FilmMoment {
    tick: i32,
    frame: u32,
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

    /// Height of a pixel one metre away.
    pub fn pixel_size(&self) -> f32 {
        self.camera().pixel_size(1.0, self.size[1])
    }

    /// What film functions get.
    pub fn for_film(&self) -> FilmMoment {
        FilmMoment {
            tick: self.tick,
            frame: self.frame,
        }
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
}

/// All pieces of the film. The records lie joined, objects in the order of the scene.
pub struct World {
    /// `PieceRest` of every piece.
    pub rest: Buffer,
    /// Number of pieces.
    pub rows: u32,
    /// The objects made of pieces.
    pub groups: Vec<Group>,
}

/// Rows have 24 bits in the ray structure.
const MOST_ROWS: usize = 1 << 24;

impl World {
    /// Joins and uploads the tables of a scene.
    pub fn new(shaders: &Shaders, scene: &Scene) -> Result<Self, Error> {
        let mut joined: Vec<PieceRest> = Vec::new();
        let mut groups = Vec::new();
        for object in &scene.objects {
            let Some((table, graph)) = object.pieces() else {
                continue;
            };
            let graph = graph.clone();
            let first = joined.len() as u32;
            joined.extend(table.pieces(object.id())?);
            if table.rows() > 0 {
                groups.push(Group {
                    object: object.id(),
                    table,
                    graph,
                    first,
                });
            }
        }
        if joined.len() > MOST_ROWS {
            return Err(refused(
                "render.too_many_pieces",
                format!(
                    "{} pieces; the card can tell {MOST_ROWS} apart",
                    joined.len()
                ),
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
            rows: joined.len() as u32,
            groups,
        })
    }
}

/// The joined buffers of all pieces inside one frame.
#[derive(Debug, Clone, Copy)]
pub struct Pieces {
    /// `PieceRest`, as uploaded.
    pub rest: BufferId,
    /// `PieceNow` of the sample at hand.
    pub now: BufferId,
    /// Their number.
    pub rows: u32,
}

/// Moves the pieces of one object.
pub trait Mover {
    /// Writes the `PieceNow` of the object's own rows, and no others. `now` starts as zeros.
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
    /// One `Hit` for each of `count` rays.
    fn trace(&self, passes: &mut Passes, rays: BufferId, count: u32, moment: &Moment) -> BufferId;
    /// One `uint` for each of `count` rays: 1 free, 0 blocked. A ray of length 0 is free.
    fn shadow(&self, passes: &mut Passes, rays: BufferId, count: u32, moment: &Moment) -> BufferId;
    /// Ends a frame, after its last sample. What it gives belongs to [`Geometry::finish`].
    fn end(&mut self, passes: &mut Passes) -> Option<Now>;
    /// Proves that the finished frame saw its own pieces, and tells what its rays did.
    fn finish(&mut self, done: &Finished, now: Now) -> Result<Counts, Error>;
}

/// Writes rays, reads hits, gives light. Never traces.
pub trait Look {
    /// One `Ray` for each pixel.
    fn camera(&self, passes: &mut Passes, moment: &Moment) -> BufferId;
    /// One `Surface` for each pixel.
    fn surfaces(
        &self,
        passes: &mut Passes,
        rays: BufferId,
        hits: BufferId,
        moment: &Moment,
    ) -> BufferId;
    /// The list of shadow rays and its length.
    fn ask(
        &self,
        passes: &mut Passes,
        rays: BufferId,
        hits: BufferId,
        moment: &Moment,
    ) -> (BufferId, u32);
    /// The light of the sample: `float3` for each pixel, linear. `free` answers [`Look::ask`].
    fn light(&self, passes: &mut Passes, seen: Seen, free: BufferId, moment: &Moment) -> BufferId;
}

/// What is known of each pixel before it gets light.
#[derive(Debug, Clone, Copy)]
pub struct Seen {
    /// `Ray` of the camera.
    pub rays: BufferId,
    /// `Hit`.
    pub hits: BufferId,
    /// `Surface`.
    pub surfaces: BufferId,
}

/// The parts that draw a film.
pub struct Parts {
    /// One for each of [`World::groups`].
    pub movers: Vec<Box<dyn Mover>>,
    /// Hits and shadows.
    pub geometry: Box<dyn Geometry>,
    /// Camera, surfaces and light.
    pub look: Box<dyn Look>,
}

impl Parts {
    /// The parts in use. **Here each one is plugged in**: `rendom-motion` in the first line,
    /// `rendom-geometry` in the second, `rendom-look` in the third.
    pub fn simple(shaders: &mut Shaders, world: &World, film: Film) -> Result<Self, Error> {
        Ok(Self {
            movers: mover::movers(shaders, world, film)?,
            geometry: Box::new(geometry::Geometry::new(shaders, world, film)?),
            look: Box::new(look::Look::new(shaders, film)?),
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
