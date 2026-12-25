//! The geometry of `rendom-geometry` behind the border of a frame.

use crate::error::of_card;
use crate::parts::{self, Film, Moment, Pieces, World};
use crate::shaders::{Shaders, names, values};
use rendom_core::math::Vec3;
use rendom_core::{Error, Tick};
use rendom_geometry::{
    Compile, Counts, Field, HIT_BYTES, Layer, Letters, Now, Pieces as Stones, Plane, Seen, Shapes, World as There, stone_of,
};
use rendom_gpu::Kernel;
use rendom_graph::{BufferId, Finished, Graph as Passes};
use rendom_letters::DistanceLayer;
use rendom_motion::Motion;
use rendom_scene::{Build, FrameState, LayerFile, Object, Scene};
use rendom_shader::ShaderSource;
use std::collections::BTreeMap;

/// Room around the boxes of the field's objects, in metres: a surface may lie exactly on them.
const ROOM: f32 = 0.01;

/// Hits and shadows of a film.
pub struct Geometry {
    own: rendom_geometry::Geometry,
    groups: Vec<parts::Group>,
    /// The frame whose passes are being written.
    now: Option<Now>,
}

/// Lets the geometry compile with the compiler of the film, which remembers every file. Its
/// errors say more than those of the card, so they are kept.
struct With<'a> {
    shaders: &'a mut Shaders,
    error: Option<Error>,
}

impl Compile for With<'_> {
    fn kernel(&mut self, source: &ShaderSource) -> rendom_gpu::Result<Kernel> {
        self.shaders.kernel(source).map_err(|error| {
            let same = rendom_gpu::Error::new("render.shader", &error.message, &error.next);
            self.error = Some(error);
            same
        })
    }
}

/// The word of the scene for the geometry.
fn seen(word: rendom_scene::Seen) -> Seen {
    match word {
        rendom_scene::Seen::Both => Seen::Both,
        rendom_scene::Seen::Direct => Seen::Direct,
        rendom_scene::Seen::Mirror => Seen::Mirror,
    }
}

/// The layer of an object made of words, if it is the one the scene names and its words fit the size.
fn read_layer(shaders: &Shaders, object: &Object, layer: &LayerFile) -> Result<DistanceLayer, Error> {
    let path = shaders.film_file(&layer.file)?;
    let read = DistanceLayer::load(&path, Some(layer.digest))?;
    read.check_size(object.name.as_str(), object.size)?;
    Ok(read)
}

impl Geometry {
    /// Compiles the passes, the film's distance function in three of them.
    pub fn new(shaders: &mut Shaders, world: &World, film: Film) -> Result<Self, Error> {
        let scene = film.scene;
        let rest = world.groups.iter();
        let rest = rest.map(|group| group.table.pieces(group.object));
        let rest = rest.collect::<Result<Vec<_>, _>>()?;
        let layers = scene.objects.iter().filter_map(|object| {
            let Build::Letters { layer, .. } = &object.build else {
                return None;
            };
            Some(read_layer(shaders, object, layer).map(|read| (object.id(), read)))
        });
        let layers = layers.collect::<Result<BTreeMap<_, _>, Error>>()?;
        let words = |object: &Object| {
            let Build::Letters { bevel, .. } = object.build else {
                return None;
            };
            let layer = &layers[&object.id()];
            Some(Letters {
                layer: Layer {
                    size: [layer.width, layer.height],
                    bounds: layer.bounds,
                    ink: layer.ink_bounds,
                    grid: &layer.texels,
                },
                bevel,
            })
        };
        let mut pieces = Vec::new();
        for (rest, group) in rest.iter().zip(&world.groups) {
            let object = scene.objects.iter().find(|o| o.id() == group.object);
            let look = object.and_then(|object| scene.looks.get(&object.look));
            pieces.push(Stones {
                rest,
                seen: object.map_or(Seen::Both, |object| seen(object.seen)),
                casts: group.casts,
                shapes: object.map_or(Shapes::default(), |object| {
                    let (of, list) = object.shapes();
                    Shapes {
                        of,
                        list,
                        letters: words(object),
                    }
                }),
                stone: look.map_or(Ok(None), |look| stone_of(look.kind.as_str(), &look.values))?,
            });
        }
        let planes = scene.by_name().into_iter();
        let planes = planes.filter(|object| matches!(object.build, Build::Plane));
        let field = match &scene.film.distance {
            None => None,
            Some(file) => Some(Field {
                files: vec![("names.slang".into(), names(scene, None)?)],
                ..Field::new(shaders.film_file(file)?)
            }),
        };
        let there = There {
            pieces,
            planes: planes
                .map(|o| Plane::new(o.id(), o.at, o.turn(), o.size).seen_by(seen(o.seen), o.casts))
                .collect(),
            field,
            joined: Some(world.rest.clone()),
        };
        let gpu = shaders.gpu().clone();
        let mut with = With {
            shaders,
            error: None,
        };
        let own = rendom_geometry::Geometry::new(&gpu, &mut with, &there);
        Ok(Self {
            own: own.map_err(|error| with.error.take().unwrap_or_else(|| of_card(error)))?,
            groups: world.groups.clone(),
            now: None,
        })
    }

    fn now(&self) -> &Now {
        self.now.as_ref().expect("begin comes before the rays")
    }
}

/// The box around all objects that are parts of the field.
fn field_box(scene: &Scene, state: &FrameState) -> Result<[Vec3; 2], Error> {
    let objects = scene.objects.iter().zip(&state.objects);
    let parts = objects.filter(|(object, _)| matches!(object.build, Build::Field));
    let mut corners: Vec<Vec3> = Vec::new();
    for (_, state) in parts {
        corners.extend(state.space()?.corners());
    }
    if corners.is_empty() {
        return Ok([[0.0; 3]; 2]);
    }
    let of = |i: usize, pick: fn(f32, f32) -> f32| corners.iter().map(|c| c[i]).reduce(pick);
    Ok([
        std::array::from_fn(|i| of(i, f32::min).unwrap_or(0.0) - ROOM),
        std::array::from_fn(|i| of(i, f32::max).unwrap_or(0.0) + ROOM),
    ])
}

impl parts::Geometry for Geometry {
    fn begin(
        &mut self,
        passes: &mut Passes,
        film: Film,
        open: Tick,
        close: Tick,
    ) -> Result<(), Error> {
        let groups = self.groups.iter();
        let landed = groups.map(|group| {
            let motion = Motion::new(&group.table, &group.graph, &film.time.strikes)?;
            Ok(motion.landed(open, close))
        });
        let landed = landed.collect::<Result<Vec<_>, Error>>()?;
        self.now = Some(self.own.frame(passes, &landed).map_err(of_card)?);
        Ok(())
    }

    fn build(&mut self, passes: &mut Passes, pieces: Pieces, moment: &Moment) -> Result<(), Error> {
        let at = rendom_geometry::Moment {
            tick: Tick(i64::from(moment.tick)),
            frame: moment.frame,
            field: field_box(moment.film.scene, moment.state)?,
            pixel: moment.pixel_size(),
            values: Some(upload(passes, "values", &values(moment.state, None))),
        };
        let now = self.now.as_mut().expect("begin comes before the samples");
        now.sample(passes, Some(pieces.now), at).map_err(of_card)
    }

    fn trace(
        &self,
        passes: &mut Passes,
        rays: BufferId,
        moment: &Moment,
        mirror: bool,
    ) -> BufferId {
        let hits = passes.temp_buffer("hits", HIT_BYTES * u64::from(moment.pixels()));
        self.now().trace(passes, rays, hits, moment.size, mirror);
        hits
    }

    fn shadow(&self, passes: &mut Passes, rays: BufferId, count: u32, moment: &Moment) -> BufferId {
        let free = passes.temp_buffer("free", 4 * u64::from(count));
        // `ask` gives each pixel the same number of places
        let each = count / moment.pixels();
        assert_eq!(
            count,
            each * moment.pixels(),
            "shadow rays of another picture"
        );
        self.now().shadow(passes, rays, free, moment.size, each);
        free
    }

    fn unlit(&self, passes: &mut Passes, rays: BufferId, moment: &Moment) -> BufferId {
        let free = passes.temp_buffer("bare", 4 * u64::from(moment.pixels()));
        self.now().unlit(passes, rays, free, moment.size, 1);
        free
    }

    fn only_landed(&mut self, on: bool) {
        let now = self.now.as_mut().expect("begin comes before the rays");
        now.only_landed(on);
    }

    fn end(&mut self, passes: &mut Passes) -> Option<Now> {
        let mut now = self.now.take()?;
        now.end(passes);
        Some(now)
    }

    fn finish(&mut self, done: &Finished, now: Now) -> Result<Counts, Error> {
        self.own.finish(done, now).map_err(of_card)
    }
}

/// A small table that is new in each sample.
pub(crate) fn upload<T: bytemuck::NoUninit>(
    passes: &mut Passes,
    name: &str,
    data: &[T],
) -> BufferId {
    let buffer = passes.temp_buffer(name, size_of_val(data) as u64);
    passes.upload(buffer, data);
    buffer
}
