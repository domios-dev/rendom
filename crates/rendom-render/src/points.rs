//! Points in a frame: `rendom-motion` moves them, `rendom-dust` lights and draws them against the depth of the same
//! sample, and their light is added before the finish (`docs/ARCHITECTURE.md`, section 8).

use crate::error::{of_card, refused};
use crate::parts::{Asked, Film, Geometry, Moment, card_tick};
use crate::shaders::Shaders;
use rendom_core::time::sample_tick;
use rendom_core::{Digest, Error, Name, PointNow, PointRest, Table, Tick};
use rendom_dust::{
    Dust, Lights, Lit, Mirror, RasterDepth, RasterDust, Sample, Sums, Values, Water,
};
use rendom_gpu::{Buffer, Kernel};
use rendom_graph::{BufferId, Graph as Passes};
use rendom_look::{DUST, Look, Memory, Seen as Shown};
use rendom_motion::{Graph, Node, Value, card, card_air};
use rendom_scene::{Build, FrameState, Scene, Seen};
use rendom_shader::ShaderSource;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::ops::Range;

/// So many threads the card starts for one object: 65,535 groups of 128.
const MOST_ROWS: usize = 65_535 * 128;

fn bare_air_box(table: &Table, graph: &Graph) -> bool {
    graph.nodes.is_empty() && table.column("air_place").is_some()
}

fn fog_library(film: Film, source: ShaderSource) -> ShaderSource {
    let source = rendom_look::with_library(source);
    if rendom_look::uses_fog_grid(film.scene, Some(film)) {
        source.define("FOG_WIND", 1)
    } else {
        source
    }
}

pub(crate) fn inherits_air(table: &Table, graph: &Graph) -> bool {
    bare_air_box(table, graph) || graph.nodes.iter().any(card_air::inherits)
}

/// Everything about the points of a scene that cannot be drawn.
pub fn check(scene: &Scene) -> Vec<Error> {
    let mut errors = Vec::new();
    for object in &scene.objects {
        let points = match &object.build {
            Build::Points { table, .. } => Some(table.rows()),
            _ => None,
        };
        let dusty = scene.looks.get(&object.look);
        let dusty = dusty.is_some_and(|look| look.kind.as_str() == DUST);
        let name = &object.name;
        if points.is_some() && !dusty {
            errors.push(refused(
                "render.points_look",
                format!(
                    "\"{name}\" is made of points, and its look \"{}\" is no {DUST}",
                    object.look
                ),
                "give it a look of the kind material.dust; `rendom guide dust` shows one",
            ));
        }
        if points.is_none() && dusty {
            errors.push(refused(
                "render.points_look",
                format!("\"{name}\" is no cloud of points, but its look is a {DUST}"),
                "give it another material, or build it of points",
            ));
        }
        if points.is_some() && object.seen == Seen::Mirror {
            errors.push(refused(
                "render.points_look",
                format!("the points of \"{name}\" cannot be seen in a mirror only"),
                "remove \"seen\", or set it to direct",
            ));
        }
        if points.is_some_and(|rows| rows > MOST_ROWS) {
            errors.push(refused(
                "render.too_many_points",
                format!("\"{name}\" has more than {MOST_ROWS} points"),
                "split it into several objects",
            ));
        }
    }
    errors
}

/// Where the stroke of a sample ends that begins at `begins`, when `count` samples draw strokes.
fn stroke_end(open: Tick, length: Tick, begins: Tick, count: u32) -> Tick {
    // The shutter never opens beyond a cut, so the last stroke ends a tick before it closes.
    let last = open + Tick((length.0 - 1).max(0));
    let ends = begins + Tick(length.0 / i64::from(count));
    Tick(ends.0.min(last.0).max(begins.0))
}

/// Every moment at which a stroke may end in a frame of any quality. Points and camera are asked there, beside the
/// moments of the samples, so the identity of a frame needs them.
pub(crate) fn stroke_ends(open: Tick, length: Tick) -> Vec<Tick> {
    // how many samples draw strokes is known only once the noise has been planned: 8, 4, 2 or 1
    let most = rendom_dust::samples(u32::MAX);
    let counts = std::iter::successors(Some(most), |count| (*count > 1).then_some(count / 2));
    let ends = counts.flat_map(|count| {
        (0..count).map(move |s| stroke_end(open, length, sample_tick(open, length, s), count))
    });
    let ends: std::collections::BTreeSet<Tick> = ends.collect();
    ends.into_iter().collect()
}

/// Wind samples integrate into a puff's saved positions before the shutter opens.
pub(crate) fn puff_frame_inputs(
    film: Film<'_>,
    quality: &crate::Quality,
    field: &rendom_scene::wind::Field,
    frames: Range<u32>,
) -> Result<BTreeMap<u32, Digest>, Error> {
    use crate::Way;
    if !matches!(quality.way, Way::Full | Way::Fast) || !field.has_sources() {
        return Ok(BTreeMap::new());
    }
    let time = film.time;
    let mut windows = Vec::new();
    for object in film.scene.objects.iter().filter(|object| !object.hidden) {
        if let Build::Points { table, operators } = &object.build
            && table.rows() > 0
            && operators.nodes.iter().any(|node| node.operator.as_str() == "puff" && card_air::inherits(node))
        {
            windows.extend(card_air::puff_windows(table, operators, &time.strikes)?);
        }
    }
    if windows.is_empty() {
        return Ok(BTreeMap::new());
    }

    let mut reads = BTreeMap::<Tick, Vec<(Tick, u32)>>::new();
    for shot in &film.scene.shots {
        let span = shot.from.resolve(&time.strikes)?..shot.to.resolve(&time.strikes)?;
        // Tick conversion rounds to the nearest frame. The containment test
        // below decides which side of an off-grid cut a frame belongs to.
        let first = time.rate.tick_to_frame(span.start).max(i64::from(frames.start));
        let end = (time.rate.tick_to_frame(span.end) + 1).min(i64::from(frames.end));
        for frame in first..end {
            let open = time.rate.frame_to_tick(frame);
            if !span.contains(&open) {
                continue;
            }
            let length = time.rate.shutter(frame, shot.shutter).min(span.end - open).max(Tick(0));
            let moments = if quality.way == Way::Fast {
                vec![open, stroke_end(open, length, open, 1)]
            } else {
                let mut moments = stroke_ends(open, length);
                let most = rendom_dust::samples(quality.samples);
                moments.extend((0..most).map(|sample| sample_tick(open, length, sample)));
                moments
            };
            let mut used = None::<Range<Tick>>;
            for tick in moments {
                for window in &windows {
                    if let Some(steps) = window.steps_at(&span, tick) {
                        let range = used.get_or_insert_with(|| steps.clone());
                        range.start = range.start.min(steps.start);
                        range.end = range.end.max(steps.end);
                    }
                }
            }
            if let Some(range) = used {
                reads.entry(range.start).or_default().push((range.end, frame as u32));
            }
        }
    }

    let mut digests = BTreeMap::new();
    for (first, mut frames) in reads {
        frames.sort_unstable();
        let end = frames.last().expect("a start has at least one read").0;
        let mut steps = card_air::puff_step_sources(field, first..end).peekable();
        let mut digest = Digest::of(&first.0.to_le_bytes());
        let mut packet = Vec::new();
        for (end, frame) in frames {
            while steps.peek().is_some_and(|(tick, _)| *tick < end) {
                let (_, sources) = steps.next().expect("step was present");
                packet.clear();
                packet.extend(sources);
                digest = Digest::of_parts([
                    ("previous puff steps", digest.0.as_slice()),
                    ("wind sources", bytemuck::cast_slice(&packet)),
                ]);
            }
            digests.insert(frame, digest);
        }
    }
    Ok(digests)
}

pub(crate) struct Cloud {
    pub mover: card::Mover,
    kernel: Kernel,
    pub look: Name,
    pub first: u32,
    direct: bool,
}

/// The points of a film as they move, without any light.
pub(crate) struct Clouds {
    /// `PointRest` of all, objects in the order of their names.
    rest: Buffer,
    rows: u32,
    pub all: Vec<Cloud>,
    /// The middle of the dust, for the water.
    middle: [f32; 3],
    wind: Option<(card_air::Air, Option<Kernel>)>,
}

/// All points of a film.
pub struct Points {
    dust: Dust,
    clouds: Clouds,
    water: Option<Water>,
}

/// The points of one frame.
pub(crate) struct Drawing {
    open: Tick,
    length: Tick,
    closed: bool,
    samples: u32,
    values: Vec<Values>,
    sums: Sums,
    lit: Option<Lit>,
    /// Reused across samples when the shutter is closed.
    now: Option<BufferId>,
}

/// Stands between the look and the points while a sample is lit, and takes what the water sees.
pub(crate) struct Catch<'a> {
    points: &'a Points,
    mirror: Cell<Option<Mirror>>,
}

impl Catch<'_> {
    pub fn between(&self, passes: &mut Passes, between: rendom_look::Between, moment: &Moment) {
        let Some(water) = &self.points.water else {
            return;
        };
        let between = rendom_dust::Between {
            frame: between.frame,
            hits: between.hits,
            next: between.next,
            rays: between.rays,
            paths: between.paths,
            veil: between.veil,
        };
        let dust = &self.points.dust;
        let mirror = dust.keep(passes, &between, water, moment.camera(), moment.size);
        self.mirror.set(Some(mirror));
    }
}

impl Clouds {
    /// Uploads the points and compiles what moves them; `None` for a film without any.
    pub fn new(shaders: &mut Shaders, film: Film) -> Result<Option<Self>, Error> {
        let scene = film.scene;
        let mut joined: Vec<PointRest> = Vec::new();
        let mut clouds = Vec::new();
        // The middle of the dust, for the water. Dust that rises later has no say in it: another one would change the frames
        // before it, and those after it would jump. Where there is no other, the one that rises first decides.
        let (mut middle, mut always) = ([0.0_f64; 3], 0);
        let mut first: Option<(i64, [f32; 3])> = None;
        for object in scene.by_name() {
            if object.hidden {
                continue;
            }
            let Some((table, mut graph)) = object.points() else {
                continue;
            };
            if table.rows() == 0 {
                continue;
            }
            let own = card::Film {
                operators: &scene.film.operators,
                folder: film.folder,
            };
            let drift;
            if scene.wind.is_some() && bare_air_box(&table, graph) {
                let size = object.size.map(|side| side.clamp(0.01, 100_000.0));
                let thin = size.into_iter().fold(f32::INFINITY, f32::min);
                let name = Name::new("drift")?;
                drift = Graph { nodes: vec![Node {
                    name: name.clone(),
                    operator: name,
                    inputs: Vec::new(),
                    set: [
                        (Name::new("air")?, Value::Vector(size)),
                        (Name::new("edge")?, Value::Number(f64::from((0.05 * thin).clamp(0.001, 1000.0)))),
                    ].into_iter().collect(),
                }] };
                graph = &drift;
            }
            let mover = if scene.wind.is_some() {
                card::Mover::new_windy(shaders.gpu(), &table, graph, &own)?
            } else {
                card::Mover::new(shaders.gpu(), &table, graph, &own)?
            };
            if let Some(value) = mover.values().first() {
                return Err(refused(
                    "render.not_there_yet",
                    format!(
                        "an operator writes \"{}\", which no look can read yet",
                        value.name
                    ),
                    "write place or radius only",
                ));
            }
            match rendom_motion::Motion::new(&table, graph, &film.time.strikes)?.hidden() {
                Some(rises) if first.is_none_or(|(tick, _)| rises < tick) => first = Some((rises, object.at)),
                Some(_) => {}
                None => {
                    always += table.rows();
                    for (sum, at) in middle.iter_mut().zip(object.at) {
                        *sum += f64::from(at) * table.rows() as f64;
                    }
                }
            }
            clouds.push(Cloud {
                kernel: shaders.kernel(mover.source())?,
                mover,
                look: object.look.clone(),
                first: joined.len() as u32,
                direct: object.seen == Seen::Direct,
            });
            joined.extend(table.points(object.id())?);
        }
        if joined.is_empty() {
            return Ok(None);
        }
        let middle = match first {
            Some((_, at)) if always == 0 => at,
            _ => middle.map(|sum| (sum / always as f64) as f32),
        };
        let wind = scene.wind.as_ref()
            .filter(|_| clouds.iter().any(|cloud| cloud.mover.asks_wind()))
            .map(|_| {
                let field = film.wind_field()?.expect("scene wind");
                let air = card_air::Air::with_field(shaders.gpu(), field)?;
                let bake = if air.has_sources() && clouds.iter().any(|cloud| cloud.mover.has_wind_puffs()) {
                    Some(shaders.kernel(&card_air::bake_source())?)
                } else {
                    None
                };
                Ok::<_, Error>((air, bake))
            }).transpose()?;
        Ok(Some(Self {
            rest: shaders
                .gpu()
                .upload("points at rest", &joined)
                .map_err(of_card)?,
            rows: joined.len() as u32,
            all: clouds,
            middle,
            wind,
        }))
    }

    fn values(&self, look: &Look, state: &FrameState, mirrors: bool) -> Result<Vec<Values>, Error> {
        self.all
            .iter()
            .map(|cloud| {
                let v = look.dust(&cloud.look, state)?.unwrap_or_else(|| {
                    unreachable!("`check` has seen that points have a look of their kind")
                });
                Ok(Values {
                    colour: v.colour,
                    bright: v.bright,
                    size: v.size,
                    glow: v.glow,
                    soft: v.soft,
                    streak: v.streak,
                    forward: v.forward,
                    near: v.near,
                    mirror: if cloud.direct || !mirrors {
                        0.0
                    } else {
                        v.mirror
                    },
                    first: cloud.first,
                    count: cloud.mover.rows(),
                    thin: v.thin,
                    screen_radius: v.screen_radius,
                    padding: 0,
                })
            })
            .collect()
    }

    /// `PointRest` of all rows.
    pub fn rest(&self, passes: &mut Passes) -> BufferId {
        passes.buffer(&self.rest)
    }

    /// The points at a moment: `PointNow` of all rows.
    pub fn at(&self, passes: &mut Passes, film: Film, tick: Tick) -> Result<BufferId, Error> {
        let bytes = size_of::<PointNow>() as u64 * u64::from(self.rows);
        let now = passes.temp_buffer("points now", bytes);
        if self.all.len() > 1 {
            passes.fill(now, 0);
        }
        let rest = passes.buffer(&self.rest);
        let air = self.wind.as_ref().map(|(air, bake)| {
            let strikes = &film.time.strikes;
            let mut range = None;
            for shot in &film.scene.shots {
                let start = shot.from.resolve(strikes)?;
                let end = shot.to.resolve(strikes)?;
                if (start..end).contains(&tick) {
                    range = Some(start..end);
                    break;
                }
            }
            let shot = range.ok_or_else(|| refused(
                "render.points_outside_shot", "wind points need a shot at this tick", "choose a tick inside a shot",
            ))?;
            Ok::<_, Error>(card_air::At { air, sources: air.sample(passes, tick), shot, bake: bake.as_ref() })
        }).transpose()?;
        for cloud in &self.all {
            let to = card::Joined {
                rest,
                now,
                rows: self.rows,
                first: cloud.first,
                values: &[],
            };
            let rows = 0..cloud.mover.rows();
            let strikes = &film.time.strikes;
            if let Some(air) = air.as_ref().filter(|_| cloud.mover.asks_wind()) {
                cloud.mover.pass_in_air(passes, &cloud.kernel, &to, strikes, tick, None, air, Some(&self.rest))?;
            } else {
                cloud.mover.pass(passes, &cloud.kernel, &to, strikes, tick, rows)?;
            }
        }
        Ok(now)
    }
}

/// Points drawn with a single camera and a single lighting moment.
pub(crate) struct FastPoints {
    dust: RasterDust,
    clouds: Clouds,
}

impl FastPoints {
    pub fn new(shaders: &mut Shaders, film: Film) -> Result<Option<Self>, Error> {
        if !film.scene.objects.iter().any(|object| {
            matches!(&object.build, Build::Points { table, .. } if table.rows() > 0)
        }) {
            return Ok(None);
        }
        let Some(clouds) = Clouds::new(shaders, film)? else {
            return Ok(None);
        };
        let dust = RasterDust::new(|source| fog_library(film, source), |source| shaders.kernel(source))?;
        Ok(Some(Self { dust, clouds }))
    }

    pub fn draw(
        &self,
        passes: &mut Passes,
        moment: &Moment,
        geometry: &dyn Geometry,
        look: &Look,
        stage: &rendom_look::FastStage,
        depth: &RasterDepth,
    ) -> Result<[BufferId; 2], Error> {
        let film = moment.film;
        let open = Tick(moment.tick.into());
        let values = self.clouds.values(look, moment.state, false)?;
        let before = self.clouds.at(passes, film, open)?;
        let after = if values.iter().any(|v| v.streak != 0.0) {
            let frame = i64::from(moment.frame);
            let length = film.time.rate.shutter(frame, moment.state.shutter);
            let length = length.min(moment.state.shot_end - open).max(Tick(0));
            let end = stroke_end(open, length, open, 1);
            if end > open {
                card_tick(end)?;
                self.clouds.at(passes, film, end)?
            } else {
                before
            }
        } else {
            before
        };

        let lights = Lights {
            frame: stage.frame,
            stage: stage.stage,
            fog_wind: stage.fog_wind.map(|grid| (grid.image, grid.words)),
            spots: stage.spots,
            lamps: stage.lamps,
            briefs: stage.briefs,
            clusters: stage.clusters,
        };
        let rest = self.clouds.rest(passes);
        let asked = self
            .dust
            .light(passes, &lights, &values, rest, before, self.clouds.rows);
        let [wide, high] = asked.size;
        let question = Moment {
            size: asked.size,
            ..*moment
        };
        let free = geometry.shadow(passes, asked.rays, wide * high, &question);
        let lit = Dust::lit(asked, free, rest);
        let sample = Sample {
            frame: stage.frame,
            cameras: [moment.camera(); 2],
            points: [before, after],
            shutter: [0.0, 1.0],
            hits: depth.hits,
            memory: None,
            water: None,
        };
        Ok(self
            .dust
            .draw(passes, &sample, &values, lit, moment.size, depth))
    }
}

impl Points {
    /// Uploads the points and compiles their shaders; `None` for a film without any, which costs nothing then.
    pub fn new(shaders: &mut Shaders, film: Film) -> Result<Option<Self>, Error> {
        let scene = film.scene;
        let Some(clouds) = Clouds::new(shaders, film)? else {
            return Ok(None);
        };
        // The largest water. A plane is the flat top of its box.
        let kind = |look: &Name| scene.looks.get(look).map(|look| look.kind.as_str());
        let waters = scene.by_name().into_iter().filter(|object| {
            !object.hidden
                && matches!(object.build, Build::Plane)
                && kind(&object.look) == Some("material.water")
        });
        let water = waters
            .max_by(|a, b| (a.size[0] * a.size[1]).total_cmp(&(b.size[0] * b.size[1])))
            .map(|object| Water {
                object: object.id().0,
                level: object.at[2] + 0.5 * object.size[2],
                middle: clouds.middle,
            });
        Ok(Some(Self {
            dust: Dust::new(|source| fog_library(film, source), |source| shaders.kernel(source))?,
            clouds,
            water,
        }))
    }

    /// Begins a frame whose shutter is open from `open` for `length`.
    pub(crate) fn begin(
        &self,
        passes: &mut Passes,
        look: &Look,
        state: &FrameState,
        (open, length): (Tick, Tick),
        closed: bool,
        rounds: u32,
        size: [u32; 2],
    ) -> Result<Drawing, Error> {
        let values = self.clouds.values(look, state, true)?;
        Ok(Drawing {
            open,
            length,
            closed,
            samples: rendom_dust::samples(rounds),
            values,
            sums: Sums::new(passes, size, self.water.is_some()),
            lit: None,
            now: None,
        })
    }

    /// What has to listen while this sample is lit; `None` when the sample draws no points.
    pub(crate) fn catch(&self, drawing: &Drawing, sample: u32) -> Option<Catch<'_>> {
        (sample < drawing.samples).then_some(Catch {
            points: self,
            mirror: Cell::new(None),
        })
    }

    /// Draws the points of one sample, after its light and while the geometry still stands at its moment.
    pub(crate) fn draw(
        &self,
        passes: &mut Passes,
        drawing: &mut Drawing,
        moment: &Moment,
        geometry: &dyn Geometry,
        seen: &Shown,
        memory: Memory,
        catch: Catch,
    ) -> Result<(), Error> {
        let film = moment.film;
        let count = drawing.samples;
        let begins = Tick(moment.tick.into());
        let ends = stroke_end(drawing.open, drawing.length, begins, count);
        card_tick(ends)?;
        let share = |tick: Tick| ((tick - drawing.open).0 as f64 / drawing.length.0 as f64) as f32;
        let shutter = if ends > begins {
            [share(begins), share(ends)]
        } else {
            [0.0, 1.0]
        };
        let (before, after) = if drawing.closed {
            let now = match drawing.now {
                Some(now) => now,
                None => *drawing.now.insert(self.clouds.at(passes, film, begins)?),
            };
            (now, now)
        } else {
            (
                self.clouds.at(passes, film, begins)?,
                self.clouds.at(passes, film, ends)?,
            )
        };
        let lit = match drawing.lit {
            Some(lit) => lit,
            None => {
                let l = &seen.lights;
                let lights = Lights {
                    frame: l.frame,
                    stage: l.stage,
                    fog_wind: l.fog_wind.map(|grid| (grid.image, grid.words)),
                    spots: l.spots,
                    lamps: l.lamps,
                    briefs: l.briefs,
                    clusters: l.clusters,
                };
                let rest = passes.buffer(&self.clouds.rest);
                let asked = self.dust.light(
                    passes,
                    &lights,
                    &drawing.values,
                    rest,
                    before,
                    self.clouds.rows,
                    self.water,
                );
                let [wide, high] = asked.size;
                let list = Moment {
                    size: asked.size,
                    ..*moment
                };
                let free = geometry.shadow(passes, asked.rays, wide * high, &list);
                *drawing.lit.insert(Dust::lit(asked, free, rest))
            }
        };
        let close = if drawing.closed {
            None
        } else {
            Some(film.state_at(ends)?)
        };
        let sample = Sample {
            frame: seen.lights.frame,
            cameras: [
                moment.camera(),
                close.as_ref().map_or(moment.camera(), |state| &state.camera),
            ],
            points: [before, after],
            shutter,
            hits: seen.hits,
            memory: match memory {
                Memory::Read(kept) => Some(kept),
                _ => None,
            },
            water: self.water.zip(catch.mirror.get()),
        };
        let (values, size) = (&drawing.values, moment.size);
        self.dust
            .draw(passes, &sample, values, lit, drawing.sums, size);
        Ok(())
    }

    /// Adds the points to the light of the frame.
    pub(crate) fn end(
        &self,
        passes: &mut Passes,
        drawing: &Drawing,
        sums: rendom_look::Sums,
        size: [u32; 2],
    ) {
        let (samples, rounds) = (drawing.samples, sums.rounds());
        let (light, mirrored) = (sums.light, sums.mirrored());
        self.dust
            .add(passes, drawing.sums, samples, light, mirrored, rounds, size);
    }
}

impl<'a> Asked<'a> {
    /// Rays without anybody who listens.
    pub(crate) fn new(geometry: &'a dyn Geometry, moment: &'a Moment<'a>) -> Self {
        Self {
            geometry,
            moment,
            catch: None,
        }
    }
}
