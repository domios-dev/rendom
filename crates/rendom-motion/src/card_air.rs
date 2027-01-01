//! GPU inputs shared by the point operators and the shot's fixed-step puff histories.

use crate::card::translate;
use crate::wind::{Field, Span, VortexSample, Wind};
use rendom_core::time::TICKS_PER_SECOND;
use rendom_core::{Error, Failure, Name, Strikes, Table, Tick};
use rendom_gpu::{Buffer, Device, Filter, Format, ImageDesc, Kernel, Memory};
use rendom_graph::{BufferId, Graph as Passes, ImageId, Runner};
use rendom_shader::ShaderSource;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Mutex;

const STEP: i64 = 800;
const KEEP_EVERY: i64 = 4;
const SAVED_STEP: i64 = STEP * KEEP_EVERY;
const MAX_BYTES: u64 = 128 * 1024 * 1024;
const MAX_STEPS: i64 = 36_000;

pub fn inherits(node: &crate::Node) -> bool {
    matches!(node.operator.as_str(), "puff" | "drift" | "sway")
        && !node.set.keys().any(|key| key.as_str() == "wind")
}

fn refused(message: &str) -> Error {
    Error::new(Failure::Refused, "wind.point_history", message,
        "shorten the shot or puff lifetime, or use fewer grains")
}

type Clock = [u32; 12];

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct SpanWords {
    constant: [f32; 4],
    linear: [f32; 4],
    quadratic: [f32; 4],
    travel: [f32; 4],
    gust: [f32; 4],
}

impl From<&Span> for SpanWords {
    fn from(span: &Span) -> Self {
        let append = |[x, y, z]: [f32; 3], w| [x, y, z, w];
        Self {
            constant: append(span.constant, span.at),
            linear: append(span.linear, span.seconds),
            quadratic: append(span.quadratic, span.scalar[0]),
            travel: append(span.travel, span.scalar[1]),
            gust: [span.gust[0], span.gust[1], 0.0, 0.0],
        }
    }
}

fn clock(field: &Field, span_count: usize) -> Clock {
    let s = &field.settings;
    [
        s.gust_size.to_bits(), s.irregularity.to_bits(), s.turbulence.to_bits(),
        s.ground.to_bits(), s.reference_height.to_bits(), s.height_exponent.to_bits(),
        s.seed, span_count as u32, field.source_count() as u32, 0, 0, 0,
    ]
}

fn spans(field: &Field) -> Vec<SpanWords> {
    std::iter::once(field.span_at(-1.0))
        .chain(&field.spans).map(SpanWords::from).collect()
}

pub struct Air {
    device: Device,
    field: Field,
    spans: Buffer,
    clock: Clock,
    empty: Buffer,
}

pub struct At<'a> {
    pub air: &'a Air,
    pub sources: BufferId,
    pub shot: Range<Tick>,
    pub bake: Option<&'a Kernel>,
}

impl Air {
    pub fn new(device: &Device, wind: &Wind) -> Result<Self, Error> {
        Self::with_field(device, Field::new(wind.settings()).map_err(refused)?)
    }

    pub fn with_field(device: &Device, field: Field) -> Result<Self, Error> {
        let spans = spans(&field);
        let clock = clock(&field, spans.len());
        Ok(Self {
            device: device.clone(),
            spans: device.upload("wind clock spans", &spans).map_err(translate)?,
            empty: device.upload("still air", &[[0_u32; 12]]).map_err(translate)?,
            field, clock,
        })
    }

    pub fn has_sources(&self) -> bool {
        self.field.has_sources()
    }

    pub fn sample(&self, passes: &mut Passes, tick: Tick) -> BufferId {
        let sources: Vec<_> = self.field.source_samples(seconds(tick.0)).collect();
        if sources.is_empty() {
            return passes.buffer(&self.empty);
        }
        let buffer = passes.temp_buffer("wind sources now", std::mem::size_of_val(sources.as_slice()) as u64);
        passes.upload(buffer, &sources);
        buffer
    }
}

fn seconds(tick: i64) -> f32 {
    tick as f32 / TICKS_PER_SECOND as f32
}

impl At<'_> {
    pub(crate) fn bind<'g>(&self, pass: rendom_graph::PassBuilder<'g>, spans: BufferId) -> rendom_graph::PassBuilder<'g> {
        pass.constants("airClock", &self.air.clock).read("airSpans", spans).read("airSources", self.sources)
    }

    pub(crate) fn spans(&self, passes: &mut Passes) -> BufferId {
        passes.buffer(&self.air.spans)
    }

    pub(crate) fn empty(&self, passes: &mut Passes) -> BufferId {
        passes.buffer(&self.air.empty)
    }
}

pub fn bake_source() -> ShaderSource {
    ShaderSource::file(format!("{}/advect_puff.slang", crate::SLANG_FOLDER))
        .include_dir(crate::SLANG_FOLDER)
        .include_dir(rendom_core::SLANG_FOLDER)
}

const FOG_SIDE: u32 = 24;
const FOG_LAYERS: u32 = 8;
const FOG_STEPS: u32 = 7;
const FOG_INTERVAL: f32 = 0.15;

/// The source packet uploaded for the seven backtraced fog layers at this tick.
pub fn fog_sources(field: &Field, tick: Tick) -> impl Iterator<Item = VortexSample> + '_ {
    let time = seconds(tick.0);
    (0..FOG_STEPS).flat_map(move |i| {
        field.source_samples(time - (i as f32 + 0.5) * FOG_INTERVAL)
    })
}

pub const GROUND_SIDE: usize = 96;

/// A ground-height map built from static triangles in scene space.
pub struct Ground {
    pub cells: Vec<f32>,
    pub lower: [f32; 2],
    pub step: [f32; 2],
    pub top: f32,
}

pub type FogWords = [[f32; 4]; 5];

/// Displacement of the fog texture, in a small trilinearly sampled world grid.
/// The layers are stacked in one image so the sampling pass only needs two filtered reads.
#[derive(Clone, Copy)]
pub struct FogGrid {
    pub image: ImageId,
    pub words: FogWords,
}

impl FogGrid {
    pub fn bind<'g>(&self, pass: rendom_graph::PassBuilder<'g>) -> rendom_graph::PassBuilder<'g> {
        pass.constants("fogWindMap", &self.words)
            .read("fogMotion", self.image).sampler("fogMotionSampler", Filter::Linear)
    }
}

pub struct FogAir {
    field: Field,
    spans: Vec<SpanWords>,
    clock: Clock,
    ground: Option<Ground>,
}

impl FogAir {
    pub fn new(wind: &Wind) -> Result<Self, Error> {
        Ok(Self::with_field(Field::new(wind.settings()).map_err(refused)?, None))
    }

    pub fn with_field(field: Field, ground: Option<Ground>) -> Self {
        let spans = spans(&field);
        let mut clock = clock(&field, spans.len());
        clock[9] = u32::from(field.wake_samples(0.0).next().is_some());
        Self { field, spans, clock, ground }
    }

    pub fn source() -> ShaderSource {
        ShaderSource::file(format!("{}/fog_air_grid.slang", crate::SLANG_FOLDER))
            .include_dir(crate::SLANG_FOLDER)
            .include_dir(rendom_core::SLANG_FOLDER)
    }

    pub fn record(&self, passes: &mut Passes, kernel: &Kernel, tick: Tick,
                  target: [f32; 3], floor: f32, height: f32, patch_size: f32, carrier: [f32; 4]) -> FogGrid {
        let time = seconds(tick.0);
        let smallest_cell = if self.ground.is_some() { 0.43 } else { 0.7 };
        let step = (patch_size * 0.6).clamp(smallest_cell, 4.0);
        let base = self.field.settings.ground;
        let ground_top = self.ground.as_ref().map_or(floor, |ground| (ground.top + carrier[2]).max(floor));
        let vertical = (height * 0.7).max((ground_top + height - floor) / 6.0).clamp(0.35, 18.0);
        let extent = FOG_SIDE as f32 * 0.5;
        let origin = [(target[0] / step).floor() * step - extent * step,
                      (target[1] / step).floor() * step - extent * step,
                      floor.min(target[2])];
        let (_, travel, _, _, _) = self.field.clock_packet(time);
        let words = [
            [origin[0], origin[1], origin[2], time],
            [step, step, vertical, base],
            [travel[0], travel[1], self.field.settings.height_exponent, self.field.settings.reference_height],
            self.ground.as_ref().map_or([0.0; 4], |g| [g.lower[0] + carrier[0], g.lower[1] + carrier[1], g.step[0], g.step[1]]),
            carrier,
        ];
        let sources: Vec<_> = fog_sources(&self.field, tick).collect();
        let sources = if sources.is_empty() { vec![bytemuck::Zeroable::zeroed()] } else { sources };
        let air_sources = passes.temp_buffer("fog wind sources", std::mem::size_of_val(sources.as_slice()) as u64);
        let air_spans = passes.temp_buffer("fog wind spans", std::mem::size_of_val(self.spans.as_slice()) as u64);
        passes.upload(air_sources, &sources);
        passes.upload(air_spans, &self.spans);
        let (width, height) = if self.ground.is_some() {
            (GROUND_SIDE as u32, FOG_SIDE * FOG_LAYERS + GROUND_SIDE as u32)
        } else {
            (FOG_SIDE, FOG_SIDE * FOG_LAYERS)
        };
        let ground = self.ground.as_ref().map_or(&[0.0][..], |ground| ground.cells.as_slice());
        let heights = passes.temp_buffer("static ground heights", std::mem::size_of_val(ground) as u64);
        passes.upload(heights, ground);
        let image = passes.temp_image("fog wind grid", ImageDesc::new(width, height, Format::Rgba16Float));
        let mut clock = self.clock;
        clock[10] = floor.to_bits();
        passes.pass("move fog grid", kernel)
            .constants("fogWindMap", &words).constants("airClock", &clock)
            .read("airSpans", air_spans).read("airSources", air_sources).read("groundHeights", heights)
            .write("fogMotion", image).threads([width, height, 1]);
        FogGrid { image, words }
    }
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct BakePuff {
    start: i32,
    keep: i32,
    pub at: i32,
    pub life: i32,
    rows: u32,
    steps: u32,
    input_first: u32,
    padding: u32,
    pub force: f32,
    pub brake: f32,
    pub sink: f32,
    pub carry: f32,
}

impl BakePuff {
    pub(crate) fn new(at: i32, life: i32, force: f32, brake: f32, sink: f32, carry: f32) -> Self {
        Self { at, life, rows: 0, start: 0, keep: 0, steps: 0, input_first: 0, padding: 0,
            force, brake, sink, carry }
    }

    pub(crate) fn for_operator(operator: &crate::Operator, node: &crate::Node, strikes: &Strikes) -> Result<Self, Error> {
        let set = operator.finish(node, strikes)?;
        let get = |name| set[&Name::new(name).expect("parameter name")];
        Ok(Self::new(
            get("at").tick(), get("life").tick(), get("force").number(),
            get("brake").number(), get("sink").number(), get("carry").number(),
        ))
    }

}

/// Lifetimes of the grains moved by one wind-driven puff operator.
pub struct PuffWindows {
    life: Vec<(i64, i64)>,
}

impl PuffWindows {
    fn new(windows: impl IntoIterator<Item = (i32, f32)>, asks: BakePuff) -> Self {
        let mut life: Vec<_> = windows.into_iter().filter_map(|(born, lasts)| {
            let (birth, death) = grain_lifetime(born, lasts, asks);
            (death > birth).then_some((birth, death))
        }).collect();
        life.sort_unstable_by_key(|&(born, gone)| (born, std::cmp::Reverse(gone)));
        // A shorter life entirely inside an earlier one cannot set either edge of a read.
        let mut furthest = i64::MIN;
        life.retain(|&(_, gone)| {
            let extends = gone > furthest;
            furthest = furthest.max(gone);
            extends
        });
        Self { life }
    }

    fn history(&self, shot: &Range<Tick>) -> PuffHistory {
        PuffHistory::new(shot, |keep| {
            let before = self.life.partition_point(|&(_, gone)| gone < keep);
            self.life.get(before).map(|&(birth, _)| birth)
        })
    }

    /// The fixed steps whose wind a visible grain can read from the baked history.
    pub fn steps_at(&self, shot: &Range<Tick>, tick: Tick) -> Option<Range<Tick>> {
        let i = self.life.partition_point(|&(_, gone)| gone <= tick.0);
        let &(born, _) = self.life.get(i)?;
        if born >= tick.0 {
            return None;
        }
        let j = self.life.partition_point(|&(born, _)| born < tick.0);
        let gone = self.life[j - 1].1;
        let history = self.history(shot);
        let first = (born.div_euclid(STEP) * STEP).max(history.first);
        // The cubic interpolator reads the following saved point and its following tangent.
        let last = (tick.0.div_euclid(SAVED_STEP) * SAVED_STEP + 2 * SAVED_STEP)
            .min(history.last).min(round_up(gone, STEP));
        (first < last).then_some(Tick(first)..Tick(last))
    }
}

struct PuffHistory {
    keep: i64,
    last: i64,
    first: i64,
}

impl PuffHistory {
    fn new(shot: &Range<Tick>, earliest: impl FnOnce(i64) -> Option<i64>) -> Self {
        let keep = shot.start.0.div_euclid(SAVED_STEP) * SAVED_STEP;
        let last = round_up(shot.end.0, SAVED_STEP);
        let first = earliest(keep).unwrap_or(keep).min(keep).div_euclid(STEP) * STEP;
        Self { keep, last, first }
    }
}

fn grain_lifetime(born: i32, lasts: f32, asks: BakePuff) -> (i64, i64) {
    let birth = i64::from(asks.at) + i64::from(born);
    let life = (asks.life as f32 * lasts) as i64;
    (birth, birth.saturating_add(life))
}

fn round_up(tick: i64, step: i64) -> i64 {
    tick.div_euclid(step) * step + if tick.rem_euclid(step) != 0 { step } else { 0 }
}

/// The fixed wind inputs for a puff bake or a frame reading its saved positions.
pub fn puff_step_sources(
    field: &Field, ticks: Range<Tick>,
) -> impl Iterator<Item = (Tick, impl Iterator<Item = VortexSample> + '_)> + '_ {
    (ticks.start.0..ticks.end.0).step_by(STEP as usize).map(|tick| {
        (Tick(tick), field.source_samples(seconds(tick)))
    })
}

/// The wind-driven puff lifetimes in the same graph chain used by the card mover.
pub fn puff_windows(table: &Table, graph: &crate::Graph, strikes: &Strikes) -> Result<Vec<PuffWindows>, Error> {
    let nodes = graph.chain()?;
    let mut windows = Vec::new();
    for node in nodes.into_iter().filter(|node| node.operator.as_str() == "puff" && inherits(node)) {
        let asks = BakePuff::for_operator(&crate::puff::operator(), node, strikes)?;
        if asks.carry == 0.0 {
            continue;
        }
        let (Some(born), Some(lasts)) = (table.i32s("born"), table.f32s("lasts")) else {
            return Err(refused("a puff needs birth and lifetime columns"));
        };
        windows.push(PuffWindows::new(born.iter().copied().zip(lasts.iter().copied()), asks));
    }
    Ok(windows)
}

#[derive(Clone)]
pub(crate) struct Kept {
    pub positions: Buffer,
    pub layout: [u32; 4],
}

pub(crate) struct Histories {
    windows: Vec<(i32, f32)>,
    shots: Mutex<BTreeMap<(Tick, Tick), Kept>>,
}

impl Histories {
    pub(crate) fn new(born: &[i32], lasts: &[f32]) -> Self {
        Self {
            windows: born.iter().copied().zip(lasts.iter().copied()).collect(),
            shots: Mutex::default(),
        }
    }

    pub(crate) fn get(&self, at: &At<'_>, rest: &Buffer, columns: [&Buffer; 3],
                      mut asks: BakePuff, input_first: u32) -> Result<Option<Kept>, Error> {
        let Some(kernel) = at.bake else { return Ok(None) };
        if asks.carry == 0.0 { return Ok(None); }
        let key = (at.shot.start, at.shot.end);
        let mut shots = self.shots.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(kept) = shots.get(&key) { return Ok(Some(kept.clone())); }

        let PuffHistory { keep, last, first } = PuffHistory::new(&at.shot, |keep| {
            self.windows.iter().filter_map(|&(born, lasts)| {
                let (birth, death) = grain_lifetime(born, lasts, asks);
                (birth < keep && death >= keep).then_some(birth)
            }).min()
        });
        let (samples, steps) = ((last - keep) / SAVED_STEP + 1, (last - first) / STEP + 1);
        let (Ok(keep), Ok(first)) = (i32::try_from(keep), i32::try_from(first)) else {
            return Err(refused("the puff history begins outside the card's film clock"));
        };
        if steps <= 0 || steps > MAX_STEPS || samples <= 0 {
            return Err(refused("the puff history has too many fixed steps"));
        }
        let rows = self.windows.len() as u32;
        let stride = u64::from(rows) * 16;
        let bytes = u64::from(rows) * 8 * samples as u64;
        if bytes > MAX_BYTES {
            return Err(refused("the puff history exceeds 128 MiB"));
        }
        if shots.values().map(|kept| kept.positions.size()).sum::<u64>() + bytes > MAX_BYTES {
            shots.clear();
        }
        let device = &at.air.device;
        let make = |name, bytes| device.buffer(name, bytes, Memory::Device).map_err(translate);
        let positions = make("puff history", bytes)?;
        let offset = make("puff offset", stride)?;
        let velocity = make("puff velocity", stride)?;
        asks.keep = keep;
        asks.rows = rows;
        asks.input_first = input_first;
        let mut runner = Runner::new(device);
        // Cap the number of particle steps submitted at once.
        let chunk = (2_000_000 / i64::from(rows)).clamp(1, 32);
        for advance in (0..steps).step_by(chunk as usize) {
            let mut passes = Passes::new("wind puff history");
            let offset = passes.buffer(&offset);
            let velocity = passes.buffer(&velocity);
            if advance == 0 {
                passes.fill(offset, 0);
                passes.fill(velocity, 0);
            }
            asks.start = i32::try_from(i64::from(first) + advance * STEP).map_err(|_| refused("puff history tick exceeds the card clock"))?;
            asks.steps = (steps - advance).min(chunk) as u32;
            let start = Tick(i64::from(asks.start));
            let end = start + Tick(i64::from(asks.steps) * STEP);
            let sources: Vec<_> = puff_step_sources(&at.air.field, start..end)
                .flat_map(|(_, sources)| sources).collect();
            let source = passes.temp_buffer("wind sources in steps", std::mem::size_of_val(sources.as_slice()) as u64);
            passes.upload(source, &sources);
            let spans = passes.buffer(&at.air.spans);
            let rest = passes.buffer(rest);
            let history = passes.buffer(&positions);
            let [born, lasts, thrown] = columns.map(|buffer| passes.buffer(buffer));
            let pass = passes.pass("advect puff", kernel)
                .constants("bake", &asks).constants("airClock", &at.air.clock)
                .read("airSpans", spans).read("airSources", source).read("rest", rest)
                .read("born", born).read("lasts", lasts).read("thrown", thrown)
                .update("placeOffset", offset).update("driftVelocity", velocity);
            // The first pass establishes the persistent resource. Following
            // passes write disjoint rows of the time dimension.
            if advance == 0 { pass.write("history", history) } else { pass.update("history", history) }
                .threads([rows, 1, 1]);
            runner.run(passes).map_err(translate)?;
        }
        let kept = Kept { positions, layout: [keep as u32, rows, samples as u32, 0] };
        shots.insert(key, kept.clone());
        Ok(Some(kept))
    }
}
