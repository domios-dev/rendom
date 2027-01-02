//! Motion on the graphics card: one generated shader for a whole graph.
//!
//! ```no_run
//! # use rendom_motion::card::*; use rendom_motion::Graph; use rendom_core::*;
//! # fn f(gpu: &rendom_gpu::Device, table: &Table, graph: &Graph, strikes: &Strikes, rest: &[PieceRest])
//! # -> Result<(), Box<dyn std::error::Error>> {
//! let mover = Mover::new(gpu, table, graph, &Film::default())?;
//! let mut kernels = rendom_graph::Kernels::new(gpu, rendom_shader::Compiler::new());
//! let kernel = kernels.add(mover.source().clone())?; // a mistake names the author's file and line
//! let rest = gpu.upload("rest", rest)?;
//! let now = gpu.buffer("now", 48 * mover.rows() as u64, rendom_gpu::Memory::Device)?;
//! // for each time sample:
//! let mut frame = rendom_graph::Graph::new("frame 40");
//! let to = Joined { rest: frame.buffer(&rest), now: frame.buffer(&now), rows: mover.rows(), first: 0, values: &[] };
//! mover.pass(&mut frame, kernels.get(kernel), &to, strikes, Tick(80_750), 0..mover.rows())?;
//! # Ok(()) }
//! ```
//!
//! # An operator of a film
//!
//! It is declared as an [`Operator`] in the scene, and its `file` holds one function. For
//! `"name": "tower.sway"` the engine writes the types `TowerSwayIn` and `TowerSwayOut`, with a field
//! for each attribute and parameter by its name (a dot becomes `_`), and the film writes:
//!
//! ```text
//! TowerSwayOut tower_sway(TowerSwayIn my)
//! {
//!     return { my.place + float3(my.amount * my.weight, 0, 0) };
//! }
//! ```
//!
//! `my` also has `tick`, `row` (in the table of the object) and `inputs`, the number of nodes it
//! takes from. A time arrives as a finished tick, a span as whole ticks. The distance between two
//! ticks does not always fit into `int`: write `int64_t(my.tick) - my.at`. `import motion;` and
//! `import random;` give what the engine's own operators use.

use crate::operator::{Finished, Graph, Node, Operator, Port, ident, pascal};
use crate::card_air::{self, At as AirAt, BakePuff, Histories};
use crate::{SLANG_FOLDER, evaluate::engine_operators, evaluate::small, simulate::SIMULATE};
use rendom_core::attribute::{Kind, PIECE_MOVING, PIECE_STATIC, POINT_MOVING, POINT_STATIC, Table};
use rendom_core::{Digest, Error, Failure, Name, Strikes, Tick};
use rendom_gpu::{Buffer, Device, Kernel};
use rendom_graph::BufferId;
use rendom_shader::{ShaderSource, line_mark};
use std::collections::BTreeSet;
use std::fmt::Write;
use std::ops::Range;
use std::path::Path;

/// Room for tick, rows and all parameters of a graph, in words of 4 bytes.
const WORDS: usize = 128;

/// The operators a film brings along.
#[derive(Debug, Clone, Copy)]
pub struct Film<'a> {
    /// Their declarations.
    pub operators: &'a [Operator],
    /// The folder their files are relative to.
    pub folder: &'a Path,
}

impl Default for Film<'_> {
    fn default() -> Self {
        Self {
            operators: &[],
            folder: Path::new("."),
        }
    }
}

/// The buffers of all objects joined in the order of their names, and where this object lies.
#[derive(Debug, Clone, Copy)]
pub struct Joined<'a> {
    /// `PieceRest` or `PointRest` of all rows.
    pub rest: BufferId,
    /// `PieceNow` or `PointNow` of all rows. When a pass writes only some of them the others keep
    /// what they have, so the buffer has to be filled before.
    pub now: BufferId,
    /// Rows of these buffers.
    pub rows: u32,
    /// The first row of this object.
    pub first: u32,
    /// One buffer for each of [`Mover::values`], in the same order, joined the same way.
    pub values: &'a [BufferId],
}

/// What the film's own distance field reads at a moment besides place and tick.
#[derive(Debug, Clone, Copy)]
pub struct FieldNow {
    /// Number of the frame.
    pub frame: u32,
    /// The buffer `film_values` with the tracks of this moment, if there is one.
    pub values: Option<BufferId>,
}

/// The motion of one object on the card.
pub struct Mover {
    source: ShaderSource,
    rows: u32,
    /// Columns only the operators need, under their names in the shader.
    columns: Vec<(String, Buffer)>,
    values: Vec<Port>,
    chain: Vec<(Node, Operator)>,
    asks_field: bool,
    wind: bool,
    puffs: Vec<(usize, Histories)>,
}

impl Mover {
    /// Checks the graph, writes its shader and uploads the columns the operators read. Times are
    /// not looked up here, so a moved strike needs no new mover.
    pub fn new(gpu: &Device, table: &Table, graph: &Graph, film: &Film) -> Result<Self, Error> {
        Self::make(gpu, table, graph, film, false)
    }

    pub fn new_windy(gpu: &Device, table: &Table, graph: &Graph, film: &Film) -> Result<Self, Error> {
        Self::make(gpu, table, graph, film, true)
    }

    fn make(gpu: &Device, table: &Table, graph: &Graph, film: &Film, scene_wind: bool) -> Result<Self, Error> {
        let mut operators = engine_operators();
        operators.extend_from_slice(film.operators);
        if let Some(error) = Error::all(graph.check(&operators, table)) {
            return Err(error);
        }
        let points = table.is_points();
        let wrong = if points {
            table.check_points()
        } else {
            table.check_pieces()
        };
        if let Some(error) = Error::all(wrong) {
            return Err(error);
        }
        let find = |node: &Node| operators.iter().find(|o| o.name == node.operator);
        let chain: Vec<(Node, Operator)> = graph
            .chain()?
            .into_iter()
            .filter_map(|node| Some((node.clone(), find(node)?.clone())))
            .collect();
        let wind = scene_wind && chain.iter().any(|(node, _)| card_air::inherits(node));
        let mut writer = Writer::new(table, points, &chain);
        writer.wind = wind;
        let text = writer.text(film)?;
        let columns = writer
            .columns
            .iter()
            .filter_map(|port| Some((port, table.column(port.name.as_str())?)))
            .map(|(port, column)| {
                let words: &[u32] = bytemuck::cast_slice(column.bytes());
                let words = if words.is_empty() { &[0; 4] } else { words };
                let name = format!("column_{}", ident(&port.name));
                let buffer = gpu.upload(&name, words).map_err(translate)?;
                Ok((name, buffer))
            })
            .collect::<Result<_, Error>>()?;
        let puffs = if wind {
            chain.iter().enumerate()
                .filter(|(_, (node, _))| node.operator.as_str() == "puff" && card_air::inherits(node))
                .map(|(i, _)| (i, Histories::new(
                    table.i32s("born").expect("checked puff birth"),
                    table.f32s("lasts").expect("checked puff lifetime"),
                ))).collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            source: source(text),
            rows: table.rows() as u32,
            columns,
            values: writer.values,
            asks_field: chain.iter().any(|(node, operator)| operator.asks_field(node)),
            chain,
            wind,
            puffs,
        })
    }

    /// The shader, for `rendom_graph::Kernels` or a compiler. The same graph gives the same.
    pub fn source(&self) -> &ShaderSource {
        &self.source
    }

    /// Does its shader need the distance function of the film? The caller adds it as the module `film_field` with
    /// `FIELD` 1, as `rendom_geometry::with_field` does, and calls [`Mover::pass_in_field`].
    pub fn asks_field(&self) -> bool {
        self.asks_field
    }

    pub fn asks_wind(&self) -> bool {
        self.wind
    }

    pub fn has_wind_puffs(&self) -> bool {
        !self.puffs.is_empty()
    }

    /// Number of pieces or points.
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// The attributes of the film that its operators write for each time sample.
    pub fn values(&self) -> &[Port] {
        &self.values
    }

    /// Bytes on the card that belong to this mover alone.
    pub fn bytes(&self) -> u64 {
        self.columns.iter().map(|(_, buffer)| buffer.size()).sum()
    }

    /// The last tick at which this mover knows the places. Afterwards they are read from the store
    /// of the simulation.
    pub fn simulated_at(&self, strikes: &Strikes) -> Result<Option<Tick>, Error> {
        let last = self.chain.last().filter(|(node, _)| node.operator.as_str() == SIMULATE);
        let Some((node, operator)) = last else {
            return Ok(None);
        };
        let set = operator.finish(node, strikes)?;
        Ok(Some(Tick(i64::from(set[&Name::new("at")?].tick()))))
    }

    /// Adds one pass that calculates the given rows of the object at a tick. For the pieces that
    /// have not landed these are `landed..rows`, with [`crate::Motion::landed`].
    #[track_caller]
    pub fn pass(
        &self,
        frame: &mut rendom_graph::Graph,
        kernel: &Kernel,
        to: &Joined,
        strikes: &Strikes,
        tick: Tick,
        rows: Range<u32>,
    ) -> Result<(), Error> {
        self.pass_in_field(frame, kernel, to, strikes, tick, rows, None)
    }

    /// The same for a graph that asks the film's field: [`Mover::asks_field`].
    #[allow(clippy::too_many_arguments)]
    #[track_caller]
    pub fn pass_in_field(
        &self,
        frame: &mut rendom_graph::Graph,
        kernel: &Kernel,
        to: &Joined,
        strikes: &Strikes,
        tick: Tick,
        rows: Range<u32>,
        field: Option<FieldNow>,
    ) -> Result<(), Error> {
        if !rows.is_empty() && self.simulated_at(strikes)?.is_some_and(|at| tick > at) {
            return Err(crate::simulate::not_baked(tick.0));
        }
        self.record(frame, kernel, to, strikes, tick, rows, field, None)
    }

    /// Points in the scene air. The packed rest records also feed the shot bake.
    pub fn pass_in_air(
        &self, frame: &mut rendom_graph::Graph, kernel: &Kernel, to: &Joined,
        strikes: &Strikes, tick: Tick, field: Option<FieldNow>, air: &AirAt<'_>, rest: Option<&Buffer>,
    ) -> Result<(), Error> {
        self.record(frame, kernel, to, strikes, tick, 0..self.rows, field, Some((air, rest)))
    }

    /// The same for all rows at a tick after [`Mover::simulated_at`]: the values the film's operators write are right
    /// then, the places are not. The stored ones have to be put over them.
    #[track_caller]
    pub fn values_pass(
        &self,
        frame: &mut rendom_graph::Graph,
        kernel: &Kernel,
        to: &Joined,
        strikes: &Strikes,
        tick: Tick,
        field: Option<FieldNow>,
    ) -> Result<(), Error> {
        self.record(frame, kernel, to, strikes, tick, 0..self.rows, field, None)
    }

    #[allow(clippy::too_many_arguments)]
    #[track_caller]
    fn record(
        &self,
        frame: &mut rendom_graph::Graph,
        kernel: &Kernel,
        to: &Joined,
        strikes: &Strikes,
        tick: Tick,
        rows: Range<u32>,
        field: Option<FieldNow>,
        air: Option<(&AirAt<'_>, Option<&Buffer>)>,
    ) -> Result<(), Error> {
        let frame_number = field.map_or(0, |field| field.frame);
        if self.asks_field && field.is_none() {
            return Err(Error::new(
                Failure::Engine,
                "operator.no_field",
                "an operator asks the film's distance field, and the pass got none",
                "give Mover::pass_in_field what the field reads",
            ));
        }
        let engine = |message: String, next: &str| {
            Error::new(Failure::Engine, "operator.rows", message, next)
        };
        let end = u64::from(to.first) + u64::from(self.rows);
        if rows.end > self.rows || end > u64::from(to.rows) {
            return Err(engine(
                format!(
                    "rows {rows:?} from row {} do not fit: the object has {}, the buffers {}",
                    to.first, self.rows, to.rows
                ),
                "ask for rows of the object, and give the row where it begins",
            ));
        }
        if to.values.len() != self.values.len() {
            return Err(engine(
                format!(
                    "{} buffers for {} attributes of the film",
                    to.values.len(),
                    self.values.len()
                ),
                "give one buffer for each of Mover::values",
            ));
        }
        if rows.is_empty() {
            return Ok(());
        }
        let count = rows.end - rows.start;
        let mut words = vec![small(tick)? as u32, to.first, rows.start, count, frame_number];
        for (node, operator) in &self.chain {
            for (name, value) in operator.finish(node, strikes)? {
                if matches!(operator.name.as_str(), "puff" | "drift") && name.as_str() == "carry"
                    && !(self.wind && card_air::inherits(node))
                {
                    continue;
                }
                match value {
                    Finished::Number(x) => words.push(x.to_bits()),
                    Finished::Vector(v) => words.extend(v.map(f32::to_bits)),
                    Finished::Tick(tick) => words.push(tick as u32),
                }
            }
        }
        let mut moment = [0_u32; WORDS];
        moment[..words.len()].copy_from_slice(&words);
        let columns: Vec<BufferId> = self.columns.iter().map(|(_, b)| frame.buffer(b)).collect();
        let air = if self.wind {
            let Some((air, rest)) = air else {
                return Err(engine("the motion graph asks for scene wind".into(), "supply the scene wind with pass_in_air"));
            };
            let spans = air.spans(frame);
            let mut histories = Vec::new();
            for (i, history) in &self.puffs {
                let (node, operator) = &self.chain[*i];
                let asks = BakePuff::for_operator(operator, node, strikes)?;
                let inputs = ["column_born", "column_lasts", "column_throw"]
                    .map(|name| &self.columns.iter().find(|(column, _)| column == name).expect("checked puff column").1);
                let (buffer, layout) = match history.get(air, rest.expect("puff rest buffer"), inputs, asks, to.first)? {
                    Some(kept) => (frame.buffer(&kept.positions), kept.layout),
                    None => (air.empty(frame), [0; 4]),
                };
                histories.push((*i, buffer, layout));
            }
            Some((air, spans, histories))
        } else {
            None
        };
        let mut pass = frame
            .pass("move", kernel)
            .constants("moment", &moment)
            .read("rest", to.rest);
        if let Some((air, spans, histories)) = air {
            pass = air.bind(pass, spans);
            for (i, buffer, layout) in histories {
                pass = pass.constants(&format!("airHistoryInfo{i}"), &layout)
                    .read(&format!("airHistory{i}"), buffer);
            }
        }
        for ((name, _), id) in self.columns.iter().zip(columns) {
            pass = pass.read(name, id);
        }
        if let Some(values) = field.and_then(|field| field.values)
            && kernel.layout().param("film_values").is_some()
        {
            pass = pass.read("film_values", values);
        }
        let all = count == to.rows;
        let values = self
            .values
            .iter()
            .map(|port| format!("value_{}", ident(&port.name)));
        let written = std::iter::once(("now".to_owned(), to.now));
        for (name, id) in written.chain(values.zip(to.values.iter().copied())) {
            pass = if all {
                pass.write(&name, id)
            } else {
                pass.update(&name, id)
            };
        }
        pass.threads([count, 1, 1]);
        Ok(())
    }
}

/// Copies the CPU-evaluated poses of simple keyed objects in one dispatch.
pub fn piece_pose_scatter() -> ShaderSource {
    source(r#"
import piece;

ConstantBuffer<uint4> count;
StructuredBuffer<PieceNow> poses;
RWStructuredBuffer<PieceNow> now;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= count.x) return;
    PieceNow pose = poses[id.x];
    now[pose.row] = pose;
}
"#.to_owned())
}

/// Expands one authored pose per copy group against the already resident rest rows.
pub fn copy_group_poses() -> ShaderSource {
    source(r#"
import piece;

struct GroupPose
{
    float3 place;
    uint endRow;
    float3 scale;
    uint pad0;
    float3 restPlace;
    uint pad1;
    float4 turn;
    float4 inverseRestTurn;
    float4 deltaTurn;
};

ConstantBuffer<uint4> tileCount;
StructuredBuffer<uint2> tiles;
StructuredBuffer<GroupPose> groups;
StructuredBuffer<PieceRest> rest;
RWStructuredBuffer<PieceNow> now;

// Match the operation order of the scalar pose path in rendom_core::math.
float3 poseCross(float3 a, float3 b)
{
    precise float3 result = float3(a.y * b.z - a.z * b.y,
                                   a.z * b.x - a.x * b.z,
                                   a.x * b.y - a.y * b.x);
    return result;
}

float3 poseRotate(float4 turn, float3 v)
{
    precise float3 t = poseCross(turn.xyz, v) * 2.0;
    precise float3 result = (v + t * turn.w) + poseCross(turn.xyz, t);
    return result;
}

float4 poseTurnAfter(float4 a, float4 b)
{
    precise float4 result = float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
    return result;
}

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint tileIndex = id.x / 256;
    if (tileIndex >= tileCount.x) return;
    uint2 tile = tiles[tileIndex];
    GroupPose pose = groups[tile.x];
    uint row = tile.y + id.x % 256;
    if (row >= pose.endRow) return;

    PieceRest piece = rest[row];
    precise float3 offset = piece.rest_place - pose.restPlace;
    precise float3 scaled = poseRotate(pose.inverseRestTurn, offset) * pose.scale;
    precise float3 place = pose.place + poseRotate(pose.turn, scaled);
    precise float3 size = piece.full_size * pose.scale;
    PieceNow result = { place, row, poseTurnAfter(pose.deltaTurn, piece.rest_turn), size, 0 };
    now[row] = result;
}
"#.to_owned())
}

/// The finished text as a shader that seems to lie with the operators of the engine, so they are found beside it.
fn source(text: String) -> ShaderSource {
    let name = Digest::of(text.as_bytes()).0[..6]
        .iter()
        .fold("motion-".to_owned(), |name, byte| {
            format!("{name}{byte:02x}")
        });
    ShaderSource::text(&format!("{SLANG_FOLDER}/{name}.slang"), text)
        .include_dir(SLANG_FOLDER)
        .include_dir(rendom_core::SLANG_FOLDER)
}

/// Puts the shader together.
struct Writer<'a> {
    points: bool,
    chain: &'a [(Node, Operator)],
    /// Columns of the table that are read but not part of the record at rest.
    columns: Vec<Port>,
    /// Attributes of the film that operators write.
    values: Vec<Port>,
    wind: bool,
}

impl<'a> Writer<'a> {
    fn new(table: &Table, points: bool, chain: &'a [(Node, Operator)]) -> Self {
        let mut writer = Self {
            points,
            chain,
            columns: vec![],
            values: vec![],
            wind: false,
        };
        let known = |port: &Port| in_record(points, port);
        let all = |ports: fn(&Operator) -> &Vec<Port>| {
            let mut seen = BTreeSet::new();
            let mut list: Vec<Port> = chain.iter().flat_map(|(_, o)| ports(o)).cloned().collect();
            list.retain(|port| !known(port) && seen.insert(port.name.clone()));
            list
        };
        writer.values = all(|operator| &operator.writes);
        writer.columns = all(|operator| &operator.reads);
        // A value that is written begins with the table's column, if there is one.
        for port in &writer.values {
            if !writer.columns.iter().any(|column| column.name == port.name) {
                writer.columns.push(port.clone());
            }
        }
        writer
            .columns
            .retain(|port| table.column(port.name.as_str()).is_some());
        writer
    }

    /// Where the shader finds an attribute.
    fn source(&self, name: &Name) -> String {
        let is = |list: &[(&str, Kind)]| list.iter().any(|(n, _)| *n == name.as_str());
        let field = ident(name);
        if is(self.moving()) {
            format!("now_{field}")
        } else if self.points && name.as_str() == "rest_radius" {
            "still.radius".into()
        } else if is(self.fixed()) && name.as_str() != "arrive" {
            format!("still.{field}")
        } else if self.values.iter().any(|port| port.name == *name) {
            format!("film_{field}")
        } else if !self.columns.iter().any(|port| port.name == *name) && name.as_str() == "reach" {
            match self.points {
                true => "now_radius".into(),
                false => "(0.5 * sqrt(now_size.x * now_size.x + now_size.y * now_size.y + now_size.z * now_size.z))".into(),
            }
        } else if !self.columns.iter().any(|port| port.name == *name) && name.as_str() == "attract_place" {
            "still.rest_place".into()
        } else {
            format!("column_{field}[row]")
        }
    }

    fn moving(&self) -> &'static [(&'static str, Kind)] {
        if self.points {
            POINT_MOVING
        } else {
            PIECE_MOVING
        }
    }

    fn fixed(&self) -> &'static [(&'static str, Kind)] {
        if self.points {
            POINT_STATIC
        } else {
            PIECE_STATIC
        }
    }

    fn text(&self, film: &Film) -> Result<String, Error> {
        let element = if self.points { "Point" } else { "Piece" };
        let mut constants =
            String::from("    int tick;\n    uint base;\n    uint first;\n    uint count;\n    uint frame;\n");
        let mut words = 5;
        let mut operators = String::new();
        if self.wind {
            operators.push_str(
                "#define POINT_AIR 1\nimport wind;\nimport point_air;\n\
                 ConstantBuffer<AirClock> airClock;\nStructuredBuffer<AirSpan> airSpans;\n\
                 StructuredBuffer<WindVortex> airSources;\n",
            );
        }
        let mut calls: Vec<String> = Vec::new();
        let (mut done, mut files) = (BTreeSet::new(), BTreeSet::new());
        for (i, (node, operator)) in self.chain.iter().enumerate() {
            let (function, types) = (ident(&operator.name), pascal(&operator.name));
            let ours = !film.operators.iter().any(|o| o.name == operator.name);
            let (file, there) = if ours {
                (operator.file.clone(), true)
            } else {
                let path = film.folder.join(&operator.file);
                let path = std::path::absolute(&path).unwrap_or(path);
                (path.to_string_lossy().replace('\\', "/"), path.is_file())
            };
            if !there {
                return Err(Error::new(
                    Failure::NotFound,
                    "operator.file_missing",
                    format!("the operator \"{}\" has no file {file}", operator.name),
                    "write the file, relative to the film's folder",
                ));
            }
            // A wrong name or type of the function shows in the author's file, line 1.
            let mark = match ours {
                true => line_mark(1, &format!("{SLANG_FOLDER}/{file}")),
                false => line_mark(1, &file),
            };
            if done.insert(operator.name.clone()) {
                write!(
                    operators,
                    "{mark}struct {types}In {{ int tick; uint row; uint inputs;"
                )
                .ok();
                for port in &operator.reads {
                    write!(operators, " {} {};", slang(port.kind), ident(&port.name)).ok();
                }
                for (name, kind) in &operator.parameters {
                    write!(operators, " {} {};", kind.slang(), ident(name)).ok();
                }
                write!(operators, " }}; struct {types}Out {{").ok();
                for port in &operator.writes {
                    write!(operators, " {} {};", slang(port.kind), ident(&port.name)).ok();
                }
                operators.push_str(" };\n");
                if files.insert(file.clone()) {
                    writeln!(operators, "#include \"{file}\"").ok();
                }
            }
            let mut call = String::new();
            write!(
                call,
                "{mark}{{ {types}In my; my.tick = tick; my.row = row; my.inputs = {};",
                node.inputs.len()
            )
            .ok();
            for port in &operator.reads {
                write!(
                    call,
                    " my.{} = {};",
                    ident(&port.name),
                    self.source(&port.name)
                )
                .ok();
            }
            for (name, kind) in &operator.parameters {
                if ours && matches!(function.as_str(), "puff" | "drift") && name.as_str() == "carry"
                    && !(self.wind && card_air::inherits(node))
                {
                    continue;
                }
                let field = ident(name);
                writeln!(constants, "    {} n{i}_{field};", kind.slang()).ok();
                words += kind.words();
                write!(call, " my.{field} = moment.n{i}_{field};").ok();
            }
            // it may ask what came in at another tick; another node is never asked twice, so it gets nothing
            let before = match (ours, function.as_str(), crate::follow::walks(node)) {
                (true, "follow", true) => format!(", Before{i}(row)"),
                (true, "follow", false) => ", Nothing()".into(),
                _ => String::new(),
            };
            if self.wind && ours && card_air::inherits(node) {
                match function.as_str() {
                    "drift" => write!(call, " {types}Out to = driftInAir(my, still.birth);").ok(),
                    "sway" => write!(call, " {types}Out to = swayInAir(my);").ok(),
                    "puff" => {
                        writeln!(operators, "{mark}StructuredBuffer<uint2> airHistory{i}; ConstantBuffer<AirHistory> airHistoryInfo{i};").ok();
                        write!(call, " {types}Out to = puffInAir(my, airHistory{i}, airHistoryInfo{i});").ok()
                    }
                    _ => unreachable!(),
                };
            } else {
                write!(call, " {types}Out to = {function}(my{before});").ok();
            }
            for port in &operator.writes {
                write!(
                    call,
                    " {} = to.{};",
                    self.source(&port.name),
                    ident(&port.name)
                )
                .ok();
            }
            call.push_str(" }\n");
            calls.push(call);
        }
        if words > WORDS {
            return Err(Error::new(
                Failure::Refused,
                "operator.too_many",
                format!("the graph has {words} words of parameters, {WORDS} fit"),
                "use fewer nodes, or put values that belong together into columns",
            ));
        }
        if words < WORDS {
            writeln!(constants, "    uint unused[{}];", WORDS - words).ok();
        }

        let back = line_mark(1, "the generated end of the motion shader");
        let mut inputs = String::new();
        for port in &self.columns {
            let (kind, name) = (slang(port.kind), ident(&port.name));
            writeln!(inputs, "StructuredBuffer<{kind}> column_{name};").ok();
        }
        let (mut begin, mut end) = (String::new(), String::new());
        for port in &self.values {
            let (kind, name) = (slang(port.kind), ident(&port.name));
            writeln!(inputs, "RWStructuredBuffer<{kind}> value_{name};").ok();
            let first = if self.columns.iter().any(|column| column.name == port.name) {
                format!("column_{name}[row]")
            } else {
                format!("{kind}(0)")
            };
            writeln!(begin, "    {kind} film_{name} = {first};").ok();
            writeln!(end, "    value_{name}[moment.base + row] = film_{name};").ok();
        }
        let (start, finish) = if self.points {
            (
                "    float3 now_place = still.rest_place;\n    float now_radius = still.radius;\n",
                "    if (moment.tick < still.birth) now_radius = 0.0;
    PointNow result = { now_place, now_radius };\n",
            )
        } else {
            (
                "    float3 now_place = still.rest_place;
    float4 now_turn = still.rest_turn;
    float3 now_size = still.full_size;\n",
                "    if (moment.tick < still.birth) now_size = float3(0.0);
    bool rests = all(asuint(now_place) == asuint(still.rest_place))
        && all(asuint(now_turn) == asuint(still.rest_turn))
        && all(asuint(now_size) == asuint(still.full_size));
    PieceNow result = { now_place, moment.base + row, now_turn, now_size, rests ? 1 : 0 };\n",
            )
        };
        // the graph up to a node that walks, as a function of the tick
        let mut before = String::new();
        for (i, (node, _)) in self.chain.iter().enumerate() {
            if crate::follow::walks(node) {
                writeln!(
                    before,
                    "struct Before{i} : IBefore\n{{\n    uint row;\n    __init(uint row) {{ this.row = row; }}\n    \
                     float3 place(int tick)\n    {{\n    {element}Rest still = rest[moment.base + row];\n\
                     {start}{begin}{}{back}    return now_place;\n    }}\n}};",
                    calls[..i].concat()
                )
                .ok();
            }
        }
        let calls = calls.concat();
        Ok(format!(
            "import piece;
// What a node that walks may ask: the place that came in, at any tick.
interface IBefore {{ float3 place(int tick); }};
struct Nothing : IBefore {{ float3 place(int tick) {{ return float3(0.0); }} }};
{operators}{back}struct Moment
{{
{constants}}};
ConstantBuffer<Moment> moment;
StructuredBuffer<{element}Rest> rest;
RWStructuredBuffer<{element}Now> now;
{inputs}
{before}
[shader(\"compute\")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{{
    if (id.x >= moment.count) return;
    uint row = moment.first + id.x;
    int tick = moment.tick;
    {element}Rest still = rest[moment.base + row];
{start}{begin}{calls}{back}{finish}{end}    now[moment.base + row] = result;
}}
"
        ))
    }
}

/// Is it part of the packed records?
fn in_record(points: bool, port: &Port) -> bool {
    let lists = if points {
        [POINT_STATIC, POINT_MOVING]
    } else {
        [PIECE_STATIC, PIECE_MOVING]
    };
    let mut known = lists.into_iter().flatten();
    port.name.as_str() != "arrive" && known.any(|(name, _)| *name == port.name.as_str())
}

fn slang(kind: Kind) -> &'static str {
    match kind {
        Kind::U32 => "uint",
        Kind::I32 => "int",
        Kind::F32 => "float",
        Kind::Vec3 => "float3",
        Kind::Vec4 | Kind::Turn => "float4",
    }
}

/// An error of the GPU crates in the form of this one, with file and line.
pub fn translate(error: rendom_shader::Error) -> Error {
    let ours = Error::new(Failure::Engine, error.code, error.message, error.next_step);
    match error.place {
        Some(place) => ours.at(place.file, place.line),
        None => ours,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_core::Column;

    const FIELD: &str = "module film_field;\nimport film;\n\
        public FieldPoint fieldAt(float3 place, FilmMoment moment)\n\
        { return { length(place) - 1.0 - 1e-6 * float(moment.tick), 7, place }; }\n";

    /// Writes and compiles, without a card.
    fn compile(table: &Table, nodes: &str) -> Result<(), String> {
        let graph: Graph = serde_json::from_str(nodes).unwrap();
        let operators = engine_operators();
        let faults = graph.check(&operators, table);
        assert!(faults.is_empty(), "{nodes}: {faults:?}");
        let find = |node: &Node| operators.iter().find(|o| o.name == node.operator);
        let chain: Vec<(Node, Operator)> = graph
            .chain()
            .unwrap()
            .into_iter()
            .map(|node| (node.clone(), find(node).unwrap().clone()))
            .collect();
        let mut source = source(
            Writer::new(table, table.is_points(), &chain)
                .text(&Film::default())
                .unwrap(),
        );
        if chain.iter().any(|(node, o)| o.asks_field(node)) {
            source = source
                .define("FIELD", 1)
                .with_file("film_field.slang", FIELD);
        }
        let done = rendom_shader::Compiler::new().compile(&source);
        done.map(|_| ()).map_err(|error| error.to_string())
    }

    #[test]
    fn follow_and_attract_compile_for_pieces_and_points_with_every_shape() {
        let table = Table::default()
            .with("id", Column::U32(vec![1]))
            .with("rest_place", Column::Vec3(vec![[0.0; 3]]));
        let pieces = table
            .clone()
            .with("full_size", Column::Vec3(vec![[1.0; 3]]));
        let points = table.with("rest_radius", Column::F32(vec![0.1]));
        let push = r#"{"name": "push", "operator": "noise"}"#;
        for table in [pieces, points] {
            for shape in ["ball", "film"] {
                compile(&table, &format!(
                    r#"[{push}, {{"name": "a", "operator": "follow", "inputs": ["push"], "set": {{"at": 1, "shape": "{shape}"}}}},
                        {{"name": "b", "operator": "attract", "inputs": ["a"], "set": {{"at": 1, "to": "{shape}"}}}},
                        {{"name": "c", "operator": "follow", "inputs": ["b"], "set": {{"at": 1, "way": "clear", "shape": "{shape}"}}}}]"#
                ))
                .unwrap_or_else(|error| panic!("{shape}: {error}"));
            }
        }
    }
}
