//! Values of single pieces that a film adds, on their way to the looks: heat, soot, age.
//!
//! A value is a column of the table that the engine does not know, or it is written by an operator of the film, then
//! for each time sample anew. A look of the film asks for `heat` with `piece_heat(hit)` ([`crate::shaders::names`]).
//! `Hit` carries nothing of it: the row that is in it finds the value in a buffer of its own. There is one buffer for
//! each value that an operator writes, and in a film with a surface shader of its own for each that the pieces have.

use crate::error::of_card;
use crate::parts::{Film, World};
use rendom_core::attribute::{COPY_STATIC, Kind, PIECE_MOVING, PIECE_STATIC, POINT_MOVING};
use rendom_core::{Error, Name, Table};
use rendom_gpu::{Buffer, Device};
use rendom_graph::{BufferId, Graph as Passes};
use rendom_motion::evaluate::engine_operators;
use rendom_motion::{Graph, Operator};
use rendom_scene::{Build, Object, Scene};
use std::collections::{BTreeMap, BTreeSet};

/// Begins the names of the buffers in shaders.
const PREFIX: &str = "piece_values_";

/// The buffer with the row of each copy, counted among copies: the value of a body in a copy is that of the copy. It
/// goes the way of the values, and no value can have its name, because names begin with a letter.
pub const COPY_ROWS: &str = "piece_values__copy_rows";

/// The name of the buffer behind `piece_heat(hit)`.
pub fn buffer_name(name: &Name) -> String {
    format!("{PREFIX}{}", word(name))
}

/// `heat.left` as a part of a name in Slang.
pub fn word(name: &Name) -> String {
    name.as_str().replace('.', "_")
}

/// Attributes beside place, turn and size that a graph writes for its pieces: with operators of the film, and with those
/// of the engine, as the wind writes the lean of copies.
pub fn written(graph: &Graph, operators: &[Operator]) -> BTreeMap<Name, Kind> {
    let engine = engine_operators();
    let used = operators.iter().chain(&engine).filter(|operator| {
        graph
            .nodes
            .iter()
            .any(|node| node.operator == operator.name)
    });
    let ports = used.flat_map(|operator| &operator.writes);
    ports
        .filter(|port| {
            let engine = [PIECE_MOVING, PIECE_STATIC, POINT_MOVING].into_iter().flatten();
            !engine.clone().any(|(name, _)| *name == port.name.as_str())
        })
        .map(|port| (port.name.clone(), port.kind))
        .collect()
}

/// The values of the pieces of one object: columns that the engine does not know, and what operators of the film write.
/// A column such as `spin`, which only tells an operator of the engine how to move, is none.
pub fn of_object(scene: &Scene, object: &Object) -> Vec<(Name, Kind)> {
    let (table, graph) = match &object.build {
        Build::Solid { extra, operators }
        | Build::Letters {
            extra, operators, ..
        }
        | Build::Mesh {
            extra, operators, ..
        }
        | Build::Field {
            extra, operators, ..
        } => (extra, operators),
        Build::Pieces {
            table, operators, ..
        }
        | Build::Copies {
            table, operators, ..
        } => (table, operators),
        _ => return Vec::new(),
    };
    let copies = matches!(object.build, Build::Copies { .. });
    let operators = engine_operators();
    let engine = |name: &Name| {
        let mut reads = operators.iter().flat_map(|operator| &operator.reads);
        PIECE_STATIC.iter().any(|(own, _)| *own == name.as_str())
            || (copies && COPY_STATIC.iter().any(|(own, _)| *own == name.as_str()))
            || reads.any(|port| port.name == *name)
    };
    let columns = table.columns.iter();
    let mut found: Vec<(Name, Kind)> = columns
        .filter(|(name, _)| !engine(name) && !name.is_member())
        .map(|(name, column)| (name.clone(), column.kind()))
        .collect();
    for value in written(graph, &scene.film.operators) {
        if !found.contains(&value) {
            found.push(value);
        }
    }
    found
}

/// Every value a look can ask for: those of all pieces of the film. A name that stands for two types, in two objects,
/// is left out, because no function could give both.
pub fn known(scene: &Scene) -> BTreeMap<Name, Kind> {
    let mut found: BTreeMap<Name, Option<Kind>> = BTreeMap::new();
    let mut add = |name: &Name, kind: Kind| {
        let old = found.entry(name.clone()).or_insert(Some(kind));
        if *old != Some(kind) {
            *old = None;
        }
    };
    for object in &scene.objects {
        for (name, kind) in of_object(scene, object) {
            add(&name, kind);
        }
    }
    let found = found.into_iter();
    found
        .filter_map(|(name, kind)| Some((name, kind?)))
        .collect()
}

/// A value in Slang.
pub fn slang(kind: Kind) -> &'static str {
    match kind {
        Kind::U32 => "uint",
        Kind::I32 => "int",
        Kind::F32 => "float",
        Kind::Vec3 => "float3",
        Kind::Vec4 | Kind::Turn => "float4",
    }
}

/// One value inside a frame.
#[derive(Debug, Clone)]
pub struct Value {
    /// Its name.
    pub name: Name,
    /// Its type.
    pub kind: Kind,
    /// One for each row of the joined pieces. Movers write into the rows of their own object and no others.
    pub buffer: BufferId,
}

/// The buffers of a film. A row whose object lacks the value holds 0.
pub struct Values {
    all: Vec<(Name, Kind, Buffer)>,
    copy_rows: Option<Buffer>,
}

impl Values {
    /// Makes a buffer for each value that an operator writes or a look reads. `asked` are the names of the buffers
    /// that the compiled looks want.
    pub fn new(
        gpu: &Device,
        film: Film,
        world: &World,
        asked: &BTreeSet<String>,
    ) -> Result<Self, Error> {
        let operators = &film.scene.film.operators;
        let mut wanted: BTreeSet<(Name, &'static str)> = BTreeSet::new();
        let mut kinds: Vec<(Name, Kind)> = Vec::new();
        let groups = world.groups.iter();
        let written = groups.flat_map(|group| written(&group.graph, operators));
        let read = known(film.scene).into_iter();
        let read = read.filter(|(name, _)| asked.contains(&buffer_name(name)));
        for (name, kind) in written.chain(read) {
            // two objects may write one name in two types, as long as no look reads it
            if wanted.insert((name.clone(), slang(kind))) {
                kinds.push((name, kind));
            }
        }
        let all = kinds.into_iter().map(|(name, kind)| {
            let mut bytes = vec![0_u8; kind.bytes() * world.rows as usize];
            for group in &world.groups {
                if let Some(column) = of_kind(&group.table, &name, kind) {
                    let first = kind.bytes() * group.first as usize;
                    bytes[first..first + column.len()].copy_from_slice(column);
                }
            }

            let buffer = gpu.upload(&buffer_name(&name), &bytes).map_err(of_card)?;
            Ok((name, kind, buffer))
        });
        let copies = world.groups.iter().filter(|group| group.copies);
        let rows = copies.flat_map(|group| group.first..group.first + group.table.rows() as u32);
        let rows = asked
            .contains(COPY_ROWS)
            .then(|| rows.collect::<Vec<u32>>());
        let rows = rows.map(|rows| gpu.upload(COPY_ROWS, &rows).map_err(of_card));
        Ok(Self {
            all: all.collect::<Result<_, Error>>()?,
            copy_rows: rows.transpose()?,
        })
    }

    /// The buffers inside the graph of a frame.
    pub fn bind(&self, passes: &mut Passes) -> Vec<Value> {
        let all = self.all.iter();
        all.map(|(name, kind, buffer)| Value {
            name: name.clone(),
            kind: *kind,
            buffer: passes.buffer(buffer),
        })
        .collect()
    }

    /// [`COPY_ROWS`], if a look asks for it.
    pub fn copy_rows(&self, passes: &mut Passes) -> Option<BufferId> {
        self.copy_rows.as_ref().map(|buffer| passes.buffer(buffer))
    }

    /// What they take on the card.
    pub fn bytes(&self) -> u64 {
        self.all.iter().map(|(_, _, buffer)| buffer.size()).sum()
    }
}

fn of_kind<'a>(table: &'a Table, name: &Name, kind: Kind) -> Option<&'a [u8]> {
    let column = table.columns.get(name)?;
    (column.kind() == kind).then(|| column.bytes())
}
