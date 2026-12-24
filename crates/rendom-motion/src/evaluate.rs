//! The plain, slow way through a graph, on the processor.

use crate::arrival::{self, Arrival, Start, arrival};
use crate::operator::{Graph, Node, Operator, Value};
use rendom_core::{Error, Failure, Name, ObjectId, PieceNow, Strikes, Table, Tick};

/// The operators of the engine. A film adds its own to this list.
pub fn engine_operators() -> Vec<Operator> {
    vec![arrival::operator()]
}

/// All pieces of an object at a tick, in the order of the table. A pure function: no other
/// tick is needed.
pub fn pieces_at(
    table: &Table,
    object: ObjectId,
    graph: &Graph,
    strikes: &Strikes,
    tick: Tick,
) -> Result<Vec<PieceNow>, Error> {
    let rest = table.pieces(object)?;
    let tick = small(tick)?;
    let Some(node) = only_node(graph)? else {
        return Ok(rest
            .iter()
            .enumerate()
            .map(|(row, piece)| {
                let mut now = piece.resting(row as u32);
                if tick < piece.birth {
                    (now.size, now.at_rest) = ([0.0; 3], 0);
                }
                now
            })
            .collect());
    };
    if let Some(error) = Error::all(graph.check(&engine_operators(), table)) {
        return Err(error);
    }
    let with = arrival_of(node, strikes)?;
    let places = table.vec3s("start_place").unwrap_or_default();
    let spins = table.vec3s("spin").unwrap_or_default();
    let lifts = table.f32s("lift").unwrap_or_default();
    let arrive = table.i32s("arrive").unwrap_or_default();
    Ok(rest
        .iter()
        .enumerate()
        .map(|(row, piece)| {
            let start = Start {
                start_place: places[row],
                spin: spins[row],
                lift: lifts[row],
                arrive: arrive[row],
            };
            arrival(piece, row as u32, &start, &with, tick)
        })
        .collect())
}

/// How many rows from the top of the table stand still at rest from `open` on, as far as the
/// graph says. The geometry keeps them in its second ray structure. It follows from film time
/// alone.
pub fn landed_rows(
    table: &Table,
    graph: &Graph,
    strikes: &Strikes,
    open: Tick,
) -> Result<usize, Error> {
    let births = table.i32s("birth").unwrap_or_default();
    let open = small(open)?;
    let born = births.iter().take_while(|birth| **birth <= open).count();
    let born = if births.is_empty() {
        table.rows()
    } else {
        born
    };
    let Some(node) = only_node(graph)? else {
        return Ok(born);
    };
    let land = arrival_of(node, strikes)?.land;
    let arrive = table.i32s("arrive").unwrap_or_default();
    Ok(born.min(arrive.partition_point(|a| i64::from(land) + i64::from(*a) <= i64::from(open))))
}

/// The one node this version can calculate.
fn only_node(graph: &Graph) -> Result<Option<&Node>, Error> {
    match graph.nodes.as_slice() {
        [] => Ok(None),
        [node] if node.operator.as_str() == "arrival" => Ok(Some(node)),
        nodes => Err(Error::new(
            Failure::Engine,
            "operator.no_cpu_version",
            format!(
                "no processor version for the graph that ends in \"{}\"",
                nodes[nodes.len() - 1].name
            ),
            "use one arrival, or draw this object on the card",
        )),
    }
}

fn arrival_of(node: &Node, strikes: &Strikes) -> Result<Arrival, Error> {
    let wrong = |name: &str| {
        Error::new(
            Failure::Refused,
            "operator.parameter",
            format!("\"{}\" needs a good \"{name}\"", node.name),
            "land: a strike or seconds; flight: seconds above 0; power: above 0",
        )
    };
    let get = |name: &str| node.set.get(&Name::new(name).expect("a valid name"));
    let above_zero = |name: &str| match get(name) {
        Some(Value::Number(x)) if x.is_finite() && *x > 0.0 => Ok(*x),
        _ => Err(wrong(name)),
    };
    let land = match get("land") {
        Some(Value::Time(when)) => when.resolve(strikes)?,
        Some(Value::Number(seconds)) => Tick::from_seconds(*seconds),
        _ => return Err(wrong("land")),
    };
    let flight = small(Tick::from_seconds(above_zero("flight")?))?;
    if flight == 0 {
        return Err(wrong("flight"));
    }
    Ok(Arrival {
        land: small(land)?,
        flight,
        power: above_zero("power")? as f32,
    })
}

/// Ticks on the card have 32 bits, enough for twelve hours.
fn small(tick: Tick) -> Result<i32, Error> {
    i32::try_from(tick.0).map_err(|_| {
        Error::new(
            Failure::Refused,
            "clock.outside",
            format!("tick {} is more than twelve hours from the start", tick.0),
            "rendom clock show",
        )
    })
}
