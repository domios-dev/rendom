//! The one motion with a history: pieces that collide and pile up.
//!
//! The operator only says when it begins and how the pieces behave. Where they are after `at` is
//! calculated once by `rendom-sim` and stored; whoever asks for such a moment hands the stored
//! places in ([`Stored`]), or is refused. Up to `at`, that tick included, the nodes before it move
//! the pieces.

use crate::evaluate::{Needs, Step, Ticks, Window};
use crate::operator::{Graph, Node, Operator, ParameterKind as P, Port};
use rendom_core::attribute::{Kind, PIECE_MOVING};
use rendom_core::math::{Turn, Vec3};
use rendom_core::{Error, Failure, Knob, Name, Strikes, Tick};
use std::sync::Arc;

/// The name of the operator.
pub const SIMULATE: &str = "simulate";

/// Where the pieces of one object are at one moment, row by row.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Places {
    /// Place of each piece in the world.
    pub place: Vec<Vec3>,
    /// Its turn.
    pub turn: Vec<Turn>,
}

/// The stored result of a simulation for one object. The same question has always the same answer.
pub trait Stored: std::fmt::Debug + Send + Sync {
    /// The pieces at a tick of the film.
    fn places(&self, tick: Tick) -> Result<Arc<Places>, Error>;
}

/// How the pieces of a simulation behave. Metres and seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fall {
    /// The moment it begins.
    pub at: Tick,
    /// How long it is calculated; 0: until everything rests.
    pub seconds: Tick,
    /// Share of the speed a piece keeps when it hits.
    pub bounce: f32,
    /// Friction.
    pub grip: f32,
    /// How fast the blow at the beginning throws what lies next to it.
    pub burst: f32,
    /// The side of the foot where it sits, seen from above: 0 is along x, 90 along y.
    pub from: f32,
    /// How strongly neighbours hold together: 0 not at all, 1 in large pieces.
    pub mortar: f32,
    /// Pull downward.
    pub gravity: f32,
}

/// Simulate: from `at` on the pieces fall, hit each other and what stands in the way, and pile up.
pub fn operator() -> Operator {
    Operator::engine(
        SIMULATE,
        "From \"at\" on the pieces fall, collide and pile up; always the last node; needs `rendom bake`",
        &[("place", Kind::Vec3), ("turn", Kind::Turn)],
        &[("place", Kind::Vec3), ("turn", Kind::Turn)],
        &[
            (
                P::Time,
                Knob::moment("at", "the moment the pieces come loose"),
            ),
            (
                P::Span,
                Knob::number(
                    "seconds",
                    "s",
                    [0.0, 60.0],
                    0.0,
                    "how long they may move, then they stand still; 0: until everything rests, at most 20 s",
                ),
            ),
            (
                P::Number,
                Knob::number(
                    "burst",
                    "m/s",
                    [0.0, 30.0],
                    0.0,
                    "how hard a blow at one side of the foot throws what is near; the rest comes down after, to that side; 0: they only drop, and a good wall stays up",
                ),
            ),
            (
                P::Number,
                Knob::number(
                    "from",
                    "degrees",
                    [0.0, 360.0],
                    0.0,
                    "the side of the foot that is blown out, and to which it falls, seen from above: 0 along x, 90 along y",
                ),
            ),
            (
                P::Number,
                Knob::number(
                    "mortar",
                    "",
                    [0.0, 1.0],
                    0.0,
                    "how it breaks: 0 loose stones, 0.5 breaks into lumps, 1 falls in large pieces",
                ),
            ),
            (
                P::Number,
                Knob::number(
                    "bounce",
                    "share",
                    [0.0, 0.9],
                    0.1,
                    "how far they jump after a hit: 0 dead like wet clay, 0.1 stone, 0.6 rubber",
                ),
            ),
            (
                P::Number,
                Knob::number(
                    "grip",
                    "",
                    [0.0, 1.5],
                    0.6,
                    "how steep the pile is: 0 slides flat like ice, 0.6 stone, 1.2 a high rough heap",
                ),
            ),
            (
                P::Number,
                Knob::number(
                    "gravity",
                    "m/s2",
                    [0.0, 30.0],
                    9.81,
                    "how fast they fall: 9.81 as on earth, less looks larger and slower",
                )
                .fine(),
            ),
        ],
    )
}

pub(crate) fn step<'a>(needs: &Needs<'a>) -> Result<Step<'a>, Error> {
    let after = Window {
        from: Ticks::at(i64::from(needs.tick("at")) + 1),
        ..Window::default()
    };
    // What comes after `at` is asked of the stored places, never of this.
    Ok(Step::new(after, |_, _, now, _| now))
}

/// The node of a graph that is simulated.
pub fn node(graph: &Graph) -> Option<&Node> {
    graph
        .nodes
        .iter()
        .find(|node| node.operator.as_str() == SIMULATE)
}

/// How the pieces of this graph fall, or `None` if nothing in it is simulated.
pub fn fall(graph: &Graph, strikes: &Strikes) -> Result<Option<Fall>, Error> {
    let Some(node) = node(graph) else {
        return Ok(None);
    };
    let set = operator().finish(node, strikes)?;
    let of = |name: &str| set[&Name::new(name).expect("a valid name")];
    let (tick, number) = (
        |name| Tick(i64::from(of(name).tick())),
        |name| of(name).number(),
    );
    Ok(Some(Fall {
        at: tick("at"),
        seconds: tick("seconds"),
        bounce: number("bounce"),
        grip: number("grip"),
        burst: number("burst"),
        from: number("from"),
        mortar: number("mortar"),
        gravity: number("gravity"),
    }))
}

/// The same motion without its simulation: what brings the pieces to where they come loose.
pub fn before(graph: &Graph) -> Graph {
    let others = graph.nodes.iter();
    Graph {
        nodes: others
            .filter(|node| node.operator.as_str() != SIMULATE)
            .cloned()
            .collect(),
    }
}

/// The same motion without the operators of the film that move nothing and only write values, such as heat. What is
/// left says where the pieces are. `film` are the operators of the film.
pub fn moving(graph: &Graph, film: &[Operator]) -> Graph {
    let idle = |node: &Node| {
        let own = film.iter().find(|operator| operator.name == node.operator);
        own.is_some_and(|own| {
            let moves = |port: &Port| {
                PIECE_MOVING
                    .iter()
                    .any(|(name, _)| *name == port.name.as_str())
            };
            !own.writes.iter().any(moves)
        })
    };
    let mut left = graph.clone();
    while let Some(n) = left.nodes.iter().position(idle) {
        let gone = left.nodes.remove(n);
        for node in &mut left.nodes {
            // whoever took from it takes from what it took from
            node.inputs = node
                .inputs
                .iter()
                .flat_map(|input| match *input == gone.name {
                    true => gone.inputs.clone(),
                    false => vec![input.clone()],
                })
                .collect();
        }
    }
    left
}

/// Said to whoever asks for a moment after `at` without the stored places.
pub(crate) fn not_baked(tick: i64) -> Error {
    Error::new(
        Failure::Refused,
        "operator.not_baked",
        format!("the pieces are simulated at tick {tick}, and their places were not handed in"),
        "rendom bake --scene scene.json",
    )
}
