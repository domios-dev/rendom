//! What an operator says about itself, and how operators are joined.

use rendom_core::attribute::{Kind, PIECE_MOVING, PIECE_STATIC, POINT_MOVING, POINT_STATIC, Table};
use rendom_core::{Error, Failure, Name, When};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// An attribute an operator reads or writes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Port {
    /// Name of the attribute.
    pub name: Name,
    /// Its type.
    pub kind: Kind,
}

/// The type of a parameter of an operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParameterKind {
    /// A number; its unit stands in the operator's description.
    Number,
    /// Three numbers.
    Vector,
    /// A moment: a strike with seconds added. The shader gets the finished tick.
    Time,
}

/// What an operator declares. The function itself is written in Slang and is a pure function
/// of the tick, the attributes it reads and its parameters: no memory, no other element.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Operator {
    /// Stable name. It never changes, because scene files and a later node view hold on to it.
    pub name: Name,
    /// One sentence for the author, with the unit of each parameter.
    pub about: String,
    /// The Slang file. A film's file is relative to the film's folder.
    pub file: String,
    /// Attributes it reads.
    pub reads: Vec<Port>,
    /// Attributes it writes: moving ones only.
    pub writes: Vec<Port>,
    /// Its parameters. A node must set every one.
    pub parameters: BTreeMap<Name, ParameterKind>,
}

/// The value of a parameter in a node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Value {
    /// A number.
    Number(f64),
    /// Three numbers.
    Vector([f32; 3]),
    /// A strike with seconds added, as text. Plain seconds are read as [`Value::Number`].
    Time(When),
}

/// One use of an operator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Node {
    /// Stable name of this node in its graph.
    pub name: Name,
    /// Name of the operator.
    pub operator: Name,
    /// Nodes whose elements it takes. Empty: the resting elements of the object. They must
    /// stand earlier in the list, so a circle cannot be written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<Name>,
    /// Its parameters.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub set: BTreeMap<Name, Value>,
}

/// Operators joined into a motion. The last node is the result; an empty graph leaves every
/// element at rest.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Graph {
    /// The nodes, each after those it takes from.
    pub nodes: Vec<Node>,
}

fn refused(code: &str, message: String, next: &str) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

impl Operator {
    /// Everything that is wrong with the declaration itself. A static attribute of the engine
    /// can never be written: anchor, pattern offset and full size stay as they are.
    pub fn check(&self) -> Vec<Error> {
        let known = |list: &[(&str, Kind)], port: &Port| {
            list.iter().any(|(name, _)| *name == port.name.as_str())
        };
        let mut errors = Vec::new();
        for port in &self.writes {
            let moving = known(PIECE_MOVING, port) || known(POINT_MOVING, port);
            if !moving && (known(PIECE_STATIC, port) || known(POINT_STATIC, port)) {
                errors.push(refused(
                    "operator.writes_static",
                    format!(
                        "\"{}\" wants to write \"{}\", which never changes",
                        self.name, port.name
                    ),
                    "write place, turn, size, radius or an attribute of the film",
                ));
            }
        }
        for port in self.reads.iter().chain(&self.writes) {
            let mut lists = [PIECE_STATIC, PIECE_MOVING, POINT_STATIC, POINT_MOVING]
                .into_iter()
                .flatten();
            if let Some((_, kind)) = lists.find(|(name, _)| *name == port.name.as_str())
                && *kind != port.kind
            {
                errors.push(refused(
                    "operator.kind",
                    format!(
                        "\"{}\" declares \"{}\" as {:?}, it is {kind:?}",
                        self.name, port.name, port.kind
                    ),
                    "declare the attribute with its own type",
                ));
            }
        }
        errors
    }
}

impl Graph {
    /// Everything that is wrong with the graph for this table and these operators.
    pub fn check(&self, operators: &[Operator], table: &Table) -> Vec<Error> {
        let mut errors: Vec<Error> = operators.iter().flat_map(Operator::check).collect();
        for (i, node) in self.nodes.iter().enumerate() {
            let before = &self.nodes[..i];
            if before.iter().any(|other| other.name == node.name) {
                errors.push(refused(
                    "operator.node_twice",
                    format!("two nodes are called \"{}\"", node.name),
                    "give each node of the graph its own name",
                ));
            }
            for input in &node.inputs {
                if !before.iter().any(|other| other.name == *input) {
                    errors.push(refused(
                        "operator.input",
                        format!(
                            "\"{}\" takes from \"{input}\", which does not stand before it",
                            node.name
                        ),
                        "name an earlier node, or move this one down",
                    ));
                }
            }
            let Some(operator) = operators.iter().find(|o| o.name == node.operator) else {
                let known: Vec<&str> = operators.iter().map(|o| o.name.as_str()).collect();
                errors.push(refused(
                    "operator.unknown",
                    format!(
                        "no operator \"{}\"; known: {}",
                        node.operator,
                        known.join(", ")
                    ),
                    "use a known operator or declare it under \"film\"",
                ));
                continue;
            };
            errors.extend(parameters(node, operator));
            for port in &operator.reads {
                let name = port.name.as_str();
                let own = PIECE_STATIC
                    .iter()
                    .chain(PIECE_MOVING)
                    .chain(POINT_STATIC)
                    .chain(POINT_MOVING);
                let given = own.clone().any(|(n, _)| *n == name) && name != "arrive"
                    || table.column(name).is_some_and(|c| c.kind() == port.kind)
                    || before.iter().any(|b| {
                        let maker = operators.iter().find(|o| o.name == b.operator);
                        maker.is_some_and(|o| o.writes.contains(port))
                    });
                if !given {
                    errors.push(refused(
                        "operator.missing_attribute",
                        format!("\"{}\" needs \"{name}\" as {:?}", node.name, port.kind),
                        "add the column to the table of the object",
                    ));
                }
            }
        }
        errors
    }
}

fn parameters(node: &Node, operator: &Operator) -> Vec<Error> {
    let mut errors = Vec::new();
    for (name, kind) in &operator.parameters {
        let fits = matches!(
            (kind, node.set.get(name)),
            (ParameterKind::Number, Some(Value::Number(_)))
                | (ParameterKind::Vector, Some(Value::Vector(_)))
                | (ParameterKind::Time, Some(Value::Time(_) | Value::Number(_)))
        );
        if !fits {
            errors.push(refused(
                "operator.parameter",
                format!("\"{}\" needs \"{name}\" as {kind:?}", node.name),
                "set it in the node",
            ));
        }
    }
    for name in node
        .set
        .keys()
        .filter(|name| !operator.parameters.contains_key(name))
    {
        errors.push(refused(
            "operator.unknown_parameter",
            format!("\"{}\" has no parameter \"{name}\"", operator.name),
            "remove it from the node",
        ));
    }
    errors
}
