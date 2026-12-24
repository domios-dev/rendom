//! What an operator says about itself, and how operators are joined.

use crate::evaluate::small;
use rendom_core::attribute::{Kind, PIECE_MOVING, PIECE_STATIC, POINT_MOVING, POINT_STATIC, Table};
use rendom_core::math::Vec3;
use rendom_core::{Error, Failure, Name, Strikes, Tick, When};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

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
    /// A length of time in seconds. The shader gets whole ticks.
    Span,
}

#[cfg(feature = "gpu")]
impl ParameterKind {
    pub(crate) fn slang(self) -> &'static str {
        match self {
            Self::Number => "float",
            Self::Vector => "float3",
            Self::Time | Self::Span => "int",
        }
    }
    pub(crate) fn words(self) -> usize {
        if self == Self::Vector { 3 } else { 1 }
    }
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

/// A parameter as the calculation gets it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Finished {
    Number(f32),
    Vector(Vec3),
    Tick(i32),
}

fn wrong(node: &Node, parameter: &Name, what: &str) -> Error {
    refused(
        "operator.parameter",
        format!("\"{parameter}\" of \"{}\" {what}", node.name),
        "correct it in the node; the operator's \"about\" names the units",
    )
}

fn refused(code: &str, message: String, next: &str) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

fn not_before(node: &Node, input: &Name) -> Error {
    refused(
        "operator.input",
        format!(
            "\"{}\" takes from \"{input}\", which does not stand before it",
            node.name
        ),
        "name an earlier node, or move this one down",
    )
}

fn too_many(node: &Node) -> Error {
    refused(
        "operator.inputs",
        format!("\"{}\" takes from more than one node", node.name),
        "an element comes from one node only: put the nodes in a row",
    )
}

impl Operator {
    /// A declaration of the engine. Its shader lies in `slang/operators/` under its name.
    pub(crate) fn engine(
        name: &str,
        about: &str,
        reads: &[(&str, Kind)],
        writes: &[(&str, Kind)],
        parameters: &[(&str, ParameterKind)],
    ) -> Self {
        let valid = |text: &str| Name::new(text).expect("a valid name");
        let ports = |list: &[(&str, Kind)]| {
            let port = |(text, kind): &(&str, Kind)| Port {
                name: valid(text),
                kind: *kind,
            };
            list.iter().map(port).collect()
        };
        Self {
            name: valid(name),
            about: about.into(),
            file: format!("operators/{name}.slang"),
            reads: ports(reads),
            writes: ports(writes),
            parameters: parameters.iter().map(|(n, k)| (valid(n), *k)).collect(),
        }
    }

    /// The parameters of a node as the calculation wants them: strikes looked up, seconds as
    /// ticks. The one place that knows which values an operator of the engine allows.
    pub(crate) fn finish(
        &self,
        node: &Node,
        strikes: &Strikes,
    ) -> Result<BTreeMap<Name, Finished>, Error> {
        let one = |(name, kind): (&Name, &ParameterKind)| {
            let value = node
                .set
                .get(name)
                .ok_or_else(|| wrong(node, name, "is missing"))?;
            let finished = match (kind, value) {
                (ParameterKind::Number, Value::Number(x)) => Finished::Number(*x as f32),
                (ParameterKind::Vector, Value::Vector(v)) => Finished::Vector(*v),
                (ParameterKind::Time, Value::Time(when)) => {
                    Finished::Tick(small(when.resolve(strikes)?)?)
                }
                (ParameterKind::Time | ParameterKind::Span, Value::Number(x)) => {
                    Finished::Tick(small(Tick::from_seconds(*x))?)
                }
                _ => return Err(wrong(node, name, &format!("is no {kind:?}"))),
            };
            match self.fault(name, finished) {
                Some(rule) => Err(wrong(node, name, rule)),
                None => Ok((name.clone(), finished)),
            }
        };
        self.parameters.iter().map(one).collect()
    }

    /// What a finished value breaks, if anything.
    fn fault(&self, name: &Name, value: Finished) -> Option<&'static str> {
        let (number, finite) = match value {
            Finished::Number(x) => (x, x.is_finite()),
            Finished::Tick(tick) => (tick as f32, true),
            Finished::Vector(v) => (0.0, v.iter().all(|x| x.is_finite())),
        };
        if !finite {
            return Some("is no number the card can hold");
        }
        if self.parameters.get(name) == Some(&ParameterKind::Span) && number < 0.0 {
            return Some("must not be below 0 seconds");
        }
        // A film's operator says itself what it allows.
        if self.file != format!("operators/{}.slang", self.name) {
            return None;
        }
        match name.as_str() {
            "flight" | "period" if number <= 0.0 => Some("must be at least one tick, 1/48000 s"),
            "power" | "gravity" | "swirl" if number <= 0.0 => Some("must be above 0"),
            "drag" if number < 0.0 => Some("must not be below 0"),
            "axis" if ![0.0, 1.0, 2.0].contains(&number) => Some("must be 0, 1 or 2"),
            _ => None,
        }
    }

    /// Everything that is wrong with the declaration itself. A static attribute of the engine
    /// can never be written: anchor, pattern offset and full size stay as they are.
    pub fn check(&self) -> Vec<Error> {
        let known = |list: &[(&str, Kind)], port: &Port| {
            list.iter().any(|(name, _)| *name == port.name.as_str())
        };
        let mut errors = Vec::new();
        let ports = self.reads.iter().chain(&self.writes).map(|port| &port.name);
        for name in ports.chain(self.parameters.keys()).chain([&self.name]) {
            if name.is_member() {
                errors.push(refused(
                    "operator.name",
                    format!("\"{name}\" of \"{}\" has a stroke in its name", self.name),
                    "strokes are for members of parts and repeats; write an underscore",
                ));
            }
        }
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
        // In the shader all of them are fields of one struct, beside tick, row and inputs.
        let mut fields = BTreeSet::from(["tick", "row", "inputs"]);
        let names = self.reads.iter().map(|port| &port.name);
        for name in names.chain(self.parameters.keys()) {
            if !fields.insert(name.as_str()) {
                errors.push(refused(
                    "operator.name_twice",
                    format!("\"{}\" would get two values \"{name}\"", self.name),
                    "give parameters other names than attributes, and not tick, row or inputs",
                ));
            }
        }
        let written: BTreeSet<_> = self.writes.iter().map(|port| &port.name).collect();
        if written.len() != self.writes.len() || written.is_empty() {
            errors.push(refused(
                "operator.writes",
                format!("\"{}\" writes nothing, or one attribute twice", self.name),
                "name each attribute it writes once",
            ));
        }
        errors
    }
}

impl Graph {
    /// The nodes that make the result, the first one first: from the last node back along the
    /// inputs.
    pub(crate) fn chain(&self) -> Result<Vec<&Node>, Error> {
        let mut chain = Vec::new();
        let mut at = self.nodes.len().checked_sub(1);
        while let Some(i) = at {
            let node = &self.nodes[i];
            at = match node.inputs.as_slice() {
                [] => None,
                [input] => match self.nodes[..i].iter().position(|n| n.name == *input) {
                    Some(before) => Some(before),
                    None => return Err(not_before(node, input)),
                },
                _ => return Err(too_many(node)),
            };
            chain.push(node);
        }
        chain.reverse();
        Ok(chain)
    }

    /// Everything that is wrong with the graph for this table and these operators.
    pub fn check(&self, operators: &[Operator], table: &Table) -> Vec<Error> {
        let mut errors: Vec<Error> = operators.iter().flat_map(Operator::check).collect();
        for (i, operator) in operators.iter().enumerate() {
            if operators[..i]
                .iter()
                .any(|other| other.name == operator.name)
            {
                errors.push(refused(
                    "operator.twice",
                    format!("two operators are called \"{}\"", operator.name),
                    "give the film's operator a name the engine does not use",
                ));
            }
        }
        let points = table.column("rest_radius").is_some();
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
                    errors.push(not_before(node, input));
                }
            }
            if node.inputs.len() > 1 {
                errors.push(too_many(node));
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
            let (fits, moving) = if points {
                (POINT_STATIC, POINT_MOVING)
            } else {
                (PIECE_STATIC, PIECE_MOVING)
            };
            for port in operator.reads.iter().chain(&operator.writes) {
                let name = port.name.as_str();
                let has = |list: &[(&str, Kind)]| list.iter().any(|(n, _)| *n == name);
                let known = [PIECE_STATIC, PIECE_MOVING, POINT_STATIC, POINT_MOVING];
                if known.iter().any(|list| has(list))
                    && !has(fits)
                    && !has(moving)
                    && name != "arrive"
                {
                    errors.push(refused(
                        "operator.wrong_element",
                        format!(
                            "\"{}\" uses \"{name}\", which {} do not have",
                            node.name,
                            if points { "points" } else { "pieces" }
                        ),
                        "use an operator made for this kind of element",
                    ));
                    break;
                }
            }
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
        if errors.is_empty()
            && let Ok(chain) = self.chain()
        {
            for node in &self.nodes {
                if !chain.iter().any(|used| used.name == node.name) {
                    errors.push(refused(
                        "operator.unused",
                        format!(
                            "nothing takes from \"{}\", so it would do nothing",
                            node.name
                        ),
                        "name it under \"inputs\" of the next node, or remove it",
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
                | (ParameterKind::Span, Some(Value::Number(_)))
        );
        // Without a strike the value can be judged at once.
        let finished = match (kind, node.set.get(name)) {
            (ParameterKind::Number, Some(Value::Number(x))) => Some(Finished::Number(*x as f32)),
            (ParameterKind::Vector, Some(Value::Vector(v))) => Some(Finished::Vector(*v)),
            (ParameterKind::Span, Some(Value::Number(x))) => {
                let ticks = Tick::from_seconds(*x).0;
                Some(Finished::Tick(ticks.clamp(-1, i64::from(i32::MAX)) as i32))
            }
            _ => None,
        };
        if let Some(rule) = finished.and_then(|value| operator.fault(name, value)) {
            errors.push(wrong(node, name, rule));
        }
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
