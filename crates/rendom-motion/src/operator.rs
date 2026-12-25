//! What an operator says about itself, and how operators are joined.

use rendom_core::attribute::{Kind, PIECE_MOVING, PIECE_STATIC, POINT_MOVING, POINT_STATIC, Table};
use rendom_core::math::Vec3;
use rendom_core::{Error, Failure, Knob, Name, Range, Setting, Strikes, Tick, When};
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
    /// A number. Its knob may offer words instead: the shader gets the place of the word, from 0.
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

/// Attributes that every operator may read, though no table has to have them.
///
/// - `reach`: half the diagonal of a piece as large as it is now, or the radius of a point. A piece whose middle is so
///   far from a surface touches it nowhere.
/// - `attract_place`: where a piece is to go. Without such a column it is its place at rest.
///
/// A column of this name in the table goes before.
pub const GIVEN: &[(&str, Kind)] = &[("reach", Kind::F32), ("attract_place", Kind::Vec3)];

/// What an operator declares. The function itself is written in Slang and is a pure function
/// of the tick, the attributes it reads and its parameters: no memory, no other element.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Operator {
    /// Stable name. It never changes, because scene files and a later node view hold on to it.
    pub name: Name,
    /// One sentence for the author. What a parameter does stands in its knob.
    pub about: String,
    /// The Slang file. A film's file is relative to the film's folder.
    pub file: String,
    /// Attributes it reads.
    pub reads: Vec<Port>,
    /// Attributes it writes: moving ones only.
    pub writes: Vec<Port>,
    /// Its parameters, as the shader gets them. A node sets each one that has no default.
    pub parameters: BTreeMap<Name, ParameterKind>,
    /// Unit, range, default and meaning of the parameters, the important ones first. Every
    /// operator of the engine has one for each. A film may leave them out; then every finite
    /// value is allowed and has to be given.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub knobs: Vec<Knob>,
}

/// The value of a parameter in a node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Value {
    /// A number.
    Number(f64),
    /// Three numbers.
    Vector([f32; 3]),
    /// A strike with seconds added, as text. Plain seconds are read as [`Value::Number`]. A word
    /// of a knob, such as `"x"`, also stands here, because only the operator knows which it is.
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

impl Finished {
    pub fn tick(self) -> i32 {
        match self {
            Self::Tick(tick) => tick,
            other => unreachable!("{other:?} is no time"),
        }
    }
    pub fn number(self) -> f32 {
        match self {
            Self::Number(number) => number,
            other => unreachable!("{other:?} is no number"),
        }
    }
}

/// `tower.sway` as a name in Slang.
pub(crate) fn ident(name: &Name) -> String {
    name.as_str().replace('.', "_")
}

/// `tower.sway` as the beginning of a type: `TowerSway`.
pub(crate) fn pascal(name: &Name) -> String {
    let words = name.as_str().split(['.', '_']);
    words
        .filter_map(|word| Some(word.get(..1)?.to_uppercase() + &word[1..]))
        .collect()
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
        knobs: &[(ParameterKind, Knob)],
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
            parameters: knobs.iter().map(|(k, n)| (valid(&n.name), *k)).collect(),
            knobs: knobs.iter().map(|(_, knob)| knob.clone()).collect(),
        }
    }

    /// The parameters of a node as the calculation wants them: strikes looked up, seconds as
    /// ticks, defaults where nothing is set.
    pub(crate) fn finish(
        &self,
        node: &Node,
        strikes: &Strikes,
    ) -> Result<BTreeMap<Name, Finished>, Error> {
        let one = |(name, kind): (&Name, &ParameterKind)| {
            let finished = self.parameter(node, name, *kind, Some(strikes))?;
            Ok((name.clone(), finished.expect("the strikes are known")))
        };
        self.parameters.iter().map(one).collect()
    }

    /// One finished parameter. The one place that knows what a node may set. `None`: it hangs on
    /// a strike, and `strikes` are not known yet.
    fn parameter(
        &self,
        node: &Node,
        name: &Name,
        kind: ParameterKind,
        strikes: Option<&Strikes>,
    ) -> Result<Option<Finished>, Error> {
        let given = node.set.get(name);
        let knob = self.knobs.iter().find(|knob| knob.name == name.as_str());
        let of_node = |mut error: Error| {
            error.code = "operator.parameter".into();
            error.message = format!("node \"{}\": {}", node.name, error.message);
            error
        };
        if given.is_none() && knob.is_none_or(|knob| knob.default.is_none()) {
            let next = knob.map_or("set it in the node", |knob| &knob.see);
            let text = format!("\"{}\" needs \"{name}\" as {kind:?}", node.name);
            return Err(refused("operator.parameter", text, next));
        }
        if let (ParameterKind::Time, Some(Value::Time(when))) = (kind, given) {
            return match strikes {
                None if when.strike.is_some() => Ok(None),
                strikes => {
                    let tick = when.resolve(strikes.unwrap_or(&Strikes::default()))?;
                    Ok(Some(Finished::Tick(tick.0 as i32)))
                }
            };
        }
        // Seconds are kept in full; the knob compares in the precision of its table.
        let mut seconds = None;
        let setting = match given {
            None => None,
            Some(Value::Number(x)) => {
                seconds = Some(*x);
                Some(Setting::Number(*x as f32))
            }
            Some(Value::Vector(v)) => Some(Setting::Three(*v)),
            Some(Value::Time(when)) => {
                let text = when.to_string();
                Some(Setting::Word(text.into()))
            }
        };
        let setting = match (knob, setting) {
            (Some(knob), setting) => knob.setting(setting).map_err(of_node)?,
            (None, setting) => setting.expect("a missing one was refused above"),
        };
        let word = |word: &str| match knob.map(|knob| &knob.range) {
            Some(Range::Words(words)) => words.iter().position(|one| one == word),
            _ => None,
        };
        let wrong = |what: &str| {
            let text = format!("\"{name}\" in \"{}\" {what}", node.name);
            refused("operator.parameter", text, "correct it in the node")
        };
        let finite = "is no number the card can hold";
        let finished = match (kind, setting) {
            (ParameterKind::Number, Setting::Number(x)) if x.is_finite() => Finished::Number(x),
            (ParameterKind::Vector, Setting::Three(v)) if v.iter().all(|x| x.is_finite()) => {
                Finished::Vector(v)
            }
            (ParameterKind::Number, Setting::Word(text)) => match word(&text) {
                Some(place) => Finished::Number(place as f32),
                None => return Err(wrong("is no Number")),
            },
            (ParameterKind::Time | ParameterKind::Span, Setting::Number(x)) => {
                let seconds = seconds.unwrap_or(f64::from(x));
                if !seconds.is_finite() {
                    return Err(wrong(finite));
                }
                if kind == ParameterKind::Span && seconds < 0.0 {
                    return Err(wrong("must not be below 0 seconds"));
                }
                let tick = When::tick(Tick::from_seconds(seconds)).resolve(&Strikes::default())?;
                Finished::Tick(tick.0 as i32)
            }
            (ParameterKind::Number, Setting::Number(_))
            | (ParameterKind::Vector, Setting::Three(_)) => return Err(wrong(finite)),
            _ => return Err(wrong(&format!("is no {kind:?}"))),
        };
        Ok(Some(finished))
    }

    /// Does this node of it ask the film's own distance field? Then its shader needs `film_distance`.
    pub fn asks_field(&self, node: &Node) -> bool {
        let film = crate::field::SHAPES[crate::field::FILM as usize].as_ref();
        let words = self.knobs.iter().filter(|knob| {
            matches!(&knob.range, Range::Words(words) if words.iter().any(|word| word == film))
        });
        words
            .filter_map(|knob| node.set.get(&Name::new(&knob.name).ok()?))
            .any(|value| matches!(value, Value::Time(when) if when.to_string() == film))
    }

    /// Does it write an attribute of the film, beside place, turn, size and radius? Looks may read such a value.
    pub fn writes_values(&self) -> bool {
        let known = |port: &Port| {
            let mut own = PIECE_MOVING.iter().chain(POINT_MOVING);
            own.any(|(name, _)| *name == port.name.as_str())
        };
        !self.writes.iter().all(known)
    }

    /// Does this value of a node name a moment of the film?
    pub fn is_time(&self, parameter: &Name) -> bool {
        self.parameters.get(parameter) == Some(&ParameterKind::Time)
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
        let mut fields = BTreeSet::from(["tick", "row", "inputs"].map(str::to_owned));
        let names = self.reads.iter().map(|port| &port.name);
        for name in names.chain(self.parameters.keys()) {
            if !fields.insert(ident(name)) {
                errors.push(refused(
                    "operator.name_twice",
                    format!("\"{}\" would get two values \"{name}\"", self.name),
                    "give parameters other names than attributes, and not tick, row or inputs; a dot and an underscore are the same in shaders",
                ));
            }
        }
        for (i, knob) in self.knobs.iter().enumerate() {
            errors.extend(knob.check());
            let kind = self
                .parameters
                .iter()
                .find(|(name, _)| name.as_str() == knob.name);
            let fits = match (kind, &knob.default) {
                (None, _) => false,
                (Some((_, ParameterKind::Vector)), default) => {
                    matches!(default, None | Some(Setting::Three(_)))
                }
                (Some((_, ParameterKind::Number)), default) => {
                    matches!(default, None | Some(Setting::Number(_) | Setting::Word(_)))
                }
                (Some(_), default) => matches!(default, None | Some(Setting::Number(_))),
            };
            if !fits || self.knobs[..i].iter().any(|other| other.name == knob.name) {
                errors.push(refused(
                    "operator.knob",
                    format!(
                        "the knob \"{}\" of \"{}\" fits no parameter, or is there twice",
                        knob.name, self.name
                    ),
                    "give each parameter one knob of its name, with a default of its kind",
                ));
            }
        }
        let written: BTreeSet<_> = self.writes.iter().map(|port| ident(&port.name)).collect();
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
                .any(|other| pascal(&other.name) == pascal(&operator.name))
            {
                errors.push(refused(
                    "operator.twice",
                    format!("two operators are called \"{}\" in shaders", operator.name),
                    "give the film's operator a name the engine does not use; dots and underscores do not count",
                ));
            }
        }
        let points = table.is_points();
        // In the shader of the graph each attribute is one buffer.
        let mut words: BTreeMap<String, &Name> = BTreeMap::new();
        let used = |operator: &&Operator| self.nodes.iter().any(|n| n.operator == operator.name);
        for operator in operators.iter().filter(used) {
            for port in operator.reads.iter().chain(&operator.writes) {
                let before = words.entry(ident(&port.name)).or_insert(&port.name);
                // Twice in one operator: its own check has said so.
                let own = operator.reads.iter().any(|read| read.name == **before);
                if **before != port.name && !own {
                    errors.push(refused(
                        "operator.name_twice",
                        format!(
                            "\"{before}\" and \"{}\" become one name in shaders",
                            port.name
                        ),
                        "rename one of the two attributes; a dot and an underscore look the same there",
                    ));
                }
            }
        }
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
                let known = nearest_names(
                    node.operator.as_str(),
                    operators.iter().map(|o| o.name.as_str()),
                );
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
            if node.operator.as_str() == crate::simulate::SIMULATE && i + 1 < self.nodes.len() {
                errors.push(refused(
                    "operator.simulate_last",
                    format!("\"{}\" is simulated, and another node comes after it", node.name),
                    "make it the last node; nothing can move a piece on from its pile yet",
                ));
            }
            let (fits, moving) = if points {
                (POINT_STATIC, POINT_MOVING)
            } else {
                (PIECE_STATIC, PIECE_MOVING)
            };
            // An attribute of the film may be called as one of the other kind of element.
            let own = |port: &&Port| table.column(port.name.as_str()).is_none();
            for port in operator.reads.iter().filter(own).chain(&operator.writes) {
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
                    || GIVEN.contains(&(name, port.kind)) && table.column(name).is_none()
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
        errors.extend(crate::follow::check(&self.nodes));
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
    let all = operator.parameters.iter();
    // What hangs on a strike is judged when the strikes are known.
    let one =
        |(name, kind): (&Name, &ParameterKind)| operator.parameter(node, name, *kind, None).err();
    let mut errors: Vec<Error> = all.filter_map(one).collect();
    for name in node
        .set
        .keys()
        .filter(|name| !operator.parameters.contains_key(name))
    {
        let nearest = nearest_names(
            name.as_str(),
            operator.parameters.keys().map(Name::as_str),
        );
        let hint = match nearest.first() {
            Some(best) => format!("nearest parameter: \"{best}\"; take one of these names, or remove it from the node"),
            None => "remove it from the node".to_owned(),
        };
        errors.push(refused(
            "operator.unknown_parameter",
            format!(
                "\"{}\" has no parameter \"{name}\"; it has: {}",
                operator.name,
                nearest.join(", ")
            ),
            &hint,
        ));
    }
    errors
}

fn nearest_names<'a>(asked: &str, candidates: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    let query = asked.to_ascii_lowercase();
    let mut ranked: Vec<(usize, &'a str)> = candidates
        .map(|name| (edit_distance(name, &query), name))
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    ranked.into_iter().map(|(_, name)| name).collect()
}

fn edit_distance(a: &str, b: &str) -> usize {
    let b_chars: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b_chars.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut corner = row[0];
        row[0] = i + 1;
        for (j, &cb) in b_chars.iter().enumerate() {
            let prev = row[j + 1];
            let cost = usize::from(ca != cb);
            row[j + 1] = (corner + cost).min(prev + 1).min(row[j] + 1);
            corner = prev;
        }
    }
    row[b_chars.len()]
}
