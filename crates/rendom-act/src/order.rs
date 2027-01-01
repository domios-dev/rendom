//! Edges point from a question to the declarations needed to answer it.

use rendom_core::{Error, Failure, Name, Place, Strikes, When};
use rendom_motion::operator::Value;
use rendom_scene::{Act, Build, Deed, Draft, Goal, Layer, act_strikes};
use std::collections::{BTreeMap, BTreeSet};

struct Node {
    label: String,
    path: String,
    times: Vec<When>,
    reads: BTreeSet<Name>,
}

pub(crate) struct Order {
    nodes: Vec<Node>,
    acts: Vec<Act>,
    strikes: BTreeMap<Name, usize>,
    pose: BTreeMap<Name, Vec<usize>>,
    base: BTreeMap<Name, Vec<usize>>,
    remaining: BTreeSet<usize>,
}

impl Order {
    pub(crate) fn new(draft: &Draft) -> Result<Self, Error> {
        let scene = draft.scene();
        let acts = scene.acts.clone();
        let mut order = Self {
            nodes: Vec::new(),
            strikes: BTreeMap::new(),
            pose: BTreeMap::new(),
            base: BTreeMap::new(),
            remaining: (0..acts.len()).collect(),
            acts,
        };
        for (index, act) in order.acts.iter().enumerate() {
            let path = format!("/acts/{index}");
            order.nodes.push(Node {
                label: format!("act {}", act.name),
                path: path.clone(),
                times: vec![act.from.clone()],
                reads: goals(&act.deed)
                    .filter_map(|goal| match goal {
                        Goal::Thing(name) => Some(name.clone()),
                        Goal::Place(_) => None,
                    })
                    .collect(),
            });
            for name in act_strikes(&act.name) {
                if draft.time().strikes.0.contains_key(&name) {
                    let fault = refused(
                        "perform.two_writers",
                        format!("the clock and act {} both write {name}", act.name),
                        "rename the clock strike or the act",
                    );
                    return Err(located(fault, draft.place(&path)));
                }
                order.strikes.insert(name, index);
            }
            let subject = scene.object(act.who.as_str()).expect("checked act subject");
            if act.deed.layers(subject).contains(&Layer::Base) {
                order.base.entry(act.who.clone()).or_default().push(index);
            }
        }
        for (index, object) in scene.objects.iter().enumerate() {
            let path = format!("/objects/{index}");
            for (key, value) in object.keys.iter().enumerate() {
                let node = order.time(
                    format!("{}.keys[{key}]", object.name),
                    format!("{path}/keys/{key}"),
                    [value.at.clone()],
                );
                order
                    .pose
                    .entry(object.name.clone())
                    .or_default()
                    .push(node);
            }
            let graph = match &object.build {
                Build::Solid { operators, .. }
                | Build::Mesh { operators, .. }
                | Build::Letters { operators, .. }
                | Build::Pieces { operators, .. }
                | Build::Copies { operators, .. }
                | Build::Field { operators, .. }
                | Build::Points { operators, .. } => operators,
                _ => continue,
            };
            for (index, node) in graph.nodes.iter().enumerate() {
                let operator = scene
                    .film
                    .operators
                    .iter()
                    .chain(rendom_motion::evaluate::known_operators())
                    .find(|operator| operator.name == node.operator);
                let times = node.set.iter().filter_map(|(name, value)| match value {
                    Value::Time(when) if operator.is_some_and(|op| op.is_time(name)) => {
                        Some(when.clone())
                    }
                    _ => None,
                });
                let node = order.time(
                    format!("{} operator {}", object.name, node.name),
                    format!("{path}/build/operators/{index}"),
                    times,
                );
                order
                    .pose
                    .entry(object.name.clone())
                    .or_default()
                    .push(node);
            }
        }
        for (name, track) in &scene.tracks {
            order.time(
                format!("track {name}"),
                format!("/tracks/{name}"),
                track.keys.iter().map(|key| key.at.clone()),
            );
        }
        for (index, shot) in scene.shots.iter().enumerate() {
            order.time(
                format!("shot {}", shot.name),
                format!("/shots/{index}"),
                [&shot.from, &shot.to].into_iter().cloned(),
            );
            for (key, value) in shot.camera.iter().enumerate() {
                order.time(
                    format!("{} camera key {key}", shot.name),
                    format!("/shots/{index}/camera/{key}"),
                    [value.at.clone()],
                );
            }
        }
        Ok(order)
    }

    fn time(
        &mut self,
        label: String,
        path: String,
        times: impl IntoIterator<Item = When>,
    ) -> usize {
        let index = self.nodes.len();
        self.nodes.push(Node {
            label,
            path,
            times: times.into_iter().collect(),
            reads: BTreeSet::new(),
        });
        index
    }

    /// Pick the earliest ready act. Recompute possible predecessors once strikes become known.
    pub(crate) fn next(
        &mut self,
        draft: &Draft,
        strikes: &Strikes,
    ) -> Result<Option<(Act, Place)>, Error> {
        let mut ready = None;
        let mut pending = BTreeMap::new();
        for &index in &self.remaining {
            let act = &self.acts[index];
            let start = act.from.resolve(strikes).ok();
            let mut needs = Vec::new();
            for node in [index].into_iter().chain(self.read_nodes(index)) {
                for when in &self.nodes[node].times {
                    if let Err(fault) = when.resolve(strikes) {
                        let Some(writer) =
                            when.strike.as_ref().and_then(|name| self.strikes.get(name))
                        else {
                            return Err(located(fault, draft.place(&self.nodes[node].path)));
                        };
                        needs.push((*writer, node));
                    }
                }
            }
            for thing in self.nodes[index].reads.iter().chain([&act.who]) {
                for &writer in self.base.get(thing).into_iter().flatten() {
                    if writer == index || !self.remaining.contains(&writer) {
                        continue;
                    }
                    let other = self.acts[writer].from.resolve(strikes).ok();
                    if start.zip(other).is_some_and(|(start, other)| {
                        other > start || (other == start && thing == &act.who && writer > index)
                    }) {
                        continue;
                    }
                    // An explicit dependency on this start makes a later start possible. Resolve
                    // the earlier act first. Any attempted change of its answer is checked on write.
                    if other.is_none() && thing == &act.who {
                        continue;
                    }
                    needs.push((writer, index));
                }
            }
            if needs.is_empty() {
                let key = (start.expect("a ready act has resolved time"), index);
                ready = Some(ready.map_or(key, |best| key.min(best)));
            } else {
                pending.insert(index, needs);
            }
        }
        if let Some((_, index)) = ready {
            self.remaining.remove(&index);
            let act = self.acts[index].clone();
            let place = draft.place(&self.nodes[index].path);
            return Ok(Some((act, place)));
        }
        if pending.is_empty() {
            // Terminal consumers can now resolve against the same strike table.
            for node in self.nodes.iter().skip(self.acts.len()) {
                for when in &node.times {
                    when.resolve(strikes)
                        .map_err(|fault| located(fault, draft.place(&node.path)))?;
                }
            }
            return Ok(None);
        }
        // Every remaining node waits on another remaining act. Follow edges until one repeats,
        // keeping intervening key/operator nodes in the diagnostic.
        let mut index = *pending.keys().next().unwrap();
        let mut seen = BTreeMap::new();
        let mut chain = Vec::new();
        let first = loop {
            if let Some(&first) = seen.get(&index) {
                break first;
            }
            seen.insert(index, chain.len());
            chain.push(index);
            let (writer, via) = pending[&index][0];
            if via != index {
                chain.push(via);
            }
            index = writer;
        };
        let labels = chain[first..]
            .iter()
            .chain([&index])
            .map(|&node| self.nodes[node].label.as_str())
            .collect::<Vec<_>>()
            .join(" -> ");
        let mut errors = chain[first..].iter().map(|&node| {
            located(
                refused(
                    "act.circle",
                    format!("{labels} (at {})", self.nodes[node].label),
                    "give one of these times a clock strike or a plain second",
                ),
                draft.place(&self.nodes[node].path),
            )
        });
        let mut fault = errors.next().unwrap();
        fault.more.extend(errors);
        Err(fault)
    }

    fn read_nodes(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        self.nodes[index]
            .reads
            .iter()
            .chain([&self.acts[index].who])
            .flat_map(|thing| self.pose.get(thing).into_iter().flatten().copied())
    }
}

pub(crate) fn goals(deed: &Deed) -> impl Iterator<Item = &Goal> {
    let (first, rest, last) = match deed {
        Deed::Stand { at, face } => (at.as_ref(), &[][..], face.as_ref()),
        Deed::WalkTo { to, by, .. } => (Some(to), by.as_slice(), None),
        Deed::LookAt { at, .. } => (Some(at), &[][..], None),
        _ => (None, &[][..], None),
    };
    first.into_iter().chain(rest).chain(last)
}

pub(crate) fn refused(code: &str, message: impl Into<String>, next: &str) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

pub(crate) fn located(mut error: Error, place: Place) -> Error {
    if error.place.is_none() {
        error.place = Some(Box::new(place));
    }
    error
}
