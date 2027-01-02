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
    name_order: Vec<usize>,
    act_times: Vec<[Name; 2]>,
}

impl Order {
    pub(crate) fn new(draft: &Draft) -> Result<Self, Error> {
        let scene = draft.scene();
        let acts = scene.acts.clone();
        let mut name_order: Vec<_> = (0..acts.len()).collect();
        name_order.sort_by_key(|&index| &acts[index].name);
        let act_times = acts.iter().map(|act| act_strikes(&act.name)).collect();
        let mut order = Self {
            nodes: Vec::new(),
            strikes: BTreeMap::new(),
            pose: BTreeMap::new(),
            base: BTreeMap::new(),
            remaining: (0..acts.len()).collect(),
            name_order,
            act_times,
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
            for name in &order.act_times[index] {
                if draft.time().strikes.0.contains_key(name) {
                    let fault = refused(
                        "perform.two_writers",
                        format!("the clock and act {} both write {name}", act.name),
                        "rename the clock strike or the act",
                    );
                    return Err(located(fault, draft.place(&path)));
                }
                order.strikes.insert(name.clone(), index);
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
        let priority = |act: &Act| match act.deed {
            Deed::Stand { .. } => 0,
            Deed::WalkTo { .. } => 1,
            _ => 2,
        };
        let indices: Vec<_> = self
            .name_order
            .iter()
            .copied()
            .filter(|index| self.remaining.contains(index))
            .collect();
        for &index in &indices {
            let act = &self.acts[index];
            let start = act.from.resolve(strikes).ok();
            let own_start = &self.act_times[index][0];
            let mut needs = Vec::new();
            for node in [index].into_iter().chain(self.read_nodes(index)) {
                for when in &self.nodes[node].times {
                    if let Err(fault) = when.resolve(strikes) {
                        let Some(writer) =
                            when.strike.as_ref().and_then(|name| self.strikes.get(name))
                        else {
                            let fault = if !draft.scene().scripts.is_empty()
                                && rendom_scene::waits_for_script(when, &fault)
                            {
                                refused(
                                    "act.script_order",
                                    format!("{} needs {when}, but scene acts run before film scripts", self.nodes[index].label),
                                    "move the act into a script, or give it an authored strike or a time in seconds",
                                )
                            } else {
                                fault
                            };
                            return Err(located(fault, draft.place(&self.nodes[node].path)));
                        };
                        if node == index
                            || (when.strike.as_ref() != Some(own_start)
                                && !self.at_or_after_end(when, index))
                        {
                            needs.push((*writer, node));
                        }
                    }
                }
            }
            if matches!(act.deed, Deed::LookAt { lasts: None, .. }) {
                for &other in &indices {
                    let later = &self.acts[other];
                    if other != index
                        && later.who == act.who
                        && matches!(later.deed, Deed::LookAt { .. })
                        && later.from.resolve(strikes).is_err()
                        && let Some(writer) = later
                            .from
                            .strike
                            .as_ref()
                            .and_then(|name| self.strikes.get(name))
                    {
                        needs.push((*writer, index));
                    }
                }
            }
            let key = |at, index: usize| (at, priority(&self.acts[index]), &self.acts[index].name);
            for thing in self.nodes[index].reads.iter().chain([&act.who]) {
                for &writer in self.base.get(thing).into_iter().flatten() {
                    if writer == index || !self.remaining.contains(&writer) {
                        continue;
                    }
                    let from = &self.acts[writer].from;
                    let other = from.resolve(strikes).ok();
                    if other.is_none() && self.at_or_after_end(from, index) {
                        continue;
                    }
                    if start.zip(other).is_some_and(|(start, other)| {
                        other > start
                            || (other == start
                                && ((thing == &act.who && key(other, writer) > key(start, index))
                                    || matches!(self.acts[writer].deed, Deed::WalkTo { .. })))
                    }) {
                        continue;
                    }
                    if other.is_none() && thing == &act.who {
                        continue;
                    }
                    needs.push((writer, index));
                }
            }
            if needs.is_empty() {
                let at = start.expect("a ready act has resolved time");
                if ready.is_none_or(|(best, i)| key(at, index) < key(best, i)) {
                    ready = Some((at, index));
                }
            } else {
                needs.sort_by_key(|&(writer, node)| {
                    (&self.acts[writer].name, &self.nodes[node].label)
                });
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
            self.check_terminal(draft, strikes, !draft.scene().scripts.is_empty())?;
            return Ok(None);
        }
        // Every remaining node waits on another remaining act. Follow edges until one repeats,
        // keeping intervening key/operator nodes in the diagnostic.
        let mut index = *pending
            .keys()
            .min_by_key(|&&index| &self.acts[index].name)
            .unwrap();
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

    pub(crate) fn check_terminal(
        &self, draft: &Draft, strikes: &Strikes, scripts_pending: bool,
    ) -> Result<(), Error> {
        for node in self.nodes.iter().skip(self.acts.len()) {
            for when in &node.times {
                if let Err(fault) = when.resolve(strikes)
                    && !(scripts_pending && rendom_scene::waits_for_script(when, &fault))
                {
                    return Err(located(fault, draft.place(&node.path)));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn waits_until_end(&self, when: &When, act: &Name) -> bool {
        self.strikes
            .get(&act_strikes(act)[1])
            .is_some_and(|&index| self.at_or_after_end(when, index))
    }

    fn at_or_after_end<'a>(&'a self, mut when: &'a When, index: usize) -> bool {
        let end = &self.act_times[index][1];
        for _ in 0..=self.acts.len() {
            if when.plus.0 < 0 {
                return false;
            }
            let Some(name) = &when.strike else {
                return false;
            };
            if name == end {
                return true;
            }
            let Some(&writer) = self.strikes.get(name) else {
                return false;
            };
            when = &self.acts[writer].from;
        }
        false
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
        Deed::LookAt { .. } => (None, &[][..], None),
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
