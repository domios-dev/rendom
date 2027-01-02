use crate::order::{Order, located, refused};
use crate::rows::{ShotGrid, body_rows, event_rows, too_large};
use crate::walk::{Walk, length, rounded};
use rendom_core::math::{Vec3, add, scale, sub, turn_around};
use rendom_core::{Error, Name, Place, Strikes, Tick};
use rendom_scene::{
    Act, Base, BaseStep, Build, Channel, Deed, Draft, Goal, Layer, Object, Performance,
    PerformanceNotes, Performed, Snapshot, WorldBox, WriterSpan, act_strikes,
};
use rendom_solid::{Capsule, Solid, What};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// The resolved interval of one act on the film clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub starts: Tick,
    pub ends: Tick,
}

#[derive(Debug)]
pub(crate) struct Action {
    pub act: Act,
    pub place: Place,
    pub writer: Layer,
    pub starts: Tick,
    pub ends: Tick,
    pub movement: Movement,
    pub entry: Option<Base>,
}

#[derive(Debug, serde::Serialize)]
pub(crate) enum Movement {
    Stand(Base),
    Walk { base: Base, walk: Walk },
    Gaze { target: Goal, share: f32 },
}

impl Action {
    pub(crate) fn base(&self, tick: Tick) -> Option<Base> {
        match &self.movement {
            Movement::Stand(base) => Some(*base),
            Movement::Walk { base, walk } => Some(Base {
                place: walk.place(tick),
                ..*base
            }),
            Movement::Gaze { .. } => None,
        }
    }

    fn writer(&self) -> WriterSpan {
        WriterSpan {
            who: self.act.who.clone(),
            layer: self.writer.clone(),
            ticks: self.starts..self.ends.max(self.starts + Tick(1)),
            writer: self.act.name.clone(),
            place: Some(self.place.clone()),
        }
    }
}

struct Read {
    who: Name,
    tick: Tick,
    answer: WorldBox,
    place: Place,
}

/// Performs scene acts first, then accepts additional declarations in order.
pub struct Play<'s> {
    pub(crate) draft: Draft,
    solid: &'s Solid,
    pub(crate) strikes: Strikes,
    pub(crate) made: Strikes,
    pub(crate) actions: BTreeMap<Name, Vec<Action>>,
    pub(crate) channels: BTreeMap<Name, BTreeMap<Name, Channel>>,
    reads: Vec<Read>,
    pub(crate) left_out: BTreeSet<Name>,
    pub(crate) held: BTreeSet<Name>,
    pub(crate) route_warnings: BTreeSet<String>,
    pub(crate) channel_places: BTreeMap<Name, Place>,
}

impl<'s> Play<'s> {
    pub fn new(draft: Draft, solid: &'s Solid) -> Result<Self, Error> {
        let mut order = Order::new(&draft)?;
        let mut play = Self {
            strikes: draft.time().strikes.clone(),
            draft,
            solid,
            made: Strikes::default(),
            actions: BTreeMap::new(),
            channels: BTreeMap::new(),
            reads: Vec::new(),
            left_out: BTreeSet::new(),
            held: BTreeSet::new(),
            route_warnings: BTreeSet::new(),
            channel_places: BTreeMap::new(),
        };
        while let Some((act, place)) = order.next(&play.draft, &play.strikes)? {
            play.declare(act, &place, Some(&order))
                .map_err(|error| located(error, place))?;
        }
        Ok(play)
    }

    /// Declares an act and returns its real start and end as soon as its path is known.
    pub fn act(&mut self, act: Act, place: &Place) -> Result<Span, Error> {
        self.declare(act, place, None)
            .map_err(|error| located(error, place.clone()))
    }

    fn declare(&mut self, act: Act, place: &Place, order: Option<&Order>) -> Result<Span, Error> {
        if act.name.as_str().contains('.') || act.name.is_member() {
            return Err(refused(
                "act.bad_name",
                format!("{} cannot name an act", act.name),
                "give the act a name without dots or slashes",
            ));
        }
        let [starts_name, ends_name] = act_strikes(&act.name);
        if self.strikes.0.contains_key(&starts_name) || self.strikes.0.contains_key(&ends_name) {
            let fault = refused(
                "perform.two_writers",
                format!("the strikes of {} already have a writer", act.name),
                "give the act a unique name",
            );
            return Err(fault);
        }
        let subject = self.object(&act.who)?;
        let starts = act.from.resolve(&self.strikes)?;
        let end = self.draft.time().end;
        if starts < Tick(0) || starts >= end {
            return Err(refused(
                "act.outside",
                format!(
                    "{} starts at {} s outside the film",
                    act.name,
                    starts.seconds()
                ),
                "start the act inside the film",
            ));
        }
        let mut spans = self.writer_spans();
        if matches!(act.deed, Deed::WalkTo { .. }) {
            spans.retain(|span| {
                !self
                    .actions
                    .get(&act.who)
                    .into_iter()
                    .flatten()
                    .any(|earlier| {
                        earlier.starts == starts
                            && matches!(earlier.movement, Movement::Stand(_))
                            && earlier.act.name == span.writer
                    })
            });
        }
        let layers = act.deed.layers(subject);
        let first = spans.len();
        spans.extend(layers.into_iter().map(|layer| WriterSpan {
            who: act.who.clone(),
            layer,
            ticks: starts..starts + Tick(1),
            writer: act.name.clone(),
            place: Some(place.clone()),
        }));
        self.draft.check_writers(None, &spans)?;
        spans.truncate(first);
        let mut read = Vec::new();
        let mut held = BTreeSet::new();
        let base = if matches!(act.deed, Deed::LookAt { .. }) {
            None
        } else {
            self.planning_body(subject, starts, order, &act.name, &mut held)?
                .pose
                .base
        };
        let mut ends = starts;
        let mut omissions = BTreeSet::new();
        let (writer, movement) = match &act.deed {
            Deed::Stand { at, face } => {
                let mut base = require_base(subject, base)?;
                if let Some(at) = at {
                    base.place =
                        self.goal(at, starts, place, &mut read, order, &act.name, &mut held)?;
                }
                if let Some(face) = face {
                    let toward = sub(
                        self.goal(face, starts, place, &mut read, order, &act.name, &mut held)?,
                        base.place,
                    );
                    if toward[0] != 0.0 || toward[1] != 0.0 {
                        base.turn = turn_around([0.0, 0.0, 1.0], toward[0].atan2(-toward[1]));
                    }
                }
                (Layer::Base, Movement::Stand(base))
            }
            Deed::WalkTo { to, by, stop, pace } => {
                if matches!(&subject.build, Build::Mesh { ik, .. } if !ik.is_empty()) {
                    return Err(not_yet("walking with authored IK limbs"));
                }
                let base = require_base(subject, base)?;
                let pace = pace.unwrap_or(1.4);
                if !pace.is_finite() || pace <= 0.0 || !stop.is_finite() || *stop < 0.0 {
                    return Err(refused(
                        "act.bad_walk",
                        format!("{} has pace {pace} and stop {stop}", act.name),
                        "give a positive pace and a nonnegative stop distance",
                    ));
                }
                let mut points = vec![base.place];
                for via in by {
                    points.push(
                        self.goal(via, starts, place, &mut read, order, &act.name, &mut held)?,
                    );
                }
                let mut target =
                    self.goal(to, starts, place, &mut read, order, &act.name, &mut held)?;
                // A named destination gives a horizontal stopping distance for a gliding object.
                if matches!(to, Goal::Thing(_)) {
                    target[2] = points.last().unwrap()[2];
                }
                let before = *points.last().unwrap();
                let toward = sub(target, before);
                let metres = length(toward);
                if metres > *stop {
                    points.push(add(target, scale(toward, -*stop / metres)));
                }
                let sharp = rounded(&points, 0.0);
                let mut trims = [0.18, 0.045, 0.0].into_iter();
                // Take the largest bend cleared by the same rigid sweep used on straights.
                let (route, omitted, probes) = loop {
                    let trim = trims.next().unwrap();
                    let route = if trim > 0.0 {
                        rounded(&points, trim)
                    } else {
                        sharp.clone()
                    };
                    let bend = route.iter().map(|(point, _)| *point).collect::<Vec<_>>();
                    let mut probes = Vec::new();
                    match self.check_path(
                        subject,
                        starts,
                        &bend,
                        order,
                        &act.name,
                        place,
                        &mut held,
                        &mut probes,
                    ) {
                        Err(error)
                            if error.code == "act.blocked"
                                && trim > 0.0
                                && route.len() > sharp.len() => {}
                        result => break (route, result?, probes),
                    }
                };
                omissions = omitted;
                read.extend(probes);
                let walk = Walk::along(starts, &route, pace)?;
                ends = walk.ends();
                (Layer::Base, Movement::Walk { base, walk })
            }
            Deed::LookAt { at, lasts, share } => {
                let limb = Name::new("gaze").unwrap();
                if !matches!(&subject.build, Build::Mesh { ik, .. } if ik.iter().any(|goal| goal.name == limb))
                {
                    return Err(not_yet("look_at on a thing without a gaze limb"));
                }
                if let Goal::Thing(name) = at {
                    self.object(name)?;
                }
                let target = at.clone();
                if !share.is_finite()
                    || !(0.0..=1.0).contains(share)
                    || lasts.is_some_and(|lasts| !lasts.is_finite() || lasts < 0.0)
                {
                    return Err(refused(
                        "act.bad_gaze",
                        format!("{} has an invalid gaze", act.name),
                        "give share between 0 and 1 and a nonnegative duration",
                    ));
                }
                ends = lasts.map_or_else(
                    || self.next_gaze(&act, starts),
                    |lasts| {
                        Tick(
                            starts
                                .0
                                .saturating_add(Tick::from_seconds(f64::from(lasts)).0),
                        )
                    },
                );
                (
                    Layer::Limb(limb),
                    Movement::Gaze {
                        target,
                        share: *share,
                    },
                )
            }
            Deed::Play { .. } => return Err(not_yet("playing a skeletal clip as an act")),
            Deed::FloatOn { .. } => return Err(not_yet("floating on water")),
            Deed::Steered { .. } => return Err(not_yet("steered motion")),
        };
        if ends > end {
            return Err(refused(
                "act.outside",
                format!(
                    "{} ends at {:.3} s after the clock ends at {:.3} s",
                    act.name,
                    ends.seconds(),
                    end.seconds()
                ),
                "extend the clock or shorten the act",
            ));
        }
        let action = Action {
            act,
            place: place.clone(),
            writer,
            starts,
            ends,
            movement,
            entry: base,
        };
        spans.push(action.writer());
        self.draft.check_writers(None, &spans)?;
        let subject = self.object(&action.act.who)?;
        if let Some(base) = action.base(starts) {
            self.check_reads(subject, &action, base)?;
        }
        self.strikes
            .0
            .extend([(starts_name.clone(), starts), (ends_name.clone(), ends)]);
        self.made
            .0
            .extend([(starts_name, starts), (ends_name, ends)]);
        self.reads.extend(read);
        self.left_out.extend(omissions);
        self.held.extend(held);
        let actions = self.actions.entry(action.act.who.clone()).or_default();
        let index = actions.partition_point(|other| other.starts <= starts);
        actions.insert(index, action);
        Ok(Span { starts, ends })
    }

    fn next_gaze(&self, act: &Act, starts: Tick) -> Tick {
        self.draft
            .scene()
            .acts
            .iter()
            .filter(|next| {
                next.who == act.who
                    && next.name != act.name
                    && matches!(next.deed, Deed::LookAt { .. })
            })
            .filter_map(|next| next.from.resolve(&self.strikes).ok())
            .filter(|at| *at > starts)
            .min()
            .unwrap_or(self.draft.time().end)
    }

    fn check_reads(&self, subject: &Object, newer: &Action, base: Base) -> Result<(), Error> {
        if let Some(later) = self
            .actions
            .get(&subject.name)
            .into_iter()
            .flatten()
            .find(|action| action.writer == Layer::Base && action.starts > newer.starts)
            && newer.base(later.starts) != later.entry
        {
            let next =
                "declare the earlier act first so that the later act starts from its handoff";
            let mut error = located(
                refused(
                    "perform.too_late",
                    format!(
                        "{} would change the start pose already used by {}",
                        newer.act.name, later.act.name
                    ),
                    next,
                ),
                newer.place.clone(),
            );
            error.more.push(located(
                refused(
                    "perform.too_late",
                    format!(
                        "{} already used the pose of {}",
                        later.act.name, subject.name
                    ),
                    next,
                ),
                later.place.clone(),
            ));
            return Err(error);
        }
        for read in self
            .reads
            .iter()
            .filter(|read| read.who == subject.name && read.tick >= newer.starts)
        {
            if self
                .action_at(&subject.name, read.tick)
                .is_some_and(|old| old.starts > newer.starts)
            {
                continue;
            }
            let candidate = newer.base(read.tick).unwrap_or(base);
            let answer = self
                .draft
                .body_at(subject, &self.strikes, read.tick, Some(candidate))?
                .space()?;
            if answer == read.answer {
                continue;
            }
            let next = "declare the motion before asking for this pose, or use a different time";
            let mut error = located(
                refused(
                    "perform.too_late",
                    format!(
                        "{} would change the answer for {} at tick {}",
                        newer.act.name, read.who, read.tick.0
                    ),
                    next,
                ),
                newer.place.clone(),
            );
            error.more.push(located(
                refused(
                    "perform.too_late",
                    format!(
                        "the place of {} at tick {} was already read",
                        read.who, read.tick.0
                    ),
                    next,
                ),
                read.place.clone(),
            ));
            return Err(error);
        }
        Ok(())
    }

    fn check_path(
        &self,
        object: &Object,
        tick: Tick,
        points: &[Vec3],
        order: Option<&Order>,
        act: &Name,
        place: &Place,
        held: &mut BTreeSet<Name>,
        reads: &mut Vec<Read>,
    ) -> Result<BTreeSet<Name>, Error> {
        if points.len() <= 1 {
            return Ok(BTreeSet::new());
        }
        let bodies = self
            .draft
            .scene()
            .objects
            .iter()
            .map(|other| self.planning_body(other, tick, order, act, held))
            .collect::<Result<Vec<_>, _>>()?;
        let here = self.solid.at_draft(&self.draft, &bodies)?;
        let left_out: BTreeSet<_> = here.left_out().cloned().collect();
        let space = self
            .planning_body(object, tick, order, act, held)?
            .space()?;
        let half = space
            .corners()
            .into_iter()
            .map(|corner| sub(corner, space.middle))
            .fold([0.0_f32; 3], |a, b| {
                std::array::from_fn(|axis| a[axis].max(b[axis].abs()))
            });
        let radius = length([half[0], half[1], 0.0]);
        let body = Capsule {
            radius,
            height: (2.0 * half[2]).max(2.0 * radius),
        };
        let foot = |point| add(point, [0.0, 0.0, -half[2]]);
        for (other, state) in self
            .draft
            .scene()
            .objects
            .iter()
            .zip(&bodies)
            .filter(|(other, _)| other.name != object.name && !left_out.contains(&other.name))
        {
            if let Ok(answer) = state.space() {
                reads.push(Read {
                    who: other.name.clone(),
                    tick,
                    answer,
                    place: place.clone(),
                });
            }
            for pair in points.windows(2) {
                if let Some(hit) =
                    here.sweep(body, foot(pair[0]), foot(pair[1]), What::Only(&other.name))?
                {
                    return Err(refused(
                        "act.blocked",
                        format!(
                            "{} meets {} at {:?}",
                            object.name, other.name, hit.touch.place
                        ),
                        "add a by waypoint around the obstacle or increase the stop distance",
                    ));
                }
            }
        }
        Ok(left_out)
    }

    pub(crate) fn object(&self, who: &Name) -> Result<&Object, Error> {
        self.draft.scene().object(who.as_str()).ok_or_else(|| {
            refused(
                "act.unknown_thing",
                format!("no thing named {who}"),
                "name a thing from the scene",
            )
        })
    }

    fn goal(
        &self,
        goal: &Goal,
        tick: Tick,
        place: &Place,
        reads: &mut Vec<Read>,
        order: Option<&Order>,
        act: &Name,
        held: &mut BTreeSet<Name>,
    ) -> Result<Vec3, Error> {
        match goal {
            Goal::Place(point) if point.iter().all(|coordinate| coordinate.is_finite()) => {
                Ok(*point)
            }
            Goal::Place(_) => Err(refused(
                "act.bad_goal",
                "the goal is not finite",
                "give three finite coordinates",
            )),
            Goal::Thing(name) => {
                let answer = self
                    .planning_body(self.object(name)?, tick, order, act, held)?
                    .space()?;
                reads.push(Read {
                    who: name.clone(),
                    tick,
                    answer,
                    place: place.clone(),
                });
                Ok(answer.middle)
            }
        }
    }

    fn action_at(&self, name: &Name, tick: Tick) -> Option<&Action> {
        self.actions
            .get(name)?
            .iter()
            .rev()
            .find(|act| act.starts <= tick && act.writer == Layer::Base)
    }

    fn planning_body(
        &self,
        object: &Object,
        tick: Tick,
        order: Option<&Order>,
        act: &Name,
        held: &mut BTreeSet<Name>,
    ) -> Result<rendom_scene::ObjectState, Error> {
        let base = self
            .action_at(&object.name, tick)
            .and_then(|action| action.base(tick));
        if let Some(index) = object.keys.iter().position(|key| {
            key.at.resolve(&self.strikes).is_err()
                && order.is_some_and(|order| order.waits_until_end(&key.at, act))
        }) {
            let mut last_known = object.clone();
            last_known.keys.truncate(index);
            held.insert(object.name.clone());
            return self.draft.body_at(&last_known, &self.strikes, tick, base);
        }
        self.draft.body_at(object, &self.strikes, tick, base)
    }

    pub(crate) fn box_at(&self, object: &Object, tick: Tick) -> Result<WorldBox, Error> {
        let base = self
            .action_at(&object.name, tick)
            .and_then(|action| action.base(tick));
        self.draft
            .body_at(object, &self.strikes, tick, base)?
            .space()
    }

    pub(crate) fn gaze_target(&self, goal: &Goal, tick: Tick) -> Result<Vec3, Error> {
        match goal {
            Goal::Place(place) => Ok(*place),
            Goal::Thing(name) => Ok(self.box_at(self.object(name)?, tick)?.middle),
        }
    }

    pub(crate) fn warn_later_routes(&mut self) -> Result<(), Error> {
        let mut warnings = BTreeSet::new();
        for action in self.actions.values().flatten() {
            let Movement::Walk { walk, .. } = &action.movement else {
                continue;
            };
            let subject = self.object(&action.act.who)?;
            let clearance = length(subject.body()) * 0.5;
            for other in &self.draft.scene().objects {
                if other.name == subject.name || other.hidden {
                    continue;
                }
                let changes = self
                    .actions
                    .get(&other.name)
                    .into_iter()
                    .flatten()
                    .filter(|act| act.writer == Layer::Base)
                    .flat_map(|act| [act.starts, act.ends])
                    .chain(
                        other
                            .keys
                            .iter()
                            .filter_map(|key| key.at.resolve(&self.strikes).ok()),
                    );
                for at in changes.filter(|at| action.starts < *at && *at <= action.ends) {
                    let Ok(space) = self.box_at(other, at) else {
                        continue;
                    };
                    if walk.may_meet(at, space, clearance) {
                        warnings.insert(format!(
                            "{} may meet {} after {} s",
                            action.act.name,
                            other.name,
                            at.seconds()
                        ));
                        break;
                    }
                }
            }
        }
        self.route_warnings = warnings;
        Ok(())
    }

    /// Reads the answer immediately and protects it against later declarations.
    pub fn place_of(&mut self, thing: &Name, at: Tick) -> Result<WorldBox, Error> {
        self.place_of_at(thing, at, &self.draft.place(""))
    }

    /// Records a source location for an immediate place query.
    pub fn place_of_at(
        &mut self,
        thing: &Name,
        at: Tick,
        place: &Place,
    ) -> Result<WorldBox, Error> {
        let answer = self
            .box_at(self.object(thing)?, at)
            .map_err(|error| located(error, place.clone()))?;
        self.reads.push(Read {
            who: thing.clone(),
            tick: at,
            answer,
            place: place.clone(),
        });
        Ok(answer)
    }

    /// Bodies for which the walk could not ask the solid query at planning time.
    pub fn left_out(&self) -> impl Iterator<Item = &Name> {
        self.left_out.iter()
    }

    /// Samples a named channel on the shot grids. Values must be finite.
    pub fn channel(
        &mut self,
        name: Name,
        steps: bool,
        value: impl FnMut(Tick) -> Result<f32, Error>,
    ) -> Result<(), Error> {
        self.channel_at(name, steps, value, &self.draft.place(""))
    }

    /// Declares a channel from a source location.
    pub fn channel_at(
        &mut self,
        name: Name,
        steps: bool,
        mut value: impl FnMut(Tick) -> Result<f32, Error>,
        place: &Place,
    ) -> Result<(), Error> {
        if self.draft.scene().tracks.contains_key(&name) || self.channels.contains_key(&name) {
            let next = "give each channel one writer";
            let mut fault = located(
                refused(
                    "perform.two_writers",
                    format!("{name} already has a writer"),
                    next,
                ),
                place.clone(),
            );
            fault.more.push(located(
                refused(
                    "perform.two_writers",
                    format!("first writer of {name}"),
                    next,
                ),
                self.channel_places
                    .get(&name)
                    .cloned()
                    .unwrap_or_else(|| self.draft.place(&format!("/tracks/{name}"))),
            ));
            return Err(fault);
        }
        if let Some(span) = self.channel_writer(&name, place) {
            let mut spans = self.writer_spans();
            spans.push(span);
            self.draft.check_writers(None, &spans)?;
        }
        let grids = self.grids()?;
        let count = grids.iter().map(ShotGrid::count).sum::<usize>();
        too_large(
            count
                .saturating_mul(4)
                .saturating_mul(self.channels.len() + 1),
            &self.actions,
        )
        .map_err(|error| located(error, place.clone()))?;
        let mut shots = BTreeMap::new();
        for grid in grids {
            let mut values = Vec::with_capacity(grid.count());
            for tick in grid.ticks() {
                let item = value(tick).map_err(|error| located(error, place.clone()))?;
                if !item.is_finite() {
                    return Err(located(
                        refused(
                            "act.bad_channel",
                            format!("{name} is not finite at tick {}", tick.0),
                            "return a finite number at every tick",
                        ),
                        place.clone(),
                    ));
                }
                values.push(item);
            }
            shots.insert(grid.name, Channel { values, steps });
        }
        self.channel_places.insert(name.clone(), place.clone());
        self.channels.insert(name, shots);
        Ok(())
    }

    fn channel_writer(&self, name: &Name, place: &Place) -> Option<WriterSpan> {
        self.draft.scene().objects.iter().find_map(|object| {
            Layer::from_track(&object.name, name).map(|layer| WriterSpan {
                who: object.name.clone(),
                layer,
                ticks: Tick(0)..self.draft.time().end,
                writer: name.clone(),
                place: Some(place.clone()),
            })
        })
    }

    fn writer_spans(&self) -> Vec<WriterSpan> {
        self.actions
            .values()
            .flatten()
            .map(Action::writer)
            .chain(
                self.channel_places
                    .iter()
                    .filter_map(|(name, place)| self.channel_writer(name, place)),
            )
            .collect()
    }

    pub(crate) fn grids(&self) -> Result<Vec<ShotGrid>, Error> {
        self.draft
            .scene()
            .shots
            .iter()
            .map(|shot| ShotGrid::of(shot, &self.strikes))
            .collect()
    }

    pub(crate) fn window(&self, grid: &ShotGrid) -> Result<Performed, Error> {
        let mut bodies = BTreeMap::new();
        for (name, actions) in &self.actions {
            let object = self.object(name)?;
            let body = body_rows(self, object, actions, grid)?;
            if !body.columns.is_empty() {
                bodies.insert(name.clone(), body);
            }
        }
        let channels = self
            .channels
            .iter()
            .map(|(name, shots)| (name.clone(), shots[&grid.name].clone()))
            .collect();
        let events = event_rows(self, grid)?;
        let mut steps = BTreeMap::new();
        for (name, actions) in &self.actions {
            let mut changes = BTreeMap::new();
            for action in actions {
                if let Some(after) = action.base(action.starts) {
                    if (grid.first..grid.end).contains(&action.starts)
                        && let Some(before) = action.entry
                    {
                        changes
                            .entry(action.starts)
                            .and_modify(|step: &mut BaseStep| step.after = after)
                            .or_insert(BaseStep { before, after });
                    }
                    if matches!(action.movement, Movement::Walk { .. })
                        && (grid.first..grid.end).contains(&action.ends)
                        && let Some(at) = action.base(action.ends)
                    {
                        changes.entry(action.ends).or_insert(BaseStep {
                            before: at,
                            after: at,
                        });
                    }
                }
            }
            if !changes.is_empty() {
                steps.insert(name.clone(), changes);
            }
        }
        Ok(Performed::new(
            grid.first,
            grid.end - Tick(1),
            Some(grid.end),
            bodies,
            channels,
            events,
            grid.first,
        )
        .with_base_steps(steps))
    }

    pub(crate) fn validate(&self) -> Result<Vec<ShotGrid>, Error> {
        let grids = self.grids()?;
        let spans = self.writer_spans();
        self.draft.check_writers(Some(&self.strikes), &spans)?;
        let mut bytes = 0usize;
        for grid in &grids {
            let body_bytes = self
                .actions
                .values()
                .map(|acts| {
                    let mut base = 0;
                    let mut gaze = 0;
                    for action in acts.iter().filter(|act| act.starts < grid.end) {
                        match action.writer {
                            Layer::Base => base = 30,
                            Layer::Limb(_) => gaze = 12,
                        }
                    }
                    base + gaze
                })
                .sum::<usize>();
            bytes = bytes.saturating_add(
                grid.count()
                    .saturating_mul(body_bytes + self.channels.len() * 3),
            );
        }
        too_large(bytes, &self.actions)
            .map_err(|error| located(error, self.draft.place("/acts")))?;
        Ok(grids)
    }

    pub(crate) fn notes(&self) -> PerformanceNotes {
        PerformanceNotes {
            omitted: self.left_out.iter().cloned().collect(),
            held: self.held.iter().cloned().collect(),
            route_warnings: self.route_warnings.iter().cloned().collect(),
        }
    }

    /// Freezes rows and resolved strikes into the snapshot shared by film readers.
    pub fn finish(mut self) -> Result<Snapshot, Error> {
        let grids = self.validate()?;
        self.warn_later_routes()?;
        let mut bytes = 0usize;
        let mut shots = BTreeMap::new();
        for grid in grids {
            let window = self.window(&grid)?;
            bytes = bytes.saturating_add(crate::stored::encoded_size(&window)?);
            too_large(bytes, &self.actions)
                .map_err(|error| located(error, self.draft.place("/acts")))?;
            shots.insert(grid.name, Arc::new(window));
        }
        let notes = self.notes();
        let rows = Performance {
            of: self.draft.id(),
            shots,
        };
        self.draft
            .finish(rows, self.made)
            .map(|snapshot| snapshot.with_performance_notes(notes))
    }
}

fn require_base(subject: &Object, base: Option<Base>) -> Result<Base, Error> {
    base.ok_or_else(|| {
        refused(
            "perform.two_writers",
            format!("the build of {} supplies its pose", subject.name),
            "choose a rigid thing without an operator or bake",
        )
    })
}

fn not_yet(feature: &str) -> Error {
    refused(
        "act.not_yet",
        format!("{feature} is unavailable"),
        "use stand or walk_to on a rigid thing",
    )
}
