use crate::feet::{Footwork, Plant, Walker};
use crate::swing::sole_samples;
use crate::float::{Hull, Pool};
use crate::order::{Order, located, refused};
use crate::rows::{ShotGrid, body_rows, event_rows, too_large};
use crate::walk::{Walk, length, rounded};
use rendom_core::math::{Vec3, add, scale, sub, turn_around};
use rendom_core::{Error, Name, Place, Strikes, Tick};
use rendom_scene::{
    Act, Base, BaseStep, Build, Channel, ClipShare, Deed, Draft, Ease, Goal, Layer, Object, ObjectState,
    Performance, PerformanceNotes, Performed, Snapshot, WorldBox, WriterSpan, act_strikes,
};
use rendom_solid::{Capsule, Route, RouteBlock, Solid, What};
use std::cell::RefCell;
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
    Walk { base: Base, walk: Walk, feet: Option<Box<Footwork>> },
    Clip { base: Base, index: u32, slot: usize, duration: f32, blend: f32 },
    FloatOn(Hull),
    Gaze { target: Goal, share: f32 },
}

impl Action {
    pub(crate) fn arrival(&self) -> Tick {
        match &self.movement {
            Movement::Walk { walk, feet: Some(feet), .. } => walk.ends().max(feet.ends()),
            _ => self.ends,
        }
    }

    pub(crate) fn base(&self, tick: Tick) -> Result<Option<Base>, Error> {
        Ok(match &self.movement {
            Movement::Stand(base) => Some(*base),
            Movement::Walk { base, walk, feet } => Some(match feet {
                Some(feet) => feet.base(*base, tick),
                None => Base { place: walk.place(tick), ..*base },
            }),
            Movement::Clip { base, index, slot, duration, blend } => {
                let mut pose = *base;
                let elapsed = (tick - self.starts).seconds().clamp(0.0, (self.ends - self.starts).seconds()) as f32;
                let u = if *blend > 0.0 { (elapsed / blend).min(1.0) } else { 1.0 };
                let share = u * u * (3.0 - 2.0 * u);
                for clip in &mut pose.clips {
                    clip.weight *= 1.0 - share;
                }
                pose.clips[*slot] = ClipShare {
                    clip: *index, time: elapsed.min(duration.next_down().max(0.0)), weight: share,
                };
                Some(pose)
            }
            Movement::FloatOn(hull) => Some(hull.pose(tick.min(self.ends))
                .map_err(|error| located(error, self.place.clone()))?),
            Movement::Gaze { .. } => None,
        })
    }

    fn writers(&self) -> impl Iterator<Item = WriterSpan> + '_ {
        let span = self.writer();
        let goals = match &self.movement {
            Movement::Walk { feet: Some(feet), .. } => Some(feet.goals(self.starts)),
            _ => None,
        };
        std::iter::once(span).chain(goals.into_iter().flatten().map(move |goal| {
            WriterSpan { layer: Layer::Limb(goal.limb), ..self.writer() }
        }))
    }

    fn writer(&self) -> WriterSpan {
        WriterSpan {
            who: self.act.who.clone(),
            layer: self.writer.clone(),
            ticks: self.starts..self.arrival().max(self.starts + Tick(1)),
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

#[derive(Clone, Copy)]
struct Bounds {
    low: Vec3,
    high: Vec3,
}

impl Bounds {
    fn enclosing(points: impl IntoIterator<Item = Vec3>, below: Vec3, above: Vec3) -> Self {
        let mut low = [f32::INFINITY; 3];
        let mut high = [f32::NEG_INFINITY; 3];
        for point in points {
            for axis in 0..3 {
                low[axis] = low[axis].min(point[axis]);
                high[axis] = high[axis].max(point[axis]);
            }
        }
        let farthest = low
            .into_iter()
            .chain(high)
            .map(f32::abs)
            .fold(0.0, f32::max);
        let pad = [0.001 + 8.0 * f32::EPSILON * farthest; 3];
        Self {
            low: sub(sub(low, below), pad),
            high: add(add(high, above), pad),
        }
    }

    fn body(space: WorldBox) -> Self {
        Self::enclosing(space.corners(), [0.0; 3], [0.0; 3])
    }

    fn overlaps(self, other: Self) -> bool {
        (0..3).all(|axis| self.low[axis] <= other.high[axis] && other.low[axis] <= self.high[axis])
    }

    fn union(self, other: Self) -> Self {
        Self {
            low: std::array::from_fn(|axis| self.low[axis].min(other.low[axis])),
            high: std::array::from_fn(|axis| self.high[axis].max(other.high[axis])),
        }
    }
}

fn blocked(object: &Object, hit: RouteBlock) -> Error {
    refused(
        "act.blocked",
        format!("{} meets {} at {:?}", object.name, hit.thing, hit.place),
        "add a by waypoint around the obstacle or increase the stop distance",
    )
}

fn capsule_for(space: WorldBox) -> (Capsule, f32) {
    let half = space
        .corners()
        .into_iter()
        .map(|corner| sub(corner, space.middle))
        .fold([0.0_f32; 3], |a, b| {
            std::array::from_fn(|axis| a[axis].max(b[axis].abs()))
        });
    let radius = length([half[0], half[1], 0.0]);
    (Capsule { radius, height: (2.0 * half[2]).max(2.0 * radius) }, half[2])
}

struct RouteRead {
    who: Name,
    tick: Tick,
    bounds: Vec<Bounds>,
    place: Place,
}

enum PlanningPose<'a> {
    Required {
        order: Option<&'a Order>,
        act: &'a Name,
    },
    Bystander,
}

/// Performs scene acts first, then accepts additional declarations in order.
pub struct Play<'s> {
    pub(crate) draft: Draft,
    solid: &'s Solid,
    pools: BTreeMap<Name, Arc<Pool>>,
    pub(crate) strikes: Strikes,
    pub(crate) made: Strikes,
    pub(crate) actions: BTreeMap<Name, Vec<Action>>,
    pub(crate) channels: BTreeMap<Name, BTreeMap<Name, Channel>>,
    reads: Vec<Read>,
    routes: Vec<RouteRead>,
    objects: BTreeMap<Name, usize>,
    walkers: RefCell<BTreeMap<(Name, [u32; 3]), Option<Arc<Walker>>>>,
    resting: Vec<Option<(ObjectState, Option<Bounds>)>>,
    reachable: Vec<Option<Bounds>>,
    unsupported: Vec<bool>,
    authored_writers: BTreeMap<Name, Vec<WriterSpan>>,
    pub(crate) left_out: BTreeSet<Name>,
    pub(crate) held: BTreeSet<Name>,
    pub(crate) route_warnings: BTreeSet<String>,
    pub(crate) channel_places: BTreeMap<Name, Place>,
    foot_ends: BTreeMap<Name, Tick>,
}

impl<'s> Play<'s> {
    pub fn new(draft: Draft, solid: &'s Solid) -> Result<Self, Error> {
        let mut order = Order::new(&draft)?;
        let objects = draft
            .scene()
            .objects
            .iter()
            .enumerate()
            .map(|(row, object)| (object.name.clone(), row))
            .collect();
        let resting: Vec<_> = draft
            .scene()
            .objects
            .iter()
            .map(|object| {
                draft.resting_body(object).map(|state| {
                    let bounds = state.space().ok().map(Bounds::body);
                    (state, bounds)
                })
            })
            .collect();
        let reachable = resting
            .iter()
            .map(|rest| rest.as_ref().and_then(|(_, bounds)| *bounds))
            .collect();
        let omitted: BTreeSet<_> = solid.left_out().iter().collect();
        let unsupported = draft
            .scene()
            .objects
            .iter()
            .map(|object| omitted.contains(&object.name))
            .collect();
        let mut authored_writers = BTreeMap::<Name, Vec<_>>::new();
        for span in draft.authored_writers(None)? {
            authored_writers
                .entry(span.who.clone())
                .or_default()
                .push(span);
        }
        let mut play = Self {
            strikes: draft.time().strikes.clone(),
            draft,
            solid,
            pools: BTreeMap::new(),
            made: Strikes::default(),
            actions: BTreeMap::new(),
            channels: BTreeMap::new(),
            reads: Vec::new(),
            routes: Vec::new(),
            objects,
            walkers: RefCell::new(BTreeMap::new()),
            resting,
            reachable,
            unsupported,
            authored_writers,
            left_out: BTreeSet::new(),
            held: BTreeSet::new(),
            route_warnings: BTreeSet::new(),
            channel_places: BTreeMap::new(),
            foot_ends: BTreeMap::new(),
        };
        while let Some((act, place)) = order.next(&play.draft, &play.strikes)? {
            play.declare(act, &place, Some(&order))
                .map_err(|error| located(error, place))?;
        }
        Ok(play)
    }

    /// Scene data used to resolve names and seed script choices.
    pub fn scene(&self) -> &rendom_scene::Scene {
        self.draft.scene()
    }

    /// The first tick outside the film.
    pub fn end(&self) -> Tick {
        self.draft.time().end
    }

    /// Work a declaration can do against the authored bodies and preceding acts.
    pub fn act_work(&self) -> usize {
        32 + self.objects.len() + self.made.0.len() / 2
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
            let next = "give the act a unique name";
            let mut fault = refused(
                "perform.two_writers",
                format!("the strikes of {} already have a writer", act.name),
                next,
            );
            if let Some(first) = self.actions.values().flatten().find(|action| action.act.name == act.name) {
                fault.more.push(located(
                    refused("perform.two_writers", format!("first declaration of {}", act.name), next),
                    first.place.clone(),
                ));
            }
            return Err(fault);
        }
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
        self.strikes.0.insert(starts_name.clone(), starts);
        let result = self.plan_act(act, place, order, starts, end, ends_name);
        if result.is_err() {
            self.strikes.0.remove(&starts_name);
        } else {
            self.made.0.insert(starts_name, starts);
        }
        result
    }

    fn plan_act(
        &mut self,
        act: Act,
        place: &Place,
        order: Option<&Order>,
        starts: Tick,
        end: Tick,
        ends_name: Name,
    ) -> Result<Span, Error> {
        let subject = self.object(&act.who)?;
        let mut spans: Vec<_> = self
            .authored_writers
            .get(&act.who)
            .into_iter()
            .flatten()
            .cloned()
            .chain(
                self.actions
                    .get(&act.who)
                    .into_iter()
                    .flatten()
                    .flat_map(Action::writers),
            )
            .chain(self.channel_places.iter().filter_map(|(name, place)| {
                self.channel_writer(name, place)
                    .filter(|span| span.who == act.who)
            }))
            .collect();
        let layers = act.deed.layers(subject);
        let first = spans.len();
        spans.extend(layers.into_iter().map(|layer| WriterSpan {
            who: act.who.clone(),
            layer,
            ticks: starts..starts + Tick(1),
            writer: act.name.clone(),
            place: Some(place.clone()),
        }));
        rendom_scene::check_writers(&spans)?;
        spans.truncate(first);
        let mut read = Vec::new();
        let mut held = BTreeSet::new();
        let mut route_read = Vec::new();
        let base = if matches!(act.deed, Deed::LookAt { .. }) {
            None
        } else {
            self.planning_body(
                subject,
                starts,
                PlanningPose::Required {
                    order,
                    act: &act.name,
                },
                &mut held,
            )?
            .pose
            .base
        };
        let mut ends = starts;
        let mut omissions = BTreeSet::new();
        let next_base_start = || {
            self.draft.scene().acts.iter()
                .filter(|next| next.who == act.who && next.name != act.name
                    && !matches!(next.deed, Deed::LookAt { .. }))
                .filter_map(|next| next.from.resolve(&self.strikes).ok())
                .filter(|&at| at > starts)
                .min()
                .unwrap_or(end)
        };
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
            Deed::WalkTo {
                to,
                by,
                stop,
                pace,
                stride,
                cadence,
                crouch,
                turn_rate,
                body_lead,
                reaim_limit,
                toe_clearance,
            } => {
                let knobs = rendom_scene::WalkKnobs {
                    stride: *stride,
                    cadence: *cadence,
                    crouch: *crouch,
                    turn_rate: *turn_rate,
                    body_lead: *body_lead,
                    reaim_limit: *reaim_limit,
                    toe_clearance: *toe_clearance,
                };
                knobs.check()?;
                let asked_pace = *pace;
                let base = require_base(subject, base)?;
                let space = Self::body_with_base(subject, base);
                let walker = self.walker(subject, space)?;
                let pace = pace.unwrap_or_else(|| {
                    if let (Some(s), Some(c)) = (knobs.stride, knobs.cadence) {
                        s * c
                    } else {
                        walker.as_ref().map_or(1.4, |walker| walker.speed())
                    }
                });
                let tread_margin = if walker.is_some() { (space.size[2] * 0.10).min(0.18) } else { 0.0 };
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
                if by.is_empty() && points.len() == 2 {
                    let (body, _) = capsule_for(self.box_at(subject, starts)?);
                    match rendom_solid::route(points[0], points[1], body.radius, |from, to| {
                        self.check_path(subject, starts, &[from, to], tread_margin, &mut held, &mut route_read)
                            .map(|(_, hit)| hit)
                    })? {
                        Route::Clear(route) => points = route,
                        Route::Blocked(hit) => return Err(blocked(subject, hit)),
                        Route::Exhausted(hit) => return Err(refused(
                            "act.route_search_ended",
                            format!("{} reached the end of the detour search near {}", subject.name, hit.thing),
                            "give a by waypoint around the obstruction",
                        )),
                        Route::Limit { obstacles } => return Err(refused(
                            "act.route_limit",
                            format!("{} reached the search limit of {obstacles} obstacles", subject.name),
                            "give a by waypoint to guide the route",
                        )),
                    }
                }
                if walker.is_some() {
                    while points.len() > 2 {
                        let last = points.len() - 1;
                        if length(sub(points[last], points[last - 1])) > 0.002 {
                            break;
                        }
                        points.remove(last - 1);
                    }
                }
                let turning = walker.as_ref().filter(|walker| walker.needs_turn(&points, base.turn));
                let sharp = rounded(&points, 0.0);
                let limits: &[f32] = if turning.is_some() { &[0.0] } else { &[0.18, 0.045, 0.0] };
                let mut trims = limits.iter().copied();
                // Take the largest bend cleared by the same rigid sweep used on straights.
                let (route, omitted) = loop {
                    let trim = trims.next().unwrap();
                    let route = if trim > 0.0 {
                        rounded(&points, trim)
                    } else {
                        sharp.clone()
                    };
                    let bend = route.iter().map(|(point, _)| *point).collect::<Vec<_>>();
                    match self.check_path(subject, starts, &bend, tread_margin, &mut held, &mut route_read) {
                        Ok((_, Some(_))) if trim > 0.0 && route.len() > sharp.len() => {}
                        Ok((_, Some(hit))) => return Err(blocked(subject, hit)),
                        result => break (route, result?.0),
                    }
                };
                omissions = omitted;
                let mut pace = pace;
                if let Some(walker) = &walker {
                    let distance = route.windows(2)
                        .map(|pair| length(sub(pair[1].0, pair[0].0)))
                        .sum();
                    let limit = walker.fastest_pace();
                    if asked_pace.is_some() && pace > limit && distance > 0.0 {
                        return Err(refused(
                            "act.pace_too_fast",
                            format!("{} requests {pace} m/s; {}'s leg reach and cadence allow at most {:.3} m/s",
                                act.name, subject.name, (limit * 1000.0).floor() / 1000.0),
                            "lower pace or omit it to use the clip's pace",
                        ));
                    }
                    if asked_pace.is_none() && knobs.stride.is_none() && knobs.cadence.is_none() {
                        pace = pace.min(walker.captured_pace_limit(distance));
                    }
                }
                let departure = if walker.is_some() {
                    starts + Tick::from_seconds(crate::feet::WEIGHT_SHIFT_SECONDS)
                } else {
                    starts
                };
                let walk = Walk::along(departure, &route, pace)?;
                let feet = if let Some(walker) = walker {
                    let mut world = |tick| {
                        let nearby = self.draft.scene().objects.iter().map(|object| {
                            self.planning_body(object, tick, PlanningPose::Bystander, &mut held)
                        }).collect::<Result<Vec<_>, _>>()?;
                        self.solid.at_draft(&self.draft, &nearby)
                    };
                    let mut origins: Vec<_> = self.draft.scene().shots.iter()
                        .filter_map(|shot| shot.from.resolve(&self.strikes).ok())
                        .collect();
                    origins.sort_unstable();
                    let snap = |at: Tick| {
                        let step = rendom_scene::ROW_STEP.0;
                        let n = origins.partition_point(|origin| *origin <= at);
                        let origin = n.checked_sub(1).map_or(Tick(0), |i| origins[i]);
                        let row = origin + Tick(((at - origin).0 + step / 2).div_euclid(step) * step);
                        origins.get(n).map_or(row, |&next| row.min(next))
                    };
                    let feet = walker.plan(&walk, starts, base, space.size, subject.id(),
                        knobs, snap, &mut world)?;
                    Some(Box::new(feet))
                } else {
                    None
                };
                ends = feet.as_ref().map_or_else(|| walk.ends(), |feet| {
                    crate::feet::settled_end(feet.ends().max(walk.ends()), end)
                });
                (Layer::Base, Movement::Walk { base, walk, feet })
            }
            Deed::LookAt { at, lasts, share } => {
                let limb = Name::new("gaze").unwrap();
                if !matches!(&subject.build, Build::Mesh { ik, .. }
                    if ik.iter().any(|goal| goal.name == limb && goal.kind == rendom_scene::IkKind::LookAt))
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
            Deed::Play { clip, lasts, blend } => {
                let mut base = require_base(subject, base)?;
                let Build::Mesh { file, retarget: None, .. } = &subject.build else {
                    return Err(not_yet("play on a body without a local skeletal clip"));
                };
                if !blend.is_finite() || *blend < 0.0
                    || lasts.is_some_and(|lasts| !lasts.is_finite() || lasts <= 0.0)
                {
                    return Err(refused(
                        "act.bad_clip",
                        format!("{} has an invalid clip duration or blend", act.name),
                        "give a positive duration and a nonnegative blend",
                    ));
                }
                let mesh = rendom_mesh::Mesh::read(&self.draft.folder().join(file))?;
                let Some(skeleton) = mesh.skeleton.as_ref() else {
                    return Err(not_yet("play on a body without a skeleton"));
                };
                let Some(index) = skeleton.clip_index(clip) else {
                    return Err(refused(
                        "act.bad_clip", format!("{} has no skeletal clip {clip:?}", subject.name),
                        "give a clip name from the mesh",
                    ));
                };
                ends = lasts.map_or_else(next_base_start, |lasts| {
                    Tick(starts.0.saturating_add(Tick::from_seconds(f64::from(lasts)).0))
                });
                let blend = blend.min((ends - starts).seconds() as f32);
                let slot = if blend == 0.0 {
                    0
                } else {
                    if base.clips.iter().all(|clip| clip.weight == 0.0) {
                        base.clips[0] = ClipShare { clip: 0, time: starts.seconds() as f32, weight: 1.0 };
                    }
                    base.clips.iter().position(|clip| clip.weight == 0.0).ok_or_else(|| {
                        refused("act.clip_mix_full", "the entry pose already uses four clips",
                            "finish the previous blend or play with blend=0")
                    })?
                };
                (Layer::Base, Movement::Clip { base, index: index as u32, slot,
                    duration: skeleton.clips[index].duration, blend })
            }
            Deed::FloatOn { water } => {
                let base = require_base(subject, base)?;
                let size = Self::body_with_base(subject, base).size;
                ends = next_base_start();
                let pool = self.pool(water)?;
                (Layer::Base, Movement::FloatOn(Hull::new(base, size, pool)?))
            }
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
        spans.extend(action.writers());
        rendom_scene::check_writers(&spans)?;
        let subject = self.object(&action.act.who)?;
        if let Some(base) = action.base(starts)? {
            self.check_reads(subject, &action, base)?;
            let row = self.objects[&action.act.who];
            // A resting body has no clock-dependent shape. Accumulate every authored and
            // performed place it can occupy, so a far-away walk never asks for its pose.
            if let Some(reachable) = self.reachable[row] {
                let at_start = match &action.movement {
                    Movement::FloatOn(hull) => Bounds::enclosing(hull.bounds(), [0.0; 3], [0.0; 3]),
                    _ => Bounds::body(Self::body_with_base(subject, base)),
                };
                self.reachable[row] = Some(
                    route_read
                        .iter()
                        .copied()
                        .fold(reachable.union(at_start), Bounds::union),
                );
            }
        }
        self.strikes.0.insert(ends_name.clone(), ends);
        self.made.0.insert(ends_name, ends);
        self.reads.extend(read);
        if !route_read.is_empty() {
            self.routes.push(RouteRead {
                who: action.act.who.clone(),
                tick: starts,
                bounds: route_read,
                place: place.clone(),
            });
        }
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

    fn pool(&mut self, name: &Name) -> Result<Arc<Pool>, Error> {
        if let Some(pool) = self.pools.get(name) {
            return Ok(Arc::clone(pool));
        }
        let film = rendom_scene::Film {
            scene: self.draft.scene(),
            time: self.draft.time(),
            folder: self.draft.folder(),
            rows: None,
        };
        let pool = Arc::new(Pool::prepare(film, name)?);
        self.pools.insert(name.clone(), Arc::clone(&pool));
        Ok(pool)
    }

    fn check_reads(&self, subject: &Object, newer: &Action, base: Base) -> Result<(), Error> {
        if let Some(later) = self
            .actions
            .get(&subject.name)
            .into_iter()
            .flatten()
            .find(|action| action.writer == Layer::Base && action.starts > newer.starts)
            && newer.base(later.starts)? != later.entry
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
            let candidate = newer.base(read.tick)?.unwrap_or(base);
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
        let row = self.objects[&subject.name];
        if self.unsupported[row] {
            return Ok(());
        }
        for route in self
            .routes
            .iter()
            .filter(|route| route.who != subject.name && route.tick >= newer.starts)
        {
            if self
                .action_at(&subject.name, route.tick)
                .is_some_and(|old| old.starts > newer.starts)
            {
                continue;
            }
            let candidate = newer.base(route.tick)?.unwrap_or(base);
            let after = Self::body_with_base(subject, candidate);
            let overlaps = |bounds| route.bounds.iter().any(|part| part.overlaps(bounds));
            let after_near = overlaps(Bounds::body(after));
            if !after_near && self.reachable[row].is_some_and(|bounds| !overlaps(bounds)) {
                continue;
            }
            let before = self.box_at(subject, route.tick).ok();
            if before == Some(after) {
                continue;
            }
            if !after_near && !before.is_some_and(|space| overlaps(Bounds::body(space))) {
                continue;
            }
            let next =
                "declare the obstacle's motion before planning the walk, or use a different time";
            let mut error = located(
                refused(
                    "perform.too_late",
                    format!(
                        "{} would change the route clearance of {} at tick {}",
                        newer.act.name, route.who, route.tick.0
                    ),
                    next,
                ),
                newer.place.clone(),
            );
            error.more.push(located(
                refused(
                    "perform.too_late",
                    format!(
                        "{} already checked the way past {}",
                        route.who, subject.name
                    ),
                    next,
                ),
                route.place.clone(),
            ));
            return Err(error);
        }
        Ok(())
    }

    fn walker(&self, object: &Object, space: WorldBox) -> Result<Option<Arc<Walker>>, Error> {
        let Build::Mesh { file, ik, retarget, .. } = &object.build else {
            return Ok(None);
        };
        if retarget.is_some() {
            return Err(refused(
                "act.walk_rig",
                format!("{} uses live retargeting, which cannot supply the walk's planted leg pose", object.name),
                "bake the retargeted stand and walk clips into the body mesh first",
            ));
        }
        let key = (object.name.clone(), space.size.map(f32::to_bits));
        if let Some(walker) = self.walkers.borrow().get(&key) {
            return Ok(walker.clone());
        }
        let asset = rendom_mesh::Mesh::read(&self.draft.folder().join(file))?;
        let limbs = ["foot_l", "foot_r"].map(|foot| {
            ik.iter().find(|ik| ik.bone.eq_ignore_ascii_case(foot) && rendom_scene::is_foot(&ik.name))
                .map_or_else(|| Name::new(foot).unwrap(), |ik| ik.name.clone())
        });
        let walker = Walker::from_mesh(asset, space, limbs)?.map(Arc::new);
        self.walkers.borrow_mut().insert(key, walker.clone());
        Ok(walker)
    }

    fn body_with_base(object: &Object, base: Base) -> WorldBox {
        let size = object.body();
        WorldBox {
            middle: base.place,
            turn: base.turn,
            size: std::array::from_fn(|axis| size[axis] * base.scale[axis]),
        }
    }

    fn check_path(
        &self,
        object: &Object,
        tick: Tick,
        points: &[Vec3],
        tread_margin: f32,
        held: &mut BTreeSet<Name>,
        checked: &mut Vec<Bounds>,
    ) -> Result<(BTreeSet<Name>, Option<RouteBlock>), Error> {
        if points.len() <= 1 {
            return Ok((BTreeSet::new(), None));
        }
        let (mut body, half_height) = capsule_for(self.box_at(object, tick)?);
        let radius = body.radius;
        body.height = (body.height - tread_margin).max(2.0 * radius);
        let foot = |point| add(point, [0.0, 0.0, tread_margin - half_height]);
        let parts: Vec<_> = points
            .windows(2)
            .map(|pair| {
                Bounds::enclosing(
                    [foot(pair[0]), foot(pair[1])],
                    [radius, radius, 0.0],
                    [radius, radius, body.height],
                )
            })
            .collect();
        checked.extend_from_slice(&parts);
        let objects = &self.draft.scene().objects;
        let mut posed = BTreeMap::new();
        let mut candidates = Vec::new();
        let mut left_out: BTreeSet<_> = self.solid.left_out().iter().cloned().collect();
        for (row, other) in objects.iter().enumerate() {
            // Still objects keep their authored boxes. The keyed bodies are also checked for
            // unknown times, including distant bodies that need to be named in act show.
            if self.reachable[row]
                .is_some_and(|bounds| !parts.iter().any(|part| part.overlaps(bounds)))
            {
                continue;
            }
            let bounds = if let Some((_, bounds)) = &self.resting[row]
                && !self.actions.contains_key(&other.name)
            {
                *bounds
            } else {
                let state = self.planning_body(other, tick, PlanningPose::Bystander, held)?;
                let bounds = state.space().ok().map(Bounds::body);
                posed.insert(row, state);
                bounds
            };
            if self.unsupported[row] || other.name == object.name {
                continue;
            }
            if let Some(bounds) = bounds {
                if parts.iter().any(|part| part.overlaps(bounds)) {
                    candidates.push((row, bounds));
                }
            } else {
                left_out.insert(other.name.clone());
            }
        }
        if candidates.is_empty() {
            return Ok((left_out, None));
        }
        let bodies: Vec<_> = (0..objects.len())
            .map(|row| {
                posed
                    .remove(&row)
                    .unwrap_or_else(|| self.resting[row].as_ref().unwrap().0.clone())
            })
            .collect();
        let here = self.solid.at_draft(&self.draft, &bodies)?;
        left_out.extend(here.left_out().cloned());
        for (row, bounds) in candidates {
            let other = &objects[row];
            if left_out.contains(&other.name) {
                continue;
            }
            for (pair, part) in points.windows(2).zip(&parts) {
                if !part.overlaps(bounds) {
                    continue;
                }
                if let Some(hit) =
                    here.sweep(body, foot(pair[0]), foot(pair[1]), What::Only(&other.name))?
                {
                    return Ok((left_out, Some(RouteBlock {
                        thing: other.name.clone(),
                        place: hit.touch.place,
                        low: bounds.low,
                        high: bounds.high,
                    })));
                }
            }
        }
        Ok((left_out, None))
    }

    pub(crate) fn object(&self, who: &Name) -> Result<&Object, Error> {
        self.objects
            .get(who)
            .map(|&row| &self.draft.scene().objects[row])
            .ok_or_else(|| {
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
                    .planning_body(
                        self.object(name)?,
                        tick,
                        PlanningPose::Required { order, act },
                        held,
                    )?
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
        needed: PlanningPose<'_>,
        held: &mut BTreeSet<Name>,
    ) -> Result<rendom_scene::ObjectState, Error> {
        let base = self
            .action_at(&object.name, tick)
            .map(|action| action.base(tick))
            .transpose()?
            .flatten();
        if let Some(index) = object
            .keys
            .iter()
            .position(|key| key.at.resolve(&self.strikes).is_err())
        {
            if let PlanningPose::Required { order, act } = needed {
                let unknown = &object.keys[index].at;
                let future = order.is_some_and(|order| order.waits_until_end(unknown, act))
                    || (unknown.strike.as_ref() == Some(&act_strikes(act)[1])
                        && unknown.plus.0 >= 0);
                let same_pose = index.checked_sub(1).is_some_and(|previous| {
                    let key = &object.keys[previous];
                    key.at
                        .resolve(&self.strikes)
                        .is_ok_and(|at| at == tick || (at < tick && key.ease == Ease::Hold))
                });
                if !future || !same_pose {
                    let next = "set the preceding key to hold, start on that key, or give the moving key a clock time";
                    let mut error = refused(
                        "act.circle",
                        format!(
                            "{} needs the pose of {} before its key {} is known",
                            act, object.name, index
                        ),
                        next,
                    );
                    let key_path = format!("/objects/{}/keys/{index}", self.objects[&object.name]);
                    error.more.push(located(
                        refused(
                            "act.circle",
                            format!("the time of this key on {} is still unknown", object.name),
                            next,
                        ),
                        self.draft.place(&key_path),
                    ));
                    return Err(error);
                }
            }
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
            .map(|action| action.base(tick))
            .transpose()?
            .flatten();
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
            .flat_map(Action::writers)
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
                if let Some(after) = action.base(action.starts)? {
                    if (grid.first..grid.end).contains(&action.starts)
                        && let Some(before) = action.entry
                    {
                        changes
                            .entry(action.starts)
                            .and_modify(|step: &mut BaseStep| step.after = after)
                            .or_insert(BaseStep { before, after });
                    }
                    let end = self.foot_end(action);
                    if matches!(action.movement, Movement::Walk { .. } | Movement::FloatOn(_))
                        && (grid.first..grid.end).contains(&end)
                        && let Some(at) = action.base(end)?
                    {
                        changes.entry(end).or_insert(BaseStep {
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

    pub(crate) fn foot_end(&self, action: &Action) -> Tick {
        self.foot_ends.get(&action.act.name).copied().unwrap_or(action.ends)
    }

    fn foot_problem(
        &self, actor: &Object, plant: &Plant, tick: Tick,
    ) -> Result<Option<Error>, Error> {
        let bodies = self.draft.scene().objects.iter().map(|object| {
            let base = self.action_at(&object.name, tick)
                .map(|action| action.base(tick)).transpose()?.flatten();
            self.draft.body_at(object, &self.strikes, tick, base)
        }).collect::<Result<Vec<_>, _>>()?;
        let world = self.solid.at_draft(&self.draft, &bodies)?;
        let name_of = |id| {
            &self.draft.scene().objects.iter().find(|object| object.id() == id)
                .expect("rigid geometry belongs to a scene object").name
        };
        let still_supports = world.support_space(plant.ground).is_some_and(|space| {
            let anchor = rendom_mesh::mesh_to_world_point(
                plant.anchor, space.middle, space.turn, space.size, [0.0; 3], [1.0; 3],
            );
            space == plant.support && length(sub(anchor, plant.sole)) <= 0.0005
        });
        if !still_supports {
            return Ok(Some(refused(
                "act.moving_support",
                format!("{} moves, turns or disappears while a foot is planted", name_of(plant.ground)),
                "keep that support still until lift-off, or use a different landing",
            )));
        }
        let [a, b, c, d, heel, ball, centre] = plant.footprint;
        for point in [heel, ball, centre].into_iter().chain(sole_samples([a, b, c, d])) {
            let above = world.ground_below(add(point, [0.0, 0.0, 0.30]), 0.31, actor.id())?
                .filter(|hit| hit.place[2] > point[2] + 0.008)
                .map(|hit| hit.thing);
            let intruder = if above.is_some() {
                above
            } else {
                // A taller object can enclose the start of the downward ray.
                let at = add(point, [0.0, 0.0, 0.010]);
                let probe = Capsule { radius: 0.001, height: 0.002 };
                world.sweep_ignoring(probe, at, at, actor.id())?.map(|hit| hit.touch.thing)
            };
            if let Some(id) = intruder {
                return Ok(Some(refused(
                    "act.support_intrusion",
                    format!("{} rises into a planted foot at {:.3} s", name_of(id), tick.seconds()),
                    "keep that surface below the sole until lift-off, or use a different landing",
                )));
            }
        }
        Ok(None)
    }

    fn check_plants(&self) -> Result<BTreeMap<Name, Tick>, Error> {
        let mut releases = BTreeMap::new();
        for (name, actions) in &self.actions {
            let actor = self.object(name)?;
            if !actions.iter().any(|a| matches!(a.movement, Movement::Walk { feet: Some(_), .. })) {
                continue;
            }
            // Validate after authored and scripted strikes resolve. A key after
            // a held stance leaves it still. A newly resolved interpolation can
            // change what was held provisionally during landing selection.
            let mut cuts = BTreeSet::new();
            let mut moving = Vec::new();
            for (row, object) in self.draft.scene().objects.iter().enumerate() {
                if object.id() == actor.id() || self.unsupported[row] {
                    continue;
                }
                let keys = object.keys.iter().map(|key| {
                    Ok((key.at.resolve(&self.strikes)?, key.ease))
                }).collect::<Result<Vec<_>, Error>>()?;
                cuts.extend(keys.iter().map(|&(tick, _)| tick));
                moving.extend(keys.windows(2).filter_map(|pair| {
                    (pair[0].1 != Ease::Hold).then_some(pair[0].0..pair[1].0)
                }));
                for action in self.actions.get(&object.name).into_iter().flatten() {
                    if action.writer == Layer::Base {
                        cuts.insert(action.starts);
                        if matches!(action.movement, Movement::Walk { .. } | Movement::FloatOn(_)) {
                            cuts.insert(action.arrival());
                            moving.push(action.starts..action.arrival());
                        }
                    }
                }
                if keys.is_empty() && self.resting[row].is_none() {
                    moving.push(Tick(0)..self.end());
                }
            }
            for (index, action) in actions.iter().enumerate() {
                let Movement::Walk { feet: Some(feet), .. } = &action.movement else { continue };
                let arrival = action.arrival();
                let mut release = actions[index + 1..].iter().find(|next| next.writer == Layer::Base)
                    .map_or(action.ends, |next| action.ends.min(next.starts));
                if !cuts.is_empty() || !moving.is_empty() {
                    for (from, lift, plant) in feet.plants(release) {
                        let until = lift.min(release);
                        if from >= until {
                            continue;
                        }
                        let mut samples = BTreeSet::from([from]);
                        samples.extend(cuts.range(from..until).copied());
                        for span in &moving {
                            let start = span.start.max(from);
                            let end = span.end.min(until);
                            if start < end {
                                samples.extend((start.0..end.0).step_by(rendom_scene::ROW_STEP.0 as usize).map(Tick));
                                samples.insert(end - Tick(1));
                            }
                        }
                        for tick in samples {
                            if let Some(fault) = self.foot_problem(actor, plant, tick)? {
                                if tick < arrival || tick == from {
                                    return Err(located(fault, action.place.clone()));
                                }
                                // The extra release is optional after the last
                                // touchdown. Hand control back before terrain moves.
                                release = release.min(tick);
                                break;
                            }
                        }
                    }
                }
                if release != action.ends {
                    releases.insert(action.act.name.clone(), release);
                }
            }
        }
        Ok(releases)
    }

    pub(crate) fn validate(&mut self) -> Result<Vec<ShotGrid>, Error> {
        if !self.draft.scene().scripts.is_empty() {
            Order::new(&self.draft)?.check_terminal(&self.draft, &self.strikes, false)?;
        }
        let grids = self.grids()?;
        for action in self.actions.values().flatten() {
            let Deed::FloatOn { water } = &action.act.deed else { continue };
            if let Some(bed) = &self.pools[water].bed
                && let Some(mover) = self.actions.get(bed).into_iter().flatten().find(|mover| mover.writer == Layer::Base)
            {
                return Err(located(refused(
                    "water.bed_moves", format!("the bed {bed} of {water} is led by {}", mover.act.name),
                    "name a stationary rigid bed for the pool",
                ), mover.place.clone()));
            }
        }
        let spans = self.writer_spans();
        self.draft.check_writers(Some(&self.strikes), &spans)?;
        self.foot_ends = self.check_plants()?;
        for action in self.actions.values().flatten() {
            if let Movement::Walk { feet: Some(feet), .. } = &action.movement {
                let has_pace = matches!(action.act.deed, Deed::WalkTo { pace: Some(_), .. });
                if feet.speed_ratio() > 1.0 {
                    let next = if has_pace {
                        "lower the pace or choose closer support"
                    } else {
                        "choose closer support or adjust stride and cadence"
                    };
                    return Err(located(refused(
                        "act.swing_speed",
                        format!("{} cannot reach a planned footfall at the clip's swing speed", action.act.who),
                        next,
                    ), action.place.clone()));
                }
                if feet.body_speed_ratio() > 1.0 {
                    let next = if has_pace {
                        "lower the pace or smooth the terrain transition"
                    } else {
                        "smooth the terrain transition or adjust stride and cadence"
                    };
                    return Err(located(refused(
                        "act.body_speed",
                        format!("{} would move faster than its pelvis speed limit", action.act.who),
                        next,
                    ), action.place.clone()));
                }
            }
        }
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
                            Layer::Base => {
                                let row = if matches!(action.movement, Movement::Walk { feet: Some(_), .. } | Movement::Clip { .. }) {
                                    128
                                } else { 30 };
                                base = base.max(row);
                            },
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
        let authored: BTreeSet<_> = self.draft.scene().acts.iter().map(|act| &act.name).collect();
        let directed_acts = self.actions.values().flatten()
            .filter(|action| !authored.contains(&action.act.name))
            .map(|action| rendom_scene::DirectedAct {
                name: action.act.name.clone(),
                who: action.act.who.clone(),
                source: action.place.clone(),
            }).collect();
        PerformanceNotes {
            directed_acts,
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
