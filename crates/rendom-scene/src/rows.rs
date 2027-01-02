//! Sampling a shot's body and channel columns on its own row grid.

use crate::performance::{ROW_STEP, missing, perform_error};
use crate::{Base, Build, ClipShare, Film, LimbGoal, Object, Performed, Pose, Scene};
use rendom_core::math::{Turn, Vec3, slerp};
use rendom_core::{Column, Error, Name, Table, Tick};

#[derive(Clone, Copy)]
pub(crate) struct Rows {
    a: usize,
    b: usize,
    mix: f32,
}

impl Performed {
    /// Validate the row columns and the transitions that readers interpolate.
    pub(crate) fn check_bodies(
        &self,
        scene: &Scene,
        strikes: &rendom_core::Strikes,
    ) -> Result<(), Error> {
        for (name, table) in &self.bodies {
            let object = scene.object(name.as_str()).ok_or_else(|| {
                perform_error(
                    "perform.bad_rows",
                    format!("rows name unknown object {name}"),
                    "supply body rows for objects in the scene",
                )
            })?;
            if !crate::writers::admits_rows(object) {
                return Err(perform_error(
                    "perform.two_writers",
                    format!("rows and build both lead {name}"),
                    "supply rows for a body without an operator graph or bake",
                ));
            }
            if !matches!(object.build, Build::Mesh { .. }) {
                self.check_clips(name, 0)?;
            }
            for (column, data) in &table.columns {
                let finite = match data {
                    Column::F32(values) => values.iter().all(|v| v.is_finite()),
                    Column::Vec3(values) => values.iter().flatten().all(|v| v.is_finite()),
                    Column::Turn(values) => values.iter().flatten().all(|v| v.is_finite()),
                    Column::U32(_) => true,
                    _ => false,
                };
                let word = column.as_str();
                if !finite {
                    return Err(bad(word));
                }
                if let Some((limb, _field)) = word
                    .strip_prefix("ik.")
                    .and_then(|suffix| suffix.rsplit_once('.'))
                {
                    if !matches!(&object.build, Build::Mesh { ik, .. }
                        if ["foot_l", "foot_r"].contains(&limb) || ik.iter().any(|entry| entry.name.as_str() == limb))
                    {
                        return Err(crate::check::not_yet("a goal for a limb without mesh IK"));
                    }
                }
            }
            if table.rows() == 0 {
                return Err(bad("body"));
            }
            for a in 0..table.rows() {
                let b = (a + 1).min(table.rows() - 1);
                let tick = (self.first + Tick(a as i64 * ROW_STEP.0)).min(self.known);
                let pose = self.pose(object, Rows { a, b: a, mix: 0.0 })?;
                let next_tick = (tick + ROW_STEP).min(self.known);
                let between = tick + Tick((next_tick - tick).0 / 2);
                let middle = self.pose_at_tick(object, Rows { a, b, mix: 0.5 }, between)?;
                for goal in pose.goals.iter().chain(&middle.goals) {
                    if !(0.0..=1.0).contains(&goal.weight) {
                        return Err(bad("limb weight"));
                    }
                    if table.rows() == 1 && self.end.is_some() && goal.weight > 0.0 {
                        return Err(perform_error(
                            "perform.goal_cut",
                            format!("goal {} stands in one row", goal.limb),
                            "add a row with this target and zero weight at birth and at end",
                        ));
                    }
                    if goal.weight > 0.0
                        && let Build::Mesh { ik, .. } = &object.build
                        && let Some(control) = ik.iter().find(|ik| ik.name == goal.limb)
                    {
                        for link in &scene.links {
                            let shared = (link.a == *name && link.bone_a.eq_ignore_ascii_case(&control.bone))
                                || (link.b == *name && link.bone_b.eq_ignore_ascii_case(&control.bone));
                            if link.weight == 0.0 || !shared { continue; }
                            let start = link.from.as_ref().map(|t| t.resolve(strikes))
                                .transpose()?.unwrap_or(self.first);
                            let end = link.to.as_ref().map(|t| t.resolve(strikes))
                                .transpose()?.unwrap_or(Tick(i64::MAX));
                            if start <= next_tick && tick < end {
                                return Err(perform_error(
                                    "perform.two_writers",
                                    format!("{} and the performed goal {} both lead {}.{}", link.name, goal.limb, name, control.bone),
                                    "use a different limb or end the link before the goal",
                                ));
                            }
                        }
                    }
                }
                if matches!(
                    &object.build,
                    Build::Mesh {
                        retarget: Some(_),
                        ..
                    }
                ) && pose
                    .base
                    .is_some_and(|base| base.clips.iter().any(|clip| clip.weight != 0.0))
                {
                    return Err(crate::check::not_yet(
                        "clip shares on a live retargeted mesh",
                    ));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn at(&self, tick: Tick) -> Result<Rows, Error> {
        if tick < self.first || self.end.is_some_and(|end| tick >= end) {
            return Err(outside(tick));
        }
        if tick > self.known {
            return Err(perform_error(
                "perform.pending",
                format!("rows at tick {} are pending", tick.0),
                "ask again after the performance reaches that tick",
            ));
        }
        let offset = tick.0 - self.first.0;
        let start = offset / ROW_STEP.0 * ROW_STEP.0;
        let index = start / ROW_STEP.0;
        let end = (start + ROW_STEP.0).min(self.known.0 - self.first.0);
        let a = index as usize;
        let advanced = offset - start;
        if advanced == 0 {
            Ok(Rows { a, b: a, mix: 0.0 })
        } else if offset == end {
            Ok(Rows {
                a: a + 1,
                b: a + 1,
                mix: 0.0,
            })
        } else {
            Ok(Rows {
                a,
                b: a + 1,
                mix: advanced as f32 / (end - start) as f32,
            })
        }
    }

    /// Checks the active clip indices against a body's loaded skeleton.
    pub fn check_clips(&self, name: &Name, count: usize) -> Result<(), Error> {
        let Some(table) = self.bodies.get(name) else { return Ok(()) };
        let checking = |index: u32, weight: f32| -> Result<(), Error> {
            if weight != 0.0 && index as usize >= count {
                return Err(perform_error("perform.bad_clip",
                    format!("body {name} has no clip {index}"),
                    "use a clip index in the body's loaded skeleton"));
            }
            Ok(())
        };
        if let Some(steps) = self.steps.get(name) {
            for step in steps.values() {
                for clip in step.before.clips.into_iter().chain(step.after.clips) {
                    checking(clip.clip, clip.weight)?;
                }
            }
        }
        for (index, _, weight) in CLIP_COLUMNS {
            let Some(Column::U32(indices)) = table.column(index) else { continue };
            let Some(Column::F32(weights)) = table.column(weight) else { continue };
            for (&index, &weight) in indices.iter().zip(weights) {
                checking(index, weight)?;
            }
        }
        Ok(())
    }

    /// Events may reach farther back than the first retained pose row.
    pub fn events_after(&self, tick: Tick) -> Result<std::ops::Range<usize>, Error> {
        if tick < self.events_since {
            return Err(outside(tick));
        }
        if tick > self.known
            && !(Some(tick) == self.end && self.events.i32s("tick").and_then(|ticks| ticks.last())
                .is_some_and(|last| i64::from(*last) == tick.0))
        {
            self.at(tick)?;
        }
        if self.events.columns.is_empty() {
            return Ok(0..0);
        }
        let ticks = self.events.i32s("tick").ok_or_else(|| bad("events.tick"))?;
        Ok(ticks.partition_point(|event| i64::from(*event) < tick.0)..ticks.len())
    }

    pub(crate) fn pose(&self, object: &Object, rows: Rows) -> Result<Pose, Error> {
        let Some(table) = self.bodies.get(&object.name) else {
            return Ok(Pose::default());
        };
        let base = body_base(table, rows)?;
        let goals = table.goals.iter()
            .filter_map(|columns| limb(table, rows, columns).transpose())
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Pose { base, goals })
    }

    pub(crate) fn pose_at_tick(&self, object: &Object, rows: Rows, tick: Tick) -> Result<Pose, Error> {
        let Some(steps) = self.steps.get(&object.name) else { return self.pose(object, rows) };
        let row_time = |index: usize| (self.first + Tick(index as i64 * ROW_STEP.0)).min(self.known);
        let mut first = row_time(rows.a);
        let mut last = row_time(rows.b);
        let left = steps.range(first..=tick).next_back();
        let right = steps.range((std::ops::Bound::Excluded(tick), std::ops::Bound::Included(last))).next();
        if left.is_none() && right.is_none() {
            return self.pose(object, rows);
        }
        let table = &self.bodies[&object.name];
        let from = if let Some((&at, step)) = left {
            first = at;
            Some(step.after)
        } else {
            body_base(table, Rows { a: rows.a, b: rows.a, mix: 0.0 })?
        };
        let to = if let Some((&at, step)) = right {
            last = at;
            Some(step.before)
        } else {
            body_base(table, Rows { a: rows.b, b: rows.b, mix: 0.0 })?
        };
        let base = from.map(|from| {
            let Some(to) = to else { return from };
            if last <= first || tick == first { return from; }
            let mix = (tick - first).0 as f32 / (last - first).0 as f32;
            let clips = std::array::from_fn(|i| {
                let (a, b) = (from.clips[i], to.clips[i]);
                if a.clip != b.clip {
                    return a;
                }
                ClipShare {
                    clip: a.clip,
                    time: linear(a.time, b.time, mix),
                    weight: linear(a.weight, b.weight, mix),
                }
            });
            Base { place: vector(from.place, to.place, mix), turn: turns(from.turn, to.turn, mix),
                scale: vector(from.scale, to.scale, mix), clips }
        });
        // Clip identities can change across an explicit base cut. Interpolate
        // only within the cut's side, while goals still use the full row pair.
        let goals = table.goals.iter()
            .filter_map(|columns| limb(table, rows, columns).transpose())
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Pose { base, goals })
    }

    pub(crate) fn add_channels(
        &self,
        rows: Rows,
        values: &mut std::collections::BTreeMap<Name, f32>,
    ) -> Result<(), Error> {
        for (name, channel) in &self.channels {
            let from = read(Some(&channel.values), rows.a, name.as_str())?;
            let value = if channel.steps {
                from
            } else {
                linear(
                    from,
                    read(Some(&channel.values), rows.b, name.as_str())?,
                    rows.mix,
                )
            };
            if let Some(slot) = values.get_mut(name) {
                *slot = value;
            } else {
                values.insert(name.clone(), value);
            }
        }
        Ok(())
    }
}

impl Film<'_> {
    /// Includes authored tracks and the channels delivered by a finished performance.
    pub fn has_track_matching(&self, matches: impl Fn(&Name) -> bool) -> bool {
        self.scene.tracks.keys().any(&matches)
            || self.rows.is_some_and(|rows| rows.shots.values().any(|shot| shot.channels.keys().any(&matches)))
    }

    /// Whether a track or performance channel has a value above the given threshold.
    pub fn track_exceeds(&self, name: &Name, threshold: f32) -> bool {
        self.scene.tracks.get(name).is_some_and(|track| track.keys.iter().any(|key| key.value > threshold))
            || self.rows.is_some_and(|rows| rows.shots.values().any(|shot| {
                shot.channels.get(name).is_some_and(|channel| channel.values.iter().any(|&value| value > threshold))
            }))
    }

    /// The authored limbs whose fallback can change during a cut history.
    pub fn led_limbs(&self) -> impl Iterator<Item = (&Name, Name, &rendom_core::When)> {
        self.scene.acts.iter().flat_map(|act| {
            self.scene.object(act.who.as_str()).into_iter()
                .flat_map(|object| act.deed.layers(object))
                .filter_map(|layer| match layer {
                    crate::Layer::Limb(limb) => Some((&act.who, limb, &act.from)),
                    crate::Layer::Base => None,
                })
        })
    }

    /// Whether this object's base can be changed by authored keys or performance rows.
    pub fn can_lead(&self, object: &Object) -> bool {
        self.scene.can_lead(object)
            || self.rows.is_some_and(|rows| {
                rows.shots.values().any(|shot| {
                    shot.bodies
                        .get(&object.name)
                        .is_some_and(BodyColumns::base_exists)
                })
            })
    }

    pub(crate) fn performed(
        &self,
        shot: &crate::Shot,
        tick: Tick,
        end: Tick,
    ) -> Result<Option<(&Performed, Rows)>, Error> {
        if let Some(performed) = self.rows.and_then(|rows| rows.shots.get(&shot.name)) {
            return Ok(Some((performed, performed.at(tick)?)));
        }
        let strikes = &self.time.strikes;
        if !self.scene.scripts.is_empty()
            || (!self.scene.acts.is_empty() && !crate::performance::required_layers(
                self.scene, strikes, shot.from.resolve(strikes)?, end,
            )?.is_empty())
        {
            return Err(missing(format!("no performance for shot {}", shot.name)));
        }
        Ok(None)
    }

}

impl Scene {
    /// Whether the scene assigns a base writer to this object.
    pub fn can_lead(&self, object: &Object) -> bool {
        !object.keys.is_empty() || self.can_perform_base(object)
    }

    /// Whether a performance can take over the authored base of this object.
    pub fn can_perform_base(&self, object: &Object) -> bool {
        crate::writers::admits_rows(object)
            && (!self.scripts.is_empty() || self.acts.iter().any(|act| {
                act.who == object.name && !matches!(act.deed, crate::Deed::LookAt { .. })
            }))
    }
}

pub(crate) fn outside(tick: Tick) -> Error {
    perform_error(
        "perform.outside",
        format!("tick {} is outside the retained performance", tick.0),
        "ask for a tick within the retained window or shot",
    )
}

fn bad(column: &str) -> Error {
    perform_error(
        "perform.bad_rows",
        format!("invalid or incomplete performance column {column}"),
        "supply the documented column kind and one value per performance row",
    )
}

fn read<T: Copy>(column: Option<&[T]>, row: usize, name: &str) -> Result<T, Error> {
    column
        .and_then(|column| column.get(row))
        .copied()
        .ok_or_else(|| bad(name))
}

fn linear(a: f32, b: f32, mix: f32) -> f32 {
    if mix == 0.0 { a } else { a + (b - a) * mix }
}

fn vector(a: Vec3, b: Vec3, mix: f32) -> Vec3 {
    std::array::from_fn(|axis| linear(a[axis], b[axis], mix))
}

fn turns(a: Turn, b: Turn, mix: f32) -> Turn {
    if mix == 0.0 { a } else { slerp(a, b, mix) }
}

impl serde::Serialize for BodyColumns {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self.columns.iter().map(|(name, column)| (name, column)))
    }
}

impl<'de> serde::Deserialize<'de> for BodyColumns {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        <Table as serde::Deserialize>::deserialize(deserializer).map(Self::new)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BodyColumns {
    pub(crate) columns: Vec<(Name, Column)>,
    base: Option<BaseColumns>,
    goals: Vec<GoalColumns>,
}

#[derive(Debug, Clone, PartialEq)]
struct BaseColumns {
    place: Slot,
    turn: Slot,
    scale: Slot,
    on: Slot,
    clips: [Option<[Slot; 3]>; 4],
}

#[derive(Debug, Clone, PartialEq)]
struct GoalColumns {
    name: Name,
    target: Slot,
    weight: Slot,
    on: Slot,
    pole: Slot,
    turn: Slot,
}

#[derive(Debug, Clone, PartialEq)]
struct Slot {
    index: Option<usize>,
    name: String,
}

impl Slot {
    fn column<'a>(&self, table: &'a BodyColumns) -> Option<&'a Column> {
        Some(&table.columns[self.index?].1)
    }

    fn present(&self, table: &BodyColumns, row: usize) -> Result<bool, Error> {
        if self.index.is_none() {
            return Ok(true);
        }
        Ok(self.u32(table, row)? != 0)
    }

    fn u32(&self, table: &BodyColumns, row: usize) -> Result<u32, Error> {
        let values = match self.column(table) { Some(Column::U32(v)) => Some(v.as_slice()), _ => None };
        read(values, row, &self.name)
    }

    fn f32(&self, table: &BodyColumns, row: usize) -> Result<f32, Error> {
        let values = match self.column(table) { Some(Column::F32(v)) => Some(v.as_slice()), _ => None };
        read(values, row, &self.name)
    }

    fn vec3(&self, table: &BodyColumns, row: usize) -> Result<Vec3, Error> {
        let values = match self.column(table) { Some(Column::Vec3(v)) => Some(v.as_slice()), _ => None };
        read(values, row, &self.name)
    }

    fn turn(&self, table: &BodyColumns, row: usize) -> Result<Turn, Error> {
        let values = match self.column(table) { Some(Column::Turn(v)) => Some(v.as_slice()), _ => None };
        read(values, row, &self.name)
    }
}

impl BodyColumns {
    pub(crate) fn new(table: Table) -> Self {
        let columns: Vec<_> = table.columns.into_iter().collect();
        let slot = |name: &str| Slot {
            index: columns.binary_search_by(|(key, _)| key.as_str().cmp(name)).ok(),
            name: name.into(),
        };
        let place = slot("place");
        let base = place.index.is_some().then(|| BaseColumns {
            place,
            turn: slot("turn"),
            scale: slot("scale"),
            on: slot("base"),
            clips: CLIP_COLUMNS.map(|(index, time, weight)| {
                let index = slot(index);
                index.index.is_some().then(|| [index, slot(time), slot(weight)])
            }),
        });
        let goals = columns.iter().filter_map(|(column, _)| {
            let name = column.as_str().strip_prefix("ik.")?.strip_suffix(".target")?;
            Some(GoalColumns {
                name: Name::new(name).ok()?,
                target: slot(column.as_str()),
                weight: slot(&format!("ik.{name}.weight")),
                on: slot(&format!("ik.{name}.present")),
                pole: slot(&format!("ik.{name}.pole")),
                turn: slot(&format!("ik.{name}.turn")),
            })
        }).collect();
        Self { columns, base, goals }
    }

    pub(crate) fn rows(&self) -> usize {
        self.columns.first().map_or(0, |(_, column)| column.rows())
    }

    pub(crate) fn column(&self, name: &str) -> Option<&Column> {
        let index = self.columns.binary_search_by(|(key, _)| key.as_str().cmp(name)).ok()?;
        Some(&self.columns[index].1)
    }

    pub(crate) fn base_exists(&self) -> bool {
        self.base.is_some()
    }

    #[cfg(test)]
    pub(crate) fn to_table(&self) -> Table {
        Table { columns: self.columns.iter().cloned().collect() }
    }
}

const CLIP_COLUMNS: [(&str, &str, &str); 4] = [
    ("clip", "clip.time", "clip.weight"),
    ("clip_b", "clip_b.time", "clip_b.weight"),
    ("clip_c", "clip_c.time", "clip_c.weight"),
    ("clip_d", "clip_d.time", "clip_d.weight"),
];

fn body_base(table: &BodyColumns, rows: Rows) -> Result<Option<Base>, Error> {
    let Some(BaseColumns { place, turn, scale, on, clips: slots }) = &table.base else {
        return Ok(None);
    };
    let a = rows.a;
    let mut b = rows.b;
    if !on.present(table, a)? {
        return Ok(None);
    }
    if !on.present(table, b)? {
        b = a;
    }
    let mut clips = [ClipShare::default(); 4];
    for (share, slot) in clips.iter_mut().zip(slots) {
        let Some([index, time, weight]) = slot else { continue };
        let from = index.u32(table, a)?;
        let to = index.u32(table, b)?;
        let wa = weight.f32(table, a)?;
        let wb = weight.f32(table, b)?;
        if from != to && (wa != 0.0 || wb != 0.0) {
            return Err(perform_error(
                "perform.clip_cut",
                format!("clip slot {} changes while weighted", index.name),
                "put two zero-weight rows around the clip change",
            ));
        }
        if !(0.0..=1.0).contains(&wa) || !(0.0..=1.0).contains(&wb) {
            return Err(bad(&weight.name));
        }
        let mix = if a == b { 0.0 } else { rows.mix };
        *share = ClipShare {
            clip: from,
            time: linear(time.f32(table, a)?, time.f32(table, b)?, mix),
            weight: linear(wa, wb, mix),
        };
    }
    let mix = if a == b { 0.0 } else { rows.mix };
    Ok(Some(Base {
        place: vector(place.vec3(table, a)?, place.vec3(table, b)?, mix),
        turn: turns(turn.turn(table, a)?, turn.turn(table, b)?, mix),
        scale: vector(scale.vec3(table, a)?, scale.vec3(table, b)?, mix),
        clips,
    }))
}

fn limb(table: &BodyColumns, rows: Rows, columns: &GoalColumns) -> Result<Option<LimbGoal>, Error> {
    let GoalColumns { name, target, weight, on, pole, turn } = columns;
    let (a, b) = (rows.a, rows.b);
    let at_a = on.present(table, a)?;
    let at_b = on.present(table, b)?;
    if !at_a && !at_b {
        return Ok(None);
    }
    let wa = if at_a { weight.f32(table, a)? } else { 0.0 };
    let wb = if at_b { weight.f32(table, b)? } else { 0.0 };
    if at_a != at_b && (wa != 0.0 || wb != 0.0) {
        return Err(perform_error(
            "perform.goal_cut",
            format!("goal {name} has no zero-weight boundary row"),
            "add a row with the target and zero weight at birth and at end",
        ));
    }
    let vec = |slot: &Slot| {
        Ok::<_, Error>(vector(slot.vec3(table, a)?, slot.vec3(table, b)?, rows.mix))
    };
    Ok(Some(LimbGoal {
        limb: name.clone(),
        target: vec(target)?,
        pole: pole.index.map(|_| vec(pole)).transpose()?,
        turn: turn.index.map(|_| -> Result<_, Error> {
            let (a, b) = (turn.turn(table, a)?, turn.turn(table, b)?);
            if !rendom_core::math::is_turn(a) || !rendom_core::math::is_turn(b) { return Err(bad(&turn.name)); }
            Ok(turns(a, b, rows.mix))
        }).transpose()?,
        weight: linear(wa, wb, rows.mix),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Draft, Performance, SceneId};
    use rendom_core::{Column, Digest, FilmTime, FrameRate, Strikes, math::UPRIGHT};
    use std::{collections::BTreeMap, path::Path, sync::Arc};

    fn n(text: &str) -> Name {
        Name::new(text).unwrap()
    }

    fn window(first: i64, positions: &[f32]) -> Performed {
        Performed::new(
                     Tick(first),
            Tick(first + (positions.len() as i64 - 1) * ROW_STEP.0),
            None,
            BTreeMap::from([(
                n("still_box"),
                Table::default()
                    .with(
                        "place",
                        Column::Vec3(positions.iter().map(|&x| [x, 0.0, 0.0]).collect()),
                    )
                    .with("turn", Column::Turn(vec![UPRIGHT; positions.len()]))
                    .with("scale", Column::Vec3(vec![[1.0; 3]; positions.len()])),
            )]),
            BTreeMap::from([(
                n("steps"),
                crate::Channel {
                    values: positions.to_vec(),
                    steps: true,
                },
            )]),
            Table::default().with("tick", Column::I32(vec![48_000])),
            Tick(0),
        )
    }

    #[test]
    fn replacement_preserves_scene_time_and_older_events() {
        let mut scene = Scene::read(
            "scene.json",
            include_str!("../../../tests/fixtures/first/scene.json"),
        )
        .unwrap();
        let time = FilmTime::read(
            "time.json",
            include_str!("../../../tests/fixtures/first/time.json"),
        )
        .unwrap();
        let id = SceneId {
            rev: 42,
            digest: Digest::of(b"scene"),
        };
        scene.shots.truncate(1);
        scene.shots[0].to = rendom_core::When::tick(time.end);
        // Input assets are absent at this path, including the shaders used by the scene.
        let initial = Draft::new(id, scene, time, Path::new("absent-for-row-proof"))
            .unwrap()
            .finish(
                Performance {
                    of: id,
                    shots: BTreeMap::new(),
                },
                Strikes::default(),
            )
            .unwrap();
        let row_time = 96_000;
        for i in 0..100 {
            let value = i as f32;
            let samples: Vec<_> = (0..=240).map(|row| value + row as f32).collect();
            let shot = Arc::new(window(row_time, &samples));
            let next = initial
                .with_rows(Arc::new(Performance {
                    of: id,
                    shots: BTreeMap::from([(n("near"), shot.clone())]),
                }))
                .unwrap();
            let film = next.film();
            assert!(std::ptr::eq(initial.film().scene, film.scene));
            assert!(std::ptr::eq(initial.film().time, film.time));
            let state = film.state_at(Tick(row_time + 200)).unwrap();
            assert_eq!(
                state.object("still_box").unwrap().space().unwrap().middle[0],
                value + 0.5
            );
            assert_eq!(state.values[&n("steps")], value);
            assert_eq!(
                film.state_at(Tick(row_time - 1)).unwrap_err().code,
                "perform.outside"
            );
            assert_eq!(
                film.state_at(Tick(row_time + 96_001)).unwrap_err().code,
                "perform.pending"
            );
            assert_eq!(shot.events_after(Tick(48_000)).unwrap(), 0..1);
            assert_eq!(shot.known - Tick(48_000), Tick(144_000));
            assert_eq!(
                shot.events_after(Tick(-1)).unwrap_err().code,
                "perform.outside"
            );
        }
        let prior = Performance {
            of: SceneId { rev: 41, ..id },
            shots: BTreeMap::new(),
        };
        assert_eq!(
            initial.with_rows(Arc::new(prior)).unwrap_err().code,
            "perform.other_scene"
        );
    }

    #[test]
    fn off_grid_cut_last_tick_and_fractional_picture_rate() {
        let scene = Scene::read(
            "scene.json",
            include_str!("../../../tests/fixtures/first/scene.json"),
        )
        .unwrap();
        let mut time = FilmTime::read(
            "time.json",
            include_str!("../../../tests/fixtures/first/time.json"),
        )
        .unwrap();
        time.rate = FrameRate::new(24_000, 1001).unwrap();
        let cut = time.strikes.get(&n("cut")).unwrap();
        let mut near = window(cut.0 - 531, &[10.0, 11.0, 12.0]);
        near.known = cut - Tick(1);
        near.end = Some(cut);
        let mut far = window(cut.0, &[50.0, 51.0, 52.0]);
        let table = far.bodies[&n("still_box")].to_table()
            .with("scale", Column::Vec3(vec![[1.0; 3], [0.0; 3], [1.0; 3]]));
        far.bodies.insert(n("still_box"), BodyColumns::new(table));
        let rows = Performance {
            of: SceneId {
                rev: 1,
                digest: Digest::of(b"scene"),
            },
            shots: BTreeMap::from([(n("near"), Arc::new(near)), (n("far"), Arc::new(far))]),
        };
        let film = Film {
            scene: &scene,
            time: &time,
            folder: Path::new("."),
            rows: Some(&rows),
        };
        let x = |tick| {
            film.state_at(tick)
                .unwrap()
                .object("still_box")
                .unwrap()
                .space()
                .unwrap()
                .middle[0]
        };
        assert_eq!(x(cut - Tick(1)), 12.0);
        assert_eq!(x(cut), 50.0);
        let fractional = time.rate.frame_to_tick(time.rate.tick_to_frame(cut));
        assert_eq!(fractional, Tick(152_152));
        // A 23.976 fps sample can use a row interval without being on that interval's grid.
        let tick = time.rate.frame_to_tick(75) + Tick(425);
        assert_eq!(tick, Tick(150_575));
        assert_eq!(x(tick), 50.1875);
        assert_eq!(
            film.state_at(cut + ROW_STEP)
                .unwrap()
                .object("still_box")
                .unwrap()
                .space()
                .unwrap()
                .size,
            [0.0; 3]
        );
    }

    #[test]
    fn a_limb_goal_requires_boundary_rows_and_a_clip_changes_only_at_zero_weight() {
        let name = n("gaze");
        let table = Table::default()
            .with("ik.gaze.present", Column::U32(vec![0, 1, 1, 1, 0]))
            .with("ik.gaze.target", Column::Vec3(vec![[1.0, 2.0, 3.0]; 5]))
            .with("ik.gaze.weight", Column::F32(vec![0.0, 0.0, 1.0, 0.0, 0.0]));
        let evaluate = |table: &Table, a, b| {
            let body = BodyColumns::new(table.clone());
            assert_eq!(body.goals[0].name, name);
            limb(&body, Rows { a, b, mix: 0.5 }, &body.goals[0])
        };
        assert_eq!(evaluate(&table, 1, 2).unwrap().unwrap().weight, 0.5);
        assert_eq!(evaluate(&table, 2, 3).unwrap().unwrap().weight, 0.5);
        let bad_goal = table
            .clone()
            .with("ik.gaze.present", Column::U32(vec![0, 0, 1, 0, 0]));
        assert_eq!(
            evaluate(&bad_goal, 1, 2).unwrap_err().code,
            "perform.goal_cut"
        );
        let base = Table::default()
            .with("place", Column::Vec3(vec![[0.0; 3]; 3]))
            .with("scale", Column::Vec3(vec![[1.0; 3]; 3]))
            .with("turn", Column::Turn(vec![UPRIGHT; 3]))
            .with("clip", Column::U32(vec![0, 2, 2]))
            .with("clip.time", Column::F32(vec![0.0, 1.0, 2.0]))
            .with("clip.weight", Column::F32(vec![0.0, 0.0, 1.0]));
        let between = Rows {
            a: 0,
            b: 1,
            mix: 0.5,
        };
        assert_eq!(
            body_base(&BodyColumns::new(base.clone()), between).unwrap().unwrap().clips[0].weight,
            0.0
        );
        let bad_clip = base.with("clip.weight", Column::F32(vec![1.0; 3]));
        assert_eq!(
            body_base(&BodyColumns::new(bad_clip), between).unwrap_err().code,
            "perform.clip_cut"
        );
    }

    #[test]
    fn clip_shares_and_unwrapped_times_blend_between_rows() {
        let table = Table::default()
            .with("place", Column::Vec3(vec![[0.0; 3]; 2]))
            .with("scale", Column::Vec3(vec![[1.0; 3]; 2]))
            .with("turn", Column::Turn(vec![UPRIGHT; 2]))
            .with("clip", Column::U32(vec![1; 2]))
            .with("clip.time", Column::F32(vec![0.1, 0.2]))
            .with("clip.weight", Column::F32(vec![1.0, 0.0]))
            .with("clip_b", Column::U32(vec![2; 2]))
            .with("clip_b.time", Column::F32(vec![1.75, 2.25]))
            .with("clip_b.weight", Column::F32(vec![0.0, 1.0]));
        let body = BodyColumns::new(table);
        let pose = body_base(&body, Rows { a: 0, b: 1, mix: 0.5 }).unwrap().unwrap();
        assert_eq!(pose.clips.map(|clip| clip.weight), [0.5, 0.5, 0.0, 0.0]);
        assert_eq!(pose.clips[1].clip, 2);
        assert_eq!(pose.clips[1].time, 2.0);
    }

    #[test]
    fn a_hand_link_allows_a_goal_on_a_different_bone() {
        let mut scene = Scene::read(
            "scene.json",
            include_str!("../../../tests/fixtures/first/scene.json"),
        )
        .unwrap();
        let digest = Digest::of(b"no mesh read");
        let object = scene
            .objects
            .iter_mut()
            .find(|object| object.name == n("still_box"))
            .unwrap();
        object.build = serde_json::from_value(serde_json::json!({
            "kind":"mesh","file":"actor.glb","digest":digest,
            "ik":[{"name":"gaze","kind":"look_at","bone":"head","target":[0,0,0]}]
        }))
        .unwrap();
        scene.links = serde_json::from_value(serde_json::json!([{
            "name":"reach","a":"still_box","bone_a":"hand","b":"flying_box","bone_b":"hand",
            "from":0.001,"to":0.002
        }]))
        .unwrap();
        let mut shot = window(0, &[0.0, 0.0, 0.0]);
        let table = shot.bodies[&n("still_box")].to_table()
            .with("ik.gaze.target", Column::Vec3(vec![[1.0; 3]; 3]))
            .with("ik.gaze.weight", Column::F32(vec![0.0, 1.0, 0.0]));
        shot.bodies.insert(n("still_box"), BodyColumns::new(table));
        shot.check_bodies(&scene, &Strikes::default()).unwrap();
        let body = scene.object("still_box").unwrap();
        let Build::Mesh { ik, .. } = &body.build else { unreachable!() };
        scene.links[0].bone_a = ik[0].bone.clone();
        assert_eq!(
            shot.check_bodies(&scene, &Strikes::default())
                .unwrap_err()
                .code,
            "perform.two_writers"
        );
    }
}
