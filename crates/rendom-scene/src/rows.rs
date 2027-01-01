//! Sampling a shot's body and channel columns on its own row grid.

use crate::performance::{ROW_STEP, missing, perform_error};
use crate::{Base, Build, ClipShare, Film, LimbGoal, Object, Performed, Pose, Scene};
use rendom_core::math::{Turn, Vec3, slerp};
use rendom_core::{Error, Name, Table, Tick};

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
            for (column, data) in &table.columns {
                use rendom_core::Column;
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
                if let Some((limb, field)) = word
                    .strip_prefix("ik.")
                    .and_then(|suffix| suffix.rsplit_once('.'))
                {
                    if !matches!(&object.build, Build::Mesh { ik, .. } if ik.iter().any(|entry| entry.name.as_str() == limb))
                    {
                        return Err(crate::check::not_yet("a goal for a limb without mesh IK"));
                    }
                    if field == "turn" {
                        return Err(crate::check::not_yet(
                            "limb orientation goals in a performance",
                        ));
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
                for goal in &pose.goals {
                    if !(0.0..=1.0).contains(&goal.weight) {
                        return Err(bad("limb weight"));
                    }
                    if goal.weight > 0.0 && !crate::is_foot(&goal.limb) {
                        for link in &scene.links {
                            if link.weight == 0.0 || (link.a != *name && link.b != *name) {
                                continue;
                            }
                            let start = link
                                .from
                                .as_ref()
                                .map(|t| t.resolve(strikes))
                                .transpose()?
                                .unwrap_or(self.first);
                            let end = link
                                .to
                                .as_ref()
                                .map(|t| t.resolve(strikes))
                                .transpose()?
                                .unwrap_or(Tick(i64::MAX));
                            if (start..end).contains(&tick) {
                                return Err(crate::check::not_yet(
                                    "a hand link with a simultaneous arm or gaze goal",
                                ));
                            }
                        }
                    }
                }
                self.pose(object, Rows { a, b, mix: 0.5 })?;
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

    /// Events may reach farther back than the first retained pose row.
    pub fn events_after(&self, tick: Tick) -> Result<&Table, Error> {
        if tick < self.events_since {
            return Err(outside(tick));
        }
        if tick > self.known {
            self.at(tick)?;
        }
        Ok(&self.events)
    }

    pub(crate) fn pose(&self, object: &Object, rows: Rows) -> Result<Pose, Error> {
        let Some(table) = self.bodies.get(&object.name) else {
            return Ok(Pose::default());
        };
        let base = body_base(table, rows)?;
        let mut goals = Vec::new();
        if let Build::Mesh { ik, .. } = &object.build {
            for target in ik {
                let name = &target.name;
                let prefix = format!("ik.{name}");
                if let Some(goal) = limb(table, rows, name, &prefix)? {
                    goals.push(goal);
                }
            }
        }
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
            values.insert(name.clone(), value);
        }
        Ok(())
    }
}

impl Film<'_> {
    /// Whether this object's base can be changed by authored keys or performance rows.
    pub fn can_lead(&self, object: &Object) -> bool {
        self.scene.can_lead(object)
            || self.rows.is_some_and(|rows| {
                rows.shots.values().any(|shot| {
                    shot.bodies
                        .get(&object.name)
                        .is_some_and(|table| table.column("place").is_some())
                })
            })
    }

    pub(crate) fn performed(
        &self,
        shot: &Name,
        tick: Tick,
    ) -> Result<Option<(&Performed, Rows)>, Error> {
        let performed = self.rows.and_then(|rows| rows.shots.get(shot));
        if let Some(performed) = performed {
            return Ok(Some((performed, performed.at(tick)?)));
        }
        if !self.scene.acts.is_empty() || !self.scene.scripts.is_empty() || self.rows.is_some() {
            return Err(missing(format!("no performance for shot {shot}")));
        }
        Ok(None)
    }
}

impl Scene {
    /// Whether the scene assigns a base writer to this object.
    pub fn can_lead(&self, object: &Object) -> bool {
        !object.keys.is_empty()
            || (crate::writers::admits_rows(object)
                && (!self.scripts.is_empty()
                    || self.acts.iter().any(|act| {
                        act.who == object.name && !matches!(act.deed, crate::Deed::LookAt { .. })
                    })))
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

fn present(table: &Table, name: &str, row: usize) -> Result<bool, Error> {
    if table.column(name).is_some() {
        Ok(read(table.u32s(name), row, name)? != 0)
    } else {
        Ok(true)
    }
}

fn body_base(table: &Table, rows: Rows) -> Result<Option<Base>, Error> {
    if table.column("place").is_none() {
        return Ok(None);
    }
    let a = rows.a;
    let b = rows.b;
    let mut b = b;
    if !present(table, "base", a)? {
        return Ok(None);
    }
    if !present(table, "base", b)? {
        b = a;
    }
    let place = |row| read(table.vec3s("place"), row, "place");
    let turn = |row| read(table.turns("turn"), row, "turn");
    let scale = |row| read(table.vec3s("scale"), row, "scale");
    let mut clips = [ClipShare::default(); 4];
    for (slot, word) in clips.iter_mut().zip(["clip", "clip_b", "clip_c", "clip_d"]) {
        if table.column(word).is_none() {
            continue;
        }
        let time = format!("{word}.time");
        let weight = format!("{word}.weight");
        let from = read(table.u32s(word), a, word)?;
        let to = read(table.u32s(word), b, word)?;
        let wa = read(table.f32s(&weight), a, &weight)?;
        let wb = read(table.f32s(&weight), b, &weight)?;
        if from != to && (wa != 0.0 || wb != 0.0) {
            return Err(perform_error(
                "perform.clip_cut",
                format!("clip slot {word} changes while weighted"),
                "put two zero-weight rows around the clip change",
            ));
        }
        if wa != 0.0 {
            *slot = ClipShare {
                clip: from,
                time: linear(
                    read(table.f32s(&time), a, &time)?,
                    read(table.f32s(&time), b, &time)?,
                    rows.mix,
                ),
                weight: wa,
            };
        }
    }
    let mut active = clips.iter().filter(|clip| clip.weight != 0.0);
    if active.next().is_some_and(|clip| clip.weight != 1.0) || active.next().is_some() {
        return Err(crate::check::not_yet("mixing clips in a performance"));
    }
    let mix = if a == b { 0.0 } else { rows.mix };
    Ok(Some(Base {
        place: vector(place(a)?, place(b)?, mix),
        turn: turns(turn(a)?, turn(b)?, mix),
        scale: vector(scale(a)?, scale(b)?, mix),
        clips,
    }))
}

fn limb(table: &Table, rows: Rows, name: &Name, prefix: &str) -> Result<Option<LimbGoal>, Error> {
    let target = format!("{prefix}.target");
    if table.column(&target).is_none() {
        return Ok(None);
    }
    if table.column(&format!("{prefix}.turn")).is_some() {
        return Err(crate::check::not_yet(
            "limb orientation goals in a performance",
        ));
    }
    let weight = format!("{prefix}.weight");
    let on = format!("{prefix}.present");
    let pole = format!("{prefix}.pole");
    let (a, b) = (rows.a, rows.b);
    let at_a = present(table, &on, a)?;
    let at_b = present(table, &on, b)?;
    let wa = if at_a {
        read(table.f32s(&weight), a, &weight)?
    } else {
        0.0
    };
    let wb = if at_b {
        read(table.f32s(&weight), b, &weight)?
    } else {
        0.0
    };
    if at_a != at_b && (wa != 0.0 || wb != 0.0) {
        return Err(perform_error(
            "perform.goal_cut",
            format!("goal {name} has no zero-weight boundary row"),
            "add a row with the target and zero weight at birth and at end",
        ));
    }
    if !at_a && !at_b {
        return Ok(None);
    }
    let vec = |column: &str| {
        let values = table.vec3s(column);
        Ok::<_, Error>(vector(
            read(values, a, column)?,
            read(values, b, column)?,
            rows.mix,
        ))
    };
    Ok(Some(LimbGoal {
        limb: name.clone(),
        target: vec(&target)?,
        pole: table.column(&pole).map(|_| vec(&pole)).transpose()?,
        turn: None,
        weight: linear(wa, wb, rows.mix),
    }))
}
