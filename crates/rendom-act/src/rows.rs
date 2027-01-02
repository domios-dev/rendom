use crate::order::refused;
use crate::play::{Action, Movement, Play};
use rendom_core::{Column, Error, Name, Strikes, Table, Tick};
use rendom_scene::{Layer, Object, ROW_STEP, Shot};
use std::collections::BTreeMap;

pub(crate) const MAX_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug)]
pub(crate) struct ShotGrid {
    pub name: Name,
    pub first: Tick,
    pub end: Tick,
}

impl ShotGrid {
    pub fn of(shot: &Shot, strikes: &Strikes) -> Result<Self, Error> {
        let first = shot.from.resolve(strikes)?;
        let end = shot.to.resolve(strikes)?;
        if end <= first {
            return Err(refused(
                "perform.bad_rows",
                format!("shot {} has an empty interval", shot.name),
                "put its end after its start",
            ));
        }
        Ok(Self {
            name: shot.name.clone(),
            first,
            end,
        })
    }

    pub fn count(&self) -> usize {
        ((self.end - self.first + ROW_STEP - Tick(2))
            .0
            .div_euclid(ROW_STEP.0)
            + 1) as usize
    }

    pub fn ticks(&self) -> impl Iterator<Item = Tick> + use<> {
        let (first, last) = (self.first, self.end - Tick(1));
        (0..self.count()).map(move |index| (first + Tick(index as i64 * ROW_STEP.0)).min(last))
    }
}

pub(crate) fn body_rows(
    play: &Play<'_>,
    object: &Object,
    acts: &[Action],
    grid: &ShotGrid,
) -> Result<Table, Error> {
    let count = grid.count();
    let mut table = Table::default();
    let base_acts: Vec<_> = acts
        .iter()
        .filter(|act| act.writer == Layer::Base && act.starts < grid.end)
        .collect();
    if let Some(first) = base_acts.first() {
        let mut mix_rows = Vec::new();
        let plays_clip = base_acts.iter().any(|act| matches!(act.movement, Movement::Clip { .. }));
        let slots = base_acts.iter().find_map(|act| match &act.movement {
            Movement::Walk { feet: Some(feet), .. } => Some(feet.slots()),
            _ => None,
        });
        let mut places = Vec::with_capacity(count);
        let mut turns = Vec::with_capacity(count);
        let mut sizes = Vec::with_capacity(count);
        let mut present = Vec::with_capacity(count);
        let mut next = 0;
        let mut walk_state = None;
        let mut previous_tick = grid.first;
        // A row before the first act falls back to the authored scene. The hidden numbers
        // themselves must still be finite and independent of later acts.
        let rest = play
            .draft
            .body_at(object, &play.strikes, first.starts, None)?
            .pose
            .base
            .expect("base act checked the authored body");
        for tick in grid.ticks() {
            while next < base_acts.len() && base_acts[next].starts <= tick {
                next += 1;
                walk_state = None;
            }
            let now = next.checked_sub(1).map(|index| -> Result<_, Error> {
                let action = base_acts[index];
                Ok(match &action.movement {
                    Movement::Stand(base) => *base,
                    Movement::Walk { base, walk, feet } => {
                        let (state, delta) = match &mut walk_state {
                            Some(state) => (state, tick - previous_tick),
                            slot @ None => (slot.insert(walk.state()), tick - action.starts),
                        };
                        let place = walk.step(state, delta);
                        feet.as_ref().map_or(rendom_scene::Base { place, ..*base }, |feet| {
                            feet.base(walk, *base, tick)
                        })
                    }
                    Movement::FloatOn(_) | Movement::Clip { .. } => action.base(tick)?.expect("the act has a base pose"),
                    Movement::Gaze { .. } => unreachable!(),
                })
            }).transpose()?;
            previous_tick = tick;
            present.push(u32::from(now.is_some()));
            let now = now.unwrap_or(rest);
            places.push(now.place);
            turns.push(now.turn);
            sizes.push(now.scale);
            if plays_clip {
                mix_rows.push(now.clips);
            } else if let Some(slots) = slots {
                let mut clips = now.clips;
                for (share, slot) in clips.iter_mut().zip(slots) {
                    if share.weight == 0.0 { share.clip = slot; }
                }
                mix_rows.push(clips);
            }
        }
        table = table
            .with("place", Column::Vec3(places))
            .with("turn", Column::Turn(turns))
            .with("scale", Column::Vec3(sizes));
        let clip_columns = if plays_clip { 4 } else { 2 };
        for (index, word) in ["clip", "clip_b", "clip_c", "clip_d"].into_iter().take(clip_columns).enumerate() {
            if !mix_rows.is_empty() {
                let values = || mix_rows.iter().map(|row| row[index]);
                table = table
                    .with(word, Column::U32(values().map(|clip| clip.clip).collect()))
                    .with(&format!("{word}.time"), Column::F32(values().map(|clip| clip.time).collect()))
                    .with(&format!("{word}.weight"), Column::F32(values().map(|clip| clip.weight).collect()));
            }
        }
        if present.contains(&0) {
            table = table.with("base", Column::U32(present));
        }
    }

    let walks = base_acts.iter().filter_map(|act| match &act.movement {
        Movement::Walk { feet: Some(feet), .. }
            if play.foot_end(act) > grid.first && act.starts < grid.end =>
            Some((*act, feet, play.foot_end(act))),
        _ => None,
    });
    let mut walking: BTreeMap<Name, Vec<_>> = BTreeMap::new();
    for (act, feet, end) in walks {
        let release_seconds = crate::feet::RELEASE_SECONDS.min((end - act.arrival()).seconds());
        let fade_seconds = (release_seconds - ROW_STEP.seconds()).max(ROW_STEP.seconds());
        for (row, tick) in grid.ticks().enumerate() {
            if tick < act.starts || tick > end {
                continue;
            }
            for mut goal in feet.goals(tick) {
                let rise = ((tick - act.starts - ROW_STEP).0 as f32 / ROW_STEP.0 as f32)
                    .clamp(0.0, 1.0);
                let decay = ((end - tick - ROW_STEP).seconds() / fade_seconds).clamp(0.0, 1.0) as f32;
                goal.weight *= rise * decay * decay * (3.0 - 2.0 * decay);
                let goals = walking.entry(goal.limb.clone()).or_insert_with(|| vec![None; count]);
                goals[row] = Some(goal);
            }
        }
    }
    for (name, mut goals) in walking {
        let key = |suffix| format!("ik.{name}.{suffix}");
        let present: Vec<_> = goals.iter().map(|goal| u32::from(goal.is_some())).collect();
        let mut rest = goals.iter().flatten().next().unwrap().clone();
        rest.weight = 0.0;
        // Fill unused cells with a neighbouring target so the boundary has no
        // spatial jump when its authored weight is zero.
        for goal in &mut goals {
            if let Some(goal) = goal {
                rest = goal.clone();
                rest.weight = 0.0;
            } else {
                *goal = Some(rest.clone());
            }
        }
        let values = || goals.iter().map(|goal| goal.as_ref().unwrap());
        table = table
            .with(&key("target"), Column::Vec3(values().map(|g| g.target).collect()))
            .with(&key("weight"), Column::F32(values().map(|g| g.weight).collect()))
            .with(&key("turn"), Column::Turn(values().map(|g| g.turn.unwrap()).collect()))
            .with(&key("pole"), Column::Vec3(values().map(|g| g.pole.unwrap()).collect()))
            .with(&key("present"), Column::U32(present));
    }

    let gaze: Vec<_> = acts
        .iter()
        .filter(|act| {
            matches!(act.movement, Movement::Gaze { .. })
                && act.starts < grid.end
                && act.ends > grid.first
        })
        .collect();
    if !gaze.is_empty() {
        let mut targets = Vec::with_capacity(count);
        let mut weights = Vec::with_capacity(count);
        let mut present = Vec::with_capacity(count);
        let mut next = 0;
        for tick in grid.ticks() {
            while next < gaze.len() && gaze[next].ends <= tick {
                next += 1;
            }
            let current = gaze[next.min(gaze.len() - 1)];
            let Movement::Gaze { target, share } = &current.movement else {
                unreachable!()
            };
            let fade_length = Tick((current.ends - current.starts).0 / 2)
                .min(Tick::from_seconds(0.2))
                .max(ROW_STEP);
            let fade = |ticks: Tick| {
                let elapsed = (ticks - ROW_STEP).0 as f32 / fade_length.0 as f32;
                let u = elapsed.clamp(0.0, 1.0);
                u * u * (3.0 - 2.0 * u)
            };
            let weight = share * fade(tick - current.starts) * fade(current.ends - tick);
            targets.push(play.gaze_target(target, tick)?);
            weights.push(weight);
            present.push(u32::from(tick >= current.starts));
        }
        if count == 1 {
            weights[0] = 0.0;
        }
        table = table
            .with("ik.gaze.target", Column::Vec3(targets))
            .with("ik.gaze.weight", Column::F32(weights))
            .with("ik.gaze.present", Column::U32(present));
    }
    Ok(table)
}

pub(crate) fn event_rows(play: &Play<'_>, grid: &ShotGrid) -> Result<Table, Error> {
    let mut events = Vec::new();
    for (who, acts) in &play.actions {
        for act in acts {
            for (tick, what) in [(act.starts, 1), (act.ends, 2)] {
                if (grid.first..grid.end).contains(&tick)
                    || (what == 2 && tick == grid.end && tick == play.draft.time().end)
                {
                    let place = match act.base(tick)? {
                        Some(base) => base.place,
                        None => play.box_at(play.object(who)?, tick)?.middle,
                    };
                    events.push((
                        tick,
                        who.object_id().0,
                        what,
                        act.act.name.object_id().0,
                        place,
                        1.0,
                        0,
                        0,
                        Tick(0),
                        0.0,
                        0.0,
                    ));
                }
            }
            if let Movement::Walk { feet: Some(feet), .. } = &act.movement {
                for event in feet.events().filter(|event| {
                    (grid.first..grid.end).contains(&event.tick)
                        || (event.tick == grid.end && grid.end == play.draft.time().end)
                }) {
                    events.push((event.tick, who.object_id().0, 3, act.act.name.object_id().0,
                        event.place, event.strength, event.ground.0, event.foot, event.lift, event.swing_share, event.swing_peak));
                }
            }
        }
    }
    events.sort_by_key(|event| (event.0, event.1, event.2, event.3));
    if events.is_empty() {
        return Ok(Table::default());
    }
    let table = Table::default()
        .with(
            "tick",
            Column::I32(events.iter().map(|event| event.0.0 as i32).collect()),
        )
        .with(
            "who",
            Column::U32(events.iter().map(|event| event.1).collect()),
        )
        .with(
            "what",
            Column::U32(events.iter().map(|event| event.2).collect()),
        )
        .with(
            "act",
            Column::U32(events.iter().map(|event| event.3).collect()),
        )
        .with(
            "place",
            Column::Vec3(events.iter().map(|event| event.4).collect()),
        )
        .with("strength", Column::F32(events.iter().map(|event| event.5).collect()))
        .with("ground", Column::U32(events.iter().map(|event| event.6).collect()));
    Ok(if events.iter().any(|event| event.7 != 0) {
        table
            .with("foot", Column::U32(events.iter().map(|event| event.7).collect()))
            .with("swing_from", Column::I32(events.iter().map(|event| event.8.0 as i32).collect()))
            .with("clip_swing_share", Column::F32(events.iter().map(|event| event.9).collect()))
            .with("clip_peak_foot_speed", Column::F32(events.iter().map(|event| event.10).collect()))
    } else { table })
}

pub(crate) fn too_large(bytes: usize, actions: &BTreeMap<Name, Vec<Action>>) -> Result<(), Error> {
    if bytes <= MAX_BYTES {
        return Ok(());
    }
    let mut leads: Vec<_> = actions
        .iter()
        .filter_map(|(name, acts)| acts.first().map(|first| (first.starts, name)))
        .collect();
    leads.sort();
    let largest = leads
        .iter()
        .take(5)
        .map(|(_, name)| name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    Err(refused(
        "perform.too_large",
        format!(
            "the film needs {bytes} bytes of performance; the limit is {MAX_BYTES}; longest bodies: {largest}"
        ),
        "shorten the film or reduce the number of bodies and channels",
    ))
}
