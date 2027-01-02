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
            let now = next.checked_sub(1).map(|index| {
                let action = base_acts[index];
                match &action.movement {
                    Movement::Stand(base) => *base,
                    Movement::Walk { base, walk } => {
                        let (state, delta) = match &mut walk_state {
                            Some(state) => (state, tick - previous_tick),
                            slot @ None => (slot.insert(walk.state()), tick - action.starts),
                        };
                        rendom_scene::Base {
                            place: walk.step(state, delta),
                            ..*base
                        }
                    }
                    Movement::Gaze { .. } => unreachable!(),
                }
            });
            previous_tick = tick;
            present.push(u32::from(now.is_some()));
            let now = now.unwrap_or(rest);
            places.push(now.place);
            turns.push(now.turn);
            sizes.push(now.scale);
        }
        table = table
            .with("place", Column::Vec3(places))
            .with("turn", Column::Turn(turns))
            .with("scale", Column::Vec3(sizes));
        if present.contains(&0) {
            table = table.with("base", Column::U32(present));
        }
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
                    let place = match act.base(tick) {
                        Some(base) => base.place,
                        None => play.box_at(play.object(who)?, tick)?.middle,
                    };
                    events.push((
                        tick,
                        who.object_id().0,
                        what,
                        act.act.name.object_id().0,
                        place,
                    ));
                }
            }
        }
    }
    events.sort_by_key(|event| (event.0, event.1, event.2, event.3));
    if events.is_empty() {
        return Ok(Table::default());
    }
    Ok(Table::default()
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
        .with("strength", Column::F32(vec![1.0; events.len()]))
        .with("ground", Column::U32(vec![0; events.len()])))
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
