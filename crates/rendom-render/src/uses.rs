//! Which strikes a frame uses, so that a strike that moves makes only those frames outdated.
//!
//! The rule is **never wrongly current**. Everything but the strikes stays in the identity as a whole: a changed value
//! of the scene still makes every frame outdated. The strikes reach a picture by three ways and no other, and each is
//! taken in by what it gives inside the open shutter, not by its name:
//! - the state of the film (camera, shot, tracks) at each sample, and at the frames before and after it, which the
//!   bake and a style on twos ask for;
//! - the times of the camera's keys in this shot, by which the look tells whether the camera rests;
//! - the motion of pieces. Once every piece of an object rests from the first to the last moment of the shutter,
//!   nothing of its strikes is left. Before that, all strikes that its operators name are taken in.
//!
//! A shader of the film gets the tick, the tracks and its own values, never a strike. Whoever gives a pass the strikes
//! by another way adds it here, or an old picture stays in the film.

use crate::identity::{FrameInputs, json};
use rendom_core::time::sample_tick;
use rendom_core::{Digest, Error, Strikes, Tick, When};
use rendom_motion::Motion;
use rendom_scene::{FrameState, Scene, state_at};
use serde_json::Value;
use std::ops::Range;

/// Part of every identity: with another way of calculating, old frames are outdated.
const WAY: &[u8] = b"strikes by use, 1";

impl FrameInputs<'_> {
    /// The identities of these frames. [`FrameInputs::frame`] is not asked. No card is needed.
    pub fn identities(&self, frames: Range<u32>) -> Result<Vec<Digest>, Error> {
        let (scene, time) = (self.scene, self.time);
        let common = Digest::of_parts([
            ("way", WAY),
            ("scene", &json(scene)),
            ("rate", &json(&time.rate)),
            ("shaders", &json(&self.shaders)),
            ("quality", &json(self.quality)),
            ("caches", &json(&self.caches)),
            ("engine", self.engine.as_bytes()),
            ("tracing", self.tracing.as_bytes()),
        ]);
        // Where the objects are follows from their motion, which is asked below, once for each and not per sample.
        let film = Scene {
            objects: Vec::new(),
            groups: Vec::new(),
            ..scene.clone()
        };
        let tables: Vec<_> = scene
            .objects
            .iter()
            .filter_map(|object| object.pieces().or_else(|| object.points()))
            .collect();
        // A default of an operator of the film may name one.
        let own = strikes_of(&json(&scene.film.operators), &time.strikes);
        let movers = tables.iter().map(|(table, graph)| {
            let mut strikes = strikes_of(&json(graph), &time.strikes);
            strikes.extend(own.iter().cloned());
            Ok((
                Motion::new(table, graph, &time.strikes)?,
                table.rows(),
                json(&strikes),
            ))
        });
        // An object that names no strike is in the scene as a whole.
        let movers: Vec<_> = movers
            .filter(|mover| {
                mover
                    .as_ref()
                    .map_or(true, |(_, _, strikes)| strikes != b"[]")
            })
            .collect::<Result<_, Error>>()?;

        let state = |tick: Tick| state_at(&film, &time.strikes, tick);
        let one = |frame: u32| {
            let open = time.rate.frame_to_tick(i64::from(frame));
            let first = state(open)?;
            // As the renderer opens and closes it.
            let length = time.rate.shutter(i64::from(frame), first.shutter);
            let length = length.min(first.shot_end - open).max(Tick(0));
            let mut seen = Vec::new();
            tell(&mut seen, Some(&first));
            for sample in 0..self.quality.samples {
                tell(&mut seen, Some(&state(sample_tick(open, length, sample))?));
            }
            for near in [i64::from(frame) - 1, i64::from(frame) + 1] {
                let tick = time.rate.frame_to_tick(near);
                let there = near >= 0 && tick < time.end;
                tell(
                    &mut seen,
                    there.then(|| state(tick).ok()).flatten().as_ref(),
                );
            }
            let shot = film.shots.iter().find(|shot| shot.name == first.shot);
            let keys = shot.into_iter().flat_map(|shot| &shot.camera);
            let keys: Vec<Tick> = keys
                .map(|key| key.at.resolve(&time.strikes))
                .collect::<Result<_, _>>()?;
            let mut moving = Vec::new();
            for (motion, rows, strikes) in &movers {
                let landed = motion.still(&scene.film.operators, open, open + length);
                moving.extend((landed as u64).to_le_bytes());
                if landed < *rows {
                    moving.extend(strikes);
                }
            }
            Ok(Digest::of_parts([
                ("film", common.0.as_slice()),
                ("frame", &frame.to_le_bytes()),
                ("open", &json(&[open, length])),
                ("seen", &seen),
                ("keys", &json(&keys)),
                ("moving", &moving),
            ]))
        };
        frames.map(one).collect()
    }
}

/// What a state shows, without the names and the end of its shot, which only sets the shutter.
fn tell(seen: &mut Vec<u8>, state: Option<&FrameState>) {
    let Some(state) = state else {
        return seen.extend(b"none;");
    };
    seen.extend(json(&(
        &state.shot,
        state.shutter,
        &state.camera,
        &state.values,
    )));
    seen.push(b';');
}

/// Every strike that a piece of JSON could mean, with its tick. A word that only looks like one is taken too.
fn strikes_of(text: &[u8], strikes: &Strikes) -> Vec<(String, Tick)> {
    fn walk(value: &Value, found: &mut Vec<String>) {
        match value {
            Value::String(word) => found.extend(
                When::parse(word)
                    .ok()
                    .and_then(|when| when.strike)
                    .map(|name| name.to_string()),
            ),
            Value::Array(list) => list.iter().for_each(|one| walk(one, found)),
            Value::Object(map) => map.values().for_each(|one| walk(one, found)),
            _ => {}
        }
    }
    let mut names = Vec::new();
    walk(
        &serde_json::from_slice(text).unwrap_or_default(),
        &mut names,
    );
    names.sort();
    names.dedup();
    let known = |name: String| {
        let (_, tick) = strikes.0.iter().find(|(own, _)| own.as_str() == name)?;
        Some((name, *tick))
    };
    names.into_iter().filter_map(known).collect()
}
