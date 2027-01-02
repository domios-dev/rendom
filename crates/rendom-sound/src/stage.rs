//! Scene-to-moment table for spatial mixing: resolves objects, emitter groups,
//! solid-box rooms, multi-ray wall occlusion, and voice-cap ranking with 3 dB hold.

use crate::ear::{
    InScene, Placement, SourcePlace, direction_pan, distance_gain, smooth_step, wall_attenuation,
};
use crate::room::RoomSpec;
use crate::settings::{Settings, VOICE_HOLD_DB};
use rendom_core::math::{Vec3, add, cross, dot, normalize, rotate, rotate_back, scale, sub};
use rendom_core::{Digest, Name, ObjectId, Tick};
use rendom_scene::{Build, Ease, Film, FrameState, Seen, Snapshot};
use rendom_solid::{Here, Solid, What};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

/// Quincunx offsets across ~0.5 m around a sound source (5 distinct horizontal columns and
/// 5 distinct vertical rows) so thin poles and narrow railings never block all rays.
const RAY_OFFSETS_OBJECT: [(f32, f32); 5] = [
    (0.0, 0.0),
    (-0.26, 0.13),
    (-0.13, -0.26),
    (0.13, 0.26),
    (0.26, -0.13),
];

/// For ground-contact point sources (footsteps), keep all 5 sample points above the floor
/// while preserving 5 distinct horizontal columns across ~0.5 m.
const RAY_OFFSETS_POINT: [(f32, f32); 5] = [
    (0.0, 0.04),
    (-0.26, 0.12),
    (-0.13, 0.20),
    (0.13, 0.26),
    (0.26, 0.10),
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ControlPoint {
    pub gain: f32,
    pub pan: f32,
    pub far_share: f32,
}

impl ControlPoint {
    pub(crate) const SILENT: Self = Self {
        gain: 0.0,
        pan: 0.0,
        far_share: 0.0,
    };

    pub(crate) fn lerp(self, other: Self, share: f32) -> Self {
        Self {
            gain: self.gain + (other.gain - self.gain) * share,
            pan: self.pan + (other.pan - self.pan) * share,
            far_share: self.far_share + (other.far_share - self.far_share) * share,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Segment {
    pub start: i64,
    pub end: i64,
    pub has_pre_cut: bool,
}

impl Segment {
    pub(crate) fn knot_count(self, step: i64) -> i64 {
        let last_offset = (self.end - 1) - self.start;
        let full = last_offset / step;
        if full * step < last_offset {
            full + 2
        } else {
            full + 1
        }
    }

    pub(crate) fn knot_tick(self, index: i64, step: i64) -> i64 {
        (self.start + index * step).min(self.end - 1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ResolvedSource {
    Object(usize, ObjectId),
    Point(Vec3),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ResolvedPlace {
    pub source: ResolvedSource,
    pub near: f32,
    pub far: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PlacedClipInfo {
    pub placed_index: usize,
    pub clip_index: usize,
    pub bus_slot: usize,
    pub bus_gain: f32,
    pub from: i64,
    pub stop: i64,
    pub place: ResolvedPlace,
    pub in_scene: InScene,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ResolvedRoom {
    pub object_index: usize,
    pub object_id: ObjectId,
    pub gains: [f32; 4],
    pub wet: f32,
}

impl ResolvedRoom {
    pub(crate) fn contains(&self, frame: &FrameState, point: Vec3) -> bool {
        let Some(space) = frame
            .objects
            .get(self.object_index)
            .and_then(|object| object.space().ok())
            .filter(|space| !space.size.contains(&0.0))
        else {
            return false;
        };
        let rel = rotate_back(space.turn, sub(point, space.middle));
        (rel[0] / space.size[0]).abs() <= 0.5
            && (rel[1] / space.size[1]).abs() <= 0.5
            && (rel[2] / space.size[2]).abs() <= 0.5
    }

    /// How loudly the ear hears this room's output: 1 inside, falling by distance and wall outside.
    pub(crate) fn ear_gain(
        &self,
        frame: &FrameState,
        here: Option<&Here<'_>>,
        settings: &Settings,
    ) -> f32 {
        let Some(space) = frame
            .objects
            .get(self.object_index)
            .and_then(|object| object.space().ok())
            .filter(|space| !space.size.contains(&0.0))
        else {
            return 0.0;
        };
        let ear = frame.camera.pos;
        let rel = rotate_back(space.turn, sub(ear, space.middle));
        let half = space.size.map(|s| s * 0.5);
        if rel[0].abs() <= half[0] && rel[1].abs() <= half[1] && rel[2].abs() <= half[2] {
            return 1.0;
        }
        let clamped = [
            rel[0].clamp(-half[0], half[0]),
            rel[1].clamp(-half[1], half[1]),
            rel[2].clamp(-half[2], half[2]),
        ];
        let diff = sub(rel, clamped);
        let dist = dot(diff, diff).sqrt();
        let gain = distance_gain(dist, 1.0, 20.0);
        if gain <= 0.0 {
            return 0.0;
        }
        let Some(here) = here else {
            return gain;
        };
        let nearest = add(space.middle, rotate(space.turn, clamped));
        let to_center = sub(space.middle, nearest);
        let center_dist = dot(to_center, to_center).sqrt();
        let target_in = if center_dist > 1.0e-4 {
            let nudge = 0.15_f32.min(center_dist * 0.5);
            add(nearest, scale(to_center, nudge / center_dist))
        } else {
            space.middle
        };
        let ignore = [self.object_id];
        let occ = eval_occlusion_points(here, ear, target_in, false, &ignore);
        gain * wall_attenuation(occ, settings.wall_gain_db)
    }
}

/// Scene snapshot, optional rigid solid world, solid-box rooms, emitter groups,
/// precomputed camera-cut segments, and acoustic-only identity digest.
#[derive(Clone)]
pub(crate) struct Stage {
    snapshot: Snapshot,
    solid: Option<Arc<Solid>>,
    rooms: Vec<ResolvedRoom>,
    same_group: Vec<Vec<ObjectId>>,
    segments: Vec<Segment>,
    acoustic_id: Digest,
}

impl Stage {
    pub(crate) fn new(
        snapshot: Snapshot,
        solid: Option<Arc<Solid>>,
        rooms: &[RoomSpec],
    ) -> Result<Self, (&'static str, String)> {
        let film = snapshot.film();
        let strikes = &film.time.strikes;
        let mut resolved_rooms = Vec::with_capacity(rooms.len());
        for room in rooms {
            if !room.decay.is_finite() || !(0.05..=20.0).contains(&room.decay) {
                return Err((
                    "sound.bad_room",
                    format!(
                        "room {} decay {} must lie in 0.05..=20 s",
                        room.name, room.decay
                    ),
                ));
            }
            if !room.wet.is_finite() || !(0.0..=1.0).contains(&room.wet) {
                return Err((
                    "sound.bad_room",
                    format!("room {} wet {} must lie in 0..=1", room.name, room.wet),
                ));
            }
            let Some((object_index, object)) = film
                .scene
                .objects
                .iter()
                .enumerate()
                .find(|(_, object)| object.name == room.inside)
            else {
                return Err((
                    "sound.no_place",
                    format!(
                        "room {} references unknown object \"{}\"",
                        room.name, room.inside
                    ),
                ));
            };
            if !matches!(object.build, Build::Solid { .. }) {
                return Err((
                    "sound.room_open",
                    format!(
                        "room {} inside \"{}\" must be a solid box (add a hidden box the size of the room)",
                        room.name, room.inside
                    ),
                ));
            }
            resolved_rooms.push(ResolvedRoom {
                object_index,
                object_id: object.id(),
                gains: room.feedback_gains(),
                wet: room.wet,
            });
        }
        let mut segments = Vec::<Segment>::new();
        for shot in &film.scene.shots {
            let shot_from = shot
                .from
                .resolve(strikes)
                .map_err(|e| ("sound.no_place", e.message))?
                .0;
            let shot_to = shot
                .to
                .resolve(strikes)
                .map_err(|e| ("sound.no_place", e.message))?
                .0;
            if shot_to <= shot_from {
                continue;
            }
            let mut cuts = Vec::new();
            for pair in shot.camera.windows(2) {
                if pair[0].ease == Ease::Hold && pair[0].camera != pair[1].camera {
                    let at = pair[1]
                        .at
                        .resolve(strikes)
                        .map_err(|e| ("sound.no_place", e.message))?
                        .0;
                    if at > shot_from && at < shot_to {
                        cuts.push(at);
                    }
                }
            }
            cuts.sort_unstable();
            cuts.dedup();
            let mut start = shot_from;
            for cut in cuts.into_iter().chain(std::iter::once(shot_to)) {
                let has_pre_cut = segments.last().is_some_and(|prev| prev.end == start);
                segments.push(Segment {
                    start,
                    end: cut,
                    has_pre_cut,
                });
                start = cut;
            }
        }
        let same_group = build_same_group(film.scene);
        let acoustic_id = compute_acoustic_digest(film, solid.is_some(), &resolved_rooms);
        Ok(Self {
            snapshot,
            solid,
            rooms: resolved_rooms,
            same_group,
            segments,
            acoustic_id,
        })
    }

    pub(crate) fn room_count(&self) -> usize {
        self.rooms.len()
    }

    pub(crate) fn rooms(&self) -> &[ResolvedRoom] {
        &self.rooms
    }

    pub(crate) fn has_solid(&self) -> bool {
        self.solid.is_some()
    }

    pub(crate) fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// Acoustic-only identity: ignores visual-only edits (colours, looks, lighting, shutter).
    pub(crate) fn identity(&self) -> Digest {
        self.acoustic_id
    }

    pub(crate) fn resolve(&self, placement: &Placement) -> Result<ResolvedPlace, String> {
        let source = match &placement.source {
            SourcePlace::Object(name) => {
                let (index, object) = self
                    .snapshot
                    .film()
                    .scene
                    .objects
                    .iter()
                    .enumerate()
                    .find(|(_, object)| object.name == *name)
                    .ok_or_else(|| format!("no object named \"{name}\" in the scene"))?;
                ResolvedSource::Object(index, object.id())
            }
            SourcePlace::Point(at) => ResolvedSource::Point(*at),
        };
        Ok(ResolvedPlace {
            source,
            near: placement.near,
            far: placement.far,
        })
    }

    /// Ear room output gains at a single tick (used for initial state and silence fast-path).
    pub(crate) fn room_out_gains_at(&self, tick: i64, settings: Settings) -> Vec<f32> {
        if self.rooms.is_empty() {
            return Vec::new();
        }
        let film = self.snapshot.film();
        let mut state = None;
        let Some(frame) = eval_state(film, &mut state, tick.max(0)) else {
            return vec![0.0; self.rooms.len()];
        };
        let here = self
            .solid
            .as_ref()
            .and_then(|solid| solid.at(film, frame).ok());
        self.rooms
            .iter()
            .map(|room| room.ear_gain(frame, here.as_ref(), &settings))
            .collect()
    }

    /// Build the unified scene table for one segment window `[win_start, win_end)`.
    /// Evaluates `eval_state` at most once per unique knot, queries walls before the voice cap,
    /// and ranks voices after walls and buses with 3 dB hold.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_table<G>(
        &self,
        seg: Segment,
        win_start: i64,
        first_eval: i64,
        last_eval: i64,
        checkpoint_tick: i64,
        settings: Settings,
        active: &[&PlacedClipInfo],
        working_kept: &mut [bool],
        saved_kept: &mut [bool],
        clip_level: &G,
        mut omitted_out: Option<&mut BTreeSet<usize>>,
        state_cache: &mut Option<FrameState>,
    ) -> StageTable
    where
        G: Fn(usize, i64) -> f32,
    {
        let film = self.snapshot.film();
        let step = settings.step_ticks();
        let wall_step = settings.wall_step_ticks();
        let cut_smooth = settings.cut_smooth_ticks();
        let cap = settings.max_voices_count();
        let n_rooms = self.rooms.len();
        let has_rooms = n_rooms > 0;
        let has_walls = self.solid.is_some();
        let stride = active.len();

        let ramp = if seg.has_pre_cut {
            cut_smooth.min(seg.end - seg.start)
        } else {
            0
        };
        let need_pre_cut = ramp > 0
            && win_start < seg.start + ramp
            && active.iter().any(|info| info.from < seg.start);

        let knot_total = seg.knot_count(step);
        let k_first = ((first_eval - seg.start) / step).min(knot_total - 1);
        let k_last = (((last_eval - seg.start) / step) + 1).min(knot_total - 1);
        let k_len = (k_last - k_first + 1) as usize;

        let need_slow = has_walls || has_rooms;
        let (w_first, w_last, w_len) = if need_slow {
            let w_total = seg.knot_count(wall_step);
            let wf = ((first_eval - seg.start) / wall_step).min(w_total - 1);
            let wl = (((last_eval - seg.start) / wall_step) + 1).min(w_total - 1);
            (wf, wl, (wl - wf + 1) as usize)
        } else {
            (0, 0, 0)
        };

        let mut cp_grid = vec![ControlPoint::SILENT; k_len * stride];
        let mut wall_grid = if has_walls && stride > 0 {
            vec![0.0_f32; w_len * stride]
        } else {
            Vec::new()
        };
        let mut src_room_grid = if has_rooms && stride > 0 {
            vec![0.0_f32; w_len * stride * n_rooms]
        } else {
            Vec::new()
        };
        let mut ear_room_grid = if has_rooms {
            vec![0.0_f32; w_len * n_rooms]
        } else {
            Vec::new()
        };

        // Pre-cut frame snapshot (one evaluation at seg.start - 1 when needed).
        let mut pre_cut_cp = Vec::new();
        let mut pre_cut_occ = Vec::new();
        if need_pre_cut {
            if let Some(frame) = eval_state(film, state_cache, seg.start - 1) {
                pre_cut_cp.extend(active.iter().map(|info| eval_point(frame, info.place)));
                let here = self
                    .solid
                    .as_ref()
                    .and_then(|solid| solid.at(film, frame).ok());
                if let Some(here_ref) = &here {
                    pre_cut_occ.extend(active.iter().zip(&pre_cut_cp).map(|(info, cp)| {
                        if cp.gain > 0.0 {
                            self.eval_occlusion(here_ref, frame, info.place)
                        } else {
                            0.0
                        }
                    }));
                } else {
                    pre_cut_occ.resize(stride, 0.0);
                }
                if !working_kept.is_empty() && stride > cap {
                    let mut pre_kept = working_kept.to_vec();
                    let mut ranked = Vec::new();
                    let mut ear_r = vec![0.0_f32; n_rooms];
                    let mut src_r = vec![0.0_f32; stride * n_rooms];
                    if has_rooms {
                        for (r, room) in self.rooms.iter().enumerate() {
                            ear_r[r] = room.ear_gain(frame, here.as_ref(), &settings);
                        }
                        for (slot, info) in active.iter().enumerate() {
                            if let Some((pos, _)) = source_position(frame, info.place) {
                                for (r, room) in self.rooms.iter().enumerate() {
                                    if room.contains(frame, pos) {
                                        src_r[slot * n_rooms + r] = 1.0;
                                    }
                                }
                            }
                        }
                    }
                    let mut dummy_dropped = vec![false; stride];
                    rank_and_cap(
                        active,
                        &mut pre_cut_cp,
                        &pre_cut_occ,
                        &src_r,
                        &ear_r,
                        &self.rooms,
                        seg.start - 1,
                        cap,
                        &settings,
                        &mut pre_kept,
                        clip_level,
                        &mut ranked,
                        &mut dummy_dropped,
                        None,
                    );
                }
            } else {
                pre_cut_cp.resize(stride, ControlPoint::SILENT);
                pre_cut_occ.resize(stride, 0.0);
            }
        }

        // Single monotonic two-pointer pass over 10 ms (k) and 50 ms (w) knots:
        // calls `eval_state` at most once per unique tick.
        let mut k = k_first;
        let mut w = w_first;
        let k_end = if stride > 0 { k_last + 1 } else { k_first };
        let w_end = if need_slow { w_last + 1 } else { w_first };
        let mut tmp_cps = vec![ControlPoint::SILENT; stride];
        while k < k_end || w < w_end {
            let kt = if k < k_end {
                seg.knot_tick(k, step)
            } else {
                i64::MAX
            };
            let wt = if w < w_end {
                seg.knot_tick(w, wall_step)
            } else {
                i64::MAX
            };
            let tick = kt.min(wt);
            let do_k = k < k_end && kt == tick;
            let do_w = w < w_end && wt == tick;
            if let Some(frame) = eval_state(film, state_cache, tick) {
                if do_k {
                    let row_start = (k - k_first) as usize * stride;
                    let row = &mut cp_grid[row_start..row_start + stride];
                    for (slot, info) in active.iter().enumerate() {
                        row[slot] = eval_point(frame, info.place);
                    }
                }
                if do_w {
                    let cps = if do_k {
                        let row_start = (k - k_first) as usize * stride;
                        &cp_grid[row_start..row_start + stride]
                    } else {
                        for (slot, info) in active.iter().enumerate() {
                            tmp_cps[slot] = eval_point(frame, info.place);
                        }
                        &tmp_cps[..]
                    };
                    let any_wall_query =
                        has_walls && (has_rooms || cps.iter().any(|cp| cp.gain > 0.0));
                    let here = if any_wall_query {
                        self.solid
                            .as_ref()
                            .and_then(|solid| solid.at(film, frame).ok())
                    } else {
                        None
                    };
                    // Query walls for EVERY sound in reach BEFORE the voice cap.
                    if let Some(here_ref) = &here
                        && stride > 0
                    {
                        let row_start = (w - w_first) as usize * stride;
                        for (slot, info) in active.iter().enumerate() {
                            if cps[slot].gain > 0.0 {
                                wall_grid[row_start + slot] =
                                    self.eval_occlusion(here_ref, frame, info.place);
                            }
                        }
                    }
                    if has_rooms {
                        let ear_base = (w - w_first) as usize * n_rooms;
                        for (r, room) in self.rooms.iter().enumerate() {
                            ear_room_grid[ear_base + r] =
                                room.ear_gain(frame, here.as_ref(), &settings);
                        }
                        if stride > 0 {
                            let src_base = (w - w_first) as usize * stride * n_rooms;
                            for (slot, info) in active.iter().enumerate() {
                                if let Some((pos, _)) = source_position(frame, info.place) {
                                    for (r, room) in self.rooms.iter().enumerate() {
                                        if room.contains(frame, pos) {
                                            src_room_grid[src_base + slot * n_rooms + r] = 1.0;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if do_k {
                k += 1;
            }
            if do_w {
                w += 1;
            }
        }

        // Single voice-cap pass across 10 ms knots (after walls & buses, with 3 dB hold).
        let mut dropped_grid = Vec::new();
        if !working_kept.is_empty() && stride > 0 {
            // Save `kept_voices` right before evaluating the next block's starting knot so
            // block borders (even on non-aligned segments) match sequential runs to the bit.
            let k_save = if seg.start <= checkpoint_tick && checkpoint_tick < seg.end {
                Some(((checkpoint_tick - seg.start) / step).min(knot_total - 1))
            } else {
                None
            };
            let mut saved = false;
            let mut ranked = Vec::new();
            let mut occ_row = vec![0.0_f32; stride];
            let mut src_row = vec![0.0_f32; stride * n_rooms];
            let mut ear_row = vec![0.0_f32; n_rooms];
            dropped_grid.resize(k_len * stride, false);
            for k in k_first..=k_last {
                if k_save == Some(k) {
                    saved_kept.copy_from_slice(working_kept);
                    saved = true;
                }
                let tick = seg.knot_tick(k, step);
                if has_walls {
                    for slot in 0..stride {
                        occ_row[slot] = interp_slow(
                            seg,
                            tick,
                            wall_step,
                            w_first,
                            w_last,
                            &wall_grid,
                            stride,
                            slot,
                        );
                    }
                }
                if has_rooms {
                    for r in 0..n_rooms {
                        ear_row[r] = interp_slow(
                            seg,
                            tick,
                            wall_step,
                            w_first,
                            w_last,
                            &ear_room_grid,
                            n_rooms,
                            r,
                        );
                    }
                    for slot in 0..stride {
                        for r in 0..n_rooms {
                            src_row[slot * n_rooms + r] = interp_slow(
                                seg,
                                tick,
                                wall_step,
                                w_first,
                                w_last,
                                &src_room_grid,
                                stride * n_rooms,
                                slot * n_rooms + r,
                            );
                        }
                    }
                }
                let row_start = (k - k_first) as usize * stride;
                let row = &mut cp_grid[row_start..row_start + stride];
                let d_row = &mut dropped_grid[row_start..row_start + stride];
                rank_and_cap(
                    active,
                    row,
                    &occ_row,
                    &src_row,
                    &ear_row,
                    &self.rooms,
                    tick,
                    cap,
                    &settings,
                    working_kept,
                    clip_level,
                    &mut ranked,
                    d_row,
                    omitted_out.as_deref_mut(),
                );
            }
            if !saved && seg.end <= checkpoint_tick {
                saved_kept.copy_from_slice(working_kept);
            }
        }

        StageTable {
            seg,
            step,
            wall_step,
            ramp,
            need_pre_cut,
            k_first,
            k_last,
            w_first,
            w_last,
            stride,
            n_rooms,
            has_walls,
            pre_cut_cp,
            pre_cut_occ,
            cp_grid,
            wall_grid,
            src_room_grid,
            ear_room_grid,
            dropped_grid,
        }
    }

    /// Scan all segments with the exact same stage table and voice-cap ranking to find
    /// every clip index ever omitted beyond `max_voices`.
    pub(crate) fn find_omitted<G>(
        &self,
        end: i64,
        settings: Settings,
        clips: &[PlacedClipInfo],
        clip_level: G,
    ) -> BTreeSet<usize>
    where
        G: Fn(usize, i64) -> f32,
    {
        let mut omitted = BTreeSet::new();
        let cap = settings.max_voices_count();
        if clips.len() <= cap {
            return omitted;
        }
        let mut state_cache = None;
        let mut working_kept = vec![false; clips.len()];
        let mut saved_kept = vec![false; clips.len()];
        let mut active = Vec::new();
        for &seg in &self.segments {
            if seg.start >= end {
                break;
            }
            let win_end = seg.end.min(end);
            active.clear();
            for info in clips {
                if info.from < win_end && info.stop > seg.start {
                    active.push(info);
                }
            }
            if active.is_empty() {
                working_kept.fill(false);
                continue;
            }
            self.build_table(
                seg,
                seg.start,
                seg.start,
                win_end - 1,
                win_end,
                settings,
                &active,
                &mut working_kept,
                &mut saved_kept,
                &clip_level,
                Some(&mut omitted),
                &mut state_cache,
            );
        }
        omitted
    }

    fn eval_occlusion(&self, here: &Here<'_>, frame: &FrameState, place: ResolvedPlace) -> f32 {
        let Some((source, emitter_index)) = source_position(frame, place) else {
            return 0.0;
        };
        let (is_point, ignore): (bool, &[ObjectId]) = match emitter_index {
            Some(index) => (false, &self.same_group[index]),
            None => (true, &[]),
        };
        eval_occlusion_points(here, frame.camera.pos, source, is_point, ignore)
    }
}

/// Precomputed scene control table for one segment window.
pub(crate) struct StageTable {
    pub(crate) seg: Segment,
    step: i64,
    wall_step: i64,
    pub(crate) ramp: i64,
    pub(crate) need_pre_cut: bool,
    k_first: i64,
    k_last: i64,
    w_first: i64,
    w_last: i64,
    stride: usize,
    n_rooms: usize,
    has_walls: bool,
    pre_cut_cp: Vec<ControlPoint>,
    pre_cut_occ: Vec<f32>,
    cp_grid: Vec<ControlPoint>,
    wall_grid: Vec<f32>,
    src_room_grid: Vec<f32>,
    ear_room_grid: Vec<f32>,
    dropped_grid: Vec<bool>,
}

impl StageTable {
    pub(crate) fn cp_and_occ(&self, slot: usize, tick: i64, use_pre_cut: bool) -> (ControlPoint, f32) {
        let tick = tick.clamp(self.seg.start, self.seg.end - 1);
        let k = ((tick - self.seg.start) / self.step).clamp(self.k_first, self.k_last);
        let t0 = self.seg.knot_tick(k, self.step);
        let p0 = self.cp_grid[(k - self.k_first) as usize * self.stride + slot];
        let post_cp = if k < self.k_last {
            let t1 = self.seg.knot_tick(k + 1, self.step);
            let p1 = self.cp_grid[(k + 1 - self.k_first) as usize * self.stride + slot];
            if t1 > t0 {
                p0.lerp(p1, (tick - t0) as f32 / (t1 - t0) as f32)
            } else {
                p0
            }
        } else {
            p0
        };
        let post_occ = if self.has_walls {
            interp_slow(
                self.seg,
                tick,
                self.wall_step,
                self.w_first,
                self.w_last,
                &self.wall_grid,
                self.stride,
                slot,
            )
        } else {
            0.0
        };
        if use_pre_cut && tick < self.seg.start + self.ramp {
            let u = (tick - self.seg.start) as f32 / self.ramp as f32;
            let s = smooth_step(u);
            let occ = self.pre_cut_occ[slot] + (post_occ - self.pre_cut_occ[slot]) * s;
            (self.pre_cut_cp[slot].lerp(post_cp, s), occ)
        } else {
            (post_cp, post_occ)
        }
    }

    /// Source-inside-room share in `[0, 1]` for `(slot, room)` at `tick`, zeroed if capped out.
    pub(crate) fn src_in_room(&self, slot: usize, r: usize, tick: i64) -> f32 {
        let tick = tick.clamp(self.seg.start, self.seg.end - 1);
        if !self.dropped_grid.is_empty() {
            let k = ((tick - self.seg.start) / self.step).clamp(self.k_first, self.k_last);
            if self.dropped_grid[(k - self.k_first) as usize * self.stride + slot] {
                return 0.0;
            }
        }
        interp_slow(
            self.seg,
            tick,
            self.wall_step,
            self.w_first,
            self.w_last,
            &self.src_room_grid,
            self.stride * self.n_rooms,
            slot * self.n_rooms + r,
        )
    }

    /// Ear room output target gain in `[0, 1]` for room `r` at `tick`.
    pub(crate) fn ear_room_target(&self, r: usize, tick: i64) -> f32 {
        if self.n_rooms == 0 {
            return 0.0;
        }
        let tick = tick.clamp(self.seg.start, self.seg.end - 1);
        interp_slow(
            self.seg,
            tick,
            self.wall_step,
            self.w_first,
            self.w_last,
            &self.ear_room_grid,
            self.n_rooms,
            r,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn interp_slow(
    seg: Segment,
    tick: i64,
    wall_step: i64,
    w_first: i64,
    w_last: i64,
    grid: &[f32],
    row_stride: usize,
    col: usize,
) -> f32 {
    let w = ((tick - seg.start) / wall_step).clamp(w_first, w_last);
    let wt0 = seg.knot_tick(w, wall_step);
    let v0 = grid[(w - w_first) as usize * row_stride + col];
    if w < w_last {
        let wt1 = seg.knot_tick(w + 1, wall_step);
        let v1 = grid[(w + 1 - w_first) as usize * row_stride + col];
        if wt1 > wt0 {
            v0 + (v1 - v0) * ((tick - wt0) as f32 / (wt1 - wt0) as f32)
        } else {
            v0
        }
    } else {
        v0
    }
}

#[allow(clippy::too_many_arguments)]
fn rank_and_cap<G>(
    active: &[&PlacedClipInfo],
    row: &mut [ControlPoint],
    occ_row: &[f32],
    src_room_row: &[f32],
    ear_room_row: &[f32],
    rooms: &[ResolvedRoom],
    tick: i64,
    cap: usize,
    settings: &Settings,
    kept: &mut [bool],
    clip_level: &G,
    ranked: &mut Vec<(f32, usize)>,
    dropped_row: &mut [bool],
    omitted_out: Option<&mut BTreeSet<usize>>,
) where
    G: Fn(usize, i64) -> f32,
{
    let hold_gain = 10.0_f32.powf(VOICE_HOLD_DB / 20.0);
    let n_rooms = rooms.len();
    ranked.clear();
    dropped_row.fill(false);

    for (slot, (info, cp)) in active.iter().zip(row.iter()).enumerate() {
        if tick < info.from || tick >= info.stop {
            continue;
        }
        let wg = wall_attenuation(occ_row[slot], settings.wall_gain_db);
        let mut spatial = cp.gain * wg;
        for r in 0..n_rooms {
            if src_room_row[slot * n_rooms + r] > 0.0 {
                let room_level = rooms[r].wet * ear_room_row[r];
                spatial = spatial.max(room_level);
            }
        }
        if spatial > 0.0 {
            let level = clip_level(info.clip_index, tick) * info.bus_gain;
            let raw = spatial * level;
            if raw > 0.0 {
                let score = if kept[info.placed_index] {
                    raw * hold_gain
                } else {
                    raw
                };
                ranked.push((score, slot));
            }
        }
    }

    // Clear ended/inaudible voices from `kept`, then retain top `cap`.
    for info in active {
        if tick >= info.stop || tick < info.from {
            kept[info.placed_index] = false;
        }
    }

    if ranked.len() <= cap {
        for info in active {
            kept[info.placed_index] = false;
        }
        for &(_, slot) in ranked.iter() {
            kept[active[slot].placed_index] = true;
        }
        return;
    }

    ranked.sort_unstable_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| active[a.1].clip_index.cmp(&active[b.1].clip_index))
    });
    for info in active {
        kept[info.placed_index] = false;
    }
    for &(_, slot) in &ranked[..cap] {
        kept[active[slot].placed_index] = true;
    }
    if let Some(omitted) = omitted_out {
        for &(_, slot) in &ranked[cap..] {
            row[slot].gain = 0.0;
            dropped_row[slot] = true;
            omitted.insert(active[slot].clip_index);
        }
    } else {
        for &(_, slot) in &ranked[cap..] {
            row[slot].gain = 0.0;
            dropped_row[slot] = true;
        }
    }
}

fn eval_state<'a>(
    film: Film<'_>,
    state: &'a mut Option<FrameState>,
    tick: i64,
) -> Option<&'a FrameState> {
    let tick = Tick(tick);
    if let Some(existing) = state.as_mut()
        && film.update_state_at(tick, existing).is_ok()
    {
        return state.as_ref();
    }
    *state = film.state_at(tick).ok();
    state.as_ref()
}

fn source_position(frame: &FrameState, place: ResolvedPlace) -> Option<(Vec3, Option<usize>)> {
    match place.source {
        ResolvedSource::Point(at) => Some((at, None)),
        ResolvedSource::Object(index, _) => frame
            .objects
            .get(index)
            .and_then(|object| object.space().ok())
            .filter(|space| !space.size.contains(&0.0))
            .map(|space| (space.middle, Some(index))),
    }
}

fn eval_point(frame: &FrameState, place: ResolvedPlace) -> ControlPoint {
    let Some((pos, _)) = source_position(frame, place) else {
        return ControlPoint::SILENT;
    };
    let (distance, pan) = direction_pan(&frame.camera, pos);
    let gain = distance_gain(distance, place.near, place.far);
    let far_share = if distance <= place.near {
        0.0
    } else {
        ((distance - place.near) / (place.far - place.near)).clamp(0.0, 1.0)
    };
    ControlPoint {
        gain,
        pan,
        far_share,
    }
}

/// Share in `[0, 1]` of 5 points across ~0.5 m around `source` blocked from `ear`
/// by rigid surfaces outside `ignore`.
fn eval_occlusion_points(
    here: &Here<'_>,
    ear: Vec3,
    source: Vec3,
    is_point: bool,
    ignore: &[ObjectId],
) -> f32 {
    let delta = sub(source, ear);
    let dist = dot(delta, delta).sqrt();
    if !dist.is_finite() || dist <= 0.04 {
        return 0.0;
    }
    let dir = scale(delta, 1.0 / dist);
    let ref_up = if dir[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let right = normalize(cross(dir, ref_up));
    let up = if is_point {
        [0.0, 0.0, 1.0]
    } else {
        cross(right, dir)
    };
    let span_scale = (dist * 0.4 / 0.26).min(1.0);
    let offsets = if is_point {
        &RAY_OFFSETS_POINT
    } else {
        &RAY_OFFSETS_OBJECT
    };
    let mut blocked = 0u32;
    for &(ox, oy) in offsets {
        let sx = ox * span_scale;
        let sy = if is_point { oy } else { oy * span_scale };
        let pt = add(add(source, scale(right, sx)), scale(up, sy));
        if ray_blocked(here, ear, pt, ignore) {
            blocked += 1;
        }
    }
    blocked as f32 / offsets.len() as f32
}

/// Cast a ray from `ear` to `target`, stepping past surfaces in `ignore` (the emitter and its group).
fn ray_blocked(here: &Here<'_>, ear: Vec3, target: Vec3, ignore: &[ObjectId]) -> bool {
    let mut cur = ear;
    for _ in 0..8 {
        let delta = sub(target, cur);
        let rem = dot(delta, delta).sqrt();
        if !rem.is_finite() || rem <= 0.015 {
            return false;
        }
        let Ok(Some(touch)) = here.between(cur, target, What::Walls) else {
            return false;
        };
        if touch.distance_m >= rem - 0.01 {
            return false;
        }
        let skip = touch.distance_m <= 0.005 || ignore.binary_search(&touch.thing).is_ok();
        if !skip {
            return true;
        }
        let advance = (touch.distance_m + 0.003).min(rem);
        cur = add(cur, scale(delta, advance / rem));
    }
    false
}

/// For each scene object index, collect its own `ObjectId` plus all `ObjectId`s sharing any group with it.
fn build_same_group(scene: &rendom_scene::Scene) -> Vec<Vec<ObjectId>> {
    let mut obj_by_name: BTreeMap<&Name, (usize, ObjectId)> = BTreeMap::new();
    let mut result: Vec<Vec<ObjectId>> = Vec::with_capacity(scene.objects.len());
    for (idx, obj) in scene.objects.iter().enumerate() {
        let id = obj.id();
        obj_by_name.insert(&obj.name, (idx, id));
        result.push(vec![id]);
    }
    let groups: BTreeMap<&Name, &[Name]> = scene
        .groups
        .iter()
        .map(|g| (&g.name, g.members.as_slice()))
        .collect();
    for group in &scene.groups {
        let mut pending: Vec<&Name> = group.members.iter().collect();
        let mut seen = HashSet::new();
        let mut members: Vec<(usize, ObjectId)> = Vec::new();
        while let Some(name) = pending.pop() {
            if !seen.insert(name) {
                continue;
            }
            if let Some(children) = groups.get(name) {
                pending.extend(children.iter());
            } else if let Some(&pair) = obj_by_name.get(name) {
                members.push(pair);
            }
        }
        for &(idx, _) in &members {
            for &(_, other_id) in &members {
                result[idx].push(other_id);
            }
        }
    }
    for list in &mut result {
        list.sort_unstable_by_key(|id| id.0);
        list.dedup();
    }
    result
}

/// Digest of everything in `film` that acoustics can hear; omits visual-only fields (looks, colours, lighting, shutter).
fn compute_acoustic_digest(film: Film<'_>, has_solid: bool, rooms: &[ResolvedRoom]) -> Digest {
    use std::fmt::Write;
    let mut text = String::with_capacity(4096);
    let _ = writeln!(text, "solid={has_solid}");
    let _ = writeln!(text, "time={:?}", film.time);
    for shot in &film.scene.shots {
        let _ = writeln!(
            text,
            "shot={:?}|{:?}|{:?}|{:?}|{:?}",
            shot.name, shot.from, shot.to, shot.path, shot.camera
        );
    }
    let _ = writeln!(text, "groups={:?}", film.scene.groups);
    for obj in &film.scene.objects {
        let rigid_kind: (u8, Option<&str>, Option<Digest>, bool) = match &obj.build {
            Build::Solid { .. } => (1, None, None, false),
            Build::Mesh {
                file,
                digest,
                hang,
                ..
            } => (2, Some(file.as_str()), Some(*digest), hang.is_some()),
            _ => (0, None, None, false),
        };
        let is_mirror = obj.seen == Seen::Mirror;
        let _ = writeln!(
            text,
            "obj={:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{}|{}|{:?}|{:?}",
            obj.name,
            obj.size.map(f32::to_bits),
            obj.at.map(f32::to_bits),
            obj.yaw.to_bits(),
            obj.pitch.to_bits(),
            obj.roll.to_bits(),
            obj.hidden,
            is_mirror,
            obj.keys,
            rigid_kind
        );
    }
    let _ = writeln!(text, "acts={:?}", film.scene.acts);
    if let Some(perf) = film.rows {
        for (shot_name, performed) in &perf.shots {
            let _ = writeln!(text, "perf={}={}", shot_name, performed.history_digest());
        }
    }
    for room in rooms {
        let _ = writeln!(
            text,
            "room={}|{}|{:?}|{}",
            room.object_index,
            room.object_id.0,
            room.gains.map(f32::to_bits),
            room.wet.to_bits()
        );
    }
    Digest::of(text.as_bytes())
}
