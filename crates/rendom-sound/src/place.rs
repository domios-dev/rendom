//! Spatial mixing from a bounded [`Stage`] table into per-bus stereo buffers,
//! allocating `(room, bus)` reverberators lazily on first send and retiring silent pairs.

pub use crate::ear::{
    FilePicker, InScene, Placement, SourcePlace, direction_pan, distance_gain, dullness_cutoff,
    equal_power, smooth_step, strength_gain, wall_attenuation,
};
pub use crate::settings::{KNOBS, Settings};

use crate::Sample;
use crate::ear::LowPass;
use crate::room::ReverbState;
use crate::stage::{ControlPoint, PlacedClipInfo, SPAN, Stage};
use rendom_scene::FrameState;
use std::collections::{BTreeMap, BTreeSet};
use std::f32::consts::FRAC_1_SQRT_2;

/// Substep size in samples for equal-power pan & filter linearization (1.0 ms; divides 480, 960, 2400, 9600, 48_000).
const SUBSTEP: i64 = 48;

/// Mix all placed clips active in `[from, from + count)` in bounded `SPAN` windows,
/// updating sparse DSP states to their exact values at `checkpoint_tick`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mix_into<G, S, F, E>(
    stage: &Stage,
    from: i64,
    count: usize,
    checkpoint_tick: i64,
    settings: Settings,
    clips: &[PlacedClipInfo],
    filters: &mut BTreeMap<usize, LowPass>,
    room_sends: &mut BTreeMap<(usize, usize), f32>,
    room_out_gains: &mut [f32],
    room_states: &mut BTreeMap<(usize, usize), ReverbState>,
    kept_voices: &mut Vec<usize>,
    clip_level: G,
    mut fill_mono: S,
    mut sample_film: F,
    mut emit: E,
) where
    G: Fn(usize, i64) -> f32,
    S: FnMut(usize, i64, &mut [f32]),
    F: FnMut(usize, i64) -> Sample,
    E: FnMut(usize, i64, Sample),
{
    if count == 0 || (clips.is_empty() && room_states.is_empty()) {
        return;
    }
    let to = from.saturating_add(count as i64);
    let main_end = checkpoint_tick.clamp(from, to);
    let track_kept = clips.len() > settings.max_voices_count();
    let mut state_cache: Option<FrameState> = None;

    // Phase 1: `[from, checkpoint_tick)` mutates the checkpointed state directly.
    let mut cursor = from;
    while cursor < main_end {
        let span_end = (cursor + SPAN).min(main_end);
        mix_span(
            stage,
            cursor,
            span_end,
            track_kept,
            settings,
            clips,
            filters,
            room_sends,
            room_out_gains,
            room_states,
            kept_voices,
            &clip_level,
            &mut fill_mono,
            &mut sample_film,
            &mut emit,
            &mut state_cache,
        );
        cursor = span_end;
    }

    // Retire ended/silent entries at `checkpoint_tick` so fresh and edited paths match identically.
    retire_at(clips, main_end, filters, room_sends, room_states, kept_voices);

    // Phase 2: optional lookahead `[checkpoint_tick, to)` runs on a temporary clone.
    if to > main_end {
        let mut la_filters = filters.clone();
        let mut la_sends = room_sends.clone();
        let mut la_out_gains = room_out_gains.to_vec();
        let mut la_rooms = room_states.clone();
        let mut la_kept = kept_voices.clone();
        let mut cursor = main_end;
        while cursor < to {
            let span_end = (cursor + SPAN).min(to);
            mix_span(
                stage,
                cursor,
                span_end,
                track_kept,
                settings,
                clips,
                &mut la_filters,
                &mut la_sends,
                &mut la_out_gains,
                &mut la_rooms,
                &mut la_kept,
                &clip_level,
                &mut fill_mono,
                &mut sample_film,
                &mut emit,
                &mut state_cache,
            );
            cursor = span_end;
        }
    }
}

fn retire_at(
    clips: &[PlacedClipInfo],
    tick: i64,
    filters: &mut BTreeMap<usize, LowPass>,
    room_sends: &mut BTreeMap<(usize, usize), f32>,
    room_states: &mut BTreeMap<(usize, usize), ReverbState>,
    kept_voices: &mut Vec<usize>,
) {
    filters.retain(|&idx, lp| clips[idx].stop > tick && !lp.is_silent());
    room_sends.retain(|&(idx, _), &mut send| clips[idx].stop > tick && send > 0.0);
    room_states.retain(|_, reverb| !reverb.is_silent());
    kept_voices.retain(|&idx| clips[idx].stop > tick);
}

#[allow(clippy::too_many_arguments)]
fn mix_span<G, S, F, E>(
    stage: &Stage,
    span_from: i64,
    span_to: i64,
    track_kept: bool,
    settings: Settings,
    clips: &[PlacedClipInfo],
    filters: &mut BTreeMap<usize, LowPass>,
    room_sends: &mut BTreeMap<(usize, usize), f32>,
    room_out_gains: &mut [f32],
    room_states: &mut BTreeMap<(usize, usize), ReverbState>,
    kept_voices: &mut Vec<usize>,
    clip_level: &G,
    fill_mono: &mut S,
    sample_film: &mut F,
    emit: &mut E,
    state_cache: &mut Option<FrameState>,
) where
    G: Fn(usize, i64) -> f32,
    S: FnMut(usize, i64, &mut [f32]),
    F: FnMut(usize, i64) -> Sample,
    E: FnMut(usize, i64, Sample),
{
    let span_len = (span_to - span_from) as usize;
    if span_len == 0 {
        return;
    }
    let rooms = stage.rooms();
    let n_rooms = rooms.len();
    let has_rooms = n_rooms > 0;
    let has_walls = stage.has_solid();
    let cut_smooth = settings.cut_smooth_ticks();
    let room_slew = settings.room_slew_per_sample();
    let cut_slew = 1.0 / cut_smooth as f32;
    let wall_gain_full = 10.0_f32.powf(settings.wall_gain_db / 20.0);
    let wall_alpha_full = LowPass::alpha(settings.wall_cutoff_hz);
    let wall_occ_gain = |occ: f32| -> f32 {
        if occ <= 0.0 {
            1.0
        } else if occ >= 1.0 {
            wall_gain_full
        } else {
            wall_attenuation(occ, settings.wall_gain_db)
        }
    };

    // Lazy sparse scratch buffers: allocated only for `(room_idx, bus)` pairs receiving input.
    let mut room_inputs: BTreeMap<(usize, usize), Vec<Sample>> = BTreeMap::new();
    let mut ear_room_targets: Vec<Vec<f32>> = if has_rooms {
        (0..n_rooms).map(|_| vec![0.0; span_len]).collect()
    } else {
        Vec::new()
    };
    let mut is_cut_sample = if has_rooms { vec![false; span_len] } else { Vec::new() };

    let mut active: Vec<&PlacedClipInfo> = Vec::new();
    let mut mono_buf = [0.0_f32; SUBSTEP as usize];
    let mut src_t0 = vec![0.0_f32; n_rooms];
    let mut src_t1 = vec![0.0_f32; n_rooms];
    let mut ear_t0 = vec![0.0_f32; n_rooms];
    let mut ear_t1 = vec![0.0_f32; n_rooms];

    for &seg in stage.segments() {
        if seg.end <= span_from || seg.start >= span_to {
            continue;
        }
        let win_start = span_from.max(seg.start);
        let win_end = span_to.min(seg.end);
        let first_eval = (win_start - win_start.rem_euclid(SUBSTEP)).max(seg.start);
        let last_tick = win_end - 1;
        let last_eval = ((last_tick - last_tick.rem_euclid(SUBSTEP)) + SUBSTEP).min(seg.end - 1);
        let step = settings.step_ticks();
        let knot_total = seg.knot_count(step);
        let k_first = ((first_eval - seg.start) / step).min(knot_total - 1);
        let k_last = (((last_eval - seg.start) / step) + 1).min(knot_total - 1);
        let knot_start = seg.knot_tick(k_first, step);
        let knot_end = seg.knot_tick(k_last, step);

        active.clear();
        for info in clips {
            if info.from <= knot_end && info.stop > knot_start {
                active.push(info);
            }
        }
        if active.is_empty() && !has_rooms {
            if track_kept {
                kept_voices.clear();
            }
            continue;
        }

        let table = stage.build_table(
            seg,
            win_start,
            first_eval,
            last_eval,
            span_to,
            track_kept,
            settings,
            &active,
            kept_voices,
            clip_level,
            None,
            state_cache,
        );

        let ramp_end = seg.start + table.ramp;
        if has_rooms {
            let cut_end = if seg.has_pre_cut { (seg.start + cut_smooth).min(win_end) } else { win_start };
            if cut_end > win_start {
                is_cut_sample[(win_start - span_from) as usize..(cut_end - span_from) as usize].fill(true);
            }
            let mut cursor = win_start;
            while cursor < win_end {
                let base = cursor - cursor.rem_euclid(SUBSTEP);
                let b_start = base.max(seg.start);
                let b_end = (base + SUBSTEP).min(seg.end);
                let sub_end = win_end.min(b_end);
                let sub_len = (sub_end - cursor) as usize;
                let eval_end = if b_end == seg.end { (seg.end - 1).max(b_start) } else { b_end };
                let span = (eval_end - b_start) as f32;
                let inv = if span > 0.0 { 1.0 / span } else { 0.0 };
                let start_off = (cursor - b_start) as f32;
                let off = (cursor - span_from) as usize;
                for r in 0..n_rooms {
                    let g0 = table.ear_room_target(r, b_start);
                    let g1 = table.ear_room_target(r, eval_end);
                    let dg = (g1 - g0) * inv;
                    let mut g = g0 + dg * start_off;
                    for slot in &mut ear_room_targets[r][off..off + sub_len] {
                        *slot = g;
                        g += dg;
                    }
                }
                cursor = sub_end;
            }
        }

        for (slot, info) in active.iter().enumerate() {
            let clip_start = win_start.max(info.from);
            let clip_end = win_end.min(info.stop);
            if clip_start >= clip_end {
                continue;
            }
            let use_pre_cut = table.need_pre_cut && info.from < seg.start;
            let mut filter = if clip_start == info.from {
                LowPass::default()
            } else {
                filters.get(&info.placed_index).copied().unwrap_or_default()
            };

            let mut cur_sends = if has_rooms {
                if clip_start == info.from {
                    (0..n_rooms).map(|r| table.src_in_room(slot, r, clip_start)).collect()
                } else {
                    (0..n_rooms)
                        .map(|r| room_sends.get(&(info.placed_index, r)).copied().unwrap_or(0.0))
                        .collect()
                }
            } else {
                Vec::new()
            };

            let always_in_scene = info.in_scene.is_always_in_scene();
            let mut cached_end: Option<(i64, ControlPoint, f32, [f32; 2], f32)> = None;
            let mut cursor = clip_start;
            let bus = info.bus;
            while cursor < clip_end {
                let base = cursor - cursor.rem_euclid(SUBSTEP);
                let raw_start = base.max(seg.start);
                let raw_end = (base + SUBSTEP).min(seg.end);
                let (b_start, b_end) =
                    if use_pre_cut && raw_start < ramp_end && ramp_end < raw_end {
                        if cursor < ramp_end { (raw_start, ramp_end) } else { (ramp_end, raw_end) }
                    } else {
                        (raw_start, raw_end)
                    };
                let sub_start = cursor;
                let sub_end = clip_end.min(b_end);
                let sub_len = (sub_end - sub_start) as usize;
                let eval_end = if b_end == seg.end { (seg.end - 1).max(b_start) } else { b_end };
                let (cp0, occ0, [l0, r0], w0) = match cached_end {
                    Some((tick, cp, occ, lr, w)) if tick == b_start => (cp, occ, lr, w),
                    _ => {
                        let (cp, occ) = table.cp_and_occ(slot, b_start, use_pre_cut);
                        let wg = wall_occ_gain(occ);
                        let lr = equal_power(cp.pan).map(|g| g * cp.gain * wg);
                        let w = if always_in_scene { 1.0 } else { info.in_scene.at(b_start, cut_smooth) };
                        (cp, occ, lr, w)
                    }
                };
                let (cp1, occ1) = table.cp_and_occ(slot, eval_end, use_pre_cut);
                let wg1 = wall_occ_gain(occ1);
                let [l1, r1] = equal_power(cp1.pan).map(|g| g * cp1.gain * wg1);
                let w1 = if always_in_scene { 1.0 } else { info.in_scene.at(eval_end, cut_smooth) };
                cached_end = Some((eval_end, cp1, occ1, [l1, r1], w1));

                let mut any_room_feed = false;
                if has_rooms {
                    for r_idx in 0..n_rooms {
                        let st0 = table.src_in_room(slot, r_idx, b_start);
                        let st1 = table.src_in_room(slot, r_idx, eval_end);
                        let et0 = table.ear_room_target(r_idx, b_start);
                        let et1 = table.ear_room_target(r_idx, eval_end);
                        src_t0[r_idx] = st0;
                        src_t1[r_idx] = st1;
                        ear_t0[r_idx] = et0;
                        ear_t1[r_idx] = et1;
                        if st0 > 0.0
                            || st1 > 0.0
                            || cur_sends[r_idx] > 0.0
                            || ((et0 > 0.0 || et1 > 0.0) && (cp0.gain > 0.0 || cp1.gain > 0.0))
                        {
                            any_room_feed = true;
                        }
                    }
                }

                let active_audio = cp0.gain > 0.0
                    || cp1.gain > 0.0
                    || w0 < 1.0
                    || w1 < 1.0
                    || !filter.is_silent()
                    || any_room_feed;

                if active_audio {
                    let alpha = if has_walls {
                        let occ_mid = 0.5 * (occ0 + occ1);
                        let far_mid = 0.5 * (cp0.far_share + cp1.far_share);
                        if occ_mid >= 1.0 && settings.wall_cutoff_hz <= settings.far_cutoff_hz {
                            wall_alpha_full
                        } else if occ_mid <= 0.0 && far_mid <= 0.0 {
                            1.0
                        } else {
                            LowPass::alpha(dullness_cutoff(occ_mid, far_mid, &settings))
                        }
                    } else {
                        1.0
                    };
                    let span = (eval_end - b_start) as f32;
                    let inv_span = if span > 0.0 { 1.0 / span } else { 0.0 };
                    let dl = (l1 - l0) * inv_span;
                    let dr = (r1 - r0) * inv_span;
                    let dw = (w1 - w0) * inv_span;
                    let start_off = (sub_start - b_start) as f32;
                    let mut l = l0 + dl * start_off;
                    let mut r = r0 + dr * start_off;
                    let mut w = w0 + dw * start_off;

                    fill_mono(info.clip_index, sub_start, &mut mono_buf[..sub_len]);
                    let pure_in_scene = w0 >= 1.0 && w1 >= 1.0;

                    if pure_in_scene && !has_rooms {
                        // Loop 1: dry-only placed mix (no rooms, fully in scene).
                        if alpha >= 1.0 {
                            for i in 0..sub_len {
                                let x = mono_buf[i];
                                emit(bus, sub_start + i as i64, [x * l, x * r]);
                                l += dl;
                                r += dr;
                            }
                            if sub_len > 0 {
                                filter.track(mono_buf[sub_len - 1]);
                            }
                        } else {
                            for i in 0..sub_len {
                                let y = filter.push_fast(mono_buf[i], alpha);
                                emit(bus, sub_start + i as i64, [y * l, y * r]);
                                l += dl;
                                r += dr;
                            }
                            filter.flush();
                        }
                    } else {
                        // Loop 2: general path (rooms and/or in_scene crossfade).
                        let mut dry_buf = [[0.0_f32; 2]; SUBSTEP as usize];
                        let mut w_buf = [1.0_f32; SUBSTEP as usize];
                        for i in 0..sub_len {
                            let tick = sub_start + i as i64;
                            let x = mono_buf[i];
                            let y = if alpha >= 1.0 {
                                filter.track(x);
                                x
                            } else {
                                filter.push_fast(x, alpha)
                            };
                            let placed_dry = if pure_in_scene {
                                [y * l, y * r]
                            } else {
                                w_buf[i] = w;
                                [y * l * w, y * r * w]
                            };
                            dry_buf[i] = placed_dry;
                            if pure_in_scene {
                                emit(bus, tick, placed_dry);
                            } else {
                                let f = sample_film(info.clip_index, tick);
                                let share = 1.0 - w;
                                emit(bus, tick, [placed_dry[0] + f[0] * share, placed_dry[1] + f[1] * share]);
                                w += dw;
                            }
                            l += dl;
                            r += dr;
                        }
                        if alpha < 1.0 {
                            filter.flush();
                        }
                        if has_rooms {
                            let base_off = (sub_start - span_from) as usize;
                            for r_idx in 0..n_rooms {
                                let wet = rooms[r_idx].wet;
                                if wet <= 0.0 {
                                    continue;
                                }
                                let st0 = src_t0[r_idx];
                                let dst_st = (src_t1[r_idx] - st0) * inv_span;
                                let et0 = ear_t0[r_idx];
                                let dst_et = (ear_t1[r_idx] - et0) * inv_span;
                                let mut cur = cur_sends[r_idx];
                                let steady_outside_silent = dst_st == 0.0
                                    && st0 <= 0.0
                                    && cur <= 0.0
                                    && et0 <= 0.0
                                    && ear_t1[r_idx] <= 0.0;
                                if steady_outside_silent {
                                    continue;
                                }
                                let dst = &mut room_inputs
                                    .entry((r_idx, bus))
                                    .or_insert_with(|| vec![[0.0; 2]; span_len])[base_off..base_off + sub_len];
                                let steady_inside =
                                    dst_st == 0.0 && st0 >= 1.0 && cur >= 1.0 && pure_in_scene;
                                if steady_inside {
                                    let scale = FRAC_1_SQRT_2 * wet;
                                    for i in 0..sub_len {
                                        let f = mono_buf[i] * scale;
                                        dst[i][0] += f;
                                        dst[i][1] += f;
                                    }
                                } else {
                                    let mut st = st0 + dst_st * start_off;
                                    let mut et = et0 + dst_et * start_off;
                                    for i in 0..sub_len {
                                        cur = st.clamp(cur - room_slew, cur + room_slew);
                                        let src_feed = mono_buf[i] * FRAC_1_SQRT_2 * w_buf[i] * cur * wet;
                                        let ear_scale = (1.0 - cur) * et * 0.5 * wet;
                                        dst[i][0] += src_feed + dry_buf[i][0] * ear_scale;
                                        dst[i][1] += src_feed + dry_buf[i][1] * ear_scale;
                                        st += dst_st;
                                        et += dst_et;
                                    }
                                    cur_sends[r_idx] = cur;
                                }
                            }
                        }
                    }
                }
                cursor = sub_end;
            }

            if info.stop > win_end && !filter.is_silent() {
                filters.insert(info.placed_index, filter);
            } else {
                filters.remove(&info.placed_index);
            }
            if has_rooms {
                for (r_idx, &send) in cur_sends.iter().enumerate() {
                    if info.stop > win_end && send > 0.0 {
                        room_sends.insert((info.placed_index, r_idx), send);
                    } else {
                        room_sends.remove(&(info.placed_index, r_idx));
                    }
                }
            }
        }
    }

    // Process only active `(room_idx, bus)` pairs in this span; retire silent pairs immediately.
    if has_rooms {
        let mut active_pairs: BTreeSet<(usize, usize)> = room_states.keys().copied().collect();
        active_pairs.extend(room_inputs.keys().copied());
        let zeros = vec![[0.0; 2]; span_len];
        let mut room_active = vec![false; span_len];
        let mut room_out_curve = vec![0.0_f32; span_len];

        for (r_idx, room) in rooms.iter().enumerate() {
            let pairs: Vec<usize> = active_pairs
                .range((r_idx, 0)..=(r_idx, usize::MAX))
                .map(|&(_, bus)| bus)
                .collect();
            if pairs.is_empty() {
                room_out_gains[r_idx] = ear_room_targets[r_idx][span_len - 1];
                continue;
            }
            room_active.fill(false);
            let mut wet_by_bus: Vec<(usize, Vec<Sample>)> = Vec::with_capacity(pairs.len());
            for bus in pairs {
                let input = room_inputs.get(&(r_idx, bus)).map_or(zeros.as_slice(), Vec::as_slice);
                let mut wet_out = vec![[0.0; 2]; span_len];
                let reverb = room_states.entry((r_idx, bus)).or_insert_with(ReverbState::new);
                reverb.process_buffer_marked(
                    input,
                    &mut wet_out,
                    Some(&mut room_active),
                    room.gains,
                    settings.room_damp_hz,
                );
                if reverb.is_silent() {
                    room_states.remove(&(r_idx, bus));
                }
                wet_by_bus.push((bus, wet_out));
            }

            let mut cur_out = room_out_gains[r_idx];
            let targets = &ear_room_targets[r_idx];
            for i in 0..span_len {
                let target = targets[i];
                if !room_active[i] {
                    cur_out = target;
                } else {
                    let slew = if is_cut_sample[i] { cut_slew } else { room_slew };
                    cur_out = target.clamp(cur_out - slew, cur_out + slew);
                }
                room_out_curve[i] = cur_out;
            }
            room_out_gains[r_idx] = cur_out;

            for (bus, buf) in wet_by_bus {
                for (offset, (&sample, &gain)) in buf.iter().zip(room_out_curve.iter()).enumerate() {
                    if gain > 0.0 && (sample[0] != 0.0 || sample[1] != 0.0) {
                        emit(bus, span_from + offset as i64, [sample[0] * gain, sample[1] * gain]);
                    }
                }
            }
        }
    }
}
