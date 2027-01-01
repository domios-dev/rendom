//! Film-time clock and frame choice.

use std::time::{Duration, Instant};

/// Changes cadence only after a sustained change in foreground work.
#[derive(Default)]
pub(super) struct Cadence {
    every_other: bool,
    alike: u8,
}

impl Cadence {
    pub fn observe(&mut self, work_ms: f64, interval_ms: f64) {
        let moving_toward_switch = if self.every_other {
            work_ms < 0.9 * interval_ms
        } else {
            work_ms > interval_ms
        };
        self.alike = if moving_toward_switch {
            self.alike + 1
        } else {
            0
        };
        let threshold = if self.every_other { 24 } else { 8 };
        if self.alike >= threshold {
            self.every_other = !self.every_other;
            self.alike = 0;
        }
    }

    pub fn stride(&self) -> u64 {
        1 + u64::from(self.every_other)
    }
}

/// Pure film-time playback clock with strict real-time pacing and explicit frame-drop accounting.
///
/// Guarantees that playback never runs slower than film time: whenever drawing takes longer than
/// one frame interval (`1 / fps`), intermediate film slots are skipped and counted in `dropped`.
#[derive(Debug, Clone)]
pub(super) struct PlayClock {
    start_frame: u32,
    shot_len: u32,
    pub(super) fps: f64,
    pub(super) looping: bool,
    limit: Option<Duration>,
    pub(super) paused: bool,
    pub(super) in_point: Option<u32>,
    pub(super) out_point: Option<u32>,
    play_start: Instant,
    pub(super) anchor_wall: Instant,
    pub(super) transport_epoch: Instant,
    pub(super) speed: f64,
    pub(super) monitor: Option<(f32, bool)>,
    pub(super) anchor_slot: u64,
    last_shown_slot: Option<u64>,
    requested_slot: Option<u64>,
    current_frame: u32,
    shown: u64,
    dropped: u64,
}

/// What the playback loop should do next according to the film-time clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NextAction {
    /// Draw and present `frame` for `slot` at (or after) `present_at`.
    Draw {
        slot: u64,
        frame: u32,
        present_at: Instant,
        skipped_before: u64,
    },
    /// Wait until `until` (end of the final frame's display interval or time limit), then stop.
    FinishAt(Instant),
    /// Playback has reached the end of the shot (`--once`) or time limit (`--seconds`).
    Done,
}

impl PlayClock {
    pub(super) fn new(
        start_frame: u32,
        shot_len: u32,
        fps: f64,
        looping: bool,
        limit: Option<Duration>,
        now: Instant,
    ) -> Self {
        Self {
            start_frame,
            shot_len: shot_len.max(1),
            fps,
            looping,
            limit,
            paused: false,
            in_point: None,
            out_point: None,
            play_start: now,
            anchor_wall: now,
            transport_epoch: now,
            speed: 1.,
            monitor: None,
            anchor_slot: 0,
            last_shown_slot: None,
            requested_slot: None,
            current_frame: start_frame,
            shown: 0,
            dropped: 0,
        }
    }

    pub(super) fn update_span(&mut self, start_frame: u32, shot_len: u32, fps: f64, now: Instant) {
        self.start_frame = start_frame;
        self.shot_len = shot_len.max(1);
        self.fps = fps;
        let range = self.full_range();
        let clamp = |frame: u32| frame.clamp(range.0, range.1);
        self.in_point = self.in_point.map(clamp);
        self.out_point = self.out_point.map(clamp);
        self.current_frame = clamp(self.current_frame);
        self.reanchor(now);
    }

    pub(super) fn full_range(&self) -> (u32, u32) {
        (self.start_frame, self.start_frame + self.shot_len - 1)
    }

    pub(super) fn range(&self) -> (u32, u32) {
        let (first, last) = self.full_range();
        (
            self.in_point.unwrap_or(first),
            self.out_point.unwrap_or(last),
        )
    }

    pub(super) fn has_loop(&self) -> bool {
        self.in_point.is_some() || self.out_point.is_some()
    }

    fn reanchor(&mut self, now: Instant) {
        let (first, last) = self.range();
        let frame = self.current_frame;
        self.transport_epoch = now;
        self.anchor_wall = now;
        self.anchor_slot = u64::from(if (first..=last).contains(&frame) {
            frame - first
        } else {
            0
        });
        self.last_shown_slot = (first..=last).contains(&frame).then_some(self.anchor_slot);
        self.requested_slot = None;
    }

    pub(super) fn set_paused(&mut self, paused: bool, now: Instant) {
        if self.paused != paused {
            self.paused = paused;
            self.reanchor(now);
        }
    }

    pub(super) fn set_loop(&mut self, first: Option<u32>, last: Option<u32>, now: Instant) {
        let range = self.full_range();
        let clamp = |frame: u32| frame.clamp(range.0, range.1);
        self.in_point = first.map(clamp);
        self.out_point = last.map(clamp);
        self.reanchor(now);
    }

    pub(super) fn playback_len(&self) -> u64 {
        let (first, last) = self.range();
        u64::from(last - first) + 1
    }

    pub(super) fn frame_for_slot(&self, slot: u64) -> u32 {
        self.range().0 + (slot % self.playback_len()) as u32
    }

    /// Wall-clock time when `slot` begins displaying.
    pub(super) fn wall_of_slot(&self, slot: u64) -> Instant {
        let delta = slot.saturating_sub(self.anchor_slot) as f64 / (self.fps * self.speed);
        self.anchor_wall + Duration::from_secs_f64(delta)
    }

    /// Film slot that should be on screen at `now`.
    pub(super) fn slot_at(&self, now: Instant) -> u64 {
        let elapsed = now
            .saturating_duration_since(self.anchor_wall)
            .as_secs_f64();
        self.anchor_slot + (elapsed * self.fps * self.speed).floor() as u64
    }

    /// Records the initial warm frame (slot 0) right when it appears on screen, anchoring film time.
    pub(super) fn mark_first_shown(&mut self, now: Instant) {
        self.play_start = now;
        self.reanchor(now);
        self.shown = 1;
        self.dropped = 0;
    }

    /// Records that `slot` (`frame`) was just presented to the window, crediting any skipped slots.
    pub(super) fn record_shown(&mut self, slot: u64, frame: u32) -> u64 {
        let skipped = match self.last_shown_slot {
            Some(prev) if slot > prev + 1 => slot - prev - 1,
            _ => 0,
        };
        self.dropped += skipped;
        self.last_shown_slot = Some(slot);
        self.current_frame = frame;
        self.shown += 1;
        skipped
    }

    /// Decides which film slot to draw next (or whether playback has reached its end).
    pub(super) fn next_action(&mut self, now: Instant) -> NextAction {
        self.next_action_at(now, now)
    }

    /// Choose the slot for the expected presentation instant, keeping the stop time on wall time.
    pub(super) fn next_action_at(&mut self, now: Instant, seen_at: Instant) -> NextAction {
        self.next_action_stride(now, seen_at, 1)
    }

    pub(super) fn next_action_stride(
        &mut self,
        now: Instant,
        seen_at: Instant,
        stride: u64,
    ) -> NextAction {
        if let Some(limit) = self.limit {
            let end_wall = self.play_start + limit;
            if now >= end_wall {
                self.account_tail_drops(end_wall);
                return NextAction::Done;
            }
        }
        let now_slot = self.slot_at(seen_at);
        let target_slot = match self.last_shown_slot.max(self.requested_slot) {
            None => 0,
            Some(prev) => {
                let predicted = if !self.looping && self.slot_at(now) < self.playback_len() {
                    now_slot.min(self.playback_len() - 1)
                } else {
                    now_slot
                };
                prev + predicted.saturating_sub(prev).max(1).div_ceil(stride) * stride
            }
        };
        if !self.looping && target_slot >= self.playback_len() {
            let shot_end_wall = self.wall_of_slot(self.playback_len());
            if now < shot_end_wall {
                return NextAction::FinishAt(shot_end_wall);
            }
            self.account_tail_drops(shot_end_wall);
            return NextAction::Done;
        }
        let present_at = self.wall_of_slot(target_slot);
        if let Some(limit) = self.limit {
            let end_wall = self.play_start + limit;
            if present_at >= end_wall {
                return NextAction::FinishAt(end_wall);
            }
        }
        let skipped_before = match self.last_shown_slot {
            Some(prev) if target_slot > prev + 1 => target_slot - prev - 1,
            _ => 0,
        };
        let frame = self.frame_for_slot(target_slot);
        NextAction::Draw {
            slot: target_slot,
            frame,
            present_at,
            skipped_before,
        }
    }

    pub(super) fn record_presented(&mut self, slot: u64, frame: u32) {
        if self.last_shown_slot.is_none_or(|last| slot > last) {
            self.record_shown(slot, frame);
        }
    }

    pub(super) fn requested(&mut self, slot: u64) {
        self.requested_slot = Some(slot);
    }

    pub(super) fn next_uncapped(
        &self,
        now: Instant,
        seconds: Option<f64>,
        once: bool,
    ) -> NextAction {
        let slot = self.last_shown_slot.map_or(0, |slot| slot + 1);
        if seconds.is_some_and(|s| self.elapsed(now).as_secs_f64() >= s)
            || (once && slot >= self.playback_len())
        {
            return NextAction::Done;
        }
        NextAction::Draw {
            slot,
            frame: self.frame_for_slot(slot),
            present_at: now,
            skipped_before: 0,
        }
    }

    /// The requested playhead can be replaced by another transport action.
    pub(super) fn superseded(&self, requested: Option<Instant>) -> bool {
        requested.is_some_and(|epoch| self.transport_epoch != epoch)
    }

    /// Credits any film slots missed between the last shown frame and the exact playback end.
    pub(super) fn account_tail_drops(&mut self, end_wall: Instant) {
        let Some(prev) = self.last_shown_slot else {
            return;
        };
        let mut end_slot = self.slot_at(end_wall);
        if !self.looping {
            end_slot = end_slot.min(self.playback_len());
        }
        if end_slot > prev + 1 {
            self.dropped += end_slot - prev - 1;
            self.last_shown_slot = Some(end_slot - 1);
        }
    }

    pub(super) fn toggle_pause(&mut self, now: Instant) -> bool {
        self.set_paused(!self.paused, now);
        self.paused
    }

    pub(super) fn step_from(&mut self, displayed_frame: u32, delta: i32, now: Instant) -> u32 {
        self.set_paused(true, now);
        let (first, last) = self.full_range();
        displayed_frame
            .saturating_add_signed(delta)
            .clamp(first, last)
    }

    pub(super) fn seek(&mut self, frame: u32, now: Instant) -> u32 {
        let clamped = frame
            .max(self.start_frame)
            .min(self.start_frame + self.shot_len - 1);
        self.current_frame = clamped;
        self.reanchor(now);
        clamped
    }

    pub(super) fn is_paused(&self) -> bool {
        self.paused
    }

    pub(super) fn current_frame(&self) -> u32 {
        self.current_frame
    }

    pub(super) fn shown(&self) -> u64 {
        self.shown
    }

    pub(super) fn dropped(&self) -> u64 {
        self.dropped
    }

    pub(super) fn elapsed(&self, now: Instant) -> Duration {
        now.saturating_duration_since(self.play_start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_scene_plays_24_fps_over_10_seconds_with_zero_drops() {
        let start = Instant::now();
        let mut clock = PlayClock::new(0, 48, 24.0, true, Some(Duration::from_secs(10)), start);
        clock.mark_first_shown(start);
        let mut now = start;
        let draw_time = Duration::from_millis(12);
        loop {
            match clock.next_action(now) {
                NextAction::Done => break,
                NextAction::FinishAt(until) => {
                    now = until;
                    clock.account_tail_drops(until);
                    break;
                }
                NextAction::Draw {
                    slot,
                    frame,
                    present_at,
                    ..
                } => {
                    now += draw_time;
                    if now < present_at {
                        now = present_at;
                    }
                    clock.record_shown(slot, frame);
                }
            }
        }
        assert_eq!(clock.dropped(), 0);
        assert_eq!(clock.shown(), 240);
        assert!((clock.elapsed(now).as_secs_f64() - 10.0).abs() < 1e-6);
    }

    #[test]
    fn slow_scene_drops_frames_counts_them_and_ends_at_film_time() {
        let start = Instant::now();
        // 2-second shot (48 frames at 24 fps), played once, where each draw takes 125 ms (8 fps).
        let mut clock = PlayClock::new(0, 48, 24.0, false, None, start);
        clock.mark_first_shown(start);
        let mut now = start;
        let draw_time = Duration::from_millis(125);
        loop {
            match clock.next_action(now) {
                NextAction::Done => break,
                NextAction::FinishAt(until) => {
                    now = until;
                    clock.account_tail_drops(until);
                    break;
                }
                NextAction::Draw {
                    slot,
                    frame,
                    present_at,
                    ..
                } => {
                    now += draw_time;
                    if now < present_at {
                        now = present_at;
                    }
                    clock.record_shown(slot, frame);
                }
            }
        }
        assert!(
            clock.dropped() > 20,
            "expected drops on slow scene, got {}",
            clock.dropped()
        );
        assert_eq!(clock.shown() + clock.dropped(), 48);
        let wall = clock.elapsed(now).as_secs_f64();
        assert!(
            (1.95..=2.20).contains(&wall),
            "slow shot must end near 2.0 s film time, ended at {wall:.3} s"
        );
    }

    #[test]
    fn loop_phase_survives_reload_and_clamps_to_new_cut_length() {
        let start = Instant::now();
        let mut clock = PlayClock::new(10, 70, 24.0, true, None, start);
        clock.set_paused(true, start);
        clock.seek(37, start);
        clock.set_loop(Some(25), Some(45), start);
        clock.update_span(20, 20, 24.0, start);
        assert!(clock.is_paused());
        assert_eq!(clock.current_frame(), 37);
        assert_eq!(clock.range(), (25, 39));
        clock.set_paused(false, start);
        let NextAction::Draw { slot, frame, .. } = clock.next_action(start) else {
            panic!("expected the next frame");
        };
        assert_eq!(frame, 38);
        assert_eq!(clock.frame_for_slot(slot + 2), 25);
        clock.update_span(40, 4, 24.0, start);
        assert_eq!((clock.current_frame(), clock.range()), (40, (40, 40)));
    }

    #[test]
    fn pause_and_step_work() {
        let start = Instant::now();
        let mut clock = PlayClock::new(10, 48, 24.0, true, None, start);
        clock.mark_first_shown(start);
        assert_eq!(clock.current_frame(), 10);
        assert!(clock.toggle_pause(start));
        assert_eq!(clock.step_from(10, 1, start), 11);
        assert_eq!(clock.step_from(11, -2, start), 10);
        assert_eq!(clock.seek(30, start), 30);
        assert!(!clock.toggle_pause(start));
    }

    #[test]
    fn seek_reply_survives_input_until_the_playhead_is_replaced() {
        let start = Instant::now();
        let mut clock = PlayClock::new(0, 100, 24.0, true, None, start);
        clock.seek(24, start);
        let requested = Some(clock.transport_epoch);

        // Window activity can run another iteration while the seek picture is pending.
        let now = start + Duration::from_millis(17);
        let _ = clock.next_action(now);
        assert!(!clock.superseded(requested));

        clock.seek(48, now);
        assert!(clock.superseded(requested));
        assert!(!clock.superseded(None));
    }

    #[test]
    fn prediction_aims_ahead_and_does_not_request_the_same_slot_twice() {
        let start = Instant::now();
        let mut clock = PlayClock::new(0, 100, 24.0, true, None, start);
        clock.mark_first_shown(start);
        let expected = start + Duration::from_millis(95);
        let NextAction::Draw { slot, .. } = clock.next_action_at(start, expected) else {
            panic!("expected a picture");
        };
        assert_eq!(slot, 2);
        clock.requested(slot);
        let NextAction::Draw { slot, .. } = clock.next_action_at(start, expected) else {
            panic!("expected the next picture");
        };
        assert_eq!(slot, 3);
    }

    #[test]
    fn sustained_slow_work_uses_an_even_two_slot_cadence() {
        let start = Instant::now();
        let mut clock = PlayClock::new(0, 100, 24.0, true, None, start);
        clock.mark_first_shown(start);
        let mut cadence = Cadence::default();
        for _ in 0..7 {
            cadence.observe(45.0, 1000.0 / 24.0);
        }
        assert_eq!(cadence.stride(), 1);
        cadence.observe(45.0, 1000.0 / 24.0);
        assert_eq!(cadence.stride(), 2);
        for expected in [2, 4, 6] {
            let NextAction::Draw { slot, .. } =
                clock.next_action_stride(start, start, cadence.stride())
            else {
                panic!("expected a picture")
            };
            assert_eq!(slot, expected);
            clock.requested(slot);
        }
        for _ in 0..24 {
            cadence.observe(25.0, 1000.0 / 24.0);
        }
        assert_eq!(cadence.stride(), 1);
    }
}
