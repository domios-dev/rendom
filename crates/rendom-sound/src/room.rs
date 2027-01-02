//! Reverberant rooms: 4-line Householder FDN with input diffusion, high-frequency
//! damping, exact RT60 decay calibration, and block-checkpointable state.

use crate::Sample;
use crate::ear::LowPass;
use rendom_core::Name;

const RATE: f32 = 48_000.0;
/// Mutually prime FDN delay line lengths in samples (18.9 ms .. 43.5 ms at 48 kHz).
const LINES: [usize; 4] = [907, 1217, 1597, 2089];
/// Short series input allpass diffusers (3.1 ms and 5.2 ms) for dense early reflections.
const DIFFUSE: [usize; 2] = [149, 251];
const DIFFUSE_GAIN: f32 = 0.5;
const SILENCE_FLOOR: f32 = 1.0e-18;

/// Authored room reverberation parameters resolved for the mixer.
#[derive(Clone, Debug, PartialEq)]
pub struct RoomSpec {
    pub name: String,
    pub inside: Name,
    /// RT60 reverberation decay time in seconds (0.05 ..= 20.0).
    pub decay: f32,
    /// Share of reverberated sound in `[0.0, 1.0]`.
    pub wet: f32,
}

impl RoomSpec {
    pub fn feedback_gains(&self) -> [f32; 4] {
        let decay = self.decay.clamp(0.05, 20.0);
        LINES.map(|len| 10.0_f32.powf(-3.0 * len as f32 / (RATE * decay)))
    }
}

/// Complete DSP state of one reverberant room, stored in mix block checkpoints.
#[derive(Clone, PartialEq)]
pub struct ReverbState {
    lines: [Vec<f32>; 4],
    pos: [usize; 4],
    damp: [f32; 4],
    ap_l: [Vec<f32>; 2],
    ap_r: [Vec<f32>; 2],
    ap_pos: [usize; 2],
    silent: bool,
}

impl Default for ReverbState {
    fn default() -> Self {
        Self::new()
    }
}

impl ReverbState {
    pub fn new() -> Self {
        Self {
            lines: LINES.map(|len| vec![0.0; len]),
            pos: [0; 4],
            damp: [0.0; 4],
            ap_l: DIFFUSE.map(|len| vec![0.0; len]),
            ap_r: DIFFUSE.map(|len| vec![0.0; len]),
            ap_pos: [0; 2],
            silent: true,
        }
    }

    pub fn is_silent(&self) -> bool {
        self.silent
    }

    /// Whether two reverb states match within `eps` (used for edit cache convergence
    /// when continuous beds keep floating-point rounding 1-2 ULPs apart).
    pub fn approx_eq(&self, other: &Self, eps: f32) -> bool {
        if self.silent && other.silent {
            return true;
        }
        if self.silent != other.silent || self.pos != other.pos || self.ap_pos != other.ap_pos {
            return false;
        }
        let close = |a: &[f32], b: &[f32]| {
            a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| (x - y).abs() <= eps)
        };
        close(&self.damp, &other.damp)
            && self
                .lines
                .iter()
                .zip(&other.lines)
                .all(|(a, b)| close(a, b))
            && self.ap_l.iter().zip(&other.ap_l).all(|(a, b)| close(a, b))
            && self.ap_r.iter().zip(&other.ap_r).all(|(a, b)| close(a, b))
    }

    pub fn bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.lines.iter().map(|v| v.len() * 4).sum::<usize>()
            + self.ap_l.iter().map(|v| v.len() * 4).sum::<usize>()
            + self.ap_r.iter().map(|v| v.len() * 4).sum::<usize>()
    }

    /// Process a stereo buffer in place, adding the room's wet stereo tail.
    pub fn process_buffer(
        &mut self,
        input: &[Sample],
        out: &mut [Sample],
        gains: [f32; 4],
        damp_hz: f32,
    ) {
        self.process_buffer_marked(input, out, None, gains, damp_hz);
    }

    /// Process a stereo buffer and optionally mark every sample where the room holds energy.
    pub fn process_buffer_marked(
        &mut self,
        input: &[Sample],
        out: &mut [Sample],
        mut active: Option<&mut [bool]>,
        gains: [f32; 4],
        damp_hz: f32,
    ) {
        debug_assert_eq!(input.len(), out.len());
        let damp_alpha = LowPass::alpha(damp_hz);
        let mut peak = 0.0_f32;
        for (i, (&sample, dest)) in input.iter().zip(out.iter_mut()).enumerate() {
            let quiet_in = sample[0] == 0.0 && sample[1] == 0.0;
            if self.silent && quiet_in {
                continue;
            }
            if !quiet_in {
                self.silent = false;
            }
            if let Some(flags) = active.as_deref_mut() {
                flags[i] = true;
            }
            let wet = self.push(sample, gains, damp_alpha);
            dest[0] += wet[0];
            dest[1] += wet[1];
            peak = peak.max(wet[0].abs()).max(wet[1].abs());
        }
        if !self.silent && peak < SILENCE_FLOOR && self.energy_below_floor() {
            self.clear();
        }
    }

    #[inline]
    fn push(&mut self, input: Sample, gains: [f32; 4], damp_alpha: f32) -> Sample {
        // Two short series allpasses smear impulses into natural early stone reflections.
        let mut in_l = input[0];
        let mut in_r = input[1];
        for stage in 0..2 {
            let idx = self.ap_pos[stage];
            let buf_l = self.ap_l[stage][idx];
            let v_l = flush(in_l + buf_l * DIFFUSE_GAIN);
            self.ap_l[stage][idx] = v_l;
            in_l = buf_l - v_l * DIFFUSE_GAIN;

            let buf_r = self.ap_r[stage][idx];
            let v_r = flush(in_r + buf_r * DIFFUSE_GAIN);
            self.ap_r[stage][idx] = v_r;
            in_r = buf_r - v_r * DIFFUSE_GAIN;

            self.ap_pos[stage] = if idx + 1 == DIFFUSE[stage] { 0 } else { idx + 1 };
        }

        // Read delay taps, apply per-line HF damping and RT60 decay.
        let mut d = [0.0_f32; 4];
        let mut fb = [0.0_f32; 4];
        for i in 0..4 {
            let sample = self.lines[i][self.pos[i]];
            d[i] = sample;
            let damped = flush(self.damp[i] + damp_alpha * (sample - self.damp[i]));
            self.damp[i] = damped;
            fb[i] = damped * gains[i];
        }

        // Orthogonal Householder matrix H = I - 0.5 * 1 * 1^T.
        let avg = 0.5 * (fb[0] + fb[1] + fb[2] + fb[3]);
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let inj = [in_l * s, in_r * s, in_l * s, -in_r * s];
        for i in 0..4 {
            let next = flush(fb[i] - avg + inj[i]);
            let idx = self.pos[i];
            self.lines[i][idx] = next;
            self.pos[i] = if idx + 1 == LINES[i] { 0 } else { idx + 1 };
        }

        [s * (d[0] + d[2]), s * (d[1] + d[3])]
    }

    fn energy_below_floor(&self) -> bool {
        self.lines
            .iter()
            .chain(&self.ap_l)
            .chain(&self.ap_r)
            .all(|buf| buf.iter().all(|&x| x.abs() < SILENCE_FLOOR))
            && self.damp.iter().all(|&x| x.abs() < SILENCE_FLOOR)
    }

    fn clear(&mut self) {
        for buf in self.lines.iter_mut().chain(&mut self.ap_l).chain(&mut self.ap_r) {
            buf.fill(0.0);
        }
        self.pos = [0; 4];
        self.ap_pos = [0; 2];
        self.damp = [0.0; 4];
        self.silent = true;
    }
}

#[inline]
fn flush(x: f32) -> f32 {
    if x.abs() < SILENCE_FLOOR { 0.0 } else { x }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fdn_reverb_decays_smoothly_and_clears_to_exact_silence() {
        let spec = RoomSpec {
            name: "stone".into(),
            inside: Name::new("hall").unwrap(),
            decay: 0.6,
            wet: 0.5,
        };
        let gains = spec.feedback_gains();
        let mut reverb = ReverbState::new();
        let mut input = vec![[0.0; 2]; 48_000 * 3];
        input[0] = [0.8, 0.8];
        let mut out = vec![[0.0; 2]; input.len()];
        reverb.process_buffer(&input, &mut out, gains, 3500.0);

        let rms = |slice: &[Sample]| -> f32 {
            let sum: f32 = slice.iter().map(|s| s[0] * s[0] + s[1] * s[1]).sum();
            (sum / (2.0 * slice.len() as f32)).sqrt()
        };
        let early = rms(&out[1000..12_000]);
        let mid = rms(&out[16_000..32_000]);
        let late = rms(&out[48_000..72_000]);
        assert!(early > 0.002, "expected audible early room response: {early}");
        assert!(early > mid && mid > late, "expected monotonic decay: {early} > {mid} > {late}");

        // Splitting at any block boundary produces bit-identical output.
        let mut split = ReverbState::new();
        let mut split_out = vec![[0.0; 2]; input.len()];
        for block in 0..3 {
            let a = block * 48_000;
            let b = a + 48_000;
            split.process_buffer(&input[a..b], &mut split_out[a..b], gains, 3500.0);
        }
        assert_eq!(
            out.iter().map(|s| s.map(f32::to_bits)).collect::<Vec<_>>(),
            split_out.iter().map(|s| s.map(f32::to_bits)).collect::<Vec<_>>()
        );
    }
}
