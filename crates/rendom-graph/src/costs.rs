//! What passes have cost so far, and how much of one fits into a submission.
use std::collections::HashMap;
use std::ops::Range;

/// Into how many slices a pass is thought to be cut; experience is kept for each.
pub(crate) const SLICES: u32 = 256;
/// So many sizes of one pass are remembered; the oldest goes first.
const SIZES: usize = 8;
/// So many passes are remembered. More only come up when shaders are edited for hours.
const PASSES: usize = 512;
/// Up to this many times a size seen, experience with it counts. A pass that grows more at once is measured again
/// from its first slice on, so that no submission comes near the 2 s after which Windows takes the card away.
const GROWTH: f64 = 16.0;

/// How much work a pass is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Size {
    pub groups: [u32; 3],
    /// Never cut.
    pub whole: bool,
}

impl Size {
    /// The axis it is cut along.
    pub fn axis(&self) -> usize {
        (0..3).rev().find(|a| self.groups[*a] > 1).unwrap_or(0)
    }
    /// How many pieces there could be at most.
    pub fn units(&self) -> u32 {
        if self.whole {
            1
        } else {
            self.groups[self.axis()]
        }
    }
    pub fn slices(&self) -> usize {
        self.units().min(SLICES) as usize
    }
    fn all(&self) -> f64 {
        self.groups.iter().map(|g| *g as f64).product()
    }
}

#[derive(Clone)]
struct Seen {
    size: Size,
    slices: Vec<Option<f64>>,
    /// From another film: only a guess, which the first measurement replaces.
    guess: bool,
}

/// Experience with one pass, the newest size last.
#[derive(Clone, Default)]
struct Pass {
    sizes: Vec<Seen>,
    used: u64,
}

#[derive(Clone, Default)]
pub(crate) struct Costs {
    passes: HashMap<String, Pass>,
    clock: u64,
}

/// The same shader may have more to do in another film. It is planned as if it took so many times as long: then even
/// with forty times the work no submission comes near the 2 s after which Windows takes the card away.
const DOUBT: f64 = 4.0;

impl Costs {
    /// What is worth knowing in another film. Costs that were a guess already do not grow by it.
    pub fn for_another(mut self) -> Self {
        for seen in self.passes.values_mut().flat_map(|pass| &mut pass.sizes).filter(|seen| !seen.guess) {
            seen.slices.iter_mut().flatten().for_each(|ms| *ms *= DOUBT);
            seen.guess = true;
        }
        self
    }

    /// How many sizes of passes are remembered.
    pub fn len(&self) -> usize {
        self.passes.values().map(|p| p.sizes.len()).sum()
    }

    /// Milliseconds of each slice, None where nothing is known. What this size has not shown yet comes from the size
    /// nearest to it: a pass whose number of groups changes from frame to frame need not be measured anew.
    pub fn of(&self, pass: &str, size: Size) -> Vec<Option<f64>> {
        let n = size.slices();
        let mut costs = vec![None; n];
        let Some(p) = self.passes.get(pass) else {
            return costs;
        };
        let far = |s: &Seen| (size.all() / s.size.all()).ln().abs();
        let near = p
            .sizes
            .iter()
            .filter(|s| s.size != size && size.all() <= s.size.all() * GROWTH)
            .min_by(|a, b| far(a).total_cmp(&far(b)));
        if let Some(s) = near {
            let more = size.all() / s.size.all() * s.slices.len() as f64 / n as f64;
            let same_way = s.size.axis() == size.axis();
            let dearest = s.slices.iter().flatten().copied().reduce(f64::max);
            for (i, c) in costs.iter_mut().enumerate() {
                let there = (2 * i + 1) * s.slices.len() / (2 * n);
                let known = if same_way { s.slices[there] } else { None };
                *c = known.or(dearest).map(|c| c * more);
            }
        }
        if let Some(own) = p.sizes.iter().find(|s| s.size == size) {
            for (c, o) in costs.iter_mut().zip(&own.slices) {
                *c = o.or(*c);
            }
        }
        costs
    }

    /// Takes in how long some slices took together.
    pub fn learn(&mut self, pass: &str, size: Size, slices: Range<usize>, ms: f64) {
        let mut known = self.of(pass, size);
        let own = self.passes.get(pass).and_then(|p| {
            let s = p.sizes.iter().find(|s| s.size == size && !s.guess)?;
            s.slices[slices.clone()]
                .iter()
                .any(Option::is_some)
                .then_some(())
        });
        learn(&mut known[slices.clone()], ms, own.is_some());
        self.clock += 1;
        if !self.passes.contains_key(pass) {
            if self.passes.len() >= PASSES
                && let Some(old) = self.passes.iter().min_by_key(|(_, p)| p.used)
            {
                let old = old.0.clone();
                self.passes.remove(&old);
            }
            self.passes.insert(pass.into(), Pass::default());
        }
        let p = self.passes.get_mut(pass).expect("just put there");
        p.used = self.clock;
        let mut seen = match p.sizes.iter().position(|s| s.size == size) {
            Some(i) => p.sizes.remove(i),
            None => Seen {
                size,
                slices: vec![None; size.slices()],
                guess: false,
            },
        };
        seen.guess = false;
        seen.slices[slices.clone()].copy_from_slice(&known[slices]);
        p.sizes.push(seen);
        if p.sizes.len() > SIZES {
            p.sizes.remove(0);
        }
    }
}

/// Corrects the costs of some slices by the time they took together. `own`: they were measured before at this size.
fn learn(costs: &mut [Option<f64>], ms: f64, own: bool) {
    let each = ms / costs.len() as f64;
    let planned: f64 = costs.iter().map(|c| c.unwrap_or(each)).sum();
    let mut scale = ms / planned.max(1e-6);
    if own {
        // not all the way: one disturbance by the desktop should not turn the plan over
        scale = scale.clamp(0.05, 20.0).powf(0.7);
    }
    for c in costs {
        *c = Some(c.map_or(each, |c| (c * scale).max(1e-6)));
    }
}

/// How many slices from `at` on fit into `room` ms; their planned time; and whether that rests on experience.
pub(crate) fn plan(costs: &[Option<f64>], at: usize, room: f64, empty: bool) -> (usize, f64, bool) {
    let slices = costs.len();
    if slices == 1 {
        // cannot be cut. Unknown ones are builds and copies: short
        let ms = costs[0].unwrap_or(0.3);
        return if ms <= room || empty {
            (1, ms, true)
        } else {
            (0, 0.0, true)
        };
    }
    let known: Vec<f64> = costs.iter().flatten().copied().collect();
    if known.is_empty() {
        return if empty {
            (1, 0.0, false)
        } else {
            (0, 0.0, false)
        };
    }
    // parts not seen yet: as dear as the dearest seen, and never many more than have been seen
    let guess = known.iter().copied().fold(0.0, f64::max);
    let (mut n, mut ms, mut blind) = (0, 0.0, 0);
    while at + n < slices {
        let c = costs[at + n];
        blind += c.is_none() as usize;
        let c = c.unwrap_or(guess);
        if (ms + c > room || blind > 4 * known.len()) && !(empty && n == 0) {
            break;
        }
        ms += c;
        n += 1;
    }
    (n, ms, blind == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: Size = Size { groups: [64, 1, 1], whole: false };

    #[test]
    fn another_film_is_planned_with_doubt_and_measured_once() {
        let mut first = Costs::default();
        first.learn("trace", SIZE, 0..64, 64.0);
        let mut other = first.clone().for_another();
        let planned = |costs: &Costs| costs.of("trace", SIZE).iter().flatten().sum::<f64>();
        assert!((planned(&other) - 64.0 * DOUBT).abs() < 1e-6);
        // a guess handed on is no worse a guess
        assert!((planned(&other.clone().for_another()) - 64.0 * DOUBT).abs() < 1e-6);
        // forty times the work goes to the card in pieces below 2 s
        let (slices, _, sure) = plan(&other.of("trace", SIZE), 0, 200.0, true);
        assert!(sure && slices as f64 * 40.0 <= 2000.0, "{slices}");
        other.learn("trace", SIZE, 0..64, 10.0);
        assert!((planned(&other) - 10.0).abs() < 1e-6);
    }
}
