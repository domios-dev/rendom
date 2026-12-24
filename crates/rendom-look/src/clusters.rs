//! Puts lamps that lie side by side into clusters, so that a point asks a hundred clusters and not two thousand lamps.
use bytemuck::{Pod, Zeroable};
use rendom_core::math::Vec3;

/// `Cluster` in slang/look.slang. The brightness is filled in on the card.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct Cluster {
    pub middle: Vec3,
    pub reach: f32,
    pub bright: f32,
    pub first: u32,
    pub count: u32,
    pub unused: u32,
}

/// Sorts `lamps` and names the clusters in the new order. `ball` gives middle and radius of a lamp. The same lamps
/// in the same order always give the same clusters.
pub(crate) fn clusters<T>(lamps: &mut [T], ball: impl Fn(&T) -> (Vec3, f32)) -> Vec<Cluster> {
    // about as many lamps in a cluster as there are clusters, but at least the panes of a window
    let most = ((lamps.len() as f32).sqrt() * 0.5).ceil().max(8.0) as usize;
    let mut found = Vec::new();
    // parts still to be looked at, the first one last, so that clusters come in the order of the list
    let all = 0..lamps.len();
    let mut parts = vec![all];
    while let Some(part) = parts.pop() {
        let own = &mut lamps[part.clone()];
        if own.is_empty() {
            continue;
        }
        let (mut low, mut high) = ([f32::MAX; 3], [f32::MIN; 3]);
        for lamp in own.iter() {
            let (place, _) = ball(lamp);
            for i in 0..3 {
                low[i] = low[i].min(place[i]);
                high[i] = high[i].max(place[i]);
            }
        }
        if own.len() > most {
            let axis = (0..3)
                .max_by(|&a, &b| (high[a] - low[a]).total_cmp(&(high[b] - low[b])))
                .unwrap_or(0);
            own.sort_by(|a, b| ball(a).0[axis].total_cmp(&ball(b).0[axis]));
            let half = part.start + part.len() / 2;
            parts.push(half..part.end);
            parts.push(part.start..half);
            continue;
        }
        let middle = [0, 1, 2].map(|i| 0.5 * (low[i] + high[i]));
        let reach = own
            .iter()
            .map(|lamp| {
                let (place, radius) = ball(lamp);
                let d = [0, 1, 2].map(|i| place[i] - middle[i]);
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() + radius
            })
            .fold(0.0, f32::max);
        found.push(Cluster {
            middle,
            // a little more, against rounding on the card
            reach: reach * 1.0001 + 1e-4,
            bright: 0.0,
            first: part.start as u32,
            count: part.len() as u32,
            unused: 0,
        });
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_lamp_lies_in_one_cluster_and_in_its_ball() {
        for count in [0, 1, 7, 8, 9, 2011] {
            // three walls of windows, and many lamps in one place
            let mut lamps: Vec<(Vec3, f32)> = (0..count)
                .map(|i| {
                    let (a, b) = ((i % 37) as f32, (i / 37) as f32);
                    match i % 4 {
                        0 => ([a, 0.0, b], 0.2),
                        1 => ([0.0, a, b], 0.3),
                        2 => ([a, b, 50.0], 0.1),
                        _ => ([5.0; 3], 0.0),
                    }
                })
                .collect();
            let found = clusters(&mut lamps, |l| *l);
            let mut next = 0;
            for c in &found {
                assert_eq!(c.first, next);
                assert!(c.count > 0);
                next += c.count;
                for (place, radius) in &lamps[c.first as usize..next as usize] {
                    let d: f32 = (0..3).map(|i| (place[i] - c.middle[i]).powi(2)).sum();
                    assert!(d.sqrt() + radius <= c.reach);
                }
            }
            assert_eq!(next as usize, count);
            assert!(found.len() <= 200, "{} clusters", found.len());
        }
    }
}
