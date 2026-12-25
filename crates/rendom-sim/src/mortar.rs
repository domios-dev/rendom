//! Mortar: neighbours that touch hold together until a pull or a shear is beyond their strength.
//!
//! Stones that hold together are one rigid body, a lump, so a wall stands and leans as stiff as a wall. What the
//! bonds inside it carry is calculated from the hits outside: the lump is taken as a net of stones and slightly
//! soft bonds ([`strain`]), and where a bond carries too much it breaks. A lump whose bonds no longer reach from one
//! end to the other becomes two.

use crate::plan::Plan;
use crate::solver::pose;
use rapier3d::math::Matrix;
use rapier3d::parry::bounding_volume::BoundingVolume;
use rapier3d::parry::query::{ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher};
use rapier3d::parry::shape::SharedShape;
use rapier3d::prelude::{Pose, Vector};
use rapier3d::rayon::prelude::*;
use rendom_core::random;
use serde::{Deserialize, Serialize};

/// What a bond inside a lump holds at `mortar` 0.5, in newton for each square metre. Harder mortar holds a little more,
/// and above all it breaks into larger lumps ([`grains`]).
const STRENGTH: f32 = 1_000_000.0;
/// Shear against pull.
const SHEAR: f32 = 1.5;
/// Friction where a bond is pressed: what is pressed is harder to shear.
const PRESSED: f32 = 0.6;
/// Lying joints between two courses against standing ones within a course.
const COURSE: f32 = 0.5;
/// Bonds from one grain to the next, small ones and large ones: there it breaks first, so it breaks into lumps.
const GRAINS: [f32; 2] = [0.15, 0.4];
/// Stones farther apart than this share of their thickness have no mortar between them.
const GAP: f32 = 0.25;
/// Pieces whose speeds differ by more, in metres a second, are on different ways already.
const TOGETHER: f32 = 0.05;
/// A bond breaks in the same round as the worst one if it is overloaded at least this share as much.
pub(crate) const WITH_THE_WORST: f32 = 0.4;

/// How much stronger this mortar is than one of 0.5.
pub(crate) fn harder(mortar: f32) -> f32 {
    (2.0 * mortar).powf(0.7)
}

/// Two stones that hold together.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Bond {
    /// Their rows.
    pub stones: [u32; 2],
    /// The middle of the joint and its normal, from the first to the second, in the space of the first stone.
    pub spot: Vector,
    pub normal: Vector,
    /// Square metres.
    pub area: f32,
    /// Newton for each square metre.
    pub pull: f32,
}

/// A stone as the net sees it, in the space of the world.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mass {
    pub middle: Vector,
    pub mass: f32,
    pub inertia: f32,
}

/// Force and torque on a stone, or how far it gives way and turns.
pub(crate) type Pair = [Vector; 2];

/// A bond in the space of the world.
pub(crate) struct Joint {
    /// Places in the list of stones of the lump.
    pub ends: [usize; 2],
    pub spot: Vector,
    pub normal: Vector,
    pub area: f32,
    pub pull: f32,
}

/// The number of the grain a place lies in: that of the nearest of points strewn one to a cell.
fn grain(place: Vector, cell: f32, seed: u32) -> u32 {
    let own = (place / cell).floor();
    let mut best = (f32::INFINITY, 0);
    for n in 0..27 {
        let at = own + Vector::new((n % 3) as f32 - 1.0, (n / 3 % 3) as f32 - 1.0, (n / 9) as f32 - 1.0);
        let number = at.to_array().iter().fold(seed, |all, x| random::of_element(all ^ (*x as i32 as u32), 50));
        let dice = |k| random::unit(random::of_element(number, k));
        let point = (at + Vector::new(dice(51), dice(52), dice(53))) * cell;
        let far = (point - place).length_squared();
        if far < best.0 {
            best = (far, number);
        }
    }
    best.1
}

/// The size of the polygon these points of a plane span, and their middle.
fn face(points: &[Vector], normal: Vector) -> (f32, Vector) {
    let middle = points.iter().sum::<Vector>() / points.len() as f32;
    let across = normal.any_orthonormal_vector();
    let up = normal.cross(across);
    let mut around: Vec<(f32, Vector)> = points
        .iter()
        .map(|p| {
            let way = *p - middle;
            (way.dot(up).atan2(way.dot(across)), way)
        })
        .collect();
    around.sort_by(|a, b| a.0.total_cmp(&b.0));
    let next = around.iter().cycle().skip(1);
    let area: f32 = around.iter().zip(next).map(|(a, b)| 0.5 * a.1.cross(b.1).dot(normal)).sum();
    (area, middle)
}

/// The small and the large grain of each piece. The harder the mortar, the larger what stays together.
pub(crate) fn grains(plan: &Plan) -> Vec<[u32; 2]> {
    let [low, high] = plan.bounds();
    let wide = (high[0] - low[0]).max(high[1] - low[1]).max(plan.stone());
    // about the long side of a stone
    let edge = 2.0 * plan.stone();
    let small = (1.0 + 6.0 * plan.fall.mortar * plan.fall.mortar) * edge;
    let cells = [small, (0.4 * wide).max(2.0 * small)];
    let of = |start: &crate::plan::Start| {
        let place = Vector::from(start.place) - Vector::from(low);
        [0, 1].map(|k| grain(place, cells[k], plan.seed as u32 ^ k as u32))
    };
    plan.starts.iter().map(of).collect()
}

/// All bonds between the pieces of a plan when they come loose. `shapes` are their bodies with the pose in the world.
pub(crate) fn bonds(plan: &Plan, shapes: &[Option<(SharedShape, Pose)>], grains: &[[u32; 2]]) -> Vec<Bond> {
    let mortar = plan.fall.mortar;
    if mortar <= 0.0 {
        return Vec::new();
    }
    let [low, high] = plan.bounds();
    let long = (0..3).max_by(|a, b| (high[*a] - low[*a]).total_cmp(&(high[*b] - low[*b]))).unwrap_or(2);
    let thin = |row: usize| plan.starts[row].size.iter().copied().fold(f32::INFINITY, f32::min);
    let boxes: Vec<_> = shapes
        .iter()
        .enumerate()
        .filter_map(|(row, shape)| {
            let (shape, pose) = shape.as_ref()?;
            Some((row, shape.compute_aabb(pose).loosened(0.5 * GAP * thin(row))))
        })
        .collect();
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|a, b| boxes[*a].1.mins[long].total_cmp(&boxes[*b].1.mins[long]).then(a.cmp(b)));
    let mut found: Vec<Bond> = Vec::new();
    for (n, a) in order.iter().enumerate() {
        let (one, around) = &boxes[*a];
        for b in order[n + 1..].iter().take_while(|b| boxes[**b].1.mins[long] <= around.maxs[long]) {
            if !boxes[*b].1.intersects(around) {
                continue;
            }
            let (one, two) = ((*one).min(boxes[*b].0), (*one).max(boxes[*b].0));
            let near = GAP * thin(one).min(thin(two));
            let (Some((a, at)), Some((b, there))) = (&shapes[one], &shapes[two]) else { continue };
            let mut manifolds: Vec<ContactManifold<(), ()>> = Vec::new();
            let met = DefaultQueryDispatcher.contact_manifolds(&at.inv_mul(there), &**a, &**b, near, &mut manifolds, &mut None);
            let Some(manifold) = met.ok().and_then(|()| manifolds.into_iter().max_by_key(|m| m.points.len())) else {
                continue;
            };
            let points: Vec<Vector> = manifold.points.iter().filter(|p| p.dist <= near).map(|p| p.local_p1).collect();
            if points.len() < 3 {
                continue;
            }
            let (area, middle) = face(&points, manifold.local_n1);
            // two that touch along an edge only hold nothing
            if area < 0.02 * thin(one).powi(2) {
                continue;
            }
            let (spot, normal) = (at * middle, at.rotation * manifold.local_n1);
            let speed = |row: usize, middle: Vector| {
                let start = &plan.starts[row];
                Vector::from(start.speed) + Vector::from(start.spin).cross(spot - middle)
            };
            if (speed(one, at.translation) - speed(two, there.translation)).length() > TOGETHER {
                continue;
            }
            let ids = plan.ids[one] ^ plan.ids[two].rotate_left(16);
            let own = 0.6 + 0.8 * random::unit(random::of_element(ids ^ plan.seed as u32, 54));
            let course = if normal.z.abs() > 0.7 { COURSE } else { 1.0 };
            let weak = |k: usize| if grains[one][k] == grains[two][k] { 1.0 } else { GRAINS[k] };
            let pull = STRENGTH * harder(mortar) * own * course * weak(0).min(weak(1));
            let own = pose(plan.starts[one].place, plan.starts[one].turn);
            found.push(Bond {
                stones: [one as u32, two as u32],
                spot: own.inverse_transform_point(spot),
                normal: own.inverse_transform_vector(normal),
                area,
                pull,
            });
        }
    }
    found.sort_by_key(|bond| bond.stones);
    found
}

/// Something a stone of a lump rests on.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Prop {
    /// The place of the stone in the list of its lump.
    pub stone: usize,
    pub spot: Vector,
    /// Out of what it rests on.
    pub normal: Vector,
    /// How stiff it is, as the area of a bond.
    pub area: f32,
}

/// How far a stone is pressed into its prop. Below 0 it is lifted, and the prop holds nothing.
pub(crate) fn pressed(prop: &Prop, masses: &[Mass], ways: &[Pair]) -> f32 {
    let way = ways[prop.stone];
    -(way[0] + way[1].cross(prop.spot - masses[prop.stone].middle)).dot(prop.normal)
}

/// Takes the motion of the lump as a whole out of the loads. What is left bends and tears it.
pub(crate) fn balance(masses: &[Mass], loads: &mut [Pair], spin: Vector) {
    let all: f32 = masses.iter().map(|m| m.mass).sum();
    let middle = masses.iter().map(|m| m.middle * m.mass).sum::<Vector>() / all;
    for (mass, load) in masses.iter().zip(loads.iter_mut()) {
        load[0] -= spin.cross(spin.cross(mass.middle - middle)) * mass.mass;
    }
    let force: Vector = loads.iter().map(|load| load[0]).sum();
    let torque: Vector = masses.iter().zip(&*loads).map(|(m, load)| load[1] + (m.middle - middle).cross(load[0])).sum();
    for (load, own) in loads.iter_mut().zip(as_one(masses, middle, force, torque)) {
        *load = [load[0] - own[0], load[1] - own[1]];
    }
}

/// The loads that move all of these stones as one body, and bend nothing between them, when `force` and `torque` act on
/// it at `middle`, the middle of its mass.
pub(crate) fn as_one(masses: &[Mass], middle: Vector, force: Vector, torque: Vector) -> Vec<Pair> {
    let all: f32 = masses.iter().map(|m| m.mass).sum();
    let of = |m: &Mass| {
        let r = m.middle - middle;
        Matrix::from_diagonal(Vector::splat(m.inertia + m.mass * r.length_squared()))
            - Matrix::from_cols(r * r.x, r * r.y, r * r.z) * m.mass
    };
    let inertia = masses.iter().map(of).fold(Matrix::ZERO, |sum, own| sum + own);
    let (speeds, turns) = (force / all, inertia.inverse() * torque);
    let own = |m: &Mass| [(speeds + turns.cross(m.middle - middle)) * m.mass, turns * m.inertia];
    masses.iter().map(own).collect()
}

/// What a bond gives: how its two sides move and turn against each other.
fn given(joint: &Joint, masses: &[Mass], ways: &[Pair]) -> Pair {
    let [a, b] = joint.ends;
    let side = |n: usize| ways[n][0] + ways[n][1].cross(joint.spot - masses[n].middle);
    [side(a) - side(b), ways[a][1] - ways[b][1]]
}

fn dot(a: &[Pair], b: &[Pair]) -> f32 {
    a.iter().zip(b).map(|(a, b)| f64::from(a[0].dot(b[0]) + a[1].dot(b[1]))).sum::<f64>() as f32
}

/// How far each stone gives way under loads that are balanced, or held by props, when every bond is a little soft: the net at rest, by
/// conjugate gradients. `ways` is a first guess and becomes the answer. After `rounds` rounds a push has come
/// that many stones far; what lies beyond feels it in the next step.
pub(crate) fn strain(masses: &[Mass], joints: &[Joint], loads: &[Pair], props: &[Prop], ways: &mut Vec<Pair>, rounds: usize) {
    const REST: Pair = [Vector::ZERO; 2];
    let mut soft = vec![[1e-9_f32; 2]; masses.len()];
    for joint in joints {
        for n in joint.ends {
            soft[n][0] += joint.area;
            let arm = (joint.spot - masses[n].middle).length_squared();
            soft[n][1] += joint.area * (0.67 * arm + joint.area / 12.0);
        }
    }
    // Each stone sums what its own bonds give. So a bond is calculated twice, but no two threads write to one place, and
    // the sums do not depend on how many there are.
    let mut own: Vec<Vec<(usize, Vector, Vector, f32)>> = vec![Vec::new(); masses.len()];
    for joint in joints {
        let [a, b] = joint.ends;
        let arm = |n: usize| joint.spot - masses[n].middle;
        own[a].push((b, arm(a), arm(b), joint.area));
        own[b].push((a, arm(b), arm(a), joint.area));
    }
    let mut under: Vec<Vec<&Prop>> = vec![Vec::new(); masses.len()];
    for prop in props {
        let arm = (prop.spot - masses[prop.stone].middle).length_squared();
        soft[prop.stone][0] += prop.area;
        soft[prop.stone][1] += 0.67 * arm * prop.area;
        under[prop.stone].push(prop);
    }
    let press = |ways: &[Pair], out: &mut Vec<Pair>| {
        out.resize(masses.len(), REST);
        let one = |(n, out): (usize, &mut Pair)| {
            let me = ways[n];
            *out = REST;
            for (other, arm, its, area) in &own[n] {
                let force = (me[0] + me[1].cross(*arm) - ways[*other][0] - ways[*other][1].cross(*its)) * *area;
                out[0] += force;
                out[1] += arm.cross(force) + (me[1] - ways[*other][1]) * (area * area / 12.0);
            }
            for Prop { spot, normal, area, .. } in &under[n] {
                let arm = *spot - masses[n].middle;
                let way = me[0] + me[1].cross(arm);
                // along what it lies on it holds by friction, more softly
                let force = (*normal * way.dot(*normal) * 0.7 + way * 0.3) * *area;
                out[0] += force;
                out[1] += arm.cross(force);
            }
        };
        out.par_iter_mut().enumerate().with_min_len(512).for_each(one);
    };
    let enough = 1e-4 * dot(loads, loads);
    let mut out = Vec::new();
    let mut left = loads.to_vec();
    if ways.len() == masses.len() {
        press(ways, &mut out);
        for (left, out) in left.iter_mut().zip(&out) {
            *left = [left[0] - out[0], left[1] - out[1]];
        }
    }
    if ways.len() != masses.len() || dot(&left, &left) > dot(loads, loads) {
        // a guess that is worse than none
        *ways = vec![REST; masses.len()];
        left = loads.to_vec();
    }
    let eased = |left: &[Pair]| -> Vec<Pair> {
        left.iter().zip(&soft).map(|(l, soft)| [l[0] / soft[0], l[1] / soft[1]]).collect()
    };
    let mut z = eased(&left);
    let mut along = z.clone();
    let mut worth = dot(&left, &z);
    for _ in 0..rounds {
        if dot(&left, &left) <= enough {
            break;
        }
        press(&along, &mut out);
        let bent = dot(&along, &out);
        if bent <= 0.0 || !bent.is_finite() {
            break;
        }
        let step = worth / bent;
        for (n, way) in ways.iter_mut().enumerate() {
            *way = [way[0] + along[n][0] * step, way[1] + along[n][1] * step];
            left[n] = [left[n][0] - out[n][0] * step, left[n][1] - out[n][1] * step];
        }
        z = eased(&left);
        let now = dot(&left, &z);
        let keep = now / worth;
        worth = now;
        for (along, z) in along.iter_mut().zip(&z) {
            *along = [z[0] + along[0] * keep, z[1] + along[1] * keep];
        }
    }
}

/// How much of its strength a bond needs: above 1 it breaks.
fn need(joint: &Joint, masses: &[Mass], ways: &[Pair]) -> f32 {
    let [way, turn] = given(joint, masses, ways);
    let half = 0.5 * joint.area.sqrt();
    let open = -way.dot(joint.normal);
    let twist = turn.dot(joint.normal);
    let bend = (turn - joint.normal * twist).length() * half;
    let shear = (way + joint.normal * open).length() + twist.abs() * half;
    ((open + bend) / joint.pull).max(shear / (SHEAR * joint.pull + PRESSED * (-open).max(0.0)))
}

/// Which bonds break now. Not all that are overloaded: where one breaks the others are relieved.
pub(crate) fn broken(masses: &[Mass], joints: &[Joint], ways: &[Pair], share: f32) -> Vec<bool> {
    let needs: Vec<f32> = joints.iter().map(|joint| need(joint, masses, ways)).collect();
    let limit = (share * needs.iter().copied().fold(0.0, f32::max)).max(1.0);
    needs.iter().map(|need| *need > limit).collect()
}

/// Which stones still hold together: a number for each of `count` stones, counted from 0 in the order of the stones.
pub(crate) fn parts(count: usize, ends: impl Iterator<Item = [usize; 2]>) -> (Vec<usize>, usize) {
    let mut root: Vec<usize> = (0..count).collect();
    fn find(root: &mut [usize], mut n: usize) -> usize {
        while root[n] != n {
            root[n] = root[root[n]];
            n = root[n];
        }
        n
    }
    for [a, b] in ends {
        let (a, b) = (find(&mut root, a), find(&mut root, b));
        root[a.max(b)] = a.min(b);
    }
    let mut names = vec![usize::MAX; count];
    let mut next = 0;
    let of = (0..count)
        .map(|n| {
            let root = find(&mut root, n);
            if names[root] == usize::MAX {
                names[root] = next;
                next += 1;
            }
            names[root]
        })
        .collect();
    (of, next)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A beam of ten stones, held at one end by a load and pulled down at the other.
    fn beam() -> (Vec<Mass>, Vec<Joint>) {
        let masses = (0..10).map(|n| Mass { middle: Vector::X * n as f32, mass: 1.0, inertia: 0.17 }).collect();
        let joints = (0..9).map(|n| Joint {
            ends: [n, n + 1],
            spot: Vector::X * (n as f32 + 0.5),
            normal: Vector::X,
            area: 1.0,
            pull: 30.0,
        });
        (masses, joints.collect())
    }

    #[test]
    fn a_beam_that_is_pushed_in_its_middle_breaks_there() {
        let (masses, joints) = beam();
        let mut loads = vec![[Vector::ZERO; 2]; 10];
        for n in [4, 5] {
            loads[n][0] = Vector::Z * 20.0;
        }
        balance(&masses, &mut loads, Vector::ZERO);
        let total: Vector = loads.iter().map(|load| load[0]).sum();
        assert!(total.length() < 1e-4);
        let mut ways = Vec::new();
        strain(&masses, &joints, &loads, &[], &mut ways, 200);
        // by hand: 4 N on each stone, so the middle joint carries 4 * (0.5 + 1.5 + 2.5 + 3.5 + 4.5) - 20 * 0.5 = 40 Nm
        let [_, turn] = given(&joints[4], &masses, &ways);
        assert!((turn.length() / 12.0 - 40.0).abs() < 0.5, "{}", turn.length() / 12.0);
        let gone = broken(&masses, &joints, &ways, WITH_THE_WORST);
        assert!(gone[4] && !gone[0] && !gone[8], "{gone:?}");
        let ends = joints.iter().zip(&gone).filter(|(_, gone)| !**gone).map(|(joint, _)| joint.ends);
        assert!(parts(10, ends).1 >= 2);
        // on two props under its ends it carries its own weight: 10 N each, half of it on each prop
        let ends = [0, 9].map(|stone| Prop {
            stone,
            spot: masses[stone].middle - Vector::Z * 0.5,
            normal: Vector::Z,
            area: 1.0,
        });
        let weight = vec![[Vector::Z * -10.0, Vector::ZERO]; 10];
        let mut ways = Vec::new();
        strain(&masses, &joints, &weight, &ends, &mut ways, 400);
        for prop in &ends {
            assert!((pressed(prop, &masses, &ways) - 50.0).abs() < 1.0, "{}", pressed(prop, &masses, &ways));
        }
        // under its own spin alone in one piece, and nothing for a push that all feel
        let mut same = vec![[Vector::Z * 50.0, Vector::ZERO]; 10];
        balance(&masses, &mut same, Vector::ZERO);
        assert!(same.iter().all(|load| load[0].length() < 1e-3 && load[1].length() < 1e-3));
    }
}
