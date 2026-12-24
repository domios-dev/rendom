//! The slow, obvious answer to a ray, in 64 bit floats: every place where a ray passes a side
//! or a ball is tried, and the first one where "in the stone" changes is the hit.
#![allow(dead_code)]
use rendom_core::{PieceNow, PieceRest, Ray};
use rendom_geometry::Cut;

pub type V = [f64; 3];

pub fn wide(v: [f32; 3]) -> V {
    v.map(f64::from)
}
pub fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn scale(a: V, s: f64) -> V {
    a.map(|x| x * s)
}
pub fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub fn length(a: V) -> f64 {
    dot(a, a).sqrt()
}
/// By the rows of the turning matrix, not by the short formula the engine uses.
pub fn rotate(turn: [f32; 4], v: V) -> V {
    let [x, y, z, w] = turn.map(f64::from);
    let n = (x * x + y * y + z * z + w * w).sqrt();
    let [x, y, z, w] = [x / n, y / n, z / n, w / n];
    [
        dot(
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            v,
        ),
        dot(
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            v,
        ),
        dot(
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
            v,
        ),
    ]
}
pub fn rotate_back(turn: [f32; 4], v: V) -> V {
    rotate([-turn[0], -turn[1], -turn[2], turn[3]], v)
}

#[derive(Debug, Clone, Copy)]
pub struct Met {
    pub t: f64,
    pub normal: V,
    pub object: u32,
    pub piece: u32,
}

/// One solid thing in its own space.
pub struct Solid {
    rest: PieceRest,
    now: PieceNow,
    middle: V,
    sides: Vec<(V, f64)>,
    scoops: Vec<(V, f64)>,
}

impl Solid {
    pub fn new(rest: PieceRest, now: PieceNow, cut: Cut) -> Self {
        let (sides, scoops) = cut.shape(&rest, now.size);
        // the sides are given with 32 bit normals; make them length 1 again
        let side = |s: &rendom_geometry::Side| {
            let n = wide(s.normal);
            (scale(n, 1.0 / length(n)), f64::from(s.reach))
        };
        Self {
            sides: sides.iter().map(side).collect(),
            scoops: scoops
                .iter()
                .map(|s| (wide(s.middle), f64::from(s.radius)))
                .collect(),
            middle: std::array::from_fn(|i| {
                f64::from(rest.anchor_place[i])
                    * (1.0 - f64::from(now.size[i]) / f64::from(rest.full_size[i]))
            }),
            rest,
            now,
        }
    }

    fn holds(&self, p: V) -> bool {
        self.sides.iter().all(|(n, reach)| dot(*n, p) <= *reach)
            && self.scoops.iter().all(|(c, r)| length(sub(p, *c)) >= *r)
    }

    fn meet(&self, from: V, way: V) -> Option<(f64, V)> {
        let mut places: Vec<(f64, V)> = Vec::new();
        for (n, reach) in &self.sides {
            places.push(((reach - dot(*n, from)) / dot(*n, way), *n));
        }
        for (c, r) in &self.scoops {
            for t in ball(*c, *r, from, way).into_iter().flatten() {
                let p = add(from, scale(way, t));
                places.push((t, scale(sub(*c, p), 1.0 / r)));
            }
        }
        places.retain(|(t, _)| t.is_finite() && *t > 0.0);
        places.sort_by(|a, b| a.0.total_cmp(&b.0));
        let at = |t: f64| self.holds(add(from, scale(way, t)));
        places
            .into_iter()
            .find(|(t, _)| at(t - 1e-8) != at(t + 1e-8))
    }
}

/// Both places where a ray passes a ball, in order.
pub fn ball(middle: V, radius: f64, from: V, way: V) -> Option<[f64; 2]> {
    let to = sub(from, middle);
    let (a, b, c) = (dot(way, way), dot(to, way), dot(to, to) - radius * radius);
    let root = b * b - a * c;
    (root > 0.0).then(|| [(-b - root.sqrt()) / a, (-b + root.sqrt()) / a])
}

pub struct Plain {
    pub pieces: Vec<Solid>,
    /// Object, middle, radius.
    pub balls: Vec<(u32, V, f64)>,
    /// Object, height and half size of a level plane around the middle of the world.
    pub plane: Option<(u32, f64, f64)>,
}

impl Plain {
    pub fn meet(&self, ray: &Ray) -> Option<Met> {
        self.meet_from(wide(ray.from), wide(ray.way), f64::from(ray.farthest))
    }

    pub fn meet_from(&self, from: V, way: V, farthest: f64) -> Option<Met> {
        let mut all = Vec::new();
        for solid in &self.pieces {
            let (rest, now, middle) = (&solid.rest, &solid.now, solid.middle);
            if now.size.iter().any(|x| *x <= 0.0) {
                continue;
            }
            let own = sub(rotate_back(now.turn, sub(from, wide(now.place))), middle);
            if let Some((t, normal)) = solid.meet(own, rotate_back(now.turn, way)) {
                all.push(Met {
                    t,
                    normal: rotate(now.turn, normal),
                    object: rest.object,
                    piece: rest.id,
                });
            }
        }
        for (object, middle, radius) in &self.balls {
            let ts = ball(*middle, *radius, from, way).into_iter().flatten();
            // of balls that go into each other only the outside counts, as in the field
            for t in ts.filter(|t| *t > 0.0) {
                let p = add(from, scale(way, t));
                let within = |(_, c, r): &&(u32, V, f64)| length(sub(p, *c)) < r - 1e-9;
                if self.balls.iter().find(within).is_none() {
                    let normal = scale(sub(p, *middle), 1.0 / radius);
                    all.push(Met {
                        t,
                        normal,
                        object: *object,
                        piece: u32::MAX,
                    });
                    break;
                }
            }
        }
        if let Some((object, height, half)) = self.plane {
            let t = (height - from[2]) / way[2];
            let p = add(from, scale(way, t));
            if t > 0.0 && p[0].abs() <= half && p[1].abs() <= half {
                all.push(Met {
                    t,
                    normal: [0.0, 0.0, 1.0],
                    object,
                    piece: u32::MAX,
                });
            }
        }
        all.retain(|m| m.t < farthest);
        all.into_iter().min_by(|a, b| a.t.total_cmp(&b.t))
    }
}
