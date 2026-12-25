//! A small convex body: what a piece can be instead of a box.

use crate::error::{Error, Failure};
use crate::math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The most faces of one shape, before its bevels. On the card each edge and each corner may add one plane, so a body
/// of 32 faces has at most 32 + 90 + 60 = 182; a box has 6 + 12 + 8 = 26.
pub const MOST_FACES: usize = 32;

/// A convex body, given by the faces that bound it. The box around it is the box of the piece that names it: the
/// piece's `full_size` stretches the body onto that box. A maker that gives [`Shape::size`] as `full_size` stretches
/// nothing.
///
/// Slanted faces turn with the stretch. Bevels and chips are laid on after it and stay in metres.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shape {
    /// What errors and answers call it: `wedge_left`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    /// For each face its outward direction and its distance from the zero of the shape: a place `p` lies inside when
    /// `x * p.x + y * p.y + z * p.z <= d` for all of them. The direction need not have length 1.
    pub faces: Vec<[f32; 4]>,
    /// Width of the bevels in metres. Without it that of the stone of the look; a look without stone has sharp edges.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bevel: Option<f32>,
    /// Depth of the chips in metres. Without it that of the stone of the look.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chip_depth: Option<f32>,
    /// How many of the edges are chipped, 0 to 1. Without it that of the stone of the look.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chip_share: Option<f32>,
    /// Numbers of the faces, from 0, along which a body was cut from a larger one. Such a face stays flat, without
    /// relief, bevel or chip, so that parts which lie together at rest show no seam.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cut: Vec<u32>,
    /// This body is a part of a larger one. Its outer faces then carry what the whole carries there, bevels, chips and
    /// relief, so that a body and its parts look the same until they move. Bevel and chips of its own are not read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub of: Option<Whole>,
}

/// The body a part was cut from. A part has the axes of the whole, its seed, its stone and its pattern.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Whole {
    /// Its number in the list of the object, counted from 1; 0: the plain box. It may be no part itself.
    pub shape: u32,
    /// From the middle of the whole to the middle of the box around the part, in metres.
    pub place: Vec3,
    /// Full size of the whole.
    pub size: Vec3,
}

/// A place where the seed may take something off: an edge between two faces, or a corner of three.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cut {
    /// Numbers of the faces that meet here.
    pub faces: [u32; 3],
    /// Two for an edge, three for a corner.
    pub count: u32,
    /// The middle of the edge, or the corner.
    pub at: Vec3,
    /// From there to one end of the edge. Zero for a corner.
    pub along: Vec3,
}

/// A shape that has been checked, with all that follows from its faces.
#[derive(Debug, Clone, PartialEq)]
pub struct Body {
    /// Direction of length 1 and distance of each face. Faces that bound nothing are gone.
    pub faces: Vec<[f32; 4]>,
    /// The corners.
    pub corners: Vec<Vec3>,
    /// Edges first, then corners.
    pub cuts: Vec<Cut>,
    /// One bit for each of the faces that [`Shape::cut`] names.
    pub cut_faces: u32,
    /// The two ends of the box around it.
    pub bounds: [Vec3; 2],
    /// In cubic metres.
    pub volume: f32,
}

type V = [f64; 3];

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn length(a: V) -> f64 {
    dot(a, a).sqrt()
}
/// The area of a face, from its corners in any order.
fn area(normal: V, corners: &[V]) -> f64 {
    let middle: V =
        std::array::from_fn(|i| corners.iter().map(|p| p[i]).sum::<f64>() / corners.len() as f64);
    let from: Vec<V> = corners.iter().map(|p| sub(*p, middle)).collect();
    let right = from[0];
    let up = cross(normal, right);
    let mut around: Vec<(f64, V)> = from
        .iter()
        .map(|p| (dot(*p, up).atan2(dot(*p, right)), *p))
        .collect();
    around.sort_by(|a, b| a.0.total_cmp(&b.0));
    let next = around.iter().cycle().skip(1);
    let twice: f64 = around
        .iter()
        .zip(next)
        .map(|(p, q)| dot(cross(p.1, q.1), normal))
        .sum();
    0.5 * twice
}
fn narrow(a: V) -> Vec3 {
    a.map(|x| x as f32)
}

fn refused<T>(code: &str, message: String, next: &str) -> Result<T, Error> {
    Err(Error::new(Failure::Refused, code, message, next))
}

const CLOSE_IT: &str = "add the faces that are missing, so that the body is closed on all sides";

/// The box that holds all places, and its longest side.
fn around(places: &[V]) -> ([V; 2], f64) {
    let mut bounds = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
    for p in places {
        for i in 0..3 {
            bounds[0][i] = bounds[0][i].min(p[i]);
            bounds[1][i] = bounds[1][i].max(p[i]);
        }
    }
    let sides = sub(bounds[1], bounds[0]);
    (bounds, sides.into_iter().fold(0.0, f64::max))
}

impl Shape {
    /// A shape from its faces alone, not yet checked.
    pub fn from_faces(faces: impl Into<Vec<[f32; 4]>>) -> Self {
        Self {
            faces: faces.into(),
            ..Self::default()
        }
    }

    /// The same shape with edges of its own: width of the bevel and depth of the chips in metres, and the share of the
    /// edges that are chipped.
    pub fn with_edges(self, bevel: f32, chip_depth: f32, chip_share: f32) -> Self {
        Self {
            bevel: Some(bevel),
            chip_depth: Some(chip_depth),
            chip_share: Some(chip_share),
            ..self
        }
    }

    /// A shape from a closed skin of triangles, counterclockwise seen from outside. Here, and only here, a body that
    /// is not convex can be told: faces alone always bound a convex one.
    pub fn from_triangles(corners: &[Vec3], triangles: &[[u32; 3]]) -> Result<Self, Error> {
        if corners.iter().flatten().any(|x| !x.is_finite()) {
            return not_a_number();
        }
        if let Some(n) = triangles
            .iter()
            .flatten()
            .find(|n| **n as usize >= corners.len())
        {
            return refused(
                "shape.no_corner",
                format!("a triangle names corner {n}, there are {}", corners.len()),
                "count the corners from 0",
            );
        }
        let at = |n: u32| corners[n as usize].map(f64::from);
        let used: Vec<V> = triangles.iter().flatten().map(|n| at(*n)).collect();
        let (_, size) = around(&used);
        // corners that lie at one place are one corner
        let mut names: Vec<V> = Vec::new();
        let mut name = |p: V| {
            let old = names.iter().position(|q| length(sub(p, *q)) <= 1e-6 * size);
            old.unwrap_or_else(|| {
                names.push(p);
                names.len() - 1
            })
        };
        let mut edges: BTreeMap<(usize, usize), i32> = BTreeMap::new();
        let mut twice = false;
        let mut faces: Vec<[f64; 4]> = Vec::new();
        for t in triangles {
            let p = t.map(at);
            let n = p.map(&mut name);
            if n[0] == n[1] || n[1] == n[2] || n[2] == n[0] {
                continue;
            }
            for i in 0..3 {
                let (a, b) = (n[i], n[(i + 1) % 3]);
                let sum = edges.entry((a.min(b), a.max(b))).or_default();
                let way = if a < b { 1 } else { -1 };
                twice |= *sum == way;
                *sum += way;
            }
            let normal = cross(sub(p[1], p[0]), sub(p[2], p[0]));
            let long = length(normal);
            if long <= 1e-12 * size * size {
                continue;
            }
            let normal = normal.map(|x| x / long);
            let d = dot(normal, p[0]);
            let same = |f: &[f64; 4]| {
                dot([f[0], f[1], f[2]], normal) > 1.0 - 1e-9 && (f[3] - d).abs() <= 2e-6 * size
            };
            if !faces.iter().any(same) {
                faces.push([normal[0], normal[1], normal[2], d]);
            }
        }
        let open = edges.values().filter(|sum| **sum != 0).count();
        if triangles.is_empty() || open > 0 || twice {
            return refused(
                "shape.open",
                format!(
                    "the skin of triangles is not closed: {open} edges belong to one triangle only, or two beside each other turn different ways"
                ),
                "close the holes, and write the corners of each triangle counterclockwise seen from outside",
            );
        }
        let volume: f64 = triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(at).map(|p| sub(p, used[0]));
                dot(a, cross(b, c)) / 6.0
            })
            .sum();
        if volume.abs() <= LEAST_VOLUME * size.powi(3) {
            return no_volume();
        }
        if volume < 0.0 {
            return refused(
                "shape.inside_out",
                "the triangles look inward".into(),
                "write the corners of each triangle counterclockwise seen from outside",
            );
        }
        for (i, f) in faces.iter().enumerate() {
            let out = |p: &V| dot([f[0], f[1], f[2]], *p) - f[3];
            if let Some(p) = names.iter().find(|p| out(p) > 1e-5 * size) {
                return refused(
                    "shape.not_convex",
                    format!(
                        "the corner {:?} stands {} m out of face {i}, {:?}",
                        narrow(*p),
                        out(p) as f32,
                        [f[0], f[1], f[2]].map(|x| x as f32)
                    ),
                    "cut the body into convex ones, each a piece of its own, or take its convex hull",
                );
            }
        }
        let shape = Self::from_faces(
            faces
                .iter()
                .map(|f| f.map(|x| x as f32))
                .collect::<Vec<_>>(),
        );
        shape.body()?;
        Ok(shape)
    }

    /// Full width, depth and height of the box around it. Zero for a shape that is refused.
    pub fn size(&self) -> Vec3 {
        self.body().map_or([0.0; 3], |b| {
            std::array::from_fn(|i| b.bounds[1][i] - b.bounds[0][i])
        })
    }

    /// The middle of the box around it, from the zero of the shape.
    pub fn middle(&self) -> Vec3 {
        self.body().map_or([0.0; 3], |b| {
            std::array::from_fn(|i| 0.5 * (b.bounds[0][i] + b.bounds[1][i]))
        })
    }

    /// Checks the shape and finds its corners and edges. Every set of three faces is tried; that is done once, before
    /// the film.
    pub fn body(&self) -> Result<Body, Error> {
        let own = [self.bevel, self.chip_depth, self.chip_share];
        if self.faces.iter().flatten().any(|x| !x.is_finite()) {
            return not_a_number();
        }
        if let Some(x) = own
            .into_iter()
            .flatten()
            .find(|x| !(0.0..=10.0).contains(x))
        {
            return refused(
                "shape.edge",
                format!("a bevel or chip of {x}"),
                "give bevel and chip_depth in metres from 0 on, chip_share from 0 to 1",
            );
        }
        if let Some(n) = self.cut.iter().find(|n| **n as usize >= self.faces.len()) {
            return refused(
                "shape.cut",
                format!("`cut` names face {n}, there are {}", self.faces.len()),
                "count the faces from 0, in the order of `faces`",
            );
        }
        if let Some(whole) = &self.of {
            let numbers = whole.place.iter().chain(&whole.size);
            if !numbers.copied().all(f32::is_finite) || whole.size.iter().any(|x| *x <= 0.0) {
                return refused(
                    "shape.whole",
                    format!("{whole:?} is no body a part can come from"),
                    "give place and full size of the whole in metres",
                );
            }
        }
        let mut faces: Vec<(V, f64)> = Vec::new();
        for face in &self.faces {
            let normal = [face[0], face[1], face[2]].map(f64::from);
            let long = length(normal);
            if long < 1e-12 {
                return refused(
                    "shape.not_a_number",
                    format!("the face {face:?} has no direction"),
                    "give each face its outward direction and its distance",
                );
            }
            faces.push((normal.map(|x| x / long), f64::from(face[3]) / long));
        }
        // Is there a way out that crosses no face? If there is one, one runs along two faces.
        let free = |way: V| faces.iter().all(|(n, _)| dot(*n, way) <= 1e-7);
        let mut leans = false;
        for (i, a) in faces.iter().enumerate() {
            for b in &faces[..i] {
                let way = cross(a.0, b.0);
                let long = length(way);
                if long < 1e-6 {
                    continue;
                }
                leans = true;
                let way = way.map(|x| x / long);
                if free(way) || free(way.map(|x| -x)) {
                    return refused(
                        "shape.open",
                        format!(
                            "the body has no end towards {:?} or against it",
                            narrow(way)
                        ),
                        CLOSE_IT,
                    );
                }
            }
        }
        if faces.len() < 4 || !leans {
            return refused(
                "shape.open",
                format!("{} faces cannot close a body", faces.len()),
                CLOSE_IT,
            );
        }

        // corners, first with a generous measure, then with one that fits the size
        let mut found: Vec<V> = Vec::new();
        for i in 0..faces.len() {
            for j in 0..i {
                for k in 0..j {
                    let [a, b, c] = [&faces[i], &faces[j], &faces[k]];
                    let bc = cross(b.0, c.0);
                    let det = dot(a.0, bc);
                    if det.abs() < 1e-6 {
                        continue;
                    }
                    let (ca, ab) = (cross(c.0, a.0), cross(a.0, b.0));
                    let p: V =
                        std::array::from_fn(|x| (a.1 * bc[x] + b.1 * ca[x] + c.1 * ab[x]) / det);
                    let far = p.iter().fold(1e-9, |m: f64, x| m.max(x.abs()));
                    if faces.iter().all(|(n, d)| dot(*n, p) - d <= 1e-6 * far) {
                        found.push(p);
                    }
                }
            }
        }
        let (bounds, size) = around(&found);
        let near = 1e-5 * size;
        let mut corners: Vec<V> = Vec::new();
        for p in found {
            if corners.iter().all(|q| length(sub(p, *q)) > near) {
                corners.push(p);
            }
        }
        // a face needs three corners; what has fewer only touches the body
        let on = |face: &(V, f64), p: V| (dot(face.0, p) - face.1).abs() <= near;
        let mut kept: Vec<(V, f64)> = Vec::new();
        let mut cut_faces = Vec::new();
        for (i, face) in faces.iter().enumerate() {
            let same = |f: &(V, f64)| dot(f.0, face.0) > 1.0 - 1e-9;
            if corners.iter().filter(|p| on(face, **p)).count() >= 3 && !kept.iter().any(same) {
                if self.cut.contains(&(i as u32)) {
                    cut_faces.push(kept.len());
                }
                kept.push(*face);
            }
        }
        let faces = kept;
        if corners.len() < 4 || faces.len() < 4 {
            return no_volume();
        }

        let middle: V = std::array::from_fn(|i| {
            corners.iter().map(|p| p[i]).sum::<f64>() / corners.len() as f64
        });
        let mut cuts = Vec::new();
        let mut volume = 0.0;
        for (i, a) in faces.iter().enumerate() {
            let mine: Vec<V> = corners.iter().copied().filter(|p| on(a, *p)).collect();
            volume += area(a.0, &mine) * (a.1 - dot(a.0, middle)) / 3.0;
            for (j, b) in faces.iter().enumerate().filter(|(j, _)| *j != i) {
                // of corners that nearly touch, more than two may lie on both faces: the edge runs between the farthest
                let ends: Vec<V> = mine.iter().copied().filter(|p| on(b, *p)).collect();
                let pairs = ends.iter().flat_map(|p| ends.iter().map(move |q| (*p, *q)));
                let far = |(p, q): &(V, V)| length(sub(*p, *q));
                let Some((q, p)) = pairs.max_by(|a, b| far(a).total_cmp(&far(b))) else {
                    continue;
                };
                if ends.len() > 1 && j < i {
                    cuts.push(Cut {
                        faces: [j as u32, i as u32, 0],
                        count: 2,
                        at: std::array::from_fn(|x| (0.5 * (p[x] + q[x])) as f32),
                        along: std::array::from_fn(|x| (0.5 * (q[x] - p[x])) as f32),
                    });
                }
            }
        }
        if volume <= LEAST_VOLUME * size.powi(3) {
            return no_volume();
        }
        if faces.len() > MOST_FACES {
            return refused(
                "shape.too_many_faces",
                format!("{} faces; a shape has at most {MOST_FACES}", faces.len()),
                "leave out the smallest faces; bevels and chips come from the seed and need none",
            );
        }
        for p in &corners {
            let mut here = (0..faces.len()).filter(|i| on(&faces[*i], *p));
            if let (Some(a), Some(b), Some(c)) = (here.next(), here.next(), here.next()) {
                cuts.push(Cut {
                    faces: [a as u32, b as u32, c as u32],
                    count: 3,
                    at: narrow(*p),
                    along: [0.0; 3],
                });
            }
        }
        cuts.sort_by_key(|c| c.count);
        Ok(Body {
            faces: faces
                .iter()
                .map(|(n, d)| [n[0] as f32, n[1] as f32, n[2] as f32, *d as f32])
                .collect(),
            corners: corners.into_iter().map(narrow).collect(),
            cuts,
            cut_faces: cut_faces.iter().fold(0, |mask, i| mask | 1 << i),
            bounds: bounds.map(narrow),
            volume: volume as f32,
        })
    }
}

/// The least volume, in cubes of the longest side. A sheet of 1 m by 1 m must be a hundredth of a millimetre thick.
const LEAST_VOLUME: f64 = 1e-5;

fn no_volume<T>() -> Result<T, Error> {
    refused(
        "shape.no_volume",
        "the faces leave no room between them, or only a sheet without thickness".into(),
        "check the signs of the distances: directions point outward; give a sheet a thickness",
    )
}

fn not_a_number<T>() -> Result<T, Error> {
    refused(
        "shape.not_a_number",
        "a face or corner holds a value that is no number".into(),
        "correct the script that wrote the shape",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube() -> Vec<[f32; 4]> {
        let mut faces = Vec::new();
        for axis in 0..3 {
            for side in [-1.0, 1.0] {
                let mut face = [0.0, 0.0, 0.0, 0.5];
                face[axis] = side;
                faces.push(face);
            }
        }
        faces
    }

    fn code<T: std::fmt::Debug>(answer: Result<T, Error>) -> String {
        let error = answer.unwrap_err();
        assert!(!error.next.is_empty());
        error.code
    }

    #[test]
    fn a_cube_has_twelve_edges_and_eight_corners() {
        let mut faces = cube();
        // a face that only touches, one that says the same again, one far away, and one of another length
        faces.extend([
            [1.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.5],
            [0.0, 0.0, 1.0, 9.0],
        ]);
        faces[2] = faces[2].map(|x| 4.0 * x);
        let body = Shape::from_faces(faces).body().unwrap();
        assert_eq!((body.faces.len(), body.corners.len()), (6, 8));
        let edges = body.cuts.iter().filter(|c| c.count == 2).count();
        assert_eq!((edges, body.cuts.len()), (12, 20));
        assert!((body.volume - 1.0).abs() < 1e-6);
        assert_eq!(body.bounds, [[-0.5; 3], [0.5; 3]]);
    }

    #[test]
    fn bad_faces_are_refused() {
        let mut open = cube();
        open.pop();
        assert_eq!(code(Shape::from_faces(open).body()), "shape.open");
        assert_eq!(code(Shape::default().body()), "shape.open");
        let sides = vec![[1.0, 0.0, 0.0, 1.0], [-1.0, 0.0, 0.0, 1.0]];
        assert_eq!(
            code(Shape::from_faces([&sides[..], &sides[..]].concat()).body()),
            "shape.open"
        );
        for d in [-0.5, -0.6] {
            let mut flat = cube();
            flat[5][3] = d;
            assert_eq!(
                code(Shape::from_faces(flat).body()),
                "shape.no_volume",
                "{d}"
            );
        }
        let mut wrong = cube();
        wrong[1][3] = f32::NAN;
        assert_eq!(code(Shape::from_faces(wrong).body()), "shape.not_a_number");
        let round: Vec<[f32; 4]> = (0..40)
            .map(|i| (i as f32 * std::f32::consts::TAU / 40.0).sin_cos())
            .map(|(s, c)| [c, s, 0.0, 1.0])
            .chain([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, -1.0, 1.0]])
            .collect();
        assert_eq!(
            code(Shape::from_faces(round).body()),
            "shape.too_many_faces"
        );
        assert_eq!(
            code(Shape::from_faces(cube()).with_edges(-0.1, 0.0, 0.0).body()),
            "shape.edge"
        );
        let cut = |cut| Shape {
            cut,
            ..Shape::from_faces(cube())
        };
        assert_eq!(code(cut(vec![1, 6]).body()), "shape.cut");
        // a face that bounds nothing is gone, and the numbers behind it move
        let mut more = cut(vec![0, 6]);
        more.faces.insert(1, [1.0, 1.0, 0.0, 9.0]);
        assert_eq!(more.body().unwrap().cut_faces, 0b10_0001);
    }

    #[test]
    fn corners_that_nearly_touch_do_not_spoil_the_volume() {
        // a hair taken off a corner of the cube: three corners closer together than faces are told apart
        let mut worst = 0.0f32;
        for i in 0..8 * 6 * 40 {
            let (corner, order, hair) = (i % 8, i / 8 % 6, 1e-6 * (1 + i / 48) as f32);
            let ways = [
                [1.0, 0.7, 0.3],
                [1.0, 0.3, 0.7],
                [0.7, 1.0, 0.3],
                [0.3, 1.0, 0.7],
                [0.7, 0.3, 1.0],
                [0.3, 0.7, 1.0],
            ];
            let sides = [0, 1, 2].map(|a| if corner >> a & 1 == 1 { 1.0 } else { -1.0 });
            let [x, y, z] = std::array::from_fn(|a| ways[order][a] * sides[a]);
            let mut faces = cube();
            faces.insert(0, [x, y, z, 1.0 - hair]);
            let body = Shape::from_faces(faces).body().unwrap();
            worst = worst.max((body.volume - 1.0).abs());
        }
        assert!(worst < 1e-5, "{worst}");
    }

    const SKIN: [[u32; 3]; 12] = [
        [0, 2, 1],
        [1, 2, 3],
        [4, 5, 6],
        [5, 7, 6],
        [0, 1, 4],
        [1, 5, 4],
        [2, 6, 3],
        [3, 6, 7],
        [0, 4, 2],
        [2, 4, 6],
        [1, 3, 5],
        [3, 7, 5],
    ];

    fn corners() -> Vec<Vec3> {
        (0..8)
            .map(|i| [0, 1, 2].map(|a| if i >> a & 1 == 1 { 0.5 } else { -0.5 }))
            .collect()
    }

    #[test]
    fn a_skin_of_triangles_becomes_the_same_cube() {
        let shape = Shape::from_triangles(&corners(), &SKIN).unwrap();
        assert_eq!(shape.faces.len(), 6);
        assert_eq!((shape.size(), shape.middle()), ([1.0; 3], [0.0; 3]));
    }

    #[test]
    fn bad_skins_are_refused() {
        let from = Shape::from_triangles;
        assert_eq!(code(from(&corners(), &SKIN[1..])), "shape.open");
        let mut turned = SKIN;
        turned[3].swap(0, 1);
        assert_eq!(code(from(&corners(), &turned)), "shape.open");
        let inward = SKIN.map(|[a, b, c]| [a, c, b]);
        assert_eq!(code(from(&corners(), &inward)), "shape.inside_out");
        let mut dented = corners();
        dented[7] = [0.1; 3];
        assert_eq!(code(from(&dented, &SKIN)), "shape.not_convex");
        let flat: Vec<Vec3> = corners().iter().map(|p| [p[0], p[1], 0.0]).collect();
        assert_eq!(code(from(&flat, &SKIN)), "shape.no_volume");
        assert_eq!(code(from(&corners()[..7], &SKIN)), "shape.no_corner");
    }
}
