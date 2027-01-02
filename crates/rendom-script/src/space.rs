//! Plane placement in an edit script. Coordinates are metres and yaw is in degrees.

pub(crate) type Point = [f64; 3];

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Space {
    pub(crate) at: Point,
    pub(crate) yaw: f64,
    pub(crate) mirrored: bool,
    pub(crate) rests: bool,
}

impl Space {
    pub(crate) fn at(at: Point) -> Self {
        Self {
            at,
            yaw: 0.0,
            mirrored: false,
            rests: false,
        }
    }

    pub(crate) fn point(self, [x, y, z]: Point) -> Point {
        let angle = self.yaw.to_radians();
        let (sin, cos) = (libm::sin(angle), libm::cos(angle));
        let x = if self.mirrored { -x } else { x };
        [
            self.at[0] + cos * x - sin * y,
            self.at[1] + sin * x + cos * y,
            self.at[2] + z,
        ]
    }

    pub(crate) fn angle(self, yaw: f64) -> f64 {
        self.yaw + if self.mirrored { -yaw } else { yaw }
    }

    pub(crate) fn local(self, child: Self) -> Self {
        Self {
            at: self.point(child.at),
            yaw: self.angle(child.yaw),
            mirrored: self.mirrored ^ child.mirrored,
            rests: self.rests || child.rests,
        }
    }
}

pub(crate) fn oval(radii: [f64; 2], count: usize, offset: f64) -> impl Iterator<Item = Space> {
    (0..count).map(move |i| {
        let yaw = offset + 360.0 * i as f64 / count as f64;
        let angle = yaw.to_radians();
        Space {
            at: [
                radii[0] * libm::sin(angle),
                -radii[1] * libm::cos(angle),
                0.0,
            ],
            yaw,
            ..Space::at([0.0; 3])
        }
    })
}

pub(crate) fn along(from: Point, to: Point, count: usize) -> impl Iterator<Item = Space> {
    let (middle, _, _) = between(from, to);
    (0..count).map(move |i| {
        let share = i as f64 / count.saturating_sub(1).max(1) as f64;
        Space {
            at: std::array::from_fn(|axis| from[axis] + (to[axis] - from[axis]) * share),
            ..middle
        }
    })
}

pub(crate) fn grid(columns: usize, rows: usize, dx: f64, dy: f64) -> impl Iterator<Item = Space> {
    (0..rows).flat_map(move |row| {
        (0..columns).map(move |col| Space::at([col as f64 * dx, row as f64 * dy, 0.0]))
    })
}

pub(crate) fn facing(from: Point, to: Point) -> f64 {
    libm::atan2(from[0] - to[0], to[1] - from[1]).to_degrees()
}

pub(crate) fn between(from: Point, to: Point) -> (Space, f64, f64) {
    let (x, y) = (to[0] - from[0], to[1] - from[1]);
    let z = to[2] - from[2];
    let level = libm::hypot(x, y);
    let at = std::array::from_fn(|axis| f64::midpoint(from[axis], to[axis]));
    let yaw = libm::atan2(y, x).to_degrees();
    (
        Space {
            at,
            yaw,
            ..Space::at(at)
        },
        libm::hypot(level, z),
        libm::atan2(z, level).to_degrees(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: Point, b: Point) {
        for (x, y) in a.into_iter().zip(b) {
            assert!((x - y).abs() < 1e-12, "{x} differs from {y}");
        }
    }

    #[test]
    fn nested_spaces_respect_both_mirrors_and_turns() {
        let square = Space {
            at: [80.0, 0.0, 1.0],
            yaw: 90.0,
            mirrored: true,
            rests: false,
        };
        let house = Space {
            at: [4.0, -6.0, 0.0],
            yaw: 25.0,
            mirrored: true,
            rests: false,
        };
        let part = [2.4, -2.0, 0.3];
        let nested = square.local(house);
        near(nested.point(part), square.point(house.point(part)));
        near(nested.at, [86.0, -4.0, 1.0]);
        assert_eq!(nested.yaw, 65.0);
    }

    #[test]
    fn oval_posts_face_the_middle_and_rails_span_neighbours() {
        let posts: Vec<_> = oval([18.0, 12.0], 24, 0.0).collect();
        near(posts[0].at, [0.0, -12.0, 0.0]);
        near(posts[6].at, [18.0, 0.0, 0.0]);
        assert_eq!(facing(posts[6].at, [0.0; 3]), 90.0);

        let from = posts[0].at;
        let to = posts[1].at;
        let (rail, length, slope) = between(from, to);
        assert_eq!(slope, 0.0);
        near(rail.point([-length / 2.0, 0.0, 0.0]), from);
        near(rail.point([length / 2.0, 0.0, 0.0]), to);
    }

    #[test]
    fn line_endpoints_and_grid_are_in_order() {
        let line: Vec<_> = along([1.0, 2.0, 3.0], [1.0, 8.0, 9.0], 3).collect();
        assert_eq!(line[0].at, [1.0, 2.0, 3.0]);
        assert_eq!(line[1].at, [1.0, 5.0, 6.0]);
        assert_eq!(line[2].at, [1.0, 8.0, 9.0]);
        assert_eq!(line[1].yaw, 90.0);
        let (rail, length, slope) = between([0.0; 3], [3.0, 0.0, 4.0]);
        assert_eq!((rail.at, length), ([1.5, 0.0, 2.0], 5.0));
        assert!((slope - 53.13010235415598).abs() < 1e-12);

        let grid: Vec<_> = grid(2, 3, 10.0, 20.0).map(|p| p.at).collect();
        assert_eq!(
            grid,
            [
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [0.0, 20.0, 0.0],
                [10.0, 20.0, 0.0],
                [0.0, 40.0, 0.0],
                [10.0, 40.0, 0.0],
            ]
        );
    }
}
