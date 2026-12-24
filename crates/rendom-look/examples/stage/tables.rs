//! Tables of stones: small walls for the fixtures.

use super::Any;
use rendom_core::Digest;
use rendom_core::random::{of_element, unit};
use serde_json::{Value, json};

/// Stones being laid: middle, turn around z, size, seed.
#[derive(Default)]
struct Stones {
    place: Vec<[f32; 3]>,
    turn: Vec<[f32; 4]>,
    size: Vec<[f32; 3]>,
    seed: Vec<u32>,
}

impl Stones {
    fn lay(&mut self, place: [f32; 3], yaw: f32, tilt: f32, size: [f32; 3]) {
        // first a small tilt around x, then the turn around z
        let ((sa, ca), (sb, cb)) = ((0.5 * tilt).sin_cos(), (0.5 * yaw).sin_cos());
        self.turn.push([sa * cb, sa * sb, ca * sb, ca * cb]);
        self.place.push(place);
        self.size.push(size);
        self.seed.push(of_element(self.seed.len() as u32 + 1, 7));
    }

    /// One course of uneven stones along x; `holes`: from, to.
    fn course(
        &mut self,
        z: f32,
        high: f32,
        from: f32,
        to: f32,
        y: f32,
        deep: f32,
        long: f32,
        holes: &[[f32; 2]],
    ) {
        let mut cuts = vec![from];
        for h in holes {
            cuts.extend(h);
        }
        cuts.push(to);
        for (n, part) in cuts.chunks(2).enumerate() {
            let [a, b] = [part[0], part[1]];
            if b - a < 0.05 {
                continue;
            }
            let row = (z * 100.0) as u32 * 64 + n as u32;
            let roll = |i: u32, k: u32| unit(of_element(row * 97 + i, k)) - 0.5;
            let mut x = a;
            let mut i = 0;
            while x < b - 0.01 {
                let mut l = long * (1.0 + 0.7 * roll(i, 1));
                if i == 0 && n == 0 {
                    l *= 0.4 + 0.6 * unit(of_element(row, 9));
                }
                if b - x - l < 0.45 * long {
                    l = if b - x < 1.35 * long {
                        b - x
                    } else {
                        0.5 * (b - x)
                    };
                }
                let size = [l - 0.014, deep, high - 0.013];
                let place = [x + 0.5 * l, y + 0.035 * roll(i, 2), z + 0.5 * high];
                self.lay(place, 0.018 * roll(i, 3), 0.022 * roll(i, 4), size);
                x += l;
                i += 1;
            }
        }
    }

    fn columns(self) -> Value {
        json!({
            "id": {"u32": (1..=self.seed.len() as u32).collect::<Vec<_>>()},
            "seed": {"u32": self.seed},
            "rest_place": {"vec3": self.place},
            "rest_turn": {"turn": self.turn},
            "full_size": {"vec3": self.size},
        })
    }
}

/// A table by its name in a scene.
pub fn table(file: &str) -> Any<String> {
    let columns = match file.split('/').collect::<Vec<_>>()[..] {
        ["made", "ledge"] => ledge(),
        ["made", "slit"] => slit(),
        ["made", "bars"] => bars(),
        ["made", "front"] => front(),
        ["made", "front_panes"] => front_panes(),
        ["made", "panes", count] => many_panes(count.parse()?),
        ["made", "blocks"] => blocks(),
        _ => return Err(format!("no table {file}").into()),
    };
    let maker =
        json!({"script": "examples/stage/tables.rs", "digest": Digest::of(file.as_bytes())});
    Ok(json!({"schema": "rendom.table/1", "maker": maker, "columns": columns}).to_string())
}

/// Close up: three steps of slate under the open night.
fn ledge() -> Value {
    let mut s = Stones::default();
    s.course(0.0, 0.34, -1.9, 1.9, -0.64, 0.74, 0.66, &[]);
    s.course(0.34, 0.31, -1.9, 1.9, 0.0, 0.62, 0.60, &[]);
    s.course(0.65, 0.33, -1.9, 1.9, 0.52, 0.52, 0.64, &[]);
    s.lay([-0.42, 0.02, 0.65 + 0.15], 0.33, 0.0, [0.52, 0.36, 0.295]);
    s.columns()
}

const COURSE: f32 = 0.42;

/// A wall with one narrow window, 7 m wide and high.
fn slit() -> Value {
    let mut s = Stones::default();
    for i in 0..19 {
        let z = i as f32 * COURSE;
        let hole = [[-0.36, 0.36]];
        let open = (6..12).contains(&i);
        s.course(
            z,
            COURSE,
            -5.0,
            5.0,
            0.0,
            0.62,
            0.80,
            if open { &hole } else { &[] },
        );
    }
    // sill and lintel stand out a little
    s.lay(
        [0.0, -0.08, 6.0 * COURSE - 0.06],
        0.0,
        0.0,
        [1.25, 0.78, 0.14],
    );
    s.lay(
        [0.0, -0.05, 12.0 * COURSE + 0.5 * COURSE],
        0.0,
        0.0,
        [1.45, 0.76, COURSE - 0.02],
    );
    s.columns()
}

/// The iron before the pane of the narrow window.
fn bars() -> Value {
    let mut s = Stones::default();
    s.lay(
        [0.0, 0.10, 9.0 * COURSE],
        0.0,
        0.0,
        [0.035, 0.035, 6.0 * COURSE + 0.1],
    );
    for i in 1..5 {
        s.lay(
            [0.0, 0.085, (6.0 + 1.2 * i as f32) * COURSE],
            0.0,
            0.0,
            [0.78, 0.03, 0.03],
        );
    }
    s.columns()
}

/// Windows of the front, three rows of ten: middle and size.
fn windows() -> Vec<([f32; 3], [f32; 3])> {
    let mut out = vec![];
    for row in 0..3 {
        for i in 0..10 {
            let x = (i as f32 - 4.5) * 2.5 + if row == 1 { 0.6 } else { 0.0 };
            out.push((
                [x, 0.12, COURSE * (4.0 + 7.0 * row as f32) + 2.0 * COURSE],
                [0.55, 0.04, 4.0 * COURSE],
            ));
        }
    }
    out
}

/// A long wall with thirty windows.
fn front() -> Value {
    let mut s = Stones::default();
    let windows = windows();
    for i in 0..26 {
        let z = i as f32 * COURSE;
        let mut holes: Vec<[f32; 2]> = windows
            .iter()
            .filter(|(at, size)| {
                z + 0.5 * COURSE > at[2] - 0.5 * size[2] && z + 0.5 * COURSE < at[2] + 0.5 * size[2]
            })
            .map(|(at, size)| [at[0] - 0.5 * size[0], at[0] + 0.5 * size[0]])
            .collect();
        holes.sort_by(|a, b| a[0].total_cmp(&b[0]));
        s.course(z, COURSE, -14.0, 14.0, 0.0, 0.7, 0.85, &holes);
    }
    // four piers in front, so that every light has something to throw shadows from
    for x in [-9.4, -3.1, 3.1, 9.4] {
        for i in 0..18 {
            s.lay(
                [x, -0.95, (i as f32 + 0.5) * COURSE],
                0.02 * ((i % 3) as f32 - 1.0),
                0.0,
                [0.95, 1.1, COURSE - 0.015],
            );
        }
    }
    s.columns()
}

fn front_panes() -> Value {
    let mut s = Stones::default();
    for (place, size) in windows() {
        s.lay(place, 0.0, 0.0, size);
    }
    s.columns()
}

/// So many small windows in rows of 34, set into the face of a solid wall: to measure what they cost.
fn many_panes(count: usize) -> Value {
    let mut s = Stones::default();
    for i in 0..count {
        let (row, column) = (i / 34, i % 34);
        let at = [(column as f32 - 16.5) * 0.8, -0.02, 0.9 + 1.15 * row as f32];
        s.lay(at, 0.0, 0.0, [0.34, 0.06, 0.72]);
    }
    s.columns()
}

/// A few blocks for the beam: one hangs in it, others lie below.
fn blocks() -> Value {
    let mut s = Stones::default();
    s.lay([0.15, 0.0, 3.1], 0.45, 0.35, [1.25, 0.75, 0.62]);
    s.lay([1.5, 0.9, 0.34], 0.5, 0.0, [1.4, 0.8, 0.66]);
    s.lay([-1.7, 0.4, 0.30], -0.35, 0.0, [1.2, 0.8, 0.58]);
    s.lay([-1.55, 0.45, 0.86], 0.25, 0.0, [0.9, 0.7, 0.5]);
    s.lay([0.2, -1.2, 0.24], 0.9, 0.0, [0.8, 0.6, 0.46]);
    s.columns()
}
