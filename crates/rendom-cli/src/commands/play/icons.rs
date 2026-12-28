use rendom_sheet::canvas::Canvas;
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

pub(super) struct Icon {
    svg: &'static str,
    geometry: OnceLock<Geometry>,
    bitmaps: Mutex<BTreeMap<i32, Box<[u8]>>>,
}

macro_rules! icon {
    ($name:ident, $file:literal) => {
        pub(super) static $name: Icon = Icon {
            svg: include_str!(concat!("icons/", $file, ".svg")),
            geometry: OnceLock::new(),
            bitmaps: Mutex::new(BTreeMap::new()),
        };
    };
}

icon!(START, "start");
icon!(FRAME_BACK, "frame-back");
icon!(PLAY, "play");
icon!(PAUSE, "pause");
icon!(FRAME_FORWARD, "frame-forward");
icon!(END, "end");
icon!(CHEVRON_DOWN, "chevron-down");
icon!(CHEVRON_UP, "chevron-up");
icon!(FULLSCREEN, "fullscreen");
icon!(FULLSCREEN_EXIT, "fullscreen-exit");
icon!(FLY, "fly");

type Point = [f32; 2];

struct Geometry {
    paths: Vec<Vec<Point>>,
    stroke: f32,
}

impl Icon {
    pub fn paint(&self, canvas: &mut Canvas, x: i32, y: i32, size: i32, colour: [u8; 3]) {
        let mut bitmaps = self.bitmaps.lock().expect("play icon cache");
        let bitmap = bitmaps.entry(size).or_insert_with(|| self.rasterize(size));
        for (index, &opacity) in bitmap.iter().enumerate() {
            if opacity != 0 {
                let (dx, dy) = (index as i32 % size, index as i32 / size);
                canvas.blend_pixel(x + dx - size / 2, y + dy - size / 2, colour, opacity);
            }
        }
    }

    fn rasterize(&self, size: i32) -> Box<[u8]> {
        let geometry = self.geometry.get_or_init(|| Geometry::svg(self.svg));
        const GRID: i32 = 4;
        let spacing = 16.0 / (size * GRID) as f32;
        let mut bitmap = Vec::with_capacity((size * size) as usize);
        for row in 0..size {
            for col in 0..size {
                let mut covered = 0;
                for sy in 0..GRID {
                    for sx in 0..GRID {
                        let p = [
                            ((col * GRID + sx) as f32 + 0.5) * spacing,
                            ((row * GRID + sy) as f32 + 0.5) * spacing,
                        ];
                        covered += i32::from(geometry.contains(p));
                    }
                }
                bitmap.push((covered * 255 / (GRID * GRID)) as u8);
            }
        }
        bitmap.into_boxed_slice()
    }
}

impl Geometry {
    /// Iris's transport SVGs use straight subpaths and round stroke caps/joins.
    fn svg(svg: &str) -> Self {
        fn attribute<'a>(svg: &'a str, name: &str) -> Option<&'a str> {
            svg.split_once(name)?
                .1
                .split_once('"')
                .map(|(value, _)| value)
        }
        let path = attribute(svg, " d=\"").expect("Iris icon path");
        let stroke = attribute(svg, " stroke-width=\"")
            .map_or(0.0, |value| value.parse().expect("Iris stroke width"));
        let mut paths: Vec<Vec<Point>> = Vec::new();
        let mut current = [0.0, 0.0];
        let mut command = b'M';
        let mut bytes = path.as_bytes();
        let trim = |input: &mut &[u8]| {
            while input
                .first()
                .is_some_and(|b| b.is_ascii_whitespace() || *b == b',')
            {
                *input = &input[1..];
            }
        };
        let number = |input: &mut &[u8]| {
            trim(input);
            let unsigned = usize::from(input.first().is_some_and(|b| matches!(b, b'+' | b'-')));
            let end = unsigned
                + input[unsigned..]
                    .iter()
                    .take_while(|b| b.is_ascii_digit() || **b == b'.')
                    .count();
            let (value, rest) = input.split_at(end);
            *input = rest;
            std::str::from_utf8(value)
                .expect("Iris coordinate")
                .parse::<f32>()
                .expect("Iris numeric coordinate")
        };
        loop {
            trim(&mut bytes);
            let Some(first) = bytes.first().copied() else {
                break;
            };
            if first.is_ascii_alphabetic() {
                command = first;
                bytes = &bytes[1..];
            }
            let relative = command.is_ascii_lowercase();
            match command.to_ascii_uppercase() {
                b'M' | b'L' => {
                    let point = [number(&mut bytes), number(&mut bytes)];
                    current = if relative {
                        [current[0] + point[0], current[1] + point[1]]
                    } else {
                        point
                    };
                    if command.eq_ignore_ascii_case(&b'M') {
                        paths.push(vec![current]);
                        command = if relative { b'l' } else { b'L' };
                    } else {
                        paths.last_mut().expect("Iris line subpath").push(current);
                    }
                }
                b'H' | b'V' => {
                    let axis = usize::from(command.eq_ignore_ascii_case(&b'V'));
                    let value = number(&mut bytes);
                    current[axis] = if relative {
                        current[axis] + value
                    } else {
                        value
                    };
                    paths.last_mut().expect("Iris line subpath").push(current);
                }
                b'Z' => {
                    let part = paths.last_mut().expect("Iris closed subpath");
                    current = part[0];
                    part.push(current);
                }
                _ => panic!("unsupported command in Iris transport SVG"),
            }
        }
        Self { paths, stroke }
    }

    fn contains(&self, [x, y]: Point) -> bool {
        let mut inside = false;
        for part in &self.paths {
            for edge in part.windows(2) {
                let ([ax, ay], [bx, by]) = (edge[0], edge[1]);
                if self.stroke != 0.0 {
                    let (dx, dy) = (bx - ax, by - ay);
                    let t = (((x - ax) * dx + (y - ay) * dy)
                        / (dx * dx + dy * dy).max(f32::EPSILON))
                    .clamp(0.0, 1.0);
                    if (x - ax - t * dx).hypot(y - ay - t * dy) <= self.stroke * 0.5 {
                        return true;
                    }
                } else if (ay > y) != (by > y) && x < (bx - ax) * (y - ay) / (by - ay) + ax {
                    inside = !inside;
                }
            }
        }
        inside
    }
}
