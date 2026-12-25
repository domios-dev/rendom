//! Draws the plain versions of the shapes on the processor, side by side: `cargo run --release -p rendom-kit --example
//! sheet -- FILE.ppm`. Grey clay, one light, a shadow on the shape itself. No card is asked.
use rendom_core::Name;
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use rendom_kit::Shape;
use std::io::Write;

const TILE: [usize; 2] = [300, 420];

fn main() {
    let tower = [8.0, 8.0, 20.0];
    let needle = [5.0, 4.5, 34.0];
    let tiles: Vec<(&str, Vec3, u32, Vec<(&str, f32)>)> = vec![
        ("round_tower", tower, 1, vec![]),
        ("round_tower", [9.0, 9.0, 13.0], 1, vec![("taper", 0.3), ("crown", 0.3), ("crenels", 7.0)]),
        ("arch", [10.0, 2.5, 8.0], 1, vec![]),
        ("arch", [7.0, 3.0, 11.0], 1, vec![("pointed", 0.9), ("frame", 0.35)]),
        ("column", [2.0, 2.0, 12.0], 1, vec![]),
        ("dome", [10.0, 10.0, 7.0], 1, vec![]),
        ("dome", [8.0, 8.0, 12.0], 1, vec![("ribs", 14.0), ("drum", 0.35), ("rib", 1.0)]),
        ("rock", [6.0, 5.0, 4.0], 3, vec![("sharp", 0.3), ("soft", 0.5)]),
        ("rock", [6.0, 5.0, 4.0], 4, vec![("faces", 7.0)]),
        ("rock", [30.0, 12.0, 22.0], 5, vec![("sharp", 0.1), ("faces", 9.0), ("parts", 4.0)]),
        ("rock", [30.0, 12.0, 22.0], 6, vec![("sharp", 0.15), ("parts", 3.0), ("ledges", 0.7)]),
        ("rock", needle, 7, vec![("sharp", 0.9), ("faces", 9.0)]),
        ("rock", needle, 8, vec![("sharp", 1.0), ("faces", 14.0)]),
        ("rock", [14.0, 12.0, 34.0], 9, vec![("sharp", 0.92), ("faces", 9.0), ("parts", 4.0)]),
    ];
    let columns = 7;
    let rows = tiles.len().div_ceil(columns);
    let [wide, high] = [columns * TILE[0], rows * TILE[1]];
    let mut picture = vec![0u8; wide * high * 3];
    for (n, (name, size, seed, set)) in tiles.iter().enumerate() {
        let shape = Shape::find(name).unwrap();
        let set = set.iter().map(|(name, value)| (Name::new(*name).unwrap(), *value));
        let values = shape.values_of(&set.collect()).unwrap();
        let ask = |p: Vec3| shape.distance(p, *size, *seed, &values).unwrap();
        for y in 0..TILE[1] {
            for x in 0..TILE[0] {
                let shade = (pixel(&ask, *size, x, y).clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
                let at = ((n / columns * TILE[1] + y) * wide + n % columns * TILE[0] + x) * 3;
                picture[at..at + 3].fill(shade);
            }
        }
    }
    let path = std::env::args().nth(1).unwrap_or_else(|| "shapes.ppm".into());
    let mut file = std::fs::File::create(path).unwrap();
    write!(file, "P6\n{wide} {high}\n255\n").unwrap();
    file.write_all(&picture).unwrap();
}

fn pixel(ask: &dyn Fn(Vec3) -> f32, size: Vec3, x: usize, y: usize) -> f32 {
    let far = 3.0 * size[2].max(1.4 * size[0]);
    let eye = scale(normalize([-0.5, -1.0, 0.32]), far);
    let forward = normalize(scale(eye, -1.0));
    let right = normalize(cross(forward, [0.0, 0.0, 1.0]));
    let up = cross(right, forward);
    let half = 0.21;
    let [w, h] = TILE.map(|x| x as f32);
    let across = (2.0 * (x as f32 + 0.5) / w - 1.0) * half * w / h;
    let down = (1.0 - 2.0 * (y as f32 + 0.5) / h) * half;
    let way = normalize(add(forward, add(scale(right, across), scale(up, down))));
    let Some(t) = walk(ask, eye, way, 2.0 * far) else {
        // the floor of the box, so that one sees how it stands
        return 0.16;
    };
    let place = add(eye, scale(way, t));
    let e = 1e-3 * size[2];
    let slope: Vec3 = std::array::from_fn(|i| {
        let mut by = [0.0; 3];
        by[i] = e;
        ask(add(place, by)) - ask(sub(place, by))
    });
    let normal = normalize(slope);
    let light = normalize([-0.9, -0.5, 0.75]);
    let start = add(place, scale(normal, 4.0 * e));
    let open = if walk(ask, start, light, far).is_none() { 1.0 } else { 0.0 };
    0.05 + 0.1 * (0.5 + 0.5 * normal[2]) + 0.75 * open * dot(normal, light).max(0.0)
}

fn walk(ask: &dyn Fn(Vec3) -> f32, from: Vec3, way: Vec3, most: f32) -> Option<f32> {
    let mut t = 0.0;
    for _ in 0..400 {
        let d = ask(add(from, scale(way, t)));
        if d < 1e-4 * most {
            return Some(t);
        }
        t += d;
        if t > most {
            return None;
        }
    }
    Some(t)
}
