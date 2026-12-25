//! Draws the first mesh of a file of `rendom bake form` on the processor: `cargo run --release -p rendom-form --example look --
//! FILE.glb OUT.ppm [MESH] [FROM_X,Y,Z] [ZOOM]`. Left the clay with the normals of the file, right the triangles. What one sees from behind is red.
use rendom_core::math::{Vec3, add, cross, dot, normalize, scale, sub};
use std::io::Write;

const TILE: [usize; 2] = [900, 1100];

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let bytes = std::fs::read(&words[0]).unwrap();
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    let text: serde_json::Value = serde_json::from_slice(&bytes[20..20 + word(12)]).unwrap();
    let data = &bytes[20 + word(12) + 8..];
    let which: usize = words.get(2).and_then(|n| n.parse().ok()).unwrap_or(0);
    let own = &text["meshes"][which]["primitives"][0];
    let part = |at: &serde_json::Value| {
        let access = &text["accessors"][at.as_u64().unwrap() as usize];
        let view = &text["bufferViews"][access["bufferView"].as_u64().unwrap() as usize];
        let [first, long] = ["byteOffset", "byteLength"].map(|key| view[key].as_u64().unwrap() as usize);
        &data[first..first + long]
    };
    let three = |at: &serde_json::Value| -> Vec<Vec3> {
        let numbers: Vec<f32> = part(at).as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        // back to z up
        numbers.as_chunks::<3>().0.iter().map(|v| [v[0], -v[2], v[1]]).collect()
    };
    let (places, normals) = (three(&own["attributes"]["POSITION"]), three(&own["attributes"]["NORMAL"]));
    let colours: Option<Vec<Vec3>> = own["attributes"].get("COLOR_0").map(|at| {
        let numbers: Vec<f32> = part(at).as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        numbers.as_chunks::<3>().0.to_vec()
    });
    let corners: Vec<u32> = part(&own["indices"]).as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    let from = words.get(3).map_or([-0.5, -1.0, 0.32], |text| {
        let v: Vec<f32> = text.split(',').map(|x| x.parse().unwrap()).collect();
        [v[0], v[1], v[2]]
    });
    let zoom: f32 = words.get(4).and_then(|n| n.parse().ok()).unwrap_or(1.0);
    let forward = normalize(scale(from, -1.0));
    let right = normalize(cross(forward, [0.0, 0.0, 1.0]));
    let up = cross(right, forward);
    let flat = |p: Vec3| [dot(p, right), dot(p, up), dot(p, forward)];
    let seen: Vec<Vec3> = places.iter().map(|p| flat(*p)).collect();
    let low = seen.iter().fold([f32::MAX; 3], |a, p| std::array::from_fn(|i| a[i].min(p[i])));
    let high = seen.iter().fold([f32::MIN; 3], |a, p| std::array::from_fn(|i| a[i].max(p[i])));
    let [w, h] = TILE.map(|x| x as f32);
    let unit = zoom * 0.92 * (w / (high[0] - low[0])).min(h / (high[1] - low[1]));
    let middle = scale(add(low, high), 0.5);
    let light = normalize(add(scale(right, -0.7), add(scale(up, 0.7), scale(forward, -0.6))));
    let mut depth = vec![f32::MAX; TILE[0] * TILE[1]];
    let mut picture = vec![95u8; 2 * TILE[0] * TILE[1] * 3];
    for face in corners.as_chunks::<3>().0 {
        let at = face.map(|i| {
            let p = sub(seen[i as usize], middle);
            [0.5 * w + unit * p[0], 0.5 * h - unit * p[1], p[2]]
        });
        let [a, b, c] = at;
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if area == 0.0 {
            continue;
        }
        let range = |i: usize, most: usize| {
            let (low, high) = (a[i].min(b[i]).min(c[i]), a[i].max(b[i]).max(c[i]));
            (low.floor().max(0.0) as usize)..(high.ceil().clamp(0.0, most as f32) as usize)
        };
        for y in range(1, TILE[1]) {
            for x in range(0, TILE[0]) {
                let p = [x as f32 + 0.5, y as f32 + 0.5];
                let side = |a: Vec3, b: Vec3| ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) / area;
                let share = [side(b, c), side(c, a), side(a, b)];
                if share.iter().any(|s| *s < 0.0) {
                    continue;
                }
                let z: f32 = (0..3).map(|k| share[k] * at[k][2]).sum();
                let n = y * TILE[0] + x;
                if z >= depth[n] {
                    continue;
                }
                depth[n] = z;
                let mix = |of: &[Vec3]| (0..3).fold([0.0; 3], |sum, k| add(sum, scale(of[face[k] as usize], share[k])));
                let normal = normalize(mix(&normals));
                let lit = 0.12 + 0.12 * (0.5 + 0.5 * normal[2]) + 0.62 * dot(normal, light).max(0.0);
                // the clock runs the other way on a picture whose y goes down
                let behind = area > 0.0;
                let own = colours.as_ref().map_or([1.0; 3], |colours| mix(colours));
                let clay = if behind { [0.8, 0.05, 0.02] } else { own.map(|c| c * lit) };
                // near an edge of the triangle, in pixels
                let long = |a: Vec3, b: Vec3| ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
                let near = [(share[0], long(b, c)), (share[1], long(c, a)), (share[2], long(a, b))];
                let line = near.iter().any(|(s, long)| s * area.abs() / long < 0.7);
                for (tile, colour) in [(0, clay), (1, if line { [0.02; 3] } else { clay })] {
                    let at = (y * 2 * TILE[0] + tile * TILE[0] + x) * 3;
                    for k in 0..3 {
                        picture[at + k] = (colour[k].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
                    }
                }
            }
        }
    }
    let mut file = std::fs::File::create(&words[1]).unwrap();
    write!(file, "P6\n{} {}\n255\n", 2 * TILE[0], TILE[1]).unwrap();
    file.write_all(&picture).unwrap();
}
