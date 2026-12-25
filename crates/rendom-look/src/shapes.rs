//! The faces of the pieces that are no box, so that a material finds their edges: slang/edges.slang.
use rendom_core::Error;
use rendom_scene::{Build, Object, Scene};

/// For each row of pieces the first of its faces and their number, 0 for a box; and all faces, in the box from -1 to 1,
/// inside where `dot(n, p) <= w`. A face along which the piece was cut from a larger one is twice as long as a normal;
/// the plane is the same. Both empty when all pieces are boxes.
#[derive(Default)]
pub(crate) struct Faces {
    pub rows: Vec<[u32; 2]>,
    pub all: Vec<[f32; 4]>,
}

pub(crate) fn faces(scene: &Scene) -> Result<Faces, Error> {
    let mut out = Faces::default();
    // none of these has edges that anybody could name
    let words = |o: &Object| {
        matches!(o.build, Build::Letters { .. } | Build::Mesh { .. } | Build::Field { shape: Some(_), .. })
    };
    let shaped = |o: &Object| !o.shapes().1.is_empty() || words(o);
    if !scene.objects.iter().chain(scene.models.values().flatten()).any(shaped) {
        return Ok(out);
    }
    // the order in which their rows lie on the card
    for object in scene.by_name().into_iter().chain(scene.model_objects()) {
        let Some((table, _)) = object.pieces() else {
            continue;
        };
        if words(object) {
            // front and back, which meet nowhere: no edge of a box may be drawn across them
            out.rows.push([out.all.len() as u32, 2]);
            out.all.extend([[0.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]]);
            continue;
        }
        let (of, shapes) = object.shapes();
        let mut known = vec![[0, 0]];
        for shape in shapes {
            let body = shape.body()?;
            let [low, high] = body.bounds;
            let first = out.all.len() as u32;
            out.all.extend(body.faces.iter().enumerate().map(|(i, f)| {
                let n = [0, 1, 2].map(|i| 0.5 * f[i] * (high[i] - low[i]));
                let middle = [0, 1, 2].map(|i| 0.5 * f[i] * (high[i] + low[i]));
                let long = n.iter().map(|x| x * x).sum::<f32>().sqrt();
                let d = f[3] - middle.iter().sum::<f32>();
                let by = (1 + (body.cut_faces >> i & 1)) as f32 / long;
                [n[0] * by, n[1] * by, n[2] * by, d * by]
            }));
            known.push([first, body.faces.len() as u32]);
        }
        let of = |row: usize| of.get(row).map_or(0, |n| *n as usize);
        out.rows
            .extend((0..table.rows()).map(|row| known.get(of(row)).copied().unwrap_or([0, 0])));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Rows count through all objects, boxes have no faces, and a face stands in the box from -1 to 1.
    #[test]
    fn rows_find_their_faces() {
        let pieces = |of: [u32; 2]| {
            json!({"id": {"u32": [1, 2]}, "seed": {"u32": [1, 2]}, "shape": {"u32": of},
                "rest_place": {"vec3": [[0, 0, 0], [3, 0, 0]]}, "full_size": {"vec3": [[2, 1, 1], [2, 1, 1]]}})
        };
        // a wedge 2 wide, 1 deep and 1 high, whose slanted face leads from its left foot to its right top
        let wedge = json!({"faces": [[0, -1, 0, 0.5], [0, 1, 0, 0.5], [0, 0, -1, 0.5], [1, 0, 0, 1], [-1, 0, 2, 0]], "cut": [3]});
        let object = |name: &str, of, shapes| {
            json!({"name": name, "class": "wall", "size": [5, 1, 1], "at": [0, 0, 0], "look": "stone",
                "build": {"kind": "pieces", "table": pieces(of), "shapes": shapes}})
        };
        // rows go by name, not by the order of the text
        let scene = json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 1,
            "objects": [object("b", [0, 1], json!([wedge])), object("a", [0, 0], json!([]))],
            "looks": {"stone": {"kind": "material.slate"}}, "shots": []});
        let scene: Scene = serde_json::from_value(scene).unwrap();
        let found = faces(&scene).unwrap();
        assert_eq!(found.rows, [[0, 0], [0, 0], [0, 0], [0, 5]]);
        // in its box the slanted face runs from corner to corner, through the middle
        let half = 0.5f32.sqrt();
        let slanted = [-half, 0.0, half, 0.0];
        assert!(
            found
                .all
                .iter()
                .any(|f| (0..4).all(|i| (f[i] - slanted[i]).abs() < 1e-5)),
            "{:?}",
            found.all
        );
        // the back was cut from a larger stone: twice as long, the same plane
        let long = |f: &[f32; 4]| f[0] * f[0] + f[1] * f[1] + f[2] * f[2] > 2.0;
        let cut: Vec<_> = found.all.iter().filter(|f| long(f)).collect();
        assert_eq!(cut, [&[2.0, 0.0, 0.0, 2.0]]);
    }
}
