//! `rendom pick` against the layer of ids that `rendom frame --linear` writes, on the tower film.
//! Needs the card. RENDOM_PICK_POINTS=100 asks for more points than the suite has time for.

use rendom_image::Frame;
use rendom_output::read_exr;
use serde_json::Value;
use std::path::Path;
use std::process::Command;

const TOWER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/tower/tower.scene.json"
);

fn rendom(words: &[&str]) -> (i32, Value) {
    let out = Command::new(env!("CARGO_BIN_EXE_rendom"))
        .args(words)
        .output()
        .unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    (
        out.status.code().unwrap(),
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}")),
    )
}

/// Object and stone of the four samples round a pixel; they differ on an edge.
fn ids_near(frame: &Frame, [x, y]: [u32; 2]) -> Vec<[u32; 2]> {
    let layer = frame.layer("ids").unwrap().image();
    let ids = layer.pixels().as_u32().unwrap();
    let (width, height) = (layer.width(), layer.height());
    let around = [[0i64, 0], [1, 0], [-1, 0], [0, 1], [0, -1]];
    around
        .iter()
        .map(|[dx, dy]| {
            let x = (i64::from(x) + dx).clamp(0, i64::from(width) - 1) as usize;
            let y = (i64::from(y) + dy).clamp(0, i64::from(height) - 1) as usize;
            let i = 2 * (y * width as usize + x);
            [ids[i], ids[i + 1]]
        })
        .collect()
}

#[test]
fn pick_names_the_object_and_the_stone_that_the_frame_has_there() {
    const AT: &str = "80f";
    let folder = tempfile::tempdir().unwrap();
    let file = |name: &str| folder.path().join(name).to_string_lossy().into_owned();
    let (png, exr) = (file("a.png"), file("a.exr"));
    let (code, drawn) = rendom(&[
        "frame", "--scene", TOWER, "--at", AT, "--out", &png, "--linear", &exr,
    ]);
    assert_eq!(code, 0, "{drawn}");
    let frame = read_exr(Path::new(&exr)).unwrap();
    let scene: Value = serde_json::from_str(&std::fs::read_to_string(TOWER).unwrap()).unwrap();
    let id = |name: &str| rendom_core::Name::new(name).unwrap().object_id().0;

    let count: u64 = std::env::var("RENDOM_PICK_POINTS")
        .ok()
        .map_or(6, |count| count.parse().unwrap());
    let (mut on_stones, mut on_edges, mut nothing) = (0, 0, 0);
    let mut state = 7u64;
    let mut random = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 40) as f64 / (1u64 << 24) as f64 * 100.0
    };
    for _ in 0..count {
        let [x, y] = [random(), random()].map(|v| format!("{v:.2}"));
        let (code, answer) = rendom(&["pick", "--scene", TOWER, "--at", AT, "--screen", &x, &y]);
        assert_eq!(code, 0, "{answer}");
        let data = &answer["data"];
        let pixel = [0, 1].map(|i| data["pixel"][i].as_u64().unwrap() as u32);
        let near = ids_near(&frame, pixel);
        let member = data["member"].as_str().or(data["object"].as_str());
        let own = [
            member.map_or(0, id),
            data["stone"]
                .as_u64()
                .map_or(near[0][1], |stone| stone as u32),
        ];
        let told = format!("{x} {y}: {data}, the frame has {near:?}");
        assert!(
            near.contains(&own) || (own[0] == 0 && near.iter().any(|one| one[0] == 0)),
            "{told}"
        );
        on_edges += u32::from(near[0] != own && own[0] != 0);
        match member {
            Some(name) => {
                let object = scene["objects"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|o| o["name"] == name)
                    .unwrap();
                assert_eq!(data["look"], object["look"]);
                on_stones += u32::from(!data["stone"].is_null());
                assert!(data["distance_m"].as_f64().unwrap() > 0.0);
                assert!(
                    answer["next"][1]
                        .as_str()
                        .unwrap()
                        .starts_with("rendom scene set "),
                    "{answer}"
                );
            }
            None => nothing += 1,
        }
    }
    println!("{count} points: {on_stones} on stones, {nothing} on nothing, {on_edges} on an edge");
    assert!(on_stones > 0);
    // Only few points may need the neighbour.
    assert!(
        u64::from(on_edges) * 10 <= count.max(10),
        "{on_edges} of {count}"
    );
}

#[test]
fn on_the_sky_nothing_is_there() {
    let (code, answer) = rendom(&[
        "pick", "--scene", TOWER, "--at", "80f", "--screen", "3", "2",
    ]);
    assert_eq!(code, 0, "{answer}");
    assert_eq!(answer["data"]["object"], Value::Null, "{answer}");
    assert!(
        answer["data"]["what"]
            .as_str()
            .unwrap()
            .contains("nothing is there")
    );
    let next = answer["next"][0].as_str().unwrap();
    assert!(next.starts_with("rendom probe"), "{next}");
}
