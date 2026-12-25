//! `rendom screen`: a picture, a folder of frames or a video lands on a thing. No card is needed; everything that is
//! shown is made here, the video by ffmpeg.

use rendom_image::{ColorSpace, Extent2D, Image, PixelFormat};
use rendom_scene::Scene;
use serde_json::{Value, json};
use std::path::Path;
use std::process::{Command, Stdio};

fn rendom(folder: &Path, line: &str) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_rendom"))
        .args(line.split_whitespace())
        .current_dir(folder)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{line}: {e}: {}", String::from_utf8_lossy(&out.stderr)))
}

fn good(folder: &Path, line: &str) -> Value {
    let told = rendom(folder, line);
    assert_eq!(told["ok"], true, "{line}: {told}");
    told["data"].clone()
}

fn png(path: &Path, size: [u32; 2], light: u8) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let dots = vec![light; (size[0] * size[1] * 3) as usize];
    let size = Extent2D::new(size[0], size[1]).unwrap();
    let image = Image::from_u8(size, PixelFormat::Rgb8, ColorSpace::Srgb, dots).unwrap();
    rendom_output::write_png(path, &image, Default::default()).unwrap();
}

/// A film of three seconds with a wall 9 m wide and 16 m high.
fn film() -> tempfile::TempDir {
    let folder = tempfile::tempdir().unwrap();
    let scene = json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 1,
        "objects": [{"name": "wide", "class": "free", "size": [9, 0.4, 16], "at": [0, 0, 8], "look": "dark"},
            {"name": "deep", "class": "free", "size": [0.4, 9, 16], "at": [20, 0, 8], "look": "dark"}],
        "looks": {"dark": {"kind": "material.plain"}},
        "shots": [{"name": "s", "from": 0, "to": 3, "camera": [{"at": 0, "pos": [0, -40, 8], "target": [0, 0, 8], "vfov": 30}]}]});
    std::fs::write(folder.path().join("scene.json"), scene.to_string()).unwrap();
    let time = json!({"rate": [24, 1], "end": 144000, "strikes": {"hit": 48000}});
    std::fs::write(folder.path().join("time.json"), time.to_string()).unwrap();
    folder
}

fn shown(folder: &Path) -> (String, Vec<rendom_scene::Picture>) {
    let scene = Scene::load_file(folder.join("scene.json")).unwrap();
    let name = scene.object("wide").unwrap().look.clone();
    (name.to_string(), scene.looks[&name].picture.clone())
}

#[test]
fn frames_follow_each_other_and_a_second_call_adds_more() {
    let film = film();
    let at = film.path();
    for n in 0..24 {
        // numbered from 1, or from 25 on: both begin with their first one
        png(&at.join(format!("from/a/{:04}.png", n + 1)), [9, 16], n as u8);
        png(&at.join(format!("from/b/b_{}.png", n + 25)), [9, 16], 100 + n as u8);
    }
    let dry = good(at, "screen wide from/a --by anna --dry-run");
    assert!(!at.join("pictures").exists() && dry["dry_run"] == true);
    let told = good(at, "screen wide from/a from/b start=hit --by anna");
    let [a, b] = [0, 1].map(|i| told["pictures"][i].clone());
    assert_eq!((&a["frames"], &a["seconds"], &a["from"], &a["to"], &a["cut"]), (&json!(24), &json!(1.0), &json!(1.0), &json!(2.0), &json!(0.0)));
    // it begins where the one before it ends, and hangs on the same strike
    assert_eq!((&b["from"], &b["to"]), (&json!(2.0), &json!(3.0)));
    assert_eq!(told["warnings"], json!([]));
    let (look, pictures) = shown(at);
    assert_eq!(look, "wide_screen");
    assert_eq!(pictures[1].start.as_ref().unwrap().to_string(), "hit+1");
    let first = at.join(&pictures[1].source).join("000001.png");
    assert_eq!(std::fs::read(first).unwrap(), std::fs::read(at.join("from/b/b_25.png")).unwrap());

    // what is there is not copied again; another picture takes the place of all, or stands behind them
    assert_eq!(good(at, "screen wide from/a --by anna")["pictures"][0]["new"], false);
    assert_eq!(shown(at).1.len(), 1);
    png(&at.join("still.png"), [16, 9], 50);
    let told = good(at, "screen wide still.png start=2.5 fit=whole bright=0.5 --add --by anna");
    let cut = told["pictures"][0]["dark"].as_f64().unwrap();
    assert!((cut - 100.0 * (1.0 - (81.0 / 256.0))).abs() < 0.1, "{told}");
    assert!(told["warnings"][0].as_str().unwrap().contains("fit=fill"), "{told}");
    let (_, pictures) = shown(at);
    assert_eq!(pictures.len(), 2);
    let text = std::fs::read_to_string(at.join("scene.json")).unwrap();
    assert_eq!(serde_json::from_str::<Value>(&text).unwrap()["looks"]["wide_screen"]["values"], json!({"bright": 0.5}));
}

#[test]
fn what_cannot_be_shown_is_said() {
    let film = film();
    let at = film.path();
    png(&at.join("still.png"), [9, 16], 50);
    let code = |line: &str| rendom(at, line)["error"]["code"].as_str().unwrap_or("none").to_owned();
    assert_eq!(code("screen wide gone.png --by anna"), "picture.missing");
    assert_eq!(code("screen wise still.png --by anna"), "scene.unknown_name");
    assert_eq!(code("screen wide scene.json --by anna"), "picture.unreadable");
    assert_eq!(code("screen wide still.png start=nowhere --by anna"), "clock.unknown_strike");
    assert_eq!(code("screen wide still.png"), "cli.no_name");
    for n in [1, 2, 4] {
        png(&at.join(format!("gap/{n}.png")), [9, 16], 1);
    }
    let told = rendom(at, "screen wide gap --by anna");
    assert!(told["error"]["message"].as_str().unwrap().contains("4.png"), "{told}");
    assert_eq!(shown_look(at), "dark");
    let told = good(at, "screen deep still.png --by anna");
    assert!(told["warnings"][0].as_str().unwrap().contains("narrow side"), "{told}");
}

fn shown_look(folder: &Path) -> String {
    Scene::load_file(folder.join("scene.json")).unwrap().object("wide").unwrap().look.to_string()
}

/// A video comes out with all its frames, its rate and its colours, once.
#[test]
fn a_video_is_unpacked_once() {
    let film = film();
    let at = film.path();
    // as most programs write it: the matrix of HD, and no word about it
    let made = Command::new("ffmpeg")
        .args("-v error -f lavfi -i color=c=0xC83020:s=720x1280:r=25:d=1.2 -vf scale=out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,setparams=colorspace=unknown,format=yuv420p -crf 5".split(' '))
        .arg(at.join("My Clip.mp4"))
        .status();
    assert!(made.unwrap().success());
    std::fs::rename(at.join("My Clip.mp4"), at.join("My-Clip.mp4")).unwrap();
    let told = good(at, "screen wide My-Clip.mp4 --by anna");
    let one = &told["pictures"][0];
    assert_eq!((&one["frames"], &one["rate"], &one["seconds"], &one["new"]), (&json!(30), &json!([25, 1]), &json!(1.2), &json!(true)));
    let source = one["source"].as_str().unwrap();
    assert!(source.starts_with("pictures/my_clip."), "{source}");
    let frame = rendom_output::read_png(&at.join(source).join("000030.png")).unwrap();
    let dots = frame.pixels().as_u8().unwrap();
    for (got, wanted) in dots[..3].iter().zip([0xC8, 0x30, 0x20]) {
        assert!(got.abs_diff(wanted) <= 3, "{:?}", &dots[..3]);
    }
    assert_eq!(good(at, "screen wide My-Clip.mp4 --by anna")["pictures"][0]["new"], false);
}
