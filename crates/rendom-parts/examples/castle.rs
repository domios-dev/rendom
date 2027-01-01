//! A castle from one tower: three uses, a ring, a changed knob, a split and one undo; then a wall
//! of stones whose table is out of date, is made anew, and comes back by one undo.
//!
//! `cargo run -p rendom-parts --example castle` prints the scene text, the plain scene it becomes,
//! and what each change has reached. With `-- FILE` it takes your own text. With `-- --frames` it
//! draws the scene before and after the split, and the wall before and after the undo, on the card
//! and compares every pixel.

use rendom_core::{Error, FilmTime, Strikes};
use rendom_parts::{Changes, changes, guard, plan, split, unfold, unfold_value};
use rendom_scene::Scene;
use rendom_store::{MutateOptions, NoopHook, SceneStore};
use serde_json::{Value, json};

const CASTLE: &str = include_str!("castle.scene.json");
const TIME: &str = r#"{"rate": [24, 1], "end": 192000, "strikes": {}}"#;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let asked = std::env::args().nth(1);
    let text = match asked.as_deref() {
        None | Some("--frames") => CASTLE.to_owned(),
        Some(file) => std::fs::read_to_string(file)?,
    };
    println!(
        "{text}\n{} lines. Unfolded and solved:",
        text.lines().count()
    );
    let before: Value = serde_json::from_str(&text)?;
    unfold("castle.scene.json", &text)?;
    let first = plain(&before)?;
    for object in &first.objects {
        println!(
            "  {:14} at {:?} size {:?} {}",
            object.name.as_str(),
            object.at,
            object.size,
            object.look
        );
    }
    for group in &first.groups {
        let members: Vec<&str> = group.members.iter().map(|m| m.as_str()).collect();
        println!("  {:14} = {}", group.name.as_str(), members.join(", "));
    }
    if asked.as_deref() == Some("--frames") {
        old_stones(true)?;
        return frames(&first, &plain(&split(&before, "tower")?.scene)?);
    }
    if asked.is_some() {
        return Ok(());
    }

    let folder = tempfile::tempdir()?;
    let store = SceneStore::create(folder.path().join("scene.json"), before.clone(), &NoopHook)?;
    let (options, hook) = (MutateOptions::default(), NoopHook);

    println!("\nThe west tower gets another roof:");
    store.set(&[("west_tower.with", json!({"roof": 5}))], &options, &hook)?;
    let one = store.load()?.1;
    say(&changes(&before, &one)?);

    println!("\nThe part gets another look:");
    let mut parts = one["parts"].clone();
    parts["tower"]["objects"][1]["look"] = "gold".into();
    store.set(&[("parts", parts)], &options, &hook)?;
    let two = store.load()?.1;
    say(&changes(&one, &two)?);

    println!("\nOne copy alone:");
    println!("  {}", guard(&two, "tower/3.look").unwrap_err());

    println!("\nThe ring is split:");
    let done = split(&two, "tower")?;
    let new = ["objects", "groups"].map(|key| (key, done.scene[key].clone()));
    store.set(&new, &options, &hook)?;
    println!(
        "  {} names, such as {} -> {}",
        done.names.len(),
        done.names[2].0,
        done.names[2].1
    );
    let rev = store.rev()?;
    store.undo(None, &options, &hook)?;
    println!(
        "  revision {rev}; one undo later the scene is as before: {}",
        store.load()?.1 == two
    );
    old_stones(false)
}

/// Another seed makes the table old; it is made anew; one undo brings the old stones back.
fn old_stones(draw: bool) -> Result<(), Box<dyn std::error::Error>> {
    println!("\nA wall of stones, made by stones.py:");
    let folder = tempfile::tempdir()?;
    std::fs::write(folder.path().join("stones.py"), include_str!("stones.py"))?;
    let scene = json!({
        "schema": "rendom.scene/1", "name": "wall", "frame": [1920, 1080], "seed": 11,
        "objects": [
            {"name": "ground", "class": "stage", "size": [60, 60, 1], "at": [0, 0, -0.5], "look": "slate"},
            {"name": "wall", "class": "wall", "size": [12, 1, 6], "on": "ground", "look": "honey", "build":
                {"kind": "pieces", "table": {"made_by": {"script": "stones.py", "with": {"seed": 1, "courses": 6}}}}}],
        "looks": {"slate": {"kind": "material.slate"}, "honey": {"kind": "material.honey"},
            "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [3, 2.8, 2.5]}}},
        "shots": [{"name": "near", "from": 0, "to": 4, "camera": {"pos": [3, -18, 5], "target": [0, 0, 2.5], "vfov": 34, "focus": 18}}]
    });
    let store = SceneStore::create(folder.path().join("scene.json"), scene, &NoopHook)?;
    let (options, hook) = (MutateOptions::default(), NoopHook);
    let solve = || -> Result<Scene, Box<dyn std::error::Error>> {
        let unfolded = unfold_value(&store.load()?.1)?.in_folder(folder.path());
        Ok(unfolded.solve(&Strikes::default())?.scene)
    };
    let make = || -> Result<(), Box<dyn std::error::Error>> {
        println!("  {}", solve().expect_err("the table is old"));
        let made = plan("scene.json", &store.load()?.1, folder.path(), &[])?.run("python")?;
        store.set(&[("tables", made.scene["tables"].clone())], &options, &hook)?;
        println!("  made {}", made.files[0].0);
        Ok(())
    };
    make()?;
    let (rev, first) = (store.rev()?, solve()?);
    store.set(
        &[("wall.build.table.made_by.with.seed", json!(2))],
        &options,
        &hook,
    )?;
    make()?;
    let second = solve()?;
    store.undo(Some(rev), &options, &hook)?;
    let third = solve()?;
    println!(
        "  other stones: {}; after the undo the old ones: {}",
        first != second,
        first == third
    );
    if draw {
        let drawn = pictures(&[&first, &second, &third])?;
        println!(
            "  frames: other stones {}, after the undo the same {}",
            drawn[0] != drawn[1],
            drawn[0] == drawn[2]
        );
        assert!(
            drawn[0] != drawn[1] && drawn[0] == drawn[2],
            "the undo has changed the picture"
        );
    }
    Ok(())
}

fn plain(scene: &Value) -> Result<Scene, Error> {
    let strikes = Strikes::default();
    let unfolded = unfold_value(scene)?;
    let solved = unfolded.solve(&strikes)?;
    match unfolded.check(&solved, &strikes).into_error() {
        Some(error) => Err(error),
        None => Ok(solved.scene),
    }
}

fn say(changes: &Changes) {
    for part in &changes.parts {
        println!(
            "  part {}: changed {:?}, same {:?}",
            part.part, part.changed, part.same
        );
    }
    for own in &changes.own {
        println!(
            "  {} alone, by {:?}: {:?}",
            own.object, own.keys, own.members
        );
    }
}

/// Draws both scenes and compares the finished pictures. The layer of ids differs: names have.
fn frames(before: &Scene, after: &Scene) -> Result<(), Box<dyn std::error::Error>> {
    // The same scene without the seeds that the split has written down: it must look different, or
    // the comparison would say nothing.
    let mut bare = after.clone();
    for object in &mut bare.objects {
        object.build = Default::default();
    }
    let drawn = pictures(&[before, after, &bare])?;
    let differ = |i: usize| {
        drawn[0]
            .iter()
            .zip(&drawn[i])
            .filter(|(a, b)| a != b)
            .count()
    };
    println!(
        "{} bytes. Different after the split: {}; with the seeds taken away: {}",
        drawn[0].len(),
        differ(1),
        differ(2)
    );
    assert!(differ(1) == 0, "the split has changed the picture");
    assert!(differ(2) > 0, "the picture does not show the seeds");
    Ok(())
}

/// The first frame of each scene, as bytes.
fn pictures(scenes: &[&Scene]) -> Result<Vec<Vec<u8>>, Box<dyn std::error::Error>> {
    use rendom_render::{Film, Quality, Renderer};
    let time = FilmTime::read("time.json", TIME)?;
    let mut quality = Quality::named("draft")?;
    quality.size = [960, 540];
    let gpu = rendom_gpu::Device::new(rendom_gpu::DeviceOptions::default())?;
    let draw = |scene: &Scene| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let folder = std::path::Path::new(".");
        let film = Film {
            scene,
            time: &time,
            folder,
            rows: None,
        };
        let mut renderer = Renderer::new(&gpu, film, &quality)?;
        let started = renderer.start(0)?;
        Ok(renderer.finish(started)?.picture.pixels().to_le_bytes())
    };
    scenes.iter().map(|scene| draw(scene)).collect()
}
