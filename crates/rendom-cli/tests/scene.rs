//! A scene changed by commands alone, by one writer and by two. No card is needed here.

#[path = "shell/mod.rs"]
mod shell;

use serde_json::{Value, json};
use shell::{split_cmd, wav};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::TempDir;

struct Film {
    folder: TempDir,
}

fn rendom(folder: &Path, line: &str) -> (i32, Value) {
    let program = env!("CARGO_BIN_EXE_rendom");
    let out = Command::new(program).args(split_cmd(line)).current_dir(folder).output().unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let answer = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{line}: {e}: {text}"));
    (out.status.code().unwrap(), answer)
}

/// The blocks of one kind in a document.
fn blocks(document: &str, fence: &str) -> Vec<String> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/").to_owned() + document;
    let text = std::fs::read_to_string(path).unwrap().replace("\r\n", "\n");
    let fence = format!("```{fence}\n");
    let parts = text.split(&fence).skip(1);
    parts.map(|part| part.split("```").next().unwrap().to_owned()).collect()
}

fn workflow_block(schema: &str) -> String {
    let all = blocks("AGENT_WORKFLOW.md", "json");
    all.into_iter().find(|block| block.contains(schema)).unwrap()
}

impl Film {
    fn empty() -> Self {
        Self { folder: TempDir::new().unwrap() }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.folder.path().join(name)
    }

    fn write(&self, name: &str, bytes: impl AsRef<[u8]>) {
        std::fs::write(self.path(name), bytes).unwrap();
    }

    fn read(&self, name: &str) -> String {
        std::fs::read_to_string(self.path(name)).unwrap()
    }

    fn ok(&self, line: &str) -> Value {
        let (code, answer) = rendom(self.folder.path(), line);
        assert_eq!((code, &answer["ok"]), (0, &json!(true)), "{line}\n{answer}");
        answer
    }

    fn all(&self, lines: &[&str]) {
        lines.iter().for_each(|line| drop(self.ok(line)));
    }

    /// The error, with a next step.
    fn refused(&self, line: &str, exit: i32, code: &str) -> Value {
        let (given, answer) = rendom(self.folder.path(), line);
        let error = &answer["error"];
        assert_eq!((given, &error["code"]), (exit, &json!(code)), "{line}\n{answer}");
        assert!(error["next"].as_str().is_some_and(|next| next.len() > 5), "{line}\n{answer}");
        error.clone()
    }

    /// Three towers from one part, one of them in a row.
    fn castle() -> Self {
        let film = Self::empty();
        film.all(&include_str!("data/castle.txt").lines().collect::<Vec<_>>());
        film
    }

    /// The film of the document: the castle model with its clock.
    fn model() -> Self {
        let film = Self::empty();
        film.write("castle.json", workflow_block("rendom.scene/1"));
        film.write("clock.json", workflow_block("rendom.clock/1"));
        film.ok("scene new castle.json --by anna");
        film
    }

    /// Two boxes on a floor, and times.
    fn boxes() -> Self {
        let film = Self::empty();
        film.write("scene.json", include_str!("data/boxes.scene.json"));
        film.write("time.json", include_str!("data/boxes.time.json"));
        film
    }

    /// A voice of two lines, the first with a second and a much longer third take.
    fn voice() -> Self {
        let film = Self::boxes();
        std::fs::create_dir(film.path("takes")).unwrap();
        film.take("a1_t1", "Tall tower", 0.1);
        film.take("a2_t1", "Come down", 0.1);
        film.take("a1_t2", "Tall tower", 0.12);
        film.take("a1_t3", "Tall tower", 0.3);
        film.write("lines.json", r#"[[0.5, "a1", "Tall tower"], [2.0, "a2", "Come down"]]"#);
        film.ok("clock import lines.json takes --end 5 --by anna");
        film
    }

    /// A take in which every letter lasts so many seconds.
    fn take(&self, name: &str, text: &str, letter: f64) {
        let letters: Vec<String> = text.chars().map(String::from).collect();
        let times = |shift: usize| (0..letters.len()).map(|i| (i + shift) as f64 * letter).collect::<Vec<_>>();
        let words = json!({"characters": letters, "character_start_times_seconds": times(0), "character_end_times_seconds": times(1)});
        self.write(&format!("takes/{name}.json"), words.to_string());
        self.write(&format!("takes/{name}.wav"), wav(letters.len() as f64 * letter));
    }
}

fn next(answer: &Value) -> &str {
    answer["next"][0].as_str().unwrap()
}

/// The object with this name in a list of an answer.
fn entry<'a>(list: &'a Value, name: &str) -> &'a Value {
    let found = list.as_array().unwrap().iter().find(|one| one["name"] == name || one["what"] == name);
    found.unwrap_or_else(|| panic!("no {name} in {list}"))
}

/// Every key of the example is in the answer, with a value of the same kind.
fn same_form(answer: &Value, example: &Value, path: &str) {
    match (answer, example) {
        (Value::Object(answer), Value::Object(example)) => {
            for (key, value) in example {
                let own = answer.get(key).unwrap_or_else(|| panic!("no {path}.{key} in {answer:?}"));
                same_form(own, value, &format!("{path}.{key}"));
            }
        }
        (Value::Array(answer), Value::Array(example)) => {
            assert!(example.is_empty() || !answer.is_empty(), "{path} is empty");
            for (i, example) in example.iter().enumerate() {
                let same = answer.iter().find(|one| {
                    ["name", "what"].iter().any(|key| one.get(key).is_some() && one.get(key) == example.get(key))
                });
                same_form(same.unwrap_or(&answer[i.min(answer.len() - 1)]), example, path);
            }
        }
        (answer, example) => {
            let kind = |value: &Value| (value.is_string(), value.is_number(), value.is_boolean(), value.is_null());
            assert_eq!(kind(answer), kind(example), "{path}: {answer} is not of the form {example}");
        }
    }
}

#[test]
fn the_examples_of_the_document_have_the_form_of_the_answers() {
    let film = Film::model();
    std::fs::create_dir(film.path("takes")).unwrap();
    film.take("a08_t2", "By film six, the story needs one tall tower. So two old ones come down.", 0.09);
    film.ok("scene set person.screen.x 108 --by anna");
    let commands = [
        ("camera solve", "camera solve model_shot"),
        ("probe", "probe"),
        ("scene show", "scene show"),
        ("scene set", "scene set person.screen.x 82 --by anna --dry-run"),
        ("clock retake", "clock retake a08 takes/a08_t2 --by anna"),
    ];
    let mut seen = BTreeSet::new();
    for block in blocks("AGENT_WORKFLOW.md", "json") {
        let Some(example) = serde_json::from_str::<Value>(&block).ok().filter(|one| !one["ok"].is_null()) else {
            continue;
        };
        let name = example["command"].as_str().unwrap();
        let Some((name, line)) = commands.iter().find(|(command, _)| *command == name) else {
            // The film check has its own tests; the others are marked as still to come.
            assert!(["variant new", "compare", "film check"].contains(&name), "{name}");
            continue;
        };
        let (_, answer) = rendom(film.folder.path(), line);
        assert_eq!((&answer["ok"], &answer["command"]), (&example["ok"], &example["command"]), "{answer}");
        same_form(&answer, &example, name);
        assert_eq!(answer["error"]["code"], example["error"]["code"]);
        seen.insert(*name);
    }
    assert_eq!(seen.len(), commands.len(), "{seen:?}");
}

#[test]
fn a_person_out_of_the_picture_is_found_and_brought_back_by_the_command_of_the_answer() {
    let film = Film::model();
    assert_eq!(film.ok("scene check")["data"]["failed"], 0);
    let shown = film.ok("scene show");
    assert_eq!(entry(&shown["data"]["objects"], "main_tower")["real"], json!([38.4, 38.4, 240.0]));
    assert_eq!(film.ok("scene show person")["data"]["written"]["class"], "person");
    let wishes = film.ok("camera solve model_shot")["data"]["wishes"].clone();
    assert!(wishes.as_array().unwrap().iter().all(|wish| {
        (wish["asked"].as_f64().unwrap() - wish["got"].as_f64().unwrap()).abs() < 0.1
    }), "{wishes}");
    assert_eq!(film.ok("probe")["data"]["person"]["in_frame"], "yes");

    film.ok("scene set person.screen.x 108 --by anna");
    let lost = film.ok("probe");
    assert_eq!(lost["data"]["person"]["in_frame"], "no");
    // Word for word, with the own name for NAME: first the dry run, then what that one answers.
    let line = next(&lost).replace("NAME", "ben");
    let dry = film.ok(&line);
    assert_eq!(dry["data"]["dry_run"], true, "{line}");
    assert_eq!(film.ok("probe")["data"]["person"]["in_frame"], "no");
    film.ok(next(&dry));
    assert_eq!(film.ok("probe")["data"]["person"]["in_frame"], "yes");
}

#[test]
fn a_part_names_all_its_copies_and_a_knob_only_one() {
    let film = Film::castle();
    let all = ["main", "west", "back/1", "back/2", "back/3"];
    let part = film.ok("scene set parts.tower.objects.wall.look earth --by anna");
    assert_eq!(part["data"]["reached"][0]["copies"], json!(all));
    // Two have a roof of their own.
    let default = film.ok("scene set parts.tower.with.roof.default 9 --by anna");
    let reached = &default["data"]["reached"][0];
    assert_eq!((&reached["copies"], &reached["stay_as_they_were"]), (&json!(["back/1", "back/2", "back/3"]), &json!(["main", "west"])));
    assert_eq!(entry(&default["data"]["moved"], "back")["because"], "parts.tower.with.roof.default");
    let one = film.ok("scene set west.with.roof 6 --by anna");
    assert_eq!(one["data"]["reached"], json!([{"object": "west", "keys": ["with.roof"], "copies": ["west"]}]));

    for line in ["scene set back/3.look earth --by anna", "scene move back/3 1 0 0 --by anna", "scene rm back/3_wall --by anna"] {
        let error = film.refused(line, 6, "part.member");
        let next = error["next"].as_str().unwrap();
        assert!(["(1)", "(2)", "(3)", "scene split --by anna back"].iter().all(|way| next.contains(way)), "{next}");
    }

    let before = film.read("scene.json");
    let split = film.ok("scene split back --all --by anna");
    assert_eq!(split["data"]["moved"], json!([]), "the picture stays");
    assert_ne!(film.read("scene.json"), before);
    film.ok("scene set back_2_roof.look earth --by anna");
    film.ok(&format!("scene undo --to {} --by anna", split["data"]["previous_rev"]));
    assert_eq!(film.read("scene.json"), before);
}

#[test]
fn a_row_of_a_part_is_split_in_two_steps_and_nothing_moves() {
    let film = Film::castle();
    film.ok("scene add flag class=wall size=[1,1,3] on=back/2_roof look=stone --by anna");
    let place = |name: &str| {
        let shown = film.ok(&format!("scene show {name}"))["data"]["objects"][0].clone();
        (shown["at"].clone(), shown["size"].clone())
    };
    let (copy, flag) = (place("back/2_roof"), place("flag"));
    let before = film.read("scene.json");

    let first = film.ok("scene split back --by anna");
    assert_eq!(first["data"]["moved"], json!([]), "{first}");
    assert_eq!(first["data"]["new_names"]["back/2_roof"], "back_2/roof");
    assert_eq!(film.ok("scene show back_2")["data"]["written"]["part"], "tower");
    assert_eq!((place("back_2/roof"), place("flag")), (copy.clone(), flag));
    // Each copy is a tower for itself now, and all of them still follow the part.
    film.ok("scene swap back_1 back_3 --by anna");
    let knob = film.ok("scene set back_2.with.roof 11 --by anna");
    assert_eq!(knob["data"]["reached"][0]["copies"], json!(["back_2"]));
    let part = film.ok("scene set parts.tower.objects.wall.look earth --by anna");
    assert_eq!(part["data"]["reached"][0]["copies"].as_array().unwrap().len(), 5);

    let second = film.ok("scene split back_2 --by anna");
    assert_eq!(second["data"]["moved"], json!([]), "{second}");
    assert_eq!(film.ok("scene show flag")["data"]["written"]["on"], "back_2_roof");
    film.ok(&format!("scene undo --to {} --by anna", first["data"]["previous_rev"]));
    assert_eq!(film.read("scene.json"), before);
}

#[test]
fn a_thing_cut_by_the_edge_is_told_and_the_named_height_fits() {
    let film = Film::castle();
    film.ok("scene repeat back --count 3 --along x --gap 25 --by anna");
    film.ok("scene add all 'members=[\"main\",\"west\",\"back\"]' --by anna");
    film.ok("scene set s1.camera '{\"eye_z\":20,\"vfov\":34,\"want\":{\"all\":{\"height\":60,\"x\":50}}}' --by anna");
    let solved = film.ok("camera solve s1");
    let cut = &solved["data"]["cut_by_the_edge"][0];
    assert_eq!((&cut["thing"], &cut["sides"]), (&json!("all"), &json!(["left", "right"])), "{solved}");
    // `probe` names the same change of the wish, not a move of nothing.
    let probed = film.ok("probe all");
    assert_eq!(next(&probed), next(&solved));
    let line = next(&probed).replace("NAME", "anna").replace(" --dry-run", "");
    assert!(line.contains("s1.camera.want.all.height"), "{line}");
    film.ok(&line);
    assert_eq!(film.ok("camera solve s1")["data"]["cut_by_the_edge"], Value::Null);
    assert_eq!(film.ok("probe all")["data"]["all"]["in_frame"], "yes");

    // From the side: above zero the camera stands to the right.
    let turned = film.ok("scene set s1.camera.round 35 --by anna");
    assert!(turned["data"]["cameras_moved"][0]["pos"][1][0].as_f64().unwrap() > 10.0, "{turned}");
    let error = film.refused("scene set s1.camera.angle 25 --by anna", 6, "scene.unknown_key");
    assert!(error["message"].as_str().unwrap().contains("nearest: round"), "{error}");

    // The box of a row in the picture is that of all its copies.
    let all = &turned["data"]["on_screen"];
    let row = entry(all, "back")["screen"][1].clone();
    let probed = film.ok("probe back")["data"]["back"]["screen"].clone();
    for side in ["x0", "x1"] {
        assert!((row[side].as_f64().unwrap() - probed[side].as_f64().unwrap()).abs() < 0.2, "{row} {probed}");
    }
}

#[test]
fn a_look_that_nobody_described_is_a_warning_with_the_nearest_name() {
    let film = Film::boxes();
    let changed = film.ok("scene set cube.look ston --by anna");
    let warnings = changed["data"]["check"]["warnings"].as_array().unwrap();
    let warning = warnings.iter().find(|one| one["code"] == "look.not_described").unwrap();
    let next = warning["next"].as_str().unwrap();
    assert!(next.contains("cube.look stone") && warning["message"].as_str().unwrap().contains("ston"), "{warning}");
    let told = || film.ok("scene check")["data"]["warnings"].to_string().contains("look.not_described");
    assert!(told());
    film.ok("scene set looks.ston.kind material.slate --by anna");
    assert!(!told());
}

#[test]
fn lines_without_quoting_come_from_a_file_or_a_pipe_and_a_closed_pipe_ends_quietly() {
    use std::io::{Read, Write};
    use std::process::Stdio;
    let film = Film::boxes();
    // As an old PowerShell writes a file: 16 bits for each letter.
    let line = "set looks.dark {\"kind\": \"material.plain\", \"values\": {\"roughness\": 0.9}}\r\n";
    let wide = [0xfeff].into_iter().chain(line.encode_utf16()).flat_map(u16::to_le_bytes);
    film.write("lines.txt", wide.collect::<Vec<u8>>());
    film.ok("scene apply lines.txt --by anna");

    let start = |words: &[&str]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_rendom"));
        command.args(words).current_dir(film.folder.path());
        command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap()
    };
    let mut piped = start(&["scene", "apply", "-", "--by", "anna"]);
    piped.stdin.take().unwrap().write_all(b"set cube.look dark\n").unwrap();
    assert!(piped.wait().unwrap().success());
    assert_eq!(film.ok("scene show cube")["data"]["written"]["look"], "dark");

    let mut cut = start(&["help"]);
    drop(cut.stdout.take());
    let mut said = String::new();
    cut.stderr.take().unwrap().read_to_string(&mut said).unwrap();
    assert_eq!((cut.wait().unwrap().code(), said.as_str()), (Some(0), ""));
}

#[test]
fn what_moved_with_a_change_is_told_with_old_and_new() {
    let film = Film::castle();
    let wider = film.ok("scene set main.size.x 16 --by anna");
    let moved = &wider["data"]["moved"];
    assert_eq!(entry(moved, "main")["size"], json!([[12.0, 12.0, 40.0], [16.0, 12.0, 40.0]]));
    let west = entry(moved, "west");
    assert_eq!((&west["because"], &west["place"][0][0], &west["place"][1][0]), (&json!("left_of main"), &json!(-13.0), &json!(-15.0)));
    let swapped = film.ok("scene swap main west --by anna");
    assert_eq!(entry(&swapped["data"]["moved"], "main")["place"][1][0], -15.0);
    // The neighbour behind stays behind that place.
    assert!(film.read("scene.json").contains("\"behind\": \"west\""), "{}", film.read("scene.json"));
    let group = film.ok("scene add towers 'members=[\"main\",\"west\"]' --by anna");
    assert_eq!(group["data"]["changed"][0]["what"], "towers");
    let larger = film.ok("scene scale towers 5/4 --by anna");
    assert_eq!(entry(&larger["data"]["moved"], "west")["size"][1], json!([10.0, 10.0, 31.25]));
}

#[test]
fn a_camera_that_a_change_moves_is_told_and_so_is_a_wish_that_hides_a_new_size() {
    let film = Film::model();
    let made = film.ok("scene scale castle 4/3 --by anna");
    let camera = &made["data"]["cameras_moved"][0];
    assert_eq!(camera["shot"], "model_shot");
    let y = |i: usize| camera["pos"][i][1].as_f64().unwrap();
    assert!((y(0) + 56.22).abs() < 0.01 && (y(1) + 76.29).abs() < 0.01, "{camera}");
    let note = made["data"]["wishes_kept"][0].as_str().unwrap();
    assert!(note.contains("1.333 times") && note.contains("castle.height 32"), "{note}");

    // The command of the note shows the new size, and brings the camera nearly back.
    let line = &note[note.find("rendom scene set").unwrap()..];
    let wish = film.ok(line);
    assert_eq!(wish["data"]["changed"][0]["what"], "model_shot.camera.want.castle.height");
    assert_eq!(wish["data"]["wishes_kept"], Value::Null, "{wish}");
    let castle = film.ok("probe castle")["data"]["castle"]["screen"].clone();
    let high = castle["y1"].as_f64().unwrap() - castle["y0"].as_f64().unwrap();
    assert!((high - 42.7).abs() < 0.2, "{castle}");

    // Nothing is said where no camera moves.
    let person = film.ok("scene set person.screen.x 72 --by anna");
    assert_eq!((&person["data"]["cameras_moved"], &person["data"]["wishes_kept"]), (&Value::Null, &Value::Null));
}

/// Every command with `--by`, one that changes something, on the castle or on the voice.
const CHANGES: &[(&str, bool)] = &[
    ("scene new --name other --scene other.json", false),
    ("scene set main.yaw 10", false),
    ("scene add lamp class=free size=[1,1,2] size_reason=small on=ground right_of=main gap=30 look=stone", false),
    ("scene rm back", false),
    ("scene copy west far left_of=west gap=2", false),
    ("scene move west -1 0 0", true),
    ("scene swap main west", true),
    ("scene rename west left_tower", false),
    ("scene scale west 1.1", true),
    ("scene repeat west --count 2 --along x --gap 1", false),
    ("scene split back", false),
    ("scene apply \"move west -1 0 0\" \"set main.yaw 10\"", true),
    ("scene hold west", false),
    ("scene release main", false),
    ("scene lock west --why approved", false),
    ("scene unlock keep", false),
    ("scene undo", true),
    ("scene letters add title text=Oak height=0.5 at=[0,-9,20] hangs=air", false),
    ("scene mesh add rock stone.glb height=0.5 at=[0,-9,20] hangs=air", false),
    ("scene letters set title text=Elm", false),
    ("scene motion add west arrival land=1.0 flight=0.6 from=[12,0,12]", false),
    ("scene motion set west.fly.flight 0.5", false),
    ("scene motion rm west", false),
    ("scene motion keys cube \"0s at=1,0,0.5 ; 1s at=2,0,0.5\"", false),
    ("scene motion move cube 1 +0.25s", true),
    ("scene motion stretch cube 0..1 1.5", true),
    ("scene motion copy cube 0 --to 3s", false),
    ("scene motion delete cube 0", true),
    ("clock import lines2.json takes", false),
    ("clock set flash --on \"a1:tower\"", false),
    ("clock set a2 --start 2.5", false),
    ("clock retake a1 takes/a1_t2", false),
    ("variant keep alt", false),
    ("screen ground still.png", false),
    ("compose choose 1 --from views.png", false),
];

/// All files of the film with their bytes, histories included.
fn files(folder: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut found = Vec::new();
    let mut folders = vec![folder.to_owned()];
    while let Some(folder) = folders.pop() {
        for one in std::fs::read_dir(folder).unwrap().map(|one| one.unwrap().path()) {
            match one.is_dir() {
                true => folders.push(one),
                false => found.push((one.clone(), std::fs::read(&one).unwrap())),
            }
        }
    }
    found.sort();
    found
}

#[test]
fn every_change_needs_a_name_has_a_dry_run_and_changes_nothing_when_said_twice() {
    // No command that changes something is left out here.
    let (_, listed) = rendom(Path::new("."), "guide list commands --json");
    let listed = listed["data"]["items"].as_array().unwrap().iter();
    let changing = listed.filter(|one| one["usage"].as_str().unwrap().contains("--by NAME [--base-rev"));
    let changing: BTreeSet<&str> = changing.map(|one| one["name"].as_str().unwrap()).collect();
    let tried = CHANGES.iter().map(|(line, _)| changing.iter().copied().find(|name| format!("{line} ").starts_with(&format!("{name} "))));
    // `scene new` begins a history and has nothing to be based on.
    let mut tried: BTreeSet<&str> = tried.flatten().collect();
    tried.remove("scene new");
    let expected: BTreeSet<&str> = changing.iter().copied().filter(|name| *name != "scene new").collect();
    assert_eq!(tried, expected);
    assert!(expected.len() >= 18, "{expected:?}");

    for (line, is_step) in CHANGES {
        let of_keys = |verb: &str| line.starts_with(&format!("scene motion {verb} "));
        let film = if line.starts_with("clock") {
            Film::voice()
        } else if ["keys", "move", "stretch", "copy", "delete"].into_iter().any(of_keys) {
            Film::boxes()
        } else {
            Film::castle()
        };
        film.write("lines2.json", r#"[[0.5, "a1", "Tall tower"]]"#);
        if line.starts_with("screen ") {
            let size = rendom_image::Extent2D::new(9, 16).unwrap();
            let (format, colours) = (rendom_image::PixelFormat::Rgb8, rendom_image::ColorSpace::Srgb);
            let image = rendom_image::Image::from_u8(size, format, colours, vec![90; 9 * 16 * 3]).unwrap();
            rendom_output::write_png(&film.folder.path().join("still.png"), &image, Default::default()).unwrap();
        }
        if line.starts_with("variant ") {
            film.ok("variant new alt --set main.yaw 18");
        }
        if line.starts_with("scene motion set ") || line.starts_with("scene motion rm ") {
            film.ok("scene motion add west arrival land=1.0 flight=0.6 from=[12,0,12] --by anna");
        }
        if of_keys("keys") {
            // The history of this film begins with its first change.
            film.ok("scene set cube.yaw 3 --by anna");
        }
        if ["move", "stretch", "copy", "delete"].into_iter().any(of_keys) {
            film.ok("scene motion keys cube \"0s at=1,0,0.5 ; 1s at=2,0,0.5 ; 2s at=1,0,0.5\" --by anna");
        }
        if line.starts_with("compose ") {
            // What `compose find` leaves beside its sheet.
            let view = json!({"number": 1, "mode": "camera", "is_outsider": false, "warnings": [], "summary_line": "low, to the left",
                "camera": {"pos": [5.0, -70.0, 2.2], "target": [0.0, 0.0, 6.0], "vfov": 32.0, "focus": 70.0, "aperture": 0.0, "shift": [0.0, 0.0]},
                "light": {"name": "scene", "rel_azimuth_deg": 0.0, "elevation_deg": 35.0, "direction": [-0.5, -0.6, 0.62], "colour": [1.0, 0.93, 0.84],
                    "strength_scale": 1.0, "rim_strength": null, "sky_tint": null, "side_score": 0.5, "warmth": 0.16},
                "features": {"subject_x": 38.0, "subject_y": 48.0, "subject_height": 54.0, "subject_area": 0.12, "horizon_y": 62.0,
                    "dark_share": 0.35, "mid_share": 0.4, "light_share": 0.25, "luma_range": 0.62, "focus_luma_delta": 0.18,
                    "focus_contrast_ratio": 1.2, "rim_contrast": 0.15, "silhouette_contrast": 0.28, "colour_delta": 0.08,
                    "balance_x": 46.0, "balance_y": 54.0, "rest_share": 0.72, "sky_share": 0.45, "near_to_far_luma_step": 0.2,
                    "depth_layers": 3, "overlap_edges": 0.05, "leading_convergence": 0.4, "frame_in_frame_sides": 0, "warnings": 0,
                    "hard_warnings": 0, "eye_z_rel": 0.25, "vfov": 32.0, "round_deg": 24.0, "light_preset": "scene", "light_side": 0.5,
                    "light_elevation": 35.0, "light_warmth": 0.16}});
            let shot = film.ok("scene show")["data"]["shots"][0]["name"].as_str().unwrap_or("s1").to_owned();
            let session = json!({"schema": "rendom.compose_session/1", "scene": "scene.json", "shot": shot, "subject": "main", "mood": "any",
                "mode": "camera", "seed": 42, "frame": 0, "light_search": false, "sheet_png": "views.png", "candidates": [view]});
            film.write("views.compose.json", &session.to_string());
        }
        if line.starts_with("scene mesh ") {
            std::fs::write(film.path("stone.glb"), include_bytes!("../../../tests/fixtures/mesh/stone.glb")).unwrap();
        }
        if line.starts_with("scene letters set ") {
            film.ok("scene letters add title text=Oak height=0.5 at=[0,-9,20] hangs=air --by anna");
        }
        let folder = film.folder.path();
        let start = files(folder);

        let error = film.refused(line, 2, "cli.no_name");
        assert!(error["next"].as_str().unwrap().contains("--by"), "{error}");
        let line = &format!("{line} --by anna");
        let dry = film.ok(&format!("{line} --dry-run"));
        assert_eq!(dry["data"]["dry_run"], true, "{line}");
        assert!(files(folder) == start, "a dry run has written: {line}");

        let idle = dry["data"]["noop"] == true;
        if !line.starts_with("scene new") && !idle {
            film.refused(&format!("{line} --expect-rev 77"), 4, "scene.rev_conflict");
            assert!(files(folder) == start, "{line}");
            assert!(next(&dry).starts_with("rendom ") && !next(&dry).contains("--dry-run"), "{dry}");
        }

        // What the dry run names as next is the command itself.
        let made = film.ok(if idle { line } else { next(&dry) });
        assert_eq!((&made["data"]["dry_run"], &made["data"]["noop"]), (&json!(false), &json!(idle)), "{line}\n{made}");
        let after = files(folder);
        assert!((after == start) == idle, "{line}");
        let twice = film.ok(line);
        assert_eq!(twice["data"]["noop"], true, "{line}\n{twice}");
        assert!(files(folder) == after, "the second time has written: {line}");
        if *is_step {
            // Nobody may believe that something has moved.
            assert_eq!(twice["data"]["already_made_in"], made["data"]["rev"], "{twice}");
            assert_eq!(twice["data"]["moved"], json!([]));
            assert!(next(&twice).ends_with("--again"), "{twice}");
            let again = film.ok(next(&twice));
            assert_eq!(again["data"]["noop"], false, "{again}");
            assert_eq!(again["data"]["rev"], made["data"]["rev"].as_u64().unwrap() + 1);
        }
    }
}

#[test]
fn two_writers_on_one_base_keep_both_changes_or_get_a_conflict_with_names() {
    let film = Film::castle();
    let rev = film.ok("scene show")["data"]["rev"].as_u64().unwrap();
    film.ok(&format!("scene set main.yaw 10 west.gap 4 --base-rev {rev} --by anna"));
    film.ok(&format!("scene set main.size [12,12,44] --base-rev {rev} --by ben"));
    let text = film.ok("scene show main")["data"]["written"].clone();
    assert_eq!((&text["yaw"], &text["size"][2]), (&json!(10), &json!(44)));

    let error = film.refused(&format!("scene set west.gap 6 --base-rev {rev} --by ben"), 4, "scene.conflict");
    let message = error["message"].as_str().unwrap();
    assert!(["west.gap", "anna wrote 4", &format!("revision {}", rev + 1), "you want 6"].iter().all(|part| message.contains(part)), "{message}");
    // The next step works: it shows who, and the revision it names lets the change through.
    let next = error["next"].as_str().unwrap();
    let log = film.ok(next.split(" shows ").next().unwrap());
    assert_eq!(log["data"]["revisions"][0]["by"], "anna");
    film.ok(&format!("scene set west.gap 6 {} --by ben", &next[next.find("--base-rev").unwrap()..]));

    // Also by way of a list, a move, a lines file and a removal.
    film.refused(&format!("scene set main.size.z 41 --base-rev {rev} --by carl"), 4, "scene.conflict");
    film.refused(&format!("scene move west 1 0 0 --base-rev {rev} --by carl"), 4, "scene.conflict");
    film.refused(&format!("scene apply \"set main.yaw 5\" --base-rev {rev} --by carl"), 4, "scene.conflict");
}

#[test]
fn many_writers_at_the_same_moment_lose_nothing() {
    let film = Film::castle();
    let folder = film.folder.path();
    let start = film.ok("scene show")["data"]["rev"].as_u64().unwrap();
    let writers = ["anna", "ben", "carl", "dora"];
    std::thread::scope(|threads| {
        for (i, by) in writers.into_iter().enumerate() {
            threads.spawn(move || {
                // The last two go a way that is made from the present scene and has to be made anew.
                for step in 1..=5 {
                    let line = match i {
                        0 => format!("scene set main.yaw {step} --by {by}"),
                        1 => format!("scene set west.gap {} --by {by}", 3 + step),
                        2 => format!("scene set parts.tower.with.roof.default {} --by {by}", 5 + step),
                        _ => format!("scene set s1.camera.0.vfov {} --by {by}", 40 + step),
                    };
                    let (code, answer) = rendom(folder, &line);
                    assert_eq!(code, 0, "{line}\n{answer}");
                }
            });
        }
    });
    let scene: Value = serde_json::from_str(&film.read("scene.json")).unwrap();
    assert_eq!(entry(&scene["objects"], "main")["yaw"], 5);
    assert_eq!(entry(&scene["objects"], "west")["gap"], 8);
    assert_eq!(scene["parts"]["tower"]["with"]["roof"]["default"], 10);
    assert_eq!(scene["shots"][0]["camera"][0]["vfov"], 45);
    let log = film.ok(&format!("scene log --since {start}"));
    let revisions = log["data"]["revisions"].as_array().unwrap();
    assert_eq!(revisions.len(), 20);
    assert!(writers.iter().all(|by| revisions.iter().filter(|one| one["by"] == *by).count() == 5));
}

#[test]
fn a_hold_is_respected_by_the_other_also_through_the_neighbour() {
    let film = Film::castle();
    let held = film.ok("scene hold west --why \"finding its height\" --by anna");
    assert_eq!(held["data"]["held"], json!([{"what": "west", "by": "anna", "why": "finding its height"}]));
    for line in ["scene set west.yaw 5", "scene set main.size.x 20", "scene rm west", "scene hold west", "scene release west"] {
        let error = film.refused(&format!("{line} --by ben"), 6, "scene.held");
        assert!(error["message"].as_str().unwrap().contains("anna"), "{error}");
        assert!(error["next"].as_str().unwrap().contains("scene release --by anna west"), "{error}");
    }
    film.all(&["scene set west.yaw 5 --by anna", "scene set main.look earth --by ben"]);
    film.ok(next(&held));
    film.ok("scene set west.yaw 7 --by ben");
}

#[test]
fn the_log_has_the_names_and_an_undo_takes_from_others_only_with_their_names() {
    let film = Film::castle();
    let before = film.read("scene.json");
    let rev = film.ok("scene show")["data"]["rev"].as_u64().unwrap();
    film.all(&["scene set main.yaw 10 --by anna", "scene move west -2 0 0 --by ben"]);

    let log = film.ok(&format!("scene log --since {rev}"));
    let of = |i: usize| &log["data"]["revisions"][i];
    assert_eq!((&of(0)["by"], &of(0)["command"], &of(0)["changed"]), (&json!("anna"), &json!("set main.yaw 10"), &json!(["added main.yaw = 10"])));
    assert_eq!((&of(1)["by"], &of(1)["command"], &of(1)["changed"]), (&json!("ben"), &json!("move west -2 0 0"), &json!(["changed west.gap from 3 to 5"])));
    assert_eq!(film.ok(&format!("scene diff {rev} {}", rev + 2))["data"]["changed"].as_array().unwrap().len(), 2);

    let error = film.refused(&format!("scene undo --to {rev} --by anna"), 4, "scene.undo_others");
    assert!(error["message"].as_str().unwrap().contains("west.gap (ben"), "{error}");
    let next = error["next"].as_str().unwrap();
    let line = &next[next.find("rendom scene undo").unwrap()..];
    assert!(line.contains("--including ben"), "{line}");
    film.ok(line);
    assert_eq!(film.read("scene.json"), before);
}

#[test]
fn a_broken_file_comes_back_by_the_command_of_the_error_and_its_text_is_kept() {
    let film = Film::castle();
    let good = film.read("scene.json");
    let broken = &good[..good.len() / 2];
    film.write("scene.json", broken);
    let error = film.refused("scene set main.yaw 3 --by ben", 5, "scene.invalid_json");
    let next = error["next"].as_str().unwrap();
    let undone = film.ok(&next[next.find("rendom scene undo").unwrap()..]);
    assert_eq!(film.read("scene.json"), good);
    let kept = undone["data"]["broken_text_kept_in"].as_str().unwrap();
    assert_eq!(film.read(kept), broken);
    film.ok("scene set main.yaw 3 --by ben");
}

#[test]
fn a_change_with_its_repair_goes_through_in_one_step() {
    let film = Film::boxes();
    let error = film.refused("scene set pillar.size [0.8,0.8,1.2] --by anna", 6, "place.floating");
    let next = error["next"].as_str().unwrap();
    let dry = film.ok(next.split(" makes ").next().unwrap());
    film.ok(dry["next"][0].as_str().unwrap());
    let pillar = film.ok("scene show pillar")["data"]["written"].clone();
    assert_eq!((&pillar["at"][2], &pillar["size"][2]), (&json!(0.6), &json!(1.2)));
    // What was wrong before stands in nobody's way, and is named.
    let film = Film::boxes();
    film.write("scene.json", film.read("scene.json").replace("[-0.9, 0.5, 0.7]", "[-0.9, 0.5, 0.9]"));
    let turned = film.ok("scene set cube.yaw 10 --by anna");
    assert_eq!(turned["data"]["check"]["known_before"][0]["code"], "place.floating", "{turned}");
    film.refused("scene check", 6, "place.floating");
}

#[test]
fn a_new_size_makes_stones_old_and_the_answer_names_the_command() {
    let film = Film::boxes();
    film.write("stones.py", "def table(size, seed):\n    return {'id': ('u32', [1]), 'rest_place': ('vec3', [[0, 0, 0]]), 'full_size': ('vec3', [size])}\n");
    film.all(&[
        "scene set pillar.build '{\"kind\":\"pieces\",\"table\":{\"made_by\":{\"script\":\"stones.py\",\"with\":{\"seed\":1}}}}' --by anna",
        "table make --scene scene.json --by anna",
        "scene check",
    ]);
    let changed = film.ok("scene set pillar.size.x 0.9 --by ben");
    assert_eq!(changed["data"]["tables_old"], json!([["pillar"]]), "{changed}");
    assert!(changed["data"]["tables_old_note"].as_str().unwrap().contains("pillar"));
    film.refused("scene check", 6, "table.stale");
    film.refused("pick --at 0f --screen 50 50", 6, "table.stale");
    let make = next(&changed);
    assert!(make.starts_with("rendom table make"), "{make}");
    film.ok(make);
    film.ok("scene check");
}

#[test]
fn a_new_take_moves_the_strike_and_all_frames_are_out_of_date() {
    let film = Film::empty();
    film.write("scene.json", workflow_block("rendom.scene/1"));
    let clock = workflow_block("rendom.clock/1");
    film.write("clock.json", &clock);
    let strike = |answer: &Value, name: &str| entry(&answer["data"]["strikes"], name)["frame"].clone();
    assert_eq!(strike(&film.ok("clock show"), "tower.hit"), 1008);

    // The same words, from "story" on 125 or 600 ms later.
    let clock: Value = serde_json::from_str(&clock).unwrap();
    std::fs::create_dir(film.path("takes")).unwrap();
    for (name, later) in [("a08_t2", 0.125), ("a08_t3", 0.6)] {
        let (mut letters, mut starts, mut ends) = (Vec::new(), Vec::new(), Vec::<f64>::new());
        for (i, word) in clock["lines"][0]["words"].as_array().unwrap().iter().enumerate() {
            let at = |k: usize| word[k].as_f64().unwrap() / 48000.0 + if i >= 4 { later } else { 0.0 };
            let (text, from, to) = (word[0].as_str().unwrap(), at(1), at(2));
            if let Some(&last) = ends.last() {
                letters.push(" ".to_owned());
                starts.push(last);
                ends.push(from);
            }
            let count = text.len() as f64;
            for (k, letter) in text.chars().enumerate() {
                letters.push(letter.to_string());
                starts.push(from + (to - from) * k as f64 / count);
                ends.push(from + (to - from) * (k + 1) as f64 / count);
            }
        }
        let long = ends.last().unwrap() + 0.28;
        let words = json!({"characters": letters, "character_start_times_seconds": starts, "character_end_times_seconds": ends});
        film.write(&format!("takes/{name}.json"), words.to_string());
        film.write(&format!("takes/{name}.wav"), wav(long));
    }
    let taken = film.ok("clock retake a08 takes/a08_t2 --by anna");
    let hit = entry(&taken["data"]["bound_strikes"], "tower.hit");
    assert_eq!((&hit["old_frame"], &hit["new_frame"]), (&json!(1008), &json!(1011)));
    assert_eq!(entry(&taken["data"]["moved"], "towers.fall")["frame"], json!([1063, 1066]));
    assert!(taken["data"]["frames_out_of_date"].as_str().unwrap().contains("all 1560 frames"), "{taken}");
    assert_eq!(strike(&film.ok("clock show"), "tower.hit"), 1011);

    let error = film.refused("clock retake a08 takes/a08_t3 --by anna", 6, "clock.overrun");
    assert!(error["message"].as_str().unwrap().contains("a08 runs 140 ms into a09"), "{error}");
    let next = error["next"].as_str().unwrap();
    let rippled = film.ok(next.split(';').next().unwrap());
    assert_eq!(rippled["data"]["moved_lines"].as_array().unwrap().len(), 1, "{rippled}");
    assert_eq!(strike(&film.ok("clock show"), "tower.hit"), 1011, "a dry run");
}

#[test]
fn two_writers_of_one_clock_meet_only_on_the_same_time() {
    let film = Film::voice();
    film.ok("clock set flash --at 1 --base-rev 1 --by anna");
    film.ok("clock set cut --at 3 --base-rev 1 --by ben");
    let error = film.refused("clock set flash --at 2 --base-rev 1 --by ben", 4, "scene.conflict");
    assert!(error["message"].as_str().unwrap().contains("anna wrote 48000"), "{error}");
    film.ok("clock set a1 --start 0.6 --by anna");
    let error = film.refused("clock set a1 --start 0.7 --base-rev 3 --by ben", 4, "scene.conflict");
    let message = error["message"].as_str().unwrap();
    assert!(message.contains("lines.a1: anna wrote {\"start\":28800}") && message.contains("{\"start\":33600}"), "{message}");
    let log = film.ok("scene log --scene clock.json");
    assert_eq!(log["data"]["rev"], 4);
    film.refused("scene undo --scene clock.json --by ben", 4, "scene.undo_others");
    let undone = film.ok("scene undo --scene clock.json --by anna");
    film.ok(next(&undone));
    assert!(next(&undone).starts_with("rendom clock show"), "{undone}");
}

#[test]
fn a_section_is_taken_away_with_null_and_a_thing_is_not() {
    let film = Film::castle();
    film.ok("scene add pair 'members=[\"main\",\"west\"]' --by anna");
    let gone = film.ok("scene set groups null --by anna");
    assert_eq!((&gone["data"]["noop"], &gone["data"]["changed"][0]["what"]), (&json!(false), &json!("pair")), "{gone}");
    assert!(!film.read("scene.json").contains("\"pair\""));
    film.refused("scene set lamp null --by anna", 3, "scene.unknown_name");
    film.refused("scene set seed null --by anna", 6, "scene.invalid_value");
    let error = film.refused("scene set back null --by anna", 6, "scene.invalid_value");
    film.ok(error["next"].as_str().unwrap());
}

#[test]
fn rename_copy_and_rm_know_what_a_thing_may_cut() {
    let film = Film::boxes();
    film.ok("scene add stick class=block size=[1,1,1] on=floor right_of=cube gap=-0.5 'into=[\"cube\"]' look=stone --by anna");
    film.ok("scene set cube.at [1,0] cube.on floor --by anna");
    film.ok("scene add pair 'members=[\"cube\",\"stick\"]' --by anna");
    film.ok("scene copy pair two at=[5,3] --by anna");
    assert_eq!(film.ok("scene show two_stick")["data"]["written"]["into"], json!(["two_cube"]));
    film.ok("scene rename cube crate --by anna");
    film.ok("scene check");
    film.ok("scene rm two pair --by anna");
    film.ok("scene set stick.right_of null stick.gap null stick.at [1.5,0,0.5] stick.on null --by anna");
    let error = film.refused("scene rm crate --by anna", 6, "scene.in_use");
    assert!(error["message"].as_str().unwrap().contains("stick (into)"), "{error}");
}

#[test]
fn a_retake_by_its_bare_name_has_the_digest_of_sound_and_words() {
    let film = Film::voice();
    let (code, answer) = rendom(&film.path("takes"), "clock retake a1 a1_t2.json --by anna --time ../clock.json --scene ../scene.json");
    assert_eq!(code, 0, "{answer}");
    film.ok("clock show --takes takes");
}

#[test]
fn two_times_of_one_strike_one_after_the_other_are_two_changes() {
    let film = Film::voice();
    film.ok("clock set flash --at 1 --by anna");
    let second = film.ok("clock set flash --at 2 --by anna");
    assert_eq!((&second["data"]["noop"], &second["data"]["strike"]["tick"]), (&json!(false), &json!(96000)), "{second}");
}

/// (files to change, commands before, command, exit, code)
type Case = (fn() -> Film, &'static [&'static str], &'static str, i32, &'static str);

const CASES: &[Case] = &[
    (Film::model, &[], "scene set model_shot.camera.want.castle.height 4000 --by anna", 6, "camera.no_answer"),
    (Film::model, &[], "scene set model_shot.camera.want.hall '{\"height\":20,\"x\":40}' --by anna", 6, "camera.too_many"),
    (Film::model, &[], "scene set model_shot.camera.want '{\"person\":{\"height\":20,\"x\":40}}' --by anna", 6, "place.circle"),
    (Film::boxes, &[], "scene faster --undo", 3, "faster.nothing_to_undo"),
    (Film::boxes, &[], "scene set cube.yaw 1", 2, "cli.no_name"),
    (Film::boxes, &[], "scene set parts.tower {with:{see:how tall it is}} --by anna", 2, "cli.broken_json"),
    (Film::boxes, &[], "scene find --near cube", 2, "cli.usage"),
    (Film::boxes, &[], "clock retake a1 takes/a1_t2 --by anna", 3, "clock.missing"),
    (Film::voice, &[], "clock import lines2.json takes --by anna", 3, "clock.io"),
    (Film::boxes, &["clock set end 3 --by anna"], "clock export srt", 6, "clock.no_words"),
    (Film::voice, &[], "clock set flash --at 99 --by anna", 6, "clock.outside"),
    (Film::boxes, &[], "probe --at 99", 3, "clock.outside"),
    (Film::voice, &[], "clock retake a1 takes/a1_t3 --by anna", 6, "clock.overrun"),
    (Film::voice, &[], "clock retake a9 takes/a1_t2 --by anna", 3, "clock.unknown_line"),
    (Film::voice, &[], "probe --at nowhere", 3, "clock.unknown_strike"),
    (Film::voice, &[], "clock set flash --on a1:bridge --by anna", 6, "clock.words"),
    (Film::castle, &[], "scene move back/2 1 0 0 --by anna", 6, "part.member"),
    (Film::boxes, &[], "scene move cube 0 0 1 --by anna", 6, "place.floating"),
    (Film::castle, &[], "scene move main 1 0 0 --by anna", 6, "place.held"),
    (Film::castle, &[], "scene set west.gap -4 --by anna", 6, "place.overlap"),
    (Film::castle, &[], "scene set west.right_of back --by anna", 6, "place.twice"),
    (Film::castle, &[], "scene repeat main --count 0 --along x --gap 1 --by anna", 6, "repeat.invalid"),
    (Film::castle, &[], "scene apply \"fly main\" --by anna", 2, "scene.apply_syntax"),
    (Film::castle, &["scene set main.yaw 1 --by ben"], "scene set main.yaw 2 --base-rev 7 --by anna", 4, "scene.conflict"),
    (Film::castle, &[], "scene copy main west --by anna", 4, "scene.duplicate_name"),
    (Film::castle, &[], "scene new --name other --by anna", 4, "scene.exists"),
    (Film::castle, &["scene hold main --by ben"], "scene scale main 1.1 --by anna", 6, "scene.held"),
    (Film::castle, &["scene lock main --why approved --by ben"], "scene scale main 1.1 --by anna", 6, "scene.locked"),
    (Film::castle, &[], "scene rm main --by anna", 6, "scene.in_use"),
    (Film::castle, &[], "scene new '{\"schema\": ' --scene other.json --by anna", 6, "scene.invalid_json"),
    (Film::empty, &[], "scene show", 3, "scene.missing"),
    (Film::empty, &[], "scene set main.yaw 1 --by anna", 3, "scene.not_found"),
    (Film::castle, &[], "scene undo --to 77 --by anna", 3, "scene.no_revision"),
    (Film::castle, &[], "scene swap main west --expect-rev 2 --by anna", 4, "scene.rev_conflict"),
    (Film::castle, &["scene set main.yaw 1 --by ben"], "scene undo --by anna", 4, "scene.undo_others"),
    (Film::castle, &[], "scene set main.hight 4 --by anna", 6, "scene.unknown_key"),
    (Film::castle, &[], "scene show mian", 3, "scene.unknown_name"),
    (Film::castle, &[], "scene scale main 40 --by anna", 6, "size.outside_class"),
    (Film::castle, &[], "scene split ground --by anna", 6, "split.nothing"),
    (
        Film::castle,
        &["scene add pond class=lawn size=[4,3,0.05] on=ground front_of=main gap=5 look=stone build.kind=plane repeat.count=2 repeat.along=x repeat.gap=1 --by anna"],
        "scene split pond --by anna", 6, "split.no_seed",
    ),
    (Film::boxes, &[], "scene letters add title text=☃ height=0.5 on=floor --by anna", 6, "letters.missing_character"),
    (Film::boxes, &[], "scene letters add title text=Oak font=none.ttf height=0.5 on=floor --by anna", 3, "letters.font_not_found"),
    (Film::boxes, &[], "scene motion add cube arival land=1.0 --by anna", 3, "operator.unknown"),
    (Film::boxes, &[], "scene motion add cube arrival --by anna", 6, "operator.parameter"),
    (Film::boxes, &[], "scene motion delete cube 0 --by anna", 6, "keys.invalid"),
    (Film::castle, &[], "scene motion keys west \"0s at=20,0,12\" --by anna", 6, "keys.invalid"),
    (Film::boxes, &[], "scene motion add cube arrival land=1.0 fligt=0.5 --by anna", 6, "knob.unknown"),
    (Film::boxes, &[], "scene motion add cube arrival land=1.0 flight=9999 --by anna", 6, "knob.outside"),
    (
        Film::boxes,
        &["scene motion add cube arrival land=1.0 --by anna"],
        "scene motion add cube arrival land=1.5 --name fly --by anna", 4, "operator.node_twice",
    ),
];

/// Codes that have a test of their own, here or, for files of triangles, in `rendom-mesh`.
const ELSEWHERE: [&str; 11] = [
    "table.stale",
    "mesh.file",
    "mesh.packed",
    "mesh.picture",
    "ik.no_skeleton",
    "ik.short_chain",
    "ik.unknown_bone",
    "retarget.no_skeleton",
    "retarget.unknown_clip",
    "retarget.unknown_bone",
    "retarget.invalid",
];

#[test]
fn every_error_of_these_commands_is_met_and_names_a_next_step() {
    let mut met: BTreeSet<String> = ELSEWHERE.into_iter().map(str::to_owned).collect();
    std::thread::scope(|threads| {
        for cases in CASES.chunks(CASES.len().div_ceil(4)) {
            threads.spawn(move || {
                for (film, before, line, exit, code) in cases {
                    let film = film();
                    film.all(before);
                    film.refused(line, *exit, code);
                }
            });
        }
    });
    met.extend(CASES.iter().map(|case| case.4.to_owned()));

    // Those that need more than a line.
    let film = Film::voice();
    film.write("takes/a1_t1.wav", wav(1.4));
    film.refused("clock show --takes takes", 6, "clock.changed_file");
    met.insert("clock.changed_file".into());

    let film = Film::boxes();
    film.write("lamp.slang", "// the glow of OBJECT_CUBE\n");
    film.write("scene.json", film.read("scene.json").replace(r#""seed": 1,"#, r#""seed": 1, "film": {"distance": "lamp.slang"},"#));
    let error = film.refused("scene rename cube box --by anna", 6, "scene.shader_uses_name");
    assert!(error["message"].as_str().unwrap().contains("lamp.slang"), "{error}");
    met.insert("scene.shader_uses_name".into());

    let species = r#"{"name": "larch", "count": 4, "min_height_m": 0, "max_height_m": 9}"#;
    film.write("bad.json", "{");
    film.write("none.json", r#"{"schema": "rendom.grow/1", "species": []}"#);
    film.write("sky.json", format!(r#"{{"schema": "rendom.grow/1", "heightmap": "lamp.slang", "species": [{species}]}}"#));
    film.write("elm.json", format!(r#"{{"schema": "rendom.grow/1", "species": [{species}], "heroes": [{{"species": "elm", "at": [0, 0]}}]}}"#));
    for (spec, exit, code) in [
        ("gone", 3, "cli.no_file"),
        ("bad", 6, "grow.spec"),
        ("none", 6, "grow.no_species"),
        ("sky", 6, "grow.heightfield"),
        ("elm", 6, "grow.unknown_species"),
    ] {
        film.refused(&format!("scene plant --spec {spec}.json --out out/forest"), exit, code);
        met.insert(code.into());
    }

    // Everything that the help promises for these commands, and nothing forgotten.
    let (_, listed) = rendom(Path::new("."), "guide list errors --json");
    let own = |one: &&Value| {
        one["commands"].as_array().unwrap().iter().any(|command| {
            let noun = command.as_str().unwrap().split(' ').nth(1).unwrap();
            ["scene", "probe", "pick", "camera", "clock"].contains(&noun)
        })
    };
    let promised = listed["data"]["items"].as_array().unwrap().iter().filter(own);
    let promised: BTreeSet<String> = promised.map(|one| one["code"].as_str().unwrap().to_owned()).collect();
    let missing: Vec<&String> = promised.difference(&met).collect();
    assert!(missing.is_empty(), "promised, but never met here: {missing:?}");
    let unsaid: Vec<&String> = met.difference(&promised).collect();
    assert!(unsaid.is_empty(), "met here, but the help does not know them: {unsaid:?}");
}

#[test]
fn scene_motion_all_eight_operators_dry_run_undo_and_nearest_suggestions() {
    let film = Film::boxes();
    film.ok("clock set end 3 --by anna");
    film.ok("clock set beat --at 1.5 --by anna");

    // Wrong operator, wrong key, wrong value all suggest the nearest right one.
    let bad_op = film.refused("scene motion add cube arival land=beat --by anna", 3, "operator.unknown");
    assert!(bad_op["next"].as_str().unwrap().contains("arrival"), "{bad_op}");
    let bad_key = film.refused("scene motion add cube arrival land=beat start_place=[5,0,5] --by anna", 6, "knob.unknown");
    assert!(bad_key["next"].as_str().unwrap().contains("from"), "{bad_key}");
    let bad_word = film.refused("scene motion add cube grow land=beat axis=w --by anna", 6, "knob.outside");
    assert!(bad_word["next"].as_str().unwrap().contains("x"), "{bad_word}");
    let bad_val = film.refused("scene motion add cube arrival land=beat power=99 --by anna", 6, "knob.outside");
    assert!(bad_val["message"].as_str().unwrap().contains("power"), "{bad_val}");

    let cases = [
        ("arrival", "fly", "land=beat flight=0.8 from=[15,0,12] spin=[1,0.5,-1] lift=1.5", "flight", "0.5"),
        ("hang", "hang", "at=0.2 rise=0.4 offset=[0,0,3] sway=[0.1,0.1,0.2]", "rise", "0.6"),
        ("strike", "strike", "land=beat flight=0.4 power=2.5", "power", "3.0"),
        ("stop", "stop", "at=beat", "at", "2.0"),
        ("fall", "fall", "at=0.5 floor=0 gravity=9.81 speed=[1,0,2] tumble=[0.5,0,0]", "gravity", "5.0"),
        ("swap", "swap", "land=beat flight=0.8 to=[4,0,0] turn=90 side=1.2", "side", "2.0"),
        ("grow", "grow", "land=beat axis=z flight=0.8 power=1.5", "axis", "x"),
        ("noise", "noise", "amount=0.4 swirl=3.0 period=2.0", "amount", "0.8"),
    ];

    for (op, node, args, set_key, set_val) in cases {
        let before = film.read("scene.json");
        let add_cmd = format!("scene motion add cube {op} {args} --by anna");
        let dry = film.ok(&format!("{add_cmd} --dry-run"));
        assert_eq!(dry["data"]["dry_run"], true, "{op} dry-run");
        assert_eq!(film.read("scene.json"), before, "{op} dry-run touched disk");

        let added = film.ok(&add_cmd);
        assert_eq!(added["data"]["motion"]["operator"], op, "{op}");
        assert!(added["data"]["motion"]["units"].is_object(), "{op} units");

        let shown = film.ok("scene motion show cube");
        assert_eq!(shown["data"]["nodes"][0]["operator"], op, "{op} show");
        assert_eq!(shown["data"]["nodes"][0]["name"], node, "{op} show node");

        let set_cmd = format!("scene motion set cube.{node}.{set_key} {set_val} --by anna");
        let set_dry = film.ok(&format!("{set_cmd} --dry-run"));
        assert_eq!(set_dry["data"]["dry_run"], true, "{op} set dry-run");
        let after_set = film.ok(&set_cmd);
        assert_eq!(after_set["data"]["noop"], false, "{op} set");

        // Undo set -> restores before set
        film.ok("scene undo --by anna");

        // Remove motion + undo rm
        let rm_dry = film.ok("scene motion rm cube --dry-run --by anna");
        assert_eq!(rm_dry["data"]["dry_run"], true, "{op} rm dry-run");
        film.ok("scene motion rm cube --by anna");
        let after_rm = film.ok("scene motion show cube");
        assert_eq!(after_rm["data"]["nodes"].as_array().unwrap().len(), 0, "{op} rm");

        // Undo rm brings it back, then remove cleanly for next operator
        film.ok("scene undo --by anna");
        let restored = film.ok("scene motion show cube");
        assert_eq!(restored["data"]["nodes"].as_array().unwrap().len(), 1, "{op} undo rm");
        film.ok("scene motion rm cube --by anna");
    }
}

#[test]
fn scene_motion_warns_when_start_is_in_frame_or_flight_is_never_seen() {
    let film = Film::boxes();
    film.ok("clock set end 2 --by anna");
    film.ok("clock set beat --at 1.0 --by anna");

    // 1. Starts right inside the picture (`from=[0,0,1]` on cube at [0,0,0.5]): warns `motion.start_in_frame`.
    let inside = film.ok("scene motion add cube arrival land=beat flight=0.6 from=[0,0,1] --by anna");
    let motion = &inside["data"]["motion"];
    assert!(motion["first_moving_frame"].as_u64().is_some(), "{inside}");
    assert!(motion["last_moving_frame"].as_u64().is_some(), "{inside}");
    assert_eq!(motion["at_rest_from_frame"], 24, "{inside}");
    assert_ne!(motion["start_screen"]["in_frame"], "no", "{inside}");
    assert!(
        motion["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["code"] == "motion.start_in_frame"),
        "expected motion.start_in_frame warning: {inside}"
    );
    film.ok("scene motion rm cube --by anna");

    // 2. Clean entrance from outside right edge: NO start_in_frame and NO never_seen!
    let clean = film.ok("scene motion add cube arrival land=beat flight=0.6 from=[3,0,1.5] --by anna");
    assert_eq!(clean["data"]["motion"]["start_screen"]["in_frame"], "no", "{clean}");
    assert_eq!(clean["data"]["motion"]["seen_by_camera"], true, "{clean}");
    assert!(clean["data"]["motion"]["warnings"].as_array().unwrap().is_empty(), "{clean}");
    film.ok("scene motion rm cube --by anna");

    // 3a. Flight occurs during the shot, yet starts so far off-screen that every moving frame lies
    // outside the narrow portrait picture: warns `motion.never_seen`.
    let far = film.ok("scene motion add cube arrival land=beat flight=0.6 from=[40,0,15] --by anna");
    assert!(far["data"]["motion"]["moving_frames"].as_u64().unwrap() > 0, "{far}");
    assert_eq!(far["data"]["motion"]["seen_by_camera"], false, "{far}");
    assert!(
        far["data"]["motion"]["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["code"] == "motion.never_seen"),
        "expected motion.never_seen warning for off-screen flight: {far}"
    );
    film.ok("scene motion rm cube --by anna");

    // 3b. Flight happens completely after the 2-second film (`land=5.0 flight=0.5`): warns `motion.never_seen`.
    let never = film.ok("scene motion add cube arrival land=5.0 flight=0.5 from=[3,0,1.5] --by anna");
    assert_eq!(never["data"]["motion"]["moving_frames"], 0, "{never}");
    assert_eq!(never["data"]["motion"]["seen_by_camera"], false, "{never}");
    assert!(
        never["data"]["motion"]["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["code"] == "motion.never_seen"),
        "expected motion.never_seen warning: {never}"
    );
}

#[test]
fn scene_motion_works_on_group_part_repeat_and_pieces_table() {
    let film = Film::castle();
    film.ok("clock set end 3 --by anna");
    film.ok("clock set beat --at 1.5 --by anna");

    // 1. Copy of a part (`west` uses part `tower`)
    let part_m = film.ok("scene motion add west arrival land=beat flight=0.8 from=[-20,0,15] --by anna");
    assert_eq!(part_m["data"]["motion"]["at_rest_from_frame"], 36, "{part_m}");
    assert_eq!(film.ok("scene check")["data"]["failed"], 0);

    // 2. Repeated part (`back` repeats part `tower` x3) with `spread`
    let rep_m = film.ok("scene motion add back arrival land=beat flight=0.6 from=[0,15,20] spread=0.8 --by anna");
    assert_eq!(rep_m["data"]["motion"]["at_rest_from_frame"], 36, "{rep_m}");
    assert_eq!(film.ok("scene check")["data"]["failed"], 0);

    // 3. Group of boxes with `spread`, each keeping its own seed
    film.ok("scene add b1 class=block size=[1,1,1] at=[-2,-10,0.5] look=stone --by anna");
    film.ok("scene add b2 class=block size=[1,1,1] at=[0,-10,0.5] look=stone --by anna");
    film.ok("scene add b3 class=block size=[1,1,1] at=[2,-10,0.5] look=stone --by anna");
    film.ok("scene add stones 'members=[\"b1\",\"b2\",\"b3\"]' --by anna");
    let grp_m = film.ok("scene motion add stones arrival land=beat flight=0.5 from=[18,0,12] spread=0.6 --by anna");
    assert_eq!(grp_m["data"]["motion"]["at_rest_from_frame"], 36, "{grp_m}");
    let b1_arrive = film.ok("scene show b1")["data"]["written"]["build"]["extra"]["arrive"]["i32"][0].as_i64().unwrap();
    let b3_arrive = film.ok("scene show b3")["data"]["written"]["build"]["extra"]["arrive"]["i32"][0].as_i64().unwrap();
    assert!(b1_arrive < 0 && b3_arrive == 0, "group spread: b1={b1_arrive}, b3={b3_arrive}");
    film.ok("scene motion set stones.fly.flight 0.4 --by anna");
    film.ok("scene motion rm stones --by anna");

    // 4. Wall of pieces (builtin wall) -> one command makes it fly in and land on beat
    film.ok("table make brickwall --builtin wall class=wall size=[6,0.6,3] at=[0,-15,1.5] look=stone --scene scene.json --by anna");
    let wall_m = film.ok("scene motion add brickwall arrival land=beat flight=0.7 spread=1.0 --by anna");
    assert_eq!(wall_m["data"]["motion"]["at_rest_from_frame"], 36, "{wall_m}");
    assert_eq!(film.ok("scene check")["data"]["failed"], 0);

    // 5. Chaining two operators (`hang` then `strike`) and removing one node preserves the other.
    film.ok("scene motion add b1 hang at=0.2 offset=[0,0,2] --by anna");
    film.ok("scene motion add b1 strike land=beat flight=0.4 --by anna");
    let chained = film.ok("scene motion show b1");
    assert_eq!(chained["data"]["nodes"].as_array().unwrap().len(), 2, "{chained}");
    film.ok("scene motion rm b1 strike --by anna");
    let after_rm_one = film.ok("scene motion show b1");
    assert_eq!(after_rm_one["data"]["nodes"].as_array().unwrap().len(), 1, "{after_rm_one}");
    assert_eq!(after_rm_one["data"]["nodes"][0]["name"], "hang");
}

#[test]
fn scene_new_writes_clock_missing_times_names_command_and_clock_show_is_time_ordered() {
    let film = Film::empty();
    let dry = film.ok("scene new --name demo --by anna --dry-run");
    assert_eq!(dry["data"]["dry_run"], true);
    assert!(!film.folder.path().join("clock.json").exists(), "dry-run must not write clock.json");

    let created = film.ok("scene new --name demo --by anna");
    assert!(film.folder.path().join("clock.json").exists(), "scene new must write clock.json: {created}");

    // Clock show lists strikes in time order, and `--at lamp.on+1.2` notes it is NOT tied.
    film.ok("clock set end 3 --by anna");
    film.ok("clock set lamp.off --at 2.0 --by anna");
    film.ok("clock set lamp.on --at 0.6 --by anna");
    let rel = film.ok("clock set lamp.off --at lamp.on+1.2 --by anna");
    assert!(
        rel["data"]["note"].as_str().unwrap().contains("lamp.on")
            && rel["data"]["note"].as_str().unwrap().contains("NOT"),
        "expected untied note: {rel}"
    );
    let shown = film.ok("clock show");
    let names: Vec<&str> = shown["data"]["strikes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["lamp.on", "lamp.off"], "clock show must sort by time");

    // Removing clock.json leaves a hand-written scene without times; `frame` refuses with `cli.no_file`
    // naming `rendom clock set end`.
    std::fs::remove_file(film.folder.path().join("clock.json")).unwrap();
    let err = film.refused("frame --scene scene.json --at 0f --out out/a.png", 3, "cli.no_file");
    assert!(
        err["next"].as_str().unwrap().contains("rendom clock set end"),
        "cli.no_file must name rendom clock set end: {err}"
    );
}

#[test]
fn setting_preset_on_look_with_hand_values_warns_without_deleting_them() {
    let film = Film::empty();
    film.ok("scene new --name sun_test --by anna");
    // `first_scene` defines looks.sun with hand-written colour, direction, strength.
    let res = film.ok("scene set looks.sun.preset moonlight --by anna");
    let warnings = res["data"]["check"]["warnings"].as_array().unwrap();
    let warn = warnings
        .iter()
        .find(|w| w["code"] == "look.preset_overridden")
        .unwrap_or_else(|| panic!("expected look.preset_overridden warning: {res}"));
    assert!(warn["message"].as_str().unwrap().contains("colour"), "{warn}");
    assert!(
        warn["next"]
            .as_str()
            .unwrap()
            .contains("looks.sun.values null"),
        "{warn}"
    );
    // Hand-written values were NOT silently deleted!
    let shown = film.ok("scene show sun");
    assert!(shown["data"]["written"]["values"]["colour"].is_array(), "{shown}");

    // Point 7: writing preset and values together in ONE command produces NO `look.preset_overridden` warning!
    let one_cmd = film.ok(r#"scene set looks.wall '{"preset":"dry_slate","values":{"roughness":0.35}}' --by anna"#);
    let has_warn = |res: &Value| {
        res["data"]["check"]["warnings"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|w| w["code"] == "look.preset_overridden")
    };
    assert!(!has_warn(&one_cmd), "preset + values in one command must not warn: {one_cmd}");
    let one_cmd2 = film.ok("scene set looks.rock.preset wet_rock looks.rock.values.roughness 0.4 --by anna");
    assert!(!has_warn(&one_cmd2), "preset + values via separate pairs in one command must not warn: {one_cmd2}");
}

#[test]
fn preset_does_not_lock_soaked_and_hand_fine_value_beats_soaked() {
    let film = Film::boxes();
    // Set `stone` to preset `dry_slate` (which defines wet=0, roughness=0.72, chalk=0.55, tone_spread=0.34).
    film.ok("scene set looks.stone.preset dry_slate looks.stone.kind null --by anna");
    let preset_only = film.ok("scene show stone");
    assert_eq!(preset_only["data"]["values"]["wet"]["value"], 0.0, "{preset_only}");
    assert_eq!(preset_only["data"]["values"]["wet"]["from"], "preset", "{preset_only}");
    assert_eq!(preset_only["data"]["values"]["roughness"]["from"], "preset", "{preset_only}");

    // Setting `soaked` by hand beats the preset's `wet`, `roughness`, `chalk`, while keeping
    // unrelated preset fields (`tone_spread`).
    film.ok("scene set looks.stone.values.soaked 0.5 --by anna");
    let with_soaked = film.ok("scene show stone");
    assert_eq!(with_soaked["data"]["values"]["soaked"]["from"], "written", "{with_soaked}");
    assert_eq!(with_soaked["data"]["values"]["wet"]["from"], "soaked", "{with_soaked}");
    assert!(with_soaked["data"]["values"]["wet"]["value"].as_f64().unwrap() > 0.9, "{with_soaked}");
    assert_eq!(with_soaked["data"]["values"]["roughness"]["from"], "soaked", "{with_soaked}");
    assert_eq!(with_soaked["data"]["values"]["tone_spread"]["from"], "preset", "{with_soaked}");

    // A fine value written by hand (`wet=0.15`) beats `soaked`, while `roughness` stays from `soaked`.
    film.ok("scene set looks.stone.values.wet 0.15 --by anna");
    let with_fine = film.ok("scene show stone");
    assert_eq!(with_fine["data"]["values"]["wet"]["from"], "written", "{with_fine}");
    assert_eq!(with_fine["data"]["values"]["wet"]["value"], 0.15, "{with_fine}");
    assert_eq!(with_fine["data"]["values"]["roughness"]["from"], "soaked", "{with_fine}");
}

#[test]
fn bounce_motion_dry_run_preserves_maker_auto_offscreen_unifies_table_make_and_default_scene() {
    let film = Film::empty();
    film.ok("scene new --name t7_tower --by anna");
    film.ok("clock set end 4 --by anna");
    film.ok("clock set beat --at 2.5 --by anna");
    film.ok("scene set looks.stone.preset dry_slate --by anna");

    // 1 & 4. `table make --builtin round_wall ... --land beat --dry-run` works WITHOUT `--scene`,
    // judges the built-in table in memory (no `.rtab` written), auto-places stones outside the
    // picture, and reports `data.motion`.
    let dry_make = film.ok(
        "table make tower --builtin round_wall class=tower size=[9,9,16] on=ground look=stone --land beat --by anna --dry-run",
    );
    assert_eq!(dry_make["data"]["dry_run"], true, "{dry_make}");
    assert!(!film.path("tables").exists(), "table make --dry-run must not write tables/");
    assert_eq!(dry_make["data"]["motion"]["at_rest_from_frame"], 60, "{dry_make}");
    assert_eq!(dry_make["data"]["motion"]["start_screen"]["in_frame"], "no", "{dry_make}");
    assert_eq!(dry_make["data"]["motion"]["seen_by_camera"], true, "{dry_make}");
    assert!(dry_make["data"]["motion"]["auto_from"].is_array(), "{dry_make}");
    assert!(dry_make["data"]["motion"]["start_note"].is_string(), "{dry_make}");

    // Now build a plain round_wall (without --land) so we test `scene motion add` + `spread` + `set`.
    film.ok(
        "table make tower --builtin round_wall class=tower size=[9,9,16] on=ground look=stone --by anna",
    );
    // Point camera at the tower from 60 m away (like t7) so default radial scatter would sit in frame.
    film.ok("scene set shots.s1.camera.0.pos [0,-60,12] shots.s1.camera.0.target [0,0,8] --by anna");
    let before_json = film.read("scene.json");
    let tables_before: usize = std::fs::read_dir(film.path("tables")).unwrap().count();

    // Point 1: `scene motion add tower arrival land=beat spread=1.5 --dry-run` judges in memory
    // with NO `table.missing` and NO disk writes!
    let dry_motion = film.ok("scene motion add tower arrival land=beat spread=1.5 --by anna --dry-run");
    assert_eq!(dry_motion["data"]["dry_run"], true, "{dry_motion}");
    assert_eq!(film.read("scene.json"), before_json);
    assert_eq!(std::fs::read_dir(film.path("tables")).unwrap().count(), tables_before);
    // Point 3: auto-places stones outside the picture without `from`, 0 start_in_frame warnings!
    assert_eq!(dry_motion["data"]["motion"]["start_screen"]["in_frame"], "no", "{dry_motion}");
    assert_eq!(dry_motion["data"]["motion"]["seen_by_camera"], true, "{dry_motion}");
    assert!(dry_motion["data"]["motion"]["auto_from"].is_array(), "{dry_motion}");
    assert!(dry_motion["data"]["motion"]["start_note"].is_string(), "{dry_motion}");
    assert!(
        !dry_motion["data"]["motion"]["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["code"] == "motion.start_in_frame"),
        "{dry_motion}"
    );

    // Apply motion + edit `from` in dry-run AND for real.
    film.ok("scene motion add tower arrival land=beat spread=1.5 --by anna");
    let dry_set = film.ok("scene motion set tower.fly.from [0,0,36] --by anna --dry-run");
    assert_eq!(dry_set["data"]["dry_run"], true, "{dry_set}");
    film.ok("scene motion set tower.fly.from [0,0,36] --by anna");

    // Point 2: `made_by` stayed completely intact beside `motion`, so `tower` can be scaled
    // (including in `--dry-run`) and rebuilt via `table make` without losing its motion!
    let shown_tower = film.ok("scene show tower");
    assert_eq!(
        shown_tower["data"]["written"]["build"]["table"]["made_by"]["builtin"],
        "round_wall",
        "made_by must not be stripped by scene motion set: {shown_tower}"
    );
    assert_eq!(shown_tower["data"]["written"]["motion"]["from"], json!([0, 0, 36]), "{shown_tower}");
    assert_eq!(shown_tower["data"]["written"]["motion"]["spread"], json!(1.5), "{shown_tower}");

    // Dry-run `scene scale` and `scene apply` on the `made_by` table both succeed without error.
    let dry_scale = film.ok("scene scale tower 1.2 --axis z --by anna --dry-run");
    assert_eq!(dry_scale["data"]["dry_run"], true, "{dry_scale}");
    let dry_apply = film.ok("scene apply 'scale tower 1.2 --axis z' --by anna --dry-run");
    assert_eq!(dry_apply["data"]["dry_run"], true, "{dry_apply}");

    // Scale for real, rebuild with `table make` (no --scene needed!), and confirm motion survives!
    film.ok("scene scale tower 1.2 --axis z --by anna");
    film.ok("table make tower --by anna");
    assert_eq!(film.ok("scene check")["data"]["failed"], 0);
    let m_after = film.ok("scene motion show tower");
    assert_eq!(m_after["data"]["nodes"][0]["operator"], "arrival", "{m_after}");
    assert_eq!(m_after["data"]["nodes"][0]["attributes"]["from"], json!([0, 0, 36]), "{m_after}");
    assert_eq!(m_after["data"]["motion"]["at_rest_from_frame"], 60, "{m_after}");

    // Point 4: help cross-references between `table make` and `scene motion add`.
    let (_, h_make) = rendom(film.folder.path(), "help table make --json");
    assert!(h_make["data"]["text"].as_str().unwrap().contains("scene motion add"), "{h_make}");
    let (_, h_madd) = rendom(film.folder.path(), "help scene motion add --json");
    assert!(h_madd["data"]["text"].as_str().unwrap().contains("table make"), "{h_madd}");

    // Point 5: `table show tower` (positional, no --scene), `table filter tower`, `table clean`,
    // `render draft --dry-run`, `export clip --dry-run` all default `--scene` to `scene.json`.
    let t_show = film.ok("table show tower --limit 2");
    assert!(t_show["data"]["rows_total"].as_u64().unwrap() > 100, "{t_show}");
    let t_flt = film.ok("table filter tower --count-only");
    assert_eq!(t_flt["data"]["matched"], t_show["data"]["rows_total"], "{t_flt}");
    film.ok("table clean --dry-run");
    let r_dry = film.ok("render draft --dry-run");
    assert_eq!(r_dry["data"]["dry_run"], true, "{r_dry}");

    // Point 6: `clock set end` offers `--shots` when the single shot ends at the old end,
    // `--shots` takes the shot along, and `clock.outside` names `clock set end ... --shots`.
    let f6 = Film::empty();
    f6.ok("scene new --name len_test --by anna");
    // A new scene is 2 s: asking for 2.0 s (`frame --at 2.0`) fails with `clock.outside` naming `clock set end ... --shots`.
    let out_err = f6.refused("frame --at 2.0 --out out/f.png", 3, "clock.outside");
    assert!(
        out_err["next"].as_str().unwrap().contains("clock set end")
            && out_err["next"].as_str().unwrap().contains("--shots"),
        "clock.outside must name clock set end --shots: {out_err}"
    );
    // `clock set end 3` offers `--shots` in `shot_note` and `next`.
    let ext_offer = f6.ok("clock set end 3 --by anna");
    assert!(
        ext_offer["data"]["shot_note"].as_str().unwrap().contains("--shots"),
        "expected shot_note offering --shots: {ext_offer}"
    );
    assert!(
        ext_offer["next"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s.as_str().is_some_and(|t| t.contains("clock set") && t.contains("end 3 --shots"))),
        "expected next step offering --shots: {ext_offer}"
    );
    // Running with `--shots` takes the shot along to 3 s!
    let ext_shots = f6.ok("clock set end 3 --shots --by anna");
    assert_eq!(ext_shots["data"]["shot_updated"]["to"], 3, "{ext_shots}");
    let after_shot = f6.ok("scene show");
    assert_eq!(after_shot["data"]["shots"][0]["to"], 3.0, "{after_shot}");
    // Now `probe --at 2.5` succeeds because the shot was extended with the clock!
    f6.ok("probe --at 2.5");
}

/// Words become a thing of the scene whose size nobody has to calculate; what is refused leaves no file behind.
#[test]
fn words_become_a_thing_of_the_scene() {
    let film = Film::boxes();
    let layers = || {
        let files = std::fs::read_dir(film.path("letters")).into_iter().flatten().flatten();
        files.map(|file| file.file_name().into_string().unwrap()).collect::<Vec<_>>()
    };
    let missing = film.refused(r#"scene letters add title text="Oak ☃" height=0.5 on=floor --by anna"#, 6, "letters.missing_character");
    assert!(missing["message"].as_str().unwrap().contains("SNOWMAN"), "{missing}");
    film.refused("scene letters add cube text=Oak height=0.5 at=[9,9,9] --by anna", 4, "scene.duplicate_name");
    film.refused("scene letters add title text=Oak height=0.5 size=[1,1,1] on=floor --by anna", 2, "cli.usage");
    film.ok("scene letters add title text=Oak height=0.5 on=floor at=[4,0] --by anna --dry-run");
    assert!(!film.path("letters").exists(), "{:?}", layers());

    for (name, font, text) in [("plain_words", "plain", "Дуб"), ("title", "written", "Дуб\\nи снег")] {
        let y = if name == "title" { 0 } else { 1 };
        let line = format!(r#"scene letters add {name} text="{text}" height=0.5 depth=0 font={font} on=floor at=[4,{y}] --by anna"#);
        film.ok(&line);
    }
    let scene: Value = serde_json::from_str(&film.read("scene.json")).unwrap();
    let title = scene["objects"].as_array().unwrap().iter().find(|o| o["name"] == "title").unwrap();
    let size: Vec<f64> = title["size"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    assert!(size[0] > 0.5 && size[1] == 0.0 && size[2] > 1.0, "{size:?}");
    assert_eq!(layers().len(), 2, "{:?}", layers());
    // words move as a solid does
    film.ok("scene motion add title arrival land=1.0 flight=0.6 from=[3,0,3] --by anna");
    film.ok("scene motion show title");

    // Other words: motion, place and look stay, and so does what nobody names.
    let object = |film: &Film| {
        let scene: Value = serde_json::from_str(&film.read("scene.json")).unwrap();
        let objects = scene["objects"].as_array().unwrap().clone();
        objects.into_iter().find(|o| o["name"] == "title").unwrap()
    };
    let before = object(&film);
    let answer = film.ok(r#"scene letters set title text="Лес" --by anna"#);
    assert_eq!(answer["data"]["letters"]["words"], json!(["Лес"]));
    assert_eq!(answer["data"]["letters"]["font"], "Caveat", "the font stays");
    let after = object(&film);
    assert_eq!(after["build"]["operators"], before["build"]["operators"]);
    assert_eq!(after["build"]["extra"], before["build"]["extra"]);
    assert_ne!(after["build"]["layer"], before["build"]["layer"]);
    assert_eq!((&after["at"], &after["size"][1]), (&before["at"], &before["size"][1]));
    let lower = |o: &Value| o["size"][2].as_f64().unwrap();
    assert!(lower(&after) < lower(&before), "one line instead of two");
    film.ok("scene letters set title height=1 --by anna");
    let larger = object(&film);
    assert!((lower(&larger) / lower(&after) - 2.0).abs() < 0.01, "{larger}");
    let files = layers().len();
    film.refused("scene letters set title text=☃ --by anna", 6, "letters.missing_character");
    film.refused("scene letters set title look=gold --by anna", 2, "cli.usage");
    film.refused("scene letters set cube text=Oak --by anna", 3, "scene.unknown_name");
    film.ok("scene letters set title text=Oak --by anna --dry-run");
    assert_eq!(layers().len(), files, "what is refused or only tried leaves no file");
    film.ok("scene undo --by anna");
    assert_eq!(object(&film), after);
}

#[test]
fn one_word_for_the_speed_is_set_checked_and_taken_away() {
    let film = Film::empty();
    film.ok("scene new --name quick --by anna");
    let speed = |film: &Film| film.ok("scene show")["data"]["speed"].clone();
    assert_eq!(speed(&film), "as the finish says", "a new film asks for nothing by itself");
    film.ok("scene set speed auto --by anna");
    assert_eq!(speed(&film), "auto");
    let error = film.refused("scene set speed fast --by anna", 6, "scene.invalid_value");
    assert!(error["message"].as_str().unwrap().contains("`auto` or `exact`"), "{error}");
    // `exact` is stronger than the finish, and says so
    let told = |answer: &Value| {
        let warnings = answer["data"]["warnings"].as_array().unwrap().iter();
        warnings.filter(|w| w["code"] == "speed.overruled").map(|w| w["message"].to_string()).collect::<String>()
    };
    film.ok("scene set looks.end.kind picture.finish looks.end.values.focus 1 --by anna");
    assert_eq!(told(&film.ok("scene check")), "");
    film.ok("scene set speed exact --by anna");
    assert!(told(&film.ok("scene check")).contains("focus"));
    film.ok("scene set speed null --by anna");
    assert_eq!(speed(&film), "as the finish says");
    assert_eq!(told(&film.ok("scene check")), "");
    film.ok("scene undo --by anna");
    assert_eq!(speed(&film), "exact");
}

#[test]
fn speed_budget_dry_run_names_fixed_frames_without_card() {
    let film = Film::empty();
    film.ok("scene new --name quick --by anna");
    film.ok("clock set end 2 --by anna");
    let first = film.ok("speed --dry-run --budget 0.5s");
    let second = film.ok("speed --dry-run --budget 500ms");
    assert_eq!(first["data"]["dry_run"], true);
    assert_eq!(first["data"]["budget_ms"], 500.0);
    assert_eq!(first["data"]["frames_would_try"], second["data"]["frames_would_try"]);
    assert_eq!(first["data"]["frames_would_try"].as_array().unwrap().len(), 4);
    film.refused("speed --dry-run --budget 0s", 2, "cli.usage");
}

#[test]
fn scene_set_object_casts_is_not_hijacked_by_look_with_same_name() {
    let film = Film::empty();
    film.ok("scene new --name same_name --by anna");
    film.ok("scene set looks.slate.kind material.plain --by anna");
    film.ok("scene add slate class=block size=[1,1,1] at=[0,0,0.5] look=slate --by anna");
    let set = film.ok("scene set slate.casts false --by anna");
    assert_eq!(set["data"]["changed"][0]["what"], "slate.casts");
    assert_eq!(set["data"]["changed"][0]["to"], false);
}

/// A small film for `rendom speed`: a wall of stones before a lake, one lamp that shines on nothing.
#[test]
fn speed_tries_changes_on_a_copy_and_answers_in_five_lines() {
    let film = Film::empty();
    film.ok("scene new --name quick --by anna");
    film.ok("scene set looks.far.kind light.small looks.far.values.place [0,900,-50] --by anna");
    film.ok("clock set end 2 --by anna");
    let before = film.read("scene.json");
    let plan = film.ok("speed --dry-run");
    let commands: Vec<&str> =
        plan["data"]["would_try"].as_array().unwrap().iter().map(|c| c["command"].as_str().unwrap()).collect();
    assert_eq!(commands, ["rendom scene set speed auto", "rendom scene set looks.far.values.strength 0"]);
    let answer = film.ok("speed --quality draft");
    let data = &answer["data"];
    let says = data["says"].as_array().unwrap();
    assert!((3..=5).contains(&says.len()), "{says:?}");
    assert!(says[0].as_str().unwrap().contains("48 frames"), "{says:?}");
    let tried = data["tried"].as_array().unwrap();
    assert_eq!(tried.len(), 2);
    let lamp = tried.iter().find(|t| t["command"].as_str().unwrap().contains("far")).unwrap();
    assert_eq!(lamp["seen"], false, "a lamp far under the ground shines on nothing: {lamp}");
    assert_eq!(film.read("scene.json"), before, "it only tries");
    // with a style it says what the word cannot do there
    film.ok("scene set film.picture wash --by anna");
    let note = film.ok("speed --dry-run")["data"]["note"].to_string();
    assert!(note.contains("focus and soften do nothing"), "{note}");
}

/// A mesh from elsewhere comes into the film with all it names, never over another file, and leaves nothing if refused.
#[test]
fn a_mesh_from_elsewhere_is_copied_into_the_film() {
    let film = Film::boxes();
    let away = tempfile::tempdir().unwrap();
    let from = |name: &str| away.path().join(name).to_string_lossy().replace('\\', "/");
    let stone = include_bytes!("../../../tests/fixtures/mesh/stone.glb");
    std::fs::write(from("stone.glb"), stone).unwrap();
    let add = |name: &str, file: &str| format!("scene mesh add {name} {} height=1 at=[{},9,9] hangs=air --by anna", from(file), 5 * u32::from(name.as_bytes()[0] - b'a') + 2 * name.len() as u32);
    let dry = film.ok(&format!("{} --dry-run", add("rock", "stone.glb")));
    assert_eq!(dry["data"]["copied"], json!(["meshes/stone.glb"]));
    film.refused(&add("cube", "stone.glb"), 4, "scene.duplicate_name");
    assert!(!film.path("meshes").exists(), "a refused or dry change leaves nothing");
    film.ok(&add("rock", "stone.glb"));
    assert_eq!(std::fs::read(film.path("meshes/stone.glb")).unwrap(), stone);
    let build = |name: &str| {
        let scene: Value = serde_json::from_str(&film.read("scene.json")).unwrap();
        scene["objects"].as_array().unwrap().iter().find(|o| o["name"] == name).unwrap()["build"]["file"].clone()
    };
    assert_eq!(build("rock"), "meshes/stone.glb");
    // the same again needs no copy, and a refusal does not take away what was there
    film.ok(&add("rock2", "stone.glb"));
    film.refused(&add("rock2", "stone.glb").replace("height=1", "height=2"), 4, "scene.duplicate_name");
    assert!(film.path("meshes/stone.glb").exists());
    // another file of this name stays as it is
    std::fs::write(film.path("meshes/stone.glb"), b"mine").unwrap();
    film.refused(&add("rock3", "stone.glb"), 6, "mesh.file");
    assert_eq!(std::fs::read(film.path("meshes/stone.glb")).unwrap(), b"mine");
    // one that names others brings them along, in a folder of its own
    let text = json!({"asset": {"version": "2.0"}, "nodes": [{"mesh": 0}], "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 1]}],
        "bufferViews": [{"buffer": 0, "byteLength": 36}], "buffers": [{"byteLength": 36, "uri": "./data/scene.bin"}]});
    std::fs::write(from("leaf.gltf"), text.to_string()).unwrap();
    film.refused(&add("leaf", "leaf.gltf"), 6, "mesh.file");
    std::fs::create_dir(from("data")).unwrap();
    let data: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0].iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(from("data/scene.bin"), &data).unwrap();
    film.ok(&add("leaf", "leaf.gltf"));
    assert_eq!((build("leaf"), std::fs::read(film.path("meshes/leaf/data/scene.bin")).unwrap()), (json!("meshes/leaf/leaf.gltf"), data));
    // the film's own by its full path is no copy
    let own = film.path("meshes/leaf/leaf.gltf").to_string_lossy().replace('\\', "/");
    let answer = film.ok(&format!("scene mesh add leaf2 {own} height=1 at=[99,9,9] hangs=air --by anna"));
    assert_eq!((build("leaf2"), &answer["data"]["copied"]), (json!("meshes/leaf/leaf.gltf"), &Value::Null));
}

/// A file of triangles becomes a thing of the scene that stands where it is put and is not stretched.
#[test]
fn a_mesh_becomes_a_thing_of_the_scene() {
    let film = Film::boxes();
    std::fs::create_dir(film.path("meshes")).unwrap();
    let stone = include_bytes!("../../../tests/fixtures/mesh/stone.glb");
    std::fs::write(film.path("meshes/stone.glb"), stone).unwrap();
    let there = film.ok("scene mesh show meshes/stone.glb");
    assert_eq!((&there["data"]["triangles"], &there["data"]["parts"][0]["names"][0]), (&json!(64), &json!("stone/stone")), "{there}");
    assert!(next(&there).contains("scene mesh add stone meshes/stone.glb"), "{there}");
    film.refused("scene mesh show meshes/none.glb", 6, "mesh.file");
    film.refused("scene mesh add rock ../no_stone.glb on=floor --by anna", 6, "mesh.file");
    film.refused("scene mesh add rock meshes/stone.glb height=1 width=2 on=floor --by anna", 2, "cli.usage");
    film.refused("scene mesh add cube meshes/stone.glb at=[9,9,9] --by anna", 4, "scene.duplicate_name");
    film.ok("scene mesh add rock meshes/stone.glb height=1.5 on=floor at=[4,0] --by anna --dry-run");
    let answer = film.ok("scene mesh add rock meshes/stone.glb height=1.5 on=floor at=[4,0] --by anna");
    let scene: Value = serde_json::from_str(&film.read("scene.json")).unwrap();
    let rock = scene["objects"].as_array().unwrap().iter().find(|o| o["name"] == "rock").unwrap();
    assert_eq!(rock["build"], json!({"kind": "mesh", "file": "meshes/stone.glb", "digest": answer["data"]["mesh"]["digest"]}));
    let own = &there["data"]["size"];
    let grown = |i: usize| rock["size"][i].as_f64().unwrap() / own[i].as_f64().unwrap();
    assert!((grown(0) - grown(2)).abs() < 1e-3 && (grown(1) - grown(2)).abs() < 1e-3, "{rock}");
    assert_eq!(rock["size"][2], 1.5);
    // evenly larger is no news; along one side it is told, with the way back
    let warned = |answer: &Value| {
        let all = answer["data"]["check"]["warnings"].as_array().cloned().unwrap_or_default();
        all.into_iter().find(|warning| warning["code"] == "mesh.stretched")
    };
    assert_eq!(warned(&answer), None);
    assert_eq!(warned(&film.ok("scene scale rock 1.2 --by anna")), None);
    let long = warned(&film.ok("scene scale rock 1.5 --axis x --by anna")).expect("it is stretched");
    let back = long["next"].as_str().unwrap().split("rendom ").nth(1).unwrap().replace(", ", ",");
    assert_eq!(warned(&film.ok("scene move rock 0.1 0 0 --by anna")), None, "said once");
    assert_eq!(warned(&film.ok(&format!("{back} --by anna"))), None, "{back}");
    // it moves as a solid does
    film.ok("scene motion add rock arrival land=1.0 flight=0.6 from=[3,0,3] --by anna");
    film.ok("scene show rock");
}

#[test]
fn film_look_colour_values_are_edited_cleanly_via_scene_set() {
    let film = Film::boxes();
    film.write(
        "flat.slang",
        "import film; import hit; import names;\n\
         Surface film_surface(Hit hit, float pixel, FilmMoment moment) {\n\
             Surface s = plainSurface(float3(0.0), 1.0, hit.normal);\n\
             s.glow = filmValue3(LOOK_COLOUR) + filmValue3(LOOK_RIM) * filmValue(LOOK_RIM_WIDTH);\n\
             return s;\n\
         }\n",
    );
    film.ok("scene set looks.coat '{\"kind\":\"material.film\",\"surface\":\"flat.slang\",\"values\":{\"colour\":[0.1,0.2,0.3],\"rim\":[1.8,0.4,0.05],\"rim_width\":0.2}}' --by anna");
    film.ok("scene set looks.scarf '{\"kind\":\"material.film\",\"surface\":\"flat.slang\",\"values\":{\"colour\":[1.4,0.01,0.01]}}' --by anna");
    film.ok("scene set cube.look coat pillar.look scarf --by anna");
    film.ok("scene check");

    // Vector colour edit via canonical `looks.<name>.values.<key> [r,g,b]`.
    let set_scarf = film.ok("scene set looks.scarf.values.colour [0.05,0.85,0.25] --by anna");
    assert_eq!(set_scarf["data"]["check"]["failed"], 0, "{set_scarf}");
    let scene: Value = serde_json::from_str(&film.read("scene.json")).unwrap();
    assert_eq!(scene["looks"]["scarf"]["values"]["colour"], json!([0.05, 0.85, 0.25]));

    // Scalar edit, single-channel edit, and shorthand `<look>.<key>`.
    film.ok("scene set looks.coat.values.rim_width 0.35 --by anna");
    film.ok("scene set looks.coat.values.rim.0 2.25 --by anna");
    film.ok("scene set scarf.colour [0.15,0.35,0.95] --by anna");
    film.ok("scene check");
    let scene: Value = serde_json::from_str(&film.read("scene.json")).unwrap();
    assert_eq!(scene["looks"]["coat"]["values"]["rim_width"], json!(0.35));
    assert_eq!(scene["looks"]["coat"]["values"]["rim"], json!([2.25, 0.4, 0.05]));
    assert_eq!(scene["looks"]["scarf"]["values"]["colour"], json!([0.15, 0.35, 0.95]));
}

/// Compact 5-bone rigged GLB for CLI `rendom scene ik` integration testing.
fn cli_rigged_glb() -> Vec<u8> {
    let (mut data, mut views, mut accessors) = (Vec::<u8>::new(), Vec::new(), Vec::new());
    let mut add = |values: Vec<u8>, count: usize, kind: &str, number: u32, minmax: Option<([f32; 3], [f32; 3])>| {
        views.push(json!({"buffer": 0, "byteOffset": data.len(), "byteLength": values.len()}));
        data.extend(values);
        data.resize(data.len().next_multiple_of(4), 0);
        let mut acc = json!({"bufferView": views.len() - 1, "componentType": number, "count": count, "type": kind});
        if let Some((lo, hi)) = minmax {
            acc["min"] = json!(lo);
            acc["max"] = json!(hi);
        }
        accessors.push(acc);
        accessors.len() - 1
    };
    let floats = |all: &[f32]| all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let u16s = |all: &[u16]| all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let places = [[-0.2f32, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 2.0, 0.2]];
    let normals = [[0.0f32, 0.0, 1.0]; 3];
    let joints = [[0u16, 1, 0, 0], [1, 2, 0, 0], [2, 3, 0, 0]];
    let weights = [[0.5f32, 0.5, 0.0, 0.0]; 3];
    let indices = [0u16, 1, 2];
    let pos_acc = add(floats(places.as_flattened()), 3, "VEC3", 5126, Some(([-0.2, 0.0, 0.0], [0.2, 2.0, 0.2])));
    let nrm_acc = add(floats(normals.as_flattened()), 3, "VEC3", 5126, None);
    let jnt_acc = add(u16s(joints.as_flattened()), 3, "VEC4", 5123, None);
    let wgt_acc = add(floats(weights.as_flattened()), 3, "VEC4", 5126, None);
    let idx_acc = add(u16s(&indices), 3, "SCALAR", 5123, None);
    let mut ibms = Vec::new();
    for ty in [0.0f32, 0.8, 1.4, 2.0, 0.5] {
        ibms.extend_from_slice(&[
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, -ty, 0.0, 1.0,
        ]);
    }
    let ibm_acc = add(floats(&ibms), 5, "MAT4", 5126, None);
    let text = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 5]}],
        "nodes": [
            {"name": "hips", "children": [1, 4]},
            {"name": "upper", "translation": [0.0, 0.8, 0.0], "children": [2]},
            {"name": "lower", "translation": [0.0, 0.6, 0.0], "children": [3]},
            {"name": "hand", "translation": [0.0, 0.6, 0.0]},
            {"name": "head", "translation": [0.0, 0.5, 0.0]},
            {"name": "rig_mesh", "mesh": 0, "skin": 0}
        ],
        "skins": [{"joints": [0, 1, 2, 3, 4], "inverseBindMatrices": ibm_acc}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "JOINTS_0": jnt_acc, "WEIGHTS_0": wgt_acc},
            "indices": idx_acc
        }]}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": data.len()}]
    });
    let mut text = serde_json::to_vec(&text).unwrap();
    text.resize(text.len().next_multiple_of(4), b' ');
    let mut file = b"glTF".to_vec();
    for n in [2u32, (28 + text.len() + data.len()) as u32, text.len() as u32] {
        file.extend(n.to_le_bytes());
    }
    file.extend(b"JSON");
    file.extend(text);
    file.extend((data.len() as u32).to_le_bytes());
    file.extend(b"BIN\0");
    file.extend(data);
    file
}

#[test]
fn scene_ik_add_pin_show_check_and_rm() {
    let film = Film::boxes();
    // Add a strike to time.json so strike-based `at=step.hit+0.1` pinning is verified too.
    film.write(
        "time.json",
        &json!({"rate": [24, 1], "end": 144000, "strikes": {"step.hit": 48000}}).to_string(),
    );
    std::fs::create_dir_all(film.path("meshes")).unwrap();
    std::fs::write(film.path("meshes/rig.glb"), cli_rigged_glb()).unwrap();
    film.ok("scene mesh add rig meshes/rig.glb height=2 on=floor at=[4,0] --by anna");

    // 1. Show lists skeleton bones before any IK constraints exist.
    let shown0 = film.ok("scene ik show rig");
    assert_eq!(shown0["data"]["has_skeleton"], json!(true));
    assert_eq!(shown0["data"]["bones"], json!(["hips", "upper", "lower", "hand", "head"]));
    assert_eq!(shown0["data"]["ik"], json!([]));

    // 2. Typo bone name fails immediately with ik.unknown_bone + nearest-name hint; short chain fails with ik.short_chain.
    let bad_bone = film.refused(
        "scene ik add rig reach kind=two_bone bone=hnd target=[4.5,-0.2,1.2] --by anna",
        3,
        "ik.unknown_bone",
    );
    assert!(bad_bone["next"].as_str().unwrap().contains("hand"), "{bad_bone}");
    film.refused(
        "scene ik add rig bad kind=two_bone bone=hips target=[4.5,-0.2,1.2] --by anna",
        6,
        "ik.short_chain",
    );

    // 3. Add two_bone + look_at constraints.
    let added = film.ok(
        "scene ik add rig reach kind=two_bone bone=hand target=[4.5,-0.2,1.2] pole=[4.0,-1.5,1.2] space=world weight=1.0 --by anna",
    );
    assert_eq!(added["data"]["ik"]["chain"], json!(["upper", "lower", "hand"]));
    film.ok("scene ik add rig gaze kind=look_at bone=head target=[4.0,-3.0,1.5] max_angle=60 --by anna");

    // 4. Pin synchronized spline keyframes out of chronological order + strike offset -> sorted chronologically.
    film.ok("scene ik pin rig reach at=24f target=[4.6,-0.2,1.4] weight=1.0 pole=[4.2,-1.5,1.3] --by anna");
    film.ok("scene ik pin rig reach at=0f target=[3.6,-0.2,1.1] weight=0.0 --by anna");
    film.ok("scene ik pin rig reach at=step.hit+0.1 target=[4.8,-0.3,1.5] weight=1.0 --by anna");

    let shown = film.ok("scene ik show rig");
    assert_eq!(shown["data"]["ik"].as_array().unwrap().len(), 2);
    let x_keys = shown["data"]["tracks"]["rig.ik.reach.x"].as_array().unwrap();
    assert_eq!(x_keys.len(), 3, "{shown}");
    assert_eq!(x_keys[0]["at"], json!(0.0));
    assert_eq!(x_keys[0]["ease"], json!("spline"));
    assert_eq!(x_keys[1]["at"], json!(1.0));
    assert_eq!(x_keys[2]["at"], json!("step.hit+0.1"));
    assert_eq!(shown["data"]["tracks"]["rig.ik.reach.weight"].as_array().unwrap().len(), 3);
    assert_eq!(shown["data"]["tracks"]["rig.ik.reach.pole.x"].as_array().unwrap().len(), 1);

    // 5. Scene check passes 100% with the IK constraints & spline tracks.
    let checked = film.ok("scene check");
    assert_eq!(checked["data"]["failed"], json!(0), "{checked}");

    // 6. Remove `reach`: drops constraint and all `rig.ik.reach.*` tracks while preserving `gaze`.
    let removed = film.ok("scene ik rm rig reach --by anna");
    assert_eq!(removed["data"]["removed"]["tracks"].as_array().unwrap().len(), 7);
    let after = film.ok("scene ik show rig");
    assert_eq!(after["data"]["ik"].as_array().unwrap().len(), 1);
    assert_eq!(after["data"]["ik"][0]["name"], json!("gaze"));
    assert_eq!(after["data"]["tracks"], json!({}));
    film.ok("scene check");
}

fn cli_humanoid_glb(hip_y: f32, with_walk: bool) -> Vec<u8> {
    let (mut data, mut views, mut accessors) = (Vec::<u8>::new(), Vec::new(), Vec::new());
    let mut add = |values: Vec<u8>, count: usize, kind: &str, number: u32, minmax: Option<([f32; 3], [f32; 3])>| {
        views.push(json!({"buffer": 0, "byteOffset": data.len(), "byteLength": values.len()}));
        data.extend(values);
        data.resize(data.len().next_multiple_of(4), 0);
        let mut acc = json!({"bufferView": views.len() - 1, "componentType": number, "count": count, "type": kind});
        if let Some((lo, hi)) = minmax {
            acc["min"] = json!(lo);
            acc["max"] = json!(hi);
        }
        accessors.push(acc);
        accessors.len() - 1
    };
    let floats = |all: &[f32]| all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let u16s = |all: &[u16]| all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let places: [[f32; 3]; 3] = [[-0.1, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, hip_y * 1.5, 0.0]];
    let normals: [[f32; 3]; 3] = [[0.0, 0.0, 1.0]; 3];
    let joints: [[u16; 4]; 3] = [[0, 0, 0, 0]; 3];
    let weights: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0]; 3];
    let indices: [u16; 3] = [0, 1, 2];

    let pos_acc = add(floats(places.as_flattened()), 3, "VEC3", 5126, Some(([-0.1, 0.0, 0.0], [0.1, hip_y * 1.5, 0.0])));
    let nrm_acc = add(floats(normals.as_flattened()), 3, "VEC3", 5126, None);
    let jnt_acc = add(u16s(joints.as_flattened()), 3, "VEC4", 5123, None);
    let wgt_acc = add(floats(weights.as_flattened()), 3, "VEC4", 5126, None);
    let idx_acc = add(u16s(&indices), 3, "SCALAR", 5123, None);

    let ibm = |tx: f32, ty: f32| -> [f32; 16] {
        [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -tx, -ty, 0.0, 1.0]
    };
    let mut ibms = Vec::new();
    for (tx, ty) in [(0.0, hip_y), (0.0, hip_y * 1.25), (0.0, hip_y * 1.6), (-0.15, hip_y * 1.25), (-0.15, hip_y * 0.95), (-0.15, hip_y * 0.65)] {
        ibms.extend_from_slice(&ibm(tx, ty));
    }
    let ibm_acc = add(floats(&ibms), 6, "MAT4", 5126, None);

    let mut anims = Vec::new();
    if with_walk {
        let t_acc = add(floats(&[0.0, 0.5, 1.0]), 3, "SCALAR", 5126, None);
        let a = 0.4_f32;
        let r_acc = add(
            floats(&[
                0.0, 0.0, 0.0, 1.0,
                (a * 0.5).sin(), 0.0, 0.0, (a * 0.5).cos(),
                0.0, 0.0, 0.0, 1.0,
            ]),
            3,
            "VEC4",
            5126,
            None,
        );
        anims.push(json!({
            "name": "walk",
            "samplers": [{"input": t_acc, "interpolation": "LINEAR", "output": r_acc}],
            "channels": [{"sampler": 0, "target": {"node": 3, "path": "rotation"}}]
        }));
    } else {
        let t_acc = add(floats(&[0.0, 0.5]), 2, "SCALAR", 5126, None);
        let r_acc = add(floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]), 2, "VEC4", 5126, None);
        anims.push(json!({
            "name": "keep_me",
            "samplers": [{"input": t_acc, "interpolation": "LINEAR", "output": r_acc}],
            "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}]
        }));
    }

    let text = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 6]}],
        "nodes": [
            {"name": "pelvis", "translation": [0.0, hip_y, 0.0], "children": [1]},
            {"name": "torso", "translation": [0.0, hip_y * 0.25, 0.0], "children": [2, 3]},
            {"name": "head", "translation": [0.0, hip_y * 0.35, 0.0]},
            {"name": "uarm_L", "translation": [-0.15, 0.0, 0.0], "children": [4]},
            {"name": "farm_L", "translation": [0.0, -hip_y * 0.3, 0.0], "children": [5]},
            {"name": "hand_L", "translation": [0.0, -hip_y * 0.3, 0.0]},
            {"name": "actor_mesh", "mesh": 0, "skin": 0}
        ],
        "skins": [{"joints": [0, 1, 2, 3, 4, 5], "inverseBindMatrices": ibm_acc}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "JOINTS_0": jnt_acc, "WEIGHTS_0": wgt_acc},
            "indices": idx_acc
        }]}],
        "animations": anims,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": data.len()}]
    });
    let mut text = serde_json::to_vec(&text).unwrap();
    text.resize(text.len().next_multiple_of(4), b' ');
    let mut file = b"glTF".to_vec();
    for n in [2u32, (28 + text.len() + data.len()) as u32, text.len() as u32] {
        file.extend(n.to_le_bytes());
    }
    file.extend(b"JSON");
    file.extend(text);
    file.extend((data.len() as u32).to_le_bytes());
    file.extend(b"BIN\0");
    file.extend(data);
    file
}

#[test]
fn retarget_map_clip_and_scene_retarget_show_set_rm() {
    let film = Film::boxes();
    std::fs::create_dir_all(film.path("meshes")).unwrap();
    std::fs::create_dir_all(film.path("maps")).unwrap();
    std::fs::write(film.path("meshes/src.glb"), cli_humanoid_glb(1.0, true)).unwrap();
    std::fs::write(film.path("meshes/tgt.glb"), cli_humanoid_glb(0.6, false)).unwrap();

    // 1. `rendom retarget map` builds map JSON and reports chains + hip ratio.
    let mapped = film.ok("retarget map meshes/src.glb meshes/tgt.glb --out maps/s2t.json --json");
    assert!((mapped["data"]["hip_height_ratio"].as_f64().unwrap() - 0.6).abs() < 1e-3, "{mapped}");
    assert!(mapped["data"]["chains"].as_array().unwrap().len() >= 3, "{mapped}");

    // 2. `rendom retarget clip` bakes valid GLB keeping target's existing clip (`keep_me`) intact.
    let baked = film.ok("retarget clip meshes/src.glb walk --to meshes/tgt.glb --map maps/s2t.json --out meshes/tgt_walk.glb --fps 24");
    assert_eq!(baked["data"]["clip"], json!("walk"));
    let baked_mesh = rendom_mesh::Mesh::read(&film.path("meshes/tgt_walk.glb")).unwrap();
    let skel = baked_mesh.skeleton.as_ref().unwrap();
    assert!(skel.clip_index("keep_me").is_some(), "existing target clip must be preserved");
    assert!(skel.clip_index("walk").is_some(), "baked clip must be present");

    // 3. `rendom scene retarget show|set|rm` + structured error codes.
    film.ok("scene mesh add actor meshes/tgt.glb height=1 on=floor at=[4,0] --by anna");
    let shown0 = film.ok("scene retarget show actor");
    assert_eq!(shown0["data"]["retarget"], Value::Null);

    film.refused(
        "scene retarget set actor from=meshes/src.glb clip=missing_clip --by anna",
        3,
        "retarget.unknown_clip",
    );
    film.refused(
        "scene retarget set actor from=meshes/src.glb clip=walk map=maps/nope.json --by anna",
        3,
        "retarget.invalid",
    );
    film.refused(
        "scene retarget set cube from=meshes/src.glb clip=walk --by anna",
        6,
        "retarget.no_skeleton",
    );

    let set_ans = film.ok("scene retarget set actor from=meshes/src.glb clip=walk map=maps/s2t.json --by anna");
    assert_eq!(set_ans["data"]["retarget"]["clip"], json!("walk"));
    let shown1 = film.ok("scene retarget show actor");
    assert_eq!(shown1["data"]["retarget"]["from"], json!("meshes/src.glb"));
    assert_eq!(shown1["data"]["retarget"]["clip"], json!("walk"));
    assert_eq!(film.ok("scene check")["data"]["failed"], json!(0));

    film.ok("scene retarget rm actor --by anna");
    assert_eq!(film.ok("scene retarget show actor")["data"]["retarget"], Value::Null);
    assert_eq!(film.ok("scene check")["data"]["failed"], json!(0));
}

#[test]
fn scene_wind_and_cloth_round_trip() {
    let film = Film::boxes();
    std::fs::create_dir_all(film.path("meshes")).unwrap();
    std::fs::write(film.path("meshes/rig.glb"), cli_rigged_glb()).unwrap();
    film.ok("scene mesh add rig meshes/rig.glb height=2 on=floor at=[4,0] --by anna");
    film.ok("scene cloth add rig panel kind=light_scarf bones='[\"upper\",\"lower\",\"hand\"]' --by anna");
    film.ok("scene cloth set rig panel bones=upper,lower,hand weight=0.25 --by anna");
    for (list, message) in [("upper,,hand", "empty bone name"), ("upper,missing", "unknown bone \"missing\"")] {
        let error = film.refused(&format!("scene cloth set rig panel bones={list} --by anna"), 2, "cli.usage");
        assert!(error["message"].as_str().unwrap().contains(message), "{error}");
    }
    let shown = film.ok("scene cloth show rig");
    assert_eq!(shown["data"]["cloth"][0]["weight"], json!(0.25));
    assert_eq!(shown["data"]["cloth"][0]["bones"], json!(["upper", "lower", "hand"]));
    film.ok("scene wind set windy_ridge --by anna");
    film.ok("scene wind key at=2 speed=9 --by anna");
    film.ok("scene wind key at=1 gust_strength=0.75 --by anna");
    film.ok("scene wind key at=2 direction=90 --by anna");
    film.ok("scene check");
    let shown = film.ok("scene wind show");
    assert_eq!(shown["data"]["settings"]["keys"], json!([
        {"at":1.0, "gust_strength":0.75}, {"at":2.0, "speed":9.0, "direction":90.0},
    ]));
    film.ok("scene wind rm --by anna");
    assert_eq!(film.ok("scene wind show")["data"]["wind"], json!(null));
    film.ok("scene cloth rm rig panel --by anna");
    assert_eq!(film.ok("scene cloth show rig")["data"]["cloth"], json!([]));
}

/// Minimal glTF 2.0 `.glb` builder from engine Z-up positions and triangle indices.
/// Converts engine `(X, Y, Z)` to glTF Y-up `(X, Z, -Y)` so `Mesh::read` recovers exact `(X, Y, Z)`.
fn cli_mesh_glb(engine_positions: &[[f32; 3]], indices: &[u16]) -> Vec<u8> {
    let mut bin = Vec::new();
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for &[ex, ey, ez] in engine_positions {
        let gp = [ex, ez, -ey];
        for k in 0..3 {
            min_p[k] = min_p[k].min(gp[k]);
            max_p[k] = max_p[k].max(gp[k]);
            bin.extend(gp[k].to_le_bytes());
        }
    }
    let idx_offset = bin.len();
    for &i in indices {
        bin.extend(i.to_le_bytes());
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let gltf = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "surface"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": engine_positions.len() * 12, "target": 34962},
            {"buffer": 0, "byteOffset": idx_offset, "byteLength": indices.len() * 2, "target": 34963}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": engine_positions.len(), "type": "VEC3", "min": min_p, "max": max_p},
            {"bufferView": 1, "componentType": 5123, "count": indices.len(), "type": "SCALAR"}
        ]
    });
    let mut text = gltf.to_string().into_bytes();
    while !text.len().is_multiple_of(4) {
        text.push(b' ');
    }
    let total = 12 + 8 + text.len() + 8 + bin.len();
    let mut file = Vec::with_capacity(total);
    file.extend(b"glTF");
    file.extend(2u32.to_le_bytes());
    file.extend((total as u32).to_le_bytes());
    file.extend((text.len() as u32).to_le_bytes());
    file.extend(b"JSON");
    file.extend(text);
    file.extend((bin.len() as u32).to_le_bytes());
    file.extend(b"BIN\0");
    file.extend(bin);
    file
}

/// Sloping terrain mesh spanning X in [-10, 10], Y in [-10, 10], with Z(x, y) = 0.5 * (y + 10)
/// (0 m at y = -10, 5 m at y = 0, 10 m at y = +10).
fn cli_slope_glb() -> Vec<u8> {
    let pts = [
        [-10.0, -10.0, 0.0],
        [10.0, -10.0, 0.0],
        [10.0, 10.0, 10.0],
        [-10.0, 10.0, 10.0],
    ];
    cli_mesh_glb(&pts, &[0, 1, 2, 0, 2, 3])
}

/// Flat-top unit box mesh spanning [-0.5, 0.5] in X/Y and [0, 1] in Z.
fn cli_flat_box_glb() -> Vec<u8> {
    let pts = [
        [-0.5, -0.5, 0.0],
        [0.5, -0.5, 0.0],
        [0.5, 0.5, 0.0],
        [-0.5, 0.5, 0.0],
        [-0.5, -0.5, 1.0],
        [0.5, -0.5, 1.0],
        [0.5, 0.5, 1.0],
        [-0.5, 0.5, 1.0],
    ];
    let idx = [
        0, 2, 1, 0, 3, 2, // bottom
        4, 5, 6, 4, 6, 7, // top
        0, 1, 5, 0, 5, 4, // -Y
        2, 3, 7, 2, 7, 6, // +Y
        0, 4, 7, 0, 7, 3, // -X
        1, 2, 6, 1, 6, 5, // +X
    ];
    cli_mesh_glb(&pts, &idx)
}

#[test]
fn on_sloping_mesh_sink_flat_box_copies_and_probe_xy() {
    let film = Film::boxes();
    std::fs::create_dir_all(film.path("meshes")).unwrap();
    std::fs::write(film.path("meshes/headland.glb"), cli_slope_glb()).unwrap();
    std::fs::write(film.path("meshes/plinth.glb"), cli_flat_box_glb()).unwrap();

    // 1. Add sloping mesh headland (Z in [0, 10], z(x, y) = 0.5 * (y + 10) + 0 = 0.5*(y+10),
    //    shifted to X=[10..30], Y=[-10..10] so it does not overlap existing boxes at origin).
    film.ok("scene mesh add headland meshes/headland.glb height=10 at=[20,0,5] hangs=terrain --by anna");
    assert_eq!(film.ok("scene check")["data"]["failed"], json!(0));

    // 2. Query surface height via `rendom probe --xy`.
    let q_low = film.ok("probe headland --xy 22,-4");
    assert!((q_low["data"]["height_m"].as_f64().unwrap() - 3.0).abs() < 1e-3, "{q_low}");
    assert!((q_low["data"]["box_top_m"].as_f64().unwrap() - 10.0).abs() < 1e-3, "{q_low}");
    assert_eq!(q_low["data"]["on_surface"], json!(true));
    assert_eq!(q_low["data"]["from_mesh"], json!(true));

    let q_high = film.ok("probe headland --xy 18,4");
    assert!((q_high["data"]["height_m"].as_f64().unwrap() - 7.0).abs() < 1e-3, "{q_high}");

    let q_miss = film.ok("probe headland --xy 99,99");
    assert_eq!(q_miss["data"]["on_surface"], json!(false));
    assert!(q_miss["data"]["height_m"].is_null());

    // Scene-wide height query finds headland at (22, -4) without naming it.
    let q_any = film.ok("probe --xy 22,-4");
    assert_eq!(q_any["data"]["surface"], json!("headland"));
    assert!((q_any["data"]["height_m"].as_f64().unwrap() - 3.0).abs() < 1e-3, "{q_any}");

    // 3. `on=headland at=[22,-4]` stands on real surface (z=3.0 -> centre z=5.0), NOT box top (10.0).
    film.ok("scene add tower class=free size_reason=test size=[2,2,4] on=headland at=[22,-4] --by anna");
    assert_eq!(film.ok("scene check")["data"]["failed"], json!(0));
    let tower_at = film.ok("scene show tower")["data"]["objects"][0]["at"].clone();
    assert!((tower_at[2].as_f64().unwrap() - 5.0).abs() < 1e-3, "{tower_at}");
    let p_tower = film.ok("probe tower --at 0f");
    assert_eq!(p_tower["data"]["tower"]["stands_on"], json!("headland"));
    assert!(p_tower["data"]["tower"]["gap_m"].as_f64().unwrap().abs() < 1e-3, "{p_tower}");

    // 4. Optional `sink=0.25` sinks foot into slope cleanly with zero check failures or false hints.
    film.ok("scene add cabin class=free size_reason=test size=[3,3,4] on=headland at=[18,4] sink=0.25 --by anna");
    assert_eq!(film.ok("scene check")["data"]["failed"], json!(0));
    let cabin_at = film.ok("scene show cabin")["data"]["objects"][0]["at"].clone();
    assert!((cabin_at[2].as_f64().unwrap() - 8.75).abs() < 1e-3, "{cabin_at}");
    let p_cabin = film.ok("probe cabin --at 0f");
    assert_eq!(p_cabin["data"]["cabin"]["stands_on"], json!("headland"));
    assert!((p_cabin["data"]["cabin"]["gap_m"].as_f64().unwrap() + 0.25).abs() < 1e-3, "{p_cabin}");
    assert!((p_cabin["data"]["cabin"]["sink_m"].as_f64().unwrap() - 0.25).abs() < 1e-3, "{p_cabin}");

    // Floating above the real slope (foot=6.0 vs slope=3.0) is still refused even though inside AABB [0, 10]!
    film.refused(
        "scene add bad_box class=free size_reason=test size=[1,1,2] at=[22,-4,7.0] --by anna",
        6,
        "place.floating",
    );

    // 5. Flat box support (both solid floor and flat-top mesh plinth) stays exact AABB top.
    film.ok("scene mesh add plinth meshes/plinth.glb height=2 at=[-12,0] on=floor --by anna");
    film.ok("scene add statue class=free size_reason=test size=[1,1,2] on=plinth at=[-12,0] --by anna");
    let statue_at = film.ok("scene show statue")["data"]["objects"][0]["at"].clone();
    assert!((statue_at[2].as_f64().unwrap() - 3.0).abs() < 1e-4, "{statue_at}");
    assert_eq!(film.ok("scene check")["data"]["failed"], json!(0));

    // 6. Repeated copies on a sloping mesh: each copy stands at its own (x, y) elevation!
    film.ok("scene add post class=free size_reason=test size=[0.6,0.6,2] on=headland at=[26,0] --by anna");
    film.ok("scene repeat post --count 3 --along y --gap 3.4 --by anna");
    assert_eq!(film.ok("scene check")["data"]["failed"], json!(0));
    let post1 = film.ok("scene show post/1")["data"]["objects"][0]["at"].clone();
    let post2 = film.ok("scene show post/2")["data"]["objects"][0]["at"].clone();
    let post3 = film.ok("scene show post/3")["data"]["objects"][0]["at"].clone();
    // post/1 at y=-4 (z=3+1=4), post/2 at y=0 (z=5+1=6), post/3 at y=4 (z=7+1=8).
    assert!((post1[2].as_f64().unwrap() - 4.0).abs() < 1e-3, "{post1}");
    assert!((post2[2].as_f64().unwrap() - 6.0).abs() < 1e-3, "{post2}");
    assert!((post3[2].as_f64().unwrap() - 8.0).abs() < 1e-3, "{post3}");

    // 7. `Build::Copies` as a support (`on=boulders`) AND standing `on=headland`.
    let mut raw: Value = serde_json::from_str(&film.read("scene.json")).unwrap();
    let look = raw["objects"][1]["look"].clone();
    raw["models"] = json!({
        "boulder": [{
            "name": "boulder_m",
            "class": "free",
            "size_reason": "test",
            "size": [2, 2, 2],
            "at": [0, 0, 1],
            "look": look,
            "build": {"kind": "mesh", "file": "meshes/plinth.glb", "digest": rendom_core::Digest::of(&std::fs::read(film.path("meshes/plinth.glb")).unwrap()).to_string()}
        }]
    });
    raw["objects"].as_array_mut().unwrap().push(json!({
        "name": "boulders",
        "class": "free",
        "size_reason": "two stepping boulders",
        "size": [10, 4, 6],
        "at": [-20, 0, 3],
        "hangs": "stepped boulders",
        "look": look,
        "build": {
            "kind": "copies",
            "of": ["boulder"],
            "table": {
                "id": {"u32": [1, 2]},
                "rest_place": {"vec3": [[-3, 0, -3], [3, 0, 0]]}
            }
        }
    }));
    film.write("scene.json", &serde_json::to_string_pretty(&raw).unwrap());
    // Boulder 1: origin (-23, 0, 0), part at +1 z with h=2 -> top at z = 2.0.
    // Boulder 2: origin (-17, 0, 3), part at +1 z with h=2 -> top at z = 5.0.
    let q_b1 = film.ok("probe boulders --xy -23,0");
    assert!((q_b1["data"]["height_m"].as_f64().unwrap() - 2.0).abs() < 1e-3, "{q_b1}");
    let q_b2 = film.ok("probe boulders --xy -17,0");
    assert!((q_b2["data"]["height_m"].as_f64().unwrap() - 5.0).abs() < 1e-3, "{q_b2}");

    film.ok("scene add lantern class=block size=[0.5,0.5,1] on=boulders at=[-23,0] --by anna");
    assert_eq!(film.ok("scene check")["data"]["failed"], json!(0));
    let lantern_at = film.ok("scene show lantern")["data"]["objects"][0]["at"].clone();
    assert!((lantern_at[2].as_f64().unwrap() - 2.5).abs() < 1e-3, "{lantern_at}");

    // 8. A `Build::Copies` object itself standing `on=headland` adjusts each copy row to the slope.
    let mut raw: Value = serde_json::from_str(&film.read("scene.json")).unwrap();
    raw["objects"].as_array_mut().unwrap().push(json!({
        "name": "slope_rocks",
        "class": "free",
        "size_reason": "copies on slope",
        "size": [4, 10, 2],
        "at": [14, 0],
        "on": "headland",
        "sink": 0.1,
        "look": look,
        "build": {
            "kind": "copies",
            "of": ["boulder"],
            "table": {
                "id": {"u32": [1, 2]},
                "rest_place": {"vec3": [[0, -4, -1], [0, 4, -1]]}
            }
        }
    }));
    film.write("scene.json", &serde_json::to_string_pretty(&raw).unwrap());
    assert_eq!(film.ok("scene check")["data"]["failed"], json!(0));
    // At (14, 0) slope height = 5.0 m, sink = 0.1 -> centre z = 5.0 + 1.0 - 0.1 = 5.9 m.
    let sr_at = film.ok("scene show slope_rocks")["data"]["objects"][0]["at"].clone();
    assert!((sr_at[2].as_f64().unwrap() - 5.9).abs() < 1e-3, "{sr_at}");
}

#[test]
fn place_floating_mesh_add_hint_runs_and_batch_failure_says_nothing_applied() {
    let film = Film::boxes();
    std::fs::create_dir_all(film.path("meshes")).unwrap();
    std::fs::write(film.path("meshes/stone.glb"), cli_flat_box_glb()).unwrap();

    // 1. `scene mesh add` floating above floor must NOT suggest `scene apply "mesh add ..."`,
    //    must name `hangs=<reason>`, and its suggested command must execute cleanly when typed.
    let err = film.refused(
        "scene mesh add rock meshes/stone.glb height=1 at=[4,0,5] --by anna",
        6,
        "place.floating",
    );
    let next = err["next"].as_str().unwrap();
    assert!(!next.contains("apply \"mesh add"), "broken apply hint: {next}");
    assert!(next.contains("hangs=<reason>"), "missing hangs=<reason>: {next}");
    let runnable = next.split(" (or add").next().unwrap();
    let dry = film.ok(runnable);
    assert_eq!(dry["data"]["dry_run"], json!(true), "{dry}");
    // Committing with hangs=<reason> also succeeds cleanly.
    film.ok("scene mesh add rock meshes/stone.glb height=1 at=[4,0,5] hangs=floating --by anna");
    assert_eq!(film.ok("scene check")["data"]["failed"], json!(0));

    // 2. Failing `scene set` batch and `scene apply` batch both say "nothing was applied" and write nothing.
    let yaw_before = film.ok("scene show cube")["data"]["written"]["yaw"].clone();
    let set_err = film.refused(
        "scene set cube.yaw 25 missing_obj.yaw 10 --by anna",
        3,
        "scene.unknown_name",
    );
    assert!(
        set_err["message"].as_str().unwrap().contains("nothing was applied"),
        "{set_err}"
    );
    assert_eq!(film.ok("scene show cube")["data"]["written"]["yaw"], yaw_before);

    let apply_err = film.refused(
        "scene apply \"set cube.yaw 25\" \"set missing_obj.yaw 10\" --by anna",
        3,
        "scene.unknown_name",
    );
    assert!(
        apply_err["message"].as_str().unwrap().contains("nothing was applied"),
        "{apply_err}"
    );
    assert_eq!(film.ok("scene show cube")["data"]["written"]["yaw"], yaw_before);
}
