//! The program needs no source folder.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

const PROGRAM: &str = env!("CARGO_BIN_EXE_rendom");
const SWITCH: &str = rendom_shader::SWITCH;

fn root() -> PathBuf {
    std::path::absolute(Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap()
}

/// A path of the source tree that the program opens at run time was put into it when it was built: it starts in any
/// folder, and nobody tells it where its source lies. So no such path may stand in its bytes.
#[test]
fn no_path_of_the_source_tree_stands_in_the_program() {
    // `/../..` is gone in the absolute path
    let root = root().to_string_lossy().replace('\\', "/").to_lowercase();
    let plain = |bytes: &[u8]| -> Vec<u8> {
        let one = |b: &u8| {
            if *b == b'\\' {
                b'/'
            } else {
                b.to_ascii_lowercase()
            }
        };
        bytes.iter().map(one).collect()
    };
    let program = plain(&std::fs::read(PROGRAM).unwrap());
    let found = |tree: &str| -> Vec<String> {
        let tree = tree.as_bytes();
        let starts = program
            .windows(tree.len())
            .enumerate()
            .filter(|(_, w)| *w == tree);
        let word = |at: usize| {
            let bytes = &program[at..];
            let end = bytes
                .iter()
                .position(|b| !(b' '..=b'~').contains(b))
                .unwrap_or(bytes.len());
            String::from_utf8_lossy(&bytes[..end.min(200)]).into_owned()
        };
        // the name of the file with the debug information, for debuggers
        starts
            .map(|(at, _)| word(at))
            .filter(|path| !path.ends_with(".pdb"))
            .collect()
    };
    let paths = found(&root);
    assert!(
        paths.is_empty(),
        "{} paths, the first ones: {:#?}",
        paths.len(),
        &paths[..paths.len().min(5)]
    );
    // it would find one: this path does stand there
    let tools = option_env!("RENDOM_TOOLS").unwrap_or("C:/Developer/art-engine-refs/tools");
    assert!(!found(&tools.replace('\\', "/").to_lowercase()).is_empty());
}

struct Away(tempfile::TempDir);

impl Away {
    /// The program and a film, alone in a folder with an empty cache.
    fn new() -> Self {
        let away = Self(tempfile::tempdir().unwrap());
        std::fs::copy(PROGRAM, away.0.path().join("rendom.exe")).unwrap();
        for file in std::fs::read_dir(root().join("tests/fixtures/first")).unwrap() {
            let file = file.unwrap();
            std::fs::copy(file.path(), away.0.path().join(file.file_name())).unwrap();
        }
        away
    }

    fn run(&self, words: &[&str], tree: Option<&Path>) -> Value {
        let folder = self.0.path();
        let mut command = Command::new(folder.join("rendom.exe"));
        command
            .args(words)
            .current_dir(folder)
            .env("RENDOM_CACHE", folder.join("cache"));
        command.env_remove(SWITCH);
        if let Some(tree) = tree {
            command.env(SWITCH, tree);
        }
        let out = command.output().unwrap();
        serde_json::from_slice(&out.stdout).unwrap_or_else(|_| panic!("{words:?}: {out:?}"))
    }

    fn still(&self, name: &str, tree: Option<&Path>) -> Value {
        self.run(
            &[
                "frame",
                "--scene",
                "scene.json",
                "--at",
                "24f",
                "--samples",
                "2",
                "--out",
                name,
            ],
            tree,
        )
    }

    fn bytes(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.path().join(name)).unwrap()
    }
}

fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let to = to.join(entry.file_name());
        match entry.path().is_dir() {
            true => copy(&entry.path(), &to),
            false => std::fs::copy(entry.path(), to).map(drop).unwrap(),
        }
    }
}

#[test]
fn the_program_draws_alone_and_a_switch_shows_changed_shaders() {
    let away = Away::new();
    let drawn = away.still("program.png", None);
    assert_eq!(drawn["ok"], true, "{drawn}");
    let job = away.run(
        &[
            "render",
            "draft",
            "--scene",
            "scene.json",
            "--range",
            "24f..25f",
            "--out",
            "drawn",
        ],
        None,
    );
    assert_eq!(job["ok"], true, "{job}");
    let list = Path::new(job["data"]["job_dir"].as_str().unwrap()).join("job.json");
    let list: Value =
        serde_json::from_slice(&std::fs::read(away.0.path().join(list)).unwrap()).unwrap();
    let list: Vec<&str> = list["shaders"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap())
        .collect();
    for name in [
        "look/surface.slang",
        "rendom/shading/stone.slang",
        "rendom/accel.slang",
    ] {
        assert!(
            list.contains(&name),
            "the identity of a frame leaves out {name}: {list:?}"
        );
    }
    let doctor = |tree| away.run(&["doctor", "--min-free-gb", "0"], tree);
    assert_eq!(doctor(None)["data"]["engine_shaders"]["source"], "program");

    // a working tree with the same shaders gives the same picture
    let tree = tempfile::tempdir().unwrap();
    for owner in [
        "core", "geometry", "look", "motion", "render", "shader", "shading",
    ] {
        let inside = format!("crates/rendom-{owner}/slang");
        copy(&root().join(&inside), &tree.path().join(&inside));
    }
    let tree = Some(tree.path());
    let told = &doctor(tree)["data"]["engine_shaders"];
    assert_eq!(told["source"], "working tree");
    let named = told["tree"].as_str().unwrap().replace('\\', "/");
    assert_eq!(named, tree.unwrap().to_string_lossy().replace('\\', "/"));
    assert_eq!(away.still("tree.png", tree)["ok"], true);
    assert!(away.bytes("tree.png") == away.bytes("program.png"));

    // the frame counts as drawn with that tree too, until a shader of it changes, a shared one as well
    let again = |tree| {
        let words = [
            "render",
            "draft",
            "--scene",
            "scene.json",
            "--range",
            "24f..25f",
            "--out",
            "drawn",
            "--dry-run",
        ];
        away.run(&words, tree)["data"]["frames"]["up_to_date"]["count"].clone()
    };
    assert_eq!((again(None), again(tree)), (1.into(), 1.into()));
    let stone = tree
        .unwrap()
        .join("crates/rendom-shading/slang/rendom/shading/stone.slang");
    std::fs::write(
        &stone,
        format!("{}\n// another\n", std::fs::read_to_string(&stone).unwrap()),
    )
    .unwrap();
    assert_eq!((again(None), again(tree)), (1.into(), 0.into()));

    // a changed one is seen at once, and only through the switch
    let finish = tree.unwrap().join("crates/rendom-look/slang/finish.slang");
    let text = std::fs::read_to_string(&finish).unwrap();
    std::fs::write(&finish, format!("{text}\nthis is no shader;\n")).unwrap();
    let broken = away.still("broken.png", tree);
    let line = text.lines().count() + 2;
    assert_eq!(broken["ok"], false, "{broken}");
    assert_eq!(broken["error"]["line"], line, "{broken}");
    let file = broken["error"]["file"].as_str().unwrap();
    assert!(
        Path::new(file).is_file() && file.ends_with("rendom-look/slang/finish.slang"),
        "{file}"
    );
    assert_eq!(away.still("again.png", None)["ok"], true);
    assert!(away.bytes("again.png") == away.bytes("program.png"));

    // a switch that leads nowhere is said, not passed over
    let nowhere = away.still("nowhere.png", Some(away.0.path()));
    assert_eq!(nowhere["error"]["code"], "shader.no_tree", "{nowhere}");
    assert_eq!(
        doctor(Some(away.0.path()))["error"]["code"],
        "doctor.failed"
    );
}
