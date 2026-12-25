//! `rendom watch` as a user has it: the program stays, a file is saved, and the picture is there.

use rendom_output::read_png;
use serde_json::Value;
use std::io::{BufRead, BufReader, Lines};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};

const FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/first");

struct Watch {
    child: Child,
    lines: Lines<BufReader<ChildStdout>>,
}

impl Watch {
    fn next(&mut self) -> Value {
        serde_json::from_str(&self.lines.next().expect("the program has ended").unwrap()).unwrap()
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn change(path: &Path, from: &str, to: &str) {
    let text = std::fs::read_to_string(path).unwrap();
    assert!(text.contains(from), "{from}");
    std::fs::write(path, text.replacen(from, to, 1)).unwrap();
}

#[test]
fn a_save_gives_the_picture_that_a_new_start_would_give() {
    let folder = tempfile::tempdir().unwrap();
    for entry in std::fs::read_dir(FOLDER).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), folder.path().join(entry.file_name())).unwrap();
    }
    let program = env!("CARGO_BIN_EXE_rendom");
    let words = ["--at", "22f", "--samples", "4"];
    let mut child = Command::new(program)
        .args(["watch", "--pictures", "5", "--quality", "draft", "--out", "seen.png"])
        .args(words)
        .current_dir(folder.path())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut watch = Watch { child, lines };
    let seen = || read_png(&folder.path().join("seen.png")).unwrap();
    let first = watch.next();
    assert_eq!((&first["ok"], &first["data"]["picture"]), (&true.into(), &1.into()), "{first}");
    let first = seen();

    // a mistake is told, and the last picture stays
    let shader = folder.path().join("grey_stone.slang");
    change(&shader, "hit.normal", "hit.norml");
    let wrong = watch.next();
    assert_eq!((&wrong["ok"], &wrong["error"]["code"]), (&false.into(), &"shader.compile".into()), "{wrong}");
    assert!(seen() == first);
    change(&shader, "hit.norml", "hit.normal");
    let mended = watch.next();
    assert_eq!(mended["ok"], true, "{mended}");
    assert!(seen() == first);

    let scene = folder.path().join("scene.json");
    change(&scene, "\"seed\": 11", "\"seed\": 12");
    let saved = watch.next();
    assert_eq!(saved["data"]["saved"].as_array().unwrap().len(), 1, "{saved}");
    assert!(saved["data"]["since_save_ms"].as_f64().unwrap() > 0.0);
    let after = seen();
    let alone = Command::new(program).args(["frame", "--out", "alone.png"]).args(words).current_dir(folder.path()).output().unwrap();
    assert!(alone.status.success());
    assert!(after == read_png(&folder.path().join("alone.png")).unwrap());

    // half a file is no mistake: the whole one follows at once
    let text = std::fs::read_to_string(&scene).unwrap();
    std::fs::write(&scene, &text[..text.len() / 2]).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(30));
    std::fs::write(&scene, text.replace("\"seed\": 12", "\"seed\": 11")).unwrap();
    let last = watch.next();
    assert_eq!((&last["ok"], &last["data"]["picture"]), (&true.into(), &5.into()), "{last}");
    assert!(seen() == first);
    assert!(watch.child.wait().unwrap().success(), "it ends after so many pictures");

    let short = Command::new(program).args(["watch", "--at", "22f", "--pictures", "1"]).current_dir(folder.path()).output().unwrap();
    let short: Value = serde_json::from_slice(&short.stdout).unwrap();
    assert_eq!(short["data"]["quality"], "clay", "{short}");
}
