//! The module `names` of a film's shader, and the numbers behind it.
//!
//! A shader finds in it only what its own text speaks of, and the text of the module stays the same whatever else the
//! scene holds: another object, track or value compiles nothing anew.
//!
//! **Places.** `VALUE_WALK` is the place of the track `walk` in `film_values`, with its neighbours beside it in the order
//! of the names: films write a whole figure into tracks and read `filmValue(VALUE_AAF0000 + 96 * i + j)`. So each name a
//! text uses has a window of its own, with the name in the middle and all tracks around it as they always stood. Its place
//! follows from the text of the shader alone. A window has room for many more tracks than there are; only when their
//! number outgrows it (more than 512, then 1,024, and so on) the places change.
//!
//! **Doubt.** A text may do more with places than add to one: compare two, or build a name out of pieces (`##`). Then it
//! gets all names, and the places stand close together as before; such a shader compiles anew when tracks come or go.

use crate::error::refused;
use crate::values::{COPY_ROWS, buffer_name, known, slang, word};
use rendom_core::{Error, Name};
use rendom_look::Module;
use rendom_scene::{FrameState, Look, Scene};
use rendom_shader::read_file;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Tracks and values of a look that have room in a window of the smallest size.
const TRACKS: usize = 512;
const VALUES: usize = 32;

/// What the text of a shader and of all it includes speaks of.
#[derive(Debug, Default)]
struct Spoken {
    words: BTreeSet<String>,
    /// A name may be meant that does not stand there.
    all: bool,
    /// Two places are, or may be, set against each other.
    relates: bool,
}

/// The text without comments; what stood there is a blank.
fn without_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('/') {
        let (before, from) = rest.split_at(at);
        out += before;
        rest = if from.starts_with("//") {
            &from[from.find('\n').unwrap_or(from.len())..]
        } else if from.starts_with("/*") {
            out.push(' ');
            from.find("*/").map_or("", |end| &from[end + 2..])
        } else {
            out.push('/');
            &from[1..]
        };
    }
    out + rest
}

/// What a line takes in: `None` if nothing, `Some(None)` if nobody can tell from the line alone.
fn taken(line: &str) -> Option<Option<String>> {
    let line = line.trim();
    if let Some(what) = line.strip_prefix('#').map(str::trim_start).and_then(|line| line.strip_prefix("include")) {
        let what = what.trim();
        let inside = what.strip_prefix('"').and_then(|what| what.split_once('"'));
        let inside = inside.or_else(|| what.strip_prefix('<').and_then(|what| what.split_once('>')));
        return Some(inside.map(|(file, _)| file.to_owned()));
    }
    let what = ["import", "__exported import", "__include"].into_iter().find_map(|word| line.strip_prefix(word))?;
    let what = what.strip_prefix(char::is_whitespace)?.split(';').next().unwrap_or_default().trim();
    let file = match what.strip_prefix('"') {
        Some(file) => file.trim_end_matches('"').to_owned(),
        None => what.replace('.', "/").replace('_', "-"),
    };
    Some(Some(if file.ends_with(".slang") { file } else { format!("{file}.slang") }))
}

/// Folders of the engine in which its modules lie.
const ENGINE: [&str; 8] = [
    "<rendom>",
    "<rendom>/core",
    "<rendom>/look",
    "<rendom>/look/styles",
    "<rendom>/motion",
    "<rendom>/geometry",
    "<rendom>/render",
    "<rendom>/shader",
];

impl Spoken {
    /// Reads the file and all it takes in. `folder` is that of the film.
    fn of(file: &Path, folder: &Path) -> Self {
        let mut spoken = Self::default();
        let mut open = vec![file.to_owned()];
        let mut seen = BTreeSet::new();
        let beside = file.parent().unwrap_or(folder).to_owned();
        while let Some(path) = open.pop() {
            if !seen.insert(path.clone()) {
                continue;
            }
            // a file that is not there is an error of the compiler, which names it better
            let Some(bytes) = read_file(&path) else {
                continue;
            };
            let text = without_comments(&String::from_utf8_lossy(&bytes));
            spoken.take(&text);
            for line in text.lines() {
                let Some(what) = taken(line) else { continue };
                let Some(what) = what else {
                    spoken.all = true;
                    continue;
                };
                if ["names.slang", "look_params.slang"].contains(&what.as_str()) {
                    continue;
                }
                let own = path.parent().unwrap_or(folder);
                // Slang writes a module `lamp_posts` as `lamp-posts.slang` or as it is
                let ways = [what.clone(), what.replace('-', "_")];
                let near = [own, &beside, folder].into_iter();
                let mut near = near.flat_map(|dir| ways.iter().map(|way| dir.join(way)));
                let found: Option<PathBuf> = near.find(|path| read_file(path).is_some());
                match found {
                    Some(path) => open.push(path),
                    // the engine's own files speak of no name of a film, except its styles, which are found above
                    None => {
                        let mut engine = ENGINE.iter().flat_map(|dir| ways.iter().map(move |way| format!("{dir}/{way}")));
                        let known = engine.any(|path| read_file(path).is_some());
                        spoken.all |= !known && !what.starts_with("rendom/");
                    }
                }
            }
        }
        spoken
    }

    /// The words of a text without comments.
    fn take(&mut self, text: &str) {
        self.all |= text.contains("##");
        let part = |c: char| c.is_alphanumeric() || c == '_';
        let mut at = 0;
        while let Some(start) = text[at..].find(part).map(|start| at + start) {
            let end = text[start..].find(|c| !part(c)).map_or(text.len(), |len| start + len);
            let word = &text[start..end];
            if ["OBJECT_", "VALUE_", "LOOK_", "piece_"].iter().any(|kind| word.starts_with(kind)) {
                self.words.insert(word.to_owned());
                if word.starts_with("VALUE_") || word.starts_with("LOOK_") {
                    self.relates |= !stands_alone(&text[..start], &text[end..]);
                }
            }
            at = end;
        }
    }

    fn speaks_of(&self, word: &str) -> bool {
        self.all || self.words.contains(word)
    }

    /// The names of a kind, by the text alone: whether the scene has them does not matter.
    fn of_kind(&self, kind: &str) -> Vec<String> {
        let own = self.words.iter().filter(|word| word.starts_with(kind));
        own.cloned().collect()
    }
}

/// Is a place the first thing in the brackets of a call, and is nothing done with it but adding? `filmValue(VALUE_A)` and
/// `f(VALUE_A + 3 * i)`: then no second name can be set against it there.
fn stands_alone(before: &str, after: &str) -> bool {
    let Some(before) = before.trim_end().strip_suffix('(') else {
        return false;
    };
    let before = before.trim_end();
    let from = before.rfind(|c: char| !(c.is_alphanumeric() || c == '_')).map_or(0, |at| {
        at + before[at..].chars().next().map_or(1, char::len_utf8)
    });
    let call = &before[from..];
    let casts = ["", "int", "uint", "float", "if", "while", "for", "return", "switch", "int64_t", "uint64_t", "asfloat", "asint", "asuint"];
    let after = after.trim_start();
    !casts.contains(&call) && (after.starts_with(')') || (after.starts_with('+') && !after.starts_with("++")))
}

/// Where the numbers of one kind lie, tracks or values of the look.
#[derive(Debug, Clone)]
enum Order {
    /// One behind the other.
    Close,
    /// A window for each word of the text, all of this size.
    Windows { words: Vec<String>, size: usize },
}

impl Order {
    fn new(spoken: &Spoken, kind: &str, count: usize, least: usize) -> Self {
        if spoken.all || spoken.relates {
            return Self::Close;
        }
        Self::Windows {
            words: spoken.of_kind(kind),
            size: 2 * count.max(least).next_power_of_two(),
        }
    }

    /// The place of a word in this part of the buffer, if the text speaks of it. `close`: its place one behind the other.
    fn place(&self, word: &str, close: usize) -> Option<usize> {
        match self {
            Self::Close => Some(close),
            Self::Windows { words, size } => {
                let window = words.iter().position(|own| own == word)?;
                Some(window * size + size / 2)
            }
        }
    }

    /// The length of this part, for so many numbers.
    fn len(&self, count: usize) -> usize {
        match self {
            Self::Close => count,
            Self::Windows { words, size } => words.len() * size,
        }
    }

    /// Adds this part to the buffer: `numbers` one behind the other, `at` the words with their places among them.
    fn write(&self, to: &mut Vec<f32>, numbers: &[f32], at: impl Fn(&str) -> Option<usize>) {
        let Self::Windows { words, size } = self else {
            to.extend_from_slice(numbers);
            return;
        };
        for word in words {
            let first = to.len();
            to.resize(first + size, 0.0);
            if let Some(own) = at(word) {
                let first = first + size / 2 - own;
                to[first..first + numbers.len()].copy_from_slice(numbers);
            }
        }
    }
}

fn track_word(name: &Name) -> String {
    format!("VALUE_{}", name.in_shader())
}

fn look_word(name: &Name) -> String {
    format!("LOOK_{}", name.in_shader())
}

/// The module `names` for one file of the film, and for one look: ids of the objects, and places in the buffer
/// `film_values`. The values of `look` are there only in the pass of this look, and so are the functions for the values of
/// its pieces: `piece_heat(hit)`. `folder` is that of the film.
pub fn names(scene: &Scene, look: Option<&Look>, file: &Path, folder: &Path) -> Result<Module, Error> {
    let spoken = Spoken::of(file, folder);
    let mut lines = BTreeMap::new();
    let mut all = BTreeSet::new();
    let mut add = |word: String, value: Option<String>| {
        if !all.insert(word.clone()) {
            return Err(refused(
                "render.name_twice",
                format!("two names become {word} in shaders"),
                "rename one of them; a dot and an underscore look the same there",
            ));
        }
        if let Some(value) = value.filter(|_| spoken.speaks_of(&word)) {
            lines.insert(word, value);
        }
        Ok(())
    };
    for object in &scene.objects {
        add(format!("OBJECT_{}", object.name.in_shader()), Some(format!("{:#010x}", object.id().0)))?;
    }
    let tracks = Order::new(&spoken, "VALUE_", scene.tracks.len(), TRACKS);
    for (i, name) in scene.tracks.keys().enumerate() {
        let word = track_word(name);
        let place = tracks.place(&word, i).map(|place| place.to_string());
        add(word, place)?;
    }
    let count = look.map_or(0, |look| look.values.values().map(Vec::len).sum());
    let values = Order::new(&spoken, "LOOK_", count, VALUES);
    let (first, mut close) = (tracks.len(scene.tracks.len()), 0);
    for (name, numbers) in look.iter().flat_map(|look| &look.values) {
        let word = look_word(name);
        let place = values.place(&word, close).map(|place| (first + place).to_string());
        add(word, place)?;
        close += numbers.len();
    }
    let mut text = String::from("module names;\n");
    let mut own = BTreeMap::new();
    // the last pass of a film asks for names as well, but it has no hit
    if look.is_some_and(|look| look.surface.is_some()) {
        for (name, kind) in known(scene) {
            if let Some(other) = own.insert(word(&name), (name.clone(), kind)) {
                return Err(refused(
                    "render.name_twice",
                    format!(
                        "\"{}\" and \"{name}\" of the pieces become one name in shaders",
                        other.0
                    ),
                    "rename one of the two columns; a dot and an underscore look the same there",
                ));
            }
        }
        own.retain(|short, _| spoken.speaks_of(&format!("piece_{short}")));
    }
    if !own.is_empty() {
        text += "import hit;\n";
    }
    // the value of a body in a copy is that of the copy
    let row = match scene.copy_bits() {
        0 => "hit.row".to_owned(),
        // passes without such functions do not get the table either
        _ if own.is_empty() => String::new(),
        bits => {
            text += &format!("public StructuredBuffer<uint> {COPY_ROWS};\n");
            format!("hit.row >> 31 != 0 ? {COPY_ROWS}[(hit.row & 0x7fffffffu) >> {bits}] : hit.row")
        }
    };
    for (short, (name, kind)) in own {
        let (kind, buffer) = (slang(kind), buffer_name(&name));
        text += &format!(
            "public StructuredBuffer<{kind}> {buffer};\npublic {kind} piece_{short}(Hit hit)\n\
             {{ if (hit.row == NO_PIECE) return {kind}(0); return {buffer}[{row}]; }}\n"
        );
    }
    for (word, value) in lines {
        text += &format!("public static const uint {word} = {value};\n");
    }
    text += "public StructuredBuffer<float> film_values;\n\
             public float filmValue(uint place) { return film_values[place]; }\n\
             public float3 filmValue3(uint place)\n\
             { return float3(film_values[place], film_values[place + 1], film_values[place + 2]); }\n";
    let numbers = move |state: &FrameState, look: Option<&Look>| {
        let mut all = Vec::new();
        let own: Vec<f32> = state.values.values().copied().collect();
        tracks.write(&mut all, &own, |word| state.values.keys().position(|name| track_word(name) == word));
        let look = look.iter().flat_map(|look| &look.values);
        let own: Vec<f32> = look.clone().flat_map(|(_, numbers)| numbers).copied().collect();
        values.write(&mut all, &own, |word| {
            let mut close = 0;
            look.clone().find_map(|(name, numbers)| {
                let place = close;
                close += numbers.len();
                (look_word(name) == word).then_some(place)
            })
        });
        // a buffer cannot be empty
        if all.is_empty() {
            all.push(0.0);
        }
        all
    };
    Ok(Module {
        text,
        numbers: Arc::new(numbers),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_core::{Strikes, Tick};
    use rendom_scene::state_at;
    use serde_json::{Value, json};

    /// Twelve tracks `a00` to `a11` and three others; the value of each is its place among them, from 0.
    fn scene() -> Value {
        let track = |n: usize| (format!("a{n:02}"), json!([{"at": 0, "value": n}]));
        let mut tracks: serde_json::Map<String, Value> = (0..12).map(track).collect();
        for (n, name) in ["glow", "sway", "walk"].iter().enumerate() {
            tracks.insert((*name).into(), json!([{"at": 0, "value": 12 + n}]));
        }
        json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 1,
            "looks": {"own": {"kind": "material.film", "surface": "own.slang", "values": {"colour": [100, 101, 102], "deep": 103, "width": [104]}}},
            "objects": [{"name": "ball", "class": "free", "size": [1, 1, 1], "size_reason": "t", "at": [0, 0, 1], "look": "own"}],
            "tracks": tracks,
            "shots": [{"name": "s", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -6, 1], "target": [0, 0, 1], "vfov": 30}]}]})
    }

    struct Folder(PathBuf);
    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn folder(name: &str, files: &[(&str, &str)]) -> Folder {
        let folder = std::env::temp_dir().join(format!("rendom_names_{name}_{}", std::process::id()));
        std::fs::create_dir_all(folder.join("lib")).unwrap();
        for (file, text) in files {
            std::fs::write(folder.join(file), text).unwrap();
        }
        Folder(folder)
    }

    /// The text of the module and its numbers at 0 s.
    fn made(scene: &Value, folder: &Folder) -> (String, Vec<f32>) {
        let scene = Scene::read("t.json", &scene.to_string()).unwrap();
        let look = scene.looks.values().next();
        let own = names(&scene, look, &folder.0.join("own.slang"), &folder.0).unwrap();
        let state = state_at(&scene, &Strikes::default(), Tick(0)).unwrap();
        (own.text, (own.numbers)(&state, look))
    }

    fn place(text: &str, word: &str) -> usize {
        let line = text.lines().find_map(|line| line.strip_prefix(&format!("public static const uint {word} = ")));
        line.unwrap_or_else(|| panic!("no {word} in {text}")).trim_end_matches(';').parse().unwrap()
    }

    const OWN: &str = "import film; import hit;\nimport names;\n#include \"lib/figure.slang\"\n// OBJECT_LAMP is only spoken of\n\
        uint me() { return OBJECT_BALL; }\nfloat3 c() { return filmValue3(LOOK_COLOUR) * filmValue(LOOK_WIDTH) * filmValue( VALUE_WALK ); }\n";
    const FIGURE: &str = "#define JOINT(i, j) filmValue(VALUE_A03 + 4 * (i) + (j))\n";

    #[test]
    fn a_name_keeps_its_neighbours_wherever_its_window_lies() {
        let folder = folder("window", &[("own.slang", OWN), ("lib/figure.slang", FIGURE)]);
        let (text, numbers) = made(&scene(), &folder);
        for (word, own) in [("VALUE_A03", 3), ("VALUE_WALK", 14)] {
            let place = place(&text, word);
            for (n, there) in (0..15).map(|n| (n, numbers[place + n - own])) {
                assert_eq!(there, n as f32, "{word}, track {n}");
            }
        }
        for (word, own) in [("LOOK_COLOUR", 0), ("LOOK_WIDTH", 4)] {
            let place = place(&text, word);
            for (n, there) in (0..5).map(|n| (n, numbers[place + n - own])) {
                assert_eq!(there, 100.0 + n as f32, "{word}, value {n}");
            }
        }
        assert!(text.contains("OBJECT_BALL"));
        assert!(!text.contains("VALUE_GLOW") && !text.contains("LOOK_DEEP"), "{text}");
    }

    #[test]
    fn what_a_shader_does_not_speak_of_changes_nothing_in_it() {
        let folder = folder("still", &[("own.slang", OWN), ("lib/figure.slang", FIGURE)]);
        let (text, _) = made(&scene(), &folder);
        let mut more = scene();
        more["tracks"]["a000"] = json!([{"at": 0, "value": 7}]);
        more["tracks"]["zoom"] = json!([{"at": 0, "value": 7}]);
        more["looks"]["own"]["values"]["about"] = json!([1, 2]);
        let mut lamp = more["objects"][0].clone();
        lamp["name"] = json!("lamp");
        lamp["at"] = json!([3, 0, 1]);
        lamp["build"] = json!({"kind": "solid", "extra": {"heat": {"f32": [1]}}});
        more["objects"].as_array_mut().unwrap().insert(0, lamp);
        let (after, numbers) = made(&more, &folder);
        assert_eq!(text, after);
        // and the numbers have moved within their windows
        assert_eq!(numbers[place(&after, "VALUE_WALK")], 14.0);
        assert_eq!(numbers[place(&after, "VALUE_A03") + 5], 8.0);
        assert_eq!(numbers[place(&after, "LOOK_COLOUR") + 1], 101.0);
    }

    #[test]
    fn where_places_are_set_against_each_other_they_stand_as_before() {
        for doubt in [
            "for (uint i = VALUE_A03; i < VALUE_A09; i++) {}",
            "int n = int(VALUE_A09) - int(VALUE_A03);",
            "f(VALUE_A03, VALUE_A09);",
            "f(VALUE_A03 + 2 - VALUE_A00);",
            "bool b = (VALUE_A03) < (VALUE_A09);",
            "#define V(n) VALUE_A ## n",
            "#define FILE \"other.slang\"\n#include FILE",
        ] {
            let folder = folder("doubt", &[("own.slang", &format!("import names;\n{doubt}\n"))]);
            let mut scene = scene();
            scene["looks"]["own"]["values"] = json!({});
            let (text, numbers) = made(&scene, &folder);
            assert_eq!(numbers.len(), 15, "{doubt}");
            assert_eq!(place(&text, "VALUE_A03"), if doubt.contains("A03") { 3 } else { place(&text, "VALUE_A03") });
        }
    }
}
