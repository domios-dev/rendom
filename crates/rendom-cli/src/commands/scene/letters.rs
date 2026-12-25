//! `rendom scene letters add` and `set`: a text becomes a layer in a file of the film, and an object that is made of it.

use super::change::{Made, keys_and_values, perform};
use crate::commands::shown;
use crate::commands::words::{Words, of_store};
use rendom_core::{Error, Failure};
use rendom_letters::{
    Align, BuiltinFont, DistanceLayer, FontSource, LayerMaker, LetteringSettings, LoadedFont, SavedFile, TextSpec,
    build_distance_layer, set_text,
};
use rendom_store::SceneOp;
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

type Answer = Result<(Value, Vec<String>), Error>;

/// Where the layers of a film lie, beside its scene.
const FOLDER: &str = "letters";

/// The words of the command that are about letters; all others are keys of the object.
#[derive(Default)]
struct Asked {
    text: Option<String>,
    height: Option<f32>,
    depth: Option<f32>,
    bevel: Option<f32>,
    font: Option<String>,
    width: Option<f32>,
    align: Option<Align>,
    /// `weight`, `spacing` and `line_gap`.
    knobs: Vec<(String, f32)>,
    rest: Vec<String>,
}

fn number(words: &Words, key: &str, text: &str) -> Result<f32, Error> {
    let value = text.parse::<f32>().ok().filter(|x| x.is_finite());
    value.ok_or_else(|| words.wrong(format!("{key}={text}: give a number")))
}

fn read(words: &Words, pairs: &[String]) -> Result<Asked, Error> {
    let mut asked = Asked::default();
    for pair in pairs {
        let (key, value) = pair
            .split_once('=')
            .ok_or_else(|| words.wrong(format!("\"{pair}\" is not KEY=VALUE; a text with spaces stands in quotes")))?;
        match key {
            // a command line has no other way to write a new line
            "text" => asked.text = Some(value.replace("\\n", "\n")),
            "height" => asked.height = Some(number(words, key, value)?),
            "depth" => asked.depth = Some(number(words, key, value)?),
            "bevel" => asked.bevel = Some(number(words, key, value)?),
            "width" => asked.width = Some(number(words, key, value)?),
            "font" => asked.font = Some(value.to_owned()),
            "text_align" => {
                asked.align = Some(match value {
                    "left" => Align::Left,
                    "middle" => Align::Middle,
                    "right" => Align::Right,
                    _ => return Err(words.wrong(format!("text_align={value}: left, middle or right"))),
                });
            }
            "weight" | "spacing" | "line_gap" => asked.knobs.push((key.to_owned(), number(words, key, value)?)),
            "size" | "build" => {
                return Err(words.wrong(format!("{key} follows from the text; give height and depth")));
            }
            _ => asked.rest.push(pair.clone()),
        }
    }
    Ok(asked)
}

/// A font by the name we ship it under, or a file of the film.
fn font(name: &str, folder: &Path) -> Result<LoadedFont, Error> {
    let shipped = BuiltinFont::ALL.into_iter().find(|font| font.style() == name);
    let source = match shipped {
        Some(font) => FontSource::Builtin(font),
        None => FontSource::Path(folder.join(name)),
    };
    LoadedFont::load(&source).map_err(|mut error| {
        if shipped.is_none() && !folder.join(name).is_file() {
            error.message = format!("there is no font \"{name}\"");
            error.next = "take plain or written, which RENDOM ships, or a .ttf or .otf file beside the scene".into();
        }
        error
    })
}

/// Removes a layer that no scene has taken, if this command has written it.
struct Unless {
    file: PathBuf,
    new: bool,
}

impl Drop for Unless {
    fn drop(&mut self) {
        if self.new {
            let _ = std::fs::remove_file(&self.file);
        }
    }
}

/// Words that lie in a file and wait for a scene to take them.
struct Baked {
    written: Unless,
    into: PathBuf,
    /// Its folder is new.
    new_folder: bool,
    layer: Value,
    /// Width and height of the ink.
    ink: [f32; 2],
    settings: LetteringSettings,
    about: Value,
}

impl Baked {
    /// Tells whether the scene has taken them; if not, nothing of them stays.
    fn end(mut self, taken: bool) {
        self.written.new &= !taken;
        let (into, new) = (self.into.clone(), self.new_folder);
        drop(self);
        if new {
            // only if nothing stayed in it
            let _ = std::fs::remove_dir(into);
        }
    }
}

fn millimetres(x: f32) -> f64 {
    (f64::from(x) * 1e4).round() / 1e4
}

/// Sets the text and writes its layer. What is not asked for is as in `old`.
fn bake(words: &Words, name: &str, asked: &Asked, old: LayerMaker) -> Result<Baked, Error> {
    let scene = words.scene();
    let folder = scene.parent().unwrap_or(Path::new("."));
    let named = asked.font.clone().unwrap_or(old.font);
    let font = font(&named, folder)?;
    let mut spec = old.spec;
    spec.text = asked.text.clone().unwrap_or(spec.text);
    spec.height = asked.height.unwrap_or(spec.height);
    spec.max_width = asked.width.or(spec.max_width);
    spec.align = asked.align.unwrap_or(spec.align);
    for (knob, value) in &asked.knobs {
        spec.settings.set(knob, *value)?;
    }
    let laid = set_text(&font, &spec)?;
    let mut layer = build_distance_layer(&laid)?;
    layer.maker.font = named;
    let [left, low, right, top] = layer.ink_bounds;

    let into = folder.join(FOLDER);
    let new_folder = !into.is_dir();
    let old = files(&into);
    std::fs::create_dir_all(&into)
        .map_err(|error| words.wrong(format!("cannot make the folder {}: {error}", shown(&into))))?;
    let SavedFile { path, digest } = layer.save_in(&into, name)?;
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    let layer_file = json!({"file": format!("{FOLDER}/{file}"), "digest": digest});
    let about = json!({
        "layer": layer_file,
        "grid": [layer.width, layer.height],
        "words": laid.words.iter().map(|word| &word.text).collect::<Vec<_>>(),
        "font": laid.font.name,
        "licence": laid.font.licence,
    });
    Ok(Baked {
        written: Unless {
            new: !old.contains(&path),
            file: path,
        },
        into,
        new_folder,
        layer: layer_file,
        ink: [right - left, top - low],
        settings: spec.settings,
        about,
    })
}

fn checked_depth(words: &Words, depth: Option<f32>) -> Result<(), Error> {
    match depth {
        Some(depth) if depth < 0.0 => Err(words.wrong("depth is 0, a flat sign, or more")),
        _ => Ok(()),
    }
}

/// Writes operations; the words stay only if the scene takes them.
fn take(words: &Words, verb: &str, baked: Baked, ops: Vec<SceneOp>) -> Answer {
    let answer = perform(verb, words, false, |_| {
        Ok(Made {
            ops: ops.clone(),
            more: Map::from_iter([("letters".to_owned(), baked.about.clone())]),
            ..Made::default()
        })
    });
    baked.end(answer.is_ok() && !words.has("--dry-run"));
    answer
}

pub fn add(words: &Words) -> Answer {
    let [name, pairs @ ..] = &words.plain[..] else {
        return Err(words.wrong("give a name, the text and its height"));
    };
    let asked = read(words, pairs)?;
    let (Some(text), Some(height)) = (&asked.text, asked.height) else {
        return Err(words.wrong("give text=\"...\" and height=METRES, that of a capital letter"));
    };
    checked_depth(words, asked.depth)?;
    let mut item = keys_and_values(name, &asked.rest)?;
    let old = LayerMaker {
        font: BuiltinFont::Plain.style().into(),
        spec: TextSpec::new(text.clone(), height),
    };
    let baked = bake(words, name, &asked, old)?;
    let depth = asked.depth.unwrap_or_else(|| baked.settings.thickness_m(height));
    let bevel = asked.bevel.unwrap_or_else(|| {
        let own = baked.settings.bevel * 0.01 * height;
        own.min(0.42 * depth)
    });
    if !item.contains_key("class") {
        item.insert("class".into(), json!("free"));
        // a class without a size of its own asks for the reason of this one
        item.entry("size_reason").or_insert_with(|| json!("the size of its words"));
    }
    let [wide, high] = baked.ink.map(millimetres);
    item.insert("size".into(), json!([wide, millimetres(depth), high]));
    item.insert(
        "build".into(),
        json!({"kind": "letters", "layer": baked.layer, "bevel": millimetres(bevel)}),
    );
    let op = SceneOp::Add {
        collection: "objects".into(),
        item: Value::Object(item),
    };
    take(words, "letters add", baked, vec![op])
}

/// Other words, another font or height; whatever is not named stays, and so do place, look, motion and tracks.
pub fn set(words: &Words) -> Answer {
    let [name, pairs @ ..] = &words.plain[..] else {
        return Err(words.wrong("give the name and what changes, text=\"...\""));
    };
    if pairs.is_empty() {
        return Err(words.wrong("say what changes: text=\"...\", font=written or height=0.6"));
    }
    let asked = read(words, pairs)?;
    checked_depth(words, asked.depth)?;
    if let Some(other) = asked.rest.first() {
        let key = other.split('=').next().unwrap_or_default();
        let next = format!("rendom scene set {name}.{key} VALUE");
        return Err(Error {
            next,
            ..words.wrong(format!("{key} is no matter of the letters"))
        });
    }
    let path = words.scene();
    let (_, scene) = words.store(path.clone())?.load().map_err(of_store)?;
    let objects = scene["objects"].as_array().map_or(&[][..], Vec::as_slice);
    let object = objects.iter().find(|object| object["name"] == name.as_str());
    let file = object.and_then(|object| object.pointer("/build/layer/file")?.as_str());
    let (Some(object), Some(file)) = (object, file) else {
        return Err(Error::new(
            Failure::NotFound,
            "scene.unknown_name",
            format!("no object \"{name}\" is made of letters"),
            "see what a thing is made of: rendom scene show NAME; make words: rendom scene letters add",
        ));
    };
    let old = DistanceLayer::load(&path.with_file_name("").join(file), None)?;
    let baked = bake(words, name, &asked, old.maker)?;
    let size = |i: usize| object["size"][i].as_f64().unwrap_or_default();
    let [wide, high] = baked.ink.map(millimetres);
    let depth = asked.depth.map_or(size(1), millimetres);
    let mut ops = vec![
        ("size", json!([wide, depth, high])),
        ("build.layer", baked.layer.clone()),
    ];
    if let Some(bevel) = asked.bevel {
        ops.push(("build.bevel", json!(millimetres(bevel))));
    }
    let ops = ops.into_iter().map(|(key, value)| SceneOp::Set {
        path: format!("{name}.{key}"),
        value,
    });
    let ops = ops.collect();
    take(words, "letters set", baked, ops)
}

fn files(folder: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(folder).into_iter().flatten().flatten();
    entries.map(|entry| entry.path()).collect()
}
