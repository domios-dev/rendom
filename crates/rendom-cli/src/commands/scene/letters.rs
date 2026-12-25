//! `rendom scene letters add`: a text becomes a layer in a file of the film, and an object that is made of it.

use super::change::{Made, keys_and_values, perform};
use crate::commands::shown;
use crate::commands::words::Words;
use rendom_core::Error;
use rendom_letters::{
    Align, BuiltinFont, FontSource, LayoutText, LetteringSettings, LoadedFont, PlacedWord, SavedFile,
    TextSpec, build_distance_layer, set_text,
};
use rendom_store::SceneOp;
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

type Answer = Result<(Value, Vec<String>), Error>;

/// Where the layers of a film lie, beside its scene.
const FOLDER: &str = "letters";

/// The words of the command that are about letters; all others are keys of the object.
struct Asked {
    text: Option<String>,
    height: Option<f32>,
    depth: Option<f32>,
    bevel: Option<f32>,
    font: String,
    width: Option<f32>,
    align: Align,
    settings: LetteringSettings,
    rest: Vec<String>,
}

fn number(words: &Words, key: &str, text: &str) -> Result<f32, Error> {
    let value = text.parse::<f32>().ok().filter(|x| x.is_finite());
    value.ok_or_else(|| words.wrong(format!("{key}={text}: give a number")))
}

fn read(words: &Words, pairs: &[String]) -> Result<Asked, Error> {
    let mut asked = Asked {
        text: None,
        height: None,
        depth: None,
        bevel: None,
        font: "plain".into(),
        width: None,
        align: Align::Middle,
        settings: LetteringSettings::default(),
        rest: Vec::new(),
    };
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
            "font" => asked.font = value.to_owned(),
            "text_align" => {
                asked.align = match value {
                    "left" => Align::Left,
                    "middle" => Align::Middle,
                    "right" => Align::Right,
                    _ => return Err(words.wrong(format!("text_align={value}: left, middle or right"))),
                }
            }
            "weight" | "spacing" | "line_gap" => asked.settings.set(key, number(words, key, value)?)?,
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

fn word_of(word: &PlacedWord) -> Value {
    json!(word.text)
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

pub fn add(words: &Words) -> Answer {
    let [name, pairs @ ..] = &words.plain[..] else {
        return Err(words.wrong("give a name, the text and its height"));
    };
    let asked = read(words, pairs)?;
    let (Some(text), Some(height)) = (&asked.text, asked.height) else {
        return Err(words.wrong("give text=\"...\" and height=METRES, that of a capital letter"));
    };
    let depth = asked.depth.unwrap_or_else(|| asked.settings.thickness_m(height));
    if depth < 0.0 {
        return Err(words.wrong("depth is 0, a flat sign, or more"));
    }
    let scene = words.scene();
    let folder = scene.parent().unwrap_or(Path::new("."));
    let font = font(&asked.font, folder)?;
    let spec = TextSpec {
        text: text.clone(),
        height,
        max_width: asked.width,
        align: asked.align,
        settings: asked.settings,
    };
    let laid: LayoutText = set_text(&font, &spec)?;
    let layer = build_distance_layer(&laid)?;
    let [left, low, right, top] = layer.ink_bounds;
    let millimetres = |x: f32| (f64::from(x) * 1e4).round() / 1e4;
    let bevel = asked.bevel.unwrap_or_else(|| {
        let own = asked.settings.bevel * 0.01 * height;
        own.min(0.42 * depth)
    });

    let into = folder.join(FOLDER);
    let before = into.is_dir();
    let old: Vec<PathBuf> = files(&into);
    std::fs::create_dir_all(&into).map_err(|error| {
        words.wrong(format!("cannot make the folder {}: {error}", shown(&into)))
    })?;
    let SavedFile { path, digest } = layer.save_in(&into, name)?;
    let mut written = Unless {
        new: !old.contains(&path),
        file: path.clone(),
    };
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    let layer_file = json!({"file": format!("{FOLDER}/{file}"), "digest": digest});

    let mut item = keys_and_values(name, &asked.rest)?;
    if !item.contains_key("class") {
        item.insert("class".into(), json!("free"));
        // a class without a size of its own asks for the reason of this one
        item.entry("size_reason").or_insert_with(|| json!("the size of its words"));
    }
    item.insert(
        "size".into(),
        json!([millimetres(right - left), millimetres(depth), millimetres(top - low)]),
    );
    item.insert(
        "build".into(),
        json!({"kind": "letters", "layer": layer_file, "bevel": millimetres(bevel)}),
    );
    let about = json!({
        "layer": layer_file,
        "grid": [layer.width, layer.height],
        "words": laid.words.iter().map(word_of).collect::<Vec<_>>(),
        "font": laid.font.name,
        "licence": laid.font.licence,
    });
    let op = SceneOp::Add {
        collection: "objects".into(),
        item: Value::Object(item),
    };
    let answer = perform("letters add", words, false, |_| {
        Ok(Made {
            ops: vec![op.clone()],
            more: Map::from_iter([("letters".to_owned(), about.clone())]),
            ..Made::default()
        })
    });
    if answer.is_ok() && !words.has("--dry-run") {
        written.new = false;
    }
    drop(written);
    if !before {
        // only if nothing stayed in it
        let _ = std::fs::remove_dir(&into);
    }
    answer
}

fn files(folder: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(folder).into_iter().flatten().flatten();
    entries.map(|entry| entry.path()).collect()
}
