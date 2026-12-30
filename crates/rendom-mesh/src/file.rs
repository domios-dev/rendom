//! The bytes of a file, and what must be true of them before anybody walks through them.

use crate::refused;
use gltf::Gltf;
use rendom_core::math::Vec3;
use rendom_core::{Error, Tick};
use serde_json::Value;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Component, Path};

/// A file with everything it names.
#[derive(Debug, Clone, Default)]
pub struct Bytes {
    /// For messages.
    pub name: String,
    pub file: Vec<u8>,
    /// What a `.gltf` names, by the text it uses for it.
    pub beside: BTreeMap<String, Vec<u8>>,
}

/// What stands behind a name in a file that carries it itself.
pub(crate) struct Whole<'a> {
    pub gltf: Gltf,
    /// One for each buffer; GLB binary chunks and `.gltf` neighbours borrow directly from `Bytes`.
    pub buffers: Vec<Cow<'a, [u8]>>,
    /// See [`crate::Moment`].
    pub ticks: Vec<i64>,
    pub around: Option<[Vec3; 2]>,
    /// Optional `asset.extras.rendom.foliage` JSON payload.
    pub foliage_json: Option<Value>,
    /// Optional texture index from `materials[i].extras.rendom.paint.index` for each glTF material.
    pub material_paints: Vec<Option<usize>>,
}

impl Bytes {
    pub fn read(path: &Path) -> Result<Self, Error> {
        let name = path.to_string_lossy().replace('\\', "/");
        let file = std::fs::read(path).map_err(|error| {
            refused("mesh.file", format!("cannot read \"{name}\": {error}"), "check the path; it counts from the folder of the scene")
        })?;
        let mut bytes = Self { name, file, beside: BTreeMap::new() };
        for own in neighbours(&bytes)? {
            let beside = path.with_file_name("").join(&own.path);
            let read = std::fs::read(&beside).map_err(|error| {
                let what = if own.picture { ("mesh.picture", "picture") } else { ("mesh.file", "file") };
                refused(
                    what.0,
                    format!("\"{}\" names the {} \"{}\", which cannot be read: {error}", bytes.name, what.1, own.path),
                    "put it beside the file, or export one .glb, which carries everything itself",
                )
            })?;
            bytes.beside.insert(own.text, read);
        }
        Ok(bytes)
    }

    /// What `text` stands for: bytes in the text itself, or a file beside.
    pub(crate) fn named(&self, text: &str) -> Result<Vec<u8>, Error> {
        self.named_cow(text).map(Cow::into_owned)
    }

    /// Borrows a neighbour file directly when possible; allocates only for inline `data:` base64.
    pub(crate) fn named_cow<'a>(&'a self, text: &str) -> Result<Cow<'a, [u8]>, Error> {
        match text.strip_prefix("data:") {
            Some(data) => inline(data).map(Cow::Owned).ok_or_else(|| {
                broken(&self.name, "data in the text is not base64")
            }),
            None => self.beside.get(text).map(|v| Cow::Borrowed(v.as_slice())).ok_or_else(|| {
                refused("mesh.file", format!("\"{}\" names \"{text}\", which was not read", self.name), "export one .glb, which carries everything itself")
            }),
        }
    }
}

/// A file that another one names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Neighbour {
    /// As the file writes it.
    pub text: String,
    /// As a path from the folder of the file.
    pub path: String,
    pub picture: bool,
}

pub(crate) fn broken(name: &str, what: impl std::fmt::Display) -> Error {
    refused("mesh.file", format!("\"{name}\" is broken: {what}"), "export it again as .glb and look at it in another program")
}

/// The text of the file as it stands, before anybody interprets it.
fn json(bytes: &Bytes) -> Result<Value, Error> {
    let name = &bytes.name;
    let text = if bytes.file.starts_with(b"glTF") {
        gltf::Glb::from_slice(&bytes.file).map_err(|error| broken(name, error))?.json.into_owned()
    } else {
        bytes.file.clone()
    };
    serde_json::from_slice(&text).map_err(|error| {
        if bytes.file.first().is_none_or(|first| !matches!(first, b'{' | b' ' | b'\n' | b'\r' | b'\t' | b'g')) {
            return refused("mesh.file", format!("\"{name}\" is no glTF file"), "give a .glb or .gltf file; other programs export both");
        }
        broken(name, error)
    })
}

/// The files beside a `.gltf` that belong to it.
pub fn neighbours(bytes: &Bytes) -> Result<Vec<Neighbour>, Error> {
    let json = json(bytes)?;
    let mut all: Vec<Neighbour> = Vec::new();
    for (list, picture) in [("buffers", false), ("images", true)] {
        let texts = json[list].as_array().into_iter().flatten().filter_map(|one| one["uri"].as_str());
        for text in texts.filter(|text| !text.starts_with("data:")) {
            let path = plain(text);
            let inside = Path::new(&path).components().all(|part| matches!(part, Component::Normal(_) | Component::CurDir));
            if !inside || path.contains("://") {
                return Err(refused(
                    "mesh.file",
                    format!("\"{}\" names \"{text}\", which lies outside its folder", bytes.name),
                    "export one .glb, which carries everything itself",
                ));
            }
            if !all.iter().any(|one| one.text == text) {
                all.push(Neighbour { text: text.to_owned(), path, picture });
            }
        }
    }
    Ok(all)
}

/// `stone%20wall.png` as people write it.
fn plain(text: &str) -> String {
    let bytes = text.as_bytes();
    let (mut out, mut at) = (Vec::new(), 0);
    while at < bytes.len() {
        let hex = bytes.get(at + 1..at + 3).and_then(|two| u8::from_str_radix(std::str::from_utf8(two).ok()?, 16).ok());
        match (bytes[at], hex) {
            (b'%', Some(byte)) => {
                out.push(byte);
                at += 3;
            }
            (byte, _) => {
                out.push(byte);
                at += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `application/octet-stream;base64,AAAA`
fn inline(data: &str) -> Option<Vec<u8>> {
    let (kind, data) = data.split_once(',')?;
    if !kind.ends_with(";base64") {
        return None;
    }
    let (mut out, mut bits, mut count) = (Vec::with_capacity(data.len() / 4 * 3), 0_u32, 0);
    for byte in data.bytes().filter(|byte| !byte.is_ascii_whitespace()) {
        let six = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            _ => return None,
        };
        bits = bits << 6 | u32::from(six);
        count += 6;
        if count >= 8 {
            count -= 8;
            out.push((bits >> count) as u8);
        }
    }
    Some(out)
}

/// Extensions without which the file is not itself, and which are read.
const READ: [&str; 5] = [
    "KHR_materials_emissive_strength",
    "KHR_texture_transform",
    // these change how light behaves on it, which the looks of the engine decide
    "KHR_materials_specular",
    "KHR_materials_ior",
    "KHR_materials_unlit",
];
/// How places, indices or pictures may be packed.
const PACKED: [&str; 7] = [
    "KHR_draco_mesh_compression",
    "EXT_meshopt_compression",
    "KHR_meshopt_compression",
    "KHR_mesh_quantization",
    "KHR_texture_basisu",
    "EXT_texture_webp",
    "EXT_texture_avif",
];

/// Reads only `asset.extras.rendom.ticks` from the JSON header without decoding any buffers.
pub(crate) fn ticks(bytes: &Bytes) -> Result<Vec<Tick>, Error> {
    let name = &bytes.name;
    let json = json(bytes)?;
    let ours = &json["asset"]["extras"]["rendom"];
    let read = |what: &str| broken(name, format_args!("asset.extras.rendom.{what} is not in the agreed form"));
    let ticks: Vec<i64> = match &ours["ticks"] {
        Value::Null => Vec::new(),
        ticks => serde_json::from_value(ticks.clone()).map_err(|_| read("ticks"))?,
    };
    if !ticks.is_sorted_by(|a, b| a < b) {
        return Err(read("ticks"));
    }
    Ok(ticks.into_iter().map(Tick).collect())
}

/// Reads the text, gets all bytes and makes sure that nobody can reach beyond them.
pub(crate) fn parse<'a>(bytes: &'a Bytes) -> Result<Whole<'a>, Error> {
    let name = &bytes.name;
    let mut json = json(bytes)?;
    let needed: Vec<String> = json["extensionsRequired"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|one| one.as_str().map(str::to_owned))
        .collect();
    if let Some(packed) = needed.iter().find(|one| PACKED.contains(&one.as_str())) {
        return Err(refused(
            "mesh.packed",
            format!("\"{name}\" is packed with {packed}"),
            "export it without compression and with PNG or JPEG pictures",
        ));
    }
    if let Some(other) = needed.iter().find(|one| !READ.contains(&one.as_str())) {
        return Err(refused("mesh.file", format!("\"{name}\" needs {other}, which nobody here reads"), "export it without that extension"));
    }
    let ours = &json["asset"]["extras"]["rendom"];
    let read = |what: &str| broken(name, format_args!("asset.extras.rendom.{what} is not in the agreed form"));
    let ticks: Vec<i64> = match &ours["ticks"] {
        Value::Null => Vec::new(),
        ticks => serde_json::from_value(ticks.clone()).map_err(|_| read("ticks"))?,
    };
    let around: Option<[Vec3; 2]> = match &ours["box"] {
        Value::Null => None,
        around => Some(serde_json::from_value(around.clone()).map_err(|_| read("box"))?),
    };
    let foliage_json: Option<Value> = match &ours["foliage"] {
        Value::Null => None,
        val => Some(val.clone()),
    };
    let material_paints: Vec<Option<usize>> = json["materials"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|mat| {
            mat["extras"]["rendom"]["paint"]["index"]
                .as_u64()
                .map(|i| i as usize)
        })
        .collect();
    if !ticks.is_sorted_by(|a, b| a < b) {
        return Err(read("ticks"));
    }
    // the library looks at the places before it has asked whether they are there
    let accessors = json["accessors"].as_array().map_or(0, Vec::len) as u64;
    let nodes = json["nodes"].as_array().map_or(0, Vec::len) as u64;
    let primitives = json["meshes"].as_array().into_iter().flatten().filter_map(|mesh| mesh["primitives"].as_array());
    for place in primitives.flatten().filter_map(|one| one["attributes"]["POSITION"].as_u64()) {
        if place >= accessors {
            return Err(broken(name, format_args!("places in accessor {place}, there are {accessors}")));
        }
    }
    if let Some(anims) = json.get_mut("animations").and_then(Value::as_array_mut) {
        for anim in anims {
            let samplers = anim.get("samplers").and_then(Value::as_array);
            let sampler_count = samplers.map_or(0, Vec::len) as u64;
            for sampler in samplers.into_iter().flatten() {
                if sampler["input"].as_u64().is_none_or(|i| i >= accessors)
                    || sampler["output"].as_u64().is_none_or(|i| i >= accessors)
                {
                    return Err(broken(name, "an animation sampler points outside its accessors"));
                }
                if let Some(interp) = sampler.get("interpolation")
                    && !matches!(interp.as_str(), Some("LINEAR" | "STEP" | "CUBICSPLINE"))
                {
                    return Err(broken(name, "an animation sampler has an unknown interpolation"));
                }
            }
            if let Some(chans) = anim.get_mut("channels").and_then(Value::as_array_mut) {
                let mut kept = Vec::with_capacity(chans.len());
                for chan in chans.drain(..) {
                    if chan["sampler"].as_u64().is_none_or(|s| s >= sampler_count) {
                        return Err(broken(name, "an animation channel points outside its samplers"));
                    }
                    let Some(target) = chan.get("target").and_then(Value::as_object) else {
                        return Err(broken(name, "an animation channel has no target"));
                    };
                    let Some(path) = target.get("path").and_then(Value::as_str) else {
                        return Err(broken(name, "an animation channel targets an unknown property"));
                    };
                    // Valid glTF 2.0 §5.7: channels without `target.node` or using extension paths
                    // (e.g. KHR_animation_pointer) are skipped cleanly instead of failing.
                    match target.get("node") {
                        None | Some(Value::Null) => continue,
                        Some(node) => {
                            if node.as_u64().is_none_or(|n| n >= nodes) {
                                return Err(broken(name, "an animation channel targets no valid node"));
                            }
                        }
                    }
                    if !matches!(path, "translation" | "rotation" | "scale" | "weights") {
                        continue;
                    }
                    kept.push(chan);
                }
                *chans = kept;
            }
        }
    }
    // what a picture is, its bytes tell; the library wants to be told
    for image in json.get_mut("images").and_then(Value::as_array_mut).into_iter().flatten() {
        let (inside, beside) = (!image["bufferView"].is_null(), image["uri"].is_string());
        if !inside && !beside {
            return Err(broken(name, "a picture in it is nowhere"));
        }
        if let (true, Some(image)) = (inside, image.as_object_mut()) {
            image.insert("mimeType".into(), "image/png".into());
        }
    }
    // the library refuses what it was built without, and we have just decided about that
    json.as_object_mut().map(|json| json.remove("extensionsRequired"));
    let text = serde_json::to_vec(&json).map_err(|error| broken(name, error))?;
    let gltf = Gltf::from_slice(&text).map_err(|error| broken(name, error))?;
    let glb_bin: Option<&'a [u8]> = if bytes.file.starts_with(b"glTF") {
        let glb = gltf::Glb::from_slice(&bytes.file).map_err(|error| broken(name, error))?;
        match glb.bin {
            Some(Cow::Borrowed(slice)) => Some(slice),
            Some(Cow::Owned(_)) => unreachable!("Glb::from_slice borrows from bytes.file"),
            None => None,
        }
    } else {
        None
    };

    let mut buffers: Vec<Cow<'a, [u8]>> = Vec::new();
    for buffer in gltf.document.buffers() {
        let own = match buffer.source() {
            gltf::buffer::Source::Bin => Cow::Borrowed(glb_bin.ok_or_else(|| broken(name, "it speaks of data that is not in it"))?),
            gltf::buffer::Source::Uri(text) => bytes.named_cow(text)?,
        };
        if own.len() < buffer.length() {
            return Err(broken(name, format_args!("data of {} bytes, {} are there", buffer.length(), own.len())));
        }
        buffers.push(own);
    }
    for view in gltf.document.views() {
        let end = view.offset().checked_add(view.length());
        if end.is_none_or(|end| end > buffers[view.buffer().index()].len()) {
            return Err(broken(name, format_args!("view {} reaches beyond its data", view.index())));
        }
    }
    for accessor in gltf.document.accessors() {
        if accessor.sparse().is_some() {
            return Err(refused("mesh.packed", format!("\"{name}\" writes places as differences (sparse accessors)"), "export it without shape keys or sparse data"));
        }
        let Some(view) = accessor.view() else { continue };
        let step = view.stride().unwrap_or(accessor.size());
        let last = accessor.count().checked_sub(1).and_then(|last| last.checked_mul(step));
        let end = last.and_then(|last| last.checked_add(accessor.offset())?.checked_add(accessor.size()));
        if end.is_none_or(|end| end > view.length()) {
            return Err(broken(name, format_args!("the numbers of accessor {} reach beyond their data", accessor.index())));
        }
    }
    Ok(Whole { gltf, buffers, ticks, around, foliage_json, material_paints })
}
