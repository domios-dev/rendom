//! Scene dependency discovery and safety validation for `rendom farm`.
//!
//! Collects every file referenced by a `rendom.scene/1` file (models, tables, shaders,
//! recursive `#include`s skipping embedded `rendom/...`, pictures, layers, baked sims,
//! and time/clock). Fails locally with the exact missing path before uploading anything,
//! and rejects escaping paths or private/non-asset extensions.

use super::store::sha256_file_hex;
use rendom_core::{Error, Failure};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const ALLOWED_EXTS: &[&str] = &[
    "json", "slang", "rtab", "glb", "gltf", "bin", "png", "jpg", "jpeg", "exr", "rpic", "rdl",
    "state", "world", "grid", "bake", "hits", "ktx2", "dds", "hdr",
];

const FORBIDDEN_EXTS: &[&str] = &[
    "wav", "mp3", "flac", "ogg", "m4a", "aac", "opus", "key", "pem", "pfx", "p12", "env", "txt",
    "md", "pdf", "docx",
];

#[derive(Debug, Clone)]
pub struct SceneBundle {
    _frozen: Option<std::sync::Arc<tempfile::TempDir>>,
    #[allow(dead_code)]
    pub scene_dir: PathBuf,
    pub rel_scene: String,
    pub rel_time: Option<String>,
    /// Relative posix path -> `(absolute_path, sha256_hex)`.
    pub files: BTreeMap<String, (PathBuf, String)>,
}

pub fn is_safe_rel_path(rel: &str, allow_py: bool) -> bool {
    if rel.is_empty() || rel.starts_with('/') || rel.contains('\\') || rel.contains(':') {
        return false;
    }
    if rel.split('/').any(|p| p.is_empty() || p == "." || p == "..") {
        return false;
    }
    let ext = Path::new(rel)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if FORBIDDEN_EXTS.contains(&ext.as_str()) {
        return false;
    }
    ALLOWED_EXTS.contains(&ext.as_str()) || (allow_py && ext == "py")
}

fn check_and_resolve(scene_dir: &Path, rel: &str, allow_py: bool) -> Result<PathBuf, Error> {
    let norm = rel.replace('\\', "/");
    if norm.is_empty()
        || norm.starts_with('/')
        || norm.contains(':')
        || norm.split('/').any(|p| p.is_empty() || p == "." || p == "..")
    {
        return Err(Error::new(
            Failure::Refused,
            "farm.unsafe_path",
            format!("refused unsafe scene asset path \"{rel}\""),
            "keep all scene assets as relative paths inside the scene folder",
        ));
    }
    let full = scene_dir.join(&norm);
    if !full.exists() {
        return Err(Error::new(
            Failure::NotFound,
            "farm.missing_asset",
            format!("missing scene dependency \"{norm}\" (expected at {})", full.display()),
            "generate or place the missing asset beside the scene before sending to the farm",
        ));
    }
    let root_canon = scene_dir.canonicalize().unwrap_or_else(|_| scene_dir.to_path_buf());
    let full_canon = full.canonicalize().unwrap_or_else(|_| full.clone());
    if !full_canon.starts_with(&root_canon) {
        return Err(Error::new(
            Failure::Refused,
            "farm.unsafe_path",
            format!("asset path \"{norm}\" escapes the scene folder"),
            "place scene assets inside the scene folder",
        ));
    }
    if full_canon.is_file() && !is_safe_rel_path(&norm, allow_py) {
        return Err(Error::new(
            Failure::Refused,
            "farm.disallowed_asset",
            format!("refused disallowed or private file type \"{norm}\""),
            "only scene, model, table, shader, picture, and bake assets may be sent",
        ));
    }
    Ok(full_canon)
}

fn normalize_join(base_dir: &str, inc: &str) -> Option<String> {
    let joined = if base_dir.is_empty() {
        inc.replace('\\', "/")
    } else {
        format!("{base_dir}/{}", inc.replace('\\', "/"))
    };
    let mut parts: Vec<&str> = Vec::new();
    for part in joined.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

fn extract_slang_includes(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("#include") {
            let rest = rest.trim_start();
            if let Some(quoted) = rest.strip_prefix('"')
                && let Some(end) = quoted.find('"')
            {
                out.push(quoted[..end].to_owned());
            }
        }
    }
    out
}

pub fn collect_scene_bundle(scene_path: &Path, explicit_time: Option<&Path>) -> Result<SceneBundle, Error> {
    let scene_abs = scene_path.canonicalize().map_err(|_| {
        Error::new(
            Failure::NotFound,
            "scene.missing",
            format!("scene file not found: {}", scene_path.display()),
            "pass an existing scene JSON with --scene FILE",
        )
    })?;
    let scene_dir = scene_abs
        .parent()
        .ok_or_else(|| {
            Error::new(
                Failure::Refused,
                "farm.unsafe_path",
                "scene path has no parent directory",
                "pass a valid scene file path",
            )
        })?
        .to_path_buf();
    let rel_scene = scene_abs
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| Error::new(Failure::Refused, "farm.unsafe_path", "invalid scene file name", "rename scene"))?
        .to_owned();

    let raw = fs::read_to_string(&scene_abs).map_err(|e| {
        Error::new(
            Failure::Engine,
            "scene.unreadable",
            format!("cannot read scene {}: {e}", scene_abs.display()),
            "check permissions",
        )
    })?;
    let data: Value = serde_json::from_str(&raw).map_err(|e| {
        Error::new(
            Failure::Refused,
            "scene.invalid_json",
            format!("cannot parse scene JSON {}: {e}", scene_abs.display()),
            "fix JSON syntax before sending to the farm",
        )
    })?;

    let mut found: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut slang_queue: Vec<(String, PathBuf)> = Vec::new();

    fn add_entry(
        scene_dir: &Path,
        rel_str: &str,
        allow_py: bool,
        found: &mut BTreeMap<String, PathBuf>,
        slang_queue: &mut Vec<(String, PathBuf)>,
    ) -> Result<(), Error> {
        let full = check_and_resolve(scene_dir, rel_str, allow_py)?;
        let root_canon = scene_dir.canonicalize().unwrap_or_else(|_| scene_dir.to_path_buf());
        if full.is_dir() {
            let mut stack = vec![full];
            while let Some(dir) = stack.pop() {
                let rd = fs::read_dir(&dir).map_err(|e| {
                    Error::new(Failure::Engine, "farm.bundle_io", format!("cannot read {}: {e}", dir.display()), "check folder")
                })?;
                for entry in rd.flatten() {
                    let p = entry.path();
                    if p.is_dir() {
                        stack.push(p);
                    } else if p.is_file() {
                        let rel_child = p
                            .strip_prefix(&root_canon)
                            .unwrap_or(&p)
                            .to_string_lossy()
                            .replace('\\', "/");
                        add_entry(scene_dir, &rel_child, false, found, slang_queue)?;
                    }
                }
            }
            return Ok(());
        }
        let rel_posix = full
            .strip_prefix(&root_canon)
            .unwrap_or(&full)
            .to_string_lossy()
            .replace('\\', "/");
        if found.contains_key(&rel_posix) {
            return Ok(());
        }
        found.insert(rel_posix.clone(), full.clone());
        let lower = rel_posix.to_ascii_lowercase();
        if lower.ends_with(".slang") {
            slang_queue.push((rel_posix, full));
        } else if lower.ends_with(".gltf") {
            let text = fs::read_to_string(&full).map_err(|e| {
                Error::new(Failure::Engine, "farm.bundle_io", format!("cannot read {rel_posix}: {e}"), "check gltf")
            })?;
            let gltf: Value = serde_json::from_str(&text).map_err(|e| {
                Error::new(Failure::Refused, "farm.bundle_io", format!("invalid gltf {rel_posix}: {e}"), "fix gltf")
            })?;
            let gdir = Path::new(&rel_posix)
                .parent()
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_default();
            for sec in ["buffers", "images"] {
                if let Some(arr) = gltf.get(sec).and_then(Value::as_array) {
                    for item in arr {
                        if let Some(uri) = item.get("uri").and_then(Value::as_str)
                            && !uri.is_empty()
                            && !uri.starts_with("data:")
                        {
                            let dep = normalize_join(&gdir, uri).ok_or_else(|| {
                                Error::new(Failure::Refused, "farm.unsafe_path", format!("unsafe gltf uri \"{uri}\""), "keep gltf assets inside scene folder")
                            })?;
                            add_entry(scene_dir, &dep, false, found, slang_queue)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    add_entry(&scene_dir, &rel_scene, false, &mut found, &mut slang_queue)?;

    // Resolve time / clock file
    let rel_time = if let Some(tpath) = explicit_time {
        let tabs = tpath.canonicalize().map_err(|_| {
            Error::new(
                Failure::NotFound,
                "cli.no_file",
                format!("time file not found: {}", tpath.display()),
                "pass an existing time or clock JSON with --time FILE",
            )
        })?;
        let root_canon = scene_dir.canonicalize().unwrap_or_else(|_| scene_dir.clone());
        if let Ok(rel) = tabs.strip_prefix(&root_canon) {
            let r = rel.to_string_lossy().replace('\\', "/");
            add_entry(&scene_dir, &r, false, &mut found, &mut slang_queue)?;
            Some(r)
        } else {
            found.insert("_farm_time.json".into(), tabs);
            Some("_farm_time.json".into())
        }
    } else if scene_dir.join("clock.json").is_file() {
        add_entry(&scene_dir, "clock.json", false, &mut found, &mut slang_queue)?;
        Some("clock.json".into())
    } else if scene_dir.join("time.json").is_file() {
        add_entry(&scene_dir, "time.json", false, &mut found, &mut slang_queue)?;
        Some("time.json".into())
    } else {
        None
    };

    // film.*
    if let Some(film) = data.get("film").and_then(Value::as_object) {
        for key in ["distance", "light", "air"] {
            if let Some(s) = film.get(key).and_then(Value::as_str)
                && !s.is_empty()
            {
                add_entry(&scene_dir, s, false, &mut found, &mut slang_queue)?;
            }
        }
        if let Some(pic) = film.get("picture").and_then(Value::as_str)
            && pic.ends_with(".slang")
        {
            add_entry(&scene_dir, pic, false, &mut found, &mut slang_queue)?;
        }
        for sec in ["operators", "shapes"] {
            if let Some(arr) = film.get(sec).and_then(Value::as_array) {
                for item in arr {
                    if let Some(f) = item.get("file").and_then(Value::as_str)
                        && !f.is_empty()
                    {
                        add_entry(&scene_dir, f, false, &mut found, &mut slang_queue)?;
                    }
                }
            }
        }
    }

    // looks.*
    if let Some(looks) = data.get("looks").and_then(Value::as_object) {
        for look in looks.values() {
            if let Some(surf) = look.get("surface").and_then(Value::as_str)
                && !surf.is_empty()
            {
                add_entry(&scene_dir, surf, false, &mut found, &mut slang_queue)?;
            }
            if let Some(pic) = look.get("picture") {
                let items: Vec<&Value> = if let Some(arr) = pic.as_array() {
                    arr.iter().collect()
                } else if pic.is_object() {
                    vec![pic]
                } else {
                    vec![]
                };
                for p in items {
                    if let Some(src) = p.get("source").and_then(Value::as_str)
                        && !src.is_empty()
                    {
                        add_entry(&scene_dir, src, false, &mut found, &mut slang_queue)?;
                    }
                }
            }
        }
    }

    // objects, models.*, parts.*
    let mut scan_obj = |obj: &Value| -> Result<(), Error> {
        let name = obj.get("name").and_then(Value::as_str).unwrap_or("");
        let Some(build) = obj.get("build").and_then(Value::as_object) else {
            return Ok(());
        };
        match build.get("kind").and_then(Value::as_str) {
            Some("mesh") => {
                if let Some(f) = build.get("file").and_then(Value::as_str)
                    && !f.is_empty()
                {
                    add_entry(&scene_dir, f, false, &mut found, &mut slang_queue)?;
                }
                if let Some(ret) = build.get("retarget").and_then(Value::as_object) {
                    if let Some(from) = ret.get("from").and_then(Value::as_str)
                        && !from.is_empty()
                    {
                        add_entry(&scene_dir, from, false, &mut found, &mut slang_queue)?;
                    }
                    if let Some(map) = ret.get("map").and_then(Value::as_str)
                        && !map.is_empty()
                    {
                        add_entry(&scene_dir, map, false, &mut found, &mut slang_queue)?;
                    }
                }
            }
            Some("letters") => {
                if let Some(f) = build.get("layer").and_then(|l| l.get("file")).and_then(Value::as_str)
                    && !f.is_empty()
                {
                    add_entry(&scene_dir, f, false, &mut found, &mut slang_queue)?;
                }
            }
            Some("field") => {
                if let Some(layers) = build.get("layers").and_then(Value::as_object) {
                    for lyr in layers.values() {
                        if let Some(f) = lyr.get("file").and_then(Value::as_str)
                            && !f.is_empty()
                        {
                            add_entry(&scene_dir, f, false, &mut found, &mut slang_queue)?;
                        }
                    }
                }
            }
            _ => {}
        }
        if let Some(tbl) = build.get("table").and_then(Value::as_object) {
            if let Some(tf) = tbl.get("file").and_then(Value::as_str)
                && !tf.is_empty()
            {
                add_entry(&scene_dir, tf, false, &mut found, &mut slang_queue)?;
                if let Some(stem) = tf.strip_suffix(".json") {
                    let rtab = format!("{stem}.rtab");
                    if scene_dir.join(&rtab).is_file() {
                        add_entry(&scene_dir, &rtab, false, &mut found, &mut slang_queue)?;
                    }
                }
            }
            if let Some(script) = tbl
                .get("made_by")
                .and_then(|m| m.get("script"))
                .and_then(Value::as_str)
                && !script.is_empty()
            {
                add_entry(&scene_dir, script, true, &mut found, &mut slang_queue)?;
                let tdir = scene_dir.join("tables");
                if tdir.is_dir() && !name.is_empty() {
                    let prefix = format!("{}.", name.replace('/', "_"));
                    if let Ok(rd) = fs::read_dir(&tdir) {
                        for e in rd.flatten() {
                            let fname = e.file_name().to_string_lossy().into_owned();
                            if fname.starts_with(&prefix)
                                && (fname.ends_with(".rtab") || fname.ends_with(".json"))
                            {
                                add_entry(&scene_dir, &format!("tables/{fname}"), false, &mut found, &mut slang_queue)?;
                            }
                        }
                    }
                }
            }
        }
        if let Some(ops) = build.get("operators").and_then(Value::as_array) {
            for op in ops {
                if op.get("operator").and_then(Value::as_str) == Some("simulate") && !name.is_empty() {
                    let rel_b = format!("baked/{name}");
                    if !scene_dir.join(&rel_b).is_dir() {
                        return Err(Error::new(
                            Failure::NotFound,
                            "farm.missing_asset",
                            format!("missing baked simulation folder \"{rel_b}\" for \"{name}\""),
                            "run `rendom bake` locally before sending the scene to the farm",
                        ));
                    }
                    add_entry(&scene_dir, &rel_b, false, &mut found, &mut slang_queue)?;
                }
            }
        }
        Ok(())
    };

    if let Some(arr) = data.get("objects").and_then(Value::as_array) {
        for obj in arr {
            scan_obj(obj)?;
        }
    }
    if let Some(models) = data.get("models").and_then(Value::as_object) {
        for mlist in models.values() {
            if let Some(arr) = mlist.as_array() {
                for obj in arr {
                    scan_obj(obj)?;
                }
            }
        }
    }
    if let Some(parts) = data.get("parts").and_then(Value::as_object) {
        for part in parts.values() {
            if let Some(arr) = part.get("objects").and_then(Value::as_array) {
                for obj in arr {
                    scan_obj(obj)?;
                }
            }
        }
    }

    // Resolve recursive #include inside all .slang files
    while let Some((rel_sl, abs_sl)) = slang_queue.pop() {
        let sl_dir = Path::new(&rel_sl)
            .parent()
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();
        let text = fs::read_to_string(&abs_sl).unwrap_or_default();
        for inc in extract_slang_includes(&text) {
            let inc_norm = inc.replace('\\', "/");
            if inc_norm.starts_with("rendom/") && !scene_dir.join(&inc_norm).is_file() {
                continue; // built-in engine shader embedded in rendom binary
            }
            let cand1 = normalize_join(&sl_dir, &inc_norm);
            let cand2 = normalize_join("", &inc_norm);
            let resolved = cand1
                .filter(|c| scene_dir.join(c).is_file())
                .or_else(|| cand2.filter(|c| scene_dir.join(c).is_file()));
            let Some(inc_rel) = resolved else {
                return Err(Error::new(
                    Failure::NotFound,
                    "farm.missing_asset",
                    format!("missing Slang #include \"{inc}\" referenced from \"{rel_sl}\""),
                    "place the included shader inside the scene folder",
                ));
            };
            add_entry(&scene_dir, &inc_rel, false, &mut found, &mut slang_queue)?;
        }
    }

    let mut files = BTreeMap::new();
    for (rel, abs) in found {
        let sha = sha256_file_hex(&abs)?;
        files.insert(rel, (abs, sha));
    }

    let carries_performance = ["acts", "scripts"].into_iter()
        .any(|key| data[key].as_array().is_some_and(|items| !items.is_empty()));
    let mut frozen = None;
    if carries_performance {
        let (snapshot, _, clock) = crate::load::snapshot_file(&scene_abs, explicit_time, "rendom farm")?;
        let home = rendom_act::home(&scene_abs);
        let stage = tempfile::tempdir().map_err(|error| Error::new(Failure::Engine,
            "farm.bundle_io", format!("cannot prepare frozen performance folder: {error}"),
            "check permissions and free space in the temporary directory"))?;
        let target = home.join("frozen");
        for file in rendom_act::freeze(&snapshot, &clock.time, stage.path())? {
            let name = file.file_name().expect("frozen snapshot filename");
            let path = target.join(name);
            let rel = path.strip_prefix(&scene_dir).expect("frozen snapshot inside the scene")
                .to_string_lossy().replace('\\', "/");
            if files.contains_key(&rel) {
                return Err(Error::new(Failure::Refused, "perform.wrong_snapshot",
                    format!("scene asset {rel} occupies a frozen snapshot path"),
                    "move the scene asset out of the performance folder"));
            }
            files.insert(rel, (file.clone(), sha256_file_hex(&file)?));
        }
        frozen = Some(std::sync::Arc::new(stage));
    }

    Ok(SceneBundle {
        _frozen: frozen,
        scene_dir,
        rel_scene,
        rel_time,
        files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_shader_returns_clear_error() {
        let td = tempfile::tempdir().unwrap();
        let sc = td.path().join("s.json");
        fs::write(&sc, r#"{"looks":{"m":{"kind":"material.film","surface":"shaders/missing.slang"}}}"#).unwrap();
        let err = collect_scene_bundle(&sc, None).unwrap_err();
        assert_eq!(err.code, "farm.missing_asset");
        assert!(err.message.contains("shaders/missing.slang"));
    }

    #[test]
    fn bundle_loads_frozen_rows_in_an_empty_node_folder() {
        let local = tempfile::tempdir().unwrap();
        let node = tempfile::tempdir().unwrap();
        let path = local.path().join("scene.json");
        let text = serde_json::json!({
            "schema":"rendom.scene/1", "name":"work", "frame":[9,16], "seed":1,
            "objects":[{"name":"box","class":"block","size":[0.4,0.4,0.4],"at":[0,0,0.2],"look":"plain"}],
            "looks":{"plain":{"kind":"material.plain"}},
            "shots":[{"name":"s1","from":0,"to":4,
                "camera":[{"at":0,"pos":[1,-5,2],"target":[1,0,0.2],"vfov":40}]}],
            "acts":[{"name":"glide","who":"box","do":"walk_to","from":0,"to":[2,0,0.2]}],
            "scripts":["absent.luau"],
        }).to_string();
        let clock = rendom_core::FilmTime::read("time.json", r#"{"rate":[24,1],"end":192000,"strikes":{}}"#).unwrap();
        fs::write(&path, text).unwrap();
        fs::write(local.path().join("time.json"), serde_json::to_vec(&clock).unwrap()).unwrap();

        // Simulates a script runner that supplied the rows at the source. It is absent from both
        // directories when the bundle and the ready film are opened.
        let loaded = crate::load::scene(&path, || Ok(clock.strikes.clone())).unwrap();
        let id = rendom_scene::SceneId::of(0, &loaded.scene, &clock);
        let draft = rendom_scene::Draft::new(id, loaded.scene, clock.clone(), local.path()).unwrap();
        let solid = rendom_solid::Solid::prepare_draft(&draft).unwrap();
        let source = rendom_act::Play::new(draft, &solid).unwrap().finish().unwrap();
        rendom_act::freeze(&source, &clock, &rendom_act::home(&path).join("kept")).unwrap();

        let bundle = collect_scene_bundle(&path, None).unwrap();
        assert!(bundle.files.keys().all(|rel| !rel.ends_with(".luau") && !rel.ends_with(".wav")));
        for (rel, (file, digest)) in bundle.files {
            let there = node.path().join(rel);
            fs::create_dir_all(there.parent().unwrap()).unwrap();
            fs::copy(file, &there).unwrap();
            assert_eq!(sha256_file_hex(&there).unwrap(), digest);
        }
        let there = node.path().join(bundle.rel_scene);
        let loaded = crate::load::scene(&there, || Ok(clock.strikes.clone())).unwrap();
        let frozen = crate::load::frozen(&loaded.scene, &clock, &there).unwrap();
        let end = frozen.strike("glide.ends").unwrap();
        assert_eq!(frozen.film().state_at(end).unwrap(), source.film().state_at(end).unwrap());
        let manifest = rendom_act::home(&there).join("frozen/performance.json");
        fs::remove_file(manifest).unwrap();
        assert_eq!(crate::load::frozen(&loaded.scene, &clock, &there).unwrap_err().code, "perform.no_snapshot");
    }

    #[test]
    fn refuses_private_and_escaping_paths() {
        assert!(!is_safe_rel_path("../secret.json", false));
        assert!(!is_safe_rel_path("voice/clip.wav", false));
        assert!(!is_safe_rel_path("keys/prod.pem", false));
        assert!(is_safe_rel_path("shaders/wall.slang", false));
        assert!(is_safe_rel_path("meshes/rock.glb", false));
    }
}
