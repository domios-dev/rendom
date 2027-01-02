//! Tables that scripts make: which one belongs to an object, whether it is the right one, making
//! it anew, and removing files that nothing speaks of any more.
//!
//! A table is found by the digest of all that made it: the text of the script, its parameters, and
//! the size of the object. So a table cannot be old without being noticed, and equal copies share
//! one file by themselves. Only the script itself counts, not what it imports.

use crate::{builtin, puffs};
use crate::measure::number;
use crate::part::SEED;
use crate::unfold::{Unfolded, unfold_value};
use crate::{entries, name_of, refused, unknown};
use rendom_core::random::of_element;
use rendom_core::{Column, Digest, Error, Failure, Shape, Table, Tick, When};
use rendom_scene::{
    Build, CameraKey, Object, Scene, Shot, TABLE_BIN_SCHEMA, TableFile, TableMaker, other_spelling, shapes_twice,
    path_fault, read_table_ref,
};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

/// The folder of tables beside a scene.
const FOLDER: &str = "tables";

/// A file younger than this may belong to a scene that is being written this moment.
const JUST_MADE: Duration = Duration::from_secs(600);

const FORM: &str =
    "write \"table\": {\"made_by\": {\"script\": \"stones.py\", \"with\": {\"seed\": 7}}}";

/// What a table is made from.
#[derive(Debug, Clone, PartialEq)]
struct Wanted {
    maker: TableMaker,
    /// Its place in the list `tables`.
    key: String,
}

fn engine(code: &str, message: String, next: impl Into<String>) -> Error {
    Error::new(Failure::Engine, code, message, next)
}

/// The script, which must lie in the folder of the film, also after following links.
fn script_path(folder: &Path, script: &str) -> Result<PathBuf, Error> {
    let outside = |why: &str| {
        refused(
            "table.script",
            format!("the script \"{script}\" {why}"),
            "write the path of a file in the folder of the film: \"stones.py\"",
        )
    };
    if let Some(fault) = path_fault(script) {
        return Err(outside(fault));
    }
    let real = |path: &Path| path.canonicalize();
    let path = real(&folder.join(script))
        .map_err(|error| outside(&format!("cannot be found: {error}")))?;
    let inside = real(folder).is_ok_and(|folder| path.starts_with(folder));
    if !inside || !path.is_file() {
        return Err(outside("is not a file in the folder of the film"));
    }
    Ok(path)
}

/// The digest of a script. Line ends do not count: Git writes them in its own way on each system.
fn script_digest(path: &Path) -> Result<Digest, Error> {
    let text = std::fs::read(path).map_err(|error| {
        let next = "check the file and its rights";
        engine(
            "table.script",
            format!("{} cannot be read: {error}", path.display()),
            next,
        )
    })?;
    let text: Vec<u8> = text.into_iter().filter(|byte| *byte != b'\r').collect();
    Ok(Digest::of(&text))
}

/// Every number in the one form, so that 7 and 7.0 ask for the same table.
fn plain(value: &Value) -> Value {
    match value {
        Value::Number(x) => x.as_f64().map_or_else(|| value.clone(), number),
        Value::Array(list) => list.iter().map(plain).collect(),
        Value::Object(map) => map.iter().map(|(k, v)| (k.clone(), plain(v))).collect(),
        value => value.clone(),
    }
}

/// `tower/3_wall` as the beginning of a file name.
fn stem(object: &str) -> String {
    object.replace('/', "_")
}

/// `tower_wall` out of `tables/tower_wall.3fa9c2e1.rtab`; `None` for files we have not named.
fn stem_of(file: &str) -> Option<&str> {
    let name = file.rsplit('/').next()?;
    let (rest, ending) = name.rsplit_once('.')?;
    let (stem, digest) = rest.rsplit_once('.')?;
    let ours = matches!(ending, "rtab" | "json")
        && digest.len() == 8
        && digest.bytes().all(|b| b.is_ascii_hexdigit())
        && !stem.is_empty()
        && stem.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    ours.then_some(stem)
}

impl Unfolded {
    fn folder(&self) -> Result<&Path, Error> {
        self.folder.as_deref().ok_or_else(|| {
            refused(
                "scene.external_table",
                "the scene has table files, and the folder of the film was not given",
                "load it with Unfolded::in_folder",
            )
        })
    }

    fn file_in(&self, rel: &str) -> Result<Vec<u8>, String> {
        let folder = self.folder().map_err(|error| error.message)?;
        if let Some(real) = other_spelling(folder, rel) {
            return Err(format!("on the disk it is spelled \"{real}\""));
        }
        std::fs::read(folder.join(rel)).map_err(|error| error.to_string())
    }

    /// The command that makes the table of an object.
    fn command(&self, object: &str) -> String {
        let object = self
            .made
            .get(object)
            .map_or(object, |origin| &origin.object);
        let file = match self.file.contains(' ') {
            true => format!("\"{}\"", self.file),
            false => self.file.clone(),
        };
        format!("rendom table make {object} --scene {file}")
    }

    /// What the table of each object with `made_by` is to be made from.
    fn wanted(&self) -> Result<BTreeMap<String, Wanted>, Error> {
        let mut wanted = BTreeMap::new();
        let mut scripts = BTreeMap::new();
        let mut errors = Vec::new();
        for object in entries(&self.scene, "objects") {
            let made_by = object
                .get("build")
                .and_then(|b| b.pointer("/table/made_by"));
            let (name, Some(made_by)) = (name_of(object), made_by) else {
                continue;
            };
            let Some(size) = self.metres.get(name) else {
                errors.push(self.at(
                    refused(
                        "size.missing",
                        format!("{name}: missing size, from which its table is made"),
                        format!("write \"size\": [width, depth, height] in metres for {name}"),
                    ),
                    name,
                ));
                continue;
            };
            match self.maker(name, made_by, *size, &mut scripts).and_then(|maker| self.with_hits(name, object, maker)) {
                Ok(maker) => {
                    let key = maker.digest.to_string()[..16].to_owned();
                    wanted.insert(name.to_owned(), Wanted { maker, key });
                }
                Err(error) => errors.push(self.at(error, name)),
            }
        }
        Error::all(errors).map_or(Ok(wanted), Err)
    }

    fn maker(
        &self,
        name: &str,
        made_by: &Value,
        size: [f64; 3],
        scripts: &mut BTreeMap<String, Digest>,
    ) -> Result<TableMaker, Error> {
        let wrong = |what: &str| refused("scene.invalid_value", format!("{name}: {what}"), FORM);
        let keys = made_by
            .as_object()
            .ok_or_else(|| wrong("\"made_by\" is not an object"))?;
        if let Some(key) = keys
            .keys()
            .find(|key| !["script", "builtin", "with"].contains(&key.as_str()))
        {
            return Err(refused(
                "scene.unknown_key",
                format!(
                    "{name}: unknown field `{key}` in \"made_by\"; allowed: script or builtin, with"
                ),
                FORM,
            ));
        }
        let script = made_by.get("script").and_then(Value::as_str);
        let builtin = made_by.get("builtin").and_then(Value::as_str);
        if script.is_some() == builtin.is_some() {
            return Err(wrong("\"made_by\" names one script or one builtin"));
        }
        let with = match made_by.get("with") {
            None => Map::new(),
            Some(with) => with
                .as_object()
                .cloned()
                .ok_or_else(|| wrong("\"with\" is not an object"))?,
        };
        if with.contains_key("size") {
            return Err(refused(
                "size.twice",
                format!(
                    "{name}: the size of its table is fixed by \"size\" at the object and by \"with\"; remove one"
                ),
                "the script gets the size of the object by itself",
            ));
        }
        let (script, code, mut parameters) = match (builtin, script) {
            (Some(builtin), _) => builtin::asked(builtin, &with).map_err(|mut error| {
                error.message = format!("{name}: {}", error.message);
                error
            })?,
            (None, script) => {
                let script = script.expect("one of the two is there");
                let code = match scripts.get(script) {
                    Some(code) => *code,
                    None => {
                        let code = script_digest(&script_path(self.folder()?, script)?)?;
                        scripts.insert(script.to_owned(), code);
                        code
                    }
                };
                let with = with.iter().map(|(k, v)| (k.clone(), plain(v)));
                (script.to_owned(), code, with.collect())
            }
        };
        parameters.insert("size".into(), size.map(number).to_vec().into());
        let text = json!(parameters).to_string();
        let digest = Digest::of_parts([
            ("script", script.as_bytes()),
            ("code", &code.0[..]),
            ("parameters", text.as_bytes()),
        ]);
        Ok(TableMaker {
            script,
            parameters,
            digest,
        })
    }

    /// The recipe of dust that rises where stones strike holds the hits it is made from.
    fn with_hits(&self, name: &str, object: &Map<String, Value>, maker: TableMaker) -> Result<TableMaker, Error> {
        if maker.script != "builtin:puffs" {
            return Ok(maker);
        }
        let object = Value::Object(object.clone());
        let known = puffs::simulations(&self.scene);
        let named = object.pointer("/build/table/made_by/with/on_hits").and_then(Value::as_str);
        let simulation = named.ok_or_else(|| {
            let next = format!("write with.on_hits, one of: {}", known.join(", "));
            refused("knob.outside", format!("{name}: \"on_hits\" is missing, the simulation whose stones raise the dust"), next)
        })?;
        puffs::same_moment(&self.scene, &object, simulation)?;
        let of = |hits: Value| -> Result<TableMaker, Error> {
            let mut parameters = maker.parameters.clone();
            // the box is only for finding it; the dust lies where the hits are
            parameters.remove("size");
            parameters.insert(puffs::ON_HITS.into(), simulation.into());
            parameters.insert(puffs::HITS.into(), hits);
            parameters.insert(puffs::MIDDLE.into(), puffs::middle(&object)?);
            let text = json!(parameters).to_string();
            let digest = Digest::of_parts([("recipe", &b"puffs 1"[..]), ("parameters", text.as_bytes())]);
            Ok(TableMaker { script: maker.script.clone(), parameters, digest })
        };
        if let Some(hits) = puffs::hits_of(self.folder()?, simulation)? {
            return of(hits);
        }
        // On a machine without the bake the table that lies there is still good, and `rendom bake` can begin with it.
        let lines = self.tables.as_object().into_iter().flat_map(Map::values);
        let files = lines.filter_map(|line| line.get("file")?.as_str()).filter(|file| stem_of(file) == Some(&stem(name)));
        for file in files {
            let there = self.file_in(file).ok().and_then(|bytes| TableFile::read_bytes(file, &bytes).ok());
            if let Some(there) = there {
                let same = of(there.maker.parameters.get(puffs::HITS).cloned().unwrap_or_default())?;
                if same.digest == there.maker.digest {
                    return Ok(same);
                }
            }
        }
        Err(refused("cache.missing", format!("{name}: \"{simulation}\" is not baked, so nobody knows where its stones strike"), "rendom bake --scene scene.json"))
    }

    /// File and digest on the line of the list `tables` with this key.
    fn listed(&self, key: &str) -> Result<Option<(&str, Digest)>, Error> {
        let Some(line) = self.tables.get(key) else {
            return Ok(None);
        };
        let text = |key: &str| line.get(key).and_then(Value::as_str);
        let digest = text("digest").and_then(|digest| Digest::try_from(digest.to_owned()).ok());
        match (
            text("file").filter(|file| path_fault(file).is_none()),
            digest,
        ) {
            (Some(file), Some(digest)) => Ok(Some((file, digest))),
            _ => Err(refused(
                "scene.invalid_value",
                format!("the line \"{key}\" under \"tables\" has no file and digest"),
                "remove the line and make the table: rendom table make",
            )),
        }
    }

    /// The table of one object, if it is there and is the one that is wanted.
    fn table_of(&self, name: &str, wanted: &Wanted) -> Result<Table, Error> {
        let Some((file, digest)) = self.listed(&wanted.key)? else {
            return Err(refused(
                "table.stale",
                format!(
                    "the table of \"{name}\" {}",
                    self.why_stale(name, &wanted.maker)
                ),
                self.command(name),
            ));
        };
        let table = read_table_ref(name, &self.file, file, Some(digest), &mut |rel| {
            self.file_in(rel)
        })
        .map_err(|error| Error {
            next: self.command(name),
            ..error
        })?;
        if table.maker.digest != wanted.maker.digest {
            return Err(refused(
                "table.stale",
                format!("the file \"{file}\" was made from other values than those of \"{name}\""),
                self.command(name),
            ));
        }
        Ok(table.columns)
    }

    /// What has changed since the last table of this object, as far as its file still tells.
    fn why_stale(&self, name: &str, maker: &TableMaker) -> String {
        let lines = self.tables.as_object().into_iter().flat_map(Map::values);
        let files = lines.filter_map(|line| line.get("file")?.as_str());
        let earlier = files
            .filter(|file| stem_of(file) == Some(&stem(name)))
            .filter_map(|file| TableFile::read_bytes(file, &self.file_in(file).ok()?).ok())
            .next();
        let Some(earlier) = earlier.map(|table| table.maker) else {
            return "has not been made yet for its script, parameters and size".into();
        };
        let keys: BTreeSet<&String> = earlier
            .parameters
            .keys()
            .chain(maker.parameters.keys())
            .collect();
        let mut changed = Vec::new();
        for key in keys {
            let of = |maker: &TableMaker| {
                maker
                    .parameters
                    .get(key)
                    .map_or("nothing".into(), Value::to_string)
            };
            let (old, new) = (of(&earlier), of(maker));
            if old != new {
                changed.push(format!("{key} was {old} and is {new}"));
            }
        }
        if changed.is_empty() {
            changed.push(format!("the script \"{}\" has changed", maker.script));
        }
        format!("is out of date: {}", changed.join(", "))
    }

    /// The file that holds the table of each object, for those that have one, and whether a script
    /// makes it.
    pub fn table_files(&self) -> Result<BTreeMap<String, (String, bool)>, Error> {
        let mut files = BTreeMap::new();
        for (name, wanted) in self.wanted()? {
            if let Some((file, _)) = self.listed(&wanted.key)? {
                files.insert(name, (file.to_owned(), true));
            }
        }
        for object in entries(&self.scene, "objects") {
            let file = object
                .get("build")
                .and_then(|build| build.pointer("/table/file"));
            if let Some(file) = file.and_then(Value::as_str) {
                files.insert(name_of(object).to_owned(), (file.to_owned(), false));
            }
        }
        Ok(files)
    }

    /// All table files of the scene, by the names of their objects. All mistakes come at once.
    pub(crate) fn read_tables(&self) -> Result<BTreeMap<String, Stored>, Error> {
        self.read_tables_except(&BTreeSet::new())
    }

    /// The same, skipping disk reads for objects whose tables are supplied in memory.
    pub(crate) fn read_tables_except(
        &self,
        skip: &BTreeSet<String>,
    ) -> Result<BTreeMap<String, Stored>, Error> {
        let mut tables = BTreeMap::new();
        let mut errors = Vec::new();
        let mut shared: BTreeMap<String, Table> = BTreeMap::new();
        for (name, wanted) in self.wanted()? {
            if skip.contains(&name) {
                continue;
            }
            let table = match shared.get(&wanted.key) {
                Some(table) => Ok(table.clone()),
                None => self.table_of(&name, &wanted),
            };
            match table {
                Ok(table) => {
                    shared.entry(wanted.key).or_insert_with(|| table.clone());
                    tables.insert(name, table.into());
                }
                Err(error) => errors.push(self.at(error, &name)),
            }
        }
        for object in entries(&self.scene, "objects") {
            let table = object.get("build").and_then(|build| build.get("table"));
            let (name, Some(file)) = (name_of(object), table.and_then(|t| t.get("file"))) else {
                continue;
            };
            if skip.contains(name) {
                continue;
            }
            // A column may be called "file"; only a text is a reference.
            let Some(file) = file.as_str() else { continue };
            let read = || {
                self.folder()?;
                if let Some(fault) = path_fault(file) {
                    return Err(refused(
                        "table.invalid_path",
                        format!("object \"{name}\" table path \"{file}\" {fault}"),
                        "write a relative path such as \"tables/tower_wall.5a46bf0d.rtab\"",
                    ));
                }
                let digest = table.and_then(|t| t.get("digest")).and_then(Value::as_str);
                let digest = digest
                    .map(|digest| Digest::try_from(digest.to_owned()))
                    .transpose()?;
                read_table_ref(name, &self.file, file, digest, &mut |rel| self.file_in(rel))
            };
            match read() {
                Ok(own) => {
                    let scene = object["build"].get("shapes").and_then(Value::as_array).map_or(0, Vec::len);
                    if let Some(error) = shapes_twice(name, file, &own.shapes, scene) {
                        errors.push(self.at(error, name));
                    }
                    tables.insert(name.to_owned(), Stored { table: own.columns, shapes: own.shapes });
                }
                Err(error) => errors.push(self.at(error, name)),
            }
        }
        Error::all(errors).map_or(Ok(tables), Err)
    }
}

/// What a table file holds for an object.
#[derive(Debug, Clone)]
pub(crate) struct Stored {
    pub table: Table,
    /// Empty: those of the scene count, if it has any.
    pub shapes: Vec<Shape>,
}

impl From<Table> for Stored {
    fn from(table: Table) -> Self {
        Self { table, shapes: Vec::new() }
    }
}

/// One table that has to be made.
#[derive(Debug, Clone, PartialEq)]
pub struct Job {
    /// The objects that will share it.
    pub objects: Vec<String>,
    /// Script, parameters with the size, and the digest of both.
    pub maker: TableMaker,
    /// Why the table there is does not do: `table.stale`, `table.missing`, `table.digest_mismatch`.
    pub why: Error,
}

/// The tables of a scene that have to be made. Nothing has been run yet.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// What will be made; empty if all tables are right.
    pub jobs: Vec<Job>,
    scene: Value,
    unfolded: Unfolded,
    wanted: BTreeMap<String, Wanted>,
}

/// Tables that were made.
#[derive(Debug, Clone, PartialEq)]
pub struct Made {
    /// The scene text with the new list `tables`. Written as one revision, one undo brings the old
    /// stones back: their files are still there.
    pub scene: Value,
    /// The new files, relative to the folder, with the objects that use them.
    pub files: Vec<(String, Vec<String>)>,
}

/// Finds out which tables have to be made for `names`: objects of the scene, single copies or
/// members. No names: all of the scene. `file` is the path of the scene, for the errors.
pub fn plan(file: &str, scene: &Value, folder: &Path, names: &[&str]) -> Result<Plan, Error> {
    let mut unfolded = unfold_value(scene)?.in_folder(folder);
    unfolded.file = file.to_owned();
    let wanted = unfolded.wanted()?;
    let asked = |object: &str, name: &str| {
        let origin = unfolded.made.get(object);
        object == name
            || origin.is_some_and(|origin| origin.object == name)
            || (name.contains('/') && object.starts_with(&format!("{name}_")))
    };
    for name in names {
        if !wanted.keys().any(|object| asked(object, name)) {
            let known = wanted.keys().map(String::as_str);
            let next = "name an object whose table has \"made_by\"";
            return Err(unknown(
                "object with a table that a script makes",
                name,
                known,
                next,
            ));
        }
    }
    let mut jobs: Vec<Job> = Vec::new();
    for (object, wanted) in &wanted {
        if !names.is_empty() && !names.iter().any(|name| asked(object, name)) {
            continue;
        }
        if let Some(job) = jobs.iter_mut().find(|job| job.maker == wanted.maker) {
            job.objects.push(object.clone());
        } else if let Err(why) = unfolded.table_of(object, wanted) {
            jobs.push(Job {
                objects: vec![object.clone()],
                maker: wanted.maker.clone(),
                why,
            });
        }
    }
    Ok(Plan {
        jobs,
        scene: scene.clone(),
        unfolded,
        wanted,
    })
}

impl Plan {
    /// The programs that [`Plan::run`] starts, one for each script, word by word.
    pub fn commands(&self, python: &str) -> Vec<Vec<String>> {
        let scripts: BTreeSet<&str> = self
            .jobs
            .iter()
            .map(|job| job.maker.script.as_str())
            .filter(|script| !builtin::is_builtin(script))
            .collect();
        let words = |script| {
            [python, "-B", "run_tables.py", script]
                .map(str::to_owned)
                .to_vec()
        };
        scripts.into_iter().map(words).collect()
    }

    /// Runs the scripts and writes the files. The scene is given back only if every script has
    /// ended well and every table passes the check; else no file was written.
    pub fn run(self, python: &str) -> Result<Made, Error> {
        let folder = self.unfolded.folder()?.to_owned();
        let work = tempfile::tempdir().map_err(|error| {
            let next = "check the disk and the folder for temporary files";
            engine(
                "table.write",
                format!("no folder for the work: {error}"),
                next,
            )
        })?;
        for (name, text) in [
            ("run_tables.py", include_str!("run_tables.py")),
            (
                "rendom_table.py",
                include_str!("../../../tools/rendom_table.py"),
            ),
        ] {
            std::fs::write(work.path().join(name), text).map_err(|error| {
                engine(
                    "table.write",
                    format!("{name} cannot be written: {error}"),
                    "check the disk",
                )
            })?;
        }

        let mut tables = BTreeMap::new();
        for job in &self.jobs {
            if let Some(columns) = builtin::make(&job.maker.script, &job.maker.parameters, self.unfolded.folder().ok()) {
                let columns = columns.map_err(|mut error| {
                    error.message = format!("{}: {}", job.objects.join(", "), error.message);
                    error
                })?;
                tables.insert(job.maker.digest, finished(job, columns)?);
            }
        }
        for words in self.commands(python) {
            let script = &words[3];
            let jobs: Vec<&Job> = self
                .jobs
                .iter()
                .filter(|job| job.maker.script == *script)
                .collect();
            for (job, columns) in
                jobs.iter()
                    .zip(run_script(python, &folder, script, &jobs, work.path())?)
            {
                tables.insert(job.maker.digest, finished(job, columns)?);
            }
        }
        // A script that was changed while it ran has made something else than what is written down.
        if self.unfolded.wanted()? != self.wanted {
            return Err(refused(
                "table.stale",
                "a script was changed while it ran; nothing was taken over",
                "run the same command again",
            ));
        }
        self.check(&tables)?;

        let mut lines = Map::new();
        // Lines that this scene needs no more go; the revisions before still have them.
        for wanted in self.wanted.values() {
            if let Some(line) = self.unfolded.tables.get(&wanted.key) {
                lines.insert(wanted.key.clone(), line.clone());
            }
        }
        let mut files = Vec::new();
        for job in &self.jobs {
            let table = &tables[&job.maker.digest];
            let digest = Digest::of(&table.to_rtab_bytes()?).to_string();
            let file = format!("{FOLDER}/{}.{}.rtab", stem(&job.objects[0]), &digest[..8]);
            table.write_rtab(folder.join(&file))?;
            let key = &self.wanted[&job.objects[0]].key;
            lines.insert(key.clone(), json!({"file": file, "digest": digest}));
            files.push((file, job.objects.clone()));
        }
        let mut scene = self.scene;
        scene["tables"] = lines.into();
        Ok(Made { scene, files })
    }

    /// Builds every built-in table in `self.jobs` in memory without writing any `.rtab` file to
    /// disk (used by `--dry-run` to judge built-in tables and their motion overlays in memory).
    pub fn build_builtins_in_memory(&self) -> Result<BTreeMap<String, Table>, Error> {
        let mut out = BTreeMap::new();
        for job in &self.jobs {
            if let Some(columns) = builtin::make(&job.maker.script, &job.maker.parameters, self.unfolded.folder().ok()) {
                let columns = columns.map_err(|mut error| {
                    error.message = format!("{}: {}", job.objects.join(", "), error.message);
                    error
                })?;
                let tf = finished(job, columns)?;
                for obj in &job.objects {
                    out.insert(obj.clone(), tf.columns.clone());
                }
            }
        }
        Ok(out)
    }

    /// The check of the scene, for the new tables together with the build of their objects.
    fn check(&self, tables: &BTreeMap<Digest, TableFile>) -> Result<(), Error> {
        let mut only = self.unfolded.clone();
        let new = |name: &str| {
            self.jobs
                .iter()
                .find(|job| job.objects.iter().any(|o| o == name))
        };
        if let Some(objects) = only.scene["objects"].as_array_mut() {
            objects.retain(|object| new(object["name"].as_str().unwrap_or_default()).is_some());
        }
        only.scene["groups"] = json!([]);
        let own = self.jobs.iter().flat_map(|job| {
            let columns = &tables[&job.maker.digest].columns;
            job.objects
                .iter()
                .map(|name| (name.clone(), columns.clone().into()))
        });
        let layout = only.with_tables(own.collect())?;
        let default = rendom_core::Name::new("default")?;
        let mut looks = layout.looks;
        let mut objects = Vec::new();
        for object in layout.objects {
            let look = object.look.unwrap_or_else(|| default.clone());
            looks
                .entry(look.clone())
                .or_insert_with(|| rendom_scene::Look {
                    kind: default.clone(),
                    surface: None,
                    lights: None,
                    behind: None,
                    picture: Vec::new(),
                    light_mode: None,
                    values: BTreeMap::new(),
                });
            let size = self.unfolded.metres[object.name.as_str()].map(|x| x as f32);
            objects.push(Object {
                name: object.name,
                class: object.class.unwrap_or_default(),
                size,
                size_reason: None,
                at: [0.0; 3],
                yaw: 0.0,
                pitch: 0.0,
                roll: 0.0,
                look,
                seen: object.seen,
                casts: object.casts,
                hidden: false,
                keys: Vec::new(),
                build: object.build,
            });
        }
        let moment = |seconds| When::tick(Tick::from_seconds(seconds));
        let camera = rendom_core::Camera {
            pos: [0.0, -1.0, 0.0],
            target: [0.0; 3],
            vfov: 30.0,
            focus: 1.0,
            aperture: 0.0,
            shift: [0.0; 2],
        };
        let scene = Scene {
            schema: rendom_scene::SCHEMA.into(),
            name: layout.name,
            frame: [1, 1],
            seed: layout.seed,
            speed: layout.speed,
            wind: layout.wind,
            film: layout.film,
            objects,
            models: layout.models,
            groups: Vec::new(),
            looks,
            tracks: BTreeMap::new(),
            links: Vec::new(),
            light_zones: Vec::new(),
            acts: Vec::new(),
            scripts: Vec::new(),
            sound: None,
            sounds: Vec::new(),
            buses: Vec::new(),
            rooms: Vec::new(),
            shots: vec![Shot {
                name: default,
                from: moment(0.0),
                to: moment(1.0),
                shutter: 0.0,
                path: Default::default(),
                camera: vec![CameraKey {
                    at: moment(0.0),
                    ease: Default::default(),
                    corner: false,
                    camera,
                }],
            }],
        };
        let mut errors = scene.check();
        for object in &scene.objects {
            if let Build::Pieces { table, .. } | Build::Points { table, .. } = &object.build
                && table.rows() == 0
            {
                let next = "let the script give at least one row";
                errors.push(refused(
                    "table.empty",
                    format!("the table of \"{}\" is empty", object.name),
                    next,
                ));
            }
        }
        Error::all(errors).map_or(Ok(()), Err)
    }
}

/// A made table as it is stored: with what made it, and with seeds. Without seeds the stones would
/// take them from the name of their object, and copies that share a table would not be equal.
fn finished(job: &Job, mut columns: Table) -> Result<TableFile, Error> {
    if columns.column(SEED).is_none() {
        let [a, b, c, d, ..] = job.maker.digest.0;
        let from = u32::from_le_bytes([a, b, c, d]);
        let ids = columns.u32s("id").unwrap_or_default();
        let seeds = ids.iter().map(|id| of_element(from, *id)).collect();
        columns = columns.with(SEED, Column::U32(seeds));
    }
    Ok(TableFile {
        schema: TABLE_BIN_SCHEMA.into(),
        maker: job.maker.clone(),
        columns,
        shapes: Vec::new(),
    })
}

/// Lets one script make the tables of its jobs, without a shell, in the folder of the film.
fn run_script(
    python: &str,
    folder: &Path,
    script: &str,
    jobs: &[&Job],
    work: &Path,
) -> Result<Vec<Table>, Error> {
    let failed = |what: String| {
        let next = format!(
            "correct \"{script}\"; it needs a function table(size, **with) that gives the columns"
        );
        engine("table.maker_failed", format!("\"{script}\" {what}"), next)
    };
    let outs: Vec<PathBuf> = (0..jobs.len())
        .map(|i| work.join(format!("{i}.rtab")))
        .collect();
    // Left over from another script.
    outs.iter().for_each(|out| drop(std::fs::remove_file(out)));
    let orders = jobs.iter().zip(&outs).map(|(job, out)| {
        let mut with = job.maker.parameters.clone();
        let size = with.remove("size");
        json!({"size": size, "with": with, "out": out})
    });
    let orders = Value::from(orders.collect::<Vec<_>>()).to_string();
    let path = script_path(folder, script)?;
    let mut child = Command::new(python)
        .arg("-B")
        .arg(work.join("run_tables.py"))
        .arg(folder.join(script))
        .current_dir(path.parent().unwrap_or(folder))
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            engine(
                "table.no_python",
                format!("\"{python}\" cannot be started: {error}"),
                "install Python 3, or name it in the variable RENDOM_PYTHON",
            )
        })?;
    // If the program has ended already, its own words tell more than this.
    let _ = child
        .stdin
        .take()
        .map(|mut to| to.write_all(orders.as_bytes()));
    let ended = child
        .wait_with_output()
        .map_err(|error| failed(error.to_string()))?;
    if !ended.status.success() {
        let said = String::from_utf8_lossy(&ended.stderr);
        let last = said
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .unwrap_or("said nothing");
        return Err(failed(format!("ended with an error: {last}")));
    }
    let read = |out: &PathBuf| {
        let bytes =
            std::fs::read(out).map_err(|error| failed(format!("gave no table: {error}")))?;
        TableFile::read_bytes(script, &bytes).map(|table| table.columns)
    };
    outs.iter().map(read).collect()
}

/// One file of the folder `tables`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OldTable {
    /// Relative to the folder of the film.
    pub file: String,
    /// Its size.
    pub bytes: u64,
    /// Where it is spoken of, or why it stays; empty for a file that may go.
    pub kept_by: String,
}

/// What the clean-up has found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Cleaned {
    /// Files that nothing speaks of. They are gone if `removed` says so.
    pub old: Vec<OldTable>,
    /// Files that stay.
    pub kept: Vec<OldTable>,
    /// Whether the old files were removed.
    pub removed: bool,
}

impl Cleaned {
    /// The room that the old files take, in bytes.
    pub fn old_bytes(&self) -> u64 {
        self.old.iter().map(|table| table.bytes).sum()
    }
}

/// Finds the table files that no text in the folder of the film speaks of: no scene, none of its
/// revisions, no variant, and also no note or script. With `remove` it removes them. Removed
/// tables can only be made anew.
pub fn clean(folder: &Path, remove: bool) -> Result<Cleaned, Error> {
    let mut names = Vec::new();
    let tables = folder.join(FOLDER);
    if tables.is_dir() {
        for path in listed(&tables)? {
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default();
            if path.is_file() && stem_of(name).is_some() {
                names.push((name.to_owned(), path));
            }
        }
    }
    let wanted: HashSet<&str> = names.iter().map(|(name, _)| name.as_str()).collect();
    let mut spoken = BTreeMap::new();
    if !wanted.is_empty() {
        search(folder, folder, 0, &wanted, &mut spoken)?;
    }

    let mut found = Cleaned::default();
    let mut going = Vec::new();
    for (name, path) in &names {
        let about = path.metadata().map_err(|error| unreadable(path, &error))?;
        let young = about
            .modified()
            .is_ok_and(|then| then.elapsed().map_or(true, |age| age < JUST_MADE));
        let kept_by = match spoken.get(name) {
            Some(file) => file.clone(),
            None if young => "made a few minutes ago".to_owned(),
            None => String::new(),
        };
        let table = OldTable {
            file: format!("{FOLDER}/{name}"),
            bytes: about.len(),
            kept_by,
        };
        if table.kept_by.is_empty() {
            going.push(path);
            found.old.push(table);
        } else {
            found.kept.push(table);
        }
    }
    if remove {
        for path in going {
            std::fs::remove_file(path).map_err(|error| {
                engine(
                    "table.write",
                    format!("{} cannot be removed: {error}", path.display()),
                    "close the program that holds it",
                )
            })?;
        }
        found.removed = true;
    }
    Ok(found)
}

/// Not knowing what a file says, nothing may be removed.
fn unreadable(path: &Path, error: &std::io::Error) -> Error {
    engine(
        "table.clean",
        format!(
            "{} cannot be read: {error}; nothing was removed",
            path.display()
        ),
        "close the program that holds it, and run the command again",
    )
}

fn listed(folder: &Path) -> Result<Vec<PathBuf>, Error> {
    let paths =
        std::fs::read_dir(folder).and_then(|list| list.map(|entry| Ok(entry?.path())).collect());
    let mut paths: Vec<PathBuf> = paths.map_err(|error| unreadable(folder, &error))?;
    paths.sort();
    Ok(paths)
}

/// Files that hold pictures, sound or tables, and no words about tables.
const NO_TEXT: [&str; 12] = [
    "png", "jpg", "jpeg", "exr", "mp4", "mov", "wav", "mp3", "flac", "rtab", "npy", "npz",
];

/// Notes for each wanted name the first file that has it.
fn search(
    root: &Path,
    folder: &Path,
    depth: usize,
    wanted: &HashSet<&str>,
    spoken: &mut BTreeMap<String, String>,
) -> Result<(), Error> {
    if depth > 16 {
        let error = std::io::Error::other("the folders lie too deep in each other");
        return Err(unreadable(folder, &error));
    }
    for path in listed(folder)? {
        if path.is_dir() {
            // Pictures, and the tables themselves.
            if depth > 0 || !(path.ends_with("out") || path.ends_with(FOLDER)) {
                search(root, &path, depth + 1, wanted, spoken)?;
            }
            continue;
        }
        let ending = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_lowercase();
        if NO_TEXT.contains(&ending.as_str()) {
            continue;
        }
        let text = std::fs::read(&path).map_err(|error| unreadable(&path, &error))?;
        let word = |byte: &u8| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.');
        for name in text.split(|byte| !word(byte)) {
            // A full stop may follow the name in a sentence.
            let name = std::str::from_utf8(name)
                .unwrap_or_default()
                .trim_matches('.');
            if wanted.contains(name) && !spoken.contains_key(name) {
                let by = path.strip_prefix(root).unwrap_or(&path);
                spoken.insert(name.to_owned(), by.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    Ok(())
}
