//! Parts and repeats become ordinary objects and groups.

use crate::measure::{Measure, number};
use crate::part::{PLACE, Part, SEED, read_parts, turn_knobs};
use crate::place::{
    Inner, Solved, Within, carry, half_box, place_of, short, solve_inside, sources,
    stands_on_floor, way,
};
use crate::tables::Stored;
use crate::{Entry, entries, name_of, refused, unknown};
use rendom_core::Table;
use rendom_core::{Error, Name, Strikes};
use rendom_layout::{
    CheckReport, LayoutObject, LayoutScene, SolvedLayout, SurfaceSampler,
    check_layout_with_surfaces, check_scene,
};
use rendom_scene::Build;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Most copies of one repeat. More things than this are pieces of one object.
const MOST_COPIES: u64 = 1000;

/// Where an unfolded object or group comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Origin {
    /// The object of the scene text.
    pub object: String,
    /// The part it uses.
    pub part: Option<String>,
    /// The number of the copy, from 1, if the object repeats.
    pub copy: Option<u32>,
    /// The member of the part; `None` for a whole copy.
    pub member: Option<String>,
}

/// The box of one use of a part, which is no object of its own.
#[derive(Debug, Clone, PartialEq)]
struct Whole {
    object: Entry,
    size: [f64; 3],
    first: Name,
}

/// A scene without parts and repeats.
#[derive(Debug, Clone, PartialEq)]
pub struct Unfolded {
    /// The scene text as a layout, only with ordinary objects and groups. Names of members have
    /// a stroke.
    pub scene: Value,
    /// Every name that was made here, with its origin.
    pub made: BTreeMap<String, Origin>,
    /// For the name of each use: the object that is as large on x, y and z, and metres to add.
    pub(crate) like: BTreeMap<String, [Measure; 3]>,
    /// For each object of the text: what it became, first and behind the last.
    pub(crate) became: Vec<std::ops::Range<usize>>,
    /// The size in metres of each object with a table that a script makes.
    pub(crate) metres: BTreeMap<String, [f64; 3]>,
    /// The tables that were made, as the scene lists them.
    pub(crate) tables: Value,
    /// Per-object motion overlays for `pieces` / `points` objects, laid over tables in memory so
    /// movement and `made_by` live side by side and `--dry-run` never writes `.rtab` files.
    pub(crate) table_motions: BTreeMap<String, Value>,
    pub(crate) file: String,
    /// Where scripts and tables lie.
    pub(crate) folder: Option<PathBuf>,
    lines: BTreeMap<String, u32>,
    /// The line on which each text in quotes stands first, for names that nothing has.
    quoted: BTreeMap<String, u32>,
    wholes: Vec<Whole>,
}

/// What a written scene was made of.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts {
    /// Uses of parts; each copy of a repeat counts.
    pub parts: usize,
    /// Objects that repeat.
    pub repeats: usize,
    /// Table files.
    pub tables: usize,
}

/// Does the text of a scene need a solver: relations, parts, repeats, camera wishes or tables that
/// scripts make? Otherwise it is a plain scene, which `rendom_scene::Scene` reads.
pub fn is_written(scene: &Value) -> bool {
    let has = |entry: &Entry, keys: &[&str]| keys.iter().any(|key| entry.contains_key(*key));
    let object = |entry: &Entry| {
        let texts = |value: &Value| {
            value
                .as_array()
                .is_some_and(|v| v.iter().any(Value::is_string))
        };
        has(entry, &PLACE[1..])
            || has(entry, &["part", "with", "repeat", "land", "hangs", "into", "motion"])
            || entry.get("size").is_some_and(texts)
            || entry
                .get("at")
                .and_then(Value::as_array)
                .is_some_and(|at| at.len() == 2)
            || entry
                .get("build")
                .is_some_and(|b| b.pointer("/table/made_by").is_some())
    };
    let wish = |camera: &Value| {
        let keys = camera.as_object();
        keys.is_some_and(|keys| has(keys, &["want", "eye_z", "round"]))
    };
    let shot = |entry: &Entry| {
        entry.contains_key("show")
            || match entry.get("camera") {
                Some(Value::Array(keys)) => keys.iter().any(wish),
                Some(Value::Object(_)) => true,
                _ => false,
            }
    };
    scene
        .as_object()
        .is_some_and(|root| has(root, &["parts", "tables", "clock"]))
        || entries(scene, "objects").any(object)
        || entries(scene, "groups").any(|group| has(group, &["centre_x", "lift"]))
        || entries(scene, "shots").any(shot)
}

/// Reads a scene text and unfolds it. A text without parts and repeats comes through unchanged.
pub fn unfold(file: &str, text: &str) -> Result<Unfolded, Error> {
    let text = text.trim_start_matches('\u{feff}');
    let scene: Value = serde_json::from_str(text).map_err(|error| {
        refused(
            "scene.invalid_json",
            error.to_string(),
            "correct this line; docs/AGENT_WORKFLOW.md, section 3, shows the form",
        )
        .at(file, error.line() as u32)
    })?;
    let mut unfolded = Work::new(file, lines_of_names(text)).run(&scene)?;
    unfolded.quoted = lines_of_texts(text);
    Ok(unfolded)
}

/// The same for a scene that is already read, such as one from the store.
pub fn unfold_value(scene: &Value) -> Result<Unfolded, Error> {
    Work::new("scene.json", BTreeMap::new()).run(scene)
}

/// The line on which each `"name": "..."` stands first.
fn lines_of_names(text: &str) -> BTreeMap<String, u32> {
    let mut lines = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        for rest in line.split("\"name\"").skip(1) {
            let name = rest.trim_start().strip_prefix(':').map(str::trim_start);
            let name = name.and_then(|rest| rest.strip_prefix('"')?.split('"').next());
            if let Some(name) = name {
                lines.entry(name.to_owned()).or_insert(i as u32 + 1);
            }
        }
    }
    lines
}

/// The line of each text in quotes; of `"lawn+0.3"` also that of `lawn`.
fn lines_of_texts(text: &str) -> BTreeMap<String, u32> {
    let mut lines = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        for quoted in line.split('"').skip(1).step_by(2) {
            let name = quoted.split(['+', '-']).next().unwrap_or_default();
            for text in [quoted, name.trim()] {
                lines.entry(text.to_owned()).or_insert(i as u32 + 1);
            }
        }
    }
    lines
}

impl Unfolded {
    /// What the scene was made of.
    pub fn counts(&self) -> Result<Counts, Error> {
        let origins = self.made.values().filter(|origin| origin.part.is_some());
        let parts: BTreeSet<_> = origins
            .map(|origin| (&origin.object, origin.copy))
            .collect();
        let copies = self.made.values().filter(|origin| origin.copy == Some(1));
        let repeats: BTreeSet<_> = copies.map(|origin| &origin.object).collect();
        let files = self.table_files()?;
        let tables: BTreeSet<_> = files.values().map(|(file, _)| file).collect();
        Ok(Counts {
            parts: parts.len(),
            repeats: repeats.len(),
            tables: tables.len(),
        })
    }

    /// Gives an error of the solver or the check, and those inside it, the line of the text it
    /// speaks about: that of the unknown name, else that of the first thing it names.
    fn placed(&self, mut error: Error) -> Error {
        let more = std::mem::take(&mut error.more);
        if error.place.is_none() {
            let word = |c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '/'));
            let line = match error.code.as_str() {
                "scene.unknown_name" => {
                    let name = error.message.split('"').nth(1).unwrap_or_default();
                    self.quoted.get(name)
                }
                _ => error.message.split(word).find_map(|name| {
                    let object = self.made.get(name).map_or(name, |origin| &origin.object);
                    self.lines.get(object)
                }),
            };
            let line = line.copied().unwrap_or(1);
            error = error.at(&self.file, line);
        }
        error.more = more.into_iter().map(|error| self.placed(error)).collect();
        error
    }

    /// Tells the folder of the film. A scene with table files cannot be solved without it.
    pub fn in_folder(mut self, folder: impl AsRef<Path>) -> Self {
        self.folder = Some(folder.as_ref().to_owned());
        self
    }

    /// The scene as the solver takes it, with its tables. If a table is not the one that script,
    /// parameters and size ask for (`table.stale`), or its file is not the one that was made,
    /// nothing is given.
    pub fn layout(&self) -> Result<LayoutScene, Error> {
        self.with_tables(self.read_tables()?)
    }

    /// The same as [`Self::layout`], substituting `extra_tables` in memory for any named object
    /// (used by `--dry-run` to judge built-in tables without writing `.rtab` files).
    pub fn layout_with_tables(
        &self,
        extra_tables: BTreeMap<String, Table>,
    ) -> Result<LayoutScene, Error> {
        if extra_tables.is_empty() {
            return self.layout();
        }
        let skip: BTreeSet<String> = extra_tables.keys().cloned().collect();
        let mut tables = self.read_tables_except(&skip)?;
        tables.extend(extra_tables.into_iter().map(|(name, table)| (name, table.into())));
        self.with_tables(tables)
    }

    /// The scene with these tables and their shapes, by the names of their objects.
    pub(crate) fn with_tables(
        &self,
        mut tables: BTreeMap<String, Stored>,
    ) -> Result<LayoutScene, Error> {
        let mut scene = self.scene.clone();
        let objects = scene.get_mut("objects").and_then(Value::as_array_mut);
        for object in objects.into_iter().flatten() {
            let name = object["name"].as_str().unwrap_or_default();
            if tables.contains_key(name) {
                object["build"]["table"] = json!({});
            }
        }
        let mut layout = self.typed(scene)?;
        for object in &mut layout.objects {
            let mut own = tables.remove(object.name.as_str());
            if let (Build::Pieces { shapes, .. }, Some(own)) = (&mut object.build, &mut own)
                && !own.shapes.is_empty()
            {
                *shapes = std::mem::take(&mut own.shapes);
            }
            if let Build::Pieces { table, operators, .. }
            | Build::Copies { table, operators, .. }
            | Build::Points { table, operators } = &mut object.build
            {
                if let Some(own) = own {
                    *table = own.table;
                }
                // the middle of the air that carries points, for a table whose maker knows nothing of it
                let drifts = operators.nodes.iter().any(|node| node.operator.as_str() == "drift");
                if drifts && table.is_points() && table.column("air_place").is_none() {
                    let middle = rendom_core::Column::Vec3(vec![[0.0; 3]; table.rows()]);
                    *table = std::mem::take(table).with("air_place", middle);
                }
                if let Some(overlay) = self.table_motions.get(object.name.as_str()) {
                    let op_names: Vec<&str> =
                        operators.nodes.iter().map(|n| n.operator.as_str()).collect();
                    apply_table_motion_overlay(table, object.yaw, &op_names, overlay)
                        .map_err(|e| self.placed(e))?;
                }
            }
        }
        Ok(layout)
    }

    fn typed(&self, scene: Value) -> Result<LayoutScene, Error> {
        serde_json::from_value(scene).map_err(|error| {
            // The line of the unfolded text helps nobody; the object at fault does.
            for entry in entries(&self.scene, "objects") {
                let one = serde_json::from_value::<LayoutObject>(Value::Object(entry.clone()));
                if let Err(one) = one {
                    let name = name_of(entry);
                    let object = self.made.get(name).map_or(name, |origin| &origin.object);
                    let found = not_a_scene(format!("{name}: {one}"), &one);
                    return located(found, &self.file, self.lines.get(object));
                }
            }
            for shot in entries(&self.scene, "shots") {
                if let Some(found) = wrong_camera(name_of(shot), &shot["camera"]) {
                    return located(found, &self.file, self.lines.get(name_of(shot)));
                }
            }
            not_a_scene(error.to_string(), &error)
        })
    }

    /// Solves all places, sizes and cameras.
    pub fn solve(&self, strikes: &Strikes) -> Result<SolvedLayout, Error> {
        self.solve_with_surfaces(strikes, None)
    }

    /// Same as [`Self::solve`], querying `surfaces` for the real elevation under `(x, y)` whenever
    /// an object stands `on` a sculpted mesh or copies support.
    pub fn solve_with_surfaces(
        &self,
        strikes: &Strikes,
        surfaces: Option<&dyn SurfaceSampler>,
    ) -> Result<SolvedLayout, Error> {
        rendom_layout::solve_with_surfaces(&self.layout()?, strikes, surfaces)
            .map_err(|error| self.placed(error))
    }

    /// Solves all places, sizes and cameras using `extra_tables` in memory for named objects.
    pub fn solve_with_tables(
        &self,
        strikes: &Strikes,
        extra_tables: BTreeMap<String, Table>,
    ) -> Result<SolvedLayout, Error> {
        self.solve_with_tables_and_surfaces(strikes, extra_tables, None)
    }

    /// Same as [`Self::solve_with_tables`], querying `surfaces` for sculpted supports.
    pub fn solve_with_tables_and_surfaces(
        &self,
        strikes: &Strikes,
        extra_tables: BTreeMap<String, Table>,
        surfaces: Option<&dyn SurfaceSampler>,
    ) -> Result<SolvedLayout, Error> {
        rendom_layout::solve_with_surfaces(
            &self.layout_with_tables(extra_tables)?,
            strikes,
            surfaces,
        )
        .map_err(|error| self.placed(error))
    }

    /// The check of the layout, and in the same way the class and size of each use as a whole,
    /// which is a group by now and so has neither.
    pub fn check(&self, solved: &SolvedLayout, strikes: &Strikes) -> CheckReport {
        self.check_with_surfaces(solved, strikes, None)
    }

    /// Same as [`Self::check`], querying `surfaces` for the real elevation of sculpted supports.
    pub fn check_with_surfaces(
        &self,
        solved: &SolvedLayout,
        strikes: &Strikes,
        surfaces: Option<&dyn SurfaceSampler>,
    ) -> CheckReport {
        let mut report = check_layout_with_surfaces(solved, strikes, surfaces);
        let mut scene = solved.scene.clone();
        scene.objects.clear();
        scene.groups.clear();
        for whole in &self.wholes {
            let text = |key: &str| Some(whole.object.get(key)?.as_str()?.to_owned());
            let Some(like) = solved.scene.object(whole.first.as_str()) else {
                continue;
            };
            let Ok(name) = Name::new(name_of(&whole.object)) else {
                continue;
            };
            for (_, scale) in solved
                .inherited_scales
                .get(&whole.first)
                .into_iter()
                .flatten()
            {
                scene.groups.push(rendom_scene::Group {
                    name: like.name.clone(),
                    members: vec![name.clone()],
                    scale: Some(*scale),
                });
            }
            scene.objects.push(rendom_scene::Object {
                name,
                class: text("class").unwrap_or_default(),
                size: whole.size.map(|x| x as f32),
                size_reason: text("size_reason"),
                build: Build::default(),
                ..like.clone()
            });
        }
        let sizes = check_scene(&scene, strikes).errors.into_iter();
        // Two scales are already said of the members.
        let own = |e: &Error| e.code.starts_with("size.") && e.code != "size.scale_twice";
        report.errors.extend(sizes.filter(own));
        let placed = |errors: &mut Vec<Error>| {
            *errors = std::mem::take(errors)
                .into_iter()
                .map(|e| self.placed(e))
                .collect();
        };
        placed(&mut report.errors);
        placed(&mut report.warnings);
        report
    }

    /// The error with the line of the object it speaks about.
    pub(crate) fn at(&self, error: Error, name: &str) -> Error {
        let object = self.made.get(name).map_or(name, |origin| &origin.object);
        located(error, &self.file, self.lines.get(object))
    }

    /// Names of the objects, without groups, that an object of the text became.
    pub fn members(&self, object: &str) -> Vec<String> {
        let names = entries(&self.scene, "objects").map(name_of);
        let of = |name: &&str| self.made.get(*name).is_some_and(|o| o.object == object);
        names.filter(of).map(str::to_owned).collect()
    }
}

/// What is wrong with the camera of a shot, by its keys. The two forms it can have hide this from
/// the reader of the text.
fn wrong_camera(shot: &str, camera: &Value) -> Option<Error> {
    const KEYS: [&str; 9] = ["eye_z", "vfov", "round", "want", "pos", "target", "focus", "aperture", "shift"];
    let (all, timed) = match camera {
        Value::Array(keys) => (keys.iter().collect(), true),
        one => (vec![one], false),
    };
    for (i, camera) in all.into_iter().enumerate() {
        let path = if timed { format!("{shot}.camera.{i}") } else { format!("{shot}.camera") };
        let Some(camera) = camera.as_object() else {
            return Some(refused("scene.invalid_value", format!("{path} is no camera"), "rendom guide camera"));
        };
        let known = |key: &str| KEYS.contains(&key) || (timed && ["at", "ease"].contains(&key));
        if let Some(key) = camera.keys().find(|key| !known(key)) {
            // Words that others use for the way round the thing.
            let asked = match key.as_str() {
                "angle" | "azimuth" | "orbit" | "direction" | "heading" | "yaw" | "turn" => "round",
                key => key,
            };
            let mut all: Vec<&str> = KEYS.to_vec();
            if timed {
                all.extend(["at", "ease"]);
            }
            let near = rendom_layout::nearest_names(asked, all.iter().copied(), all.len());
            return Some(refused(
                "scene.unknown_key",
                format!("{path} has no key \"{key}\"; nearest: {}; all of them: {}", near[0], near.join(", ")),
                "rendom guide camera; round is the way round the thing in degrees",
            ));
        }
        let wrong = match timed {
            true => serde_json::from_value::<rendom_layout::LayoutCameraKey>(camera.clone().into()).err(),
            false => serde_json::from_value::<rendom_layout::CameraSpec>(camera.clone().into()).err(),
        };
        if let Some(error) = wrong {
            return Some(refused("scene.invalid_value", format!("{path}: {error}"), "rendom guide camera"));
        }
    }
    None
}

fn not_a_scene(message: String, error: &serde_json::Error) -> Error {
    let code = match error.to_string().starts_with("unknown field") {
        true => "scene.unknown_key",
        false => "scene.invalid_value",
    };
    let next = "correct this; docs/AGENT_WORKFLOW.md, section 3, lists the allowed keys, in an object also \"part\", \"with\" and \"repeat\"";
    refused(code, message, next)
}

pub(crate) fn located(error: Error, file: &str, line: Option<&u32>) -> Error {
    match line {
        Some(line) if error.place.is_none() => error.at(file, *line),
        _ => error,
    }
}

/// One use of a part: `west_tower`, or `tower/3` in a repeat.
struct Use<'a> {
    name: String,
    part: &'a Part,
    settings: BTreeMap<String, Value>,
    /// Sizes of the members as they stand in the part, with the knobs put in.
    sizes: Vec<[Measure; 3]>,
}

impl Use<'_> {
    /// `west_tower/wall`, `tower/3_wall`: a name has one stroke only.
    fn member(&self, member: &str) -> String {
        let join = if self.name.contains('/') { '_' } else { '/' };
        format!("{}{join}{member}", self.name)
    }

    fn has(&self, name: &str) -> bool {
        self.part
            .objects
            .iter()
            .any(|member| name_of(member) == name)
    }
}

/// One copy of an object, or the object itself.
struct Copy<'a> {
    name: String,
    number: Option<u32>,
    /// What this copy is, if the object uses a part.
    uses: Option<Use<'a>>,
}

struct Work {
    file: String,
    lines: BTreeMap<String, u32>,
    /// The size of every object there will be.
    sizes: BTreeMap<String, [Measure; 3]>,
    solved: Solved,
}

impl Work {
    fn new(file: &str, lines: BTreeMap<String, u32>) -> Self {
        Self {
            file: file.to_owned(),
            lines,
            sizes: BTreeMap::new(),
            solved: Solved::new(),
        }
    }

    fn run(mut self, scene: &Value) -> Result<Unfolded, Error> {
        let own;
        let scene = match scene.get("models") {
            None => scene,
            Some(_) => {
                let mut changed = scene.clone();
                crate::stones::unfold_models(&mut changed)?;
                own = changed;
                &own
            }
        };
        let parts = read_parts(scene)?;
        if scene
            .get("objects")
            .is_some_and(|objects| !objects.is_array())
        {
            return Err(refused(
                "scene.invalid_value",
                "\"objects\" is not a list",
                "write \"objects\": [{...}, {...}]",
            ));
        }
        let mut errors = Vec::new();
        for group in entries(scene, "groups").filter(|group| name_of(group).contains('/')) {
            errors.push(self.at(stroke("group", name_of(group)), name_of(group)));
        }
        // First who is who, then how large, then where.
        let mut all = Vec::new();
        for entry in entries(scene, "objects") {
            match copies(entry, &parts) {
                Ok(copies) => all.push((entry, copies)),
                Err(error) => {
                    let error = self.at(error, name_of(entry));
                    errors.extend(flat(error));
                }
            }
        }
        if let Some(error) = Error::all(errors) {
            return Err(error);
        }
        let like = all_like(&all);
        let mut own_sizes = Vec::new();
        for (entry, copies) in &all {
            let own = own_size(entry, &like).map_err(|error| self.at(error, name_of(entry)))?;
            if let Some(own) = &own {
                self.note_sizes(copies, own);
            }
            own_sizes.push(own);
        }

        let mut errors = Vec::new();
        let mut out = Unfolded {
            scene: Value::Null,
            made: BTreeMap::new(),
            like,
            became: Vec::new(),
            metres: BTreeMap::new(),
            tables: scene.get("tables").cloned().unwrap_or(Value::Null),
            table_motions: BTreeMap::new(),
            file: self.file.clone(),
            folder: None,
            lines: self.lines.clone(),
            quoted: BTreeMap::new(),
            wholes: Vec::new(),
        };
        let mut objects = Vec::new();
        let mut groups = Vec::new();
        for ((entry, copies), own) in all.iter().zip(&own_sizes) {
            let start = objects.len();
            let made = self.place(entry, copies, own.as_ref(), &mut out, &mut groups);
            match made {
                Ok(made) => objects.extend(made),
                Err(error) => errors.extend(flat(self.at(error, name_of(entry)))),
            }
            out.became.push(start..objects.len());
        }
        if let Some(error) = Error::all(errors) {
            return Err(error);
        }

        for object in objects.iter_mut().filter_map(Value::as_object_mut) {
            let name = name_of(object).to_owned();
            let stones = crate::stones::unfold_in(object);
            stones.map_err(|error| self.at(error, &name))?;
            let Some(made_by) = object.get("build").and_then(|b| b.pointer("/table/made_by")).cloned() else {
                continue;
            };
            // Without a size the check has more to say than this.
            if let Some(size) = self.sizes.get(&name) {
                let size = self.all_metres(&name, size)?.map(short);
                // a frame brings the shapes of its stones along, for they follow from the same knobs
                let shapes = crate::builtin::shapes_of(&made_by, size);
                if let Some(shapes) = shapes.map_err(|error| self.at(error, &name))? {
                    object["build"]["shapes"] = serde_json::to_value(shapes).expect("numbers");
                }
                out.metres.insert(name, size);
            }
        }

        let mut scene = scene.clone();
        if let Some(root) = scene.as_object_mut() {
            root.remove("parts");
            root.remove("tables");
            root.insert("objects".into(), objects.into());
            if !groups.is_empty() {
                let list = root.entry("groups").or_insert_with(|| json!([]));
                if let Some(list) = list.as_array_mut() {
                    list.extend(groups);
                }
            }
        }
        out.scene = scene;
        Ok(out)
    }

    fn at(&self, error: Error, name: &str) -> Error {
        located(error, &self.file, self.lines.get(name))
    }

    fn note_sizes(&mut self, copies: &[Copy], own: &[Measure; 3]) {
        for copy in copies {
            let Some(uses) = &copy.uses else {
                self.sizes.insert(copy.name.clone(), own.clone());
                continue;
            };
            for (member, size) in uses.part.objects.iter().zip(&uses.sizes) {
                let size = std::array::from_fn(|axis| match size[axis].of.as_deref() {
                    Some("self") => size[axis].on(&own[axis]),
                    Some(other) => Measure {
                        of: Some(uses.member(other)),
                        ..size[axis].clone()
                    },
                    None => size[axis].clone(),
                });
                self.sizes.insert(uses.member(name_of(member)), size);
            }
        }
    }

    /// A measure in metres.
    fn metres(&self, who: &str, measure: &Measure, axis: usize) -> Result<f64, Error> {
        let mut metres = measure.add;
        let mut share = 1.0;
        let mut at = measure;
        // A longer chain than there are things is a circle.
        for _ in 0..=self.sizes.len() {
            let Some(name) = &at.of else {
                return Ok(metres);
            };
            let Some(next) = self.sizes.get(name) else {
                return Err(unknown(
                    "object",
                    name,
                    self.sizes.keys().map(String::as_str),
                    format!(
                        "correct the size of {who}; a repeat as a whole has no size to take over, a copy has"
                    ),
                ));
            };
            share *= at.by;
            at = &next[axis];
            metres += share * at.add;
        }
        Err(refused(
            "place.circle",
            format!("the size of {who} leads back to itself"),
            "give one of these objects a plain number for its size",
        ))
    }

    /// A size as the solver of the layout reads it, which knows no shares.
    fn written(&self, who: &str, size: &[Measure; 3]) -> Result<Value, Error> {
        let one = |axis: usize| match &size[axis] {
            share if share.by != 1.0 => Ok(number(short(self.metres(who, share, axis)?))),
            whole => Ok(whole.write()),
        };
        Ok(json!([one(0)?, one(1)?, one(2)?]))
    }

    fn all_metres(&self, who: &str, size: &[Measure; 3]) -> Result<[f64; 3], Error> {
        Ok([
            self.metres(who, &size[0], 0)?,
            self.metres(who, &size[1], 1)?,
            self.metres(who, &size[2], 2)?,
        ])
    }

    /// The objects that one entry becomes.
    fn place(
        &mut self,
        entry: &Entry,
        copies: &[Copy],
        own: Option<&[Measure; 3]>,
        out: &mut Unfolded,
        groups: &mut Vec<Value>,
    ) -> Result<Vec<Value>, Error> {
        let name = name_of(entry);
        let [first, ..] = copies else {
            return Ok(Vec::new());
        };
        if first.number.is_none() && first.uses.is_none() {
            let mut entry = entry.clone();
            let motion = entry.remove("motion");
            let named = |name: &str| out.like.contains_key(name);
            if let Some(own) = own.filter(|_| names_in_size(&entry).any(named)) {
                entry.insert("size".into(), self.written(name, own)?);
            }
            if let Some(motion) = motion {
                apply_motion_to_member(&mut entry, &motion, 0, 1, &mut out.table_motions)?;
            }
            return Ok(vec![entry.into()]);
        }
        let own = own.ok_or_else(|| {
            refused(
                "size.missing",
                format!("{name}: missing size"),
                format!("write \"size\": [width, depth, height] in metres for {name}"),
            )
        })?;
        let size = self.all_metres(name, own)?;
        let yaw = entry.get("yaw").and_then(Value::as_f64).unwrap_or(0.0);
        let half = half_box(size, yaw);
        let place = place_of(entry);
        let (place, spots) = match entry.get("repeat") {
            None => (place, vec![Within::default()]),
            Some(repeat) => spots(name, &place, repeat, copies.len(), half)?,
        };

        let mut objects = Vec::new();
        // Upwards each copy stands on the one before, in its middle.
        let pile = entry.get("repeat").filter(|repeat| repeat["along"] == "z");
        let gap = pile.and_then(|repeat| repeat["gap"].as_f64()).unwrap_or(0.0);
        let below = copies.iter().map(|copy| {
            let mut place = Entry::from_iter([("on".to_owned(), copy.name.as_str().into())]);
            if gap != 0.0 {
                place.insert("lift".into(), number(gap));
            }
            place
        });
        let places: Vec<Entry> = match pile {
            None => copies.iter().map(|_| place.clone()).collect(),
            Some(_) => std::iter::once(place).chain(below).take(copies.len()).collect(),
        };
        let total_copies = copies.len();
        let entry_motion = entry.get("motion").cloned();
        for (copy_idx, ((copy, spot), place)) in copies.iter().zip(&spots).zip(&places).enumerate() {
            let origin = |member: Option<&str>| Origin {
                object: name.to_owned(),
                part: copy.uses.as_ref().map(|uses| uses.part.name.clone()),
                copy: copy.number,
                member: member.map(str::to_owned),
            };
            if copy.number.is_some() {
                out.made.insert(copy.name.clone(), origin(None));
            }
            let Some(uses) = &copy.uses else {
                let mut one = entry.clone();
                one.remove("repeat");
                one.remove("motion");
                one.insert("name".into(), copy.name.as_str().into());
                one.insert("size".into(), self.written(name, own)?);
                PLACE.iter().for_each(|key| drop(one.remove(*key)));
                one.extend(carry(place, spot));
                if let Some(motion) = &entry_motion {
                    apply_motion_to_member(&mut one, motion, copy_idx, total_copies, &mut out.table_motions)?;
                }
                let mut one = Value::Object(one);
                own_stones(&mut one, &copy.name)?;
                objects.push(one);
                continue;
            };
            let mut made = self.place_members(entry, place, uses, spot, size, yaw)?;
            if let Some(motion) = &entry_motion {
                for member in &mut made {
                    apply_motion_to_member(member, motion, copy_idx, total_copies, &mut out.table_motions)?;
                }
            }
            let names: Vec<&str> = made.iter().map(name_of).collect();
            for (full, member) in names.iter().zip(&uses.part.objects) {
                out.made
                    .insert((*full).to_owned(), origin(Some(name_of(member))));
            }
            if copy.number.is_none_or(|number| number == 1) {
                out.wholes.push(Whole {
                    object: entry.clone(),
                    size,
                    first: Name::new(names[0])?,
                });
            }
            groups.push(json!({"name": copy.name, "members": names}));
            objects.extend(made.into_iter().map(Value::Object));
        }
        if first.number.is_some() {
            let names: Vec<&str> = copies.iter().map(|copy| copy.name.as_str()).collect();
            groups.push(json!({"name": name, "members": names}));
        }
        Ok(objects)
    }

    /// The members of one use of a part.
    fn place_members(
        &mut self,
        entry: &Entry,
        place: &Entry,
        uses: &Use,
        spot: &Within,
        size: [f64; 3],
        yaw: f64,
    ) -> Result<Vec<Entry>, Error> {
        // The members with the knobs put in.
        let mut members = Vec::new();
        for member in &uses.part.objects {
            let mut member = member.clone();
            member.remove("size");
            let mut value = Value::Object(member);
            turn_knobs(&mut value, &uses.settings);
            let Value::Object(member) = value else {
                unreachable!("an object stays one")
            };
            let full = uses.member(name_of(&member));
            let written = &self.sizes[&full];
            let own = member.get("yaw").and_then(Value::as_f64).unwrap_or(0.0);
            let inner = Inner {
                name: name_of(&member).to_owned(),
                size: self.all_metres(&full, written)?,
                yaw: own,
                place: place_of(&member),
            };
            let written = self.written(&full, written)?;
            members.push((member, full, written, inner));
        }
        let inner: Vec<&Inner> = members.iter().map(|(.., inner)| inner).collect();
        let middles = solve_inside(&uses.part.name, &uses.name, size, &inner, &mut self.solved)?;

        // Each one in the box as it stands in the world, turned.
        let [cos, sin] = way(yaw);
        let whole = half_box(size, yaw);
        let within = |inner: &Inner| {
            let [x, y, z] = middles[&inner.name];
            let mid = [cos * x - sin * y, sin * x + cos * y, z];
            Within::new(whole, half_box(inner.size, yaw + inner.yaw), mid)
        };
        let alone: Vec<bool> = inner
            .iter()
            .map(|inner| !leans(&inner.place, uses))
            .collect();
        let screen = place.contains_key("screen");
        let fits = |inner: &Inner| {
            let in_box = within(inner);
            (0..2).all(|axis| in_box.low[axis] == 0.0 && in_box.high[axis] == 0.0)
        };
        let anchor = (0..inner.len()).find(|&i| alone[i] && (!screen || fits(inner[i])));
        let Some(anchor) = anchor else {
            return Err(refused(
                "part.screen",
                format!(
                    "{} is placed by the screen, and no member of part \"{}\" that leans on no other fills its width and depth",
                    uses.name, uses.part.name
                ),
                "place it by \"at\" or a neighbour, or give the part a foot as wide and deep as \"self\"",
            ));
        };
        let anchor_mid = within(inner[anchor]).mid;
        let anchor_name = uses.member(&inner[anchor].name);

        let mut made = Vec::new();
        for (i, (member, full, written, own)) in members.iter().enumerate() {
            let in_box = within(own);
            let from_anchor = [0, 1].map(|axis| short(in_box.mid[axis] - anchor_mid[axis]));
            let keys = if alone[i] && !(screen && i != anchor) {
                carry(place, &spot.then(&in_box))
            } else {
                beside_siblings(
                    own,
                    uses,
                    place,
                    &spot.then(&in_box),
                    &anchor_name,
                    from_anchor,
                    yaw != 0.0,
                )
            };
            let mut one = member.clone();
            PLACE.iter().for_each(|key| drop(one.remove(*key)));
            one.insert("name".into(), full.as_str().into());
            one.insert("size".into(), written.clone());
            let turned = yaw + own.yaw;
            if turned != 0.0 {
                one.insert("yaw".into(), number(turned));
            }
            for name in one
                .get_mut("into")
                .and_then(Value::as_array_mut)
                .into_iter()
                .flatten()
            {
                rename_sibling(name, uses)?;
            }
            one.extend(keys);
            hand_down(entry, &mut one, stands_on_floor(&own.place));
            made.push(one);
        }
        Ok(made)
    }
}

/// A copy without a part has no knob `seed`, so its table gets one here.
fn own_stones(copy: &mut Value, name: &str) -> Result<(), Error> {
    if let Some(made_by) = copy
        .pointer_mut("/build/table/made_by")
        .and_then(Value::as_object_mut)
        && let Some(with) = made_by
            .entry("with")
            .or_insert_with(|| json!({}))
            .as_object_mut()
        && !with.contains_key(SEED)
    {
        // As large as a knob can hold, so that a script gets the same kind of number everywhere.
        let seed = Name::new(name)?.object_id().0 % (1 << 24);
        with.insert(SEED.into(), seed.into());
    }
    Ok(())
}

/// Every error by itself, without the others inside.
pub(crate) fn flat(mut error: Error) -> Vec<Error> {
    let more = std::mem::take(&mut error.more);
    std::iter::once(error).chain(more).collect()
}

fn stroke(what: &str, name: &str) -> Error {
    refused(
        "scene.stroke_name",
        format!(
            "{what} name \"{name}\" must not contain a stroke (strokes are for members of parts and repeats)"
        ),
        format!("write \"{}\"", name.replace('/', "_")),
    )
}

/// Which copies and members an object of the text will have.
fn copies<'a>(entry: &Entry, parts: &'a BTreeMap<String, Part>) -> Result<Vec<Copy<'a>>, Error> {
    let name = name_of(entry);
    if name.contains('/') {
        return Err(stroke("object", name));
    }
    let mut plain = entry.clone();
    for key in ["part", "with", "repeat", "build", "motion"] {
        plain.remove(key);
    }
    serde_json::from_value::<LayoutObject>(plain.into())
        .map_err(|error| not_a_scene(format!("{name}: {error}"), &error))?;
    let part = match entry.get("part") {
        None => None,
        Some(part) => {
            let part = part.as_str().unwrap_or_default();
            let known = parts.keys().map(String::as_str);
            let next = "take a part that stands under \"parts\", or add it there";
            Some(
                parts
                    .get(part)
                    .ok_or_else(|| unknown("part", part, known, next))?,
            )
        }
    };
    let wrong = match part {
        None => entry
            .contains_key("with")
            .then_some(("with", "name the part it is for: \"part\": \"tower\"")),
        Some(_) => entry.contains_key("build").then_some((
            "build",
            "a part is built by its members: write \"build\" there",
        )),
    };
    if let Some((key, next)) = wrong {
        return Err(refused(
            "scene.unknown_key",
            format!("\"{key}\" does not belong to \"{name}\""),
            next,
        ));
    }
    let count = match entry.get("repeat") {
        None => None,
        Some(repeat) => Some(count(name, repeat)?),
    };
    let numbers: Vec<Option<u32>> = match count {
        None => vec![None],
        Some(count) => (1..=count).map(Some).collect(),
    };
    let with = entry.get("with");
    let copy = |number: Option<u32>| {
        let name = number.map_or(name.to_owned(), |number| format!("{name}/{number}"));
        let uses = part.map(|part| {
            let settings = part.settings(&name, with)?;
            let knob = |knob: &str| {
                settings.get(knob).and_then(Value::as_f64).ok_or_else(|| {
                    refused(
                        "size.invalid_ref",
                        format!(
                            "the knob \"{knob}\" of part \"{}\" is no number of metres",
                            part.name
                        ),
                        "take a knob with one number for a size",
                    )
                })
            };
            let read = |member: &Entry| member_size(part, member, knob);
            let sizes = part
                .objects
                .iter()
                .map(read)
                .collect::<Result<_, Error>>()?;
            Ok::<_, Error>(Use {
                name: name.clone(),
                part,
                settings,
                sizes,
            })
        });
        Ok(Copy {
            number,
            uses: uses.transpose()?,
            name,
        })
    };
    numbers.into_iter().map(copy).collect()
}

fn three(who: &str, size: Option<&Value>) -> Result<[Value; 3], Error> {
    let size = size.and_then(Value::as_array).cloned().unwrap_or_default();
    size.try_into().map_err(|_| {
        refused(
            "size.missing",
            format!("{who}: size must have 3 values [x, y, z]"),
            format!("write \"size\": [width, depth, height] for {who}"),
        )
    })
}

fn member_size(
    part: &Part,
    member: &Entry,
    knob: impl Fn(&str) -> Result<f64, Error>,
) -> Result<[Measure; 3], Error> {
    let who = format!("member \"{}\" of part \"{}\"", name_of(member), part.name);
    let [x, y, z] = three(&who, member.get("size"))?;
    let read = |value: &Value| {
        let size = Measure::read(value, &knob)?;
        let siblings = || part.objects.iter().map(name_of);
        match size.of.as_deref() {
            Some(name) if name != "self" && !siblings().any(|own| own == name) => Err(unknown(
                "member",
                name,
                siblings().chain(["self"]),
                "a part knows only its own members: name one of them, or \"self\"",
            )),
            _ => Ok(size),
        }
    };
    Ok([read(&x)?, read(&y)?, read(&z)?])
}

/// Which object is as large as each use. A size may name a use as if it were an object.
fn all_like(all: &[(&Entry, Vec<Copy>)]) -> BTreeMap<String, [Measure; 3]> {
    let mut like = BTreeMap::new();
    for uses in all
        .iter()
        .flat_map(|(_, copies)| copies)
        .filter_map(|c| c.uses.as_ref())
    {
        let measure = |axis: usize| {
            let members = uses.part.objects.iter().zip(&uses.sizes);
            let own = members.filter(|(_, size)| size[axis].of.as_deref() == Some("self"));
            // The whole of it if a member has that, else back from its share.
            let own = own.min_by_key(|(_, size)| size[axis].by != 1.0);
            let (member, size) = own.expect("checked: one member has it from self");
            let share = size[axis].by;
            Measure {
                of: Some(uses.member(name_of(member))),
                by: 1.0 / share,
                add: 0.0 - size[axis].add / share,
            }
        };
        like.insert(uses.name.clone(), std::array::from_fn(measure));
    }
    like
}

/// The things whose measures the size of an entry takes over.
fn names_in_size(entry: &Entry) -> impl Iterator<Item = &str> {
    let size = entry.get("size").and_then(Value::as_array);
    let texts = size.into_iter().flatten().filter_map(Value::as_str);
    texts.map(|text| text.split(['+', '-']).next().unwrap_or_default().trim())
}

/// The size that an object of the text says itself.
fn own_size(
    entry: &Entry,
    like: &BTreeMap<String, [Measure; 3]>,
) -> Result<Option<[Measure; 3]>, Error> {
    if !entry.contains_key("size") {
        return Ok(None);
    }
    let values = three(name_of(entry), entry.get("size"))?;
    let mut size = [0.0; 3].map(Measure::plain);
    for (axis, value) in values.iter().enumerate() {
        let read = Measure::read(value, no_knob)?;
        if read.by != 1.0 {
            return Err(refused(
                "size.invalid_ref",
                format!("{value} takes a share of another thing; only a member of a part can do that"),
                "write metres, or a whole measure with metres: \"lawn-2\"",
            ));
        }
        size[axis] = through(read, axis, like);
    }
    Ok(Some(size))
}

fn no_knob(name: &str) -> Result<f64, Error> {
    Err(refused(
        "size.invalid_ref",
        format!("\"${name}\" stands outside a part"),
        "write metres; knobs are for members of a part",
    ))
}

/// A measure of a use becomes the measure of its member that is as large.
pub(crate) fn through(
    size: Measure,
    axis: usize,
    like: &BTreeMap<String, [Measure; 3]>,
) -> Measure {
    match size.of.as_ref().and_then(|name| like.get(name)) {
        Some(like) => size.on(&like[axis]),
        None => size,
    }
}

const HOW_TO_REPEAT: &str = "write \"repeat\": {\"count\": 6, \"along\": \"x\", \"gap\": 4}, or as a ring \
                             {\"count\": 6, \"around\": \"rock\", \"radius\": 20}";

fn count(name: &str, repeat: &Value) -> Result<u32, Error> {
    let wrong = |what: String| refused("repeat.invalid", format!("{name}: {what}"), HOW_TO_REPEAT);
    let count = repeat.get("count").and_then(Value::as_u64);
    let count = count.filter(|count| (1..=MOST_COPIES).contains(count));
    let count = count.ok_or_else(|| wrong(format!("count must be 1 to {MOST_COPIES}")))?;
    let keys = repeat.as_object().into_iter().flat_map(|map| map.keys());
    let keys: Vec<&str> = keys
        .map(String::as_str)
        .filter(|key| *key != "count")
        .collect();
    let has = |wanted: [&str; 2]| keys.len() == 2 && wanted.iter().all(|key| keys.contains(key));
    if !has(["along", "gap"]) && !has(["around", "radius"]) {
        return Err(wrong(format!(
            "a repeat has not the keys {}",
            keys.join(", ")
        )));
    }
    Ok(count as u32)
}

/// The places of the copies, and the relations of the whole that they start from.
fn spots(
    name: &str,
    place: &Entry,
    repeat: &Value,
    count: usize,
    half: [f64; 3],
) -> Result<(Entry, Vec<Within>), Error> {
    let wrong = |what: &str| refused("repeat.invalid", format!("{name}: {what}"), HOW_TO_REPEAT);
    let metres = |key: &str| repeat.get(key).and_then(Value::as_f64);
    let mut spots = vec![Within::default(); count];
    if place.contains_key("screen") {
        return Err(refused(
            "place.twice",
            format!("{name}: one point of the screen cannot place {count} copies"),
            "place the repeat by \"at\", \"on\" or a neighbour",
        ));
    }
    if let Some(around) = repeat.get("around") {
        let radius = metres("radius").filter(|radius| *radius > 0.0);
        let radius = radius.ok_or_else(|| wrong("the radius must be above zero"))?;
        if !around.is_string() {
            return Err(wrong(
                "\"around\" must be the name of the thing in the middle",
            ));
        }
        for (axis, found) in ["x", "y"].iter().zip(sources(place)) {
            if let [other, ..] = &found[..] {
                return Err(refused(
                    "place.twice",
                    format!("{name}: {axis} is fixed by {other} and repeat.around; remove one"),
                    format!("remove one of {other}, repeat.around on {name}"),
                ));
            }
        }
        let mut place = place.clone();
        if place.get("on") != Some(around) {
            place.insert("align".into(), json!({"x": around, "y": around}));
        }
        for (i, spot) in spots.iter_mut().enumerate() {
            let [cos, sin] = way(360.0 * i as f64 / count as f64);
            spot.mid = [radius * cos, radius * sin, 0.0];
        }
        return Ok((place, spots));
    }
    let axis = match repeat.get("along").and_then(Value::as_str) {
        Some("x") => 0,
        Some("y") => 1,
        Some("z") => 2,
        _ => return Err(wrong("\"along\" is x, y or z")),
    };
    let gap = metres("gap").ok_or_else(|| wrong("\"gap\" must be a number of metres"))?;
    if axis == 2 {
        return Ok((place.clone(), spots));
    }
    let step = 2.0 * half[axis] + gap;
    for (i, spot) in spots.iter_mut().enumerate() {
        let (i, last) = (i as f64, count as f64 - 1.0);
        spot.low[axis] = i * step;
        spot.mid[axis] = (i - 0.5 * last) * step;
        spot.high[axis] = (last - i) * step;
    }
    Ok((place.clone(), spots))
}

/// Does a member say its place by another member?
fn leans(place: &Entry, uses: &Use) -> bool {
    let named = place.iter().flat_map(|(_, value)| match value {
        Value::Object(map) => map.values().collect(),
        value => vec![value],
    });
    named.filter_map(Value::as_str).any(|name| uses.has(name))
}

/// The relations of a member that leans on others. What it says by them stays as it is, only
/// with their full names; the rest is said by the middle of the member `anchor`.
fn beside_siblings(
    own: &Inner,
    uses: &Use,
    whole: &Entry,
    in_whole: &Within,
    anchor: &str,
    from_anchor: [f64; 2],
    turned: bool,
) -> Entry {
    // Its height comes from the box, not from a sibling.
    let floor = own.place.get("on").is_none_or(|on| on == "self");
    // Nothing but `at` can say this height then, and `at` says the other two directions as well.
    if floor && !whole.contains_key("on") {
        return carry(whole, in_whole);
    }
    let sibling = |name: &Value| {
        let name = name.as_str().filter(|name| uses.has(name))?;
        Some(Value::from(uses.member(name)))
    };
    let mut keys = Entry::new();
    let mut aside = [0.0; 2];
    let mut align = Entry::new();
    let authored = [0, 1].map(|axis| {
        let one = own.place.get("aside").and_then(|v| v.get(axis)?.as_f64());
        one.unwrap_or(0.0)
    });
    // Standing on a sibling, or beside one, gives a middle where nothing else is said.
    let neighbour = ["left_of", "right_of", "front_of", "behind"]
        .iter()
        .any(|key| own.place.get(*key).is_some());
    let middle = neighbour || !floor;
    for (axis, sources) in sources(&own.place).iter().enumerate() {
        let by_sibling = match sources
            .first()
            .map(|source| (source, source.split_once('.')))
        {
            None => middle,
            Some((_, Some(("align", side)))) => {
                own.place["align"].get(side).and_then(sibling).is_some()
            }
            Some((_, Some(_))) => !floor,
            Some((key, None)) => own.place.get(key).and_then(sibling).is_some(),
        };
        if turned || !by_sibling {
            align.insert(["x", "y"][axis].into(), anchor.into());
            aside[axis] = from_anchor[axis];
            continue;
        }
        aside[axis] = authored[axis];
        match sources
            .first()
            .map(|source| (source, source.split_once('.')))
        {
            Some((_, Some(("align", side)))) => {
                let name = own.place["align"].get(side).and_then(sibling);
                align.insert(side.into(), name.unwrap_or_default());
            }
            Some((_, Some((_, side)))) => {
                let inside = keys.entry("inside").or_insert_with(|| json!({}));
                inside[side] = own.place["inside"][side].clone();
            }
            Some((key, None)) => {
                let name = own.place.get(key).and_then(sibling);
                keys.insert(key.clone(), name.unwrap_or_default());
                if let Some(gap) = own.place.get("gap") {
                    keys.insert("gap".into(), gap.clone());
                }
            }
            None => {}
        }
    }
    if floor {
        let z = carry(whole, in_whole);
        let z = z
            .into_iter()
            .filter(|(key, _)| key == "on" || key == "lift");
        keys.extend(z);
    } else {
        for key in ["on", "lift"] {
            if let Some(value) = own.place.get(key) {
                keys.insert(key.into(), sibling(value).unwrap_or_else(|| value.clone()));
            }
        }
    }
    if !align.is_empty() {
        keys.insert("align".into(), align.into());
    }
    if aside != [0.0; 2] {
        keys.insert("aside".into(), aside.map(number).to_vec().into());
    }
    keys
}

fn rename_sibling(name: &mut Value, uses: &Use) -> Result<(), Error> {
    let text = name.as_str().unwrap_or_default();
    if !uses.has(text) {
        return Err(unknown(
            "member",
            text,
            uses.part.objects.iter().map(name_of),
            "\"into\" in a part names its own members; for other things write it at the object",
        ));
    }
    *name = uses.member(text).into();
    Ok(())
}

/// The keys of the object that uses the part, for one member.
fn hand_down(entry: &Entry, member: &mut Entry, on_floor: bool) {
    for (key, value) in entry {
        match key.as_str() {
            "name" | "class" | "size" | "part" | "with" | "repeat" | "yaw" | "motion" => {}
            key if PLACE.contains(&key) => {}
            // Why the whole hangs says nothing of what stands on its members.
            "hangs" if !on_floor => {}
            "hangs" | "size_reason" => {
                member.entry(key.as_str()).or_insert_with(|| value.clone());
            }
            "into" => {
                let own = member.entry("into").or_insert_with(|| json!([]));
                if let (Some(own), Some(more)) = (own.as_array_mut(), value.as_array()) {
                    own.extend(more.iter().cloned());
                }
            }
            _ => {
                member.insert(key.clone(), value.clone());
            }
        }
    }
}

/// Unfolds a written-scene `"motion"` block (`{"operators": [...], "extra": {...}, "spread": S}`
/// or a non-destructive table overlay `{"from": [...], "spread": S, ...}`) onto one unfolded
/// member or repeat copy. For `solid` objects, writes `build.extra` + `build.operators`; for
/// `pieces`/`points` objects, records the overlay in `table_motions` so it is laid over the table
/// in memory without touching `made_by` or `.rtab` files.
pub(crate) fn apply_motion_to_member(
    member: &mut Entry,
    motion: &Value,
    copy_idx: usize,
    total_copies: usize,
    table_motions: &mut BTreeMap<String, Value>,
) -> Result<(), Error> {
    let Some(motion_map) = motion.as_object() else {
        return Err(refused(
            "scene.invalid_value",
            format!("{}: \"motion\" must be an object", name_of(member)),
            "use rendom scene motion add NAME OPERATOR ...",
        ));
    };
    let ops = motion_map
        .get("operators")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let spread = motion_map
        .get("spread")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let arrive_shift = if total_copies > 1 && spread > 0.0 {
        -((spread * 48_000.0 * (total_copies - 1 - copy_idx) as f64 / (total_copies - 1) as f64)
            .round() as i64)
    } else {
        0
    };
    let fall_shift = if total_copies > 1 && spread > 0.0 {
        (spread * 48_000.0 * copy_idx as f64 / (total_copies - 1) as f64).round() as i64
    } else {
        0
    };

    let member_name = name_of(member).to_owned();
    let member_yaw = member.get("yaw").and_then(Value::as_f64).unwrap_or(0.0);
    let has_table_overlay = motion_map.keys().any(|k| {
        matches!(
            k.as_str(),
            "from"
                | "spin"
                | "lift"
                | "spread"
                | "offset"
                | "speed"
                | "tumble"
                | "to"
                | "turn"
                | "pairs"
                | "extra"
        )
    }) || arrive_shift != 0
        || fall_shift != 0;

    if ops.is_empty() && !has_table_overlay {
        return Ok(());
    }

    let build = member
        .entry("build")
        .or_insert_with(|| json!({"kind": "solid"}));
    let Some(build_map) = build.as_object_mut() else {
        return Ok(());
    };
    let kind = build_map
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("solid")
        .to_owned();
    // a named shape moves like a solid, a part of the one field of the film does not
    let named = kind == "field" && build_map.contains_key("shape");
    if matches!(kind.as_str(), "plane" | "field") && !named {
        return Ok(());
    }

    if matches!(kind.as_str(), "pieces" | "points") && has_table_overlay {
        let mut overlay = motion_map.clone();
        if arrive_shift != 0 {
            overlay.insert("arrive_shift".into(), json!(arrive_shift));
        }
        if fall_shift != 0 {
            overlay.insert("fall_shift".into(), json!(fall_shift));
        }
        table_motions.insert(member_name, Value::Object(overlay));
    }

    if (named || matches!(kind.as_str(), "solid" | "letters" | "mesh"))
        && let Some(extra_src) = motion_map.get("extra").and_then(Value::as_object)
    {
        let extra_dst = build_map
            .entry("extra")
            .or_insert_with(|| json!({}));
        if let Some(dst) = extra_dst.as_object_mut() {
            for (col_name, col_val) in extra_src {
                let mut val = col_val.clone();
                // Rotate world-space *_place offsets by -member_yaw into member's object space.
                if col_name.ends_with("_place")
                    && col_name != "anchor_place"
                    && member_yaw != 0.0
                    && let Some(rows) = val.get_mut("vec3").and_then(Value::as_array_mut)
                {
                    let [cos, sin] = way(-member_yaw);
                    for row in rows {
                        if let Some(arr) = row.as_array_mut()
                            && arr.len() == 3
                        {
                            let x = arr[0].as_f64().unwrap_or(0.0);
                            let y = arr[1].as_f64().unwrap_or(0.0);
                            arr[0] = number(short(cos * x - sin * y));
                            arr[1] = number(short(sin * x + cos * y));
                        }
                    }
                }
                if col_name == "arrive"
                    && arrive_shift != 0
                    && let Some(rows) = val.get_mut("i32").and_then(Value::as_array_mut)
                {
                    for row in rows {
                        if let Some(v) = row.as_i64() {
                            *row = json!(v + arrive_shift);
                        }
                    }
                }
                if col_name == "fall_after"
                    && fall_shift != 0
                    && let Some(rows) = val.get_mut("i32").and_then(Value::as_array_mut)
                {
                    for row in rows {
                        if let Some(v) = row.as_i64() {
                            *row = json!(v + fall_shift);
                        }
                    }
                }
                dst.insert(col_name.clone(), val);
            }
        }
    }

    if !ops.is_empty() {
        let existing_ops = build_map
            .entry("operators")
            .or_insert_with(|| json!([]));
        if let Some(list) = existing_ops.as_array_mut() {
            let prev_last = list
                .last()
                .and_then(|n| n.get("name"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            for (idx, mut node) in ops.into_iter().enumerate() {
                if idx == 0
                    && let Some(prev) = &prev_last
                    && let Some(obj) = node.as_object_mut()
                    && obj
                        .get("inputs")
                        .and_then(Value::as_array)
                        .is_none_or(Vec::is_empty)
                {
                    obj.insert("inputs".into(), json!([prev]));
                }
                list.push(node);
            }
        }
    }
    Ok(())
}

/// Applies a non-destructive `"motion"` overlay onto a loaded `pieces`/`points` `Table` in memory,
/// preserving every existing row's `id`, `seed`, `rest_place`, `full_size`, `rest_turn`, and `shape`.
fn apply_table_motion_overlay(
    table: &mut Table,
    yaw_deg: f32,
    op_names: &[&str],
    overlay: &Value,
) -> Result<(), Error> {
    let n = table.rows();
    if n == 0 {
        return Ok(());
    }
    let Some(map) = overlay.as_object() else {
        return Ok(());
    };
    let read_vec3 = |key: &str| -> Option<[f32; 3]> {
        let arr = map.get(key)?.as_array()?;
        if arr.len() != 3 {
            return None;
        }
        Some([
            arr[0].as_f64()? as f32,
            arr[1].as_f64()? as f32,
            arr[2].as_f64()? as f32,
        ])
    };
    let read_extra_vec3 = |col: &str| -> Option<[f32; 3]> {
        let row = map
            .get("extra")?
            .get(col)?
            .get("vec3")?
            .as_array()?
            .first()?
            .as_array()?;
        if row.len() != 3 {
            return None;
        }
        Some([
            row[0].as_f64()? as f32,
            row[1].as_f64()? as f32,
            row[2].as_f64()? as f32,
        ])
    };
    let read_extra_f32 = |col: &str| -> Option<f32> {
        map.get("extra")?
            .get(col)?
            .get("f32")?
            .as_array()?
            .first()?
            .as_f64()
            .map(|v| v as f32)
    };
    let rotate_local = |v: [f32; 3]| -> [f32; 3] {
        if yaw_deg == 0.0 {
            return v;
        }
        let [c, s] = way(-f64::from(yaw_deg));
        let (c, s) = (c as f32, s as f32);
        [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]
    };

    let has_op = |name: &str| op_names.contains(&name);
    let from = read_vec3("from").or_else(|| read_extra_vec3("start_place"));
    let spin = read_vec3("spin").or_else(|| read_extra_vec3("spin"));
    let lift = map
        .get("lift")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .or_else(|| read_extra_f32("lift"));
    let spread = map.get("spread").and_then(Value::as_f64);
    let offset = read_vec3("offset").or_else(|| read_extra_vec3("hang_offset"));
    let speed = read_vec3("speed").or_else(|| read_extra_vec3("fall_speed"));
    let tumble = read_vec3("tumble").or_else(|| read_extra_vec3("tumble"));
    let to = read_vec3("to").or_else(|| read_extra_vec3("swap_place"));
    let turn_deg = map.get("turn").and_then(Value::as_f64).map(|v| v as f32);
    let arrive_shift = map.get("arrive_shift").and_then(Value::as_i64).unwrap_or(0) as i32;
    let fall_shift = map.get("fall_shift").and_then(Value::as_i64).unwrap_or(0) as i32;

    let mut cur = std::mem::take(table);

    if has_op("arrival") || from.is_some() || spin.is_some() || lift.is_some() {
        if let Some(from_world) = from {
            let delta = rotate_local(from_world);
            let rests = cur
                .vec3s("rest_place")
                .map(|s| s.to_vec())
                .unwrap_or_else(|| vec![[0.0; 3]; n]);
            let starts: Vec<[f32; 3]> = rests
                .iter()
                .map(|r| [r[0] + delta[0], r[1] + delta[1], r[2] + delta[2]])
                .collect();
            cur = cur.with("start_place", rendom_core::Column::Vec3(starts));
        } else if has_op("arrival") && cur.column("start_place").is_none() {
            let delta = rotate_local([0.0, 0.0, 12.0]);
            let rests = cur
                .vec3s("rest_place")
                .map(|s| s.to_vec())
                .unwrap_or_else(|| vec![[0.0; 3]; n]);
            let starts: Vec<[f32; 3]> = rests
                .iter()
                .map(|r| [r[0] + delta[0], r[1] + delta[1], r[2] + delta[2]])
                .collect();
            cur = cur.with("start_place", rendom_core::Column::Vec3(starts));
        }
        if let Some(s) = spin {
            cur = cur.with("spin", rendom_core::Column::Vec3(vec![s; n]));
        } else if has_op("arrival") && cur.column("spin").is_none() {
            cur = cur.with("spin", rendom_core::Column::Vec3(vec![[0.0; 3]; n]));
        }
        if let Some(l) = lift {
            cur = cur.with("lift", rendom_core::Column::F32(vec![l; n]));
        } else if has_op("arrival") && cur.column("lift").is_none() {
            cur = cur.with("lift", rendom_core::Column::F32(vec![0.0; n]));
        }
    }

    if has_op("arrival") || has_op("grow") {
        if let Some(sp) = spread {
            cur = stagger_table_arrive(cur, sp);
        } else if cur.column("arrive").is_none() {
            cur = stagger_table_arrive(cur, 0.0);
        }
        if arrive_shift != 0
            && let Some(vals) = cur.i32s("arrive")
        {
            let shifted: Vec<i32> = vals.iter().map(|&v| v.saturating_add(arrive_shift)).collect();
            cur = cur.with("arrive", rendom_core::Column::I32(shifted));
        }
    }

    if has_op("hang") || offset.is_some() {
        if let Some(off) = offset {
            cur = cur.with("hang_offset", rendom_core::Column::Vec3(vec![off; n]));
        } else if cur.column("hang_offset").is_none() {
            cur = cur.with("hang_offset", rendom_core::Column::Vec3(vec![[0.0, 0.0, 2.0]; n]));
        }
    }

    if has_op("fall") || speed.is_some() || tumble.is_some() {
        if let Some(sp) = spread {
            let after: Vec<i32> = (0..n)
                .map(|i| {
                    if n > 1 && sp > 0.0 {
                        (sp * 48_000.0 * i as f64 / (n - 1) as f64).round() as i32
                    } else {
                        0
                    }
                })
                .collect();
            cur = cur.with("fall_after", rendom_core::Column::I32(after));
        } else if cur.column("fall_after").is_none() {
            cur = cur.with("fall_after", rendom_core::Column::I32(vec![0; n]));
        }
        if fall_shift != 0
            && let Some(vals) = cur.i32s("fall_after")
        {
            let shifted: Vec<i32> = vals.iter().map(|&v| v.saturating_add(fall_shift)).collect();
            cur = cur.with("fall_after", rendom_core::Column::I32(shifted));
        }
        if let Some(sp) = speed {
            cur = cur.with("fall_speed", rendom_core::Column::Vec3(vec![sp; n]));
        } else if cur.column("fall_speed").is_none() {
            cur = cur.with("fall_speed", rendom_core::Column::Vec3(vec![[0.0; 3]; n]));
        }
        if let Some(tb) = tumble {
            cur = cur.with("tumble", rendom_core::Column::Vec3(vec![tb; n]));
        } else if cur.column("tumble").is_none() {
            cur = cur.with("tumble", rendom_core::Column::Vec3(vec![[0.0; 3]; n]));
        }
    }

    if has_op("swap") || to.is_some() || turn_deg.is_some() || map.get("pairs").is_some() {
        if let Some(pairs_arr) = map.get("pairs").and_then(Value::as_array) {
            let mut places = cur
                .vec3s("rest_place")
                .map(|s| s.to_vec())
                .unwrap_or_else(|| vec![[0.0; 3]; n]);
            let mut turns = cur
                .turns("rest_turn")
                .map(|s| s.to_vec())
                .unwrap_or_else(|| vec![[0.0, 0.0, 0.0, 1.0]; n]);
            let ids = cur.u32s("id").map(|s| s.to_vec()).unwrap_or_else(|| (1..=n as u32).collect());
            for pair in pairs_arr {
                if let Some(ab) = pair.as_array()
                    && ab.len() == 2
                    && let (Some(a), Some(b)) = (ab[0].as_u64(), ab[1].as_u64())
                    && let (Some(ia), Some(ib)) = (
                        ids.iter().position(|&id| id == a as u32),
                        ids.iter().position(|&id| id == b as u32),
                    )
                {
                    places.swap(ia, ib);
                    turns.swap(ia, ib);
                }
            }
            cur = cur
                .with("swap_place", rendom_core::Column::Vec3(places))
                .with("swap_turn", rendom_core::Column::Turn(turns));
        } else if to.is_some() || turn_deg.is_some() || cur.column("swap_place").is_none() {
            let delta = rotate_local(to.unwrap_or([0.0; 3]));
            let rests = cur
                .vec3s("rest_place")
                .map(|s| s.to_vec())
                .unwrap_or_else(|| vec![[0.0; 3]; n]);
            let places: Vec<[f32; 3]> = rests
                .iter()
                .map(|r| [r[0] + delta[0], r[1] + delta[1], r[2] + delta[2]])
                .collect();
            let rad = turn_deg.unwrap_or(0.0).to_radians();
            let rel_turn = [0.0, 0.0, (0.5 * rad).sin(), (0.5 * rad).cos()];
            let turns = cur
                .turns("rest_turn")
                .map(|ts| ts.iter().map(|&t| compose_quat(t, rel_turn)).collect())
                .unwrap_or_else(|| vec![rel_turn; n]);
            cur = cur
                .with("swap_place", rendom_core::Column::Vec3(places))
                .with("swap_turn", rendom_core::Column::Turn(turns));
        }
    }

    *table = cur;
    Ok(())
}

fn compose_quat(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

fn stagger_table_arrive(table: Table, spread: f64) -> Table {
    let n = table.rows();
    if n == 0 {
        return table;
    }
    let already_ordered = table.i32s("arrive").is_some_and(|a| a.is_sorted());
    let base = if already_ordered {
        table
    } else {
        let mut order: Vec<usize> = (0..n).collect();
        if let Some(places) = table.vec3s("rest_place") {
            let ids = table.u32s("id");
            order.sort_by(|&a, &b| {
                places[a][2]
                    .total_cmp(&places[b][2])
                    .then_with(|| {
                        let ia = ids.map_or(a as u32, |v| v[a]);
                        let ib = ids.map_or(b as u32, |v| v[b]);
                        ia.cmp(&ib)
                    })
            });
        }
        let mut reordered = Table::default();
        for (name, col) in &table.columns {
            let new_col = match col {
                rendom_core::Column::U32(v) => rendom_core::Column::U32(order.iter().map(|&i| v[i]).collect()),
                rendom_core::Column::I32(v) => rendom_core::Column::I32(order.iter().map(|&i| v[i]).collect()),
                rendom_core::Column::F32(v) => rendom_core::Column::F32(order.iter().map(|&i| v[i]).collect()),
                rendom_core::Column::Vec3(v) => rendom_core::Column::Vec3(order.iter().map(|&i| v[i]).collect()),
                rendom_core::Column::Vec4(v) => rendom_core::Column::Vec4(order.iter().map(|&i| v[i]).collect()),
                rendom_core::Column::Turn(v) => rendom_core::Column::Turn(order.iter().map(|&i| v[i]).collect()),
            };
            reordered = reordered.with(name.as_str(), new_col);
        }
        reordered
    };
    let arrive: Vec<i32> = (0..n)
        .map(|i| {
            if n > 1 && spread > 0.0 {
                -((spread * 48_000.0 * (n - 1 - i) as f64 / (n - 1) as f64).round() as i32)
            } else {
                0
            }
        })
        .collect();
    base.with("arrive", rendom_core::Column::I32(arrive))
}
