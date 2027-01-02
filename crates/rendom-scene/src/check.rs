//! Semantic and timeline validation for [`Scene`].

use crate::read::Lines;
use crate::scene::{Build, Group, Object, SCHEMA, Scene, Seen};
use rendom_core::math::{cross, dot, sub};
use rendom_core::{Camera, Error, Failure, FilmTime, Name, Tick};
use rendom_motion::Value;
use rendom_motion::evaluate::engine_operators;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

fn refused(code: &str, message: String, next: &str) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

pub(crate) fn not_yet(feature: &str) -> Error {
    refused(
        "scene.not_yet",
        format!("{feature} is defined but does not run in this build"),
        "remove this field until its engine support is available",
    )
}

fn unknown<'a>(what: &str, name: &Name, known: impl Iterator<Item = &'a Name>) -> Error {
    let known: Vec<&str> = known.map(Name::as_str).collect();
    Error::new(
        Failure::NotFound,
        "scene.unknown_name",
        format!("no {what} \"{name}\"; known: {}", known.join(", ")),
        "rendom scene show",
    )
}

/// What keeps a path from being the same file on every system: scenes travel between them.
pub fn path_fault(path: &str) -> Option<&'static str> {
    if path.contains('\\') {
        return Some("has a \\, which other systems do not take for a folder");
    }
    if path.starts_with('/') || path.contains(':') {
        return Some("is not relative");
    }
    let wrong = |part: &str| part.trim().is_empty() || part == "." || part == "..";
    path.split('/')
        .any(wrong)
        .then_some("has an empty part, a . or a ..")
}

/// How a file is really spelled, if that differs from `path`. Windows opens it all the same,
/// other systems do not. `None` also if there is no such file: whoever reads it will say so.
pub fn other_spelling(folder: &Path, path: &str) -> Option<String> {
    Folders::default().other_spelling(folder, path)
}

/// The names in the folders of a film, each listed once. It lives only as long as one scene is read, for a scene names
/// many files of the same folders, and such a folder may hold thousands.
#[derive(Default)]
pub(crate) struct Folders(RefCell<HashMap<PathBuf, Option<Vec<String>>>>);

impl Folders {
    /// As [`other_spelling`].
    pub fn other_spelling(&self, folder: &Path, path: &str) -> Option<String> {
        let mut listed = self.0.borrow_mut();
        let mut at = folder.to_path_buf();
        let mut real = Vec::new();
        for part in path.split('/') {
            let names = listed.entry(at.clone()).or_insert_with(|| {
                let entries = std::fs::read_dir(&at).ok()?;
                Some(entries.filter_map(|entry| entry.ok()?.file_name().into_string().ok()).collect())
            });
            let names = names.as_ref()?;
            let exact = names.iter().find(|name| *name == part);
            let near = || {
                let same = |name: &&String| name.to_lowercase() == part.to_lowercase();
                names.iter().find(same)
            };
            let name = exact.or_else(near)?;
            at.push(name);
            real.push(name.clone());
        }
        let real = real.join("/");
        (real != path).then_some(real)
    }
}

/// Every file a scene names itself, with its place in the text. Tables are read before.
fn files(scene: &Scene) -> Vec<(String, &str)> {
    let film = &scene.film;
    let mut files = Vec::new();
    for (key, file) in [
        ("distance", &film.distance),
        ("light", &film.light),
        ("air", &film.air),
    ] {
        files.extend(
            file.iter()
                .map(|file| (format!("/film/{key}"), file.as_str())),
        );
    }
    files.extend(
        film.picture_file()
            .map(|file| ("/film/picture".into(), file)),
    );
    for (i, operator) in film.operators.iter().enumerate() {
        files.push((format!("/film/operators/{i}/file"), &operator.file));
    }
    for (i, shape) in film.shapes.iter().enumerate() {
        let file = shape.file.iter();
        files.extend(file.map(|file| (format!("/film/shapes/{i}/file"), file.as_str())));
    }
    for (name, look) in &scene.looks {
        let file = look.surface.iter();
        files.extend(file.map(|file| (format!("/looks/{name}/surface"), file.as_str())));
        let picture = look.picture.iter();
        files.extend(picture.map(|p| (format!("/looks/{name}/picture"), p.source.as_str())));
    }
    for (i, object) in scene.objects.iter().enumerate() {
        if let Build::Volume {
            mould, map, grid, ..
        } = &object.build
        {
            for (field, layer) in [("mould", mould), ("map", map), ("grid", grid)] {
                if let Some(layer) = layer {
                    files.push((format!("/objects/{i}/build/{field}/file"), layer.file.as_str()));
                }
            }
        }
    }
    files
}

fn is_layer(file: &str) -> bool {
    let kind = file.rsplit('.').next().unwrap_or_default();
    ["exr", "rdl"].contains(&kind.to_lowercase().as_str())
}

/// What is wrong with the shape an object names, and at which key.
fn shape_faults(object: &Object, shapes: &[rendom_kit::Shape]) -> Vec<(&'static str, Error)> {
    let Build::Field {
        shape,
        set,
        seed,
        layers,
        extra,
        operators,
    } = &object.build
    else {
        return Vec::new();
    };
    let Some(name) = shape else {
        let bare = set.is_empty() && layers.is_empty() && seed.is_none() && extra.columns.is_empty() && operators.nodes.is_empty();
        let error = || {
            refused(
                "shape.none",
                format!("\"{}\" gives values or a motion to a field without a shape", object.name),
                "name its shape, \"shape\": \"rock\"; a part of the film's one field is moved in the film's own function",
            )
        };
        return if bare { Vec::new() } else { vec![("set", error())] };
    };
    match shapes.iter().find(|shape| shape.name == *name) {
        None => vec![("shape", unknown("shape", name, shapes.iter().map(|shape| &shape.name)))],
        Some(shape) => {
            let mut faults = Vec::new();
            if let Err(mut error) = shape.values_of(set) {
                error.message = format!("\"{}\": {}", object.name, error.message);
                faults.push(("set", error));
            }
            for name in shape.layers.iter().filter(|name| !layers.contains_key(name)) {
                let error = refused(
                    "shape.layer",
                    format!("\"{}\" gives no file for the layer \"{name}\" of its shape \"{}\"", object.name, shape.name),
                    &format!("write \"layers\": {{\"{name}\": {{\"file\": \"layers/{name}.exr\", \"digest\": \"<sha256>\"}}}}"),
                );
                faults.push(("layers", error));
            }
            for (name, layer) in layers {
                let known = shape.layers.contains(name);
                let what = match path_fault(&layer.file) {
                    _ if !known => format!("which the shape \"{}\" does not read", shape.name),
                    Some(fault) => format!("\"{}\", {fault}", layer.file),
                    None if !is_layer(&layer.file) => format!("\"{}\", which is neither .exr nor .rdl", layer.file),
                    None => continue,
                };
                let error = refused(
                    "shape.layer",
                    format!("\"{}\" has a layer \"{name}\", {what}", object.name),
                    "name the layers its shape declares, each with an .exr or .rdl file inside the film folder",
                );
                faults.push(("layers", error));
            }
            faults
        }
    }
}

/// Why this object cannot belong to a model.
fn no_model(scene: &Scene, model: &Name, object: &Object) -> Option<Error> {
    let says = |code: &str, what: &str, next: &str| {
        let message = format!("\"{}\" of the model \"{model}\" {what}", object.name);
        Some(refused(code, message, next))
    };
    let still = "remove its operators; a copy moves as a whole, by the operators of the copies";
    let look = scene.looks.get(&object.look);
    match &object.build {
        Build::Mesh { cloth, .. } if !cloth.is_empty() => {
            says("model.moves", "has cloth chains of its own", "put one object per animated character instead of copies")
        }
        Build::Mesh { .. } if scene.models[model].len() > 1 => says(
            "model.mesh",
            "is a mesh beside other things",
            "give the mesh a model of its own, and set copies of both",
        ),
        Build::Solid { operators, .. } | Build::Pieces { operators, .. } | Build::Mesh { operators, .. }
            if !operators.nodes.is_empty() =>
        {
            says("model.moves", "has a motion of its own", still)
        }
        Build::Mesh { ik, .. } if !ik.is_empty() => {
            says("model.moves", "has IK constraints of its own", "put one object per animated character instead of copies")
        }
        Build::Mesh { retarget: Some(_), .. } => {
            says("model.moves", "has a live retarget of its own", "put one object per animated character instead of copies")
        }
        Build::Solid { .. } | Build::Pieces { .. } | Build::Mesh { .. }
            if look.is_some_and(|look| look.kind.as_str() == "material.pane") =>
        {
            says(
                "model.pane",
                "is a pane, and each copy would be a lamp",
                "take the panes out of the model and write them as pieces beside the copies",
            )
        }
        Build::Solid { .. } | Build::Pieces { .. } | Build::Mesh { .. } if !object.seen.is_both() || !object.casts => {
            says(
                "model.seen",
                "has \"seen\" or \"casts\" of its own",
                "write them at the object that holds the copies; they count for whole copies",
            )
        }
        Build::Solid { .. } | Build::Pieces { .. } | Build::Mesh { .. } => None,
        Build::Copies { .. } => says(
            "model.copies",
            "holds copies itself",
            "write the pieces of the inner model into this one",
        ),
        Build::Points { .. } => says(
            "model.points",
            "is made of points",
            "write the points as an object beside the copies",
        ),
        Build::Letters { .. } => says(
            "model.build",
            "is made of letters",
            "write the words as an object beside the copies",
        ),
        Build::Plane | Build::Field { .. } | Build::Volume { .. } | Build::Water { .. } => says(
            "model.build",
            "is a plane, air volume or a part of the field",
            "build it as a solid or of pieces",
        ),
    }
}

pub(crate) fn check_located(
    scene: &Scene,
    located: Option<(&str, &Lines)>,
    table_sources: &BTreeMap<String, String>,
    folder: Option<&Path>,
) -> Vec<Error> {
    let locate = |err: Error, path: &str, fallback_path: &str| -> Error {
        if let Some((file, lines)) = located {
            let line = lines
                .get(path)
                .or_else(|| lines.get(fallback_path))
                .copied()
                .unwrap_or(1);
            err.at(file, line)
        } else {
            err
        }
    };

    let mut errors = Vec::new();
    if let Some(sound) = &scene.sound
        && let Err(err) = sound.validate()
    {
        errors.push(locate(err, "/sound", "/sound"));
    }
    for (index, room) in scene.rooms.iter().enumerate() {
        let path = format!("/rooms/{index}");
        match scene.object(room.inside.as_str()) {
            None => errors.push(locate(
                Error::new(
                    Failure::NotFound,
                    "sound.no_place",
                    format!("room {} references unknown object \"{}\"", room.name, room.inside),
                    "rendom scene show",
                ),
                &format!("{path}/inside"),
                &path,
            )),
            Some(object) if !matches!(object.build, Build::Solid { .. }) => errors.push(locate(
                refused(
                    "sound.room_open",
                    format!(
                        "room {} inside \"{}\" must be a solid box",
                        room.name, room.inside
                    ),
                    "add a hidden box the size of the room",
                ),
                &format!("{path}/inside"),
                &path,
            )),
            Some(_) => {}
        }
        if !room.decay.is_finite() || !(0.05..=20.0).contains(&room.decay) {
            errors.push(locate(
                refused(
                    "sound.bad_room",
                    format!("room {} decay {} must lie in 0.05..=20 s", room.name, room.decay),
                    "give decay in seconds between 0.05 and 20",
                ),
                &format!("{path}/decay"),
                &path,
            ));
        }
        if !room.wet.is_finite() || !(0.0..=1.0).contains(&room.wet) {
            errors.push(locate(
                refused(
                    "sound.bad_room",
                    format!("room {} wet {} must lie in 0..=1", room.name, room.wet),
                    "give wet between 0 and 1",
                ),
                &format!("{path}/wet"),
                &path,
            ));
        }
    }
    let authored_buses: BTreeMap<_, _> = scene.buses.iter().enumerate()
        .map(|(index, bus)| (bus.name.as_str(), (index, bus))).collect();
    let known_bus = |name| {
        ["music", "voice", "effects", "world"].contains(&name)
            || authored_buses.contains_key(name)
    };
    let unknown_bus = |cue: &str, bus: &str| Error::new(
        Failure::NotFound, "sound.unknown_bus",
        format!("{cue} uses unknown bus {bus}"), "rendom scene bus set NAME gain=0 --by NAME",
    );
    for (index, bus) in scene.buses.iter().enumerate() {
        let path = format!("/buses/{index}");
        for name in bus.into.iter().chain(bus.under.iter().map(|under| &under.bus)) {
            if !known_bus(name.as_str()) {
                errors.push(locate(unknown_bus(bus.name.as_str(), name.as_str()), &path, "/buses"));
            }
        }
        let mut next = bus.into.as_ref();
        let mut seen = BTreeSet::new();
        while let Some(name) = next.filter(|name| seen.insert(name.as_str())) {
            if name == &bus.name {
                errors.push(locate(refused(
                    "sound.bus_cycle", format!("bus {} routes back into itself", bus.name),
                    "remove one into route",
                ), &path, "/buses"));
                break;
            }
            // A cycle elsewhere is reported by the buses in that cycle.
            if let Some((prior, parent)) = authored_buses.get(name.as_str()) {
                if *prior < index {
                    break;
                }
                next = parent.into.as_ref();
            } else {
                break;
            }
        }
    }
    for (index, cue) in scene.sounds.iter().enumerate() {
        let path = format!("/sounds/{index}");
        if let Some(in_scene) = &cue.in_scene {
            if cue.at.is_none() {
                errors.push(locate(
                    refused(
                        "sound.no_place",
                        format!("cue {} sets in_scene without at", cue.name),
                        "give at=OBJECT or remove in_scene",
                    ),
                    &format!("{path}/in_scene"),
                    &path,
                ));
            }
            if in_scene
                .keys
                .iter()
                .any(|key| !key.value.is_finite() || !(0.0..=1.0).contains(&key.value))
            {
                errors.push(locate(
                    refused(
                        "sound.bad_in_scene",
                        format!("cue {} in_scene values must lie in 0..=1", cue.name),
                        "set every in_scene key value between 0 (film) and 1 (in the scene)",
                    ),
                    &format!("{path}/in_scene"),
                    &path,
                ));
            }
        }
        if let Some(at) = &cue.at {
            if scene.object(at.as_str()).is_none() {
                errors.push(locate(
                    Error::new(
                        Failure::NotFound,
                        "sound.no_place",
                        format!("cue {} references unknown object \"{at}\"", cue.name),
                        "rendom scene show",
                    ),
                    &format!("{path}/at"),
                    &path,
                ));
            }
        } else if cue.near.is_some() || cue.far.is_some() {
            errors.push(locate(
                refused(
                    "sound.no_place",
                    format!("cue {} sets near or far without at", cue.name),
                    "give at=OBJECT or remove near and far",
                ),
                &path,
                "/sounds",
            ));
        }
        if cue.near.is_some() || cue.far.is_some() {
            let near = cue.near.unwrap_or(1.0);
            let far = cue.far.unwrap_or(20.0);
            if !near.is_finite() || !far.is_finite() || near <= 0.0 || far <= near {
                errors.push(locate(
                    refused(
                        "sound.bad_range",
                        format!(
                            "cue {} has invalid listening range near={near}, far={far}",
                            cue.name
                        ),
                        "give 0 < near < far in metres",
                    ),
                    &path,
                    "/sounds",
                ));
            }
        }
        let bus = cue.routing().0;
        if !known_bus(bus) {
            errors.push(locate(unknown_bus(cue.name.as_str(), bus), &path, "/sounds"));
        }
        if cue.trim.is_some_and(|[first, last]| first < 0.0 || first >= last) {
            errors.push(locate(refused(
                "sound.bad_trim", format!("cue {} has an empty or reversed source trim", cue.name),
                "give trim=START,END in seconds with 0 <= START < END",
            ), &format!("{path}/trim"), &path));
        }
        for file in &cue.files {
            if let Some(fault) = path_fault(file) {
                errors.push(locate(refused(
                    "scene.path",
                    format!("sound path {file:?} {fault}"),
                    "write a WAV or FLAC path relative to the scene folder",
                ), &path, "/sounds"));
            }
        }
    }
    if let Some(rules) = scene.film.rules
        && !matches!(rules, 1 | 2)
    {
        errors.push(locate(
            refused(
                "scene.film_rules",
                format!("film.rules {rules} is unavailable"),
                "use 1 for the original shading or 2 for the ray-traced Fast mirrors",
            ),
            "/film/rules",
            "",
        ));
    }
    let mut scripts = BTreeSet::new();
    for (index, script) in scene.scripts.iter().enumerate() {
        let path = format!("/scripts/{index}");
        if let Some(fault) = path_fault(script.file()) {
            errors.push(locate(refused(
                "scene.path",
                format!("script path {:?} {fault}", script.file()),
                "write a script path relative to the scene folder",
            ), &path, ""));
        }
        if !scripts.insert(script.label()) {
            errors.push(locate(refused(
                "script.exists",
                format!("more than one script is named {:?}", script.label()),
                "give each script a distinct name",
            ), &path, ""));
        }
    }
    if let Some(wind) = &scene.wind {
        let settings = wind.settings();
        if let Err(fault) = settings.validate() {
            errors.push(locate(refused("wind.invalid", fault.into(), "rendom scene wind show"), "/wind", ""));
        }
        for (index, source) in settings.sources.iter().enumerate() {
            if let rendom_motion::wind::Source::Wake { object, .. } = source {
                for name in object.names() {
                    if !scene.objects.iter().any(|o| o.name.as_str() == name && crate::state::wake_solid(o)) {
                        errors.push(locate(refused("wind.wake", format!("wind wake needs a named solid: {name:?}"),
                            "name a solid scene object"), &format!("/wind/sources/{index}/of"), "/wind"));
                    }
                }
            }
            if let rendom_motion::wind::Source::Shelter { object } = source
                && !scene.object(object).is_some_and(crate::state::shelter_solid)
            {
                errors.push(locate(refused("wind.shelter", format!("wind shelter needs a stationary solid: {object:?}"),
                    "name the fixed wall or barrier"), &format!("/wind/sources/{index}/of"), "/wind"));
            }
        }
    }
    if let Some(ground) = &scene.film.fog_ground {
        if !ground.valid() {
            errors.push(locate(refused("fog.ground", "fog ground names must be distinct".into(),
                "name one to sixteen meshes"), "/film/fog_ground", "/film"));
        }
        for name in ground.names() {
            if !scene.object(name).is_some_and(|object| matches!(&object.build,
                Build::Mesh { ticks, .. } if ticks.is_empty()))
            {
                errors.push(locate(refused("fog.ground", format!("fog ground {name:?} needs a mesh"),
                    "name a rigid mesh of the supporting surface"), "/film/fog_ground", "/film"));
            }
        }
    }
    if scene.schema != SCHEMA {
        errors.push(locate(
            refused(
                "scene.schema",
                format!("schema \"{}\" is not \"{SCHEMA}\"", scene.schema),
                "write the schema this version reads",
            ),
            "/schema",
            "",
        ));
    }
    if scene.frame.contains(&0) {
        errors.push(locate(
            refused(
                "scene.frame",
                format!("{:?} is not a picture", scene.frame),
                "write width and height: [1080, 1920]",
            ),
            "/frame",
            "",
        ));
    }

    let folders = Folders::default();
    for (place, path) in files(scene) {
        let spelled = || folders.other_spelling(folder?, path);
        let (what, next) = match path_fault(path) {
            Some(fault) => (
                fault.to_owned(),
                "write it relative to the scene file, with /: shaders/field.slang".to_owned(),
            ),
            None => match spelled() {
                Some(real) => (
                    "is spelled in another way on the disk".to_owned(),
                    format!("write \"{real}\""),
                ),
                None => continue,
            },
        };
        let message = format!("the path \"{path}\" {what}");
        errors.push(locate(
            refused("scene.path", message, &next),
            &place,
            "/film",
        ));
    }

    // Those of the models stand behind; they take names and numbers from the same store.
    let objects = scene.objects.iter().enumerate();
    let mut all: Vec<(String, &Object)> = objects
        .map(|(i, object)| (format!("/objects/{i}"), object))
        .collect();
    for (name, objects) in &scene.models {
        let place = format!("/models/{name}");
        if objects.is_empty() {
            errors.push(locate(
                refused(
                    "model.empty",
                    format!("the model \"{name}\" holds nothing"),
                    "give it at least one object, or remove it",
                ),
                &place,
                "/models",
            ));
        }
        for (i, object) in objects.iter().enumerate() {
            let path = format!("{place}/{i}");
            if let Some(error) = no_model(scene, name, object) {
                errors.push(locate(error, &path, "/models"));
            }
            all.push((path, object));
        }
    }

    let mut names = BTreeSet::new();
    for (obj_path, object) in &all {
        if object.name.as_str().contains('.') {
            let suggested = object.name.as_str().replace('.', "_");
            errors.push(locate(
                refused(
                    "scene.dotted_name",
                    format!(
                        "object name \"{}\" must not contain a dot (dots are for strikes and kinds)",
                        object.name
                    ),
                    &format!("rename \"{}\" to \"{suggested}\"", object.name),
                ),
                &format!("{obj_path}/name"),
                obj_path,
            ));
        }
        // The engine makes such names when it unfolds parts and repeats; a text holds none.
        if located.is_some() && object.name.is_member() {
            errors.push(locate(
                refused(
                    "scene.stroke_name",
                    format!(
                        "object name \"{}\" must not contain a stroke (strokes are for members of parts and repeats)",
                        object.name
                    ),
                    &format!("write \"{}\"", object.name.as_str().replace('/', "_")),
                ),
                &format!("{obj_path}/name"),
                obj_path,
            ));
        }
        if !names.insert(&object.name) {
            errors.push(locate(
                refused(
                    "scene.duplicate_name",
                    format!("\"{}\" is used twice", object.name),
                    "give each object and group its own name",
                ),
                &format!("{obj_path}/name"),
                obj_path,
            ));
        }
    }
    for (j, group) in scene.groups.iter().enumerate() {
        if group.name.as_str().contains('.') {
            let suggested = group.name.as_str().replace('.', "_");
            errors.push(locate(
                refused(
                    "scene.dotted_name",
                    format!(
                        "group name \"{}\" must not contain a dot (dots are for strikes and kinds)",
                        group.name
                    ),
                    &format!("rename \"{}\" to \"{suggested}\"", group.name),
                ),
                &format!("/groups/{j}/name"),
                &format!("/groups/{j}"),
            ));
        }
        // The engine makes such names when it unfolds parts and repeats; a text holds none.
        if located.is_some() && group.name.is_member() {
            errors.push(locate(
                refused(
                    "scene.stroke_name",
                    format!(
                        "group name \"{}\" must not contain a stroke (strokes are for members of parts and repeats)",
                        group.name
                    ),
                    &format!("write \"{}\"", group.name.as_str().replace('/', "_")),
                ),
                &format!("/groups/{j}/name"),
                &format!("/groups/{j}"),
            ));
        }
        if !names.insert(&group.name) {
            errors.push(locate(
                refused(
                    "scene.duplicate_name",
                    format!("\"{}\" is used twice", group.name),
                    "give each object and group its own name",
                ),
                &format!("/groups/{j}/name"),
                &format!("/groups/{j}"),
            ));
        }
    }

    names.extend(scene.shots.iter().map(|shot| &shot.name));
    for (collection, members) in [
        ("acts", scene.acts.iter().map(|x| &x.name).collect::<Vec<_>>()),
        ("sounds", scene.sounds.iter().map(|x| &x.name).collect()),
        ("buses", scene.buses.iter().map(|x| &x.name).collect()),
        ("rooms", scene.rooms.iter().map(|x| &x.name).collect()),
    ] {
        for (index, name) in members.into_iter().enumerate() {
            let path = format!("/{collection}/{index}");
            if name.as_str().contains('.') || name.is_member() {
                errors.push(locate(refused(
                    "scene.invalid_name", format!("{collection} name {name:?} contains a dot or slash"),
                    "use a name without dots or slashes",
                ), &format!("{path}/name"), &path));
            } else if !names.insert(name) {
                errors.push(locate(refused(
                    "scene.duplicate_name", format!("{name:?} is already used by another named scene entry"),
                    "give the entry a unique name",
                ), &format!("{path}/name"), &path));
            }
        }
    }
    let static_writers = (!scene.acts.is_empty()).then(|| {
        let mut spans = crate::writers::existing_writers(scene, None).expect("no timed writers asked");
        if let Some((file, lines)) = located {
            for span in &mut spans {
                let path = if scene.tracks.contains_key(&span.writer) {
                    format!("/tracks/{}", span.writer)
                } else {
                    let index = scene.objects.iter().position(|object| object.name == span.who)
                        .expect("writer has a subject");
                    format!("/objects/{index}/keys")
                };
                span.place = Some(rendom_core::Place {
                    file: file.into(), line: lines.get(&path).copied().unwrap_or(1),
                });
            }
        }
        spans
    });
    for (index, act) in scene.acts.iter().enumerate() {
        let path = format!("/acts/{index}");
        use crate::{Deed, Goal};
        let goals: Vec<&Goal> = match &act.deed {
            Deed::Stand { at, face } => at.iter().chain(face).collect(),
            Deed::WalkTo { to, by, .. } => std::iter::once(to).chain(by).collect(),
            Deed::LookAt { at, .. } => vec![at],
            _ => Vec::new(),
        };
        for goal in goals {
            if let Goal::Thing(name) = goal && scene.object(name.as_str()).is_none() {
                errors.push(locate(unknown("act target", name, scene.objects.iter().map(|object| &object.name)), &path, &path));
            }
        }
        if let Some(knobs) = act.deed.walk_knobs()
            && let Err(error) = knobs.check()
        {
            errors.push(locate(error, &path, &path));
        }
        let problem = match scene.object(act.who.as_str()) {
            None => Some(unknown("act subject", &act.who, scene.objects.iter().map(|object| &object.name))),
            Some(object) if !crate::writers::admits_rows(object) => Some(refused(
                "perform.two_writers",
                format!("{} cannot lead {} while its build or operator graph supplies its pose", act.name, act.who),
                "use an object whose pose can be led by an act",
            )),
            Some(object) => {
                let mut possible: Vec<_> = static_writers.iter().flatten()
                    .filter(|writer| writer.who == act.who).cloned().collect();
                possible.extend(act.deed.layers(object).into_iter().map(|layer| {
                    crate::WriterSpan {
                        who: act.who.clone(), layer, ticks: Tick(0)..Tick(1),
                        writer: act.name.clone(), place: None,
                    }
                }));
                crate::check_writers(&possible).err()
            }
        };
        if let Some(error) = problem {
            errors.push(locate(error, &format!("{path}/who"), &path));
        }
    }

    let mut operators = engine_operators();
    operators.extend(scene.film.operators.iter().cloned());

    let mut shapes = rendom_kit::shapes();
    for (i, shape) in scene.film.shapes.iter().enumerate() {
        let path = format!("/film/shapes/{i}");
        let mut wrong = shape.check();
        if shape.file.is_none() {
            wrong.push(refused(
                "shape.file",
                format!("the shape \"{}\" of the film has no file", shape.name),
                "write \"file\": \"shapes/bell.slang\" with its function",
            ));
        }
        errors.extend(wrong.into_iter().map(|error| locate(error, &path, "/film")));
        shapes.push(shape.clone());
    }

    let mut ids = BTreeMap::new();
    for (obj_path, object) in &all {
        if let Some(other) = ids.insert(object.id(), &object.name)
            && *other != object.name
        {
            errors.push(locate(
                refused(
                    "scene.id_twice",
                    format!("\"{other}\" and \"{}\" get the same number", object.name),
                    "rename one of them",
                ),
                &format!("{obj_path}/name"),
                obj_path,
            ));
        }
        for look in object.looks().filter(|look| !scene.looks.contains_key(look)) {
            errors.push(locate(
                match *look == crate::scene::own_colours() {
                    // nobody wrote it: only a mesh may go without
                    true => refused(
                        "scene.invalid_value",
                        format!("missing field `look`: \"{}\" names no look", object.name),
                        "name one of \"looks\"; only a mesh has colours of its own",
                    ),
                    false => unknown("look", look, scene.looks.keys()),
                },
                &format!("{obj_path}/look"),
                obj_path,
            ));
        }
        let flat = matches!(object.build, Build::Letters { .. }) && object.size[1] == 0.0;
        let bad = |(i, s): (usize, &f32)| !s.is_finite() || *s <= 0.0 && !(flat && i == 1);
        if object.size.iter().enumerate().any(bad) {
            errors.push(locate(
                refused(
                    "scene.bad_size",
                    format!(
                        "object \"{}\" has non-positive or non-finite size {:?}",
                        object.name, object.size
                    ),
                    "give each object positive full width, depth and height in metres",
                ),
                &format!("{obj_path}/size"),
                obj_path,
            ));
        }
        if object.at.iter().any(|x| !x.is_finite())
            || !object.yaw.is_finite()
            || !object.pitch.is_finite()
            || !object.roll.is_finite()
        {
            errors.push(locate(
                refused(
                    "scene.invalid_value",
                    format!(
                        "object \"{}\" has a non-finite place or turn angle",
                        object.name
                    ),
                    "write finite numbers for at, yaw, pitch and roll",
                ),
                &format!("{obj_path}/at"),
                obj_path,
            ));
        }
        // One function answers for the whole field, and points are drawn without rays.
        let wrong = match object.build {
            Build::Field { shape: None, .. } => !object.seen.is_both(),
            Build::Points { .. } => object.seen == Seen::Mirror,
            _ => false,
        };
        if wrong {
            errors.push(locate(
                refused(
                    "scene.seen",
                    format!(
                        "\"{}\" is part of a distance field or made of points and cannot be hidden from some rays",
                        object.name
                    ),
                    "remove \"seen\", or build this object of pieces, as a solid or as a plane",
                ),
                &format!("{obj_path}/seen"),
                obj_path,
            ));
        }
        if object.is_film_field() && !object.casts {
            errors.push(locate(
                refused(
                    "scene.casts",
                    format!(
                        "\"{}\" is part of a distance field and cannot be hidden from light",
                        object.name
                    ),
                    "remove \"casts\", or build this object of pieces, as a solid or as a plane",
                ),
                &format!("{obj_path}/casts"),
                obj_path,
            ));
        }
        if object.is_film_field() && scene.film.distance.is_none() {
            errors.push(locate(
                refused(
                    "scene.no_field",
                    format!(
                        "\"{}\" is a field, but the film has no distance function",
                        object.name
                    ),
                    "name a shape, \"build\": {\"kind\": \"field\", \"shape\": \"rock\"}, or the file of the film's own field under \"film\": {\"distance\": \"field.slang\"}",
                ),
                &format!("{obj_path}/build"),
                obj_path,
            ));
        }
        let locate_table_err = |err: Error, path: &str| -> Error {
            if let Some(rel) = table_sources.get(obj_path) {
                err.at(rel, 1)
            } else {
                locate(err, path, obj_path)
            }
        };
        for (key, error) in shape_faults(object, &shapes) {
            errors.push(locate(
                error,
                &format!("{obj_path}/build/{key}"),
                obj_path,
            ));
        }
        if let Build::Letters { layer, bevel, .. } = &object.build {
            if let Some(fault) = path_fault(&layer.file) {
                errors.push(locate(
                    refused(
                        "table.invalid_path",
                        format!("the layer of \"{}\", \"{}\", {fault}", object.name, layer.file),
                        "write a relative path inside the film folder; rendom scene letters add does it for you",
                    ),
                    &format!("{obj_path}/build/layer"),
                    &obj_path,
                ));
            }
            if !bevel.is_finite() || *bevel < 0.0 {
                errors.push(locate(
                    refused(
                        "scene.invalid_value",
                        format!("the letters of \"{}\" have a bevel of {bevel} m", object.name),
                        "give 0 for sharp edges or a few thousandths of a metre",
                    ),
                    &format!("{obj_path}/build/bevel"),
                    &obj_path,
                ));
            }
        }
        if let Build::Mesh { ticks, .. } = &object.build
            && (ticks.len() == 1 || !ticks.is_sorted_by(|a, b| a < b))
        {
            errors.push(locate(
                refused(
                    "mesh.ticks",
                    format!("the ticks of the mesh of \"{}\" do not grow, or there is only one", object.name),
                    "write those of the file, as rendom scene mesh show prints them; a form that never changes has none",
                ),
                &format!("{obj_path}/build/ticks"),
                obj_path,
            ));
        }
        if let Build::Mesh { file, ik, retarget, cloth, cloth_setup, hang, ticks, .. } = &object.build {
            if let Err(fault) = crate::cloth::validate(cloth, cloth_setup.as_ref()) {
                errors.push(locate(refused("cloth.invalid", fault.into(), "rendom scene cloth show OBJ"),
                    &format!("{obj_path}/build/cloth"), &obj_path));
            }
            if let Some(setup) = cloth_setup {
                if let Some(free) = &setup.free
                    && (hang.is_some() || !ik.is_empty() || retarget.is_some() || !ticks.is_empty()
                        || free.pins.iter().any(|pin| !pin.valid(scene, &object.name)))
                {
                    errors.push(locate(refused("cloth.pins", "invalid free sheet or pin target".into(),
                        "use a rigid mesh, a point or edge per pin, and a solid anchor or two-ended line"),
                        &format!("{obj_path}/build/cloth_setup/free"), &obj_path));
                }
                let mut seen = BTreeSet::new();
                for (i, name) in setup.touch.iter().enumerate() {
                    if name == &object.name || !seen.insert(name)
                        || !scene.objects.iter().any(|target| {
                            &target.name == name
                                && (matches!(&target.build, Build::Solid { .. })
                                    || matches!(&target.build, Build::Mesh { ticks, .. } if ticks.is_empty()))
                        })
                    {
                        errors.push(locate(
                            refused("cloth.touch", format!("invalid cloth contact object {name}"),
                                "name a different solid box or rigid mesh once"),
                            &format!("{obj_path}/build/cloth_setup/touch/{i}"),
                            &obj_path,
                        ));
                    }
                }
            }
            if let Some(hang) = hang {
                let light_ok = hang.light.as_ref().is_none_or(|light| {
                    scene.looks.get(&light.look).is_some_and(|look| {
                        look.kind.as_str() == "light.small" && look.lights.is_none() && look.behind.is_none()
                    }) && scene.objects.iter().flat_map(Object::hanging_lights)
                        .filter(|other| other.look == light.look).count() == 1
                });
                if !ticks.is_empty() || !hang.valid(cloth) || !light_ok {
                    errors.push(locate(refused("hang.invalid",
                        "invalid hanging prop joints, material or light".into(),
                        "use distinct non-cloth joints on one skinned mesh and at most one uniquely attached light.small"),
                        &format!("{obj_path}/build/hang"), &obj_path));
                }
            }
            let kind = file.rsplit('.').next().unwrap_or_default().to_lowercase();
            let fault = path_fault(file).map(str::to_owned).or_else(|| {
                let known = ["glb", "gltf"].contains(&kind.as_str());
                (!known).then(|| "is neither .glb nor .gltf".to_owned())
            });
            if let Some(fault) = fault {
                errors.push(locate(
                    refused(
                        "mesh.file",
                        format!("the mesh of \"{}\", \"{file}\", {fault}", object.name),
                        "name a .glb or .gltf file inside the film folder; rendom scene mesh add does it for you",
                    ),
                    &format!("{obj_path}/build/file"),
                    obj_path,
                ));
            }
            let mut ik_names = BTreeSet::new();
            for (idx, item) in ik.iter().enumerate() {
                let ik_path = format!("{obj_path}/build/ik/{idx}");
                if item.name.as_str().contains('.') || item.name.is_member() {
                    errors.push(locate(
                        refused(
                            "ik.invalid_value",
                            format!(
                                "IK constraint \"{}\" on \"{}\" must not contain dots or slashes",
                                item.name, object.name
                            ),
                            "use a plain lowercase name like foot_l, hand_r, or head",
                        ),
                        &format!("{ik_path}/name"),
                        &ik_path,
                    ));
                }
                if !ik_names.insert(&item.name) {
                    errors.push(locate(
                        refused(
                            "ik.duplicate_name",
                            format!("object \"{}\" defines IK constraint \"{}\" twice", object.name, item.name),
                            "give each IK constraint on an object its own name",
                        ),
                        &format!("{ik_path}/name"),
                        &ik_path,
                    ));
                }
                if item.bone.trim().is_empty() {
                    errors.push(locate(
                        refused(
                            "ik.invalid_value",
                            format!("IK constraint \"{}\" on \"{}\" has an empty bone name", item.name, object.name),
                            "set bone to a joint name in the .glb skeleton (see `rendom scene ik show`)",
                        ),
                        &format!("{ik_path}/bone"),
                        &ik_path,
                    ));
                }
                if item.root.as_deref().is_some_and(|r| r.trim().is_empty()) {
                    errors.push(locate(
                        refused(
                            "ik.invalid_value",
                            format!("IK constraint \"{}\" on \"{}\" has an empty root bone name", item.name, object.name),
                            "set root to an ancestor joint name or omit root",
                        ),
                        &format!("{ik_path}/root"),
                        &ik_path,
                    ));
                }
                if !item.target.iter().all(|v| v.is_finite()) {
                    errors.push(locate(
                        refused(
                            "ik.invalid_value",
                            format!("IK constraint \"{}\" on \"{}\" has a non-finite target", item.name, object.name),
                            "write three finite numbers for target [x, y, z]",
                        ),
                        &format!("{ik_path}/target"),
                        &ik_path,
                    ));
                }
                if item.pole.is_some_and(|p| !p.iter().all(|v| v.is_finite())) {
                    errors.push(locate(
                        refused(
                            "ik.invalid_value",
                            format!("IK constraint \"{}\" on \"{}\" has a non-finite pole", item.name, object.name),
                            "write three finite numbers for pole [x, y, z] or omit pole",
                        ),
                        &format!("{ik_path}/pole"),
                        &ik_path,
                    ));
                }
                if !item.weight.is_finite() || !(0.0..=1.0).contains(&item.weight) {
                    errors.push(locate(
                        refused(
                            "ik.invalid_value",
                            format!(
                                "IK constraint \"{}\" on \"{}\" has weight {} outside 0..=1",
                                item.name, object.name, item.weight
                            ),
                            "set weight between 0.0 and 1.0",
                        ),
                        &format!("{ik_path}/weight"),
                        &ik_path,
                    ));
                }
                if let Some(max_angle) = item.max_angle
                    && (!max_angle.is_finite() || !(0.0..=180.0).contains(&max_angle))
                {
                    errors.push(locate(
                        refused(
                            "ik.invalid_value",
                            format!(
                                "IK constraint \"{}\" on \"{}\" has max_angle {max_angle} outside 0..=180",
                                item.name, object.name
                            ),
                            "set max_angle in degrees between 0 and 180",
                        ),
                        &format!("{ik_path}/max_angle"),
                        &ik_path,
                    ));
                }
                if let Some(axis) = item.aim_axis {
                    let len2 = dot(axis, axis);
                    if !axis.iter().all(|v| v.is_finite()) || len2 <= 1e-12 {
                        errors.push(locate(
                            refused(
                                "ik.invalid_value",
                                format!("IK constraint \"{}\" on \"{}\" has an invalid aim_axis", item.name, object.name),
                                "set aim_axis to a non-zero finite direction such as [0, -1, 0]",
                            ),
                            &format!("{ik_path}/aim_axis"),
                            &ik_path,
                        ));
                    }
                }
            }
            if let Some(rt) = retarget {
                let rt_path = format!("{obj_path}/build/retarget");
                let from_ext = rt.from.rsplit('.').next().unwrap_or_default().to_lowercase();
                let from_fault = path_fault(&rt.from).map(str::to_owned).or_else(|| {
                    (!["glb", "gltf"].contains(&from_ext.as_str()))
                        .then(|| "is neither .glb nor .gltf".to_owned())
                });
                if let Some(fault) = from_fault {
                    errors.push(locate(
                        refused(
                            "retarget.invalid",
                            format!("retarget.from on \"{}\", \"{}\", {fault}", object.name, rt.from),
                            "set retarget.from to a .glb or .gltf file inside the film folder",
                        ),
                        &format!("{rt_path}/from"),
                        &rt_path,
                    ));
                }
                if rt.clip.trim().is_empty() {
                    errors.push(locate(
                        refused(
                            "retarget.invalid",
                            format!("retarget.clip on \"{}\" is empty", object.name),
                            "set retarget.clip to a clip name in the source .glb",
                        ),
                        &format!("{rt_path}/clip"),
                        &rt_path,
                    ));
                }
                if let Some(map_file) = &rt.map {
                    let map_ext = map_file.rsplit('.').next().unwrap_or_default().to_lowercase();
                    let map_fault = path_fault(map_file).map(str::to_owned).or_else(|| {
                        (map_ext != "json").then(|| "is not a .json map file".to_owned())
                    });
                    if let Some(fault) = map_fault {
                        errors.push(locate(
                            refused(
                                "retarget.invalid",
                                format!("retarget.map on \"{}\", \"{map_file}\", {fault}", object.name),
                                "set retarget.map to a .json file from `rendom retarget map`, or omit it to auto-map",
                            ),
                            &format!("{rt_path}/map"),
                            &rt_path,
                        ));
                    }
                }
            }
        }
        let kinds = object.looks().filter_map(|look| scene.looks.get(look));
        let kinds: Vec<&str> = kinds.map(|look| look.kind.as_str()).collect();
        let mesh = matches!(object.build, Build::Mesh { .. });
        if !mesh && kinds.contains(&crate::scene::OWN_COLOURS) {
            errors.push(locate(
                refused(
                    "look.no_mesh",
                    format!("\"{}\" is no mesh, and \"{}\" shows the colours of a file", object.name, object.look),
                    "give it another look, such as one of the kind material.plain",
                ),
                &format!("{obj_path}/look"),
                obj_path,
            ));
        }
        if mesh && kinds[1..].contains(&"material.screen") {
            errors.push(locate(
                refused(
                    "mesh.part",
                    format!("a part of the mesh \"{}\" is a screen", object.name),
                    "make the screen a thing of its own before the mesh",
                ),
                &format!("{obj_path}/build/parts"),
                obj_path,
            ));
        }
        if mesh && kinds.contains(&"material.pane") {
            errors.push(locate(
                refused(
                    "mesh.glass",
                    format!("\"{}\" is a mesh, and a mesh cannot be a pane yet", object.name),
                    "give it another look, and put a solid with the pane where the glass is",
                ),
                &format!("{obj_path}/look"),
                obj_path,
            ));
        }
        // Tables are looked at as they are written: `at` and `yaw` change nothing that is judged,
        // and a copy of a large one would cost its memory again.
        let solid;
        let (table, graph, wrong) = match &object.build {
            Build::Solid { operators, .. }
            | Build::Letters { operators, .. }
            | Build::Mesh { operators, .. }
            | Build::Field {
                shape: Some(_),
                operators,
                ..
            } => {
                solid = object.pieces().expect("a solid object has one piece").0;
                (&solid, operators, solid.check_pieces())
            }
            Build::Pieces {
                table,
                operators,
                shapes,
            } => {
                let list = format!("{obj_path}/build/shapes");
                for (n, shape) in shapes.iter().enumerate() {
                    if let Err(mut error) = shape.body() {
                        let name = match shape.name.as_str() {
                            "" => format!("shape {}", n + 1),
                            name => format!("shape \"{name}\""),
                        };
                        error.message = format!("{name} of \"{}\": {}", object.name, error.message);
                        errors.push(locate(error, &format!("{list}/{n}"), obj_path));
                    }
                }
                for (n, shape) in shapes.iter().enumerate() {
                    let Some(whole) = shape.of else { continue };
                    let there = whole.shape == 0
                        || shapes
                            .get(whole.shape as usize - 1)
                            .is_some_and(|whole| whole.of.is_none());
                    if !there {
                        let error = refused(
                            "shape.whole",
                            format!(
                                "shape {} of \"{}\" is a part of shape {}, which is not there or is a part itself",
                                n + 1,
                                object.name,
                                whole.shape
                            ),
                            "name the whole stone in \"shapes\", counted from 1, or 0 for a box",
                        );
                        errors.push(locate(error, &format!("{list}/{n}"), &obj_path));
                    }
                }
                let of = table.u32s("shape").unwrap_or_default();
                if let Some(row) = of.iter().position(|n| *n as usize > shapes.len()) {
                    let error = refused(
                        "shape.unknown",
                        format!(
                            "row {row} of the table of \"{}\" names shape {}, the list \"shapes\" has {}",
                            object.name,
                            of[row],
                            shapes.len()
                        ),
                        "add the shape to \"shapes\" of the build, or write 0 for a box; shapes count from 1",
                    );
                    errors.push(locate(error, &list, obj_path));
                }
                (table, operators, table.check_pieces())
            }
            Build::Copies {
                of,
                table,
                operators,
                sizes: _,
                hang,
                cloth_setup,
            } => {
                for name in of.iter().filter(|name| !scene.models.contains_key(name)) {
                    errors.push(locate(
                        unknown("model", name, scene.models.keys()),
                        &format!("{obj_path}/build/of"),
                        obj_path,
                    ));
                }
                if let Some(hang) = hang {
                    let light_ok = object.hanging_lights().all(|light| {
                        scene.looks.get(&light.look).is_some_and(|look| {
                            look.kind.as_str() == "light.small" && look.lights.is_none() && look.behind.is_none()
                        }) && scene.objects.iter().flat_map(Object::hanging_lights)
                            .filter(|other| other.look == light.look).count() == 1
                    });
                    let setup_ok = crate::cloth::validate(&[], cloth_setup.as_ref()).is_ok()
                        && cloth_setup.as_ref().is_none_or(|setup| {
                            let mut seen = BTreeSet::new();
                            setup.capsules.is_none() && setup.free.is_none() && setup.touch.iter().all(|name| {
                                seen.insert(name) && scene.object(name.as_str()).is_some_and(|target| {
                                    matches!(&target.build, Build::Solid { .. })
                                        || matches!(&target.build, Build::Mesh { ticks, .. } if ticks.is_empty())
                                })
                            })
                        });
                    if !hang.valid(scene, &object.name, of) || !light_ok || !setup_ok
                        || table.rows() != 0 || !operators.nodes.is_empty()
                    {
                        errors.push(locate(refused("rope.invalid",
                            "invalid hanging line, body, light or contact".into(),
                            "use 1–24 links, one centred mesh link model, solid anchors and supports, unique light.small looks, and an empty table and operators"),
                            &format!("{obj_path}/build/hang"), obj_path));
                    }
                    continue;
                }
                (table, operators, table.check_copies(of.len()))
            }
            Build::Points { table, operators } => (table, operators, table.check_points()),
            Build::Volume {
                shape,
                path,
                radius,
                outline,
                mould,
                map,
                grid,
                ..
            } => {
                let valid_shapes = ["box", "sphere", "slab", "path", "ribbon", "mould", "grid"];
                if !valid_shapes.contains(&shape.as_str()) {
                    errors.push(locate(
                        refused(
                            "volume.shape",
                            format!("volume \"{}\" has unknown shape \"{shape}\"", object.name),
                            "use one of: box, sphere, slab, path, mould, grid",
                        ),
                        &format!("{obj_path}/build/shape"),
                        obj_path,
                    ));
                }
                if shape == "path" && path.len() < 2 {
                    errors.push(locate(
                        refused(
                            "volume.path",
                            format!("volume \"{}\" has shape \"path\" with fewer than 2 points", object.name),
                            "give at least two [x, y, z] points in build.path",
                        ),
                        &format!("{obj_path}/build/path"),
                        obj_path,
                    ));
                }
                if !radius.is_finite() || *radius < 0.0 {
                    errors.push(locate(
                        refused(
                            "volume.radius",
                            format!("volume \"{}\" has invalid radius {radius}", object.name),
                            "give a non-negative finite radius in metres",
                        ),
                        &format!("{obj_path}/build/radius"),
                        obj_path,
                    ));
                }
                if path.iter().any(|p| !p.iter().all(|v| v.is_finite())) {
                    errors.push(locate(
                        refused(
                            "volume.path",
                            format!("volume \"{}\" has non-finite coordinates in build.path", object.name),
                            "write finite [x, y, z] points in metres",
                        ),
                        &format!("{obj_path}/build/path"),
                        obj_path,
                    ));
                }
                if outline.iter().any(|p| !p.iter().all(|v| v.is_finite()))
                    || (!outline.is_empty() && outline.len() < 3)
                {
                    errors.push(locate(
                        refused(
                            "volume.outline",
                            format!("volume \"{}\" has an invalid 2D outline", object.name),
                            "give at least 3 finite [x, y] vertices in build.outline",
                        ),
                        &format!("{obj_path}/build/outline"),
                        obj_path,
                    ));
                }
                let _ = (mould, map, grid);
                continue;
            }
            Build::Water { .. } => {
                if scene.film.rules != Some(2) {
                    errors.push(locate(
                        refused(
                            "water.rules",
                            format!("water object {} requires drawing rules 2", object.name),
                            "set film.rules to 2",
                        ),
                        &format!("{obj_path}/build/kind"),
                        obj_path,
                    ));
                }
                continue;
            }
            Build::Plane | Build::Field { shape: None, .. } => continue,
        };
        let table_path = format!("{obj_path}/build/table");
        let ops_path = format!("{obj_path}/build/operators");
        for err in wrong {
            errors.push(locate_table_err(err, &table_path));
        }
        for err in graph.check(&operators, table) {
            if err.code == "operator.missing_attribute" && table_sources.contains_key(obj_path) {
                errors.push(locate_table_err(err, &table_path));
            } else {
                errors.push(locate(err, &ops_path, obj_path));
            }
        }
    }

    let group_map: BTreeMap<&Name, &Group> = scene.groups.iter().map(|g| (&g.name, g)).collect();
    for (j, group) in scene.groups.iter().enumerate() {
        let grp_path = format!("/groups/{j}");
        if let Some(scale) = group.scale
            && (!scale.is_finite() || scale <= 0.0)
        {
            errors.push(locate(
                refused(
                    "scene.bad_scale",
                    format!("group \"{}\" has invalid scale {scale}", group.name),
                    "set scale to a positive number or omit it",
                ),
                &format!("{grp_path}/scale"),
                &grp_path,
            ));
        }
        for member in &group.members {
            if !names.contains(member) {
                errors.push(locate(
                    unknown("object or group", member, names.iter().copied()),
                    &format!("{grp_path}/members"),
                    &grp_path,
                ));
            }
        }
        if group_has_cycle(&group.name, &group_map) {
            errors.push(locate(
                refused(
                    "scene.group_cycle",
                    format!(
                        "group \"{}\" refers to itself through its members",
                        group.name
                    ),
                    "remove the cyclic group reference",
                ),
                &format!("{grp_path}/members"),
                &grp_path,
            ));
        }
    }

    // A value of a shape stays in its range all the way, for no way between two keys leaves them.
    for (_, object) in &all {
        let Build::Field {
            shape: Some(shape), ..
        } = &object.build
        else {
            continue;
        };
        let shape = shapes.iter().find(|known| known.name == *shape);
        for knob in shape.iter().flat_map(|shape| &shape.values) {
            let name = format!("{}.{}", object.name, knob.name);
            let track = scene.tracks.iter().find(|(track, _)| track.as_str() == name);
            for (k, key) in track.iter().flat_map(|(_, track)| track.keys.iter().enumerate()) {
                if let Err(mut error) = knob.setting(Some(rendom_core::Setting::Number(key.value))) {
                    error.message = format!("track \"{name}\", key {k}: {}", error.message);
                    let path = format!("/tracks/{name}");
                    errors.push(locate(error, &format!("{path}/{k}"), &path));
                }
            }
        }
    }

    for (name, track) in &scene.tracks {
        if track.keys.is_empty() {
            errors.push(locate(
                refused(
                    "scene.no_keys",
                    format!("track \"{name}\" has no keys"),
                    "give it at least one key with at and value",
                ),
                &format!("/tracks/{name}"),
                "/tracks",
            ));
        }
        for (k, key) in track.keys.iter().enumerate() {
            if !key.value.is_finite() {
                errors.push(locate(
                    refused(
                        "scene.invalid_value",
                        format!("track \"{name}\" key {k} has non-finite value"),
                        "write a finite number for value",
                    ),
                    &format!("/tracks/{name}/{k}"),
                    &format!("/tracks/{name}"),
                ));
            }
        }
    }

    let mut link_names = BTreeSet::new();
    for (idx, link) in scene.links.iter().enumerate() {
        let lp = format!("/links/{idx}");
        if link.name.as_str().contains('.') || link.name.is_member() {
            errors.push(locate(
                refused(
                    "ik.invalid_value",
                    format!("rig link \"{}\" must not contain dots or slashes", link.name),
                    "use a plain lowercase name like hold_hands",
                ),
                &format!("{lp}/name"),
                &lp,
            ));
        }
        if !link_names.insert(&link.name) {
            errors.push(locate(
                refused(
                    "ik.invalid_value",
                    format!("rig link \"{}\" is defined twice", link.name),
                    "give each rig link a unique name",
                ),
                &format!("{lp}/name"),
                &lp,
            ));
        }
        if link.a == link.b {
            errors.push(locate(
                refused(
                    "ik.invalid_value",
                    format!("rig link \"{}\" connects \"{}\" to itself", link.name, link.a),
                    "link two different skinned mesh objects",
                ),
                &format!("{lp}/b"),
                &lp,
            ));
        }
        for (slot, obj_name, bone_name) in [
            ("a", &link.a, &link.bone_a),
            ("b", &link.b, &link.bone_b),
        ] {
            if !scene
                .object(obj_name.as_str())
                .is_some_and(|o| matches!(o.build, Build::Mesh { .. }))
            {
                errors.push(locate(
                    refused(
                        "ik.unknown_object",
                        format!(
                            "rig link \"{}\" references \"{obj_name}\", which is not a mesh object",
                            link.name
                        ),
                        "name an existing rigged mesh object in the scene",
                    ),
                    &format!("{lp}/{slot}"),
                    &lp,
                ));
            }
            if bone_name.trim().is_empty() {
                errors.push(locate(
                    refused(
                        "ik.invalid_value",
                        format!("rig link \"{}\" has an empty bone name for {slot}", link.name),
                        "give a bone name such as hand_L or hand_R",
                    ),
                    &format!("{lp}/bone_{slot}"),
                    &lp,
                ));
            }
        }
        if !link.fade.is_finite() || link.fade < 0.0 {
            errors.push(locate(
                refused(
                    "ik.invalid_value",
                    format!("rig link \"{}\" has negative or non-finite fade {}", link.name, link.fade),
                    "set fade >= 0 seconds",
                ),
                &format!("{lp}/fade"),
                &lp,
            ));
        }
        for (field, val) in [("bias", link.bias), ("pull", link.pull), ("weight", link.weight)] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                errors.push(locate(
                    refused(
                        "ik.invalid_value",
                        format!("rig link \"{}\" has {field} {val} outside 0..=1", link.name),
                        &format!("set {field} between 0 and 1"),
                    ),
                    &format!("{lp}/{field}"),
                    &lp,
                ));
            }
        }
    }

    if scene.shots.is_empty() {
        errors.push(locate(
            refused(
                "scene.no_shots",
                "scene has no shots".into(),
                "add at least one shot with name, from, to and camera",
            ),
            "/shots",
            "",
        ));
    }
    let mut shot_names = BTreeSet::new();
    for (s, shot) in scene.shots.iter().enumerate() {
        let shot_path = format!("/shots/{s}");
        if !shot_names.insert(&shot.name) {
            errors.push(locate(
                refused(
                    "scene.duplicate_shot",
                    format!("shot \"{}\" is defined twice", shot.name),
                    "give each shot its own name",
                ),
                &format!("{shot_path}/name"),
                &shot_path,
            ));
        }
        if !shot.shutter.is_finite() || !(0.0..=1.0).contains(&shot.shutter) {
            errors.push(locate(
                refused(
                    "scene.bad_shutter",
                    format!(
                        "shot \"{}\" has shutter {} outside 0..=1",
                        shot.name, shot.shutter
                    ),
                    "set shutter between 0 and 1",
                ),
                &format!("{shot_path}/shutter"),
                &shot_path,
            ));
        }
        if shot.camera.is_empty() {
            errors.push(locate(
                refused(
                    "scene.no_camera",
                    format!("shot \"{}\" has no camera", shot.name),
                    "give it at least one key with at, pos, target and vfov",
                ),
                &format!("{shot_path}/camera"),
                &shot_path,
            ));
        }
        for (k, key) in shot.camera.iter().enumerate() {
            if let Some(msg) = check_camera(&key.camera) {
                errors.push(locate(
                    refused(
                        "scene.bad_camera",
                        format!("shot \"{}\" camera key {k}: {msg}", shot.name),
                        "give finite pos != target (not straight up/down), vfov in (0, 180), focus > 0, aperture >= 0",
                    ),
                    &format!("{shot_path}/camera/{k}"),
                    &format!("{shot_path}/camera"),
                ));
            }
        }
    }
    errors
}

pub(crate) fn check_time(scene: &Scene, time: &FilmTime, scripts_pending: bool) -> Vec<Error> {
    let resolve = |at: &rendom_core::When| match at.resolve(&time.strikes) {
        Ok(tick) => Ok(Some(tick)),
        Err(error) if scripts_pending && crate::waits_for_script(at, &error) => Ok(None),
        Err(error) => Err(error),
    };
    let mut errors = Vec::new();
    for object in &scene.objects {
        if let Build::Mesh { cloth_setup: Some(setup), .. } = &object.build
            && let Some(free) = &setup.free
        {
            errors.extend(free.pins.iter().filter_map(|pin| pin.release.as_ref())
                .filter_map(|release| resolve(release).err()));
        }
    }
    let mut shot_spans: Vec<(Tick, Tick, &str)> = Vec::new();
    for shot in &scene.shots {
        let from = resolve(&shot.from);
        let to = resolve(&shot.to);
        if let Err(err) = &from {
            errors.push(err.clone());
        }
        if let Err(err) = &to {
            errors.push(err.clone());
        }
        if let (Ok(Some(from)), Ok(Some(to))) = (from, to) {
            if from >= to {
                errors.push(refused(
                    "scene.shot_order",
                    format!(
                        "shot \"{}\" starts at tick {} which is not before its end {}",
                        shot.name, from.0, to.0
                    ),
                    "make shot.from strictly earlier than shot.to",
                ));
            } else {
                shot_spans.push((from, to, shot.name.as_str()));
            }
        }
        let mut prev_tick: Option<Tick> = None;
        for key in &shot.camera {
            match resolve(&key.at) {
                Err(err) => errors.push(err),
                Ok(None) => {}
                Ok(Some(tick)) => {
                    if let Some(prev) = prev_tick
                        && tick <= prev
                    {
                        errors.push(key_order(&camera_of(&shot.name), tick, prev));
                    }
                    prev_tick = Some(tick);
                }
            }
        }
    }
    for pair in shot_spans.windows(2) {
        let (prev_from, prev_to, prev_name) = pair[0];
        let (cur_from, _, cur_name) = pair[1];
        if cur_from < prev_to {
            errors.push(refused(
                "scene.shot_overlap",
                format!(
                    "shot \"{cur_name}\" (from {}) overlaps or precedes \"{prev_name}\" ({}..{})",
                    cur_from.0, prev_from.0, prev_to.0
                ),
                "order shots without overlap",
            ));
        }
    }
    for (name, track) in &scene.tracks {
        let mut prev_tick: Option<Tick> = None;
        for key in &track.keys {
            match resolve(&key.at) {
                Err(err) => errors.push(err),
                Ok(None) => {}
                Ok(Some(tick)) => {
                    if let Some(prev) = prev_tick
                        && tick <= prev
                    {
                        errors.push(key_order(&track_of(name), tick, prev));
                    }
                    prev_tick = Some(tick);
                }
            }
        }
    }
    let pictures = scene.looks.values().flat_map(|look| &look.picture);
    let starts = pictures.filter_map(|picture| picture.start.as_ref());
    errors.extend(starts.filter_map(|start| resolve(start).err()));
    let mut operators = engine_operators();
    operators.extend(scene.film.operators.iter().cloned());
    for object in &scene.objects {
        let ops = match &object.build {
            Build::Solid { operators, .. }
            | Build::Letters { operators, .. }
            | Build::Mesh { operators, .. }
            | Build::Pieces { operators, .. }
            | Build::Copies { operators, .. }
            | Build::Points { operators, .. } => &operators.nodes,
            Build::Field { operators, .. } => &operators.nodes,
            Build::Plane | Build::Volume { .. } | Build::Water { .. } => continue,
        };
        for node in ops {
            let operator = operators.iter().find(|o| o.name == node.operator);
            for (name, value) in &node.set {
                // A text may also be a word of a knob: "axis": "x".
                if operator.is_some_and(|operator| operator.is_time(name))
                    && let Value::Time(when) = value
                    && let Err(err) = resolve(when)
                {
                    errors.push(err);
                }
            }
        }
    }
    errors
}

pub(crate) fn camera_of(shot: &Name) -> String {
    format!("the camera of shot \"{shot}\"")
}

pub(crate) fn track_of(name: &Name) -> String {
    format!("track \"{name}\"")
}

/// Two keys that do not follow each other in time. In the text they may be in order: a retake of
/// the voice can make two strikes change places.
pub(crate) fn key_order(of: &str, tick: Tick, before: Tick) -> Error {
    refused(
        "scene.key_order",
        format!(
            "the keys of {of} are not strictly increasing (tick {} after {})",
            tick.0, before.0
        ),
        "order the keys in strictly increasing time; if a retake moved their strikes, hang them on others",
    )
}

/// What is wrong with a camera, if anything.
pub(crate) fn check_camera(cam: &Camera) -> Option<&'static str> {
    if cam.pos.iter().any(|x| !x.is_finite()) || cam.target.iter().any(|x| !x.is_finite()) {
        return Some("pos or target is not finite");
    }
    let dir = sub(cam.target, cam.pos);
    let len2 = dot(dir, dir);
    if len2 <= 1e-12 {
        return Some("target equals pos");
    }
    let side = cross(dir, [0.0, 0.0, 1.0]);
    if dot(side, side) <= 1e-12 * len2 {
        return Some("camera looks straight up or down");
    }
    if !cam.vfov.is_finite() || cam.vfov <= 0.0 || cam.vfov >= 180.0 {
        return Some("vfov must lie strictly between 0 and 180 degrees");
    }
    if !cam.focus.is_finite() || cam.focus <= 0.0 {
        return Some("focus must be finite and above 0");
    }
    if !cam.aperture.is_finite() || cam.aperture < 0.0 {
        return Some("aperture must be finite and at least 0");
    }
    if cam.shift.iter().any(|x| !x.is_finite()) {
        return Some("shift must be finite");
    }
    None
}

fn group_has_cycle(start: &Name, groups: &BTreeMap<&Name, &Group>) -> bool {
    let mut stack = vec![start];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if let Some(group) = groups.get(cur) {
            for member in &group.members {
                if member == start {
                    return true;
                }
                if groups.contains_key(member) && seen.insert(member) {
                    stack.push(member);
                }
            }
        }
    }
    false
}
