//! `rendom table break`: a thing becomes an object of parts that fit together, with the blow that throws them.
//! `rendom table make NAME --builtin scatter with.on=THING`: small things that lie on another thing.
//!
//! Both write a finished table. It does not know when it is old: after the thing below has changed, say it again.

use super::{BREAK_USAGE, Words, expect_rev_of, parse_u32_list};
use crate::commands::scene::{checked, keys_and_values};
use crate::commands::words::{complete, of_store};
use crate::commands::{load_time, moment, shown, usage_error};
use crate::load::Laid;
use rendom_core::math::{add, rotate};
use rendom_core::{
    Column, Digest, Envelope, Error, Failure, Knob, Range, Setting, Shape, Table, random,
};
use rendom_motion::fracture::{self, Blow, Burst, Fracture, Way};
use rendom_motion::scatter::{self, Amount, Scatter};
use rendom_scene::{Build, Object, TABLE_BIN_SCHEMA, TABLE_EXT, TableFile, TableMaker};
use rendom_store::{MutateOptions, SceneOp, SceneStore};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};

type Answer = Result<(Value, Vec<String>), Error>;

fn refused(code: &str, message: String, next: impl Into<String>) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

/// Every knob with what was given for it, checked against its range. Unknown names are refused with the nearest.
fn settings(
    knobs: &[Knob],
    given: &Map<String, Value>,
    list: &str,
) -> Result<BTreeMap<String, Setting>, Error> {
    let mut errors = Vec::new();
    for name in given
        .keys()
        .filter(|name| !knobs.iter().any(|knob| knob.name == **name))
    {
        let known: Vec<&str> = knobs.iter().map(|knob| knob.name.as_ref()).collect();
        let near = rendom_layout::nearest_names(name, known, 4).join(", ");
        let next = format!("nearest: {near}; all of them: rendom guide list tables {list}");
        errors.push(refused(
            "knob.unknown",
            format!("there is no \"{name}\" to turn"),
            next,
        ));
    }
    let mut all = BTreeMap::new();
    for knob in knobs {
        let given = given
            .get(knob.name.as_ref())
            .map(|value| match (value, &knob.range) {
                (Value::String(word), _) => Setting::Word(word.clone().into()),
                (Value::Array(list), _) if list.len() == 3 => {
                    Setting::Three(std::array::from_fn(|i| {
                        list[i].as_f64().unwrap_or(f64::NAN) as f32
                    }))
                }
                (value, Range::Words(_)) => Setting::Word(value.to_string().into()),
                (value, _) => match value.as_f64() {
                    Some(number) => Setting::Number(number as f32),
                    None => Setting::Word(value.to_string().into()),
                },
            });
        match knob.setting(given) {
            Ok(setting) => _ = all.insert(knob.name.to_string(), setting),
            Err(error) => errors.push(error),
        }
    }
    Error::all(errors).map_or(Ok(all), Err)
}

/// The settings by their kind. The knobs above give every name its kind.
struct Turned(BTreeMap<String, Setting>);

impl Turned {
    fn number(&self, name: &str) -> f32 {
        match &self.0[name] {
            Setting::Number(x) => *x,
            other => unreachable!("{name} is {other}"),
        }
    }
    fn three(&self, name: &str) -> [f32; 3] {
        match &self.0[name] {
            Setting::Three(v) => *v,
            other => unreachable!("{name} is {other}"),
        }
    }
    fn is(&self, name: &str, word: &str) -> bool {
        matches!(&self.0[name], Setting::Word(own) if own == word)
    }
    fn json(&self) -> BTreeMap<String, Value> {
        self.0
            .iter()
            .map(|(name, value)| (name.clone(), plain(value)))
            .collect()
    }
}

/// The shapes as text with the fewest digits that mean the same 32 bits: by way of a `Value` each number would have 17.
fn short(shapes: &[Shape]) -> Result<Value, Error> {
    let text = serde_json::to_string(shapes);
    let value = text.and_then(|text| serde_json::from_str(&text));
    value.map_err(|error| Error::new(Failure::Engine, "scene.write", error.to_string(), "tell whoever looks after the engine"))
}

/// A setting as it was written: the shortest number that means the same 32 bits.
fn plain(setting: &Setting) -> Value {
    let number = |x: f32| {
        x.to_string()
            .parse::<f64>()
            .map_or(Value::Null, |x| json!(x))
    };
    match setting {
        Setting::Number(x) => number(*x),
        Setting::Three(v) => json!(v.map(number)),
        Setting::Word(word) => json!(word),
    }
}

pub(super) fn run_break(rest: &[String]) -> Envelope {
    Envelope {
        command: "table break".into(),
        result: exec_break(rest),
    }
}

pub(crate) fn exec_break(rest: &[String]) -> Answer {
    let with_value = ["--scene", "--by", "--expect-rev", "--at", "--ids"];
    let words = Words::read(rest, &with_value, &["--dry-run", "--json"], BREAK_USAGE)?;
    let done = break_it(rest, &words);
    done.map_err(|mut error| {
        let by = words.values.get("--by").map(String::as_str);
        error.next = complete(&error.next, words.scene.to_str(), None, by);
        error
    })
}

fn break_it(rest: &[String], words: &Words) -> Answer {
    let [name, pairs @ ..] = &words.names[..] else {
        return Err(usage_error("give the name of the object", BREAK_USAGE));
    };
    let mut given = keys_and_values(name, pairs)?;
    given.remove("name");
    let turned = Turned(settings(&fracture::knobs(), &given, "break")?);
    let mut store = SceneStore::open(&words.scene);
    if let Some(writer) = words.values.get("--by") {
        store = store.by(writer);
    }
    let expect_rev = expect_rev_of(words, BREAK_USAGE)?;
    let (rev, written) = store.load().map_err(of_store)?;
    let time = load_time(Some(&words.scene), None, BREAK_USAGE)
        .ok()
        .map(|loaded| loaded.time);
    let strikes = time
        .as_ref()
        .map(|time| time.strikes.clone())
        .unwrap_or_default();
    let laid = Laid::read(&words.scene, &strikes)?;
    let old = written["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|one| one["name"] == name.as_str());
    let object = laid.solved.scene.object(name);
    let (Some(old), Some(object)) = (old, object) else {
        let objects = written["objects"].as_array().into_iter().flatten();
        let known: Vec<&str> = objects.filter_map(|one| one["name"].as_str()).collect();
        let near = rendom_layout::nearest_names(name, known, 4).join(", ");
        let message = format!("no single object \"{name}\" to break; nearest: {near}");
        return Err(Error::new(
            Failure::NotFound,
            "scene.unknown_name",
            message,
            "rendom scene show",
        ));
    };
    let (table, shapes) = standing(object)?;
    let ids = match words.values.get("--ids") {
        None => None,
        Some(list) => Some(
            parse_u32_list(list, "--ids", BREAK_USAGE)?
                .into_iter()
                .collect::<BTreeSet<u32>>(),
        ),
    };
    if table.column("block").is_some() && ids.is_none() {
        let message = format!("\"{name}\" was broken before");
        let next = "take that back first: rendom scene undo; or break some of its parts further with --ids";
        return Err(refused("fracture.already", message, next));
    }
    let how = Fracture {
        way: if turned.is("into", "blocks") {
            Way::Blocks
        } else {
            Way::Bodies
        },
        grain: turned.number("grain"),
        blow: Some(Blow {
            from: turned.three("from"),
            reach: turned.number("reach"),
            grows: turned.number("grows"),
        }),
        keeps_whole: words.has("--at"),
        uneven: turned.number("uneven"),
        seed: turned.number("seed") as u32,
    };
    let which = |id: u32| ids.as_ref().is_none_or(|ids| ids.contains(&id));
    let broken = fracture::fracture(&table, &shapes, object.id(), &how, &which)?;
    let blow = Burst {
        from: turned.three("from"),
        speed: turned.number("speed"),
        along: turned.three("along"),
        reach: turned.number("reach"),
        runs: turned.number("runs"),
        tumble: turned.number("tumble"),
        seed: how.seed,
    };
    let numbers = broken.table.u32s("part").unwrap_or_default();
    let parts = numbers.iter().filter(|part| **part != 0).count();
    if parts == 0 {
        let message = format!("the blow at {:?} reaches nothing of \"{name}\"", blow.from);
        return Err(refused(
            "fracture.no_hit",
            message,
            "from counts from the middle of the thing; move it nearer, or give a larger reach",
        ));
    }
    let of = broken.table.u32s("block").unwrap_or_default();
    let struck: BTreeSet<u32> = of
        .iter()
        .zip(numbers)
        .filter(|(_, part)| **part != 0)
        .map(|(block, _)| *block)
        .collect();
    let stones = object.pieces().map_or(1, |(table, _)| table.rows());
    let sizes = broken.table.vec3s("full_size").unwrap_or_default();
    let of_parts = sizes.iter().zip(numbers).filter(|(_, part)| **part != 0);
    let largest = of_parts
        .flat_map(|(size, _)| size)
        .copied()
        .fold(0.0, f32::max);
    let struck = struck.len();
    let table = fracture::with_burst(broken.table, &blow)?;

    let mut operators = old
        .pointer("/build/operators")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if let Some(at) = words.values.get("--at") {
        let when = moment(at, time.as_ref())?;
        when.resolve(&strikes)?;
        let at = match when.strike {
            Some(_) => json!(when.to_string()),
            None => json!((when.plus.seconds() * 1e6).round() / 1e6),
        };
        // the parts land where the thing stands; one that hangs in the air drops to the ground
        let floor = match old.get("hangs") {
            Some(_) => 0.0,
            None => f64::from(object.at[2] - 0.5 * object.size[2]),
        };
        let floor = (floor * 1e4).round() / 1e4;
        for (name, operator, set) in [
            ("break", "shatter", json!({"at": at})),
            ("fall", "fall", json!({"at": at, "floor": floor})),
        ] {
            let mut node = json!({"name": name, "operator": operator, "set": set});
            if let Some(before) = operators.last().and_then(|node| node["name"].as_str()) {
                node["inputs"] = json!([before]);
            }
            operators.push(node);
        }
    }
    let made = Made::new(name, "rendom table break", turned.json(), table)?;
    let build = json!({"kind": "pieces", "table": made.table(), "shapes": short(&broken.shapes)?, "operators": operators});
    let dry_run = words.has("--dry-run");
    let mut data = json!({
        "dry_run": dry_run, "scene": shown(&words.scene), "object": name, "parts": parts, "stones": stones, "broken": struck, "shapes": broken.shapes.len(),
        "largest": (f64::from(largest) * 1e3).round() / 1e3, "knobs": turned.json(), "revision": rev,
    });
    if dry_run {
        return Ok((data, vec!["repeat without --dry-run".into()]));
    }
    let ops = [SceneOp::Set {
        path: format!("{name}.build"),
        value: build,
    }];
    let options = MutateOptions {
        dry_run,
        expect_rev: expect_rev.or(Some(rev)),
    };
    let op = format!("table break {}", rest.join(" "));
    data["revision"] = json!(made.write(words, || checked(
        &store,
        &words.scene,
        &strikes,
        &ops,
        &op,
        &options
    ))?);
    data["file"] = json!(made.path);
    let next = match words.values.get("--at") {
        Some(at) => format!("rendom frame --at {at}+0.2"),
        None => format!("rendom scene motion add {name} fall at=1.0"),
    };
    Ok((
        data,
        vec![
            next,
            format!(
                "rendom scene motion add {name} follow at={} shape=ball",
                words.values.get("--at").map_or("1.0", String::as_str)
            ),
        ],
    ))
}

/// The pieces of an object as they stand, in its own space.
fn standing(object: &Object) -> Result<(Table, Vec<Shape>), Error> {
    match &object.build {
        Build::Solid { extra, .. } => {
            let table = extra
                .clone()
                .with("id", Column::U32(vec![1]))
                .with("rest_place", Column::Vec3(vec![[0.0; 3]]))
                .with("full_size", Column::Vec3(vec![object.size]));
            Ok((table, Vec::new()))
        }
        Build::Pieces { table, shapes, .. } => Ok((table.clone(), shapes.clone())),
        _ => Err(refused(
            "scene.invalid_value",
            format!("\"{}\" is no solid thing that could break", object.name),
            "name a solid object or one of pieces",
        )),
    }
}

/// A finished table on its way to the folder `tables`.
struct Made {
    path: String,
    digest: String,
    file: TableFile,
}

impl Made {
    fn new(
        name: &str,
        script: &str,
        parameters: BTreeMap<String, Value>,
        columns: Table,
    ) -> Result<Self, Error> {
        let maker = TableMaker {
            script: script.into(),
            digest: Digest::of(
                serde_json::to_string(&parameters)
                    .unwrap_or_default()
                    .as_bytes(),
            ),
            parameters,
        };
        let file = TableFile {
            schema: TABLE_BIN_SCHEMA.into(),
            maker,
            columns,
        };
        let digest = Digest::of(&file.to_rtab_bytes()?).to_string();
        Ok(Self {
            path: format!("tables/{name}.{}.{TABLE_EXT}", &digest[..8]),
            digest,
            file,
        })
    }

    /// How a scene speaks of it.
    fn table(&self) -> Value {
        json!({"file": self.path, "digest": self.digest})
    }

    /// Writes the file, then the scene. If the scene is refused, the file is gone again.
    fn write(
        &self,
        words: &Words,
        scene: impl FnOnce() -> Result<u64, Error>,
    ) -> Result<u64, Error> {
        let on_disk = words.folder().join(&self.path);
        let was_there = on_disk.exists();
        if !was_there {
            self.file.write_rtab(&on_disk)?;
        }
        scene().inspect_err(|_| {
            if !was_there {
                std::fs::remove_file(&on_disk).ok();
            }
        })
    }
}

/// Small things on the surface of another thing: `table make NAME --builtin scatter with.on=THING`.
pub(super) fn lay(
    rest: &[String],
    words: &Words,
    name: &str,
    mut given: Map<String, Value>,
    mut knobs: Map<String, Value>,
    store: &SceneStore,
    expect_rev: Option<u64>,
) -> Answer {
    let on = match knobs.remove("on") {
        Some(Value::String(on)) => on,
        other => {
            return Err(usage_error(
                format!("with.on names a thing, not {}", other.unwrap_or_default()),
                super::MAKE_USAGE,
            ));
        }
    };
    let turned = Turned(settings(&scatter::knobs(), &knobs, "lie")?);
    let (rev, written) = store.load().map_err(of_store)?;
    let time = load_time(Some(&words.scene), None, super::MAKE_USAGE)
        .ok()
        .map(|loaded| loaded.time);
    let strikes = time
        .as_ref()
        .map(|time| time.strikes.clone())
        .unwrap_or_default();
    let laid = Laid::read(&words.scene, &strikes)?;
    let scene = &laid.solved.scene;
    let members = laid
        .solved
        .group_members
        .iter()
        .find(|(group, _)| group.as_str() == on);
    let below = |object: &Object| {
        let own = object.name.as_str();
        own == on
            || laid.owner(own) == on
            || members.is_some_and(|(_, all)| all.contains(&object.name))
    };
    let (mut skin, mut shapes_of, mut shapes, mut others) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut fields = Vec::new();
    for object in scene
        .objects
        .iter()
        .filter(|object| object.name.as_str() != name)
    {
        if below(object) && matches!(object.build, Build::Field) {
            fields.push(object);
        }
        // a plane is as good as its box
        let pieces = match (&object.build, object.pieces()) {
            (Build::Plane, _) => {
                let solid = Object {
                    build: Build::default(),
                    ..object.clone()
                };
                solid
                    .pieces()
                    .map(|(table, _)| table.pieces(object.id()))
                    .transpose()?
            }
            (_, Some((table, _))) => Some(table.pieces(object.id())?),
            _ => None,
        };
        let Some(pieces) = pieces else { continue };
        if below(object) {
            let (of, list) = object.shapes();
            let first = shapes.len() as u32;
            shapes_of.extend((0..pieces.len()).map(|row| {
                of.get(row)
                    .map_or(0, |n| if *n == 0 { 0 } else { n + first })
            }));
            shapes.extend(list.iter().cloned());
            skin.extend(pieces);
        } else if object.casts {
            others.extend(pieces);
        }
    }
    let how = Scatter {
        amount: Amount::Dense(turned.number("dense")),
        radius: 0.5 * turned.number("grain"),
        uneven: turned.number("uneven"),
        up: turned.number("up"),
        open: turned.number("open") >= 0.5,
        seed: turned.number("seed") as u32,
    };
    let points = match (skin.is_empty(), fields.first()) {
        (false, _) => scatter::on_pieces(&skin, (&shapes_of, &shapes), &others, &how)?,
        (true, Some(field)) => on_film_field(words, scene, field, &how)?,
        (true, None) => {
            let names = scene.objects.iter().map(|object| object.name.as_str());
            let known: Vec<&str> = names
                .chain(laid.solved.group_members.keys().map(|name| name.as_str()))
                .collect();
            let near = rendom_layout::nearest_names(&on, known, 4).join(", ");
            let message = format!("nothing solid is called \"{on}\"; nearest: {near}");
            return Err(Error::new(
                Failure::NotFound,
                "scene.unknown_name",
                message,
                "rendom scene show",
            ));
        }
    };
    let (size, middle, table) = laid_out(points, turned.number("sunk"));
    let count = table.rows();
    let mut knobs = turned.json();
    knobs.insert("on".into(), json!(on));
    let made = Made::new(
        name,
        "rendom table make --builtin scatter",
        knobs.clone(),
        table,
    )?;
    let round = |v: [f32; 3]| v.map(|x| (f64::from(x) * 1e4).round() / 1e4);
    given.insert(
        "build".into(),
        json!({"kind": "pieces", "table": made.table()}),
    );
    given.insert("at".into(), json!(middle));
    given.insert("size".into(), json!(round(size)));
    let there = written["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .any(|object| object["name"] == name);
    let ops: Vec<SceneOp> = if there {
        let keys = given.into_iter().filter(|(key, _)| key != "name");
        keys.map(|(key, value)| SceneOp::Set {
            path: format!("{name}.{key}"),
            value,
        })
        .collect()
    } else {
        for (key, value) in [
            ("class", json!("free")),
            ("size_reason", json!("small things strewn over another one")),
            ("hangs", json!(format!("each one lies on {on}"))),
        ] {
            given.entry(key).or_insert(value);
        }
        // whoever names more things to lie in still lies on this one
        let into = given.entry("into").or_insert(json!([]));
        if let Some(into) = into.as_array_mut().filter(|into| !into.contains(&json!(on))) {
            into.push(json!(on));
        }
        vec![SceneOp::Add {
            collection: "objects".into(),
            item: given.into(),
        }]
    };
    let dry_run = words.has("--dry-run");
    let mut data = json!({
        "dry_run": dry_run, "scene": shown(&words.scene), "object": name, "on": on, "count": count, "knobs": knobs, "revision": rev,
    });
    if dry_run {
        return Ok((data, vec!["repeat without --dry-run".into()]));
    }
    let options = MutateOptions {
        dry_run,
        expect_rev: expect_rev.or(Some(rev)),
    };
    let op = format!("table make {}", rest.join(" "));
    data["revision"] = json!(made.write(words, || checked(
        store,
        &words.scene,
        &strikes,
        &ops,
        &op,
        &options
    ))?);
    data["file"] = json!(made.path);
    Ok((
        data,
        vec![
            format!("rendom probe {name}"),
            format!("say it again after \"{on}\" has moved"),
        ],
    ))
}

/// The film's own field, asked on the card at the first moment of the film.
fn on_film_field(
    words: &Words,
    scene: &rendom_scene::Scene,
    field: &Object,
    how: &Scatter,
) -> Result<Table, Error> {
    // a value of the field may hang on a strike
    let time = load_time(Some(&words.scene), None, super::MAKE_USAGE)?.time;
    let film = rendom_render::Film { scene, time: &time, folder: words.folder() };
    let gpu = crate::commands::draw::open_gpu()?;
    let mut asked = rendom_render::field::Field::new(&gpu, film, rendom_core::Tick(0))?;
    // a surface may lie exactly on the box of its object
    let half = field.size.map(|x| 0.5 * x + 0.01);
    let turn = field.turn();
    let reach: [f32; 3] = std::array::from_fn(|axis| {
        let corners = (0..8).map(|n| {
            let corner = std::array::from_fn(|i| if n >> i & 1 == 1 { half[i] } else { -half[i] });
            rendom_core::math::rotate(turn, corner)[axis]
        });
        corners.fold(0.0, f32::max)
    });
    let [low, high] =
        [-1.0, 1.0].map(|side| std::array::from_fn(|i| field.at[i] + side * reach[i]));
    scatter::on_field(&mut asked, low, high, how)
}

/// Stones in the place of points: size, middle and table of their object. A stone is a little flat, and sits as deep as
/// `sunk` says.
fn laid_out(points: Table, sunk: f32) -> ([f32; 3], [f64; 3], Table) {
    let none = Vec::new();
    let places = points.vec3s("rest_place").unwrap_or(&none);
    let turns = points.turns("rest_turn").unwrap_or_default();
    let radii = points.f32s("rest_radius").unwrap_or_default();
    let seeds = points.u32s("seed").unwrap_or_default();
    let wide = |seed: u32, n: u32| 0.75 + 0.5 * random::unit(random::of_element(seed, n));
    let sizes: Vec<[f32; 3]> = radii
        .iter()
        .zip(seeds)
        .map(|(radius, seed)| {
            [
                2.0 * radius * wide(*seed, 21),
                2.0 * radius * wide(*seed, 22),
                1.4 * radius * wide(*seed, 23),
            ]
        })
        .collect();
    let middles: Vec<[f32; 3]> = places
        .iter()
        .zip(turns)
        .zip(&sizes)
        .map(|((place, turn), size)| add(*place, rotate(*turn, [0.0, 0.0, (0.5 - sunk) * size[2]])))
        .collect();
    let (mut low, mut high) = ([f32::MAX; 3], [f32::MIN; 3]);
    for (middle, size) in middles.iter().zip(&sizes) {
        let reach = 0.5 * size.iter().map(|x| x * x).sum::<f32>().sqrt();
        for i in 0..3 {
            low[i] = low[i].min(middle[i] - reach);
            high[i] = high[i].max(middle[i] + reach);
        }
    }
    let at: [f64; 3] =
        std::array::from_fn(|i| (f64::from(low[i] + high[i]) * 0.5 * 1e3).round() / 1e3);
    let own = |place: &[f32; 3]| std::array::from_fn(|i| (f64::from(place[i]) - at[i]) as f32);
    let table = Table::default()
        .with(
            "id",
            Column::U32(points.u32s("id").unwrap_or_default().to_vec()),
        )
        .with("seed", Column::U32(seeds.to_vec()))
        .with(
            "rest_place",
            Column::Vec3(middles.iter().map(own).collect()),
        )
        .with("rest_turn", Column::Turn(turns.to_vec()))
        .with("full_size", Column::Vec3(sizes));
    (std::array::from_fn(|i| high[i] - low[i]), at, table)
}
