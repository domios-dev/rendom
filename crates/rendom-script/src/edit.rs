use crate::Source;
use crate::space::{self, Point, Space};
use crate::vm::{Limits, Work, charge, current_line, finite, refused, run, strict};
use mlua::{AnyUserData, LightUserData, Lua, MetaMethod, Table, UserData, UserDataMethods, Value};
use rendom_core::{Digest, Error, Name, Strikes, random};
use rendom_layout::surface::PlacementTop;
use rendom_layout::{
    LayoutScene, SolvedLayout, nearest_names, object_world_box, solve_with_placement_tops,
    world_box_aabb,
};
use rendom_store::{SceneOp, add_item, get_path, set_path, unset_path, validate_entity_name};
use serde_json::{Value as Json, json};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

const OBJECT_OPTIONS: &[&str] = &[
    "name",
    "at",
    "size",
    "yaw",
    "roll",
    "space",
    "on",
    "class",
    "look",
    "hangs",
    "size_reason",
];
const LIGHT_OPTIONS: &[&str] = &["name", "at", "on", "space", "strength", "colour"];
const SPACE_OPTIONS: &[&str] = &["at", "turn", "mirror", "lift"];
const OBJECT_FIELDS: &[&str] = &[
    "at",
    "size",
    "yaw",
    "pitch",
    "roll",
    "sink",
    "on",
    "lift",
    "hangs",
    "look",
    "class",
    "size_reason",
    "casts",
    "seen",
    "build",
    "keys",
    "hidden",
    "left_of",
    "right_of",
    "front_of",
    "behind",
    "gap",
    "align",
    "inside",
    "screen",
    "aside",
    "land",
    "into",
];
// Retained across an entire VM run, including edits that overwrite a previous edit.
const EDIT_BYTES: usize = 64 * 1024 * 1024;
const EDIT_OVERHEAD: usize = 128;
const VALUE_OVERHEAD: usize = 64;
const NAMED_LISTS: [&str; 3] = ["objects", "groups", "shots"];

/// The edits and their source lines, for callers that report store errors.
pub struct Edit {
    pub ops: Vec<SceneOp>,
    lines: Vec<usize>,
}

impl Edit {
    pub fn lines(&self) -> &[usize] {
        &self.lines
    }

    /// Locate a scene validation error that reports a changed entity by name.
    pub fn locate(&self, error: Error, file: &str) -> Error {
        let line = self
            .ops
            .iter()
            .zip(&self.lines)
            .rev()
            .find_map(|(op, &line)| {
                let name = match op {
                    SceneOp::Add { item, .. } => item["name"].as_str()?,
                    SceneOp::Set { path, .. } | SceneOp::Unset { path } => {
                        let path = path.strip_prefix("looks.").unwrap_or(path);
                        path.split('.').next()?
                    }
                    _ => return None,
                };
                error
                    .message
                    .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
                    .any(|word| word == name)
                    .then_some(line)
            })
            .or_else(|| self.lines.last().copied())
            .unwrap_or(1);
        error.at(file, line as u32)
    }

    fn compare(&self, other: &Self, file: &str) -> Result<(), Error> {
        fn parts(op: &SceneOp) -> (&str, &str, Option<&Json>) {
            match op {
                SceneOp::Add { collection, item } => ("add", collection, Some(item)),
                SceneOp::Set { path, value } => ("set", path, Some(value)),
                SceneOp::Unset { path } => ("unset", path, None),
                _ => unreachable!("script operation"),
            }
        }
        for i in 0..self.ops.len().max(other.ops.len()) {
            let same = self.ops.get(i).zip(other.ops.get(i)).is_some_and(|(a, b)| {
                let (kind, path, value) = parts(a);
                let (other_kind, other_path, other_value) = parts(b);
                kind == other_kind
                    && path == other_path
                    && match (value, other_value) {
                        (None, None) => true,
                        (Some(a), Some(b)) => same_json(a, b),
                        _ => false,
                    }
            });
            if !same {
                let line = self
                    .lines
                    .get(i)
                    .or_else(|| other.lines.get(i))
                    .copied()
                    .unwrap_or(1);
                return Err(refused(
                    "script.not_same_twice",
                    "two runs produced different edits here. When walking tables, use names or numbers as keys.",
                ).at(file, line as u32));
            }
        }
        Ok(())
    }
}

// JSON preserves the sign of a floating-point zero.
fn same_json(a: &Json, b: &Json) -> bool {
    match (a, b) {
        (Json::Number(a), Json::Number(b)) => {
            a == b && a.as_f64().map(f64::to_bits) == b.as_f64().map(f64::to_bits)
        }
        (Json::Array(a), Json::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_json(a, b))
        }
        (Json::Object(a), Json::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, a)| b.get(key).is_some_and(|b| same_json(a, b)))
        }
        _ => a == b,
    }
}

/// Run twice in fresh VMs against the same scene and compare the recorded operations.
pub fn prepare_edit(
    source: &Source<'_>,
    scene: &Json,
    strikes: &Strikes,
    untrusted: bool,
) -> Result<Edit, Error> {
    let strikes = strikes.clone();
    prepare_edit_with_solver(source, scene, untrusted, move |scene| {
        let layout: LayoutScene = serde_json::from_value(scene.clone())
            .map_err(|error| refused("script.run", format!("cannot read boxes: {error}")))?;
        solve_with_placement_tops(&layout, &strikes, None)
    })
}

type Placement = (SolvedLayout, BTreeMap<Name, PlacementTop>);
type Solve = dyn Fn(&Json) -> Result<Placement, Error>;

/// Run twice, using the caller's layout and surface resolution for placement queries.
pub fn prepare_edit_with_solver(
    source: &Source<'_>,
    scene: &Json,
    untrusted: bool,
    solve: impl Fn(&Json) -> Result<Placement, Error> + 'static,
) -> Result<Edit, Error> {
    let solve: Rc<Solve> = Rc::new(solve);
    let first = execute(source, scene, untrusted, solve.clone())?;
    let second = execute(source, scene, untrusted, solve)?;
    first.compare(&second, source.file)?;
    Ok(first)
}

struct State {
    scene: Json,
    solve: Rc<Solve>,
    tops: Option<BTreeMap<String, Top>>,
    edit: Edit,
    edit_bytes: usize,
}

#[derive(Clone, Copy)]
struct Top {
    point: Point,
    // Sculpted supports must be solved at the new box's (x, y).
    support_z: Option<f64>,
}

impl Top {
    fn from_placement(mut point: Point, placement: &PlacementTop) -> Self {
        if let Some(z) = placement.sampled_z {
            point[2] = z;
        }
        Self {
            point,
            support_z: (!placement.sculpted).then_some(placement.box_z),
        }
    }
}

type Shared = Rc<RefCell<State>>;

impl State {
    fn push(&mut self, lua: &Lua, op: SceneOp, size: usize) -> mlua::Result<()> {
        let total = self.edit_bytes.saturating_add(size);
        check_edit_bytes(total)?;
        charge(lua, 1 + size / 128)?;
        Work::Rows.charge(lua, self.rows())?;
        let result = match &op {
            SceneOp::Add { collection, item } => {
                add_item(&mut self.scene, collection, item.clone()).map(|added| {
                    if added && let Some(tops) = &mut self.tops {
                        if let Some(top) = added_box_top(item, tops) {
                            tops.insert(item["name"].as_str().unwrap().to_owned(), top);
                        } else {
                            self.tops = None;
                        }
                    }
                })
            }
            SceneOp::Set { path, value } => {
                if !path.starts_with("looks.") {
                    self.tops = None;
                }
                set_path(&mut self.scene, path, value.clone())
            }
            SceneOp::Unset { path } => {
                if !path.starts_with("looks.") {
                    self.tops = None;
                }
                unset_path(&mut self.scene, path).map(|_| ())
            }
            _ => unreachable!("script operation"),
        };
        result.map_err(|error| script_error("script.run", error.message))?;
        self.edit.ops.push(op);
        self.edit.lines.push(current_line(lua).unwrap_or(1));
        self.edit_bytes = total;
        Ok(())
    }

    fn entity(&self, lua: &Lua, name: &str) -> mlua::Result<Json> {
        Work::Rows.charge(lua, self.rows())?;
        if name.len() > Work::Rows.limit() || name.contains('.') {
            return Err(script_error(
                "script.unknown_name",
                "give one scene name without dots",
            ));
        }
        if let Ok(Some(value)) = get_path(&self.scene, name) {
            return Ok(value);
        }
        let candidates = rendom_store::known_names(&self.scene);
        unknown("scene name", name, candidates.iter().map(String::as_str))
    }

    fn top(&mut self, lua: &Lua, name: &str) -> mlua::Result<Point> {
        if self.tops.is_none() {
            Work::Rows.charge(lua, self.scene["objects"].as_array().map_or(0, Vec::len))?;
            let (solved, placement_tops) =
                (self.solve)(&self.scene).map_err(mlua::Error::external)?;
            Work::Rows.charge(lua, solved.scene.objects.len())?;
            let bounds: BTreeMap<_, _> = solved
                .scene
                .objects
                .iter()
                .map(|object| {
                    let box_ = object_world_box(object);
                    (&object.name, (box_.middle, world_box_aabb(&box_)))
                })
                .collect();
            let mut tops: BTreeMap<_, _> = bounds
                .iter()
                .map(|(&name, &(middle, (_, high)))| {
                    let [x, y, _] = middle.map(f64::from);
                    (
                        name.to_string(),
                        Top::from_placement([x, y, high[2]], &placement_tops[name]),
                    )
                })
                .collect();
            for (group, members) in &solved.group_members {
                let Some(placement) = placement_tops.get(group) else {
                    continue;
                };
                let mut low = [f64::INFINITY; 3];
                let mut high = [f64::NEG_INFINITY; 3];
                for member in members {
                    if let Some(&(_, (lo, hi))) = bounds.get(member) {
                        for axis in 0..3 {
                            low[axis] = low[axis].min(lo[axis]);
                            high[axis] = high[axis].max(hi[axis]);
                        }
                    }
                }
                let point = [
                    f64::midpoint(low[0], high[0]),
                    f64::midpoint(low[1], high[1]),
                    high[2],
                ];
                tops.insert(group.to_string(), Top::from_placement(point, placement));
            }
            self.tops = Some(tops);
        }
        let top = self.tops.as_ref().and_then(|tops| tops.get(name)).copied();
        if let Some(top) = top {
            return Ok(top.point);
        }
        self.entity(lua, name)?;
        Err(script_error(
            "script.unknown_name",
            format!("{name:?} has no object box"),
        ))
    }

    fn rows(&self) -> usize {
        NAMED_LISTS
            .iter()
            .map(|name| self.scene[*name].as_array().map_or(0, Vec::len))
            .sum::<usize>()
            + self.scene["looks"]
                .as_object()
                .map_or(0, serde_json::Map::len)
    }

    fn find(&self, lua: &Lua, pattern: &str) -> mlua::Result<Vec<String>> {
        Work::Rows.check(pattern.len())?;
        let count = self.rows();
        Work::Rows.charge(lua, count)?;
        charge(lua, count.saturating_mul(pattern.len() / 64))?;
        let mut names: Vec<_> = NAMED_LISTS
            .iter()
            .filter_map(|name| self.scene[*name].as_array())
            .flatten()
            .filter_map(|item| item["name"].as_str())
            .chain(
                self.scene["looks"]
                    .as_object()
                    .into_iter()
                    .flat_map(|looks| looks.keys().map(String::as_str)),
            )
            .filter(|name| glob(pattern, name))
            .map(str::to_owned)
            .collect();
        names.sort_unstable();
        names.dedup();
        Ok(names)
    }
}

// A new level box cannot move anything from a layout that has already solved.
fn added_box_top(item: &Json, tops: &BTreeMap<String, Top>) -> Option<Top> {
    if item.get("roll").is_some() {
        return None;
    }
    let height = item["size"][2].as_f64()?;
    let [x, y] = [item["at"][0].as_f64()?, item["at"][1].as_f64()?];
    let z = if let Some(on) = item["on"].as_str() {
        tops.get(on)?.support_z? + 0.5 * height + item["lift"].as_f64().unwrap_or_default()
    } else {
        item["at"].get(2)?.as_f64()?
    };
    let point = [
        f64::from(x as f32),
        f64::from(y as f32),
        f64::from(z as f32 + 0.5 * height as f32),
    ];
    Some(Top {
        point,
        support_z: Some(z + 0.5 * height),
    })
}

fn execute(
    source: &Source<'_>,
    scene: &Json,
    untrusted: bool,
    solve: Rc<Solve>,
) -> Result<Edit, Error> {
    let state = Rc::new(RefCell::new(State {
        scene: scene.clone(),
        solve,
        tops: None,
        edit_bytes: 0,
        edit: Edit {
            ops: Vec::new(),
            lines: Vec::new(),
        },
    }));
    run(source, Limits::for_run(untrusted), |lua, env| {
        let seed = scene["seed"].as_u64().unwrap_or_default();
        env.set(
            "rand",
            lua.create_function(move |lua, key: mlua::String| {
                let bytes = key.as_bytes();
                Work::FileBytes.check(bytes.len())?;
                charge(lua, 1 + bytes.len() / 64)?;
                let digest = Digest::of(&bytes).0;
                let [x, y] = std::array::from_fn(|i| {
                    u32::from_le_bytes(digest[4 * i..4 * i + 4].try_into().unwrap())
                });
                Ok(random::unit(random::of_sample(seed, 0, [x, y], 0, 0)))
            })?,
        )?;
        let things = lua.create_table()?;
        install_scene(lua, env, state.clone(), things.clone())?;
        install_places(lua, env, state.clone(), things)
    })?;
    Ok(Rc::try_unwrap(state)
        .unwrap_or_else(|_| unreachable!("the VM has been dropped"))
        .into_inner()
        .edit)
}

fn script_error(code: &str, message: impl Into<String>) -> mlua::Error {
    mlua::Error::external(refused(code, message))
}

fn unknown<T>(
    site: &str,
    name: &str,
    known: impl IntoIterator<Item = impl AsRef<str>>,
) -> mlua::Result<T> {
    let name: String = name.chars().take(128).collect();
    let known: Vec<_> = known.into_iter().map(|s| s.as_ref().to_owned()).collect();
    let near = nearest_names(&name, known.iter().map(String::as_str), 5).join(", ");
    Err(script_error(
        "script.unknown_name",
        format!("unknown {site} {name:?}. Known nearby names are {near}."),
    ))
}

fn options(table: &Table, kind: &str, names: &[&str]) -> mlua::Result<()> {
    for pair in table.pairs::<String, Value>() {
        let (key, _) = pair?;
        if !names.contains(&key.as_str()) {
            let key: String = key.chars().take(128).collect();
            return Err(script_error(
                "script.unknown_name",
                format!(
                    "unknown option {key:?} for {kind}. Allowed fields are {}.",
                    names.join(", ")
                ),
            ));
        }
    }
    Ok(())
}

fn glob(pattern: &str, word: &str) -> bool {
    if !pattern.contains('*') {
        return pattern == word;
    }
    let mut parts = pattern.split('*');
    let Some(rest) = word.strip_prefix(parts.next().unwrap_or_default()) else {
        return false;
    };
    let mut rest = rest;
    let mut parts = parts.peekable();
    while let Some(part) = parts.next() {
        if parts.peek().is_none() {
            return rest.ends_with(part);
        }
        let Some((_, tail)) = rest
            .split_once(part)
            .or_else(|| part.is_empty().then_some(("", rest)))
        else {
            return false;
        };
        rest = tail;
    }
    true
}

fn thing_name(things: &Table, thing: LightUserData) -> mlua::Result<mlua::String> {
    things
        .raw_get::<Option<mlua::String>>(thing.0.addr())?
        .ok_or_else(|| script_error("script.run", "give a thing from scene.find"))
}

fn thing_field(lua: &Lua, state: &Shared, name: &mlua::String, key: &str) -> mlua::Result<Value> {
    if key == "name" {
        return Ok(Value::String(name.clone()));
    }
    let name = name.to_str()?;
    if key == "top" {
        let at = state.borrow_mut().top(lua, &name)?;
        return Ok(Value::Table(lua.create_sequence_from(at)?));
    }
    let value = state.borrow().entity(lua, &name)?;
    match value.get(key) {
        Some(value) => to_lua(lua, value, &mut 0),
        None if OBJECT_FIELDS.contains(&key) => Ok(match key {
            "yaw" | "pitch" | "roll" | "lift" | "sink" | "gap" => Value::Integer(0),
            "casts" => Value::Boolean(true),
            "hidden" => Value::Boolean(false),
            "seen" => Value::String(lua.create_string("both")?),
            "look" => Value::String(lua.create_string(if value["build"]["kind"] == "mesh" {
                "mesh_colours"
            } else {
                "default"
            })?),
            _ => Value::Nil,
        }),
        None => unknown(
            "thing field",
            key,
            value
                .as_object()
                .into_iter()
                .flat_map(|m| m.keys())
                .map(String::as_str)
                .chain(["name", "top"])
                .chain(OBJECT_FIELDS.iter().copied()),
        ),
    }
}

fn install_scene(lua: &Lua, env: &Table, state: Shared, things: Table) -> mlua::Result<()> {
    let scene = lua.create_table()?;
    let fields = lua.create_table()?;
    let field_names = things.clone();
    let field_state = state.clone();
    fields.raw_set(
        "__index",
        lua.create_function(move |lua, (thing, key): (LightUserData, String)| {
            thing_field(lua, &field_state, &thing_name(&field_names, thing)?, &key)
        })?,
    )?;
    fields.set_readonly(true);
    lua.set_type_metatable::<LightUserData>(Some(fields));
    let find_state = state.clone();
    scene.set(
        "find",
        lua.create_function(move |lua, pattern: mlua::String| {
            let names = find_state.borrow().find(lua, &pattern.to_str()?)?;
            let mut found = Vec::with_capacity(names.len());
            for name in names {
                let number = match things.raw_get::<Option<usize>>(name.as_str())? {
                    Some(number) => number,
                    None => {
                        let number = things.raw_len() + 1;
                        things.raw_set(number, name.as_str())?;
                        things.raw_set(name, number)?;
                        number
                    }
                };
                // Luau hashes the pointer bits. These are VM-local ordinals, never addresses.
                found.push(LightUserData(std::ptr::without_provenance_mut(number)));
            }
            lua.create_sequence_from(found)
        })?,
    )?;
    let add_state = state.clone();
    scene.set(
        "add",
        lua.create_function(move |lua, (kind, opts): (String, Table)| {
            let mut state = add_state.borrow_mut();
            let op = add(lua, &mut state, &kind, &opts)?;
            let (path, value) = match &op {
                SceneOp::Add { collection, item } => (collection, item),
                SceneOp::Set { path, value } => (path, value),
                _ => unreachable!("scene.add operation"),
            };
            let size = EDIT_OVERHEAD + path.len() + retained_bytes(value);
            state.push(lua, op, size)
        })?,
    )?;
    scene.set(
        "set",
        lua.create_function(move |lua, (path, value): (mlua::String, Value)| {
            let mut state = state.borrow_mut();
            let path = option_text(&path)?;
            let (op, size) = set(lua, &state, path, value)?;
            state.push(lua, op, size)
        })?,
    )?;
    strict(lua, &scene, "scene field")?;
    env.set("scene", scene)
}

fn checked_name(name: &str) -> mlua::Result<()> {
    validate_entity_name("object", name)
        .map_err(|error| script_error("script.unknown_name", error.message))
}

fn add(lua: &Lua, state: &mut State, kind: &str, opts: &Table) -> mlua::Result<SceneOp> {
    let allowed = match kind {
        "light.small" => LIGHT_OPTIONS,
        "box" | "object" => OBJECT_OPTIONS,
        _ => return unknown("kind", kind, ["box", "object", "light.small"]),
    };
    options(opts, kind, allowed)?;
    let name: String = opts
        .raw_get::<Option<mlua::String>>("name")?
        .ok_or_else(|| script_error("script.run", "scene.add needs name = a unique scene name"))
        .and_then(|name| option_text(&name))?;
    checked_name(&name)?;
    let place = opts
        .raw_get::<Option<AnyUserData>>("space")?
        .map(|s| s.borrow::<Space>().map(|s| *s))
        .transpose()?;
    let at = opts
        .raw_get::<Option<Table>>("at")?
        .map(point)
        .transpose()?;
    let on = text_option(opts, "on")?;

    if kind == "light.small" {
        let at = match (at, on) {
            (Some(at), None) => at,
            (None, Some(on)) if place.is_none() => state.top(lua, &on)?,
            (None, None) => [0.0; 3],
            _ => {
                return Err(script_error(
                    "script.run",
                    "use either a light position or a named support",
                ));
            }
        };
        let at = checked_point(place.map_or(at, |place| place.point(at)))?;
        let mut values = json!({
            "place": at,
            "strength": [finite(opts.raw_get::<Option<f64>>("strength")?.unwrap_or(4.0))?]
        });
        if let Some(colour) = opts.raw_get::<Option<Table>>("colour")? {
            values["colour"] = json!(point(colour)?);
        }
        let path = format!("looks.{name}");
        let value = json!({"kind": kind, "values": values});
        if let Some(existing) = state.scene["looks"].get(&name)
            && existing != &value
        {
            return Err(script_error(
                "script.run",
                format!(
                    "a different look named {name:?} already exists. Use scene.set to edit it."
                ),
            ));
        }
        return Ok(SceneOp::Set { path, value });
    }

    let size =
        point(opts.raw_get::<Option<Table>>("size")?.ok_or_else(|| {
            script_error("script.run", "a box needs size = {width, depth, height}")
        })?)?;
    if size.iter().any(|side| *side <= 0.0) {
        return Err(script_error(
            "script.run",
            "a box needs three positive sizes",
        ));
    }
    let yaw = opts.raw_get::<Option<f64>>("yaw")?.unwrap_or(0.0);
    let roll = opts
        .raw_get::<Option<f64>>("roll")?
        .map(finite)
        .transpose()?;
    let at = match (&on, place, at) {
        (Some(on), None, None) => {
            let [x, y, _] = state.top(lua, on)?;
            [x, y, 0.0]
        }
        (_, Some(place), at) => {
            let mut at = place.point(at.unwrap_or_default());
            if place.rests && on.is_none() {
                let tilt = roll.unwrap_or(0.0).to_radians();
                at[2] += 0.5 * (size[2] * libm::cos(tilt).abs() + size[0] * libm::sin(tilt).abs());
            }
            at
        }
        (_, None, at) => at.unwrap_or_default(),
    };
    let at = checked_point(at)?;
    let mut item = json!({
        "name": name, "size": size, "at": at,
        "yaw": finite(place.map_or(yaw, |place| place.angle(yaw)))?,
        "class": text_option(opts, "class")?.unwrap_or_else(|| "free".to_owned()),
        "size_reason": text_option(opts, "size_reason")?.unwrap_or_else(|| "scripted size".to_owned())
    });
    if let Some(on) = on {
        state.entity(lua, &on)?;
        item["on"] = json!(on);
        item["at"] = json!([at[0], at[1]]);
        if at[2] != 0.0 {
            item["lift"] = json!(at[2]);
        }
    }
    if let Some(roll) = roll {
        item["roll"] = json!(place.filter(|p| p.mirrored).map_or(roll, |_| -roll));
    }
    for key in ["look", "hangs"] {
        if let Some(text) = text_option(opts, key)? {
            item[key] = json!(text);
        }
    }
    Ok(SceneOp::Add {
        collection: "objects".to_owned(),
        item,
    })
}

fn option_text(text: &mlua::String) -> mlua::Result<String> {
    let text = text.to_str()?;
    check_edit_bytes(text.len())?;
    Ok(text.to_owned())
}

fn text_option(opts: &Table, key: &str) -> mlua::Result<Option<String>> {
    opts.raw_get::<Option<mlua::String>>(key)?
        .as_ref()
        .map(option_text)
        .transpose()
}

fn check_edit_bytes(bytes: usize) -> mlua::Result<()> {
    if bytes > EDIT_BYTES {
        return Err(script_error(
            "script.too_much",
            "all edits together exceed the 64 MiB limit; make fewer or smaller edits",
        ));
    }
    Ok(())
}

fn retained_bytes(value: &Json) -> usize {
    VALUE_OVERHEAD
        + match value {
            Json::String(text) => text.len(),
            Json::Array(values) => values.iter().map(retained_bytes).sum(),
            Json::Object(values) => values
                .iter()
                .map(|(key, value)| key.len() + retained_bytes(value))
                .sum(),
            _ => 0,
        }
}

fn set(lua: &Lua, state: &State, path: String, value: Value) -> mlua::Result<(SceneOp, usize)> {
    let parts: Vec<_> = path.split('.').collect();
    match parts.as_slice() {
        ["looks", name, field, rest @ ..] => {
            let look = state.scene["looks"].get(name).ok_or_else(|| {
                script_error(
                    "script.unknown_name",
                    format!("there is no look named {name:?}"),
                )
            })?;
            match (*field, rest) {
                ("kind" | "preset" | "lights" | "behind", []) => {}
                ("values", [key])
                    if look["values"].get(key).is_some()
                        || (look["kind"] == "light.small"
                            && ["place", "colour", "strength"].contains(key)) => {}
                _ => {
                    return unknown(
                        "look field",
                        field,
                        ["kind", "preset", "lights", "behind", "values"],
                    );
                }
            }
        }
        [name, field, tail @ ..] => {
            let thing = state.entity(lua, name)?;
            if *field == "name" || (!OBJECT_FIELDS.contains(field) && thing.get(field).is_none()) {
                return unknown("field", field, OBJECT_FIELDS.iter().copied());
            }
            if !tail.is_empty() && get_path(&state.scene, &path).ok().flatten().is_none() {
                return Err(script_error(
                    "script.unknown_name",
                    format!("there is no field {path:?}"),
                ));
            }
        }
        _ => {
            return Err(script_error(
                "script.unknown_name",
                "give a field as NAME.FIELD",
            ));
        }
    }
    let size = EDIT_OVERHEAD + path.len();
    let mut total = state.edit_bytes + size;
    check_edit_bytes(total)?;
    if value.is_nil() {
        return Ok((SceneOp::Unset { path }, size));
    }
    let value = from_lua(lua, value, 0, &mut 0, &mut total)?;
    Ok((SceneOp::Set { path, value }, total - state.edit_bytes))
}

fn from_lua(
    lua: &Lua,
    value: Value,
    depth: usize,
    visited: &mut usize,
    bytes: &mut usize,
) -> mlua::Result<Json> {
    *visited += 1;
    Work::Rows.check(*visited)?;
    charge(lua, 1)?;
    *bytes += VALUE_OVERHEAD;
    check_edit_bytes(*bytes)?;
    match value {
        Value::Boolean(value) => Ok(json!(value)),
        Value::Integer(value) => Ok(json!(value)),
        Value::Number(value) => Ok(json!(finite(value)?)),
        Value::String(value) => {
            let text = value.to_str()?;
            *bytes += text.len();
            check_edit_bytes(*bytes)?;
            Ok(Json::String(text.to_owned()))
        }
        Value::Table(table) if depth < 64 => {
            let mut array = BTreeMap::new();
            let mut map = serde_json::Map::new();
            for pair in table.pairs::<Value, Value>() {
                let (key, value) = pair?;
                let value = from_lua(lua, value, depth + 1, visited, bytes)?;
                match key {
                    Value::Integer(key) if key > 0 => {
                        array.insert(key, value);
                    }
                    Value::String(key) => {
                        let key = key.to_str()?;
                        *bytes += key.len();
                        check_edit_bytes(*bytes)?;
                        map.insert(key.to_owned(), value);
                    }
                    _ => {
                        return Err(script_error(
                            "script.run",
                            "use string keys or a dense array",
                        ));
                    }
                }
            }
            if array.is_empty() {
                return Ok(Json::Object(map));
            }
            if map.is_empty() && array.keys().copied().eq(1..=array.len() as i64) {
                return Ok(Json::Array(array.into_values().collect()));
            }
            Err(script_error(
                "script.run",
                "use a dense array or named fields",
            ))
        }
        Value::Table(_) => Err(script_error(
            "script.too_much",
            "a value has more than 64 levels or contains a cycle",
        )),
        _ => Err(script_error(
            "script.run",
            "give a number, string, boolean or table",
        )),
    }
}

fn to_lua(lua: &Lua, value: &Json, visited: &mut usize) -> mlua::Result<Value> {
    *visited += 1;
    Work::Rows.check(*visited)?;
    charge(lua, 1)?;
    Ok(match value {
        Json::Null => Value::Nil,
        Json::Bool(value) => Value::Boolean(*value),
        Json::Number(value) => Value::Number(value.as_f64().unwrap()),
        Json::String(text) => {
            charge(lua, text.len() / 64)?;
            Value::String(lua.create_string(text)?)
        }
        Json::Array(values) => {
            Work::Rows.check(visited.saturating_add(values.len()))?;
            let table = lua.create_table_with_capacity(values.len(), 0)?;
            for (index, item) in values.iter().enumerate() {
                table.raw_set(index + 1, to_lua(lua, item, visited)?)?;
            }
            Value::Table(table)
        }
        Json::Object(values) => {
            Work::Rows.check(visited.saturating_add(values.len()))?;
            let table = lua.create_table_with_capacity(0, values.len())?;
            for (key, item) in values {
                table.raw_set(key.as_str(), to_lua(lua, item, visited)?)?;
            }
            Value::Table(table)
        }
    })
}

fn point(table: Table) -> mlua::Result<Point> {
    if table.raw_len() != 3 {
        return Err(script_error(
            "script.run",
            "give three coordinates as {x, y, z}",
        ));
    }
    checked_point([table.raw_get(1)?, table.raw_get(2)?, table.raw_get(3)?])
}

fn checked_point([x, y, z]: Point) -> mlua::Result<Point> {
    Ok([finite(x)?, finite(y)?, finite(z)?])
}

fn local(opts: &Table) -> mlua::Result<Space> {
    options(opts, "a space", SPACE_OPTIONS)?;
    let mut at = opts
        .raw_get::<Option<Table>>("at")?
        .map(point)
        .transpose()?
        .unwrap_or_default();
    at[2] = finite(at[2] + opts.raw_get::<Option<f64>>("lift")?.unwrap_or(0.0))?;
    Ok(Space {
        at,
        yaw: finite(opts.raw_get::<Option<f64>>("turn")?.unwrap_or(0.0))?,
        mirrored: opts.raw_get::<Option<bool>>("mirror")?.unwrap_or(false),
        rests: false,
    })
}

impl UserData for Space {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("space", |_, this, child: Value| {
            let child = match child {
                Value::Table(opts) => local(&opts)?,
                Value::UserData(place) => *place.borrow::<Space>()?,
                _ => return Err(script_error("script.run", "give a place or space options")),
            };
            let mut nested = this.local(child);
            nested.at = checked_point(nested.at)?;
            nested.yaw = finite(nested.yaw)?;
            Ok(nested)
        });
        methods.add_method("lift", |_, this, amount: f64| {
            Ok(Self {
                at: checked_point([this.at[0], this.at[1], this.at[2] + amount])?,
                ..*this
            })
        });
        methods.add_method("turn", |_, this, angle: f64| {
            Ok(Self {
                yaw: finite(this.angle(angle))?,
                ..*this
            })
        });
        methods.add_method("mirror", |_, this, ()| {
            Ok(Self {
                mirrored: !this.mirrored,
                ..*this
            })
        });
        methods.add_meta_method(MetaMethod::Index, |lua, this, key: String| {
            match key.as_str() {
                "at" => Ok(Value::Table(lua.create_sequence_from(this.at)?)),
                "yaw" => Ok(Value::Number(this.yaw)),
                "mirrored" => Ok(Value::Boolean(this.mirrored)),
                _ => unknown(
                    "space field",
                    &key,
                    ["at", "yaw", "mirrored", "space", "lift", "turn", "mirror"],
                ),
            }
        });
    }
}

fn places(lua: &Lua, positions: impl Iterator<Item = Space>, count: usize) -> mlua::Result<Table> {
    Work::Places.charge(lua, count)?;
    let table = lua.create_table_with_capacity(count, 0)?;
    if count == 0 {
        return Ok(table);
    }
    for (index, mut place) in positions.enumerate() {
        place.at = checked_point(place.at)?;
        place.yaw = finite(place.yaw)?;
        table.raw_set(index + 1, place)?;
    }
    Ok(table)
}

fn count(value: Value) -> mlua::Result<usize> {
    let number = match value {
        Value::Integer(n) => n as f64,
        Value::Number(n) => n,
        _ => f64::NAN,
    };
    if !number.is_finite() || number < 0.0 || number.fract() != 0.0 {
        return Err(script_error(
            "script.run",
            "the count must be a whole number of 0 or more",
        ));
    }
    let count = number as usize;
    Work::Places.check(count)?;
    Ok(count)
}

fn install_places(lua: &Lua, env: &Table, state: Shared, things: Table) -> mlua::Result<()> {
    env.set("space", lua.create_function(|_, opts: Table| local(&opts))?)?;
    env.set(
        "ring",
        lua.create_function(|lua, (radius, n, offset): (f64, Value, Option<f64>)| {
            let radius = finite(radius)?;
            let count = count(n)?;
            places(
                lua,
                space::oval([radius; 2], count, finite(offset.unwrap_or(0.0))?),
                count,
            )
        })?,
    )?;
    env.set(
        "oval",
        lua.create_function(|lua, (x, y, n, offset): (f64, f64, Value, Option<f64>)| {
            let count = count(n)?;
            places(
                lua,
                space::oval(
                    [finite(x)?, finite(y)?],
                    count,
                    finite(offset.unwrap_or(0.0))?,
                ),
                count,
            )
        })?,
    )?;
    env.set(
        "row",
        lua.create_function(|lua, (n, step): (Value, f64)| {
            let count = count(n)?;
            places(lua, space::grid(count, 1, finite(step)?, 0.0), count)
        })?,
    )?;
    env.set(
        "grid",
        lua.create_function(|lua, (cols, rows, dx, dy): (Value, Value, f64, f64)| {
            let (cols, rows) = (count(cols)?, count(rows)?);
            places(
                lua,
                space::grid(cols, rows, finite(dx)?, finite(dy)?),
                cols.saturating_mul(rows),
            )
        })?,
    )?;
    env.set(
        "along",
        lua.create_function(|lua, (from, to, n): (Table, Table, Value)| {
            let count = count(n)?;
            places(lua, space::along(point(from)?, point(to)?, count), count)
        })?,
    )?;
    env.set(
        "facing_middle",
        lua.create_function(|_, (place, middle): (AnyUserData, Option<Table>)| {
            let place = *place.borrow::<Space>()?;
            let middle = middle.map(point).transpose()?.unwrap_or_default();
            Ok(Space {
                yaw: space::facing(place.at, middle),
                ..place
            })
        })?,
    )?;
    env.set(
        "between",
        lua.create_function(|_, (from, to): (AnyUserData, AnyUserData)| {
            let (space, length, slope) =
                space::between(from.borrow::<Space>()?.at, to.borrow::<Space>()?.at);
            Ok((space, finite(length)?, finite(slope)?))
        })?,
    )?;
    env.set(
        "on_top_of",
        lua.create_function(move |lua, which: Value| {
            let name = match which {
                Value::String(name) => name.to_str()?.to_owned(),
                Value::LightUserData(thing) => thing_name(&things, thing)?.to_str()?.to_owned(),
                _ => return Err(script_error("script.run", "give a thing or its name")),
            };
            Ok(Space {
                rests: true,
                ..Space::at(state.borrow_mut().top(lua, &name)?)
            })
        })?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit_script;

    fn fixture() -> Json {
        json!({
            "schema": "rendom.scene/1", "name": "posts", "frame": [1080, 1920],
            "seed": 71,
            "shots": [{
                "name": "s1", "from": 0, "to": 2,
                "camera": [{"at": 0, "pos": [0, -8, 2], "target": [0, 0, 1], "vfov": 38}]
            }],
            "objects": [
                {"name": "post_04", "class": "free", "size_reason": "post", "at": [6, 0, 1], "size": [0.2, 0.2, 2]},
                {"name": "post_02", "class": "free", "size_reason": "post", "at": [2, 0, 1], "size": [0.2, 0.2, 2]},
                {"name": "post_03", "class": "free", "size_reason": "post", "at": [4, 0, 1], "size": [0.2, 0.2, 2]},
                {"name": "post_01", "class": "free", "size_reason": "post", "at": [0, 0, 1], "size": [0.2, 0.2, 2]}
            ],
            "looks": {}
        })
    }

    fn source(text: &str) -> Source<'_> {
        Source {
            text,
            file: "lamps.luau",
            api: 1,
        }
    }

    #[test]
    fn lamps_find_posts_in_name_order_and_use_the_world_box() {
        let scene = fixture();
        let text = "-- Put a lamp on every third post.\n\
            for i, post in scene.find('post_*') do\n\
                if i % 3 == 1 then\n\
                    scene.add('light.small', {name=post.name..'_lamp', on=post.name, strength=4})\n\
                end\n\
            end";
        let edit = prepare_edit(&source(text), &scene, &Strikes::default(), false).unwrap();
        assert_eq!(edit.lines(), &[4, 4]);
        assert_eq!(edit.ops.len(), 2);
        for (i, op) in edit.ops.into_iter().enumerate() {
            let SceneOp::Set { path, value } = op else {
                panic!("{op:?}")
            };
            assert_eq!(path, ["looks.post_01_lamp", "looks.post_04_lamp"][i]);
            assert_eq!(
                value,
                json!({"kind":"light.small","values":{"place":[(6*i) as f64,0.0,2.0],"strength":[4.0]}})
            );
        }
    }

    #[test]
    fn edits_read_prior_changes_and_placement_helpers_compose() {
        let scene = fixture();
        let text = r#"
            local base = space {at = {80, 0, 0}, mirror = true, lift = 1}
            local placed = base:space {at = {4, 0, 0}, turn = 45}
            scene.add("box", {name = "rail", size = {2, 0.1, 0.1}, space = placed})
            scene.set("rail.yaw", 10)
            assert(scene.find("rail")[1].yaw == 10)
            assert(rand("rail") == rand("rail"))
            assert(#ring(18, 24) == 24 and #grid(2, 3, 10, 20) == 6)
            assert(#along({1, 2, 3}, {4, 5, 6}, 4) == 4 and #row(3, 2) == 3)
            local posts = oval(18, 12, 24)
            local rail, length = between(posts[1], posts[2])
            assert(length > 4 and rail.at[1] > 0)
            assert(facing_middle(posts[7]).yaw == 90)
            assert(on_top_of("post_01").at[3] == 2)
        "#;
        let edit = prepare_edit(&source(text), &scene, &Strikes::default(), false).unwrap();
        let [SceneOp::Add { item, .. }, SceneOp::Set { path, value }] = edit.ops.as_slice() else {
            panic!("{:?}", edit.ops);
        };
        assert_eq!(item["at"], json!([76.0, 0.0, 1.0]));
        assert_eq!(item["yaw"], -45.0);
        assert_eq!((path.as_str(), value), ("rail.yaw", &json!(10)));
    }

    #[test]
    fn refuses_real_bindings_and_can_run_again() {
        let scene = fixture();
        for (code, text) in [
            ("script.too_much", "row(1000001, 1)"),
            (
                "script.unknown_name",
                "scene.add('light.small', {name = 'lamp', strenght = 4})",
            ),
            (
                "script.unknown_name",
                "local bad = scene.find('post_01')[1].nmae",
            ),
            ("script.unknown_name", "scene.set('post_01.yaaw', 5)"),
            ("script.not_finite", "scene.set('post_01.yaw', 0/0)"),
        ] {
            let text = format!("local a = 1\n{text}");
            let error = edit_script(&source(&text), &scene).unwrap_err();
            assert_eq!(error.code, code, "{error:?}");
            let place = error.place.unwrap();
            assert_eq!((place.file.as_str(), place.line), ("lamps.luau", 2));
            assert!(!error.next.is_empty());
            assert!(edit_script(&source("scene.set('post_01.yaw', 90)"), &scene).is_ok());
        }
    }

    #[test]
    fn add_reports_the_allowed_fields_for_the_selected_kind() {
        let text = "local name = 'lamp'\nscene.add('light.small', {name = name, hangs = 'raised'})";
        let error = edit_script(&source(text), &fixture()).unwrap_err();
        assert_eq!(error.code, "script.unknown_name");
        assert_eq!(
            error.message,
            "unknown option \"hangs\" for light.small. Allowed fields are name, at, on, space, strength, colour."
        );
        let place = error.place.unwrap();
        assert_eq!((place.file.as_str(), place.line), ("lamps.luau", 2));
    }

    #[test]
    fn things_keep_their_identity_but_cannot_be_formatted_as_addresses() {
        let scene = fixture();
        let keys = "local a = scene.find('post_*')[1]\nlocal b = scene.find('post_01')[1]\n";
        let text = format!("{keys}local names = {{[a] = true}}\nassert(a == b and names[b])");
        assert!(edit_script(&source(&text), &scene).is_ok());
        for expression in [
            "local text = `{ { } }`",
            "local text = `{a}`",
            "string.format('%*', function() end)",
            "string.format('%*', a)",
            "for item in pairs({[a] = true}) do end",
        ] {
            let error = edit_script(&source(&format!("{keys}{expression}")), &scene).unwrap_err();
            assert_eq!(error.code, "script.run", "{error:?}");
            assert_eq!(error.place.unwrap().line, 3, "{expression}");
        }
    }

    #[test]
    fn repeat_mismatch_points_to_first_differing_edit() {
        let run = |value| {
            let text = format!("scene.set('post_01.yaw', 5)\n\nscene.set('post_02.yaw', {value})");
            prepare_edit(&source(&text), &fixture(), &Strikes::default(), false).unwrap()
        };
        let first = run(1);
        first.compare(&run(1), "lamps.luau").unwrap();
        let error = first.compare(&run(2), "lamps.luau").unwrap_err();
        assert_eq!(error.code, "script.not_same_twice");
        assert_eq!(error.place.unwrap().line, 3);
    }

    #[test]
    fn edit_budget_counts_repeated_writes_across_the_run() {
        let text = "local s = string.rep('a', 1048576)\nfor i = 1, 600 do scene.set('post_01.look', s) end";
        let error = edit_script(&source(text), &fixture()).unwrap_err();
        assert_eq!(error.code, "script.too_much", "{error:?}");
        assert_eq!(error.place.unwrap().line, 2);
    }

    #[test]
    fn missing_fields_and_support_placement() {
        let text = r#"
            local post = scene.find("post_02")[1]
            assert(post.yaw == 0 and post.on == nil and post.casts and post.look == "default")
            scene.add("box", {name="cap", size={.2,.2,.125}, space=on_top_of(post)})
            assert(scene.find("cap")[1].top[3] == 2.125)
            scene.add("box", {name="next", size={.2,.2,.125}, on="post_02"})
            assert(scene.find("next")[1].top[3] == 2.125)
            scene.add("light.small", {name="lamp", on="post_02"})
            scene.set("post_02.yaw", 10)
            scene.set("post_02.yaw", nil)
            scene.set("post_02.at", nil)
            assert(post.yaw == 0 and post.at == nil)
        "#;
        let ops = edit_script(&source(text), &fixture()).unwrap();
        let [
            SceneOp::Add { item: cap, .. },
            SceneOp::Add { item: next, .. },
            SceneOp::Set { value: lamp, .. },
            SceneOp::Set { .. },
            SceneOp::Unset { path: yaw },
            SceneOp::Unset { path: at },
        ] = ops.as_slice()
        else {
            panic!("{ops:?}");
        };
        assert_eq!(cap["at"], json!([2.0, 0.0, 2.0625]));
        assert_eq!(next["at"], json!([2.0, 0.0]));
        assert_eq!(lamp["values"]["place"], json!([2.0, 0.0, 2.0]));
        assert_eq!((yaw.as_str(), at.as_str()), ("post_02.yaw", "post_02.at"));
    }

    #[test]
    fn space_values_and_counts() {
        let text = r#"
            local parent = space {at={8, 0, 0}, mirror=true, turn=90}
            local place = parent:space(ring(2, 4)[2]:mirror())
            assert(math.abs(place.at[1]-8) < 1e-12 and math.abs(place.at[2]+2) < 1e-12)
            assert(place.yaw == 0 and not place.mirrored)
            assert(#grid(0, 1000000, 1, 1) == 0)
            assert(along({0,0,0}, {0,3,4}, 2)[2].yaw == 90)
        "#;
        assert!(edit_script(&source(text), &fixture()).is_ok());
        for (text, hint) in [
            ("ring(3, 2.5)", "whole number of 0 or more"),
            ("oval(3, 4, -1)", "whole number of 0 or more"),
            ("row(0/0, 2)", "whole number of 0 or more"),
            ("grid(2, 'two', 1, 1)", "whole number of 0 or more"),
            ("along({0,0,0}, {0,1,1}, 1/0)", "whole number of 0 or more"),
            ("scene.add('box', {})", "needs name"),
            ("scene.add('box', {name='cap'})", "needs size"),
        ] {
            let error = edit_script(&source(text), &fixture()).unwrap_err();
            assert_eq!(error.code, "script.run", "{error:?}");
            assert!(error.message.contains(hint), "{error:?}");
        }
    }
}
