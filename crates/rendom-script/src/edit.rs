use crate::Source;
use crate::space::{self, Point, Space};
use crate::vm::{Limits, Work, current_line, finite, refused, run, strict};
use mlua::{AnyUserData, Lua, MetaMethod, Table, UserData, UserDataMethods, Value};
use rendom_core::{Digest, Error, Strikes, random};
use rendom_layout::{LayoutScene, nearest_names, object_world_box, solve, world_box_aabb};
use rendom_store::{SceneOp, add_item, get_path, set_path, validate_entity_name};
use serde_json::{Value as Json, json};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

const OBJECT_OPTIONS: &[&str] = &[
    "name",
    "at",
    "size",
    "yaw",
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
];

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
                    SceneOp::Set { path, .. } => {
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

    fn bytes(&self) -> Result<Vec<u8>, Error> {
        let changes: Vec<_> = self
            .ops
            .iter()
            .map(|op| match op {
                SceneOp::Add { collection, item } => ("add", collection, item),
                SceneOp::Set { path, value } => ("set", path, value),
                _ => unreachable!("edit scripts produce adds and sets"),
            })
            .collect();
        serde_json::to_vec(&changes).map_err(|error| refused("script.run", error.to_string()))
    }
}

/// Run against the same scene twice when checking, comparing the recorded operations.
pub fn prepare_edit(
    source: &Source<'_>,
    scene: &Json,
    strikes: &Strikes,
    checking: bool,
    untrusted: bool,
) -> Result<Edit, Error> {
    let first = execute(source, scene, strikes, untrusted)?;
    if checking {
        let second = execute(source, scene, strikes, untrusted)?;
        let serialize = |edit: &Edit| edit.bytes().map_err(|e| e.at(source.file, 1));
        if serialize(&first)? != serialize(&second)? {
            return Err(refused(
                "script.not_same_twice",
                "two runs of the script produced different bytes",
            )
            .at(source.file, 1));
        }
    }
    Ok(first)
}

struct State {
    scene: Json,
    strikes: Strikes,
    tops: Option<BTreeMap<String, Point>>,
    edit: Edit,
}

type Shared = Rc<RefCell<State>>;

impl State {
    fn push(&mut self, lua: &Lua, op: SceneOp) -> mlua::Result<()> {
        let result = match &op {
            SceneOp::Add { collection, item } => {
                self.tops = None;
                add_item(&mut self.scene, collection, item.clone()).map(|_| ())
            }
            SceneOp::Set { path, value } => {
                if !path.starts_with("looks.") {
                    self.tops = None;
                }
                set_path(&mut self.scene, path, value.clone())
            }
            _ => unreachable!("edit scripts produce adds and sets"),
        };
        result.map_err(|error| script_error("script.run", error.message))?;
        self.edit.ops.push(op);
        self.edit.lines.push(current_line(lua).unwrap_or(1));
        Ok(())
    }

    fn entity(&self, name: &str) -> mlua::Result<Json> {
        if let Ok(Some(value)) = get_path(&self.scene, name) {
            return Ok(value);
        }
        let candidates = rendom_store::known_names(&self.scene);
        unknown("scene name", name, candidates.iter().map(String::as_str))
    }

    fn top(&mut self, name: &str) -> mlua::Result<Point> {
        self.entity(name)?;
        if self.tops.is_none() {
            Work::Rows.check(self.scene["objects"].as_array().map_or(0, Vec::len))?;
            let layout: LayoutScene =
                serde_json::from_value(self.scene.clone()).map_err(|error| {
                    script_error("script.run", format!("cannot read boxes: {error}"))
                })?;
            let solved = solve(&layout, &self.strikes).map_err(mlua::Error::external)?;
            self.tops = Some(
                solved
                    .scene
                    .objects
                    .iter()
                    .map(|object| {
                        let box_ = object_world_box(object);
                        let (_, high) = world_box_aabb(&box_);
                        let [x, y, _] = box_.middle.map(f64::from);
                        (object.name.to_string(), [x, y, high[2]])
                    })
                    .collect(),
            );
        }
        self.tops
            .as_ref()
            .and_then(|tops| tops.get(name))
            .copied()
            .ok_or_else(|| {
                script_error("script.unknown_name", format!("{name:?} has no object box"))
            })
    }

    fn find(&self, pattern: &str) -> mlua::Result<Vec<String>> {
        Work::Rows.check(pattern.len())?;
        let lists = ["objects", "groups", "shots"];
        let count = lists
            .iter()
            .map(|name| self.scene[*name].as_array().map_or(0, Vec::len))
            .sum::<usize>()
            + self.scene["looks"]
                .as_object()
                .map_or(0, serde_json::Map::len);
        Work::Rows.check(count)?;
        let mut names: Vec<_> = lists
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

fn execute(
    source: &Source<'_>,
    scene: &Json,
    strikes: &Strikes,
    untrusted: bool,
) -> Result<Edit, Error> {
    let state = Rc::new(RefCell::new(State {
        scene: scene.clone(),
        strikes: strikes.clone(),
        tops: None,
        edit: Edit {
            ops: Vec::new(),
            lines: Vec::new(),
        },
    }));
    run(source, Limits::for_run(untrusted), |lua, env| {
        let seed = scene["seed"].as_u64().unwrap_or_default();
        env.set(
            "rand",
            lua.create_function(move |_, key: mlua::String| {
                let bytes = key.as_bytes();
                Work::FileBytes.check(bytes.len())?;
                let digest = Digest::of(&bytes).0;
                let [x, y] = std::array::from_fn(|i| {
                    u32::from_le_bytes(digest[4 * i..4 * i + 4].try_into().unwrap())
                });
                Ok(random::unit(random::of_sample(seed, 0, [x, y], 0, 0)))
            })?,
        )?;
        install_scene(lua, env, state.clone())?;
        install_places(lua, env, state.clone())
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
    let known: Vec<_> = known.into_iter().map(|s| s.as_ref().to_owned()).collect();
    let near = nearest_names(name, known.iter().map(String::as_str), 5).join(", ");
    Err(script_error(
        "script.unknown_name",
        format!("unknown {site} {name:?}. Known nearby names are {near}."),
    ))
}

fn options(table: &Table, site: &str, names: &[&str]) -> mlua::Result<()> {
    for pair in table.pairs::<String, Value>() {
        let (key, _) = pair?;
        if !names.contains(&key.as_str()) {
            return unknown(site, &key, names.iter().copied());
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

#[derive(Clone)]
struct Thing {
    name: String,
    state: Shared,
}

impl UserData for Thing {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_meta_method(MetaMethod::Index, |lua, this, key: String| {
            if key == "name" {
                return Ok(Value::String(lua.create_string(&this.name)?));
            }
            if key == "top" {
                let at = this.state.borrow_mut().top(&this.name)?;
                return Ok(Value::Table(lua.create_sequence_from(at)?));
            }
            let value = this.state.borrow().entity(&this.name)?;
            match value.get(&key) {
                Some(value) => to_lua(lua, value, &mut 0),
                None => unknown(
                    "thing field",
                    &key,
                    value
                        .as_object()
                        .into_iter()
                        .flat_map(|m| m.keys())
                        .map(String::as_str)
                        .chain(["name", "top"]),
                ),
            }
        });
    }
}

fn install_scene(lua: &Lua, env: &Table, state: Shared) -> mlua::Result<()> {
    let scene = lua.create_table()?;
    let find_state = state.clone();
    scene.set(
        "find",
        lua.create_function(move |lua, pattern: String| {
            let names = find_state.borrow().find(&pattern)?;
            lua.create_sequence_from(names.into_iter().map(|name| Thing {
                name,
                state: find_state.clone(),
            }))
        })?,
    )?;
    let add_state = state.clone();
    scene.set(
        "add",
        lua.create_function(move |lua, (kind, opts): (String, Table)| {
            let mut state = add_state.borrow_mut();
            let op = add(&mut state, &kind, &opts)?;
            state.push(lua, op)
        })?,
    )?;
    scene.set(
        "set",
        lua.create_function(move |lua, (path, value): (String, Value)| {
            let mut state = state.borrow_mut();
            let op = set(&state, path, value)?;
            state.push(lua, op)
        })?,
    )?;
    strict(lua, &scene, "scene field")?;
    env.set("scene", scene)
}

fn checked_name(name: &str) -> mlua::Result<()> {
    validate_entity_name("object", name)
        .map_err(|error| script_error("script.unknown_name", error.message))
}

fn add(state: &mut State, kind: &str, opts: &Table) -> mlua::Result<SceneOp> {
    let allowed = match kind {
        "light.small" => LIGHT_OPTIONS,
        "box" | "object" => OBJECT_OPTIONS,
        _ => return unknown("kind", kind, ["box", "object", "light.small"]),
    };
    options(opts, "option", allowed)?;
    let name: String = opts.raw_get("name")?;
    checked_name(&name)?;
    let place = opts
        .raw_get::<Option<AnyUserData>>("space")?
        .map(|s| s.borrow::<Space>().map(|s| *s))
        .transpose()?;
    let at = opts
        .raw_get::<Option<Table>>("at")?
        .map(point)
        .transpose()?;
    let on: Option<String> = opts.raw_get("on")?;

    if kind == "light.small" {
        let at = match (at, on) {
            (Some(at), None) => at,
            (None, Some(on)) if place.is_none() => state.top(&on)?,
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

    let size = point(opts.raw_get("size")?)?;
    if size.iter().any(|side| *side <= 0.0) {
        return Err(script_error(
            "script.run",
            "a box needs three positive sizes",
        ));
    }
    let yaw = opts.raw_get::<Option<f64>>("yaw")?.unwrap_or(0.0);
    let at = at.unwrap_or_default();
    let at = checked_point(place.map_or(at, |place| place.point(at)))?;
    let mut item = json!({
        "name": name, "size": size, "at": at,
        "yaw": finite(place.map_or(yaw, |place| place.angle(yaw)))?,
        "class": opts.raw_get::<Option<String>>("class")?.unwrap_or_else(|| "free".to_owned()),
        "size_reason": opts.raw_get::<Option<String>>("size_reason")?.unwrap_or_else(|| "scripted size".to_owned())
    });
    if let Some(on) = on {
        state.entity(&on)?;
        item["on"] = json!(on);
        item["at"] = json!([at[0], at[1]]);
        if at[2] != 0.0 {
            item["lift"] = json!(at[2]);
        }
    }
    for key in ["look", "hangs"] {
        if let Some(text) = opts.raw_get::<Option<String>>(key)? {
            item[key] = json!(text);
        }
    }
    Ok(SceneOp::Add {
        collection: "objects".to_owned(),
        item,
    })
}

fn set(state: &State, path: String, value: Value) -> mlua::Result<SceneOp> {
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
            let thing = state.entity(name)?;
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
    Ok(SceneOp::Set {
        path,
        value: from_lua(value, 0, &mut 0)?,
    })
}

fn from_lua(value: Value, depth: usize, visited: &mut usize) -> mlua::Result<Json> {
    *visited += 1;
    Work::Rows.check(*visited)?;
    match value {
        Value::Nil => Ok(Json::Null),
        Value::Boolean(value) => Ok(json!(value)),
        Value::Integer(value) => Ok(json!(value)),
        Value::Number(value) => Ok(json!(finite(value)?)),
        Value::String(value) => Ok(json!(value.to_str()?.as_ref())),
        Value::Table(table) if depth < 64 => {
            let mut array = BTreeMap::new();
            let mut map = serde_json::Map::new();
            for pair in table.pairs::<Value, Value>() {
                let (key, value) = pair?;
                let value = from_lua(value, depth + 1, visited)?;
                match key {
                    Value::Integer(key) if key > 0 => {
                        array.insert(key, value);
                    }
                    Value::String(key) => {
                        map.insert(key.to_str()?.to_owned(), value);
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
    Ok(match value {
        Json::Null => Value::Nil,
        Json::Bool(value) => Value::Boolean(*value),
        Json::Number(value) => Value::Number(value.as_f64().unwrap()),
        Json::String(text) => Value::String(lua.create_string(text)?),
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
    options(opts, "space option", SPACE_OPTIONS)?;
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
    })
}

impl UserData for Space {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("space", |_, this, opts: Table| {
            let mut nested = this.local(local(&opts)?);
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
    Work::Places.check(count)?;
    let table = lua.create_table_with_capacity(count, 0)?;
    for (index, mut place) in positions.enumerate() {
        place.at = checked_point(place.at)?;
        place.yaw = finite(place.yaw)?;
        table.raw_set(index + 1, place)?;
    }
    Ok(table)
}

fn install_places(lua: &Lua, env: &Table, state: Shared) -> mlua::Result<()> {
    env.set("space", lua.create_function(|_, opts: Table| local(&opts))?)?;
    env.set(
        "ring",
        lua.create_function(|lua, (radius, count, offset): (f64, usize, Option<f64>)| {
            let radius = finite(radius)?;
            places(
                lua,
                space::oval([radius; 2], count, finite(offset.unwrap_or(0.0))?),
                count,
            )
        })?,
    )?;
    env.set(
        "oval",
        lua.create_function(
            |lua, (x, y, count, offset): (f64, f64, usize, Option<f64>)| {
                places(
                    lua,
                    space::oval(
                        [finite(x)?, finite(y)?],
                        count,
                        finite(offset.unwrap_or(0.0))?,
                    ),
                    count,
                )
            },
        )?,
    )?;
    env.set(
        "row",
        lua.create_function(|lua, (count, step): (usize, f64)| {
            places(lua, space::grid(count, 1, finite(step)?, 0.0), count)
        })?,
    )?;
    env.set(
        "grid",
        lua.create_function(|lua, (cols, rows, dx, dy): (usize, usize, f64, f64)| {
            places(
                lua,
                space::grid(cols, rows, finite(dx)?, finite(dy)?),
                cols.saturating_mul(rows),
            )
        })?,
    )?;
    env.set(
        "along",
        lua.create_function(|lua, (from, to, count): (Table, Table, usize)| {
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
            let (space, length) =
                space::between(from.borrow::<Space>()?.at, to.borrow::<Space>()?.at);
            Ok((space, finite(length)?))
        })?,
    )?;
    env.set(
        "on_top_of",
        lua.create_function(move |_, which: Value| {
            let name = match which {
                Value::String(name) => name.to_str()?.to_owned(),
                Value::UserData(thing) => thing.borrow::<Thing>()?.name.clone(),
                _ => return Err(script_error("script.run", "give a thing or its name")),
            };
            Ok(Space::at(state.borrow_mut().top(&name)?))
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
        let edit = prepare_edit(&source(text), &scene, &Strikes::default(), true, false).unwrap();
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
        let edit = prepare_edit(&source(text), &scene, &Strikes::default(), true, false).unwrap();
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
}
