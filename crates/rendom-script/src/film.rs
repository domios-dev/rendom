use crate::Source;
use crate::vm::{Vm, Work, charge, current_line, diagnose, finite, refused, strict};
use mlua::{AnyUserData, Function, Lua, Table, UserData, UserDataFields, UserDataMethods, Value};
use rendom_act::{Play, Span};
use rendom_core::{Digest, Error, Name, Place, Tick, When, random};
use rendom_scene::{Act, Deed, Goal};
use std::cell::{Cell, RefCell};

/// Execute one film script after the scene's authored acts.
pub fn film_script(source: &Source<'_>, play: &mut Play<'_>) -> Result<(), Error> {
    Vm::new(false)?.film_script(source, play)
}

impl Vm {
    /// Add a script's acts and sampled channels to a performance in declaration order.
    /// Discard the unfinished performance if this returns an error.
    pub fn film_script(&self, source: &Source<'_>, play: &mut Play<'_>) -> Result<(), Error> {
        let seed = play.scene().seed;
        let play = RefCell::new(play);
        let declarations = Cell::new(0);
        let track_seed = Cell::new(0);
        let act_prefix = format!(
            "script_{}",
            &Digest::of(source.file.as_bytes()).to_string()[..16]
        );
        self.run(source, |lua, env, scope| {
            let play = &play;
            let file = source.file;
            let declarations = &declarations;
            let act_prefix = &act_prefix;
            let track_seed = &track_seed;
            let host = lua.create_table()?;
            host.raw_set(
                "place",
                scope.create_function(move |lua, (thing, seconds): (AnyUserData, f64)| {
                    let name = thing.borrow::<Thing>()?.0.clone();
                    let tick = Tick::from_seconds(finite(seconds)?);
                    let world = play
                        .try_borrow_mut()
                        .map_err(|_| in_track())?
                        .place_of_at(&name, tick, &location(lua, file))
                        .map_err(mlua::Error::external)?;
                    let place = lua.create_table()?;
                    place.raw_set("middle", lua.create_sequence_from(world.middle)?)?;
                    place.raw_set("size", lua.create_sequence_from(world.size)?)?;
                    strict(lua, &place, "place field")?;
                    Ok(place)
                })?,
            )?;
            host.raw_set(
                "walk_to",
                scope.create_function(
                    move |lua, (actor, to, opts): (AnyUserData, Value, Option<Table>)| {
                        let opts = opts.unwrap_or(lua.create_table()?);
                        options(&opts, "walk_to", &["name", "from", "stop", "pace", "by"])?;
                        let to = goal(lua, to)?;
                        let mut by = Vec::new();
                        if let Some(path) = opts.raw_get::<Option<Table>>("by")? {
                            let count = path.raw_len();
                            Work::Places.charge(lua, count)?;
                            sequence(lua, &path, count)?;
                            for i in 1..=count {
                                by.push(goal(lua, path.raw_get(i)?)?);
                            }
                        }
                        let stop = optional_number(&opts, "stop")?.unwrap_or(0.0);
                        let pace = optional_number(&opts, "pace")?;
                        let deed = Deed::WalkTo { to, by, stop, pace };
                        let act = act(&opts, &actor, deed, declarations, act_prefix)?;
                        let span = play
                            .try_borrow_mut()
                            .map_err(|_| in_track())?
                            .act(act, &location(lua, file))
                            .map_err(mlua::Error::external)?;
                        span_table(lua, span)
                    },
                )?,
            )?;
            host.raw_set(
                "stand",
                scope.create_function(
                    move |lua, (actor, opts): (AnyUserData, Option<Table>)| {
                        let opts = opts.unwrap_or(lua.create_table()?);
                        options(&opts, "stand", &["name", "from", "at", "face"])?;
                        let at = opts
                            .raw_get::<Option<Value>>("at")?
                            .map(|value| goal(lua, value))
                            .transpose()?;
                        let face = opts
                            .raw_get::<Option<Value>>("face")?
                            .map(|value| goal(lua, value))
                            .transpose()?;
                        let act = act(
                            &opts,
                            &actor,
                            Deed::Stand { at, face },
                            declarations,
                            act_prefix,
                        )?;
                        let span = play
                            .try_borrow_mut()
                            .map_err(|_| in_track())?
                            .act(act, &location(lua, file))
                            .map_err(mlua::Error::external)?;
                        span_table(lua, span)
                    },
                )?,
            )?;
            for word in ["actor", "thing"] {
                let host = host.clone();
                env.raw_set(
                    word,
                    scope.create_function(move |lua, name: String| {
                        let play = play.try_borrow().map_err(|_| in_track())?;
                        let name = Name::new(&name).map_err(mlua::Error::external)?;
                        let objects = &play.scene().objects;
                        if !objects.iter().any(|object| object.name == name) {
                            let nearest = rendom_layout::nearest_names(
                                name.as_str(),
                                objects.iter().map(|object| object.name.as_str()),
                                5,
                            );
                            return Err(fault(
                                "script.unknown_name",
                                format!(
                                    "unknown {word} {name:?}. Nearby names are {}.",
                                    nearest.join(", ")
                                ),
                            ));
                        }
                        let handle = lua.create_userdata(Thing(name, word == "actor"))?;
                        handle.set_user_value(host.clone())?;
                        Ok(handle)
                    })?,
                )?;
            }
            env.raw_set(
                "track",
                scope.create_function(
                    move |lua, (key, function, opts): (String, Function, Option<Table>)| {
                        let steps = if let Some(opts) = opts {
                            options(&opts, "track", &["steps"])?;
                            opts.raw_get::<Option<bool>>("steps")?.unwrap_or(false)
                        } else {
                            false
                        };
                        let name = Name::new(&key).map_err(mlua::Error::external)?;
                        let before = track_seed.replace(key_words(key.as_bytes())[0]);
                        let mut count = 0;
                        let result = play.try_borrow_mut().map_err(|_| in_track())?.channel_at(
                            name,
                            steps,
                            |tick| {
                                count += 1;
                                let sample = || -> mlua::Result<f32> {
                                    Work::Rows.check(count)?;
                                    charge(lua, 1)?;
                                    number(function.call::<Value>(tick.seconds())?).and_then(scalar)
                                };
                                sample().map_err(|error| {
                                    diagnose(source, &error, current_line(lua).unwrap_or(1))
                                })
                            },
                            &location(lua, file),
                        );
                        track_seed.set(before);
                        result.map_err(mlua::Error::external)
                    },
                )?,
            )?;
            env.raw_set(
                "rand",
                lua.create_function(move |lua, key: mlua::String| {
                    let bytes = key.as_bytes();
                    Work::FileBytes.check(bytes.len())?;
                    charge(lua, 1 + bytes.len() / 64)?;
                    Ok(random::unit(random::of_sample(
                        seed,
                        0,
                        key_words(&bytes),
                        0,
                        0,
                    )))
                })?,
            )?;
            env.raw_set(
                "wobble",
                scope.create_function(move |_, x: f64| {
                    let x = finite(x)?;
                    let whole = libm::floor(x);
                    let t = x - whole;
                    let bits = if whole == 0.0 { 0 } else { whole.to_bits() };
                    let value = |bits: u64| {
                        let pixel = [bits as u32, (bits >> 32) as u32];
                        f64::from(random::unit(random::of_sample(
                            seed,
                            0,
                            pixel,
                            track_seed.get(),
                            1,
                        ))) * 2.0
                            - 1.0
                    };
                    let a = value(bits);
                    let b = value((whole + 1.0).to_bits());
                    Ok(a + (b - a) * (t * t * (3.0 - 2.0 * t)))
                })?,
            )?;
            Ok(())
        })
        .map_err(film_guide)?;
        Ok(())
    }
}

struct Thing(Name, bool);

impl UserData for Thing {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_field_method_get("name", |_, thing| Ok(thing.0.as_str().to_owned()));
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_function("place", |_, (thing, at): (AnyUserData, f64)| {
            let host = thing.user_value::<Table>()?;
            host.raw_get::<Function>("place")?
                .call::<Table>((thing, at))
        });
        methods.add_function(
            "walk_to",
            |_, (actor, to, opts): (AnyUserData, Value, Option<Table>)| {
                actor_method(&actor, "walk_to")?.call::<Table>((actor, to, opts))
            },
        );
        methods.add_function("stand", |_, (actor, opts): (AnyUserData, Option<Table>)| {
            actor_method(&actor, "stand")?.call::<Table>((actor, opts))
        });
        for word in ["look_at", "play"] {
            methods.add_method(word, move |_, _, _: mlua::MultiValue| {
                Err::<(), _>(fault(
                    "scene.not_yet",
                    format!("{word} is not available in film scripts yet"),
                ))
            });
        }
        methods.add_meta_method(mlua::MetaMethod::Index, |_, _, key: String| {
            Err::<Value, _>(fault(
                "script.unknown_name",
                format!(
                    "unknown thing field {key:?}. Use name, place, walk_to, stand, look_at or play."
                ),
            ))
        });
    }
}

fn actor_method(actor: &AnyUserData, method: &str) -> mlua::Result<Function> {
    if !actor.borrow::<Thing>()?.1 {
        return Err(fault("script.run", "use actor to give a thing an act"));
    }
    actor.user_value::<Table>()?.raw_get(method)
}

fn act(
    options: &Table,
    actor: &AnyUserData,
    deed: Deed,
    declarations: &Cell<usize>,
    prefix: &str,
) -> mlua::Result<Act> {
    let count = declarations.get() + 1;
    Work::Rows.check(count)?;
    declarations.set(count);
    let name = options
        .raw_get::<Option<String>>("name")?
        .unwrap_or_else(|| format!("{prefix}_{count}"));
    let from = match options.raw_get::<Value>("from")? {
        Value::Nil => When::tick(Tick(0)),
        Value::String(name) => When::parse(&name.to_str()?).map_err(mlua::Error::external)?,
        value => When::tick(Tick::from_seconds(number(value)?)),
    };
    Ok(Act {
        name: Name::new(&name).map_err(mlua::Error::external)?,
        who: actor.borrow::<Thing>()?.0.clone(),
        from,
        deed,
    })
}

fn span_table(lua: &Lua, span: Span) -> mlua::Result<Table> {
    let table = lua.create_table()?;
    table.raw_set("starts", span.starts.seconds())?;
    table.raw_set("ends", span.ends.seconds())?;
    strict(lua, &table, "span field")?;
    Ok(table)
}

fn goal(lua: &Lua, value: Value) -> mlua::Result<Goal> {
    match value {
        Value::String(name) => Name::new(&name.to_str()?)
            .map(Goal::Thing)
            .map_err(mlua::Error::external),
        Value::UserData(thing) => Ok(Goal::Thing(thing.borrow::<Thing>()?.0.clone())),
        Value::Table(point) => {
            sequence(lua, &point, 3)?;
            Ok(Goal::Place([
                scalar(number(point.raw_get(1)?)?)?,
                scalar(number(point.raw_get(2)?)?)?,
                scalar(number(point.raw_get(3)?)?)?,
            ]))
        }
        _ => Err(fault(
            "script.run",
            "give a thing, its name, or a point {x,y,z}",
        )),
    }
}

fn sequence(lua: &Lua, table: &Table, len: usize) -> mlua::Result<()> {
    for pair in table.pairs::<Value, Value>() {
        charge(lua, 1)?;
        match pair?.0 {
            Value::Integer(i) if i > 0 && (i as usize) <= len => {}
            _ => return Err(fault("script.run", format!("give a list of {len} values"))),
        }
    }
    if table.raw_len() != len {
        return Err(fault("script.run", format!("give a list of {len} values")));
    }
    Ok(())
}

fn options(table: &Table, deed: &str, known: &[&str]) -> mlua::Result<()> {
    for pair in table.pairs::<String, Value>() {
        let (key, _) = pair?;
        if !known.contains(&key.as_str()) {
            return Err(fault(
                "script.unknown_name",
                format!("{deed} has no option {key:?}. Use {}.", known.join(", ")),
            ));
        }
    }
    Ok(())
}

fn optional_number(table: &Table, key: &str) -> mlua::Result<Option<f32>> {
    table
        .raw_get::<Option<Value>>(key)?
        .map(|value| number(value).and_then(scalar))
        .transpose()
}

fn number(value: Value) -> mlua::Result<f64> {
    match value {
        Value::Number(number) => finite(number),
        Value::Integer(number) => Ok(number as f64),
        _ => Err(fault("script.run", "give a number")),
    }
}

fn scalar(value: f64) -> mlua::Result<f32> {
    let value = value as f32;
    finite(f64::from(value))?;
    Ok(value)
}

fn key_words(key: &[u8]) -> [u32; 2] {
    let digest = Digest::of(key).0;
    [
        u32::from_le_bytes(digest[..4].try_into().unwrap()),
        u32::from_le_bytes(digest[4..8].try_into().unwrap()),
    ]
}

fn location(lua: &Lua, file: &str) -> Place {
    Place {
        file: file.into(),
        line: current_line(lua)
            .unwrap_or(1)
            .try_into()
            .unwrap_or(u32::MAX),
    }
}

fn fault(code: &str, message: impl Into<String>) -> mlua::Error {
    mlua::Error::external(refused(code, message))
}

fn film_guide(mut error: Error) -> Error {
    if error.next == "rendom guide script" {
        error.next = "rendom guide film-scripts".into();
    } else if error.code == "clock.unknown_strike" {
        error.next =
            "use a clock strike, or declare the act first and use its starts or ends".into();
    } else if error.next == "give each layer one writer at each tick" {
        error.next =
            "start the next act at the previous act's ends, or change its from time".into();
    }
    error.more = error.more.into_iter().map(film_guide).collect();
    error
}

fn in_track() -> mlua::Error {
    fault(
        "script.run",
        "declare acts and read places before sampling a track",
    )
}

#[cfg(test)]
#[path = "film_tests.rs"]
mod tests;
