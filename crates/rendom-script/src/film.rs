use crate::vm::{Vm, Work, charge, current_line, diagnose, finite, refused, strict};
use crate::{Source, thing};
use mlua::{Function, LightUserData, Lua, Table, Value};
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
        self.named_film_script(source, None, play)
    }

    /// Direct a scene declaration with its authored script name as the prefix for unnamed acts.
    pub fn named_film_script(
        &self,
        source: &Source<'_>,
        script: Option<&Name>,
        play: &mut Play<'_>,
    ) -> Result<(), Error> {
        let seed = play.scene().seed;
        let end = play.end();
        let play = RefCell::new(play);
        let declarations = Cell::new(0);
        let track_seed = Cell::new(0);
        let act_prefix = match script {
            Some(name) if name.as_str().contains(['.', '/']) => format!(
                "script_{}_{}",
                name.as_str().replace(['.', '/'], "_"),
                &Digest::of(name.as_str().as_bytes()).to_string()[..16],
            ),
            Some(name) => format!("script_{name}"),
            None => format!(
                "script_{}",
                &Digest::of(source.file.as_bytes()).to_string()[..16]
            ),
        };
        self.run(source, |lua, env, scope| {
            let play = &play;
            let file = source.file;
            let declarations = &declarations;
            let act_prefix = &act_prefix;
            let track_seed = &track_seed;
            let host = lua.create_table()?;
            let things = lua.create_table()?;
            let places = things.clone();
            host.raw_set(
                "place",
                scope.create_function(move |lua, (thing, seconds): (LightUserData, f64)| {
                    let name = name_of(&places, thing)?;
                    let tick = Tick::from_seconds(finite(seconds)?);
                    if !(0.0..end.seconds()).contains(&seconds) || tick >= end {
                        return Err(fault("perform.outside", format!("the film has no place at {seconds} s")));
                    }
                    let mut play = play.try_borrow_mut().map_err(|_| in_track())?;
                    charge(lua, 64 + play.act_work())?;
                    let world = play.place_of_at(&name, tick, &location(lua, file))
                        .map_err(mlua::Error::external)?;
                    let place = lua.create_table()?;
                    place.raw_set("middle", lua.create_sequence_from(world.middle)?)?;
                    place.raw_set("size", lua.create_sequence_from(world.size)?)?;
                    strict(lua, &place, "place field")?;
                    Ok(place)
                })?,
            )?;
            let walkers = things.clone();
            host.raw_set(
                "walk_to",
                scope.create_function(
                    move |lua, (actor, to, opts): (LightUserData, Value, Option<Table>)| {
                        let opts = opts.unwrap_or(lua.create_table()?);
                        options(
                            &opts,
                            "walk_to",
                            &[
                                "name",
                                "from",
                                "stop",
                                "pace",
                                "by",
                                "stride",
                                "cadence",
                                "crouch",
                                "turn_rate",
                                "body_lead",
                                "reaim_limit",
                                "toe_clearance",
                            ],
                        )?;
                        let to = goal(lua, &walkers, to)?;
                        let mut by = Vec::new();
                        if let Some(path) = opts.raw_get::<Option<Table>>("by")? {
                            let count = path.raw_len();
                            Work::Places.charge(lua, count)?;
                            sequence(lua, &path, count)?;
                            for i in 1..=count {
                                by.push(goal(lua, &walkers, path.raw_get(i)?)?);
                            }
                        }
                        let stop = optional_number(&opts, "stop")?.unwrap_or(0.0);
                        let pace = optional_number(&opts, "pace")?;
                        let defaults = rendom_scene::WalkKnobs::default();
                        let knobs = rendom_scene::WalkKnobs {
                            stride: optional_number(&opts, "stride")?,
                            cadence: optional_number(&opts, "cadence")?,
                            crouch: optional_number(&opts, "crouch")?,
                            turn_rate: optional_number(&opts, "turn_rate")?
                                .unwrap_or(defaults.turn_rate),
                            body_lead: optional_number(&opts, "body_lead")?
                                .unwrap_or(defaults.body_lead),
                            reaim_limit: optional_number(&opts, "reaim_limit")?
                                .unwrap_or(defaults.reaim_limit),
                            toe_clearance: optional_number(&opts, "toe_clearance")?
                                .unwrap_or(defaults.toe_clearance),
                        };
                        knobs.check().map_err(mlua::Error::external)?;
                        let play = &mut *play.try_borrow_mut().map_err(|_| in_track())?;
                        charge(lua, play.act_work().saturating_mul(1 + by.len()))?;
                        let deed = Deed::WalkTo {
                            to,
                            by,
                            stop,
                            pace,
                            stride: knobs.stride,
                            cadence: knobs.cadence,
                            crouch: knobs.crouch,
                            turn_rate: knobs.turn_rate,
                            body_lead: knobs.body_lead,
                            reaim_limit: knobs.reaim_limit,
                            toe_clearance: knobs.toe_clearance,
                        };
                        let act = act(&opts, name_of(&walkers, actor)?, deed, declarations, act_prefix)?;
                        let span = play.act(act, &location(lua, file))
                            .map_err(mlua::Error::external)?;
                        span_table(lua, span)
                    },
                )?,
            )?;
            let standers = things.clone();
            host.raw_set(
                "stand",
                scope.create_function(
                    move |lua, (actor, opts): (LightUserData, Option<Table>)| {
                        let opts = opts.unwrap_or(lua.create_table()?);
                        options(&opts, "stand", &["name", "from", "at", "face"])?;
                        let at = opts
                            .raw_get::<Option<Value>>("at")?
                            .map(|value| goal(lua, &standers, value))
                            .transpose()?;
                        let face = opts
                            .raw_get::<Option<Value>>("face")?
                            .map(|value| goal(lua, &standers, value))
                            .transpose()?;
                        let play = &mut *play.try_borrow_mut().map_err(|_| in_track())?;
                        charge(lua, play.act_work())?;
                        let act = act(
                            &opts,
                            name_of(&standers, actor)?,
                            Deed::Stand { at, face },
                            declarations,
                            act_prefix,
                        )?;
                        let span = play.act(act, &location(lua, file))
                            .map_err(mlua::Error::external)?;
                        span_table(lua, span)
                    },
                )?,
            )?;
            let gaze_targets = things.clone();
            host.raw_set(
                "look_at",
                scope.create_function(
                    move |lua, (actor, target, opts): (LightUserData, Value, Option<Table>)| {
                        let opts = opts.unwrap_or(lua.create_table()?);
                        options(&opts, "look_at", &["name", "from", "lasts", "share"])?;
                        let deed = Deed::LookAt {
                            at: goal(lua, &gaze_targets, target)?,
                            lasts: optional_number(&opts, "lasts")?,
                            share: optional_number(&opts, "share")?.unwrap_or(1.0),
                        };
                        let play = &mut *play.try_borrow_mut().map_err(|_| in_track())?;
                        charge(lua, play.act_work())?;
                        let act = act(
                            &opts,
                            name_of(&gaze_targets, actor)?,
                            deed,
                            declarations,
                            act_prefix,
                        )?;
                        let span = play.act(act, &location(lua, file)).map_err(mlua::Error::external)?;
                        span_table(lua, span)
                    },
                )?,
            )?;
            let players = things.clone();
            host.raw_set("play", scope.create_function(
                move |lua, (actor, clip, opts): (LightUserData, String, Option<Table>)| {
                    let opts = opts.unwrap_or(lua.create_table()?);
                    options(&opts, "play", &["name", "from", "lasts", "blend"])?;
                    let deed = Deed::Play {
                        clip,
                        lasts: optional_number(&opts, "lasts")?,
                        blend: optional_number(&opts, "blend")?.unwrap_or(0.25),
                    };
                    let play = &mut *play.try_borrow_mut().map_err(|_| in_track())?;
                    charge(lua, play.act_work())?;
                    let act = act(&opts, name_of(&players, actor)?, deed, declarations, act_prefix)?;
                    let span = play.act(act, &location(lua, file)).map_err(mlua::Error::external)?;
                    span_table(lua, span)
                }
            )?)?;
            let fields = lua.create_table()?;
            let names = things.clone();
            fields.raw_set("__index", lua.create_function(move |_, (handle, key): (LightUserData, String)| {
                let name = thing::name(&names, handle)?;
                if key == "name" {
                    Ok(Value::String(name))
                } else {
                    host.raw_get::<Option<Value>>(key.as_str())?.ok_or_else(|| fault(
                        "script.unknown_name",
                        format!("unknown thing field {key:?}. Use name, place, walk_to, stand, look_at or play."),
                    ))
                }
            })?)?;
            fields.set_readonly(true);
            lua.set_type_metatable::<LightUserData>(Some(fields));
            for word in ["actor", "thing"] {
                let names = things.clone();
                env.raw_set(word, scope.create_function(move |lua, name: String| {
                    let play = play.try_borrow().map_err(|_| in_track())?;
                    let objects = &play.scene().objects;
                    charge(lua, objects.len().max(1))?;
                    if !objects.iter().any(|object| object.name.as_str() == name) {
                        let nearest = rendom_layout::nearest_names(
                            &name, objects.iter().map(|object| object.name.as_str()), 5,
                        );
                        return Err(fault("script.unknown_name", format!(
                            "unknown {word} {name:?}. Nearby names are {}.", nearest.join(", ")
                        )));
                    }
                    thing::handle(&names, &name)
                })?)?;
            }
            env.raw_set(
                "track",
                scope.create_function(
                    move |lua, (key, function, opts): (String, Function, Option<Table>)| {
                        let steps = if let Some(opts) = opts {
                            options(&opts, "track", &["steps"])?;
                            match opts.raw_get("steps")? {
                                Value::Nil => false,
                                Value::Boolean(steps) => steps,
                                _ => return Err(fault("script.run", "give steps as true or false")),
                            }
                        } else {
                            false
                        };
                        let name = Name::new(&key).map_err(mlua::Error::external)?;
                        let place = location(lua, file);
                        let mut play = play.try_borrow_mut().map_err(|_| in_track())?;
                        charge(lua, play.act_work())?;
                        let check = track_check(play.scene(), &name).map_err(mlua::Error::external)?;
                        let before = track_seed.replace(key_words(key.as_bytes())[0]);
                        let result = sample_track(lua, source, &mut play, name, steps, function, &place, check);
                        track_seed.set(before);
                        result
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

enum TrackCheck {
    Look(Name, rendom_scene::Look),
    Knob(rendom_core::Knob),
    Number,
}

impl TrackCheck {
    fn range(&self, channel: &Name, low: f32, high: f32) -> Result<(), Error> {
        for value in [low, high] {
            match self {
                Self::Look(name, look) => {
                    rendom_look::look_block(name, look, &[(channel.clone(), value)].into())?;
                }
                Self::Knob(knob) => {
                    knob.setting(Some(rendom_core::Setting::Number(value)))?;
                }
                Self::Number => {}
            }
        }
        Ok(())
    }
}

fn track_check(scene: &rendom_scene::Scene, channel: &Name) -> Result<TrackCheck, Error> {
    if scene.tracks.contains_key(channel) {
        return Ok(TrackCheck::Number);
    }
    let own = |name: &Name| {
        channel
            .as_str()
            .strip_prefix(name.as_str())?
            .strip_prefix('.')
    };
    let unknown = |what: &str, name: &str, candidates: Vec<&str>| {
        let near = rendom_layout::nearest_names(name, candidates.into_iter(), 5);
        let hint = if near.is_empty() {
            "There are no such channels here.".into()
        } else {
            format!("Nearby names are {}.", near.join(", "))
        };
        refused(
            "script.unknown_name",
            format!("unknown {what} {name:?}. {hint}"),
        )
    };
    if let Some((name, look, field)) = scene
        .looks
        .iter()
        .filter_map(|(name, look)| own(name).map(|field| (name, look, field)))
        .max_by_key(|(name, _, _)| name.as_str().len())
    {
        let knobs = rendom_look::knobs(look.kind.as_str());
        if knobs.iter().any(|knob| knob.name.as_ref() == field)
            || look.values.keys().any(|key| key.as_str() == field)
        {
            return Ok(TrackCheck::Look(name.clone(), look.clone()));
        }
        return Err(unknown(
            "look value",
            field,
            knobs.iter().map(|knob| knob.name.as_ref()).collect(),
        ));
    }
    if let Some((object, field)) = scene
        .objects
        .iter()
        .filter_map(|object| own(&object.name).map(|field| (object, field)))
        .max_by_key(|(object, _)| object.name.as_str().len())
    {
        if let Some((shape, _)) = scene.shape_of(object, &Default::default())? {
            let names = shape.values.iter().map(|knob| knob.name.as_ref()).collect();
            let found = shape.values.iter().find(|knob| knob.name.as_ref() == field);
            return found
                .cloned()
                .map(TrackCheck::Knob)
                .ok_or_else(|| unknown("field value", field, names));
        }
        if let rendom_scene::Build::Mesh { ik, layers, .. } = &object.build {
            const MOTION: &[&str] = &["clip", "time", "pace", "phase"];
            const GOAL: &[&str] = &["x", "y", "z", "weight", "pole.x", "pole.y", "pole.z"];
            if MOTION.contains(&field) {
                return Ok(TrackCheck::Number);
            }
            if let Some(field) = field.strip_prefix("layer.") {
                let (name, value) = field.rsplit_once('.').unwrap_or((field, ""));
                if !layers.iter().any(|layer| layer.name.as_str() == name) {
                    return Err(unknown(
                        "layer",
                        name,
                        layers.iter().map(|layer| layer.name.as_str()).collect(),
                    ));
                }
                return if value == "weight" {
                    Ok(TrackCheck::Number)
                } else {
                    Err(unknown("layer value", value, vec!["weight"]))
                };
            }
            if let Some(goal) = field.strip_prefix("ik.") {
                for limb in ik {
                    if let Some(axis) = goal
                        .strip_prefix(limb.name.as_str())
                        .and_then(|part| part.strip_prefix('.'))
                    {
                        return if GOAL.contains(&axis) {
                            Ok(TrackCheck::Number)
                        } else {
                            Err(unknown("limb value", axis, GOAL.to_vec()))
                        };
                    }
                }
                return Err(unknown(
                    "limb",
                    goal,
                    ik.iter().map(|limb| limb.name.as_str()).collect(),
                ));
            }
            return Err(unknown("thing value", field, MOTION.to_vec()));
        }
        return Err(refused(
            "script.unknown_name",
            format!(
                "unknown thing value {field:?}. {} has no such channels.",
                object.name
            ),
        ));
    }
    if let Some(field) = channel.as_str().strip_prefix("picture.")
        && let Some(picture) = scene.film.picture.as_deref()
    {
        if let Some(style) = rendom_look::styles::STYLES
            .iter()
            .find(|style| style.name == picture)
        {
            return style
                .knobs
                .iter()
                .find(|knob| knob.name.as_ref() == field)
                .cloned()
                .map(TrackCheck::Knob)
                .ok_or_else(|| {
                    unknown(
                        "picture value",
                        field,
                        style.knobs.iter().map(|knob| knob.name.as_ref()).collect(),
                    )
                });
        }
        if scene.film.picture_file().is_some()
            && scene
                .film
                .picture_values
                .keys()
                .any(|name| name.as_str() == field)
        {
            return Ok(TrackCheck::Number);
        }
    }
    let names = scene
        .looks
        .keys()
        .map(Name::as_str)
        .chain(scene.objects.iter().map(|object| object.name.as_str()))
        .chain(scene.tracks.keys().map(Name::as_str))
        .collect();
    Err(unknown(
        "track target",
        channel.as_str().split('.').next().unwrap_or_default(),
        names,
    ))
}

fn sample_track(
    lua: &Lua,
    source: &Source<'_>,
    play: &mut Play<'_>,
    name: Name,
    steps: bool,
    function: Function,
    place: &Place,
    check: TrackCheck,
) -> mlua::Result<()> {
    let sample = |tick: Tick| -> Result<f32, Error> {
        charge(lua, 1)
            .and_then(|_| number(function.call::<Value>(tick.seconds())?))
            .and_then(scalar)
            .map_err(|error| diagnose(source, &error, current_line(lua).unwrap_or(1)))
    };
    let mut count = 0usize;
    let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut probes = [None; 4];
    play.channel_at(
        name.clone(),
        steps,
        |tick| {
            count += 1;
            Work::Rows
                .check(count)
                .map_err(|error| diagnose(source, &error, place.line as usize))?;
            let value = sample(tick)?;
            low = low.min(value);
            high = high.max(value);
            if count <= 2 {
                probes[count - 1] = Some((tick, value));
            } else if count.is_power_of_two() {
                probes[2] = Some((tick, value));
            }
            probes[3] = Some((tick, value));
            Ok(value)
        },
        place,
    )
    .map_err(mlua::Error::external)?;
    if count != 0 {
        check
            .range(&name, low, high)
            .map_err(|error| mlua::Error::external(error.at(&place.file, place.line)))?;
    }
    for (tick, value) in probes.into_iter().rev().flatten() {
        let again = sample(tick).map_err(mlua::Error::external)?;
        if again.to_bits() != value.to_bits() {
            return Err(fault(
                "script.track_memory",
                format!(
                    "track {name} gave {value} at {:.3} s and later gave {again} at the same time",
                    tick.seconds(),
                ),
            ));
        }
    }
    Ok(())
}

fn name_of(names: &Table, handle: LightUserData) -> mlua::Result<Name> {
    Name::new(&thing::name(names, handle)?.to_str()?).map_err(mlua::Error::external)
}

fn act(
    options: &Table,
    who: Name,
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
        who,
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

fn goal(lua: &Lua, names: &Table, value: Value) -> mlua::Result<Goal> {
    match value {
        Value::String(name) => Name::new(&name.to_str()?)
            .map(Goal::Thing)
            .map_err(mlua::Error::external),
        Value::LightUserData(thing) => Ok(Goal::Thing(name_of(names, thing)?)),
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
