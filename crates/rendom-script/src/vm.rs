use crate::Source;
use mlua::{ChunkMode, Compiler, Function, Lua, MultiValue, Scope, Table, Value, VmState};
use rendom_core::{Error, Failure};
use std::cell::Cell;
use std::rc::Rc;
use std::time::{Duration, Instant};

/// Twenty times the 655,201 checkpoints measured by the one-minute film stub.
const CHECKPOINTS: u64 = 13_104_020;
const MEMORY: usize = 256 * 1024 * 1024;
const NATIVE_STRING_BYTES: usize = 1024 * 1024;
const STRANGER_TIME: Duration = Duration::from_secs(10);
const CHUNK: &str = "rendom-script";
const NEXT: &str = "rendom guide script";
const BASE: &[&str] = &[
    "assert", "error", "ipairs", "pairs", "select", "string", "table", "tonumber", "type",
];

#[derive(Clone, Copy)]
pub(crate) struct Limits {
    steps: u64,
    memory: usize,
    wall: Option<Duration>,
}

impl Limits {
    pub(crate) fn for_run(stranger: bool) -> Self {
        Self::new(CHECKPOINTS, stranger)
    }

    fn new(steps: u64, stranger: bool) -> Self {
        Self {
            steps,
            memory: MEMORY,
            wall: stranger.then_some(STRANGER_TIME),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Work {
    Rows,
    Places,
    Files,
    FileBytes,
}

impl Work {
    pub(crate) const fn limit(self) -> usize {
        match self {
            Self::Rows | Self::Places => 1_000_000,
            Self::Files => 1_000,
            Self::FileBytes => 64 * 1024 * 1024,
        }
    }

    fn unit(self) -> &'static str {
        match self {
            Self::Rows => "rows",
            Self::Places => "places",
            Self::Files => "files",
            Self::FileBytes => "bytes of a file",
        }
    }

    pub(crate) fn check(self, amount: usize) -> mlua::Result<()> {
        if amount <= self.limit() {
            return Ok(());
        }
        Err(mlua::Error::external(refused(
            "script.too_much",
            format!(
                "one call asked for {amount} {}. The limit is {}.",
                self.unit(),
                self.limit()
            ),
        )))
    }

    pub(crate) fn charge(self, lua: &Lua, amount: usize) -> mlua::Result<()> {
        self.check(amount)?;
        charge(lua, amount)
    }
}

struct Budget {
    steps: Rc<Cell<u64>>,
    limits: Limits,
    started: Instant,
}

pub(crate) fn charge(lua: &Lua, amount: usize) -> mlua::Result<()> {
    let budget = lua.app_data_ref::<Budget>().expect("script budget");
    let counted = budget.steps.get().saturating_add(amount as u64);
    budget.steps.set(counted);
    if counted > budget.limits.steps {
        return Err(mlua::Error::external(refused(
            "script.too_long",
            "the script reached its step limit",
        )));
    }
    if budget
        .limits
        .wall
        .is_some_and(|wall| budget.started.elapsed() >= wall)
    {
        return Err(mlua::Error::external(refused(
            "script.too_long",
            "the script reached its time limit",
        )));
    }
    Ok(())
}

pub(crate) fn refused(code: &str, message: impl Into<String>) -> Error {
    Error::new(Failure::Refused, code, message, NEXT)
}

#[cfg(test)]
fn check_repeat(
    source: &Source<'_>,
    mut produce: impl FnMut() -> Result<Vec<u8>, Error>,
) -> Result<(), Error> {
    let first = produce()?;
    let second = produce()?;
    if first != second {
        return Err(refused(
            "script.not_same_twice",
            "two runs of the script produced different bytes",
        )
        .at(source.file, 1));
    }
    Ok(())
}

pub(crate) fn current_line(lua: &Lua) -> Option<usize> {
    (0..)
        .map_while(|level| lua.inspect_stack(level, |frame| frame.current_line()))
        .flatten()
        .find(|&line| line > 0)
}

/// A bounded Luau machine. Each source gets its own environment and budget.
pub struct Vm {
    lua: Lua,
    limits: Limits,
}

impl Vm {
    pub fn new(untrusted: bool) -> Result<Self, Error> {
        Self::with_limits(Limits::for_run(untrusted))
    }

    #[cfg(test)]
    pub(crate) fn checkpoints(&self) -> u64 {
        self.lua.app_data_ref::<Budget>().unwrap().steps.get()
    }

    fn with_limits(limits: Limits) -> Result<Self, Error> {
        let lua = Lua::new();
        let init = || -> mlua::Result<()> {
            lua.set_memory_limit(limits.memory)?;
            limit_libraries(&lua)?;
            lua.sandbox(true)?;
            Ok(())
        };
        init().map_err(|error| refused("script.run", error.to_string()))?;
        Ok(Self { lua, limits })
    }

    pub(crate) fn run<'env>(
        &self,
        source: &Source<'_>,
        install: impl for<'scope> FnOnce(&Lua, &Table, &'scope Scope<'scope, 'env>) -> mlua::Result<()>,
    ) -> Result<u64, Error> {
        if source.api != 1 {
            return Err(refused(
                "script.api",
                format!("script API {} is unavailable; use API 1", source.api),
            )
            .at(source.file, 1));
        }
        Work::FileBytes
            .check(source.text.len())
            .map_err(|error| diagnose(source, &error, 1))?;
        Work::Files
            .check(1)
            .map_err(|error| diagnose(source, &error, 1))?;

        let lua = &self.lua;
        let limits = self.limits;
        let started = Instant::now();
        let steps = Rc::new(Cell::new(0));
        let line = Rc::new(Cell::new(1));
        let result = lua.scope(|scope| {
            lua.set_app_data(Budget {
                steps: steps.clone(),
                limits,
                started,
            });
            let env = lua.create_table()?;
            for name in BASE {
                env.raw_set(*name, lua.globals().get::<Value>(*name)?)?;
            }
            env.raw_set("math", math(&lua)?)?;
            install(lua, &env, scope)?;
            strict(&lua, &env, "global name")?;
            let globals = lua.create_table()?;
            let meta = lua.create_table()?;
            meta.raw_set("__index", env)?;
            meta.raw_set(
                "__newindex",
                lua.create_function(|_, _: MultiValue| {
                    Err::<(), _>(mlua::Error::external(refused(
                        "script.run",
                        "write local before assigning a new name or declaring a function",
                    )))
                })?,
            )?;
            globals.set_metatable(Some(meta))?;

            lua.set_interrupt({
                let line = line.clone();
                move |lua| {
                    if let Some(here) = current_line(lua) {
                        line.set(here);
                    }
                    charge(lua, 1)?;
                    Ok(VmState::Continue)
                }
            });
            lua.load(source.text)
                .set_name(format!("@{CHUNK}"))
                .set_mode(ChunkMode::Text)
                .set_environment(globals)
                .set_compiler(Compiler::new().set_optimization_level(0))
                .exec()?;
            if limits.wall.is_some_and(|wall| started.elapsed() >= wall) {
                return Err(mlua::Error::external(refused(
                    "script.too_long",
                    "the script reached its time limit",
                )));
            }
            Ok(())
        });
        lua.remove_interrupt();
        result.map_err(|error| diagnose(source, &error, line.get()))?;
        Ok(steps.get())
    }
}

#[cfg(any(feature = "edit", test))]
pub(crate) fn run(
    source: &Source<'_>,
    limits: Limits,
    install: impl FnOnce(&Lua, &Table) -> mlua::Result<()>,
) -> Result<u64, Error> {
    Vm::with_limits(limits)?.run(source, |lua, env, _| install(lua, env))
}

fn limit_libraries(lua: &Lua) -> mlua::Result<()> {
    // The string metatable also exposes this table through method calls.
    // Limit the original tables before freezing them.
    let globals = lua.globals();
    let pairs: Function = globals.get("pairs")?;
    globals.raw_set(
        "pairs",
        lua.create_function(move |lua, table: Table| {
            for (index, key) in table.pairs::<Value, Value>().enumerate() {
                Work::Rows.check(index + 1)?;
                charge(lua, 1)?;
                match key?.0 {
                    Value::Integer(_) | Value::Number(_) | Value::String(_) => {}
                    _ => {
                        return Err(mlua::Error::external(refused(
                            "script.run",
                            "walk tables with names or numbers as keys; use thing.name as a key",
                        )));
                    }
                }
            }
            pairs.call::<MultiValue>(table)
        })?,
    )?;
    let string: Table = globals.get("string")?;
    keep(
        &string,
        &["format", "len", "lower", "reverse", "sub", "upper"],
    )?;
    let format: Function = string.raw_get("format")?;
    string.raw_set(
        "format",
        lua.create_function(move |lua, args: MultiValue| {
            for arg in &args {
                let size = match arg {
                    Value::Nil | Value::Boolean(_) | Value::Integer(_) | Value::Number(_) => 1,
                    Value::String(text) => 1 + text.as_bytes().len() / 64,
                    _ => {
                        return Err(mlua::Error::external(refused(
                            "script.run",
                            "write a string, number or boolean; use thing.name for a thing",
                        )));
                    }
                };
                charge(lua, size)?;
            }
            format.call::<Value>(args)
        })?,
    )?;
    for name in ["lower", "reverse", "sub", "upper"] {
        let original: Function = string.raw_get(name)?;
        string.raw_set(
            name,
            lua.create_function(move |lua, args: MultiValue| {
                if let Some(Value::String(text)) = args.front() {
                    charge(lua, 1 + text.as_bytes().len() / 64)?;
                }
                original.call::<Value>(args)
            })?,
        )?;
    }
    string.raw_set(
        "rep",
        lua.create_function(|lua, (unit, copies): (mlua::String, usize)| {
            let unit = unit.as_bytes();
            let size = unit.len().saturating_mul(copies);
            if size > NATIVE_STRING_BYTES {
                return Err(mlua::Error::external(refused(
                    "script.too_much",
                    "string.rep can make at most 1 MiB in one call",
                )));
            }
            charge(lua, 1 + size / 64)?;
            lua.create_string(unit.as_ref().repeat(copies))
        })?,
    )?;
    strict(lua, &string, "string field")?;
    let table: Table = globals.get("table")?;
    keep(&table, &["insert", "remove"])?;
    for name in ["insert", "remove"] {
        let original: Function = table.raw_get(name)?;
        table.raw_set(
            name,
            lua.create_function(move |lua, args: MultiValue| {
                let may_shift = if name == "insert" {
                    args.len() > 2
                } else {
                    args.len() > 1
                };
                if may_shift && let Some(Value::Table(items)) = args.front() {
                    Work::Rows.charge(lua, items.raw_len())?;
                }
                original.call::<MultiValue>(args)
            })?,
        )?;
    }
    strict(lua, &table, "table field")
}

fn keep(table: &Table, names: &[&str]) -> mlua::Result<()> {
    let keys = table
        .pairs::<String, Value>()
        .map(|pair| pair.map(|(key, _)| key))
        .collect::<mlua::Result<Vec<_>>>()?;
    for key in keys {
        if !names.contains(&key.as_str()) {
            table.raw_set(key, Value::Nil)?;
        }
    }
    Ok(())
}

fn script_lines(text: &str) -> impl Iterator<Item = u32> {
    text.lines().filter_map(|line| {
        let (_, rest) = line.split_once(CHUNK)?;
        let rest = rest.strip_prefix(':')?;
        rest.split(|ch: char| !ch.is_ascii_digit())
            .next()?
            .parse()
            .ok()
    })
}

pub(crate) fn diagnose(source: &Source<'_>, error: &mlua::Error, mut line: usize) -> Error {
    let mut cause = error;
    let mut trace = Vec::new();
    while let mlua::Error::CallbackError {
        cause: inner,
        traceback,
    } = cause
    {
        if trace.is_empty() {
            trace.extend(script_lines(traceback));
        }
        cause = inner;
    }
    let failure = if let Some(known) = cause.downcast_ref::<Error>() {
        known.clone()
    } else {
        match cause {
            mlua::Error::SyntaxError { message, .. } => {
                trace.extend(script_lines(message));
                refused("script.compile", message.clone())
            }
            mlua::Error::MemoryError(_) => {
                refused("script.too_large", "the script reached its VM memory limit")
            }
            other => {
                let message = other.to_string();
                if trace.is_empty() {
                    trace.extend(script_lines(&message));
                }
                refused("script.run", message)
            }
        }
    };
    if let Some(&first) = trace.first() {
        line = first as usize;
    }
    let mut failure = failure;
    if failure.place.is_none() {
        failure = failure.at(source.file, line.max(1).try_into().unwrap_or(u32::MAX));
    }
    for call in trace.into_iter().skip(1) {
        if call as usize != line
            && !failure
                .more
                .iter()
                .any(|e| e.place.as_ref().is_some_and(|p| p.line == call))
        {
            failure
                .more
                .push(refused(&failure.code, "called from here").at(source.file, call));
        }
    }
    failure
}

pub(crate) fn strict(lua: &Lua, table: &Table, site: &'static str) -> mlua::Result<()> {
    let mut names: Vec<_> = table
        .pairs::<String, Value>()
        .map(|pair| pair.map(|(key, _)| key))
        .collect::<mlua::Result<_>>()?;
    names.sort_unstable();
    let meta = lua.create_table()?;
    meta.set(
        "__index",
        lua.create_function(move |_, (_table, key): (Table, Value)| {
            let key = match key {
                Value::String(key) => key.to_string_lossy(),
                other => other.type_name().to_owned(),
            };
            let key: String = key.chars().take(128).collect();
            let near = rendom_layout::nearest_names(&key, names.iter().map(String::as_str), 5);
            Err::<Value, _>(mlua::Error::external(refused(
                "script.unknown_name",
                format!(
                    "unknown {site} {key:?}. Known names are {}.",
                    near.join(", ")
                ),
            )))
        })?,
    )?;
    meta.set_readonly(true);
    table.set_metatable(Some(meta))?;
    table.set_readonly(true);
    Ok(())
}

fn math(lua: &Lua) -> mlua::Result<Table> {
    let math = lua.create_table()?;
    for (name, f) in [
        ("abs", libm::fabs as fn(f64) -> f64),
        ("acos", libm::acos),
        ("asin", libm::asin),
        ("atan", libm::atan),
        ("ceil", libm::ceil),
        ("cos", libm::cos),
        ("exp", libm::exp),
        ("floor", libm::floor),
        ("log10", libm::log10),
        ("round", libm::round),
        ("sin", libm::sin),
        ("sqrt", libm::sqrt),
        ("tan", libm::tan),
    ] {
        math.set(name, lua.create_function(move |_, x: f64| Ok(f(x)))?)?;
    }
    for (name, f) in [
        ("atan2", libm::atan2 as fn(f64, f64) -> f64),
        ("fmod", libm::fmod),
        ("pow", libm::pow),
    ] {
        math.set(
            name,
            lua.create_function(move |_, (x, y): (f64, f64)| Ok(f(x, y)))?,
        )?;
    }
    math.set(
        "log",
        lua.create_function(|_, (x, base): (f64, Option<f64>)| {
            Ok(match base {
                Some(base) => libm::log(x) / libm::log(base),
                None => libm::log(x),
            })
        })?,
    )?;
    for (name, f) in [
        ("max", libm::fmax as fn(f64, f64) -> f64),
        ("min", libm::fmin),
    ] {
        math.set(
            name,
            lua.create_function(move |_, (first, rest): (f64, mlua::Variadic<f64>)| {
                Ok(rest.into_iter().fold(first, f))
            })?,
        )?;
    }
    math.set("rad", lua.create_function(|_, x: f64| Ok(x.to_radians()))?)?;
    math.set("deg", lua.create_function(|_, x: f64| Ok(x.to_degrees()))?)?;
    math.set("pi", std::f64::consts::PI)?;
    strict(lua, &math, "math field")?;
    Ok(math)
}

pub(crate) fn finite(number: f64) -> mlua::Result<f64> {
    if number.is_finite() {
        Ok(number)
    } else {
        Err(mlua::Error::external(refused(
            "script.not_finite",
            "use a finite number",
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(text: &str) -> Source<'_> {
        Source {
            text,
            file: "gate.luau",
            api: 1,
        }
    }

    fn generous() -> Limits {
        Limits::new(1_000_000, false)
    }

    fn refused_then_recovers(
        text: &str,
        code: &str,
        at: u32,
        limits: Limits,
        install: impl FnOnce(&Lua, &Table) -> mlua::Result<()>,
    ) -> Error {
        let error = run(&source(text), limits, install).unwrap_err();
        assert_eq!(error.code, code, "{error:?}");
        let place = error.place.as_ref().unwrap();
        assert_eq!((&*place.file, place.line), ("gate.luau", at), "{error:?}");
        assert_eq!(error.next, NEXT);
        run(&source("assert(1/2 == 0.5)"), generous(), |_, _| Ok(())).unwrap();
        error
    }

    #[test]
    fn step_limit_always_refuses_at_the_same_loop() {
        let run = || {
            refused_then_recovers(
                "local n = 0\nwhile true do n += 1 end",
                "script.too_long",
                2,
                Limits::new(234, false),
                |_, _| Ok(()),
            )
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn vm_memory_limit_refuses_large_luau_allocation() {
        let limits = Limits::for_run(false);
        assert_eq!(limits.memory, 256 * 1024 * 1024);
        refused_then_recovers(
            "local kept = {}\nfor i=1,320 do kept[i] = string.rep(string.format('%03d', i), 349524) end",
            "script.too_large",
            2,
            limits,
            |_, _| Ok(()),
        );
    }

    #[test]
    fn native_work_is_bounded_even_through_string_methods() {
        assert_eq!(Limits::for_run(true).steps, 13_104_020);
        for expression in ["string.rep('x', 1048577)", "('x'):rep(1048577)"] {
            refused_then_recovers(expression, "script.too_much", 1, generous(), |_, _| Ok(()));
        }
        for expression in [
            "string.gsub('a', 'a', 'b')",
            "('x'):match('x')",
            "table.concat({'a', 'b'})",
        ] {
            refused_then_recovers(expression, "script.unknown_name", 1, generous(), |_, _| {
                Ok(())
            });
        }
        run(
            &source("assert(#string.rep('x', 1048576) == 1048576)"),
            generous(),
            |_, _| Ok(()),
        )
        .unwrap();
        refused_then_recovers(
            "string.rep('x', 6400)",
            "script.too_long",
            1,
            Limits::new(50, false),
            |_, _| Ok(()),
        );
    }

    #[test]
    fn wall_limit_is_for_strangers() {
        assert_eq!(Limits::new(100, false).wall, None);
        assert_eq!(Limits::new(100, true).wall, Some(Duration::from_secs(10)));
        let limits = Limits {
            wall: Some(Duration::ZERO),
            ..generous()
        };
        refused_then_recovers("while true do end", "script.too_long", 1, limits, |_, _| {
            Ok(())
        });
    }

    #[test]
    fn work_is_refused_before_it_begins() {
        for work in [Work::Rows, Work::Places, Work::Files, Work::FileBytes] {
            let count = Rc::new(Cell::new(0));
            let seen = count.clone();
            let install = move |lua: &Lua, env: &Table| {
                let probe = lua.create_function(move |_, amount: usize| {
                    work.check(amount)?;
                    seen.set(seen.get() + 1);
                    Ok(())
                })?;
                env.set("probe", probe)
            };
            let text = format!("probe({})\nprobe({})", work.limit(), work.limit() + 1);
            refused_then_recovers(&text, "script.too_much", 2, generous(), install);
            assert_eq!(count.get(), 1);
        }
    }

    #[test]
    fn bad_source_and_names_point_at_the_script() {
        for (text, code) in [
            ("local a = 1\nlocal = 2", "script.compile"),
            ("local a = 1\nerror('bad')", "script.run"),
            ("local a = 1\nrnad(a)", "script.unknown_name"),
            ("local a = 1\nmath.pi = 0", "script.run"),
            ("local a = 1\nnew_global = 1", "script.run"),
            ("local a = 1\nmath.random()", "script.unknown_name"),
        ] {
            refused_then_recovers(text, code, 2, generous(), |_, _| Ok(()));
        }
        for text in ["global = 5", "function existing() end"] {
            let error = refused_then_recovers(text, "script.run", 1, generous(), |_, _| Ok(()));
            assert!(error.message.contains("write local"), "{error:?}");
        }
        refused_then_recovers("\u{1b}Lua", "script.compile", 1, generous(), |_, _| Ok(()));
        let newer = Source {
            api: 2,
            ..source("error('must not run')")
        };
        let error = run(&newer, generous(), |_, _| Ok(())).unwrap_err();
        assert_eq!(error.code, "script.api");
        assert_eq!(error.place.unwrap().line, 1);
        for word in [
            "os",
            "debug",
            "require",
            "loadstring",
            "collectgarbage",
            "print",
            "_G",
            "pcall",
        ] {
            let text = format!("local a = 1\nlocal forbidden = {word}");
            refused_then_recovers(&text, "script.unknown_name", 2, generous(), |_, _| Ok(()));
        }
    }

    #[test]
    fn an_error_keeps_the_call_that_led_to_its_line() {
        let error = refused_then_recovers(
            "local function bad() return unknown() end\nbad()",
            "script.unknown_name",
            1,
            generous(),
            |_, _| Ok(()),
        );
        assert!(
            error.more.iter().any(|call| {
                call.place
                    .as_ref()
                    .is_some_and(|place| place.line == 2 && place.file == "gate.luau")
                    && call.next == NEXT
            }),
            "{error:?}"
        );
    }

    #[test]
    fn two_fresh_vms_compare_their_outputs_byte_for_byte() {
        let source = source("put(math.pi)");
        let produce = || {
            let result = Rc::new(Cell::new(0));
            run(&source, generous(), |lua, env| {
                let result = result.clone();
                env.set(
                    "put",
                    lua.create_function(move |_, value: f64| {
                        result.set(value.to_bits());
                        Ok(())
                    })?,
                )
            })?;
            Ok(result.get().to_le_bytes().to_vec())
        };
        check_repeat(&source, produce).unwrap();
        let mut count = 0;
        let error = check_repeat(&source, || {
            count += 1;
            Ok(vec![count])
        })
        .unwrap_err();
        assert_eq!(error.code, "script.not_same_twice");
        assert_eq!(error.place.unwrap().line, 1);
        assert_eq!(error.next, NEXT);
        check_repeat(&source, produce).unwrap();
    }

    #[test]
    fn unknown_options_fields_and_non_finite_numbers() {
        fn install(lua: &Lua, env: &Table) -> mlua::Result<()> {
            let thing = lua.create_table()?;
            thing.set("name", "lamp")?;
            strict(lua, &thing, "thing field")?;
            env.set("thing", thing)?;
            env.set(
                "put",
                lua.create_function(|_, options: Table| {
                    for option in options.pairs::<String, Value>() {
                        let (key, _) = option?;
                        if key != "strength" {
                            return Err(mlua::Error::external(refused(
                                "script.unknown_name",
                                format!("unknown option {key:?}. Use strength."),
                            )));
                        }
                    }
                    finite(options.get("strength")?)
                })?,
            )
        }
        for (text, code) in [
            ("local a = 1\nput({ strenght = 4 })", "script.unknown_name"),
            (
                "local a = 1\nlocal name = thing.nmae",
                "script.unknown_name",
            ),
            ("local a = 1\nput({ strength = 0/0 })", "script.not_finite"),
            ("local a = 1\nput({ strength = 1/0 })", "script.not_finite"),
        ] {
            refused_then_recovers(text, code, 2, generous(), install);
        }
    }

    #[test]
    fn constant_math_uses_the_host_functions() {
        run(
            &source("assert(math.cos(0) == 42)"),
            generous(),
            |lua, env| {
                let math = lua.create_table()?;
                math.set("cos", lua.create_function(|_, _: f64| Ok(42))?)?;
                env.set("math", math)
            },
        )
        .unwrap();
        run(
            &source("assert(math.cos(math.pi) == -1)"),
            generous(),
            |_, _| Ok(()),
        )
        .unwrap();
    }

    #[test]
    fn minute_of_film_with_ten_bodies_and_twenty_channels() {
        let started = Instant::now();
        let text = r#"
            for tick = 0, 7199 do
                local t = tick / 120
                for body = 1, 10 do
                    body_step(body, t, math.sin(t + body))
                end
                for channel = 1, 20 do
                    channel_value(channel, t, 6 + 0.6 * math.cos(9 * t))
                end
            end
        "#;
        let measure = || {
            let output = Rc::new(Cell::new((0, 0, 0u64)));
            let steps = run(&source(text), Limits::new(u64::MAX, false), |lua, env| {
                for (name, body) in [("body_step", true), ("channel_value", false)] {
                    let output = output.clone();
                    env.set(
                        name,
                        lua.create_function(move |_, (index, time, value): (u32, f64, f64)| {
                            let (bodies, channels, summary) = output.get();
                            output.set((
                                bodies + usize::from(body),
                                channels + usize::from(!body),
                                summary.rotate_left(11)
                                    ^ u64::from(index)
                                    ^ time.to_bits()
                                    ^ finite(value)?.to_bits(),
                            ));
                            Ok(())
                        })?,
                    )?;
                }
                Ok(())
            })
            .unwrap();
            (steps, output.get())
        };
        let (steps, (bodies, channels, digest)) = measure();
        let elapsed = started.elapsed();
        assert_eq!((bodies, channels), (72_000, 144_000));
        assert_eq!(measure(), (steps, (bodies, channels, digest)));
        println!(
            "60 s film stub: {steps} VM checkpoints in {elapsed:?}; 20x proposal {}",
            20 * steps
        );
    }
}
