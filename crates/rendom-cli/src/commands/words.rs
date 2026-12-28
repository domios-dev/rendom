//! The words of a command that asks about a scene or changes it, and the next step in its answer.

use crate::commands::{load_time, shown, usage_error};
use crate::table;
use rendom_core::{Envelope, Error, Failure, FilmTime, Strikes};
use rendom_store::{ExitCode, MutateOptions, SceneStore, StoreError};
use serde_json::Value;
use std::path::PathBuf;

/// What a command was given: positional words, switches, and words with a value.
pub struct Words {
    pub usage: &'static str,
    /// Words without a flag, in order.
    pub plain: Vec<String>,
    given: Vec<(&'static str, String)>,
    raw: Vec<String>,
}

impl Words {
    /// Reads the words after the name of the command by its own list of arguments. A flag may
    /// have one value, several if its name in the table ends so (`X Y`), or none.
    pub fn read(command: &table::Command, rest: &[String]) -> Result<Self, Error> {
        Self::read_repeating(command, rest, &[])
    }

    pub fn read_repeating(command: &table::Command, rest: &[String], repeat: &[&str]) -> Result<Self, Error> {
        let usage = command.usage;
        let mut found = Self {
            usage,
            plain: Vec::new(),
            given: Vec::new(),
            raw: rest.to_vec(),
        };
        let mut words = rest.iter();
        while let Some(word) = words.next() {
            let Some(flag) = command.args.iter().find(|arg| arg.name == word) else {
                if word == "--json" {
                    continue;
                }
                if word.starts_with("--") {
                    let known = command.args.iter().map(|arg| arg.name);
                    let known: Vec<&str> = known.filter(|name| name.starts_with("--")).collect();
                    return Err(usage_error(
                        format!("unknown word \"{word}\"; known: {}", known.join(", ")),
                        usage,
                    ));
                }
                found.plain.push(word.clone());
                continue;
            };
            if found.has(flag.name) && !repeat.contains(&flag.name) {
                return Err(usage_error(format!("{word} was given twice"), usage));
            }
            let mut value = Vec::new();
            for wanted in flag.value.split_whitespace() {
                let next = words.next().filter(|value| !value.starts_with("--"));
                let next = next
                    .ok_or_else(|| usage_error(format!("{word} needs a value: {wanted}"), usage))?;
                value.push(next.as_str());
            }
            found.given.push((flag.name, value.join(" ")));
        }
        Ok(found)
    }

    pub fn has(&self, flag: &str) -> bool {
        self.get(flag).is_some()
    }

    pub fn get(&self, flag: &str) -> Option<&str> {
        let given = self.given.iter().find(|(name, _)| *name == flag);
        given.map(|(_, value)| value.as_str())
    }

    /// Every flag that was given, with its value.
    pub fn given(&self) -> impl Iterator<Item = (&'static str, &str)> {
        self.given.iter().map(|(flag, value)| (*flag, value.as_str()))
    }

    pub fn number<T: std::str::FromStr>(&self, flag: &str) -> Result<Option<T>, Error> {
        let Some(text) = self.get(flag) else {
            return Ok(None);
        };
        let number = text.parse().map(Some);
        number.map_err(|_| self.wrong(format!("{flag} {text} is not such a number")))
    }

    pub fn wrong(&self, message: impl Into<String>) -> Error {
        usage_error(message, self.usage)
    }

    /// So many positional words and no others.
    pub fn exactly<const N: usize>(&self, what: &str) -> Result<[&str; N], Error> {
        let words: Vec<&str> = self.plain.iter().map(String::as_str).collect();
        let count = words.len();
        words
            .try_into()
            .map_err(|_| self.wrong(format!("expected {what}, got {count} words")))
    }

    /// The scene file: `scene.json` where the command is run, unless another one is named.
    pub fn scene(&self) -> PathBuf {
        PathBuf::from(self.get("--scene").unwrap_or(SCENE))
    }

    /// The times of the film. A scene without a time file is asked with plain seconds only.
    pub fn time(&self) -> Result<Option<FilmTime>, Error> {
        let scene = self.scene();
        let there = |name: &str| scene.with_file_name(name).exists();
        if !self.has("--time") && !there("clock.json") && !there("time.json") {
            return Ok(None);
        }
        let named = self.get("--time").map(PathBuf::from);
        load_time(Some(&scene), named.as_deref(), self.usage).map(|loaded| Some(loaded.time))
    }

    pub fn strikes(&self) -> Result<Strikes, Error> {
        Ok(self.time()?.map(|time| time.strikes).unwrap_or_default())
    }

    /// The name of the one who changes something. Nothing is changed without it.
    pub fn by(&self) -> Result<&str, Error> {
        self.get("--by").ok_or_else(|| {
            Error::new(
                Failure::Usage,
                "cli.no_name",
                "every change carries the name of the one who makes it",
                "say who you are, with the same name each time: --by anna",
            )
        })
    }

    /// The store of this file in the hands of the one who asks, on the base that was given.
    pub fn store(&self, file: PathBuf) -> Result<SceneStore, Error> {
        let store = SceneStore::open(file).by(self.by()?);
        Ok(match self.number("--base-rev")? {
            Some(rev) => store.based_on(rev),
            None => store,
        })
    }

    pub fn options(&self) -> Result<MutateOptions, Error> {
        Ok(MutateOptions {
            dry_run: self.has("--dry-run"),
            expect_rev: self.number("--expect-rev")?,
        })
    }

    /// This very command without some of its switches.
    pub fn again(&self, command: &str, without: &str) -> String {
        let words = self.raw.iter().filter(|word| *word != without && *word != "--json");
        let words: Vec<String> = words.map(|word| quoted(word)).collect();
        format!("rendom {command} {}", words.join(" ")).trim_end().to_owned()
    }

    /// The answer of the command. Each command in its next steps can be run as it stands: it names
    /// the same scene, and the same writer where one is needed.
    /// A text with commands in it, each with the scene, the times and the writer of this one.
    pub fn completed(&self, text: &str) -> String {
        complete(text, self.get("--scene"), self.get("--time"), self.get("--by"))
    }

    pub fn envelope(
        &self,
        command: String,
        result: Result<(Value, Vec<String>), Error>,
    ) -> Envelope {
        let complete = |text: &str, by: Option<&str>| {
            complete(text, self.get("--scene"), self.get("--time"), by)
        };
        let by = self.get("--by");
        let result = match result {
            Ok((data, next)) => {
                Ok((data, next.iter().map(|text| complete(text, by)).collect()))
            }
            Err(mut error) => {
                if error.code == "cli.no_name" {
                    error.next = format!(
                        "{} --by NAME (your own short name, the same each time)",
                        self.again(&command, "")
                    );
                }
                if error.code == "clock.outside" && !error.next.contains("clock set end") {
                    error.next = format!(
                        "{}; to lengthen film and shot: rendom clock set end SECONDS --shots",
                        error.next
                    );
                }
                // Only the one who holds a thing can release it.
                let holder = (error.code == "scene.held")
                    .then(|| error.message.split(" is held by ").nth(1)?.split(" (").next())
                    .flatten()
                    .map(str::to_owned);
                error.next = complete(&error.next, holder.as_deref().or(by));
                for more in &mut error.more {
                    more.next = complete(&more.next, by);
                }
                Err(error)
            }
        };
        Envelope { command, result }
    }
}

/// The scene that is meant where none is named.
pub const SCENE: &str = "scene.json";

/// A word as a shell takes it. JSON goes into single quotes, which every shell leaves alone.
pub fn quoted(word: &str) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || "_-+./:=,%".contains(c);
    if !word.is_empty() && word.chars().all(plain) {
        word.to_owned()
    } else if word.contains(['"', '$']) {
        format!("'{word}'")
    } else {
        format!("\"{word}\"")
    }
}

/// Gives every command that a text names the scene, the time file and the writer it needs.
pub fn complete(text: &str, scene: Option<&str>, time: Option<&str>, by: Option<&str>) -> String {
    // Who works with the program alone has its guide, not the papers of the engine.
    let text = &text
        .replace("docs/AGENT_WORKFLOW.md, section 3,", "rendom guide parts")
        .replace("docs/ARCHITECTURE.md, section 11,", "rendom guide scene");
    let mut pieces = text.split("rendom ");
    let mut out = pieces.next().unwrap_or_default().to_owned();
    for piece in pieces {
        out += "rendom ";
        let words: Vec<String> = piece
            .split_whitespace()
            .take(3)
            .map(|word| word.trim_end_matches([',', ';', '.', ':']).to_owned())
            .collect();
        let Some((command, _)) = table::find(&words) else {
            out += piece;
            continue;
        };
        let name = command.name();
        // What the command is about ends with the sentence.
        // A `;` within quotes belongs to a word, as between the keys of a movement.
        let mut quoted_now = false;
        let own = piece
            .split(|c| {
                quoted_now ^= c == '"';
                c == ';' && !quoted_now
            })
            .next()
            .unwrap_or(piece);
        let missing = |flag: &str| {
            let arg = command.args.iter().find(|arg| arg.name == flag);
            arg.filter(|_| !own.contains(&format!("{flag} ")))
        };
        out += &name;
        if let Some(arg) = missing("--scene")
            && (arg.required || scene.is_some())
        {
            out += &format!(" --scene {}", quoted(scene.unwrap_or(SCENE)));
        }
        if let (Some(_), Some(time)) = (missing("--time"), time) {
            out += &format!(" --time {}", quoted(time));
        }
        if missing("--by").is_some_and(|arg| arg.required) {
            out += &format!(" --by {}", quoted(by.unwrap_or("NAME")));
        }
        out += &piece[name.len()..];
    }
    out
}

/// An error of the store in the words of the envelope.
pub fn of_store(err: StoreError) -> Error {
    let failure = match err.exit_code {
        ExitCode::Usage => Failure::Usage,
        ExitCode::NotFound => Failure::NotFound,
        ExitCode::Conflict => Failure::Conflict,
        ExitCode::RefusedByCheck => Failure::Refused,
        ExitCode::Engine => Failure::Engine,
    };
    Error::new(failure, &err.code, err.message, err.next)
}

/// Numbers as people read them. The solver counts in 32 bits, and `0.3` would come out as
/// `0.30000001192092896`.
pub fn tidy(value: Value) -> Value {
    match value {
        Value::Number(number) if number.is_f64() => {
            let rounded = (number.as_f64().unwrap_or(0.0) * 1e4).round() / 1e4;
            Value::from(rounded + 0.0)
        }
        Value::Array(list) => list.into_iter().map(tidy).collect(),
        Value::Object(map) => map.into_iter().map(|(k, v)| (k, tidy(v))).collect(),
        value => value,
    }
}

/// The path of a file for an answer.
pub fn file(path: &std::path::Path) -> Value {
    Value::from(shown(path))
}
