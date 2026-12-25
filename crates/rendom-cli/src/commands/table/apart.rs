//! `rendom table apart`: from a moment on a copy of a model is the pieces it is made of.
//!
//! The copies and the pieces stand in the same places all the time. [`shatter`](rendom_motion::shatter) shows the ones
//! until the moment and the others from then on, so whatever moves pieces can take over there: fall, strike, simulate,
//! or `table break`.

use super::makers::Made;
use super::{APART_USAGE, Words, expect_rev_of, parse_u32_list};
use crate::commands::scene::checked;
use crate::commands::words::{complete, of_store};
use crate::commands::{load_time, moment, shown, usage_error};
use crate::load::Laid;
use rendom_core::{Column, Envelope, Error, Failure, Table};
use rendom_motion::{Motion, sway};
use rendom_scene::Build;
use rendom_store::{MutateOptions, SceneOp, SceneStore};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// `break_after` of a copy that never comes apart: more than eleven hours.
const NEVER: i32 = 2_000_000_000;

pub(super) fn run_apart(rest: &[String]) -> Envelope {
    let with_value = ["--scene", "--by", "--expect-rev", "--at", "--ids"];
    let words = Words::read(rest, &with_value, &["--dry-run", "--json"], APART_USAGE);
    let result = words.and_then(|words| {
        apart(rest, &words).map_err(|mut error| {
            let by = words.values.get("--by").map(String::as_str);
            error.next = complete(&error.next, words.scene.to_str(), None, by);
            error
        })
    });
    Envelope {
        command: "table apart".into(),
        result,
    }
}

fn refused(code: &str, message: String, next: &str) -> Error {
    Error::new(Failure::Refused, code, message, next)
}

fn apart(rest: &[String], words: &Words) -> Result<(Value, Vec<String>), Error> {
    let ([name], Some(at)) = (&words.names[..], words.values.get("--at")) else {
        return Err(usage_error("give the name of one object and --at", APART_USAGE));
    };
    let mut store = SceneStore::open(&words.scene);
    if let Some(writer) = words.values.get("--by") {
        store = store.by(writer);
    }
    let expect_rev = expect_rev_of(words, APART_USAGE)?;
    let (rev, written) = store.load().map_err(of_store)?;
    let time = load_time(Some(&words.scene), None, APART_USAGE)?.time;
    let when = moment(at, Some(&time))?;
    let tick = when.resolve(&time.strikes)?;
    let at_text = match when.strike {
        Some(_) => json!(when.to_string()),
        None => json!((when.plus.seconds() * 1e6).round() / 1e6),
    };

    let laid = Laid::read(&words.scene, &time.strikes)?;
    let scene = &laid.solved.scene;
    let objects = written["objects"].as_array().into_iter().flatten();
    let old = objects.clone().find(|one| one["name"] == name.as_str());
    let (Some(old), Some(object)) = (old, scene.object(name)) else {
        let known: Vec<&str> = objects.filter_map(|one| one["name"].as_str()).collect();
        let near = rendom_layout::nearest_names(name, known, 4).join(", ");
        return Err(Error::new(
            Failure::NotFound,
            "scene.unknown_name",
            format!("no single object \"{name}\"; nearest: {near}"),
            "rendom scene show",
        ));
    };
    let Build::Copies { table, operators, .. } = &object.build else {
        return Err(refused(
            "apart.no_copies",
            format!("\"{name}\" holds no copies of a model"),
            "break a thing of pieces with rendom table break NAME --at T",
        ));
    };
    if table.column("break_after").is_some() {
        return Err(refused(
            "apart.already",
            format!("copies of \"{name}\" come apart already"),
            "take that back first: rendom scene undo; or name all copies at once with --ids",
        ));
    }
    let wanted: Option<BTreeSet<u32>> = match words.values.get("--ids") {
        None => None,
        Some(list) => Some(parse_u32_list(list, "--ids", APART_USAGE)?.into_iter().collect()),
    };
    let ids = table.u32s("id").unwrap_or_default();
    let which = |id: u32| wanted.as_ref().is_none_or(|wanted| wanted.contains(&id));
    let rows: Vec<usize> = (0..ids.len()).filter(|row| which(ids[*row])).collect();
    if rows.is_empty() {
        return Err(refused(
            "apart.no_copies",
            format!("\"{name}\" has no copy with these ids"),
            "rendom table show NAME lists the ids",
        ));
    }
    let leans = table.vec3s("lean").unwrap_or_default();
    let leaning = rows.iter().find(|row| leans.get(**row).is_some_and(|lean| *lean != [0.0; 3]));
    let sways = operators.nodes.iter().any(|node| node.operator.as_str() == sway::NAME);
    if sways || leaning.is_some() {
        let what = match leaning {
            Some(row) => format!("copy {} of \"{name}\" leans", ids[*row]),
            None => format!("the wind leans the copies of \"{name}\""),
        };
        return Err(refused(
            "apart.leans",
            format!("{what}, and its pieces would jump upright"),
            "set the copies that come apart as an object of their own, without lean and wind",
        ));
    }
    let (placed, graph) = object.pieces().expect("copies are pieces");
    let at_rest = placed.pieces(object.id())?;
    let now = Motion::new(&placed, graph, &time.strikes)?.pieces(&at_rest, tick)?;
    if let Some(row) = rows.iter().find(|row| now[**row].at_rest != 1) {
        return Err(refused(
            "apart.moves",
            format!("copy {} of \"{name}\" is not at rest at {at}", ids[*row]),
            "choose a later moment",
        ));
    }

    let taken: BTreeSet<&str> = scene.objects.iter().map(|object| object.name.as_str()).collect();
    let bodies = scene.written_out(object, which)?;
    let operator = |before: Option<&str>| {
        let mut node = json!({"name": "apart", "operator": "shatter", "set": {"at": at_text}});
        if let Some(before) = before {
            node["inputs"] = json!([before]);
        }
        node
    };
    let parameters = |of: &str| BTreeMap::from([("of".to_owned(), json!(of)), ("at".to_owned(), at_text.clone())]);
    let make = |name: &str, table, shapes| Made::new(name, "rendom table apart", parameters(name), table, shapes);

    // the copies go at the moment
    let after = ids.iter().map(|id| if which(*id) { 0 } else { NEVER }).collect();
    let copies = laid_table(table, vec![0; ids.len()], after);
    let copies = make(name, copies, Vec::new())?;
    let mut nodes: Vec<Value> = old
        .pointer("/build/operators")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let last = nodes.last().and_then(|node| node["name"].as_str()).map(str::to_owned);
    nodes.push(operator(last.as_deref()));
    let mut ops = vec![
        SceneOp::Set { path: format!("{name}.build.table"), value: copies.table() },
        SceneOp::Set { path: format!("{name}.build.operators"), value: json!(nodes) },
    ];
    // and the pieces of each object of the models come
    let (mut made, mut names, mut pieces) = (vec![copies], Vec::new(), 0);
    // several models may hold an object of the same look, but each keeps its own table
    for (n, (inner, table)) in bodies.iter().enumerate() {
        let own = match bodies.len() {
            1 => format!("{name}_apart"),
            _ => format!("{name}_apart_{}", n + 1),
        };
        if taken.contains(own.as_str()) {
            return Err(refused(
                "scene.duplicate_name",
                format!("there is an object \"{own}\" already"),
                "rename it: rendom scene rename",
            ));
        }
        let rows = table.rows();
        pieces += rows;
        let file = make(&own, laid_table(table, vec![1; rows], vec![0; rows]), inner.shapes().1.to_vec())?;
        let mut item = old.clone();
        item["name"] = json!(own);
        item["look"] = json!(inner.look);
        item["build"] = json!({"kind": "pieces", "table": file.table(), "operators": [operator(None)]});
        // it stands where the copies stand
        let mut into = item["into"].as_array().cloned().unwrap_or_default();
        into.push(json!(name));
        into.extend(names.iter().map(|name: &String| json!(name)));
        item["into"] = json!(into);
        if item.get("hangs").is_none() && item.get("on").is_none() {
            item["hangs"] = json!(format!("it stands where the copies of {name} stand"));
        }
        ops.push(SceneOp::Add { collection: "objects".into(), item });
        names.push(own);
        made.push(file);
    }
    let dry_run = words.has("--dry-run");
    let mut data = json!({
        "dry_run": dry_run, "scene": shown(&words.scene), "object": name, "copies": rows.len(), "pieces": pieces,
        "objects": names, "revision": rev,
    });
    if dry_run {
        return Ok((data, vec!["repeat without --dry-run".into()]));
    }
    let options = MutateOptions { dry_run, expect_rev: expect_rev.or(Some(rev)) };
    let op = format!("table apart {}", rest.join(" "));
    data["revision"] = json!(write_all(&made, words, &|| checked(&store, &words.scene, &time.strikes, &ops, &op, &options))?);
    data["files"] = json!(made.iter().map(|made| &made.path).collect::<Vec<_>>());
    Ok((data, vec![format!("rendom scene motion add {} fall at={at}", names[0])]))
}

/// A table with the two columns of `shatter`.
fn laid_table(table: &Table, part: Vec<u32>, after: Vec<i32>) -> Table {
    let table = table.clone().with("part", Column::U32(part));
    table.with("break_after", Column::I32(after))
}

/// Writes every file, then the scene; if the scene is refused, the new files are gone again.
fn write_all(files: &[Made], words: &Words, scene: &dyn Fn() -> Result<u64, Error>) -> Result<u64, Error> {
    match files {
        [] => scene(),
        [first, others @ ..] => first.write(words, || write_all(others, words, scene)),
    }
}
