//! The scene as text for people: one thing on one line.

use serde_json::{Map, Value};

/// Writes a scene as `docs/AGENT_WORKFLOW.md`, section 3, shows it: every object, group, shot,
/// look, track and table on one line of its own, and a part with one line for each member.
pub(crate) fn scene_text(scene: &Value) -> String {
    let mut out = String::new();
    open(scene, &mut Vec::new(), &mut out);
    out.push('\n');
    out
}

/// Does each entry of what stands at this path get its own line?
fn is_opened(path: &[&str]) -> bool {
    match path {
        [] => true,
        ["parts", _, "with" | "objects"] | ["parts"] | ["parts", _] => true,
        [list] => ["objects", "groups", "looks", "tracks", "shots", "tables"].contains(list),
        _ => false,
    }
}

fn open<'a>(value: &'a Value, path: &mut Vec<&'a str>, out: &mut String) {
    let new_line = |i: usize, depth: usize, out: &mut String| {
        if i > 0 {
            out.push(',');
        }
        out.push('\n');
        out.push_str(&" ".repeat(depth + 1));
    };
    let opened = is_opened(path);
    match value {
        Value::Object(map) if opened && !map.is_empty() => {
            out.push('{');
            for (i, (key, value)) in in_order(map).into_iter().enumerate() {
                new_line(i, path.len(), out);
                *out += &format!("{}: ", Value::from(key));
                path.push(key);
                open(value, path, out);
                path.pop();
            }
            out.push('}');
        }
        Value::Array(list) if opened && !list.is_empty() => {
            out.push('[');
            for (i, value) in list.iter().enumerate() {
                new_line(i, path.len(), out);
                line(value, out);
            }
            out.push(']');
        }
        value => line(value, out),
    }
}

fn line(value: &Value, out: &mut String) {
    match value {
        Value::Object(map) => {
            out.push('{');
            for (i, (key, value)) in in_order(map).into_iter().enumerate() {
                *out += if i > 0 { ", " } else { "" };
                *out += &format!("{}: ", Value::from(key));
                line(value, out);
            }
            out.push('}');
        }
        Value::Array(list) => {
            out.push('[');
            for (i, value) in list.iter().enumerate() {
                *out += if i > 0 { ", " } else { "" };
                line(value, out);
            }
            out.push(']');
        }
        value => *out += &value.to_string(),
    }
}

/// What a thing is comes first, the rest as the map has it.
fn in_order(map: &Map<String, Value>) -> Vec<(&str, &Value)> {
    let mut entries: Vec<_> = map
        .iter()
        .map(|(key, value)| (key.as_str(), value))
        .collect();
    entries.sort_by_key(|(key, _)| match *key {
        "schema" => 0,
        "name" | "kind" => 1,
        "class" => 2,
        "size" => 3,
        _ => 4,
    });
    entries
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn one_thing_stands_on_one_line_and_nothing_is_lost() {
        let scene = json!({
            "schema": "rendom.scene/1", "name": "a", "frame": [1080, 1920], "groups": [],
            "parts": {"tower": {"with": {"roof": {"range": [3, 12], "default": 7.5}},
                                "objects": [{"name": "wall", "size": ["self", 1e-7, 0.1]}]}},
            "objects": [{"at": [0, -0.5], "name": "b\"\n", "size": [1, 2, 3], "build": {"kind": "solid", "extra": {}}},
                        {"name": "c", "look": null}],
        });
        let text = scene_text(&scene);
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), scene);
        let lines: Vec<&str> = text.lines().map(str::trim).collect();
        assert!(
            lines.contains(&r#"{"name": "c", "look": null}],"#),
            "{text}"
        );
        assert!(lines.contains(&r#""frame": [1080, 1920],"#), "{text}");
        assert!(
            lines.contains(&r#""objects": ["#) && lines.contains(&r#""groups": [],"#),
            "{text}"
        );
        assert!(text.lines().count() < 16, "{text}");
    }
}
