//! The envelope of `docs/AGENT_WORKFLOW.md`, section 7.

use rendom_core::{Envelope, Error, Failure, Name};
use serde_json::json;

#[test]
fn success_and_error_have_the_written_form() {
    let good = Envelope {
        command: "clock show".into(),
        result: Ok((json!({"end": 5}), vec!["rendom scene check".into()])),
    };
    assert_eq!(
        good.to_json(),
        json!({"ok": true, "command": "clock show", "data": {"end": 5}, "next": ["rendom scene check"]})
    );
    assert_eq!(good.exit_code(), 0);

    let one = Error::new(Failure::Refused, "size.missing", "no size", "give one").at("a.json", 7);
    let two = Error::new(Failure::Refused, "place.twice", "x twice", "remove one");
    let bad = Envelope {
        command: "scene check".into(),
        result: Err(Error::all(vec![one, two]).unwrap()),
    };
    assert_eq!(
        bad.to_json(),
        json!({"ok": false, "command": "scene check", "error": {
            "code": "size.missing", "message": "no size", "next": "give one", "file": "a.json", "line": 7,
            "more": [{"code": "place.twice", "message": "x twice", "next": "remove one"}]}})
    );
    assert_eq!(bad.exit_code(), 6);
}

#[test]
fn exit_codes_are_fixed() {
    use Failure::*;
    let codes = [Usage, NotFound, Conflict, Engine, Refused].map(Failure::exit_code);
    assert_eq!(codes, [2, 3, 4, 5, 6]);
}

#[test]
fn names_are_checked_and_ids_come_from_the_name_alone() {
    for good in ["tower", "tower.hit", "wall_2"] {
        assert!(Name::new(good).is_ok(), "{good}");
    }
    for bad in ["", "Tower", "2nd", "a..b", "a-b", "a b", "."] {
        assert_eq!(Name::new(bad).unwrap_err().code, "name.invalid", "{bad}");
    }
    // Stored: a changed function would change every id layer and every seed.
    assert_eq!(Name::new("a").unwrap().object_id().0, 0xe40c_292c);
}
