//! Knobs: one form for all values an author may turn.

use rendom_core::{Knob, Range, Setting};
use std::borrow::Cow;

const AXES: &[Cow<str>] = &[Cow::Borrowed("x"), Cow::Borrowed("y"), Cow::Borrowed("z")];
/// A table of knobs is a constant, as the tables of materials are.
const KNOBS: [Knob; 4] = [
    Knob::number("wet", "share", [0.0, 1.0], 0.2, "darker and shinier"),
    Knob::three(
        "tint",
        "linear",
        [0.0, 1.0],
        [0.5; 3],
        "colour of the stone",
    )
    .fine(),
    Knob::word("axis", AXES, "z", "the direction it grows in"),
    Knob::moment("land", "the moment everything stands"),
];

#[test]
fn a_missing_value_is_the_default_and_a_wrong_one_is_refused_with_the_range() {
    let [wet, tint, axis, land] = KNOBS;
    let number = Setting::Number;
    assert_eq!(wet.setting(None), Ok(number(0.2)));
    assert_eq!(wet.setting(Some(number(1.0))), Ok(number(1.0)));
    for wrong in [
        number(1.01),
        number(-0.1),
        number(f32::NAN),
        Setting::Three([0.5; 3]),
        Setting::Word("much".into()),
    ] {
        let error = wet.setting(Some(wrong)).unwrap_err();
        assert_eq!(error.code, "knob.outside");
        assert!(
            error.message.ends_with("allowed is 0 to 1 share"),
            "{error}"
        );
        assert!(error.next.contains("left out it is 0.2"), "{}", error.next);
    }
    assert!(tint.setting(Some(number(0.5))).is_err());
    assert!(tint.setting(Some(Setting::Three([0.5, 0.5, 1.1]))).is_err());
    assert_eq!(axis.allowed(), "x, y or z");
    assert!(axis.setting(Some(Setting::Word("w".into()))).is_err());
    let missing = land.setting(None).unwrap_err();
    assert!(missing.message.contains("\"land\" is missing"), "{missing}");
}

#[test]
fn a_knob_survives_text_and_its_own_mistakes_are_named() {
    for knob in KNOBS {
        assert_eq!(knob.check(), []);
        let text = serde_json::to_string(&knob).unwrap();
        assert_eq!(serde_json::from_str::<Knob>(&text).unwrap(), knob, "{text}");
    }
    let [mut knob, ..] = KNOBS;
    knob.default = Some(Setting::Number(2.0));
    knob.see = "".into();
    assert_eq!(knob.check().len(), 2);
    knob.range = Range::Numbers([1.0, 1.0]);
    assert_eq!(knob.check().len(), 2);
}
