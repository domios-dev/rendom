//! The colours of a look from shadow to light, as they are written and as shaders read them.

use rendom_scene::{Look, MOST_BANDS};
use serde_json::{Value, json};

fn look(bands: Value) -> Result<Look, String> {
    serde_json::from_value(json!({"kind": "material.film", "surface": "a.slang", "values": {"dark": 0.5, "bands": bands}}))
        .map_err(|error| error.to_string())
}

#[test]
fn bands_fill_eight_rows_and_are_written_as_they_were() {
    let own = look(json!([[0.0, 0.0, 0.25], [0.5, 0.5, 0.25], [1.0, 0.75, 0.5, 0.75]])).unwrap();
    let all = own.bands().unwrap();
    assert_eq!(all.len(), 4 * MOST_BANDS);
    // without a word of its own a colour takes its share of the light
    assert_eq!(all[..12], [0.0, 0.0, 0.25, 0.0, 0.5, 0.5, 0.25, 1.0 / 3.0, 1.0, 0.75, 0.5, 0.75]);
    assert!(all[12..].chunks(4).all(|row| row[..3] == all[8..11] && row[3] > 1.0));
    let text = serde_json::to_value(&own).unwrap();
    assert_eq!(text["values"]["bands"].as_array().unwrap().len(), 3);
    assert_eq!(serde_json::from_value::<Look>(text).unwrap(), own);
}

#[test]
fn bands_that_say_nothing_clear_are_refused() {
    let nine = vec![[0.1, 0.2, 0.3]; 9];
    for (wrong, word) in [
        (json!(nine), "9 colours"),
        (json!([[0.1, 0.2]]), "[red, green, blue]"),
        (json!([[0.1, 0.2, -0.3]]), "below 0"),
        (json!([[0.1, 0.2, 0.3, 0.2]]), "begins at 0"),
        (json!([[0.1, 0.2, 0.3, 0.0], [0.1, 0.2, 0.3, 0.0]]), "above the one before"),
        (json!([[0.1, 0.2, 0.3, 0.0], [0.1, 0.2, 0.3, 1.5]]), "none above 1"),
    ] {
        let error = look(wrong.clone()).unwrap_err();
        assert!(error.contains(word), "{wrong}: {error}");
    }
}

/// The fog has a value of the same name, and it is a number.
#[test]
fn a_number_of_this_name_stays_a_number() {
    let text = json!({"kind": "air.fog", "values": {"bands": 0.02}});
    let fog: Look = serde_json::from_value(text.clone()).unwrap();
    assert!(fog.bands().is_none() && fog.values.values().next().unwrap() == &[0.02]);
    assert_eq!(serde_json::to_string(&fog).unwrap(), text.to_string());
}
