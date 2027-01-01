use super::order::Order;
use rendom_core::{FilmTime, Name, Tick};
use rendom_scene::{Draft, Scene, SceneId, act_strikes};
use serde_json::{Value, json};
use std::path::Path;

pub(crate) fn authored() -> Value {
    let mut scene: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/first/scene.json"
    )).unwrap();
    scene["objects"] = json!([
        {"name":"box","class":"block","size":[0.4,0.4,0.4],"at":[0,0,0.2],"look":"dark_floor"},
        {"name":"lamp","class":"block","size":[0.2,0.2,0.4],"at":[3,0,0.2],"look":"dark_floor"},
        {"name":"stone","class":"block","size":[0.5,0.5,0.4],"at":[1.5,0,0.2],"look":"dark_floor"}
    ]);
    scene.as_object_mut().unwrap().remove("groups");
    scene["acts"] = json!([
        {"name":"to_lamp","who":"box","do":"walk_to","from":0,"to":"lamp",
            "by":[[1,0.7,0.2],[1.9,0.7,0.2]],"stop":0.9}
    ]);
    scene["shots"][0]["camera"][1]["at"] = json!("to_lamp.ends");
    scene["tracks"]["window_light"][1]["at"] = json!("to_lamp.ends");
    scene
}

pub(crate) fn draft(value: &Value) -> Draft {
    let text = serde_json::to_string_pretty(value).unwrap();
    let scene = Scene::read("scene.json", &text).unwrap();
    let time: FilmTime =
        serde_json::from_str(include_str!("../../../tests/fixtures/first/time.json")).unwrap();
    Draft::new(SceneId::of(0, &scene, &time), scene, time, Path::new("."))
        .unwrap().with_source("scene.json".into(), &text)
}

#[test]
fn camera_and_track_wait_for_the_walk_but_a_destination_key_can_form_a_circle() {
    let mut value = authored();
    let scene = draft(&value);
    let mut strikes = scene.time().strikes.clone();
    let mut order = Order::new(&scene).unwrap();
    let (act, _) = order.next(&scene, &strikes).unwrap().unwrap();
    assert_eq!(act.name.as_str(), "to_lamp");
    let [starts, ends] = act_strikes(&act.name);
    strikes.0.extend([(starts, Tick(0)), (ends, Tick(96_000))]);
    assert!(order.next(&scene, &strikes).unwrap().is_none());

    value["objects"][1]["keys"] = json!([{"at":"to_lamp.ends","pos":[4,0,0.2]}]);
    let scene = draft(&value);
    let fault = Order::new(&scene).unwrap().next(&scene, &scene.time().strikes).unwrap_err();
    assert_eq!(fault.code, "act.circle");
    assert!(fault.message.contains("lamp.keys[0]"));
    assert_ne!(fault.place, fault.more[0].place);
}

#[test]
fn an_act_can_wait_for_a_key_that_waits_for_another_act() {
    let mut value = authored();
    value["objects"][1]["keys"] = json!([{"at":"move_stone.ends","pos":[4,0,0.2]}]);
    value["acts"].as_array_mut().unwrap().push(json!({
        "name":"move_stone","who":"stone","from":0,"do":"stand"
    }));
    let scene = draft(&value);
    let mut strikes = scene.time().strikes.clone();
    let mut order = Order::new(&scene).unwrap();
    let (act, _) = order.next(&scene, &strikes).unwrap().unwrap();
    assert_eq!(act.name, Name::new("move_stone").unwrap());
    strikes.0.extend(act_strikes(&act.name).map(|name| (name, Tick(0))));
    let (act, _) = order.next(&scene, &strikes).unwrap().unwrap();
    assert_eq!(act.name.as_str(), "to_lamp");
}
