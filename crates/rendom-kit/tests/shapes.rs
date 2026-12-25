//! What every shape promises, tried at random places with extreme values.
use rendom_core::math::Vec3;
use rendom_core::random::{of_element, unit};
use rendom_core::{Name, Range, Setting};
use rendom_kit::{Shape, shapes, slang_files};
use std::collections::BTreeMap;

struct Dice(u32);
impl Dice {
    fn next(&mut self) -> f32 {
        self.0 += 1;
        unit(of_element(2024, self.0))
    }
    fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.next()
    }
    fn place(&mut self, half: Vec3) -> Vec3 {
        half.map(|h| self.between(-h, h))
    }
}

/// Values of a shape: each at its lowest, at its highest, or between.
fn values(shape: &Shape, dice: &mut Dice) -> Vec<f32> {
    let one = |dice: &mut Dice, range: &Range| {
        let Range::Numbers([low, high]) = *range else {
            panic!("no range")
        };
        match (3.0 * dice.next()) as u32 {
            0 => low,
            1 => high,
            _ => dice.between(low, high),
        }
    };
    shape.values.iter().map(|knob| one(dice, &knob.range)).collect()
}

/// A box from a tenth of a metre to a hundred, flat as a slab or up to twenty times as high as wide.
fn size(dice: &mut Dice) -> Vec3 {
    let wide = 10f32.powf(dice.between(-1.0, 1.7));
    let ratio = 20f32.powf(dice.between(-0.7, 1.0));
    [wide, wide * dice.between(0.4, 1.0), wide * ratio]
}

fn apart(a: Vec3, b: Vec3) -> f32 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>().sqrt()
}

/// Between two places the answer changes by no more than the way between them. So at any place it is no more than the way
/// to any point of the surface, where it is 0: never more than the truth, outside and inside.
#[test]
fn no_shape_says_more_than_the_distance_to_its_surface() {
    let mut dice = Dice(0);
    for shape in shapes() {
        let mut worst = 0.0f32;
        for case in 0..400 {
            let (values, size) = (values(&shape, &mut dice), size(&mut dice));
            let ask = |p: Vec3| shape.distance(p, size, case, &values).unwrap();
            let around = size.map(|x| 0.8 * x);
            // rounding of a number of this size
            let noise = 4e-6 * size.iter().fold(0.0f32, |a, b| a.max(*b));
            for pair in 0..400 {
                let a = dice.place(around);
                let b = match pair % 3 {
                    0 => dice.place(around),
                    n => {
                        let near = [0.0, 0.05, 0.004][n] * size[0].min(size[2]);
                        let by = dice.place([near; 3]);
                        std::array::from_fn(|i| a[i] + by[i])
                    }
                };
                let (way, change) = (apart(a, b), (ask(a) - ask(b)).abs());
                assert!(change.is_finite());
                assert!(
                    change <= way * 1.0001 + noise,
                    "{}: {change} over {way} m, {a:?} to {b:?}, size {size:?}, values {values:?}, seed {case}",
                    shape.name
                );
                if way > 100.0 * noise {
                    worst = worst.max(change / way);
                }
            }
        }
        println!("{}: changes by up to {worst:.4} m for each metre", shape.name);
        assert!(worst > 0.5, "{} walks in needlessly small steps", shape.name);
    }
}

/// With any values there is a body, it reaches from the floor of its box to near the top, and it stays inside.
#[test]
fn every_shape_fills_its_box_and_stays_in_it() {
    let mut dice = Dice(1 << 20);
    for shape in shapes() {
        for case in 0..300 {
            let (values, size) = (values(&shape, &mut dice), size(&mut dice));
            let ask = |p: Vec3| shape.distance(p, size, case, &values).unwrap();
            let half = size.map(|x| 0.5 * x);
            let tell = || format!("{}: size {size:?}, values {values:?}, seed {case}", shape.name);
            let mut heights = [f32::MAX, f32::MIN];
            for _ in 0..4000 {
                let p = dice.place(half);
                if ask(p) < 0.0 {
                    heights = [heights[0].min(p[2]), heights[1].max(p[2])];
                }
            }
            assert!(heights[0] < -0.8 * half[2], "nothing on the floor, {}", tell());
            assert!(heights[1] > 0.4 * half[2], "nothing near the top but {heights:?}, {}", tell());
            for _ in 0..600 {
                let mut p = dice.place(size);
                let axis = (3.0 * dice.next()) as usize % 3;
                p[axis] = half[axis] * 1.001 * if dice.next() < 0.5 { -1.0 } else { 1.0 };
                assert!(ask(p) > 0.0, "sticks out at {p:?}, {}", tell());
            }
        }
    }
}

#[test]
fn values_are_checked_by_name_and_range() {
    let rock = Shape::find("rock").unwrap();
    let set = |pairs: &[(&str, f32)]| -> BTreeMap<_, _> {
        let pairs = pairs.iter();
        pairs.map(|(name, value)| (Name::new(*name).unwrap(), *value)).collect()
    };
    let found = rock.values_of(&set(&[("sharp", 0.9), ("parts", 3.0)])).unwrap();
    assert_eq!(found, [0.9, 11.0, 3.0, 0.12, 0.0]);
    let error = rock.values_of(&set(&[("sharp", 4.0), ("shrap", 0.5)])).unwrap_err();
    assert_eq!((error.code.as_str(), error.more.len()), ("knob.unknown", 1));
    assert_eq!(error.more[0].code, "knob.outside");
    assert_eq!(
        rock.slang_struct(),
        "struct RockIn { float3 size; uint seed; float sharp; float faces; float parts; float soft; float ledges; };\n"
    );
    assert_eq!(Shape::find("round_tower").unwrap().slang_type(), "RoundTowerIn");
}

/// A film declares its shapes in the same form, and what cannot work is refused.
#[test]
fn a_film_declares_shapes_of_its_own() {
    let text = r#"{"name": "bell", "about": "a bell", "file": "bell.slang",
        "values": [{"name": "lip", "unit": "share", "range": [0, 1], "default": 0.3, "see": "how far the rim stands out"}]}"#;
    let mut bell: Shape = serde_json::from_str(text).unwrap();
    assert_eq!(bell.check(), []);
    assert_eq!(bell.values_of(&BTreeMap::new()).unwrap(), [0.3]);
    assert_eq!(bell.distance([0.0; 3], [1.0; 3], 1, &[0.3]), None);
    bell.name = Name::new("rock").unwrap();
    bell.values[0].name = "size".into();
    bell.values[0].default = Some(Setting::Three([0.0; 3]));
    let codes: Vec<String> = bell.check().into_iter().map(|error| error.code).collect();
    assert!(codes.contains(&"shape.name".to_owned()) && codes.contains(&"shape.value".to_owned()), "{codes:?}");
}

/// The text for the card has the function of each shape, and names every value the table has.
#[test]
fn the_text_for_the_card_uses_every_value() {
    let files = slang_files();
    for shape in shapes() {
        let name = format!("rendom/kit/{}.slang", shape.name);
        let (_, text) = files.iter().find(|(known, _)| *known == name).unwrap();
        let head = format!("float {}(float3 p, {} my)", shape.name, shape.slang_type());
        assert!(text.contains(&head), "{name}");
        for knob in &shape.values {
            assert!(text.contains(&format!("my.{}", knob.name)), "{name}: {}", knob.name);
        }
    }
}
