//! The state of the film at one tick: a pure function, no graphics card.

use crate::scene::{Build, Ease, Object, Scene, Shot};
use rendom_core::math::{Turn, Vec3, add, mix, rotate, scale};
use rendom_core::{Camera, Error, Failure, Name, ObjectId, Strikes, Tick, When};
use rendom_motion::pieces_at;
use std::collections::BTreeMap;

/// A box in the world, turned.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldBox {
    /// Its middle.
    pub middle: Vec3,
    /// From its own axes to the world.
    pub turn: Turn,
    /// Full width, depth and height. All zero: the thing is not there.
    pub size: Vec3,
}

impl WorldBox {
    /// Its eight corners in the world.
    pub fn corners(&self) -> [Vec3; 8] {
        std::array::from_fn(|corner| {
            let own = std::array::from_fn(|axis| {
                let side = if corner >> axis & 1 == 1 { 0.5 } else { -0.5 };
                side * self.size[axis]
            });
            add(self.middle, rotate(self.turn, own))
        })
    }
}

/// A named object at one tick.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectState {
    /// Its name.
    pub name: Name,
    /// Its number in the id layer.
    pub id: ObjectId,
    /// Where it is. A solid object is followed in flight. A thing of many pieces or points has
    /// the box it is built up to, at every moment; its pieces are not asked.
    pub space: WorldBox,
}

/// Everything about one tick that has a name.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameState {
    /// The moment.
    pub tick: Tick,
    /// The shot it lies in.
    pub shot: Name,
    /// The first tick after this shot. A shutter that is still open then closes here, so that
    /// no frame holds two cameras.
    pub shot_end: Tick,
    /// Open share of the frame's time.
    pub shutter: f32,
    /// The camera.
    pub camera: Camera,
    /// All objects, in the order of the scene.
    pub objects: Vec<ObjectState>,
    /// The tracks at this tick.
    pub values: BTreeMap<Name, f32>,
}

/// The state of the film at a tick. The same question always has the same answer; no other
/// tick is looked at.
pub fn state_at(scene: &Scene, strikes: &Strikes, tick: Tick) -> Result<FrameState, Error> {
    let (shot, shot_end) = shot_at(scene, strikes, tick)?;
    let keys = shot
        .camera
        .iter()
        .map(|key| (&key.at, key.ease, key.camera));
    let camera = between(keys, strikes, tick, |a, b, t| {
        let number = |a: f32, b: f32| a + (b - a) * t;
        Camera {
            pos: mix(a.pos, b.pos, t),
            target: mix(a.target, b.target, t),
            vfov: number(a.vfov, b.vfov),
            focus: number(a.focus, b.focus),
            aperture: number(a.aperture, b.aperture),
            shift: std::array::from_fn(|i| number(a.shift[i], b.shift[i])),
        }
    })?;
    let objects = scene
        .objects
        .iter()
        .map(|object| {
            Ok(ObjectState {
                name: object.name.clone(),
                id: object.id(),
                space: space_at(object, strikes, tick)?,
            })
        })
        .collect::<Result<_, Error>>()?;
    let values = scene
        .tracks
        .iter()
        .map(|(name, track)| {
            let keys = track.keys.iter().map(|key| (&key.at, key.ease, key.value));
            let value = between(keys, strikes, tick, |a, b, t| a + (b - a) * t)?;
            Ok((name.clone(), value))
        })
        .collect::<Result<_, Error>>()?;
    Ok(FrameState {
        tick,
        shot: shot.name.clone(),
        shot_end,
        shutter: shot.shutter,
        camera,
        objects,
        values,
    })
}

fn shot_at<'a>(scene: &'a Scene, strikes: &Strikes, tick: Tick) -> Result<(&'a Shot, Tick), Error> {
    for shot in &scene.shots {
        let (from, to) = (shot.from.resolve(strikes)?, shot.to.resolve(strikes)?);
        if (from..to).contains(&tick) {
            return Ok((shot, to));
        }
    }
    Err(Error::new(
        Failure::NotFound,
        "clock.outside",
        format!("no shot at tick {} ({:.3} s)", tick.0, tick.seconds()),
        "rendom scene show",
    ))
}

fn space_at(object: &Object, strikes: &Strikes, tick: Tick) -> Result<WorldBox, Error> {
    let own = WorldBox {
        middle: object.at,
        turn: object.turn(),
        size: object.size,
    };
    let Build::Solid { .. } = object.build else {
        return Ok(own);
    };
    let (table, graph) = object.pieces().expect("a solid object has one piece");
    let rest = table.pieces(object.id())?[0];
    let now = pieces_at(&table, object.id(), graph, strikes, tick)?[0];
    Ok(WorldBox {
        middle: rest.middle(&now),
        turn: now.turn,
        size: now.size,
    })
}

/// The value of a list of keys at a tick.
fn between<'a, T: Copy>(
    keys: impl Iterator<Item = (&'a When, Ease, T)>,
    strikes: &Strikes,
    tick: Tick,
    mix: impl Fn(T, T, f32) -> T,
) -> Result<T, Error> {
    let mut last: Option<(Tick, Ease, T)> = None;
    for (at, ease, value) in keys {
        let at = at.resolve(strikes)?;
        match last {
            _ if at <= tick => last = Some((at, ease, value)),
            None => return Ok(value),
            Some((_, Ease::Hold, before)) => return Ok(before),
            Some((from, Ease::Line, before)) => {
                let share = (tick - from).0 as f64 / (at - from).0 as f64;
                return Ok(mix(before, value, share as f32));
            }
        }
    }
    last.map(|(_, _, value)| value).ok_or_else(|| {
        Error::new(
            Failure::Refused,
            "scene.no_keys",
            "a track or camera has no keys",
            "give it at least one key",
        )
    })
}

impl FrameState {
    /// The state of an object by name.
    pub fn object(&self, name: &str) -> Option<&ObjectState> {
        self.objects
            .iter()
            .find(|object| object.name.as_str() == name)
    }

    /// The box along the world's axes around several objects: lowest and highest corner.
    /// Things that are not there do not count. `None` if nothing is left.
    pub fn bounds<'a>(&self, names: impl IntoIterator<Item = &'a str>) -> Option<[Vec3; 2]> {
        let boxes = names.into_iter().filter_map(|name| self.object(name));
        let there = boxes.filter(|object| object.space.size != scale([1.0; 3], 0.0));
        there
            .flat_map(|object| object.space.corners())
            .fold(None, |bounds, corner| {
                let [low, high] = bounds.unwrap_or([corner; 2]);
                Some([
                    std::array::from_fn(|i| low[i].min(corner[i])),
                    std::array::from_fn(|i| high[i].max(corner[i])),
                ])
            })
    }
}
