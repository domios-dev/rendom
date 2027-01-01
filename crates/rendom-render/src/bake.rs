//! When light is baked onto the resting stones, and when a bake is used again.
//!
//! What a bake is, stands in `rendom-look/slang/bake.slang`. Whether a frame has one, and which, follows from the film
//! and the number of the frame alone, never from what was drawn before. So a frame drawn by itself is the same; it only
//! has to make its bake first. A bake has a digest of everything it was made from, and without the same digest it is
//! made anew.

use crate::identity::{ENGINE, FilmIdentity, FrameInputs, json};
use crate::parts::{Film, Group, World};
use crate::pictures::Pictures;
use crate::quality::Quality;
use rendom_core::{Digest, Error, Name, PieceRest, Tick};
use rendom_gpu::{Buffer, Device, Memory as Place};
use rendom_graph::Graph as Passes;
use rendom_look::{Baked, BakedCells, Look, first_cells};
use rendom_motion::Motion;
use rendom_scene::FrameState;
use std::collections::BTreeMap;

/// What has been baked last.
struct Made {
    key: Digest,
    first: Buffer,
    light: Buffer,
    cells: u32,
    rows: u32,
    dawn: bool,
}

pub(crate) struct Baker {
    gpu: Device,
    film: Option<FilmIdentity>,
    made: Option<Made>,
}

/// The bake of a frame.
#[derive(Clone, Copy)]
pub(crate) struct Plan {
    pub key: Digest,
    /// It is not there yet.
    pub make: bool,
}

/// Its buffers inside the graph of a frame.
pub(crate) struct Bound {
    pub cells: BakedCells,
    pub baked: Baked,
}

impl Baker {
    pub fn new(gpu: &Device) -> Self {
        Self {
            gpu: gpu.clone(),
            film: None,
            made: None,
        }
    }

    /// The bake that belongs to a frame, or `None` if it has none. `rest` holds the resting pieces of each group.
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        &mut self,
        look: &Look,
        film: Film,
        world: &World,
        rest: &[Vec<PieceRest>],
        shaders: &[(String, Digest)],
        frame: u32,
        ticks: &[Tick],
        states: &[FrameState],
        stand: bool,
        pictures: Option<Digest>,
    ) -> Result<Option<Plan>, Error> {
        // `stand`: no picture out of a file is another one in the frames beside this one; `pictures`: what they show
        if !stand || !states.iter().all(|state| look.bakes(state)) {
            return Ok(None);
        }
        let dawn = look.dawn_track();
        let Some(values) = standing_values(film, frame, states, dawn.as_ref())? else {
            return Ok(None);
        };
        let Some(takes) = resting_groups(film, &world.groups, ticks, &states[0])? else {
            return Ok(None);
        };
        let common = self.film.get_or_insert_with(|| {
            // size and samples of the picture have no say in a bake
            let quality = Quality::named(Quality::DEFAULT).expect("it has a name");
            FrameInputs {
                frame: 0,
                scene: film.scene,
                time: film.time,
                shaders,
                quality: &quality,
                caches: &[],
                            pictures: Pictures::none(),
                engine: ENGINE,
                tracing: "",
            }
            .film()
        });
        let key = Digest::of_parts([
            ("film", common.frame(0).0.as_slice()),
            ("groups", json(&takes).as_slice()),
            ("values", json(&values).as_slice()),
            ("pictures", json(&pictures).as_slice()),
        ]);
        if self.made.as_ref().is_some_and(|made| made.key == key) {
            return Ok(Some(Plan { key, make: false }));
        }
        let rows = rest.iter().zip(&takes);
        let rows = rows.flat_map(|(rows, takes)| rows.iter().map(|rest| (rest, *takes)));
        let first = first_cells(rows);
        let cells = first[first.len() - 1];
        let layers = 1 + u64::from(dawn.is_some());
        let light = 12 * u64::from(cells) * layers;
        let made = self
            .gpu
            .upload("first cells", &first)
            .and_then(|first_cells| {
                Ok(Made {
                    key,
                    first: first_cells,
                    light: self.gpu.buffer("baked light", light, Place::Device)?,
                    cells,
                    rows: first.len() as u32 - 1,
                    dawn: dawn.is_some(),
                })
            });
        // every frame of the film that has this bake needs it, so there is no way without it
        self.made = Some(made.map_err(crate::error::of_card)?);
        Ok(Some(Plan { key, make: true }))
    }

    /// The buffers of the bake that [`Baker::plan`] has named.
    pub fn bind(&self, g: &mut Passes) -> Bound {
        let made = self.made.as_ref().expect("a plan has a bake");
        let (first, light) = (g.buffer(&made.first), g.buffer(&made.light));
        Bound {
            cells: BakedCells {
                first,
                rows: made.rows,
                count: made.cells,
            },
            baked: Baked {
                first,
                light,
                cells: made.cells,
                dawn: made.dawn,
            },
        }
    }

    /// What the bake takes on the card, in bytes.
    pub fn bytes(&self) -> u64 {
        let made = self.made.as_ref();
        made.map_or(0, |made| made.first.size() + made.light.size())
    }

    /// A frame did not come to its end: nobody knows what the bake holds.
    pub fn forget(&mut self) {
        self.made = None;
    }
}

/// The tracks without that of the dawn, if none of them changes around this frame: from the frame before to the frame
/// after it. While a window flares there is no bake, or there would be a new one for each frame.
fn standing_values(
    film: Film,
    frame: u32,
    states: &[FrameState],
    dawn: Option<&rendom_core::Name>,
) -> Result<Option<BTreeMap<rendom_core::Name, f32>>, Error> {
    let of = |state: &FrameState| {
        let mut values = state.values.clone();
        if let Some(dawn) = dawn {
            values.remove(dawn);
        }
        values
    };
    let first = of(&states[0]);
    if states[1..].iter().any(|state| of(state) != first) {
        return Ok(None);
    }
    let near = changes_near(film, frame, &states[0], dawn);
    Ok((!near).then_some(first))
}

/// Does a track without that of the dawn have another value one frame before or after this one, in the same shot?
/// `first` is the state at the tick of the frame. The identity of a frame asks this too.
pub(crate) fn changes_near(
    film: Film<'_>,
    frame: u32,
    first: &FrameState,
    dawn: Option<&Name>,
) -> bool {
    [i64::from(frame) - 1, i64::from(frame) + 1]
        .into_iter()
        .any(|near| {
            let tick = film.time.rate.frame_to_tick(near);
            if near < 0 || tick >= film.time.end {
                return false;
            }
            // before the first shot and behind the last one there is nothing
            let Ok(state) = film.state_at(tick) else {
                return false;
            };
            let differs = |(name, value): (&Name, &f32)| {
                Some(name) != dawn && first.values.get(name) != Some(value)
            };
            state.shot == first.shot && state.values.iter().any(differs)
        })
}

/// Which groups take part: those that rest as a whole. One that moves as a whole, such as snow, stays out. `None`: a
/// group rests in part, so it is just being built or taken down, or a lamp moves.
fn resting_groups(
    film: Film,
    groups: &[Group],
    ticks: &[Tick],
    state: &FrameState,
) -> Result<Option<Vec<bool>>, Error> {
    if film.rows.is_some_and(|rows| rows.shots.values().any(|shot|
        shot.bodies.values().any(|table| table.column("place").is_some())
    )) {
        return Ok(None);
    }
    let open = *ticks.iter().min().expect("a frame has a sample");
    let close = *ticks.iter().max().expect("a frame has a sample");
    let mut takes = Vec::new();
    for group in groups {
        // a form that still changes or a skinned mesh gives another light each time
        if group.changes_after(open) || group.skinned {
            return Ok(None);
        }
        let motion = Motion::new(&group.table, &group.graph, &film.time.strikes)?;
        let landed = motion.landed(open, close);
        // a stone that lies still and cools gives another light in each frame
        let whole = motion.still(&film.scene.film.operators, open, close) == group.table.rows();
        if !whole && (landed > 0 || is_lamp(film, group, state)) {
            return Ok(None);
        }
        // a body in a copy has no light of its own to keep, and that of a mesh does not lie on its box
        takes.push(whole && !group.copies && !group.mesh);
    }
    Ok(takes.contains(&true).then_some(takes))
}

fn is_lamp(film: Film, group: &Group, state: &FrameState) -> bool {
    let object = film.scene.objects.iter().find(|o| o.id() == group.object);
    let Some(name) = object.map(|object| &object.look) else {
        return false;
    };
    let pane = film.scene.looks.get(name);
    let pane = pane.is_some_and(|look| look.kind.as_str() == "material.pane");
    let glow = rendom_core::Name::new(&format!("{name}.glow")).ok();
    let glow = glow.and_then(|glow| state.values.get(&glow));
    pane && glow != Some(&0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_core::FilmTime;
    use rendom_scene::{Scene, state_at};
    use serde_json::json;

    #[test]
    fn resting_groups_skips_when_a_skinned_actor_is_present() {
        let scene_json = json!({
            "schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 1,
            "objects": [
                {"name": "floor", "class": "ground", "size": [4, 4, 1], "at": [0, 0, -0.5], "look": "stone",
                    "build": {"kind": "solid"}},
                {"name": "actor", "class": "free", "size": [1, 1, 2], "at": [0, 0, 1], "look": "stone",
                    "build": {"kind": "solid"}}
            ],
            "looks": {"stone": {"kind": "material.slate", "values": {}}},
            "shots": [{"name": "s", "from": 0, "to": 2, "shutter": 0.5,
                "camera": [{"at": 0, "pos": [0, -5, 2], "target": [0, 0, 1], "vfov": 40, "aperture": 0.0, "focus": 5}]}]
        });
        let time_json = json!({"rate": [24, 1], "end": 96000, "strikes": {}});
        let scene = Scene::read("scene.json", &scene_json.to_string()).unwrap();
        let time = FilmTime::read("time.json", &time_json.to_string()).unwrap();
        let groups: Vec<Group> = scene.by_name().into_iter().map(|object| {
            let (table, graph) = object.pieces().unwrap();
            Group {
                object: object.id(),
                table,
                graph: graph.clone(),
                first: 0,
                casts: object.casts,
                copies: false,
                hanging: None,
                changes: Vec::new(),
                mesh: object.name.as_str() == "actor",
                skinned: object.name.as_str() == "actor",
                keyed: !object.keys.is_empty(),
                stored: None,
                still: None,
            }
        }).collect();
        let state = state_at(&scene, &time.strikes, Tick(0)).unwrap();
        let film = Film { folder: std::path::Path::new("."), scene: &scene, time: &time, rows: None };
        let takes = resting_groups(film, &groups, &[Tick(0)], &state).unwrap();
        assert_eq!(takes, None, "skinned actor changes light each frame, so resting bounce light must not be baked");
    }
}
