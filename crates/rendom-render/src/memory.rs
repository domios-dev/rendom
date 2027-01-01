//! What is calculated once and kept: the light of everything that rests.
//!
//! While the camera stands still each sample sends the same rays in every frame ([`Look::repeats`]). So the
//! light of a path that has met nothing but resting things is the same number, and it is kept on the card: 16 bytes
//! for each pixel of a sample. The fog before the first thing, and water with all that is seen in it, are drawn anew.
//!
//! **Nothing is ever judged to be "still valid".** What is kept has a key, a digest of everything it was made from.
//! A frame makes its own key and compares. Without the same key everything is calculated, so a frame is the same to
//! the bit drawn alone, in any order, by any process, with the memory on or off. A memory lives in one process: two
//! cards never give equal bits, so it is neither written to disk nor sent.

use crate::bake;
use crate::identity::{ENGINE, FilmIdentity, FrameInputs, json};
use crate::parts::{Film, Group, World};
use crate::pictures::Pictures;
use crate::quality::Quality;
use rendom_core::{Digest, Error, Failure, PieceRest, Strikes, Tick};
use rendom_gpu::{Buffer, Device, Memory as Place};
use rendom_graph::Graph as Passes;
use rendom_look::{Look, MEMORY_BYTES, Memory};
use rendom_motion::{Motion, Operator};
use rendom_scene::FrameState;
use serde::Serialize;

/// Room left on the card for the passes of two frames under way, in bytes. What is kept takes only what lies above.
const ROOM_FOR_FRAMES: u64 = 3 << 30;
/// Said when some samples, or all, found no place.
const NO_ROOM: &str = "no more room on the card";
/// From so many moving rows on their proof is shared among threads.
const ROWS_OF_A_THREAD: usize = 2048;

/// What the memory did for a frame.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Remembered {
    /// Samples whose resting light was read and not calculated.
    pub read: u32,
    /// Samples whose resting light was calculated and kept.
    pub stored: u32,
    /// What all kept samples take on the card, in bytes.
    pub bytes: u64,
    /// What the system would still have let this process use when the frame began, in bytes.
    pub room: u64,
    /// Why not everything was read; empty when it was.
    pub why: &'static str,
}

struct Slot {
    kept: Buffer,
    key: Option<Digest>,
}

/// The kept samples of one renderer.
pub(crate) struct Keeper {
    gpu: Device,
    on: bool,
    /// More than the switch: the most samples to keep, for tests and small cards.
    most: u32,
    /// Everything the frames have in common; made when it is first needed, because it reads the whole scene.
    film: Option<FilmIdentity>,
    /// The resting pieces of each group.
    rest: Vec<Vec<PieceRest>>,
    slots: Vec<Option<Slot>>,
    /// Counts up when a frame has failed: whoever read what it had written has no picture either.
    age: u64,
}

/// What a frame does with the memory.
pub(crate) struct Plan {
    keys: Vec<Digest>,
    pending: Vec<(usize, Digest)>,
    pub bake: Option<bake::Plan>,
    pub done: Remembered,
}

/// Belongs to a frame under way. The default has no dependencies on earlier frames.
#[derive(Clone, Copy, Default)]
pub(crate) struct Taken {
    age: u64,
    read: bool,
}

impl Keeper {
    pub fn new(gpu: &Device, film: Film, world: &World) -> Result<Self, Error> {
        let rest: Vec<Vec<PieceRest>> = if !world.at_hand.is_empty() {
            world
                .groups
                .iter()
                .map(|group| {
                    let first = group.first as usize;
                    world.at_hand[first..first + group.table.rows()].to_vec()
                })
                .collect()
        } else {
            world
                .groups
                .iter()
                .map(|group| group.table.pieces(group.object))
                .collect::<Result<_, _>>()?
        };
        Ok(Self {
            gpu: gpu.clone(),
            on: film.scene.film.picture.is_none(),
            most: u32::MAX,
            film: None,
            rest,
            slots: Vec::new(),
            age: 0,
        })
    }

    /// Keeps at most so many samples from now on; 0 turns the memory off.
    pub fn keep(&mut self, most: u32) {
        self.most = most;
        // the first sample is never kept, so the others count from 1
        self.slots.truncate((most as usize).saturating_add(1));
    }

    /// Gives the room on the card back. Frames under way have read what they needed.
    pub fn release(&mut self) {
        self.slots.clear();
    }

    /// The resting pieces of each group.
    pub fn rest(&self) -> &[Vec<PieceRest>] {
        &self.rest
    }

    /// Makes the keys of a frame. `states` and `ticks` are those of its samples, or one entry when all
    /// `rounds` share the same moment (closed shutter).
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        &mut self,
        look: &Look,
        film: Film,
        world: &World,
        quality: &Quality,
        shaders: &[(String, Digest)],
        rounds: u32,
        ticks: &[Tick],
        states: &[FrameState],
        bake: Option<bake::Plan>,
        pictures: Option<Digest>,
    ) -> Result<Plan, Error> {
        let mut plan = Plan {
            keys: Vec::new(),
            pending: Vec::new(),
            bake,
            done: Remembered::default(),
        };
        plan.done.why = if self.most == 0 {
            "the memory is off"
        } else if !self.on {
            // it reads what the camera meets in every sample
            "a last pass of the film needs every hit"
        } else if rounds < 2 {
            "one sample alone is always calculated"
        } else if !states.iter().all(|state| look.repeats(state)) {
            "the camera moves, a shader of the film asks for the time, or `still` of the finish is 0"
        } else {
            match pieces(
                &world.groups,
                &self.rest,
                &film.scene.film.operators,
                &film.time.strikes,
                ticks,
            )? {
                None => "pieces move",
                Some(pieces) => {
                    let film = self.film.get_or_insert_with(|| {
                        let inputs = FrameInputs {
                            frame: 0,
                            scene: film.scene,
                            time: film.time,
                            shaders,
                            quality,
                            caches: &[],
                            pictures: Pictures::none(),
                            engine: ENGINE,
                            tracing: "",
                        };
                        inputs.film()
                    });
                    let film = film.frame(0);
                    let bake = bake.map(|bake| bake.key);
                    plan.keys = (0..rounds as usize)
                        .map(|sample| {
                            let state = if states.len() == 1 {
                                &states[0]
                            } else {
                                &states[sample]
                            };
                            key(&film, sample, state, &pieces, bake, pictures)
                        })
                        .collect();
                    "no frame before this one has kept the same light"
                }
            }
        };
        let (used, most) = self.gpu.memory_use();
        plan.done.room = most.saturating_sub(used);
        Ok(plan)
    }

    /// What a sample does. `taken` are the bytes that the passes of frames before this one hold already.
    pub fn sample(
        &mut self,
        g: &mut Passes,
        plan: &mut Plan,
        sample: usize,
        pixels: u32,
        taken: u64,
    ) -> Memory {
        // the layers of a frame are made of the hits of its first sample
        if sample == 0 || sample > self.most as usize {
            return Memory::Off;
        }
        let Some(key) = plan.keys.get(sample) else {
            return Memory::Off;
        };
        if self.slots.len() <= sample {
            self.slots.resize_with(sample + 1, || None);
        }
        if self.slots[sample].is_none() {
            let bytes = MEMORY_BYTES * u64::from(pixels);
            let (used, most) = self.gpu.memory_use();
            let room = most.saturating_sub(used) + taken;
            let kept = (room >= ROOM_FOR_FRAMES + bytes)
                .then(|| self.gpu.buffer("kept light", bytes, Place::Device).ok());
            self.slots[sample] = kept.flatten().map(|kept| Slot { kept, key: None });
        }
        let Some(slot) = &self.slots[sample] else {
            plan.done.why = NO_ROOM;
            return Memory::Off;
        };
        plan.done.bytes += slot.kept.size();
        let kept = g.buffer(&slot.kept);
        if slot.key == Some(*key) {
            plan.done.read += 1;
            if plan.done.stored == 0 && plan.done.why != NO_ROOM {
                plan.done.why = "";
            }
            return Memory::Read(kept);
        }
        plan.done.stored += 1;
        plan.pending.push((sample, *key));
        Memory::Store(kept)
    }

    /// The frame is on the card, so whatever comes after it finds what it has kept.
    pub fn started(&mut self, plan: &Plan) -> Taken {
        for (sample, key) in &plan.pending {
            if let Some(slot) = &mut self.slots[*sample] {
                slot.key = Some(*key);
            }
        }
        Taken {
            age: self.age,
            read: plan.done.read > 0 || plan.bake.is_some_and(|bake| !bake.make),
        }
    }

    /// A frame has failed on the card: nobody knows what lies in the memory.
    pub fn forget(&mut self) {
        self.age += 1;
        self.release();
    }

    /// Refuses the picture of a frame that has read what a failed one had left.
    pub fn check(&self, taken: Taken) -> Result<(), Error> {
        if taken.read && taken.age != self.age {
            return Err(Error::new(
                Failure::Engine,
                "render.memory_lost",
                "a frame before this one failed, and this one had read what it kept",
                "draw this frame again; it is calculated whole then",
            ));
        }
        Ok(())
    }
}

/// A digest of where every piece is that light notices, or `None` when one of them moves between these ticks. `rest` holds the resting
/// pieces of each group.
fn pieces(
    groups: &[Group],
    rest: &[Vec<PieceRest>],
    operators: &[Operator],
    strikes: &Strikes,
    ticks: &[Tick],
) -> Result<Option<Digest>, Error> {
    let open = *ticks.iter().min().expect("a frame has a sample");
    let close = *ticks.iter().max().expect("a frame has a sample");
    let mut parts: Vec<Vec<u8>> = Vec::new();
    for (group, rest) in groups.iter().zip(rest) {
        // no kept light has met it, and every sample asks anew whether it stands before what is kept
        if !group.casts {
            continue;
        }
        // a skinned mesh changes its triangles with time even when its box stands still
        if group.skinned || group.keyed {
            return Ok(None);
        }
        // which form its triangles have, and that they keep it in this frame
        let form = |tick: Tick| group.changes.partition_point(|change| *change <= tick) as u64;
        if form(open) != form(close) {
            return Ok(None);
        }
        parts.push(form(open).to_le_bytes().to_vec());
        let motion = Motion::new(&group.table, &group.graph, strikes)?
            .with_stored(group.stored.as_deref().map(|s| s as _));
        let landed = motion.landed(open, close);
        // which structure a piece lies in decides which box is met first where two touch
        parts.push((landed as u64).to_le_bytes().to_vec());
        // what has landed is proved, unless it cools or fades where it lies
        let still = motion.still(operators, open, close);
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let share = (rest.len() - still).div_ceil(threads).max(ROWS_OF_A_THREAD);
        let starts = (still..rest.len()).step_by(share);
        let standing = std::thread::scope(|scope| {
            let motion = &motion;
            let asked: Vec<_> = starts
                .map(|first| {
                    let rows = first..(first + share).min(rest.len());
                    scope.spawn(move || motion.standing(rest, rows, ticks))
                })
                .collect();
            asked
                .into_iter()
                .map(|thread| thread.join().expect("a plain calculation"))
                .collect::<Option<Vec<_>>>()
        });
        let Some(standing) = standing else {
            return Ok(None);
        };
        // one part for each group, however many threads this machine has
        parts.push(bytemuck::cast_slice(&standing.concat()).to_vec());
    }
    let parts = parts.iter().map(|part| ("pieces", part.as_slice()));
    Ok(Some(Digest::of_parts(parts)))
}

/// Everything the light of a sample is made from.
fn key(
    film: &Digest,
    sample: usize,
    state: &FrameState,
    pieces: &Digest,
    bake: Option<Digest>,
    pictures: Option<Digest>,
) -> Digest {
    Digest::of_parts([
        ("pictures", json(&pictures).as_slice()),
        ("bake", json(&bake).as_slice()),
        ("film", film.0.as_slice()),
        ("sample", (sample as u64).to_le_bytes().as_slice()),
        ("camera", json(&state.camera).as_slice()),
        ("values", json(&state.values).as_slice()),
        ("pieces", pieces.0.as_slice()),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_core::FilmTime;
    use rendom_core::time::sample_tick;
    use rendom_scene::{Scene, state_at};
    use serde_json::{Value, json};

    fn film() -> Value {
        json!({"schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 3,
            "objects": [{"name": "wall", "class": "wall", "size": [4, 1, 2], "at": [0, 0, 1], "look": "stone",
                "build": {"kind": "pieces",
                    "table": {"id": {"u32": [1, 2]}, "seed": {"u32": [5, 6]},
                        "rest_place": {"vec3": [[-1, 0, 0], [1, 0, 0]]}, "full_size": {"vec3": [[1.9, 1, 2], [1.9, 1, 2]]},
                        "start_place": {"vec3": [[-5, 0, 4], [5, 0, 4]]}, "spin": {"vec3": [[0, 0, 1], [0, 1, 0]]},
                        "lift": {"f32": [1, 1]}, "arrive": {"i32": [-9600, 0]}},
                    "operators": [{"name": "fly", "operator": "arrival", "set": {"land": "hit", "flight": 0.5, "power": 2}}]}}],
            "looks": {"stone": {"kind": "material.slate", "values": {}},
                "lamp": {"kind": "light.key", "values": {"direction": [0, -1, 1], "strength": 1}}},
            "tracks": {"lamp.strength": [{"at": 0, "value": 1, "ease": "hold"}, {"at": 2, "value": 1}, {"at": 2.5, "value": 3}]},
            "shots": [{"name": "s", "from": 0, "to": 5, "shutter": 0.5,
                "camera": [{"at": 0, "pos": [0, -9, 2], "target": [0, 0, 1], "vfov": 40, "aperture": 0.01, "focus": 9}]}]})
    }

    /// The key of the second sample of a frame, or `None` when something moves.
    fn key_of(film: &Value, quality: &Quality, shader: &[u8], frame: i64) -> Option<Digest> {
        let scene = Scene::read("scene.json", &film.to_string()).unwrap();
        let time = json!({"rate": [24, 1], "end": 240000, "strikes": {"hit": 48000}});
        let time = FilmTime::read("time.json", &time.to_string()).unwrap();
        keys_of(&scene, &time, quality, shader, &[frame])[0]
    }

    fn keys_of(
        scene: &Scene,
        time: &FilmTime,
        quality: &Quality,
        shader: &[u8],
        frames: &[i64],
    ) -> Vec<Option<Digest>> {
        let groups = scene.objects.iter().filter_map(|object| {
            let (table, graph) = object.pieces()?;
            Some(Group {
                object: object.id(),
                table,
                graph: graph.clone(),
                first: 0,
                casts: object.casts,
                changes: Vec::new(),
                mesh: false,
                skinned: false,
                keyed: !object.keys.is_empty(),
                copies: false,
                hanging: None,
                stored: None,
                still: None,
            })
        });
        let groups: Vec<Group> = groups.collect();
        let rest: Vec<_> = groups
            .iter()
            .map(|g| g.table.pieces(g.object).unwrap())
            .collect();
        let inputs = FrameInputs {
            frame: 0,
            scene,
            time,
            shaders: &[("a.slang".into(), Digest::of(shader))],
            quality,
            caches: &[],
                            pictures: Pictures::none(),
            engine: ENGINE,
            tracing: "",
        };
        let film = inputs.film().frame(0);
        let of = |frame: &i64| {
            let open = time.rate.frame_to_tick(*frame);
            let ticks: Vec<Tick> = (0..quality.samples)
                .map(|sample| sample_tick(open, Tick(1000), sample))
                .collect();
            let pieces =
                pieces(&groups, &rest, &scene.film.operators, &time.strikes, &ticks).unwrap()?;
            let state = state_at(scene, &time.strikes, ticks[1]).unwrap();
            Some(key(&film, 1, &state, &pieces, None, None))
        };
        frames.iter().map(of).collect()
    }

    #[test]
    fn a_moving_caster_disables_kept_light() {
        let mut scene = film();
        scene["objects"][0]["keys"] = json!([
            {"at":0,"pos":[0,0,1]}, {"at":2,"pos":[2,0,1]}
        ]);
        let quality = Quality { samples: 4, ..Quality::named(Quality::DEFAULT).unwrap() };
        assert_eq!(key_of(&scene, &quality, b"", 75), None);
    }

    /// How many frames of a film find what the frame before them has kept. The variable `FILM` names its folder.
    #[test]
    #[ignore = "asks for a film"]
    fn count_the_frames_that_remember() {
        let folder = std::path::PathBuf::from(std::env::var("FILM").unwrap());
        let time = std::fs::read_to_string(folder.join("time.json")).unwrap();
        let time = FilmTime::read("time.json", &time).unwrap();
        let quality = Quality::named(Quality::DEFAULT).unwrap();
        let files = std::fs::read_dir(&folder).unwrap();
        let files = files.map(|file| file.unwrap().path());
        let mut files: Vec<_> = files
            .filter(|file| file.to_string_lossy().ends_with(".scene.json"))
            .collect();
        files.sort();
        let (mut all, mut same) = (0, 0);
        for file in files {
            let scene = Scene::load_file(&file).unwrap();
            for shot in &scene.shots {
                let at = |when: &rendom_core::When| when.resolve(&time.strikes).unwrap();
                let inside = |f: &i64| time.rate.frame_to_tick(*f) < at(&shot.to);
                let first = (0..).find(|f| time.rate.frame_to_tick(*f) >= at(&shot.from));
                let frames: Vec<i64> = (first.unwrap()..).take_while(inside).collect();
                let keys = keys_of(&scene, &time, &quality, b"", &frames);
                let found = |i: &usize| keys[*i].is_some() && keys[*i] == keys[*i - 1];
                let found: Vec<i64> = (1..keys.len()).filter(found).map(|i| frames[i]).collect();
                let name = file.file_name().unwrap().to_string_lossy();
                println!(
                    "{name} {}: {} of {}, {found:?}",
                    shot.name,
                    found.len(),
                    frames.len()
                );
                (all, same) = (all + frames.len(), same + found.len());
            }
        }
        println!("{same} of {all}");
    }

    #[test]
    fn each_thing_the_light_is_made_from_changes_the_key() {
        let quality = Quality {
            size: [90, 160],
            samples: 4,
            ..Quality::named(Quality::DEFAULT).unwrap()
        };
        let plain = film();
        let first = key_of(&plain, &quality, b"a", 30).unwrap();
        // nothing moves and no lamp changes from here to second 2
        for frame in [27, 31, 40, 47] {
            assert_eq!(
                key_of(&plain, &quality, b"a", frame),
                Some(first),
                "frame {frame}"
            );
        }
        let mut keys = vec![("first", first)];
        for (what, place, value) in [
            ("camera", "/shots/0/camera/0/pos/0", json!(0.001)),
            ("lens", "/shots/0/camera/0/aperture", json!(0.0101)),
            ("focus", "/shots/0/camera/0/focus", json!(9.01)),
            (
                "a stone",
                "/objects/0/build/table/rest_place/vec3/1/0",
                json!(1.001),
            ),
            ("a look value", "/looks/stone/values", json!({"snow": 0.1})),
            ("a light", "/looks/lamp/values/direction/0", json!(0.01)),
            (
                "a light track",
                "/tracks/lamp.strength/0/value",
                json!(1.001),
            ),
            ("seed", "/seed", json!(4)),
        ] {
            let mut other = plain.clone();
            *other
                .pointer_mut(place)
                .unwrap_or_else(|| panic!("no {place}")) = value;
            keys.push((what, key_of(&other, &quality, b"a", 30).unwrap()));
        }
        let size = Quality {
            size: [180, 320],
            ..quality.clone()
        };
        let samples = Quality {
            samples: 5,
            ..quality.clone()
        };
        keys.push(("size", key_of(&plain, &size, b"a", 30).unwrap()));
        keys.push(("samples", key_of(&plain, &samples, b"a", 30).unwrap()));
        keys.push(("a shader", key_of(&plain, &quality, b"b", 30).unwrap()));
        // the same scene at other times: the lamp flares, and before the flight the stones hang elsewhere
        keys.push(("the lamp now", key_of(&plain, &quality, b"a", 54).unwrap()));
        keys.push(("brighter now", key_of(&plain, &quality, b"a", 55).unwrap()));
        for (i, (what, key)) in keys.iter().enumerate() {
            for (other, same) in &keys[..i] {
                assert_ne!(key, same, "{what} and {other}");
            }
        }
    }

    #[test]
    fn a_stone_in_flight_leaves_no_key() {
        let quality = Quality {
            size: [90, 160],
            samples: 4,
            ..Quality::named(Quality::DEFAULT).unwrap()
        };
        // the first lands at tick 38,400 and the last at 48,000, after 24,000 ticks of flight
        for frame in [8, 15, 18, 19, 22, 23] {
            assert_eq!(
                key_of(&film(), &quality, b"a", frame),
                None,
                "frame {frame}"
            );
        }
        assert!(key_of(&film(), &quality, b"a", 24).is_some());
    }
}
