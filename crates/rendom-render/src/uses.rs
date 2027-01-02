//! What a frame uses, so that a change makes only those frames outdated that show it.
//!
//! The rule is **never wrongly current**. A frame is recognised by the values it is calculated from while its shutter is
//! open, never by comparing places: two motions that round to one place here need not do so on the card. In doubt a
//! value counts. "Used" is enough, "seen" is not asked: what stands outside the picture may cast a shadow into it.
//!
//! In every frame count: number, ticks and samples; seed, quality, shader files, engine; camera and tracks at
//! each sample; lights, air, finish and windows (a window is a lamp); the last pass; the order of all rows.
//!
//! A stored simulation counts from its beginning on.
//!
//! Only while something is there or moves count: the pieces of an object, before the birth of the first one of them
//! only their number; the material they are made of; of their motion, only what does something in this shutter
//! ([`rendom_motion::uses`]).
//!
//! A shader of the film can read more than it is given by name. While one is at work, everything counts for the frame
//! that lies in the same buffers.
//!
//! Scene, object, build, film, look and state are taken apart here without `..`: whoever adds a field has to say here who uses it.
//! Whoever gives a pass something of the scene by another way adds it here, or an old picture stays in the film.

use crate::bake::changes_near;
use crate::identity::{FrameInputs, json};
use crate::points::{inherits_air, puff_frame_inputs, stroke_ends};
use crate::simple::cloth;
use crate::values::of_object;
use crate::wake::WakeMeshes;
use rendom_core::attribute::COPY_STATIC;
use rendom_core::time::sample_tick;
use rendom_core::{Digest, Error, Name, Strikes, Tick};
use rendom_look::styles::TRACK;
use rendom_look::{aimed, dawn_track, wants_bake};
use rendom_motion::uses::Uses;
use rendom_scene::{
    Build, Film, FilmHooks, FrameState, LayerFile, Look, Object, Performance, Picture, Scene, camera_rests,
};
use rendom_sim::Bake;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::Path;

/// Part of every identity: with another way of calculating, old frames are outdated.
const WAY: &[u8] = b"values by use, 2";

/// One object, read once for all frames.
struct Thing<'a> {
    /// Everything about it but its material and its motion.
    whole: Digest,
    /// What is left of it before its first piece is born.
    hidden: Digest,
    /// The tick from which something of it is there: the first birth, or the first grain of dust that a strike raises.
    /// `None`: from the beginning, and also where nobody can tell.
    born: Option<i64>,
    material: Digest,
    /// What its surface shows out of files.
    pictures: Vec<&'a [Picture]>,
    /// Its surface is a shader of the film.
    films: bool,
    /// Keyframed object, when `object.keys` is non-empty.
    keyed_object: Option<&'a Object>,
    uses: Option<Uses<'a>>,
    /// When its triangles become others.
    changes: Vec<Tick>,
    points: bool,
}

/// The scene, read once for all frames.
struct Parts<'a> {
    /// What every frame uses.
    common: Digest,
    /// Everything that a shader of the film could find in the buffers.
    all: Digest,
    /// A shader of the film is at work in every frame.
    films: bool,
    /// Something is made of points.
    points: bool,
    things: Vec<Thing<'a>>,
}

impl FrameInputs<'_> {
    /// The identities of these frames. [`FrameInputs::frame`] is not asked. No card is needed.
    pub fn identities(&self, frames: Range<u32>) -> Result<Vec<Digest>, Error> {
        self.identities_with_rows(None, frames)
    }

    /// Identities from the rows of the snapshot drawn for these frames.
    pub fn identities_with_rows(&self, rows: Option<&Performance>, frames: Range<u32>) -> Result<Vec<Digest>, Error> {
        let Scene {
            schema: _,
            name: _,
            frame: shape,
            seed,
            speed,
            wind: _,
            film: _, // in `parts`, like the objects
            objects: _,
            models: _, // with the objects that copy them
            groups: _,
            looks: _,
            tracks: _, // their values, below
            links,
            light_zones,
            acts: _,
            scripts: _,
            sounds: _,
            buses: _,
            rooms: _,
            shots: _,  // the state they give, below
        } = self.scene;
        let tables: Vec<_> = self
            .scene
            .by_name()
            .into_iter()
            .filter(|object| !object.hidden)
            .collect();
        let tables: Vec<_> = tables
            .into_iter()
            .map(|object| (object, object.pieces().or_else(|| object.points())))
            .collect();
        let folder = self.pictures.film_folder.as_deref();
        let film = Film { scene: self.scene, time: self.time, folder: folder.unwrap_or(Path::new(".")), rows };
        let parts = parts(film, &tables, self.caches, folder)?;
        let common = Digest::of_parts([
            ("way", WAY),
            ("engine", self.engine.as_bytes()),
            ("tracing", self.tracing.as_bytes()),
            ("quality", &json(self.quality)),
            ("shaders", &json(&self.shaders)),
            ("rate", &json(&self.time.rate)),
            ("shape", &json(shape)),
            ("seed", &seed.to_le_bytes()),
            ("speed", &json(speed)),
            ("scene", &parts.common.0),
        ]);
        let common = if links.is_empty() {
            common
        } else {
            Digest::of_parts([("common", common.0.as_slice()), ("links", &json(links))])
        };
        let common = if light_zones.is_empty() {
            common
        } else {
            Digest::of_parts([("common", common.0.as_slice()), ("light_zones", &json(light_zones))])
        };
        // Where the objects are is asked of their motion, once for each and not per sample.
        let light = Scene {
            objects: Vec::new(),
            groups: Vec::new(),
            ..self.scene.clone()
        };
        let wakes = if rows.is_some() && self.quality.way == crate::Way::Fast
            && rendom_look::uses_volumetric_air(self.scene, Some(film))
        {
            Some(WakeMeshes::read(film)?)
        } else {
            None
        };
        let wind = if rows.is_some() { film.wind_field()? } else { None };
        let cloth = cloth::frame_inputs(self, film, frames.clone())?;
        let puffs = if let Some(wind) = &wind {
            puff_frame_inputs(film, self.quality, wind, frames.clone())?
        } else {
            BTreeMap::new()
        };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let share = frames.len().div_ceil(threads).max(1) as u32;
        let (parts, light, common, cloth, puffs, wakes, wind) =
            (&parts, &light, &common, &cloth, &puffs, wakes.as_ref(), wind.as_ref());
        std::thread::scope(|scope| {
            let starts = frames.clone().step_by(share as usize);
            let asked: Vec<_> = starts
                .map(|start| {
                    let some = start..start.saturating_add(share).min(frames.end);
                    scope.spawn(move || {
                        some.map(|frame| self.one(frame, common, light, parts, film,
                            (cloth.get(&frame), puffs.get(&frame)), wakes, wind))
                            .collect::<Result<Vec<_>, _>>()
                    })
                })
                .collect();
            let mut all = Vec::with_capacity(frames.len());
            for thread in asked {
                all.extend(thread.join().expect("a plain calculation")?);
            }
            Ok(all)
        })
    }

    /// `light` is the scene without its objects.
    fn one(
        &self,
        frame: u32,
        common: &Digest,
        light: &Scene,
        parts: &Parts,
        film: Film<'_>,
        (cloth, puffs): (Option<&Digest>, Option<&Digest>),
        wakes: Option<&WakeMeshes>,
        wind: Option<&rendom_scene::wind::Field>,
    ) -> Result<Digest, Error> {
        let time = self.time;
        let reads_poses = film.rows.is_some() || !film.scene.acts.is_empty();
        let asked = if reads_poses { film } else { Film { scene: light, ..film } };
        let state = |tick: Tick| asked.state_at(tick);
        let open = time.rate.frame_to_tick(i64::from(frame));
        let first = state(open)?;
        // As the renderer opens and closes it.
        let length = time.rate.shutter(i64::from(frame), first.shutter);
        let length = length.min(first.shot_end - open).max(Tick(0));
        let close = open + length;

        let mut seen = Vec::new();
        let mut last = open;
        let mut lights = json(&aimed(self.scene, &first)?);
        let mut tell = |state: &FrameState| {
            let FrameState {
                tick: _,
                shot: _,     // below
                shot_end: _, // it closes the shutter
                shutter: _,  // the same
                camera,
                objects,
                values,
            } = state;
            seen.extend(json(&(camera, values)));
            if let Some(wind) = wind {
                let at = state.tick.seconds() as f32;
                let sources: Vec<_> = wind.source_samples(at)
                    .map(|sample| [sample.position_radius, sample.axis_height, sample.speeds])
                    .collect();
                seen.extend(json(&(wind.clock_packet(at), sources)));
            }
            if reads_poses {
                let shot = film.rows.and_then(|rows| rows.shots.get(&state.shot));
                for (object, authored) in objects.iter().zip(&film.scene.objects) {
                    if !authored.hidden && (shot.is_some_and(|shot| shot.has_body(&object.name))
                        || !authored.keys.is_empty() || !object.pose.goals.is_empty())
                    {
                        seen.extend(json(&(&object.name, &object.pose)));
                    }
                }
            }
            seen.push(u8::from(camera_rests(light, &time.strikes, state)));
            // They are found anew in each sample, because a track may turn them. Two cameras that give the same light
            // here need not do so there, for its height has a limit.
            if *values != first.values || (reads_poses && state.tick != first.tick) {
                lights.extend(json(&aimed(self.scene, state)?));
            }
            Ok::<(), Error>(())
        };
        tell(&first)?;
        for sample in 0..self.quality.samples {
            let tick = sample_tick(open, length, sample);
            last = last.max(tick);
            tell(&state(tick)?)?;
        }
        // points are strokes, and the camera is asked where each of them ends
        let end = last.max(Tick(close.0 - 1));
        if parts.points {
            for tick in stroke_ends(open, length) {
                tell(&state(tick)?)?;
            }
        }
        // whether light is baked depends on the tracks one frame before and after, and on nothing else of them
        let near = wants_bake(light, &first)
            && (changes_near(asked, frame, &first, dawn_track(light, Some(film)).as_ref())
                || !self.pictures.stand(self.scene, time, frame)?);
        // the last pass holds some of its values since the last even frame, but not from before a cut
        let held = light.film.picture.as_ref().map(|_| {
            let even = time.rate.frame_to_tick(i64::from(frame & !1));
            let held = state(even).ok().filter(|held| held.shot == first.shot);
            let held = held.as_ref().unwrap_or(&first).values.iter();
            json(
                &held
                    .filter(|(name, _)| name.as_str().starts_with(TRACK))
                    .collect::<Vec<_>>(),
            )
        });

        let there = |thing: &Thing| thing.born.is_none_or(|born| born <= end.0);
        let films = parts.films || parts.things.iter().any(|t| t.films && there(t));
        let used = self.caches.iter().filter(|bake| bake.at < end);
        let baked: Vec<u8> = used.flat_map(|bake| bake.digest.0).collect();
        let mut things = Vec::new();
        if let Some(wakes) = wakes {
            let packet = wakes.packet(film, &first)?;
            if !packet.is_empty() {
                things.extend(Digest::of_parts([("Fast wake", bytemuck::cast_slice(&packet))]).0);
            }
        }
        if let Some(cloth) = cloth {
            things.extend(cloth.0);
        }
        if let Some(puffs) = puffs {
            things.extend(puffs.0);
        }
        if let Some(wind) = wind
            && matches!(self.quality.way, crate::Way::Full | crate::Way::Fast)
            && rendom_look::inherits_fog_wind(self.scene, Some(film))
        {
            let sources: Vec<_> = rendom_motion::card_air::fog_sources(wind, open).collect();
            things.extend(Digest::of_parts([("fog wind sources", bytemuck::cast_slice(&sources))]).0);
        }
        for thing in &parts.things {
            if !there(thing) && !films {
                things.extend(thing.hidden.0);
                continue;
            }
            things.extend(thing.whole.0);
            things.extend(thing.material.0);
            for pictures in &thing.pictures {
                things.extend(self.pictures.digest(pictures, &time.strikes, open)?.0);
            }
            if !thing.changes.is_empty() {
                // the form it has, and the ticks of this frame at which it becomes another; the last form may rest
                let form = thing.changes.partition_point(|change| *change <= open);
                let within = thing.changes[form..].iter().take_while(|change| **change <= last);
                let within: Vec<i64> = within.map(|change| change.0 - open.0).collect();
                things.extend(json(&(form, thing.changes.len() == form, within)));
            }
            if let Some(obj) = thing.keyed_object.filter(|_| !reads_poses) {
                let p0 = rendom_scene::object_pose_at(self.scene, obj, &time.strikes, open)?;
                let p1 = rendom_scene::object_pose_at(self.scene, obj, &time.strikes, last)?;
                for pose in [p0, p1].into_iter().flatten() {
                    things.extend(json(&(
                        pose.pos,
                        pose.yaw,
                        pose.pitch,
                        pose.roll,
                        pose.scale,
                    )));
                }
            }
            if let Some(uses) = &thing.uses {
                // the first rows that rest lie in a structure of their own
                things.extend((uses.motion().landed(open, close) as u64).to_le_bytes());
                uses.tell(open, if thing.points { end } else { last }, &mut things);
            }
        }
        Ok(Digest::of_parts([
            ("common", common.0.as_slice()),
            ("frame", &frame.to_le_bytes()),
            ("open", &json(&[open, length])),
            // it is written into the file
            ("shot", first.shot.as_str().as_bytes()),
            ("seen", &seen),
            ("near", &[u8::from(near)]),
            ("held", &held.unwrap_or_default()),
            // where the lights stand that name a thing: they follow its box and the first camera key of the shot
            ("aimed", &lights),
            ("films", if films { &parts.all.0 } else { &[] }),
            ("things", &things),
            // up to `at` the script moves the pieces and nobody reads the store
            ("baked", &baked),
        ]))
    }
}

type Tables<'a> = [(
    &'a Object,
    Option<(rendom_core::Table, &'a rendom_motion::Graph)>,
)];

fn parts<'a>(
    resolved: Film<'a>,
    tables: &'a Tables<'a>,
    caches: &[Bake],
    folder: Option<&Path>,
) -> Result<Parts<'a>, Error> {
    let (scene, strikes) = (resolved.scene, &resolved.time.strikes);
    let (film, looks) = (&scene.film, &scene.looks);
    let FilmHooks {
        rules: _,
        distance,
        light,
        air,
        fog_ground: _,
        forest,
        picture,
        picture_values,
        picture_spared,
        picture_strokes: _,
        operators,
        shapes: _, // what they give stands at the objects that name them, their files among the shaders
    } = film;
    // Looks that something is made of, also by way of a model.
    let made: BTreeSet<&Name> = tables
        .iter()
        .flat_map(|(object, _)| looks_of(scene, object))
        .collect();
    let things: Vec<Thing> = tables
        .iter()
        .map(|(object, table)| thing(object, table.as_ref(), scene, caches, strikes))
        .collect::<Result<_, _>>()?;

    let mut always = Vec::new();
    if !forest.is_exact() {
        always.push(json(forest));
    }
    for (name, look) in looks {
        // A look counts as a whole. A field that takes something from elsewhere in the scene, such as the place of an
        // object, has to add that too, as `one` does for lights that name a thing: the word alone does not tell when
        // the thing moves.
        let Look {
            kind,
            surface,
            values: _,
            lights: _, // the places these two give, in `one`
            behind: _,
            picture: _, // the content of what is seen, in `one`
            light_mode: _,
        } = look;
        let kind = kind.as_str();
        let made = made.contains(name);
        if !kind.starts_with("material.") || (kind == "material.pane" && made) {
            always.push(json(&(name, look)));
        } else if made {
            // which surfaces there are decides about the passes, and a shader about the memory of light
            always.push(json(&(name, kind, surface)));
        }
    }
    // The field may answer with any object, whether it is there or not.
    let named: Option<Vec<_>> = distance.as_ref().map(|_| {
        let objects = tables.iter().map(|(object, table)| {
            let unlit = !object.casts && table.is_some();
            let own = looks_of(scene, object);
            let own: Vec<_> = own
                .into_iter()
                .map(|name| (name, looks.get(name)))
                .collect();
            (&object.name, unlit, own)
        });
        objects.collect()
    });
    let used = |(_, table): &(_, Option<(_, &rendom_motion::Graph)>)| {
        let nodes = table.iter().flat_map(|(_, graph)| &graph.nodes);
        nodes
            .into_iter()
            .any(|node| operators.iter().any(|o| o.name == node.operator))
    };
    // Puff positions, swaying copies, and wind-mapped foliage meshes depend on the scene wind field.
    let wind = scene.wind.as_ref().filter(|_| rendom_look::inherits_fog_wind(scene, Some(resolved)) || tables.iter().any(|(object, table)| {
        sways(scene, object, folder)
            || (matches!(&object.build, Build::Points { .. })
                && table.as_ref().is_some_and(|(table, graph)| table.rows() > 0 && inherits_air(table, graph)))
            || matches!(&object.build, Build::Copies { .. })
                && table.as_ref().is_some_and(|(table, graph)| table.rows() > 0
                    && graph.nodes.iter().any(rendom_motion::card_air::inherits))
    }));
    let ground = scene.film.fog_ground.as_ref().map(|names| {
        let objects: Vec<_> = names.names().iter().filter_map(|name| scene.object(name)).collect();
        if let [object] = objects.as_slice() { json(object) } else { json(&objects) }
    });
    let wind = wind.map(|wind| {
        let wakes = rendom_scene::wake_objects(scene).collect::<Vec<_>>();
        if wakes.is_empty() { json(wind) } else { json(&(wind, wakes)) }
    });
    let lines = crate::simple::rope::inputs(scene).map(|lines| json(&(lines, strikes)));
    let sheets = crate::simple::cloth::free_inputs(scene).map(|sheets| json(&(sheets, strikes)));
    Ok(Parts {
        common: Digest::of_parts([
            (
                "shaders of the film",
                json(&(distance, light, air)).as_slice(),
            ),
            ("picture", &json(&(picture, picture_values, picture_spared))),
            ("looks", &json(&always)),
            ("named", &json(&named)),
            (
                "unlit",
                &[u8::from(tables.iter().any(|(object, _)| !object.casts))],
            ),
        ].into_iter().chain(wind.as_deref().map(|wind| ("point and fog wind", wind)))
            .chain(ground.as_deref().map(|ground| ("fog ground", ground)))
            .chain(lines.as_deref().map(|lines| ("line history", lines)))
            .chain(sheets.as_deref().map(|sheets| ("free sheet history", sheets)))),
        all: Digest::of(&json(&(
            looks,
            tables
                .iter()
                .map(|(object, _)| looks_of(scene, object))
                .collect::<Vec<_>>(),
        ))),
        films: light.is_some()
            || air.is_some()
            || film.picture_file().is_some()
            || tables.iter().any(used),
        points: things.iter().any(|thing| thing.points),
        things,
    })
}

/// Wind moves it on the card: its own mesh, or a mesh it copies, carries a wind map.
fn sways(scene: &Scene, object: &Object, folder: Option<&Path>) -> bool {
    let mapped = |build: &Build| {
        matches!(build, Build::Mesh { file, .. }
            if rendom_mesh::carries_wind_map(&folder.map_or_else(|| file.into(), |folder| folder.join(file))))
    };
    mapped(&object.build) || models_of(scene, object).into_iter().flatten().any(|inner| mapped(&inner.build))
}

/// The models an object copies, in the order in which `variant` counts them.
fn models_of<'a>(scene: &'a Scene, object: &'a Object) -> Vec<&'a [Object]> {
    match &object.build {
        Build::Copies { of, .. } => {
            let model = |name| scene.models.get(name).map_or(&[][..], Vec::as_slice);
            of.iter().map(model).collect()
        }
        _ => Vec::new(),
    }
}

/// The looks an object shows: its own, or those of the models it copies.
fn looks_of<'a>(scene: &'a Scene, object: &'a Object) -> Vec<&'a Name> {
    let models = models_of(scene, object);
    if models.is_empty() {
        return object.looks().collect();
    }
    models
        .into_iter()
        .flatten()
        .flat_map(|object| object.looks())
        .collect()
}

fn without_pictures(look: &Look) -> Look {
    Look { picture: Vec::new(), ..look.clone() }
}

fn thing<'a>(
    object: &'a Object,
    table: Option<&'a (rendom_core::Table, &'a rendom_motion::Graph)>,
    scene: &'a Scene,
    caches: &[Bake],
    strikes: &Strikes,
) -> Result<Thing<'a>, Error> {
    let Object {
        name,
        class: _,
        size,
        size_reason: _,
        at,
        yaw,
        pitch,
        roll,
        look: material,
        seen,
        casts,
        hidden: _,
        keys,
        build,
    } = object;
    // Columns the engine does not know: a surface of the film may read them, however still the pieces lie.
    let mut values = Vec::new();
    for (name, _) in of_object(scene, object) {
        let column = table.and_then(|(table, _)| table.column(name.as_str()));
        let column = column.map(|column| (column.kind(), Digest::of(column.bytes())));
        values.extend(json(&(name, column)));
    }
    let looks: Vec<Option<&'a Look>> = looks_of(scene, object)
        .into_iter()
        .map(|name| scene.looks.get(name))
        .collect();
    // Of each model all that its hits can show, and first how many bodies of which shape there are.
    let (mut bodies, mut models) = (Vec::new(), Vec::new());
    for model in models_of(scene, object) {
        let mut count = 0;
        for inner in model {
            let (table, _) = inner.pieces().expect("a model is made of pieces");
            let rest = table.pieces(inner.id())?;
            count += rest.len() as u64;
            let rest = Digest::of(bytemuck::cast_slice(&rest));
            bodies.extend(json(&inner.shapes()));
            if let Build::Mesh { digest, parts, .. } = &inner.build {
                bodies.extend(json(&("mesh", digest, parts)));
            }
            models.extend(json(&(&inner.name, &inner.look, rest)));
        }
        bodies.extend(count.to_le_bytes());
    }
    let mut points = false;
    // Place and turn of an object with a table are in the places of its rows.
    let (kind, rest, shapes) = match build {
        Build::Solid {
            extra: _,
            operators: _,
        }
        | Build::Pieces {
            table: _,
            shapes: _,
            operators: _,
        } => {
            let (table, _) = table.expect("it is made of pieces");
            let rest = table.pieces(object.id())?;
            let rest = Digest::of(bytemuck::cast_slice(&rest));
            ("pieces", json(&rest), json(&object.shapes()))
        }
        Build::Letters {
            // what the file holds counts, not its name
            layer: LayerFile { file: _, digest },
            bevel,
            extra: _,
            operators: _,
        } => {
            let (table, _) = table.expect("words are one piece");
            let rest = table.pieces(object.id())?;
            let rest = Digest::of(bytemuck::cast_slice(&rest));
            ("pieces", json(&rest), json(&("letters", digest, bevel)))
        }
        Build::Mesh {
            // what the file holds counts, not its name
            file: _,
            digest,
            parts,
            ticks: _, // the form of a frame, in `one`
            ik,
            retarget,
            cloth: _,
            cloth_setup: _,
            hang,
            layers,
            holds: _,
            extra: _,
            operators: _,
        } => {
            let (table, _) = table.expect("a mesh is one piece");
            let rest = table.pieces(object.id())?;
            let rest = Digest::of(bytemuck::cast_slice(&rest));
            let desc = match (ik.is_empty(), retarget.as_ref()) {
                (true, None) => json(&("mesh", digest, parts)),
                (false, None) => json(&("mesh", digest, parts, ik)),
                (true, Some(rt)) => json(&("mesh", digest, parts, rt)),
                (false, Some(rt)) => json(&("mesh", digest, parts, ik, rt)),
            };
            let desc = if let Some(hang) = hang { json(&(&desc, hang)) } else { desc };
            let desc = if !layers.is_empty() { json(&(&desc, layers)) } else { desc };
            ("pieces", json(&rest), desc)
        }
        Build::Copies {
            of: _, // above, in this order
            table: _,
            operators: _,
            sizes: _, // from the models
            hang: Some(hang),
            cloth_setup,
        } => ("hanging line", json(&(hang, cloth_setup)), bodies),
        Build::Copies {
            hang: None, ..
        } => {
            let (table, _) = table.expect("copies are pieces");
            let rest = table.pieces(object.id())?;
            let mut rest = json(&Digest::of(bytemuck::cast_slice(&rest)));
            // the record of a piece knows nothing of these
            for (name, _) in COPY_STATIC {
                rest.extend(json(
                    &table.column(name).map(|column| Digest::of(column.bytes())),
                ));
            }
            // it decides how many bodies there are in all, and so the rows of everything behind
            let variants = table.u32s("variant").map(bytemuck::cast_slice);
            bodies.extend(Digest::of(variants.unwrap_or_default()).0);
            ("copies", rest, bodies)
        }
        Build::Points {
            table: _,
            operators: _,
        } => {
            points = true;
            let (table, _) = table.expect("it is made of points");
            let rest = table.points(object.id())?;
            let rest = Digest::of(bytemuck::cast_slice(&rest));
            // the water mirrors them as seen from the middle of the clouds, which follows from the places of the objects
            ("points", json(&(rest, at)), Vec::new())
        }
        Build::Plane => (
            "plane",
            if *pitch == 0.0 && *roll == 0.0 {
                json(&(at, yaw, size))
            } else {
                json(&(at, yaw, pitch, roll, size))
            },
            Vec::new(),
        ),
        Build::Water { .. } => return Err(Error::new(
            rendom_core::Failure::Refused,
            "scene.not_yet",
            "water drawing is not available in this build",
            "remove the water object",
        )),
        Build::Field { shape: None, .. } => (
            "field",
            if *pitch == 0.0 && *roll == 0.0 {
                json(&(at, yaw, size))
            } else {
                json(&(at, yaw, pitch, roll, size))
            },
            Vec::new(),
        ),
        Build::Field {
            shape: Some(_),
            set: _,  // with the defaults, below; a track that moves one is among the tracks
            seed: _, // of the piece
            layers,
            extra: _,
            operators: _,
        } => {
            let (table, _) = table.expect("a named shape is one piece");
            let rest = table.pieces(object.id())?;
            let rest = Digest::of(bytemuck::cast_slice(&rest));
            let shape = scene.shape_of(object, &BTreeMap::new())?;
            let shape = shape.map(|(shape, values)| (shape.name, shape.file, values));
            // the content of each layer, not the name of its file
            let layers: BTreeMap<_, _> = layers.iter().map(|(name, layer)| (name, layer.digest)).collect();
            ("pieces", json(&rest), json(&("shape", shape, layers)))
        }
        Build::Volume {
            shape,
            path,
            radius,
            outline,
            mould,
            map,
            grid,
            seed,
        } => (
            "volume",
            json(&(
                at,
                yaw,
                pitch,
                roll,
                size,
                shape,
                path,
                radius,
                outline,
                mould.as_ref().map(|f| f.digest),
                map.as_ref().map(|f| f.digest),
                grid.as_ref().map(|f| f.digest),
                seed,
            )),
            Vec::new(),
        ),
    };
    let rows = table.map_or(0, |(table, _)| table.rows() as u64);
    let pane = looks
        .iter()
        .flatten()
        .any(|look| look.kind.as_str() == "material.pane");
    let births = table.and_then(|(table, _)| table.i32s("birth"));
    // A window counts as a lamp before it is there, and nobody knows what dust will ask.
    let births = births.filter(|_| matches!(kind, "pieces" | "copies") && !pane);
    let uses = table
        .map(|(table, graph)| {
            let end = caches.iter().find(|bake| bake.objects.contains(name));
            Uses::new(table, graph, &scene.film.operators, strikes)
                .map(|uses| uses.stored_until(end.map(|bake| bake.end)))
        })
        .transpose()?;
    // Points that a step holds back have no radius, ask for no light and draw nothing, however many there are.
    let waits = uses.as_ref().filter(|_| points).and_then(|uses| uses.motion().hidden());
    let rows = if waits.is_some() { 0 } else { rows };
    let parts = [
        ("kind", kind.as_bytes()),
        ("rows", &rows.to_le_bytes()),
        // which bodies there are decides about the passes
        ("shapes", &shapes),
        ("casts", &[u8::from(*casts)]),
    ];
    let whole = [
        ("name", name.as_str().as_bytes()),
        ("seen", &json(seen)),
        ("look", material.as_str().as_bytes()),
        ("rest", &rest),
        ("models", &models),
        ("values", &values),
    ];
    let base_whole = Digest::of_parts(parts.into_iter().chain(whole));
    let whole_digest = if keys.is_empty() {
        base_whole
    } else {
        Digest::of_parts([("whole", base_whole.0.as_slice()), ("keys", &json(keys))])
    };
    Ok(Thing {
        changes: scene.changes(object),
        hidden: Digest::of_parts(parts),
        whole: whole_digest,
        born: match waits {
            Some(last) => Some(last + 1),
            None => births.and_then(|births| births.iter().min().map(|tick| i64::from(*tick))),
        },
        // of its pictures only the content of the one that is seen counts, not how it is named or chosen
        material: Digest::of(&json(&looks.iter().map(|look| look.map(without_pictures)).collect::<Vec<_>>())),
        pictures: looks.iter().flatten().map(|look| look.picture.as_slice()).filter(|p| !p.is_empty()).collect(),
        films: looks.iter().flatten().any(|look| look.surface.is_some()),
        keyed_object: (!keys.is_empty()).then_some(object),
        uses,
        points,
    })
}

#[cfg(test)]
mod performance_identity_tests {
    use super::*;
    use crate::{Pictures, Quality};
    use rendom_core::{Column, FilmTime, FrameRate, Table, math::UPRIGHT};
    use rendom_scene::{Performed, SceneId};
    use std::sync::Arc;

    #[test]
    fn fog_identity_counts_the_wind_backtrace() {
        historical_wind_identity(false);
    }

    #[test]
    fn puff_identity_counts_the_wind_since_birth() {
        historical_wind_identity(true);
    }

    fn historical_wind_identity(puffs: bool) {
        use serde_json::json;
        let mut raw: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/first/scene.json")).unwrap();
        raw["wind"] = json!({"sources":[{"kind":"wake","of":"still_box"}]});
        if puffs {
            raw["shots"][0]["to"] = json!(1.75);
            raw["shots"][0]["camera"][1]["at"] = json!(1.75);
            raw["shots"][1]["from"] = json!(1.75);
            raw["shots"][1]["camera"][0]["at"] = json!(1.75);
        } else {
            raw["shots"].as_array_mut().unwrap().truncate(1);
        }
        raw["shots"][0]["shutter"] = json!(0);
        if puffs {
            raw["objects"].as_array_mut().unwrap().push(json!({
                "name":"smoke","class":"free","at":[0,0,1],"size":[3,3,3],"look":"dust",
                "build":{"kind":"points","table":{
                    "id":{"u32":[1]},"rest_place":{"vec3":[[0,0,0.5]]},"rest_radius":{"f32":[0.05]},
                    "born":{"i32":[0]},"throw":{"vec3":[[0,0,1]]},"lasts":{"f32":[1]}
                },"operators":[{"name":"puff","operator":"puff","set":{"at":1.25,"life":1}}]}
            }));
            raw["looks"]["dust"] = json!({"kind":"material.dust","values":{"glow":2}});
        } else {
            raw["looks"]["mist"] = json!({"kind":"air.fog","values":{"density":0.02}});
        }
        let scene = Scene::read("scene.json", &raw.to_string()).unwrap();
        let time = FilmTime::read("time.json", include_str!("../../../tests/fixtures/first/time.json")).unwrap();
        let shot = &scene.shots[0];
        let end = shot.to.resolve(&time.strikes).unwrap();
        let count = ((end.0 - 1 + 399) / 400 + 1) as usize;
        let name = Name::new("still_box").unwrap();
        let object = scene.object(name.as_str()).unwrap();
        let rows = |shift| {
            let mut places = vec![object.at; count];
            places[178][0] += shift;
            let body = Table::default()
                .with("place", Column::Vec3(places))
                .with("turn", Column::Turn(vec![object.turn(); count]))
                .with("scale", Column::Vec3(vec![[1.0; 3]; count]));
            Performance {
                of: SceneId::of(1, &scene, &time),
                shots: BTreeMap::from([(shot.name.clone(), Arc::new(Performed::new(
                    Tick(0), end - Tick(1), Some(end), BTreeMap::from([(name.clone(), body)]),
                    BTreeMap::new(), Table::default(), Tick(0),
                )))]),
            }
        };
        let before = rows(0.0);
        let after = rows(1.0);
        let film = |rows| Film { scene: &scene, time: &time, folder: Path::new("."), rows: Some(rows) };
        let open = Tick(96_000);
        assert_eq!(film(&before).pose_at(object, open).unwrap(), film(&after).pose_at(object, open).unwrap());
        let wind_before = film(&before).wind_field().unwrap().unwrap();
        let wind_after = film(&after).wind_field().unwrap().unwrap();
        let packet = |field: &rendom_scene::wind::Field| {
            field.source_samples(2.0).map(|src| src.speeds).collect::<Vec<_>>()
        };
        assert_eq!(packet(&wind_before), packet(&wind_after));
        for preset in [Quality::FILM, Quality::FAST] {
            let quality = Quality { samples: 1, ..Quality::named(preset).unwrap() };
            let inputs = FrameInputs { frame: 0, scene: &scene, time: &time, shaders: &[], quality: &quality,
                caches: &[], pictures: Pictures::none(), engine: "test", tracing: "test" };
            let identities = |rows| inputs.identities_with_rows(Some(rows), 20..73).unwrap();
            let before = identities(&before);
            let after = identities(&after);
            assert_eq!(before[0], after[0], "{preset} before the changed row");
            assert_ne!(before[48 - 20], after[48 - 20], "{preset} at 2 s");
            assert_eq!(before[72 - 20], after[72 - 20], "{preset} after the history has expired");
        }
    }

    #[test]
    fn full_shutter_sees_a_performed_row_after_fast_has_sampled() {
        let scene = Scene::read("scene.json", include_str!("../../../tests/fixtures/first/scene.json")).unwrap();
        let time = FilmTime::read("time.json", include_str!("../../../tests/fixtures/first/time.json")).unwrap();
        let shot = &scene.shots[0];
        let end = shot.to.resolve(&time.strikes).unwrap();
        let count = ((end.0 - 1 + 399) / 400 + 1) as usize;
        let object = scene.object("still_box").unwrap();
        let rows = |kick| {
            let mut places = vec![object.at; count];
            places[1][0] += kick;
            let body = Table::default().with("place", Column::Vec3(places))
                .with("turn", Column::Turn(vec![object.turn(); count]))
                .with("scale", Column::Vec3(vec![[1.0; 3]; count]));
            Performance {
                of: SceneId::of(1, &scene, &time),
                shots: BTreeMap::from([(shot.name.clone(), Arc::new(Performed::new(
                    Tick(0), end - Tick(1), Some(end), BTreeMap::from([(object.name.clone(), body)]),
                    BTreeMap::new(), Table::default(), Tick(0),
                )))]),
            }
        };
        let identity = |quality, rows| {
            let inputs = FrameInputs { frame: 0, scene: &scene, time: &time, shaders: &[], quality,
                caches: &[], pictures: Pictures::none(), engine: "test", tracing: "test" };
            inputs.identities_with_rows(Some(&rows), 0..1).unwrap()
        };
        let fast = Quality { samples: 1, ..Quality::named(Quality::FAST).unwrap() };
        let full = Quality { samples: 2, ..Quality::named(Quality::FILM).unwrap() };
        assert_eq!(identity(&fast, rows(0.0)), identity(&fast, rows(1.0)));
        assert_ne!(identity(&full, rows(0.0)), identity(&full, rows(1.0)));
    }

    #[test]
    fn old_pose_changes_wind_sources_without_changing_the_shutter_pose() {
        let mut scene = Scene::read("scene.json", include_str!("../../../tests/fixtures/first/scene.json")).unwrap();
        let time = FilmTime::read("time.json", include_str!("../../../tests/fixtures/first/time.json")).unwrap();
        scene.shots.truncate(1);
        let name = Name::new("still_box").unwrap();
        let plate = scene.objects.iter_mut().find(|object| object.name == name).unwrap();
        plate.size = [2.4, 1.0, 0.3];
        scene.wind = Some(serde_json::from_value(serde_json::json!({
            "sources":[{"kind":"wake","of":"still_box"}]
        })).unwrap());
        scene.looks.insert(Name::new("fog").unwrap(), serde_json::from_value(serde_json::json!({
            "kind":"air.fog","values":{"density":0.02}
        })).unwrap());
        scene.shots[0].shutter = 0.0;
        let shot = &scene.shots[0];
        let end = shot.to.resolve(&time.strikes).unwrap();
        let count = ((end.0 - 1 + 399) / 400 + 1) as usize;
        let rows = |kick| {
            let mut places: Vec<_> = (0..count).map(|i| [0.0, 0.0, 0.5 + i as f32 * 0.01]).collect();
            places[204][2] += kick;
            let body = Table::default().with("place", Column::Vec3(places))
                .with("turn", Column::Turn(vec![UPRIGHT; count]))
                .with("scale", Column::Vec3(vec![[1.0; 3]; count]));
            Performance {
                of: SceneId { rev: 1, digest: Digest::of(b"wind scene") },
                shots: BTreeMap::from([(shot.name.clone(), Arc::new(Performed::new(
                    Tick(0), end - Tick(1), Some(end), BTreeMap::from([(name.clone(), body)]),
                    BTreeMap::new(), Table::default(), Tick(0),
                )))]),
            }
        };
        let before = rows(0.0);
        let after = rows(0.2);
        let film = |rows| Film { scene: &scene, time: &time, folder: Path::new("."), rows: Some(rows) };
        let plate = scene.object("still_box").unwrap();
        assert_eq!(film(&before).pose_at(plate, Tick(96_000)).unwrap(), film(&after).pose_at(plate, Tick(96_000)).unwrap());
        let wind_before = film(&before).wind_field().unwrap().unwrap();
        let wind_after = film(&after).wind_field().unwrap().unwrap();
        assert_ne!(wind_before.wake_samples(2.0).next().unwrap().speeds, wind_after.wake_samples(2.0).next().unwrap().speeds);
        let quality = Quality { samples: 1, ..Quality::named(Quality::FILM).unwrap() };
        let inputs = FrameInputs { frame: 0, scene: &scene, time: &time, shaders: &[], quality: &quality,
            caches: &[], pictures: Pictures::none(), engine: "test", tracing: "test" };
        let ids_before = inputs.identities_with_rows(Some(&before), 25..49).unwrap();
        let ids_after = inputs.identities_with_rows(Some(&after), 25..49).unwrap();
        assert_eq!(ids_before[0], ids_after[0]);
        assert_ne!(ids_before[23], ids_after[23]);
    }

    #[test]
    fn fast_identity_changes_only_at_shutter_or_consumed_wake_samples() {
        let mut scene = Scene::read("scene.json", include_str!("../../../tests/fixtures/first/scene.json")).unwrap();
        let mut time = FilmTime::read("time.json", include_str!("../../../tests/fixtures/first/time.json")).unwrap();
        time.rate = FrameRate::new(100, 1).unwrap();
        time.end = Tick(336_000);
        scene.shots.truncate(1);
        let shot = &mut scene.shots[0];
        shot.to = rendom_core::When::tick(time.end);
        shot.shutter = 0.0;
        let shot_name = shot.name.clone();
        let actor = Name::new("still_box").unwrap();
        scene.objects.iter_mut().find(|object| object.name == actor).unwrap().class = "person".into();
        scene.looks.insert(Name::new("fog").unwrap(), serde_json::from_value(serde_json::json!({
            "kind": "air.fog",
            "values": {"froxel": 1.0, "density": 0.02},
        })).unwrap());
        assert!(rendom_look::uses_volumetric_air(&scene, None));

        let make_rows = |offset: f32| {
            let count = (time.end.0 / 400 + 1) as usize;
            let mut places: Vec<_> = (0..count)
                .map(|row| [row as f32 / 240.0, 0.6, 0.7])
                .collect();
            places[240][0] += offset;
            let table = Table::default()
                .with("place", Column::Vec3(places))
                .with("turn", Column::Turn(vec![UPRIGHT; count]))
                .with("scale", Column::Vec3(vec![[1.0; 3]; count]));
            Performance {
                of: SceneId { rev: 1, digest: Digest::of(b"wake scene") },
                shots: BTreeMap::from([(shot_name.clone(), Arc::new(Performed::new(
                     Tick(0),
                    time.end - Tick(1),
                    Some(time.end),
                    BTreeMap::from([(actor.clone(), table)]),
                    BTreeMap::new(),
                    Table::default(),
                    Tick(0),
                )))]),
            }
        };
        let fast = Quality::named(Quality::FAST).unwrap();
        let inputs = FrameInputs {
            frame: 0,
            scene: &scene,
            time: &time,
            shaders: &[],
            quality: &fast,
            caches: &[],
            pictures: Pictures::none(),
            engine: "test",
            tracing: "test",
        };
        let frames = 199..602;
        let changed = |inputs: FrameInputs<'_>| {
            let before = inputs.identities_with_rows(Some(&make_rows(0.0)), frames.clone()).unwrap();
            let after = inputs.identities_with_rows(Some(&make_rows(0.25)), frames.clone()).unwrap();
            frames.clone().zip(before.iter().zip(&after))
                .filter_map(|(frame, (a, b))| (a != b).then_some(frame))
                .collect::<Vec<_>>()
        };
        // The figure moves before and after the edit, so the two motion probes
        // leave its packet unchanged. Only the displayed trail offsets see it.
        assert_eq!(changed(inputs), [200, 228, 258, 292, 330, 372, 420, 475, 535, 600]);
        let final_quality = Quality::named(Quality::FILM).unwrap();
        assert_eq!(changed(FrameInputs { quality: &final_quality, ..inputs }), [200]);
    }

    #[test]
    fn row_between_shutter_samples_only_changes_frames_that_read_it() {
        let scene = Scene::read("scene.json", include_str!("../../../tests/fixtures/first/scene.json")).unwrap();
        let mut time = FilmTime::read("time.json", include_str!("../../../tests/fixtures/first/time.json")).unwrap();
        time.rate = FrameRate::new(100, 1).unwrap();
        let shot = &scene.shots[0];
        let first = shot.from.resolve(&time.strikes).unwrap();
        let end = shot.to.resolve(&time.strikes).unwrap();
        let known = end - Tick(1);
        let count = (known.0.div_euclid(400) + 2) as usize;
        let name = Name::new("still_box").unwrap();
        let rows = |x| {
            let mut places = vec![[0.0, 0.6, 0.7]; count];
            places[240][0] = x;
            let table = Table::default()
                .with("place", Column::Vec3(places))
                .with("turn", Column::Turn(vec![UPRIGHT; count]))
                .with("scale", Column::Vec3(vec![[1.0; 3]; count]));
            Performance {
                of: SceneId { rev: 1, digest: Digest::of(b"scene") },
                shots: BTreeMap::from([(shot.name.clone(), Arc::new(Performed::new(
                    first, known, Some(end), BTreeMap::from([(name.clone(), table)]),
                    BTreeMap::new(), Table::default(), Tick(0),
                )))]),
            }
        };
        let quality = Quality { samples: 8, ..Quality::named(Quality::DEFAULT).unwrap() };
        let inputs = FrameInputs { frame: 0, scene: &scene, time: &time, shaders: &[], quality: &quality,
            caches: &[], pictures: Pictures::none(), engine: "test", tracing: "test" };
        let before = inputs.identities_with_rows(Some(&rows(0.0)), 198..202).unwrap();
        let after = inputs.identities_with_rows(Some(&rows(2.0)), 198..202).unwrap();
        let changed: Vec<_> = (198..202).zip(before.iter().zip(&after)).filter_map(|(frame, (a, b))| (a != b).then_some(frame)).collect();
        assert_eq!(changed, [199, 200]);

        let mut cloth_scene = scene.clone();
        cloth_scene.wind = Some(serde_json::from_str("\"breeze\"").unwrap());
        cloth_scene.objects.iter_mut().find(|object| object.name == name).unwrap().build =
            serde_json::from_value(serde_json::json!({
                "kind":"mesh","file":"actor.glb","digest":Digest::of(b"no mesh read"),
                "cloth":[{"name":"sash","bones":["a","b"],"kind":"light_scarf"}]
            })).unwrap();
        let inputs = FrameInputs { scene: &cloth_scene, ..inputs };
        let before = inputs.identities_with_rows(Some(&rows(0.0)), 198..204).unwrap();
        let after = inputs.identities_with_rows(Some(&rows(2.0)), 198..204).unwrap();
        assert_eq!(before[0], after[0]);
        assert!(before[1..].iter().zip(&after[1..]).all(|(before, after)| before != after));
    }
}
