//! A cut's world-space line history, shared by every shutter and quality.

use super::{cloth_support::Support, geometry::upload};
use crate::identity::json;
use crate::{error::refused, parts::Moment, shaders::Shaders};
use rendom_core::math::{
    Turn, UPRIGHT, Vec3, add, cross, dot, mix, normalize, rotate, scale, sub, turn_after,
};
use rendom_core::{Digest, Error, Name, PieceNow, PieceRest, Tick};
use rendom_gpu::Kernel;
use rendom_graph::{BufferId, Graph};
use rendom_mesh::{Mesh, rope::Line};
use rendom_scene::{
    Build, FrameState, Object, Scene, WorldBox,
    rope::{Line as Spec, LinkKind},
};
use std::{collections::BTreeMap, sync::Arc};

const HZ: i64 = 120;
const STEP: i64 = rendom_core::time::TICKS_PER_SECOND / HZ;
const UP: Vec3 = [0.0, 0.0, 1.0];

#[derive(serde::Serialize, serde::Deserialize)]
struct History {
    start: Tick,
    points: Vec<Vec3>,
}

pub(super) struct Actor {
    kernel: Kernel,
    first: u32,
    line: Rig,
    link_size: Vec3,
    models: Vec<Vec<PieceRest>>,
    resident: Option<(Name, History)>,
}

struct Rig {
    name: Name,
    spec: Spec,
    supports: Vec<(Name, Support)>,
    bounds: Vec<Vec<Vec3>>,
    preroll: f32,
}

fn spec(object: &Object) -> Option<&Spec> {
    match &object.build {
        Build::Copies { hang, .. } => hang.as_ref(),
        _ => None,
    }
}

fn dependencies<'a>(scene: &'a Scene, object: &'a Object) -> impl Iterator<Item = &'a Object> {
    let Build::Copies {
        hang: Some(line),
        cloth_setup,
        ..
    } = &object.build
    else {
        unreachable!()
    };
    [
        line.from.object(),
        line.to.as_ref().and_then(|pin| pin.object()),
    ]
    .into_iter()
    .flatten()
    .chain(cloth_setup.iter().flat_map(|setup| &setup.touch))
    .filter_map(|name| scene.object(name.as_str()))
}

pub(crate) fn inputs(scene: &Scene) -> Option<Vec<u8>> {
    let lines: Vec<_> = scene
        .objects
        .iter()
        .filter(|object| spec(object).is_some())
        .map(|object| (object, dependencies(scene, object).collect::<Vec<_>>()))
        .collect();
    (!lines.is_empty()).then(|| {
        json(&(
            &scene.wind,
            rendom_scene::wake_objects(scene).collect::<Vec<_>>(),
            lines,
        ))
    })
}

fn error(message: impl Into<String>) -> Error {
    refused(
        "rope.solve",
        message,
        "check the line length, its anchors and its touch objects",
    )
}

fn pin(state: &FrameState, anchor: &rendom_scene::rope::Anchor) -> Result<Vec3, Error> {
    anchor
        .place(|name| state.object(name.as_str())?.space().ok())
        .ok_or_else(|| error("the hanging line needs a solid anchor with a CPU pose"))
}

fn turn(direction: Vec3) -> Turn {
    let axis = normalize(direction);
    if axis[2] <= -0.9999999 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let w = ((1.0 + axis[2]) * 0.5).sqrt();
    let v = scale(cross(UP, axis), 0.5 / w);
    [v[0], v[1], v[2], w]
}

fn body_turn(points: &[Vec3], node: usize, ends_fixed: bool) -> Turn {
    if !ends_fixed && node == points.len() - 1 {
        turn(sub(points[node - 1], points[node]))
    } else {
        UPRIGHT
    }
}

impl Rig {
    fn new(
        scene: &Scene,
        object: &Object,
        meshes: &BTreeMap<Digest, Arc<Mesh>>,
    ) -> Result<Self, Error> {
        let Build::Copies {
            hang: Some(spec),
            cloth_setup,
            ..
        } = &object.build
        else {
            unreachable!()
        };
        let supports = cloth_setup
            .iter()
            .flat_map(|setup| &setup.touch)
            .map(|name| {
                let target = scene
                    .object(name.as_str())
                    .ok_or_else(|| error(format!("unknown support {name}")))?;
                let shape = match &target.build {
                    Build::Solid { .. } => Support::Box,
                    Build::Mesh { digest, ticks, .. } if ticks.is_empty() => {
                        let mesh = meshes
                            .get(digest)
                            .filter(|mesh| mesh.skeleton.is_none())
                            .ok_or_else(|| error(format!("{name} needs a rigid mesh")))?;
                        Support::sheet_mesh(mesh)
                    }
                    _ => return Err(error(format!("{name} needs a solid box or rigid mesh"))),
                };
                Ok((name.clone(), shape))
            })
            .collect::<Result<_, Error>>()?;
        let bounds = spec
            .bodies
            .iter()
            .map(|body| {
                scene.models[&body.model]
                    .iter()
                    .flat_map(|part| {
                        WorldBox {
                            middle: part.at,
                            size: part.size,
                            turn: rendom_core::math::turn_around(UP, part.yaw.to_radians()),
                        }
                        .corners()
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            name: object.name.clone(),
            spec: spec.clone(),
            supports,
            bounds,
            preroll: cloth_setup.clone().unwrap_or_default().preroll,
        })
    }

    fn history(&self, film: crate::parts::Film<'_>, state: &FrameState) -> Result<History, Error> {
        let scene = film.scene;
        let strikes = &film.time.strikes;
        let shot = scene
            .shots
            .iter()
            .find(|shot| shot.name == state.shot)
            .expect("known cut");
        let start = shot.from.resolve(strikes)?;
        let end = state.shot_end;
        let object = scene.object(self.name.as_str()).expect("known line");
        let used: Vec<_> = dependencies(scene, object).collect();
        let model_sizes: Vec<_> = self
            .spec
            .bodies
            .iter()
            .map(|b| &scene.models[&b.model])
            .collect();
        let key = Digest::of_parts([
            ("engine", crate::ENGINE.as_bytes()),
            (
                "line history v1",
                json(&(
                    object,
                    &used,
                    &model_sizes,
                    &scene.wind,
                    rendom_scene::wake_objects(scene).collect::<Vec<_>>(),
                    strikes,
                    start,
                    end,
                ))
                .as_slice(),
            ),
        ]);
        let key = crate::simple::cloth::row_history_key(film, &state.shot, key);
        let directory = rendom_shader::default_cache_dir().join("cloth");
        let links = usize::from(self.spec.links);
        let steps = ((end.0 - start.0).max(0) + STEP - 1) / STEP;
        if let Some(history) = rendom_geometry::load_prepared::<History>("CLOTH", &directory, key)
            && history.start == start
            && history.points.len() == (steps as usize + 1) * (links + 1)
        {
            return Ok(history);
        }
        let names: Vec<_> = used.iter().map(|other| &other.name).collect();
        let mut poses = scene.clone();
        poses.objects.retain(|other| names.contains(&&other.name));
        poses.tracks.clear();
        poses.shots.retain(|other| other.name == shot.name);
        for shot in &mut poses.shots {
            shot.camera.truncate(1);
        }
        let field = film.wind_field()?;
        let floor = field.as_ref().map_or(0.0, |field| field.settings.ground);
        let read = |tick: Tick| -> Result<_, Error> {
            let tick = if film.rows.is_some() { tick.min(end - Tick(1)) } else { tick };
            let state = (crate::parts::Film { scene: &poses, ..film }).state_at(tick)?;
            let from = pin(&state, &self.spec.from)?;
            let to = self
                .spec
                .to
                .as_ref()
                .map(|anchor| pin(&state, anchor))
                .transpose()?;
            let boxes = self
                .supports
                .iter()
                .map(|(name, _)| state.object(name.as_str()).expect("known support").space())
                .collect::<Result<Vec<_>, _>>()?;
            Ok((from, to, boxes))
        };
        let (from, to, mut boxes) = read(start)?;
        let moving = used.iter().any(|object| {
            (film.rows.is_some() && film.can_lead(object)) || object
                .pieces()
                .is_some_and(|(_, graph)| !graph.nodes.is_empty())
        });
        let length = self.spec.link_length();
        let mut masses = vec![self.spec.weight * length; links + 1];
        let mut areas = vec![self.spec.thickness * length; links + 1];
        for i in [0, links] {
            masses[i] *= 0.5;
            areas[i] *= 0.5;
        }
        for body in &self.spec.bodies {
            masses[usize::from(body.node)] += body.mass;
            areas[usize::from(body.node)] += body.drag_area;
        }
        let mut line = Line::new(from, to, length, &masses).ok_or_else(|| {
            error(format!(
                "anchors of {} exceed its length at cut in",
                self.name
            ))
        })?;
        let mut history = History {
            start,
            points: Vec::with_capacity((steps as usize + 1) * (links + 1)),
        };
        let pre = (self.preroll * HZ as f32).round() as i64;
        for i in -pre..=steps {
            let tick = Tick(start.0 + i * STEP);
            let (a, b) = if i <= 0 || !moving {
                (from, to)
            } else {
                let (a, b, next) = read(Tick(tick.0.min(end.0 - 1)))?;
                boxes = next;
                (a, b)
            };
            if (i != 0 || pre == 0)
                && !line.step(
                    a,
                    b,
                    1.0 / HZ as f32,
                    |node, point, speed| {
                        let air = field.as_ref().map_or([0.0; 3], |field| {
                            field.velocity(point, tick.seconds() as f32)
                        });
                        let wind = sub(air, speed);
                        add(
                            [0.0, 0.0, -9.81],
                            scale(
                                wind,
                                0.6 * areas[node] * dot(wind, wind).sqrt() / masses[node],
                            ),
                        )
                    },
                    |points, mass| self.contact(points, mass, &boxes, floor),
                )
            {
                return Err(error(format!(
                    "{} cannot satisfy its length at {:.3} s",
                    self.name,
                    tick.seconds()
                )));
            }
            if i >= 0 {
                history.points.extend_from_slice(&line.points);
            }
        }
        rendom_geometry::save_prepared("CLOTH", &directory, key, &history);
        Ok(history)
    }

    fn contact(&self, points: &mut [Vec3], mass: &[f32], boxes: &[WorldBox], floor: f32) {
        let correction = |point: Vec3, margin: f32| {
            let mut next = point;
            next[2] = next[2].max(floor + margin);
            for ((_, support), space) in self.supports.iter().zip(boxes) {
                next = add(next, support.correction_for(space, next, margin));
            }
            sub(next, point)
        };
        let radius = self.spec.thickness * 0.5;
        for (point, &mass) in points.iter_mut().zip(mass) {
            if mass > 0.0 {
                *point = add(*point, correction(*point, radius));
            }
        }
        for i in 0..points.len() - 1 {
            if mass[i] == 0.0 && mass[i + 1] == 0.0 {
                continue;
            }
            for t in [0.25, 0.5, 0.75] {
                let (a, b) = (1.0 - t, t);
                let weight = a * a * mass[i] + b * b * mass[i + 1];
                let hit = correction(mix(points[i], points[i + 1], t), radius);
                points[i] = add(points[i], scale(hit, a * mass[i] / weight));
                points[i + 1] = add(points[i + 1], scale(hit, b * mass[i + 1] / weight));
            }
        }
        for (body, corners) in self.spec.bodies.iter().zip(&self.bounds) {
            let i = usize::from(body.node);
            if mass[i] == 0.0 {
                continue;
            }
            let turn = body_turn(points, i, self.spec.to.is_some());
            for &corner in corners {
                let point = add(points[i], rotate(turn, corner));
                points[i] = add(
                    points[i],
                    correction(point, super::cloth_support::CLEARANCE),
                );
            }
        }
    }
}

impl Actor {
    pub(super) fn cloth_point(&self, name: &Name, tick: Tick, t: f32) -> Option<Vec3> {
        if self.line.name != *name {
            return None;
        }
        let history = &self.resident.as_ref()?.1;
        Some(history.point(self.line.spec.links, tick, t))
    }

    pub(super) fn new(
        shaders: &mut Shaders,
        scene: &Scene,
        object: &Object,
        first: u32,
        meshes: &BTreeMap<Digest, Arc<Mesh>>,
    ) -> Result<Self, Error> {
        let line = Rig::new(scene, object, meshes)?;
        let Build::Copies { of, .. } = &object.build else {
            unreachable!()
        };
        let variants =
            std::iter::once(&of[0]).chain(line.spec.bodies.iter().map(|body| &body.model));
        let models = variants
            .map(|model| {
                let mut rows = Vec::new();
                for part in &scene.models[model] {
                    let (table, _) = part.pieces().expect("a model part has pieces");
                    rows.extend(table.pieces(part.id())?);
                }
                Ok(rows)
            })
            .collect::<Result<_, Error>>()?;
        Ok(Self {
            kernel: shaders.kernel(&shaders.engine("stored.slang"))?,
            first,
            line,
            link_size: scene.models[&of[0]][0].size,
            models,
            resident: None,
        })
    }

    pub(super) fn record(
        &mut self,
        passes: &mut Graph,
        now: BufferId,
        moment: &Moment,
        previous: Option<(crate::parts::Film<'_>, &FrameState)>,
        lights: &mut BTreeMap<Name, Vec3>,
    ) -> Result<(), Error> {
        if self
            .resident
            .as_ref()
            .is_none_or(|(shot, _)| *shot != moment.state.shot)
        {
            self.resident = Some((
                moment.state.shot.clone(),
                match previous {
                    Some((film, state)) => self.line.history(film, state)?,
                    None => self.line.history(moment.film, moment.state)?,
                },
            ));
        }
        let history = &self.resident.as_ref().expect("loaded cut").1;
        let spec = &self.line.spec;
        let count = usize::from(spec.links) + 1;
        let elapsed = (moment.state.tick.0 - history.start.0).max(0);
        let last = history.points.len() / count - 1;
        let index = ((elapsed / STEP) as usize).min(last);
        let next = (index + 1).min(last);
        let t = (elapsed % STEP) as f32 / STEP as f32;
        let mut points = [[0.0; 3]; rendom_mesh::rope::MAX_LINKS + 1];
        let points = &mut points[..count];
        for (i, point) in points.iter_mut().enumerate() {
            *point = mix(
                history.points[index * count + i],
                history.points[next * count + i],
                t,
            );
        }
        let length = spec.link_length();
        let from = pin(moment.state, &spec.from)?;
        let to = spec
            .to
            .as_ref()
            .map(|anchor| pin(moment.state, anchor))
            .transpose()?;
        if let Some((_, previous_state)) = previous {
            let moved_anchor = [Some(&spec.from), spec.to.as_ref()]
                .into_iter()
                .flatten()
                .find_map(|anchor| {
                    let name = anchor.object()?;
                    let before = previous_state.object(name.as_str())?.space().ok()?;
                    let after = moment.state.object(name.as_str())?.space().ok()?;
                    (before != after).then_some((before, after))
                });
            if let Some((before, after)) = moved_anchor {
                let [x, y, z, w] = before.turn;
                for point in points.iter_mut() {
                    let local = rotate([-x, -y, -z, w], sub(*point, before.middle));
                    *point = add(after.middle, rotate(after.turn, local));
                }
            }
        } else if !Line::sample(points, from, to, length) {
            return Err(error(format!(
                "{} cannot satisfy its length at shutter time",
                self.line.name
            )));
        }
        let mut rows = Vec::with_capacity(count - 1 + spec.bodies.len());
        for (i, pair) in points.windows(2).enumerate() {
            let delta = sub(pair[1], pair[0]);
            let span = dot(delta, delta).sqrt();
            let mut turn = turn(scale(delta, -1.0));
            let growth = match spec.kind {
                LinkKind::Rope => [
                    spec.thickness / self.link_size[0],
                    spec.thickness / self.link_size[1],
                    span / self.link_size[2],
                ],
                LinkKind::Chain => {
                    if i % 2 == 1 {
                        turn = turn_after(
                            turn,
                            [
                                0.0,
                                0.0,
                                std::f32::consts::FRAC_1_SQRT_2,
                                std::f32::consts::FRAC_1_SQRT_2,
                            ],
                        );
                    }
                    [span / length; 3]
                }
            };
            self.place_model(&mut rows, 0, mix(pair[0], pair[1], 0.5), turn, growth);
        }
        for (i, body) in spec.bodies.iter().enumerate() {
            let node = usize::from(body.node);
            let turn = body_turn(points, node, to.is_some());
            let place = points[node];
            self.place_model(&mut rows, i + 1, place, turn, [1.0; 3]);
            if let Some(light) = &body.light {
                lights.insert(light.look.clone(), add(place, rotate(turn, light.at)));
            }
        }
        let from = upload(passes, "hanging line pieces", &rows);
        passes
            .pass("place hanging line", &self.kernel)
            .constants("params", &[self.first, rows.len() as u32])
            .read("from", from)
            .update("now", now)
            .threads([rows.len() as u32, 1, 1]);
        Ok(())
    }

    fn place_model(
        &self,
        rows: &mut Vec<PieceNow>,
        model: usize,
        root: Vec3,
        turn: Turn,
        growth: Vec3,
    ) {
        for part in &self.models[model] {
            let offset = std::array::from_fn(|axis| part.rest_place[axis] * growth[axis]);
            let mut placed = PieceNow {
                place: [0.0; 3],
                row: self.first + rows.len() as u32,
                turn: turn_after(turn, part.rest_turn),
                size: std::array::from_fn(|axis| part.full_size[axis] * growth[axis]),
                at_rest: 0,
            };
            // Piece growth normally holds the bottom still. A rope segment
            // grows around its solved midpoint so its two ends meet its pins.
            placed.place = sub(add(root, rotate(turn, offset)), part.middle(&placed));
            rows.push(placed);
        }
    }
}

impl History {
    fn point(&self, links: u8, tick: Tick, t: f32) -> Vec3 {
        let links = usize::from(links);
        let width = links + 1;
        let elapsed = (tick.0 - self.start.0).max(0);
        let last = self.points.len() / width - 1;
        let index = ((elapsed / STEP) as usize).min(last);
        let next = (index + 1).min(last);
        let time = (elapsed % STEP) as f32 / STEP as f32;
        let along = t * links as f32;
        let node = (along as usize).min(links - 1);
        let at = |i| {
            mix(
                self.points[i * width + node],
                self.points[i * width + node + 1],
                along - node as f32,
            )
        };
        mix(at(index), at(next), time)
    }
}

#[cfg(test)]
pub(super) fn cloth_replay<'a>(
    film: crate::parts::Film<'a>,
    state: &FrameState,
    meshes: &BTreeMap<Digest, Arc<Mesh>>,
) -> Result<impl Fn(&Name, Tick, f32) -> Option<Vec3> + use<>, Error> {
    let mut tapes = BTreeMap::new();
    for object in film
        .scene
        .objects
        .iter()
        .filter(|object| spec(object).is_some())
    {
        let rig = Rig::new(film.scene, object, meshes)?;
        tapes.insert(
            object.name.clone(),
            (rig.spec.links, rig.history(film, state)?),
        );
    }
    Ok(move |name: &Name, tick: Tick, t: f32| {
        tapes
            .get(name)
            .map(|(links, history)| history.point(*links, tick, t))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_core::FilmTime;
    use std::{path::Path, time::Instant};

    #[test]
    #[ignore = "set RENDOM_ROPE_REPLAY to a scene and RENDOM_CLOTH_CACHE_BYTES=0 to time a cold history"]
    fn cloth_line_replay() {
        let path = std::env::var_os("RENDOM_ROPE_REPLAY").expect("path to the staged scene");
        let path = Path::new(&path);
        let folder = path.parent().unwrap();
        let scene = Scene::read(
            path.to_str().unwrap(),
            &std::fs::read_to_string(path).unwrap(),
        )
        .unwrap();
        let time = FilmTime::read(
            "clock.json",
            &std::fs::read_to_string(folder.join("clock.json")).unwrap(),
        )
        .unwrap();
        let meshes = scene
            .objects
            .iter()
            .filter_map(|object| {
                let Build::Mesh { digest, file, .. } = &object.build else {
                    return None;
                };
                Some((
                    *digest,
                    Arc::new(
                        Mesh::of(&rendom_mesh::Bytes::read(&folder.join(file)).unwrap()).unwrap(),
                    ),
                ))
            })
            .collect();
        let film = crate::parts::Film {
            scene: &scene,
            time: &time,
            folder,
            rows: None,
        };
        let state = film.state_at(Tick(0)).unwrap();
        let mut total = 0.0;
        for object in scene.objects.iter().filter(|object| spec(object).is_some()) {
            let rig = Rig::new(&scene, object, &meshes).unwrap();
            let start = Instant::now();
            let tape = rig.history(film, &state).unwrap();
            let seconds = start.elapsed().as_secs_f64();
            total += seconds;
            let count = usize::from(rig.spec.links) + 1;
            let length = rig.spec.link_length();
            let mut max_error: f32 = 0.0;
            let mut speed = vec![Vec::new(); rig.spec.bodies.len()];
            let mut prev = &tape.points[..count];
            for points in tape.points.chunks_exact(count) {
                for pair in points.windows(2) {
                    let delta = sub(pair[0], pair[1]);
                    max_error = max_error.max((dot(delta, delta).sqrt() / length - 1.0).abs());
                }
                for (body, speed) in rig.spec.bodies.iter().zip(&mut speed) {
                    let i = usize::from(body.node);
                    let delta = sub(points[i], prev[i]);
                    speed.push(dot(delta, delta).sqrt() * HZ as f32);
                }
                prev = points;
            }
            assert!(max_error <= 0.001);
            let lamps: Vec<_> = rig.spec.bodies.iter().zip(speed).map(|(body, speed)| {
                let at = |i| i as f64 / HZ as f64;
                let first = speed.iter().position(|&s| s >= 0.15).map(at);
                let rest = speed.iter().rposition(|&s| s >= 0.035).map(|i| at(i + 1));
                let peak = speed.iter().copied().fold(0.0_f32, f32::max);
                serde_json::json!({"node": body.node, "first_015_mps_s": first, "rest_0035_mps_s": rest, "peak_mps": peak})
            }).collect();
            println!(
                "{}",
                serde_json::json!({
                    "line": object.name, "links": rig.spec.links, "history_s": seconds,
                    "max_link_error_pct": 100.0 * max_error, "lamps": lamps,
                })
            );
        }
        println!("{}", serde_json::json!({"all_history_s":total}));
    }
}
