//! A bodyless sheet uses the garment's edge, air and set-contact projections.

use super::*;
use crate::simple::rope;
use rendom_mesh::{BoneNode, mesh_to_world_point, world_to_mesh_point};
use rendom_scene::{
    Scene,
    cloth::{FreeSheet, SheetPin},
};

const PASSES: usize = 24;
const STRAIN_PASSES: usize = 32;
const MAX_POINTS: usize = 1536;
const UP: Vec3 = [0.0, 0.0, 1.0];

pub(in crate::simple) struct Free {
    rest: Vec<Vec3>,
    faces: Vec<[usize; 3]>,
    edges: Vec<[usize; 2]>,
    bends: Vec<[usize; 2]>,
    frames: Vec<(usize, BoneMatrix)>,
    shapes: Vec<Option<(usize, f32)>>,
    spec: FreeSheet,
}

pub(crate) fn setup(object: &Object) -> Option<&ClothSetup> {
    match &object.build {
        Build::Mesh {
            cloth_setup: Some(setup),
            ..
        } if setup.free.is_some() => Some(setup),
        _ => None,
    }
}

fn targets<'a>(scene: &'a Scene, setup: &'a ClothSetup) -> impl Iterator<Item = &'a Object> {
    setup
        .touch
        .iter()
        .chain(
            setup
                .free
                .iter()
                .flat_map(|free| free.pins.iter().flat_map(SheetPin::targets)),
        )
        .filter_map(|name| scene.object(name.as_str()))
}

pub(crate) fn inputs(scene: &Scene) -> Option<Vec<u8>> {
    let actors: Vec<_> = scene
        .objects
        .iter()
        .filter_map(|object| {
            setup(object).map(|setup| (object, targets(scene, setup).collect::<Vec<_>>()))
        })
        .collect();
    (!actors.is_empty()).then(|| {
        json(&(
            &scene.wind,
            rendom_scene::wake_objects(scene).collect::<Vec<_>>(),
            rope::inputs(scene),
            actors,
        ))
    })
}

fn squared(v: Vec3) -> f32 {
    dot(v, v)
}

fn normals(faces: &[[usize; 3]], positions: &[Vec3]) -> Vec<Vec3> {
    let mut result = vec![[0.0; 3]; positions.len()];
    for &[a, b, c] in faces {
        let normal = cross(
            sub(positions[b], positions[a]),
            sub(positions[c], positions[a]),
        );
        for i in [a, b, c] {
            result[i] = add(result[i], normal);
        }
    }
    result.into_iter().map(|normal| unit(normal, UP)).collect()
}

impl Free {
    pub(in crate::simple) fn bind(
        mesh: &Mesh,
        object: &Object,
        spec: &FreeSheet,
    ) -> Result<(Self, Mesh), Error> {
        if mesh.skeleton.is_some() || !mesh.moments.is_empty() {
            return Err(error("free cloth needs a static mesh without a skin"));
        }
        let mut points = BTreeMap::new();
        let mut rest = Vec::new();
        let ids: Vec<_> = mesh
            .corners
            .iter()
            .map(|corner| {
                // Merge UV seams and split normals while retaining their drawing corners.
                let key = corner.place.map(|v| (v * 100_000.0).round() as i64);
                *points.entry(key).or_insert_with(|| {
                    let i = rest.len();
                    rest.push(corner.place);
                    i
                })
            })
            .collect();
        let faces: Vec<_> = mesh
            .triangles
            .iter()
            .map(|face| face.map(|i| ids[i as usize]))
            .filter(|&[a, b, c]| {
                a != b
                    && b != c
                    && c != a
                    && squared(cross(sub(rest[b], rest[a]), sub(rest[c], rest[a]))) > 1e-14
            })
            .collect();
        if faces.is_empty() || rest.len() > MAX_POINTS {
            return Err(error(format!(
                "free sheet {} needs triangles and at most {MAX_POINTS} welded vertices",
                object.name
            )));
        }
        let mut sides = BTreeMap::<[usize; 2], Vec<usize>>::new();
        for &[a, b, c] in &faces {
            for (i, j, k) in [(a, b, c), (b, c, a), (c, a, b)] {
                sides.entry([i.min(j), i.max(j)]).or_default().push(k);
            }
        }
        let boundary: BTreeSet<_> = sides
            .iter()
            .filter(|(_, opposite)| opposite.len() == 1)
            .flat_map(|(edge, _)| edge)
            .copied()
            .collect();
        let mut shapes = vec![None; rest.len()];
        for (i, pin) in spec.pins.iter().enumerate() {
            let matched: Vec<_> = if let Some(position) = pin.point {
                rest.iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        squared(sub(**a, position)).total_cmp(&squared(sub(**b, position)))
                    })
                    .filter(|(_, vertex)| squared(sub(**vertex, position)) < 0.000004)
                    .map(|(node, _)| (node, 0.0))
                    .into_iter()
                    .collect()
            } else {
                let [a, b] = pin.edge.expect("checked pin edge");
                let axis = sub(b, a);
                boundary
                    .iter()
                    .filter_map(|&node| {
                        let d = sub(rest[node], a);
                        let fraction = (dot(d, axis) / squared(axis)).clamp(0.0, 1.0);
                        (squared(sub(rest[node], mix(a, b, fraction))) < 0.000004)
                            .then_some((node, fraction))
                    })
                    .collect()
            };
            if matched.len() < if pin.edge.is_some() { 2 } else { 1 }
                || matched.iter().any(|&(node, _)| shapes[node].is_some())
            {
                return Err(error(format!(
                    "{} pin {} needs distinct vertices within 2 mm of its point or boundary edge",
                    object.name,
                    i + 1
                )));
            }
            for (node, fraction) in matched {
                shapes[node] = Some((i, fraction));
            }
        }
        let edges: Vec<_> = sides.keys().copied().collect();
        let bends: Vec<_> = sides
            .values()
            .filter_map(|opposite| match opposite.as_slice() {
                &[a, b] if a != b => Some([a, b]),
                _ => None,
            })
            .collect();
        let normals = normals(&faces, &rest);
        let mut peer: Vec<_> = (0..rest.len()).collect();
        for &[a, b] in &edges {
            peer[a] = b;
            peer[b] = a;
        }
        let frames = rest
            .iter()
            .zip(&normals)
            .zip(&peer)
            .map(|((&p, &normal), &other)| {
                (
                    other,
                    invert_rigid(&frame_from_axes(p, normal, sub(rest[other], p))),
                )
            })
            .collect();

        // A thin pair of faces gives each side its own outward normal in both
        // raster and ray tracing. Both faces use the same welded sheet points.
        let count = mesh.corners.len() as u32;
        let mut drawing = mesh.clone();
        let size = rendom_mesh::safe_mesh_size(mesh.size());
        let offset = |normal: Vec3| {
            std::array::from_fn(|axis| {
                0.0007 * normal[axis] * size[axis] / object.size[axis].max(1e-4)
            })
        };
        drawing.corners = [1.0, -1.0]
            .into_iter()
            .flat_map(|side| {
                let ids = &ids;
                let normals = &normals;
                mesh.corners.iter().enumerate().map(move |(i, corner)| {
                    let normal = scale(normals[ids[i]], side);
                    rendom_mesh::Corner {
                        place: add(corner.place, offset(normal)),
                        normal,
                        ..*corner
                    }
                })
            })
            .collect();
        drawing.patterns.extend_from_slice(&mesh.patterns);
        drawing.triangles.clear();
        for part in &mut drawing.parts {
            let original = &mesh.triangles[part.first as usize..(part.first + part.count) as usize];
            part.first = drawing.triangles.len() as u32;
            drawing.triangles.extend_from_slice(original);
            drawing.triangles.extend(
                original
                    .iter()
                    .map(|&[a, b, c]| [a + count, c + count, b + count]),
            );
            part.count *= 2;
        }
        let names = |i| format!("sheet_{i}");
        drawing.skeleton = Some(rendom_mesh::Skeleton {
            nodes: (0..rest.len())
                .map(|i| BoneNode {
                    name: names(i),
                    parent: None,
                    translation: [0.0; 3],
                    rotation: rendom_core::math::UPRIGHT,
                    scale: [1.0; 3],
                    matrix: None,
                })
                .collect(),
            joints: (0..rest.len())
                .map(|i| Joint {
                    name: names(i),
                    node: i as u32,
                    inverse_bind: IDENTITY_BONE,
                })
                .collect(),
            rest_places: drawing.corners.iter().map(|corner| corner.place).collect(),
            rest_normals: drawing.corners.iter().map(|corner| corner.normal).collect(),
            weights: ids
                .iter()
                .cycle()
                .take(count as usize * 2)
                .map(|&i| SkinWeight {
                    joints: [i as u16, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                })
                .collect(),
            clips: Vec::new(),
        });
        Ok((
            Self {
                rest,
                faces,
                edges,
                bends,
                frames,
                shapes,
                spec: spec.clone(),
            },
            drawing,
        ))
    }

    pub(in crate::simple) fn history(
        &self,
        film: Film<'_>,
        state: &FrameState,
        object: &Object,
        mesh: &Mesh,
        meshes: &BTreeMap<Digest, Arc<Mesh>>,
        line_at: impl Fn(&Name, Tick, f32) -> Option<Vec3>,
    ) -> Result<(History, f32), Error> {
        let setup = setup(object).expect("free sheet setup");
        let shot = film
            .scene
            .shots
            .iter()
            .find(|shot| shot.name == state.shot)
            .expect("known cut");
        let start = shot.from.resolve(&film.time.strikes)?;
        let last = Tick(state.shot_end.0 - 1);
        let steps = ((last.0 - start.0 + STRIDE - 1) / STRIDE) as usize;
        let count = self.rest.len();
        let key = Digest::of_parts([
            ("engine", crate::ENGINE.as_bytes()),
            (
                "free sheet 4",
                json(&(object, inputs(film.scene), &film.time.strikes, start, last)).as_slice(),
            ),
        ]);
        let directory = rendom_shader::default_cache_dir().join("cloth");
        if let Some((tape, stretch)) =
            rendom_geometry::load_prepared::<(History, f32)>("CLOTH", &directory, key)
            && tape.start == start
            && tape.last == last
            && tape.stride == STRIDE
            && tape.bones.len() == (steps + 1) * count
            && tape.joints.len() == count
        {
            return Ok((tape, stretch));
        }
        let used: Vec<_> = targets(film.scene, setup)
            .map(|other| &other.name)
            .collect();
        let mut scene = film.scene.clone();
        scene
            .objects
            .retain(|other| other.name == object.name || used.contains(&&other.name));
        scene.shots.retain(|own| own.name == state.shot);
        keep_pose_inputs(&mut scene);
        scene.tracks.clear();
        let moving = scene.objects.iter().any(|object| {
            object
                .pieces()
                .is_some_and(|(_, graph)| !graph.nodes.is_empty())
        });
        let first = state_at(&scene, &film.time.strikes, start)?;
        let actor_space = |frame: &FrameState| {
            frame
                .object(object.name.as_str())
                .expect("free sheet")
                .space()
        };
        let world = actor_space(&first)?;
        let posed = |p, space: WorldBox| {
            mesh_to_world_point(
                p,
                space.middle,
                space.turn,
                space.size,
                mesh.middle(),
                mesh.size(),
            )
        };
        let rest: Vec<_> = self.rest.iter().map(|&p| posed(p, world)).collect();
        let field = rendom_scene::wind_field(film.scene, &film.time.strikes)?;
        let ground = field.as_ref().map_or(0.0, |f| f.settings.ground);
        let mut supports: Vec<_> = setup
            .touch
            .iter()
            .map(|name| {
                let target = scene.object(name.as_str()).expect("checked cloth support");
                let shape = match &target.build {
                    Build::Solid { .. } => Support::Box,
                    Build::Mesh { digest, .. } => {
                        let mesh = meshes
                            .get(digest)
                            .filter(|m| m.skeleton.is_none())
                            .ok_or_else(|| {
                                error(format!("free cloth support {name} needs a rigid mesh"))
                            })?;
                        Support::sheet_mesh(mesh)
                    }
                    _ => return Err(error(format!("invalid free cloth support {name}"))),
                };
                Ok((
                    shape,
                    first.object(name.as_str()).expect("support pose").space()?,
                ))
            })
            .collect::<Result<_, Error>>()?;
        let mut incident = vec![0.0; count];
        for face in &self.faces {
            let [a, b, c] = face.map(|i| rest[i]);
            let area = squared(cross(sub(b, a), sub(c, a))).sqrt();
            for &i in face {
                incident[i] += area;
            }
        }
        let air_mass: Vec<_> = incident
            .into_iter()
            .map(|area| {
                if area > 0.0 {
                    0.6 * self.spec.drag / (area * self.spec.weight)
                } else {
                    0.0
                }
            })
            .collect();
        let release: Vec<_> = self
            .spec
            .pins
            .iter()
            .map(|pin| {
                pin.release
                    .as_ref()
                    .map(|time| time.resolve(&film.time.strikes))
                    .transpose()
            })
            .collect::<Result<_, _>>()?;
        let constraint_lengths = |edges: &[[usize; 2]]| -> Vec<f32> {
            edges
                .iter()
                .map(|&[a, b]| squared(sub(rest[a], rest[b])).sqrt())
                .collect()
        };
        let lengths = constraint_lengths(&self.edges);
        let bend_lengths = constraint_lengths(&self.bends);
        let mut tape = History {
            start,
            last,
            stride: STRIDE,
            joints: (0..count).collect(),
            bones: Vec::new(),
            jumps: Vec::new(),
        };
        tape.bones
            .try_reserve_exact((steps + 1).saturating_mul(count))
            .map_err(|_| error("free sheet history is too large"))?;
        let mut stretch: f32 = 0.0;
        let mut points = rest.clone();
        let mut before = rest;
        let mut velocity = vec![[0.0; 3]; count];
        let mut air = velocity.clone();
        let mut force = velocity.clone();
        let mut inv_mass = vec![1.0; count];
        let mut contacts = self.contacts(supports.len());
        let lap = vec![None; count];
        let mut response = Response::new(count);
        let pre = (setup.preroll / DT).round() as i64;
        for step in -pre..=steps as i64 {
            let tick = Tick((start.0 + step * STRIDE).min(last.0));
            let held_time = tick.max(start);
            let changed = (step > 0 && moving)
                .then(|| state_at(&scene, &film.time.strikes, tick))
                .transpose()?;
            let frame = changed.as_ref().unwrap_or(&first);
            let world = actor_space(frame)?;
            if changed.is_some() {
                for (name, (_, space)) in setup.touch.iter().zip(&mut supports) {
                    *space = frame.object(name.as_str()).expect("support pose").space()?;
                }
            }
            for (i, &p) in points.iter().enumerate() {
                velocity[i] = sub(p, before[i]);
                air[i] = field
                    .as_ref()
                    .map_or([0.0; 3], |wind| wind.velocity(p, tick.seconds() as f32));
            }
            force.fill([0.0; 3]);
            air_forces(
                &self.faces,
                &points,
                &velocity,
                &air,
                &air_mass,
                &mut force,
                |_, _, _| false,
            );
            for i in 0..count {
                let previous = before[i];
                before[i] = points[i];
                let pin =
                    self.shapes[i].filter(|&(pin, _)| release[pin].is_none_or(|at| tick < at));
                inv_mass[i] = if pin.is_none() { 1.0 } else { 0.0 };
                if let Some((pin, u)) = pin {
                    let pin = &self.spec.pins[pin];
                    points[i] = if let Some(line) = &pin.line {
                        line_at(
                            &line.object,
                            held_time,
                            line.span[0] + (line.span[1] - line.span[0]) * u,
                        )
                        .ok_or_else(|| {
                            error(format!(
                                "missing solved line {} for {}",
                                line.object, object.name
                            ))
                        })?
                    } else if let Some(from) = &pin.from {
                        let get = |name: &Name| frame.object(name.as_str())?.space().ok();
                        let a = from
                            .place(get)
                            .ok_or_else(|| error("missing free cloth anchor"))?;
                        let b = pin
                            .to
                            .as_ref()
                            .map_or(Some(a), |to| to.place(get))
                            .ok_or_else(|| error("missing free cloth anchor"))?;
                        mix(a, b, u)
                    } else {
                        posed(self.rest[i], world)
                    };
                } else {
                    let drag = scale(sub(before[i], previous), 0.94);
                    points[i] = add(
                        before[i],
                        add(drag, scale(add([0.0, 0.0, -9.81], force[i]), DT * DT)),
                    );
                }
            }
            for contact in &mut contacts {
                contact.free = contact.ids.map(|i| inv_mass[i] > 0.0);
                contact.movable = contact.free[..contact.len]
                    .iter()
                    .filter(|&&free| free)
                    .count();
            }
            for pass in 0..PASSES + STRAIN_PASSES {
                let limiting = pass >= PASSES;
                let mut adjusted = false;
                if !limiting && pass % 3 == 0 {
                    for (&[a, b], &length) in self.bends.iter().zip(&bend_lengths) {
                        project_edge(
                            &mut points,
                            [a, b],
                            length,
                            0.022,
                            [inv_mass[a], inv_mass[b]],
                        );
                    }
                }
                for (&[a, b], &rest) in self.edges.iter().zip(&lengths) {
                    if limiting && squared(sub(points[b], points[a])) <= (1.021 * rest).powi(2) {
                        continue;
                    }
                    adjusted = true;
                    project_edge(
                        &mut points,
                        [a, b],
                        if limiting { 1.008 * rest } else { rest },
                        if limiting { 1.32 } else { 1.0 },
                        [inv_mass[a], inv_mass[b]],
                    );
                }
                if (pass % 8 == 0
                    || pass + 1 == PASSES
                    || pass + 1 == PASSES + STRAIN_PASSES
                    || !adjusted)
                    && (!supports.is_empty() || points.iter().any(|p| p[2] < ground + CLEARANCE))
                {
                    solve_contact(
                        &mut contacts,
                        &mut points,
                        &before,
                        None,
                        ground,
                        &supports,
                        &mut response,
                        &lap,
                        UP,
                        pass == 0
                            || pass + 1 == PASSES
                            || pass + 1 == PASSES + STRAIN_PASSES
                            || !adjusted,
                        false,
                        None,
                    );
                }
                if !adjusted {
                    break;
                }
            }
            for (i, place) in points.iter_mut().enumerate() {
                if response.on_set[i] {
                    let delta = sub(*place, before[i]);
                    before[i] = add(before[i], scale(delta, 0.26));
                }
            }
            response.on_set.fill(false);
            response.travel.fill([0.0; 3]);
            if step >= 0 {
                for (&[a, b], &length) in self.edges.iter().zip(&lengths) {
                    stretch = stretch.max(squared(sub(points[a], points[b])).sqrt() / length - 1.0);
                }
                let local: Vec<_> = points
                    .iter()
                    .map(|&p| {
                        world_to_mesh_point(
                            p,
                            world.middle,
                            world.turn,
                            world.size,
                            mesh.middle(),
                            mesh.size(),
                        )
                    })
                    .collect();
                let normals = normals(&self.faces, &local);
                for (i, &(other, inverse)) in self.frames.iter().enumerate() {
                    let matrix = frame_from_axes(local[i], normals[i], sub(local[other], local[i]));
                    tape.bones.push(mul_bone(&matrix, &inverse));
                }
                tape.jumps.push(false);
            }
        }
        rendom_geometry::save_prepared("CLOTH", &directory, key, &(&tape, stretch));
        Ok((tape, stretch))
    }

    fn contacts(&self, supports: usize) -> Vec<Contact> {
        self.faces
            .iter()
            .map(|&face| (face, 3))
            .chain(self.edges.iter().map(|&[a, b]| ([a, b, a], 2)))
            .chain((0..self.rest.len()).map(|i| ([i; 3], 1)))
            .map(|(ids, len)| Contact {
                ids,
                len,
                free: [true; 3],
                movable: len,
                margin: CLEARANCE,
                scarf: false,
                guide: UP,
                exterior: None,
                body_face: None,
                body_thigh: None,
                carrier: [0.0; 3],
                safe: vec![None; supports],
                plane: None,
                set_plane: None,
                push: [0.0; 3],
                on_set: false,
                on_body: false,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_core::FilmTime;
    use std::{path::Path, time::Instant};

    #[test]
    #[ignore = "set RENDOM_FREE_CLOTH_REPLAY and disable RENDOM_CLOTH_CACHE_BYTES for a cold take"]
    fn cloth_free_replay() {
        let path = std::env::var_os("RENDOM_FREE_CLOTH_REPLAY").expect("path to the staged scene");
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
        let meshes: BTreeMap<_, _> = scene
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
        let film = Film {
            scene: &scene,
            time: &time,
            folder,
        };
        let state = state_at(&scene, &time.strikes, Tick(0)).unwrap();
        let began = Instant::now();
        let line = rope::cloth_replay(film, &state, &meshes).unwrap();
        let line_seconds = began.elapsed().as_secs_f64();
        let mut total = line_seconds;
        let mut peak: f32 = 0.0;
        for object in scene
            .objects
            .iter()
            .filter(|object| setup(object).is_some())
        {
            let Build::Mesh { digest, .. } = object.build else {
                unreachable!()
            };
            let spec = setup(object).unwrap().free.as_ref().unwrap();
            let (sheet, mesh) = Free::bind(&meshes[&digest], object, spec).unwrap();
            let began = Instant::now();
            let (tape, stretch) = sheet
                .history(film, &state, object, &mesh, &meshes, &line)
                .unwrap();
            let seconds = began.elapsed().as_secs_f64();
            let final_pose = &tape.bones[tape.bones.len() - sheet.rest.len()..];
            let min_z = final_pose
                .iter()
                .zip(&sheet.rest)
                .map(|(matrix, &p)| {
                    mesh_to_world_point(
                        transform(matrix, p),
                        object.at,
                        object.turn(),
                        object.size,
                        mesh.middle(),
                        mesh.size(),
                    )[2]
                })
                .fold(f32::INFINITY, f32::min);
            total += seconds;
            peak = peak.max(stretch);
            println!(
                "{}",
                serde_json::json!({"sheet": object.name, "points":sheet.rest.len(),
                "history_s":seconds, "stretch_pct":stretch*100.0,"last_min_z_m":min_z})
            );
        }
        println!(
            "{}",
            serde_json::json!({"all_history_s":total,"line_history_s":line_seconds, "peak_stretch_pct":peak*100.0})
        );
        assert!(peak <= 0.03, "at least one edge stretched more than 3%");
    }
}
