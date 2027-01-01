//! CPU replay for measuring a staged held-prop take without a GPU reservation.

use super::*;
use crate::parts::Film;
use crate::simple::cloth::{AnimationClock, Histories, history, sheet::Sheet};
use rendom_core::{FilmTime, Tick};
use rendom_mesh::Bytes;
use rendom_scene::{Build, Scene, state_at};
use serde_json::json;
use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::Path;

#[test]
#[ignore = "requires a staged take with build.hang and RENDOM_HANG_REPLAY set to its scene"]
fn held_lamp_replay() {
    let path = std::env::var_os("RENDOM_HANG_REPLAY").expect("path to the staged scene");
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
    let actor = scene
        .objects
        .iter()
        .find(|object| matches!(object.build, Build::Mesh { hang: Some(_), .. }))
        .unwrap();
    let Build::Mesh {
        file,
        cloth,
        cloth_setup,
        hang: Some(spec),
        ik,
        retarget,
        ..
    } = &actor.build
    else {
        unreachable!()
    };
    assert!(
        ik.is_empty() && retarget.is_none(),
        "replay takes a baked animation clip"
    );
    let mesh = Mesh::of(&Bytes::read(&folder.join(file)).unwrap()).unwrap();
    let skeleton = mesh.skeleton.as_ref().unwrap();
    let lamp = Binding::bind(spec, skeleton).unwrap();
    let rig = Rig::with_prop(skeleton, cloth, cloth_setup.as_ref(), Some(lamp.joint)).unwrap();
    let (sheet, drawing) = cloth_setup
        .as_ref()
        .filter(|setup| setup.kind == rendom_scene::cloth::ClothSolver::Sheet && !cloth.is_empty())
        .map_or_else(
            || (None, None),
            |setup| {
                let (sheet, drawing) = Sheet::bind(&mesh, cloth, setup, Some(lamp.joint)).unwrap();
                (Some(sheet), Some(drawing))
            },
        );
    let drawing = drawing.as_ref().unwrap_or(&mesh);
    let support_meshes = cloth_setup
        .iter()
        .flat_map(|setup| &setup.touch)
        .filter_map(|name| {
            let object = scene
                .objects
                .iter()
                .find(|object| object.name == *name)
                .unwrap();
            let Build::Mesh { file, digest, .. } = &object.build else {
                return None;
            };
            Some((
                *digest,
                std::sync::Arc::new(Mesh::of(&Bytes::read(&folder.join(file)).unwrap()).unwrap()),
            ))
        })
        .collect::<BTreeMap<_, _>>();
    let clock = Name::new(&format!("{}.time", actor.name)).unwrap();
    let clip = skeleton.clips.first().expect("a baked animation clip");
    let read = |state: &rendom_scene::FrameState, space| {
        let t = state
            .values
            .get(&clock)
            .copied()
            .unwrap_or(state.tick.seconds() as f32);
        Sample {
            bones: skeleton.bones_at(0, t, false),
            clock: AnimationClock {
                clip: Some(0),
                time: t,
                duration: 0.0,
            },
            space,
        }
    };
    assert_eq!(scene.shots.len(), 1);
    let state = state_at(&scene, &time.strikes, Tick(0)).unwrap();
    let start = std::time::Instant::now();
    let tape = history(
        &Histories::default(),
        Film {
            scene: &scene,
            time: &time,
            folder,
            rows: None,
        },
        actor,
        &state,
        &mesh,
        None,
        &support_meshes,
        sheet.as_ref(),
        read,
    )
    .unwrap();
    let history_seconds = start.elapsed().as_secs_f64();
    let parts: Vec<_> = drawing.parts.iter().map(|part| {
        json!({"node":part.node, "material":drawing.materials.get(part.material as usize).map(|m| &m.name),
            "first":part.first, "count":part.count})
    }).collect();
    let write = |name, bytes: &[u8]| std::fs::write(folder.join(name), bytes).unwrap();
    let mut poses = if std::env::var_os("RENDOM_HANG_KINEMATICS_ONLY").is_none() {
        write("triangles.bin", bytemuck::cast_slice(&drawing.triangles));
        Some(BufWriter::new(
            std::fs::File::create(folder.join("poses.bin")).unwrap(),
        ))
    } else {
        None
    };
    let mut record = Vec::new();
    for frame in 0.. {
        let tick = time.rate.frame_to_tick(frame);
        if tick >= time.end {
            break;
        }
        let state = state_at(&scene, &time.strikes, tick).unwrap();
        let mut sample = read(
            &state,
            state.object(actor.name.as_str()).unwrap().space().unwrap(),
        );
        let authored = sample.bones[lamp.joint];
        if let Some(sheet) = &sheet {
            sample.bones.resize(
                sample.bones.len() + sheet.joints,
                rendom_mesh::IDENTITY_BONE,
            );
        }
        tape.write_at(tick, &mut sample.bones);
        let solved = std::mem::replace(&mut sample.bones[lamp.joint], authored);
        lamp.apply(&mut sample, &mesh, solved);
        let (pivot, centre) = lamp.axes(&sample, &mesh);
        let bow = sub(centre, pivot);
        let length = dot(bow, bow).sqrt();
        let mut gap = f32::INFINITY;
        for body in rig.body.iter().filter(|body| body.role == Region::Leg) {
            let leg = rig.capsule(body, &sample, &mesh);
            for &probe in &lamp.probes {
                let pos = to_world(&sample, &mesh, transform(&sample.bones[lamp.joint], probe));
                let out = sub(pos, leg.nearest(pos));
                gap = gap.min(dot(out, out).sqrt() - leg.radius);
            }
        }
        if let Some(poses) = &mut poses {
            let mut skinned = drawing.skeleton.as_ref().unwrap().skin(&sample.bones);
            for point in &mut skinned.places {
                *point = to_world(&sample, &mesh, *point);
            }
            poses
                .write_all(bytemuck::cast_slice(&skinned.places))
                .unwrap();
        }
        record.push(json!({"frame":frame,"seconds":tick.seconds(),"angle_degrees":dot(unit(bow, DOWN), DOWN)
            .clamp(-1.0,1.0).acos().to_degrees(),"bow_metres":length,"leg_capsule_gap_metres":gap,
            "anchor":pivot,"centre":centre,"light":lamp.light(&sample, &mesh).map(|(_, point)| point)}));
    }
    if let Some(mut poses) = poses {
        poses.flush().unwrap();
    }
    write(
        "replay.json",
        &serde_json::to_vec_pretty(&json!({
            "parts":parts, "vertices":drawing.skeleton.as_ref().unwrap().rest_places.len(),
            "history_seconds":history_seconds, "clip_seconds":clip.duration, "frames":record,
        }))
        .unwrap(),
    );
}
