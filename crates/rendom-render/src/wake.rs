//! The Fast air obstacle packet, shared by drawing and frame identity.

use rendom_core::math::Vec3;
use rendom_core::{Digest, Error, Failure, Tick};
use rendom_mesh::{Bytes, Mesh, mesh_to_world_point};
use rendom_scene::{Build, ClipShare, Film, FrameState, Object, Scene, WorldBox};
use std::collections::{BTreeMap, btree_map::Entry};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
pub(crate) struct AirObstacle {
    pub pos_radius: [f32; 4],
    pub vel_height: [f32; 4],
}

/// Maximum obstacle + swept-wake trail nodes generating stateless fog parting and Karman swirls.
pub(crate) const MAX_AIR_OBSTACLES: usize = 64;

/// Deterministic past-time offsets (seconds) sampled per moving figure to build a stateless wake trail.
const WAKE_TRAIL_AGES: [f32; 10] = [0.0, 0.28, 0.58, 0.92, 1.30, 1.72, 2.20, 2.75, 3.35, 4.00];

fn candidates(scene: &Scene) -> impl Iterator<Item = &Object> {
    // Collect solid figure & wind-wake obstacle capsules for potential-flow parting + Karman lee wake!
    let mut wake_names: Vec<String> = Vec::new();
    if let Some(w) = &scene.wind {
        for src in &w.settings().sources {
            match src {
                rendom_scene::wind::Source::Wake { object, .. } => {
                    for n in object.names() {
                        wake_names.push(n.clone());
                    }
                }
                rendom_scene::wind::Source::Shelter { object } => wake_names.push(object.clone()),
                rendom_scene::wind::Source::ObstacleEddies { obstacle } => {
                    wake_names.push(obstacle.clone());
                }
                _ => {}
            }
        }
    }
    scene.by_name().into_iter().filter(move |obj| {
        !obj.hidden
            && obj.class != "air"
            && !matches!(obj.build, Build::Volume { .. } | Build::Points { .. })
            && (obj.class == "person" || wake_names.iter().any(|name| name == obj.name.as_str()))
    })
}

/// CPU meshes used to evaluate the same root motion when calculating frame identities.
pub(crate) struct WakeMeshes(BTreeMap<Digest, Mesh>);

impl WakeMeshes {
    pub(crate) fn read(film: Film<'_>) -> Result<Self, Error> {
        let mut meshes = BTreeMap::new();
        for object in candidates(film.scene) {
            let Build::Mesh { file, digest, .. } = &object.build else {
                continue;
            };
            if let Entry::Vacant(slot) = meshes.entry(*digest) {
                let bytes = Bytes::read(&film.folder.join(file))?;
                let found = rendom_mesh::digest(&bytes);
                if found != *digest {
                    return Err(Error::new(
                        Failure::Refused,
                        "mesh.digest",
                        format!(
                            "the mesh \"{file}\" of \"{}\" has the digest {found}, the scene names {digest}",
                            object.name
                        ),
                        format!(
                            "if the new file is right, take it: rendom scene set {}.build.digest {found}",
                            object.name
                        ),
                    ));
                }
                slot.insert(Mesh::read_moments(&bytes, None)?);
            }
        }
        for object in candidates(film.scene) {
            let count = match &object.build {
                Build::Mesh { digest, .. } => meshes[digest]
                    .skeleton
                    .as_ref()
                    .map_or(0, |s| s.clips.len()),
                _ => 0,
            };
            for shot in film.rows.into_iter().flat_map(|rows| rows.shots.values()) {
                shot.check_clips(&object.name, count)?;
            }
        }
        Ok(Self(meshes))
    }

    pub(crate) fn packet(
        &self,
        film: Film<'_>,
        state: &FrameState,
    ) -> Result<Vec<AirObstacle>, Error> {
        obstacles(film, state, |object, space, seconds, clip| {
            let Build::Mesh { digest, hang, .. } = &object.build else {
                return None;
            };
            root_at(
                &self.0[digest],
                object.name.as_str(),
                state,
                space,
                seconds,
                clip,
                hang.is_none(),
            )
        })
    }
}

/// Resolves the obstacle packets consumed by the air passes.
pub(crate) fn obstacles(
    film: Film<'_>,
    state: &FrameState,
    root: impl Fn(&Object, WorldBox, f32, Option<ClipShare>) -> Option<Vec3>,
) -> Result<Vec<AirObstacle>, Error> {
    let now_sec = state.tick.seconds() as f32;
    let first = if film.rows.is_some() {
        film.scene
            .shots
            .iter()
            .find(|shot| shot.name == state.shot)
            .map(|shot| shot.from.resolve(&film.time.strikes))
            .transpose()?
    } else {
        None
    };
    let eval_world_box_at = |obj: &rendom_scene::Object, sec: f32| -> Result<_, Error> {
        let tick = Tick((f64::from(sec.max(0.0)) * 48_000.0).round() as i64);
        let tick = first.map_or(tick, |first| tick.clamp(first, state.shot_end - Tick(1)));
        if let Some(base) = film.pose_at(obj, tick)?.base {
            let size = obj.body();
            let space = WorldBox {
                middle: base.place,
                turn: base.turn,
                size: std::array::from_fn(|axis| size[axis] * base.scale[axis]),
            };
            let clip = base.clips.into_iter().find(|share| share.weight == 1.0);
            return Ok((space, clip));
        }
        let space = if (sec - now_sec).abs() < 1e-4 {
            state
                .object(obj.name.as_str())
                .and_then(|object| object.space().ok())
        } else {
            None
        };
        Ok((
            space.unwrap_or_else(|| WorldBox {
                middle: obj.at,
                turn: obj.turn(),
                size: obj.body(),
            }),
            None,
        ))
    };

    let mut obstacles = Vec::new();
    for obj in candidates(film.scene) {
        if obstacles.len() >= MAX_AIR_OBSTACLES {
            break;
        }
        let (wb_now, _) = eval_world_box_at(obj, now_sec)?;
        if wb_now.size.contains(&0.0) {
            continue;
        }
        let radius = (0.5 * wb_now.size[0].max(wb_now.size[1])).clamp(0.38, 12.0);
        let height = wb_now.size[2].max(0.5);

        let foot_at = |sec: f32| -> Result<Vec3, Error> {
            let (wb, clip) = eval_world_box_at(obj, sec)?;
            let sec = first.map_or(sec, |first| sec.max(first.seconds() as f32));
            Ok(root(obj, wb, sec, clip).unwrap_or([
                wb.middle[0],
                wb.middle[1],
                wb.middle[2] - 0.5 * wb.size[2],
            ]))
        };

        let p_now = foot_at(now_sec)?;
        // Check if this figure actually moves (either via keys or skinned root motion) before emitting a full trail.
        let p_prev = foot_at((now_sec - 0.35).max(0.0))?;
        let p_earlier = foot_at((now_sec - 1.50).max(0.0))?;
        let moved = ((p_now[0] - p_prev[0]).hypot(p_now[1] - p_prev[1]) > 0.01)
            || ((p_now[0] - p_earlier[0]).hypot(p_now[1] - p_earlier[1]) > 0.02);

        if moved && obstacles.len() + WAKE_TRAIL_AGES.len() <= MAX_AIR_OBSTACLES {
            let mut trail_pts = [[0.0f32; 3]; WAKE_TRAIL_AGES.len()];
            for (k, &age) in WAKE_TRAIL_AGES.iter().enumerate() {
                trail_pts[k] = foot_at((now_sec - age).max(0.0))?;
            }
            for (k, &age) in WAKE_TRAIL_AGES.iter().enumerate() {
                let (vx, vy) = if k + 1 < WAKE_TRAIL_AGES.len() {
                    let dt = (WAKE_TRAIL_AGES[k + 1] - age).max(0.05);
                    (
                        (trail_pts[k][0] - trail_pts[k + 1][0]) / dt,
                        (trail_pts[k][1] - trail_pts[k + 1][1]) / dt,
                    )
                } else {
                    let dt = (age - WAKE_TRAIL_AGES[k - 1]).max(0.05);
                    (
                        (trail_pts[k - 1][0] - trail_pts[k][0]) / dt,
                        (trail_pts[k - 1][1] - trail_pts[k][1]) / dt,
                    )
                };
                let p = trail_pts[k];
                obstacles.push(AirObstacle {
                    pos_radius: [p[0], p[1], p[2], radius],
                    vel_height: [vx, vy, age, height],
                });
            }
        } else {
            obstacles.push(AirObstacle {
                pos_radius: [p_now[0], p_now[1], p_now[2], radius],
                vel_height: [0.0, 0.0, 0.0, height],
            });
        }
    }
    Ok(obstacles)
}

/// A world-space foot centre, including the clip's animated root translation.
pub(crate) fn root_at(
    mesh: &Mesh,
    name: &str,
    state: &FrameState,
    world_box: WorldBox,
    seconds: f32,
    performed: Option<ClipShare>,
    looping: bool,
) -> Option<Vec3> {
    let skeleton = mesh.skeleton.as_ref()?;
    let val = |suffix: &str| {
        let key = format!("{name}.{suffix}");
        state
            .values
            .iter()
            .find(|(k, _)| k.as_str() == key)
            .map(|(_, v)| *v)
    };
    let (clip_opt, anim_t) = if skeleton.clips.is_empty() {
        (None, 0.0)
    } else if let Some(share) = performed {
        (Some(share.clip as usize), share.time)
    } else {
        let clip = val("clip")
            .map_or(0, |v| v.max(0.0).round() as usize)
            .min(skeleton.clips.len() - 1);
        let dur = skeleton.clips[clip].duration;
        let pace = val("pace").unwrap_or(1.0);
        let phase = val("phase").unwrap_or(0.0);
        (Some(clip), seconds.max(0.0) * pace + phase * dur)
    };
    let root_node = skeleton
        .joints
        .iter()
        .find(|j| {
            let low = j.name.to_ascii_lowercase();
            low.contains("pelvis") || low.contains("hips") || low.contains("root")
        })
        .or_else(|| skeleton.joints.first())
        .map(|j| j.node as usize)
        .unwrap_or(0);
    let (_, worlds) = skeleton.eval_locals_and_worlds_with_ik(clip_opt, anim_t, looping, &[]);
    let (_, rest_worlds) = skeleton.eval_locals_and_worlds_with_ik(None, 0.0, true, &[]);
    let wm = worlds.get(root_node)?;
    let rm = rest_worlds.get(root_node)?;
    let mesh_mid = mesh.middle();
    let mesh_pt = [
        mesh_mid[0] + (wm[0][3] - rm[0][3]) as f32,
        mesh_mid[1] + (wm[1][3] - rm[1][3]) as f32,
        mesh_mid[2],
    ];
    let wp = mesh_to_world_point(
        mesh_pt,
        world_box.middle,
        world_box.turn,
        world_box.size,
        mesh_mid,
        mesh.size(),
    );
    Some([wp[0], wp[1], world_box.middle[2] - 0.5 * world_box.size[2]])
}
