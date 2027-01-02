//! The geometry of `rendom-geometry` behind the border of a frame.

use super::cloth::{self, AnimationClock, Histories, History, Sample, hang};
use super::cloth::sheet::Sheet as ClothSheet;
use super::cloth::sheet::free;
use crate::cache::{Cache, CachedMesh, canonical_key, file_stamp};
use crate::error::of_card;
use crate::parts::{self, Film, Moment, Pieces, World};
use crate::names::names;
use crate::shaders::Shaders;
use rendom_core::math::Vec3;
use rendom_core::attribute::Kind;
use rendom_core::{Digest, Error, Failure, Name, PieceRest, Tick};
use rendom_geometry::{
    Compile, Copies, Counts, Field, FoliageWindFrame, FoliageWindSource, FoliageWindState, Form,
    FormKind, HIT_BYTES, Layer, Letters, Model, Now, Numbers, Pieces as Stones, Plane, Seen,
    Shapes, World as There, stone_of,
};
use rendom_gpu::{Buffer, Kernel};
use rendom_graph::{BufferId, Finished, Graph as Passes};
use rendom_letters::DistanceLayer;
use rendom_look::{MeshSkins, Numbers as Track, asks_for_skins};
use rendom_mesh::{
    Bytes, HandLinkChain, HandLinkParams, IkConstraint, Mesh, ResolvedIk, RetargetMap,
    RetargetSession, RigTransform, solve_two_rig_hand_link_locals,
    world_to_mesh_point,
};
use rayon::prelude::*;
use std::cell::RefCell;
use rendom_motion::Motion;
use rendom_output::read_exr_from_reader;
use rendom_scene::{
    Build, FrameState, IkKind as SceneIkKind, IkSpace, IkTarget, LayerFile, Object, RetargetSpec, Scene, WorldBox,
};
use rendom_shader::ShaderSource;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

/// Room around the boxes of the field's objects, in metres: a surface may lie exactly on them.
const ROOM: f32 = 0.01;

/// One resolved IK constraint attached to a [`SkinnedActor`].
struct ActorIk {
    name: String,
    space: IkSpace,
    base: ResolvedIk,
}

/// One resolved two-rig contact link (such as holding hands) coupling two [`SkinnedActor`]s.
struct ActorLink {
    actor_a: usize,
    chain_a: HandLinkChain,
    actor_b: usize,
    chain_b: HandLinkChain,
    from_tick: Option<i64>,
    to_tick: Option<i64>,
    fade_sec: f32,
    bias: f32,
    pull: f32,
    weight: f32,
}

fn link_weight_at(link: &ActorLink, tick: Tick) -> f32 {
    if link.weight <= 0.0 || !link.weight.is_finite() {
        return 0.0;
    }
    let smooth = |x: f32| {
        let t = x.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let fade_ticks = (link.fade_sec.max(0.0) * 48_000.0) as f64;
    let t = tick.0 as f64;
    let in_w = match link.from_tick {
        Some(from) => {
            let f = from as f64;
            if t < f {
                return 0.0;
            }
            if fade_ticks > 1.0 {
                smooth(((t - f) / fade_ticks) as f32)
            } else {
                1.0
            }
        }
        None => 1.0,
    };
    let out_w = match link.to_tick {
        Some(to) => {
            let e = to as f64;
            if t > e {
                return 0.0;
            }
            if fade_ticks > 1.0 {
                smooth(((e - t) / fade_ticks) as f32)
            } else {
                1.0
            }
        }
        None => 1.0,
    };
    link.weight * in_w.min(out_w)
}

/// One skinned mesh object in the scene, driven per sample by its glTF clip (or live retarget session),
/// optional `<name>.{pace,phase,time,clip}` tracks, and optional `build.ik` constraints with
/// `<name>.ik.<ik_name>.{x,y,z,weight,pole.x,pole.y,pole.z}` spline tracks.
struct SkinnedActor {
    name: String,
    group_index: Option<usize>,
    /// Shared owning mesh handle (avoids cloning large rest vertex/normal/weight buffers per redraw).
    mesh: Arc<Mesh>,
    /// Pre-validated IK constraints in topological/definition order.
    ik: Vec<ActorIk>,
    /// Extra baked clip layers (e.g. hand/finger holds) applied over the running clip and IK.
    layers: Vec<(String, rendom_mesh::Clip)>,
    /// Optional compiled live retargeting session (produces target bone matrices directly on CPU).
    retarget: Option<RetargetSession>,
    /// Fallback world transform when CPU object space is unavailable.
    rest_box: WorldBox,
    cloth: bool,
    hang: Option<hang::Binding>,
    sheet: Option<Arc<ClothSheet>>,
    free: Option<Arc<free::Free>>,
    cloth_history: RefCell<Option<(Name, Arc<History>)>>,
    retarget_assets: Option<Digest>,
}


fn actor_ik(actor: &SkinnedActor, state: &FrameState, world_box: WorldBox) -> Vec<ResolvedIk> {
    let val_key = |key: &str| state.values.iter().find(|(k, _)| k.as_str() == key).map(|(_, v)| *v);
    let mesh_middle = actor.mesh.middle();
    let mesh_size = actor.mesh.size();
    let mut resolved = Vec::with_capacity(actor.ik.len());
    let performed = state.object(&actor.name).map_or(&[][..], |object| object.pose.goals.as_slice());
    let mut ordered: Vec<_> = actor.ik.iter().collect();
    if !performed.is_empty() {
        ordered.sort_by_key(|entry| {
            if entry.base.kind == rendom_mesh::IkKind::LookAt { 2 }
            else if Name::new(&entry.name).is_ok_and(|name| rendom_scene::is_foot(&name)) { 0 }
            else { 1 }
        });
    }
    for entry in ordered {
        let prefix = format!("{}.ik.{}", actor.name, entry.name);
        let mut target = [
            val_key(&format!("{prefix}.x")).unwrap_or(entry.base.target[0]),
            val_key(&format!("{prefix}.y")).unwrap_or(entry.base.target[1]),
            val_key(&format!("{prefix}.z")).unwrap_or(entry.base.target[2]),
        ];
        let weight = val_key(&format!("{prefix}.weight")).unwrap_or(entry.base.weight);
        let px = val_key(&format!("{prefix}.pole.x"));
        let py = val_key(&format!("{prefix}.pole.y"));
        let pz = val_key(&format!("{prefix}.pole.z"));
        let mut pole = if px.is_some() || py.is_some() || pz.is_some() {
            let base_p = entry.base.pole.unwrap_or([0.0; 3]);
            Some([
                px.unwrap_or(base_p[0]),
                py.unwrap_or(base_p[1]),
                pz.unwrap_or(base_p[2]),
            ])
        } else {
            entry.base.pole
        };
        let goal = performed.iter().find(|goal| goal.limb.as_str() == entry.name);
        let (weight, world) = if let Some(goal) = goal {
            target = goal.target;
            pole = goal.pole;
            (goal.weight, true)
        } else {
            (weight, entry.space == IkSpace::World)
        };
        if world {
            target = world_to_mesh_point(
                target,
                world_box.middle,
                world_box.turn,
                world_box.size,
                mesh_middle,
                mesh_size,
            );
            pole = pole.map(|p| {
                world_to_mesh_point(
                    p,
                    world_box.middle,
                    world_box.turn,
                    world_box.size,
                    mesh_middle,
                    mesh_size,
                )
            });
        }
        resolved.push(ResolvedIk {
            target,
            pole,
            weight,
            ..entry.base.clone()
        });
    }
    resolved
}

fn performed_clip(state: &FrameState, name: &str) -> Option<rendom_scene::ClipShare> {
    state.object(name)?.pose.base?.clips.into_iter().find(|share| share.weight == 1.0)
}

fn clip_clock(actor: &SkinnedActor, state: &FrameState) -> (Option<usize>, f32, f32) {
    let clips = &actor.mesh.skeleton.as_ref().expect("skinned body").clips;
    if clips.is_empty() {
        return (None, 0.0, 0.0);
    }
    if let Some(share) = performed_clip(state, &actor.name) {
        let clip = share.clip as usize;
        return (Some(clip), share.time, clips[clip].duration);
    }
    let val = |word| {
        let key = format!("{}.{word}", actor.name);
        state.values.iter().find(|(k, _)| k.as_str() == key).map(|(_, v)| *v)
    };
    let clip = val("clip").map_or(0, |v| v.max(0.0).round() as usize).min(clips.len() - 1);
    let dur = clips[clip].duration;
    let anim_t = val("time").unwrap_or_else(|| {
        let t_sec = state.tick.0 as f32 / 48_000.0;
        let pace = val("pace").unwrap_or(1.0);
        let phase = val("phase").unwrap_or(0.0);
        t_sec * pace + phase * dur
    });
    (Some(clip), anim_t, dur)
}

fn actor_sample(actor: &SkinnedActor, state: &FrameState, world_box: WorldBox) -> Sample {
    let t_sec = state.tick.0 as f32 / 48_000.0;
    let val_key = |key: &str| state.values.iter().find(|(k, _)| k.as_str() == key).map(|(_, v)| *v);
    let val = |actor: &SkinnedActor, suffix: &str| val_key(&format!("{}.{suffix}", actor.name));
    let skeleton = actor
        .mesh
        .skeleton
        .as_ref()
        .expect("SkinnedActor always carries a skeleton");
    let looping = actor.hang.is_none();
    let (bones, clock) = if let Some(rt) = &actor.retarget {
        let dur = rt.duration();
        let anim_t = match val(actor, "time") {
            Some(explicit) => explicit,
            None => {
                let pace = val(actor, "pace").unwrap_or(1.0);
                let phase = val(actor, "phase").unwrap_or(0.0);
                t_sec * pace + phase * dur
            }
        };
        let resolved = actor_ik(actor, state, world_box);
        let clock = AnimationClock { clip: None, time: anim_t, duration: if looping { dur } else { 0.0 } };
        (rt.bones_at_with_ik(anim_t, looping, &resolved), clock)
    } else {
        let (clip_opt, anim_t, duration) = clip_clock(actor, state);
        let bones = if actor.ik.is_empty() && actor.layers.is_empty() {
            match clip_opt {
                Some(clip) => skeleton.bones_at(clip, anim_t, looping),
                None => skeleton.rest_bones(),
            }
        } else if actor.layers.is_empty() {
            let resolved = actor_ik(actor, state, world_box);
            skeleton.pose_with_ik_looping(clip_opt, anim_t, looping, &resolved)
        } else {
            let resolved = actor_ik(actor, state, world_box);
            let layer_refs: Vec<(&rendom_mesh::Clip, f32, f32)> = actor
                .layers
                .iter()
                .map(|(lname, lclip)| {
                    let w = val_key(&format!("{}.layer.{lname}.weight", actor.name)).unwrap_or(1.0);
                    (lclip, t_sec, w)
                })
                .collect();
            let (_, worlds) = skeleton.eval_locals_and_worlds_with_ik_and_layers(
                clip_opt,
                anim_t,
                looping,
                &resolved,
                &layer_refs,
            );
            skeleton.worlds_to_skin_bones(&worlds)
        };
        (bones, AnimationClock { clip: clip_opt, time: anim_t, duration: if looping { duration } else { 0.0 } })
    };
    Sample { bones, clock, space: world_box }
}

/// Evaluates per-node locals and worlds for a clip-based [`SkinnedActor`] so two-rig links can
/// couple its arm/shoulder hierarchy in world space before generating skinning matrices.
fn actor_locals_and_worlds(
    actor: &SkinnedActor,
    state: &FrameState,
    world_box: WorldBox,
) -> (Vec<[[f64; 4]; 4]>, Vec<[[f64; 4]; 4]>, AnimationClock) {
    let t_sec = state.tick.0 as f32 / 48_000.0;
    let val_key = |key: &str| state.values.iter().find(|(k, _)| k.as_str() == key).map(|(_, v)| *v);
    let skeleton = actor
        .mesh
        .skeleton
        .as_ref()
        .expect("SkinnedActor always carries a skeleton");
    let looping = actor.hang.is_none();
    let (clip_opt, anim_t, duration) = clip_clock(actor, state);
    let resolved = actor_ik(actor, state, world_box);
    let layer_refs: Vec<(&rendom_mesh::Clip, f32, f32)> = actor
        .layers
        .iter()
        .map(|(lname, lclip)| {
            let w = val_key(&format!("{}.layer.{lname}.weight", actor.name)).unwrap_or(1.0);
            (lclip, t_sec, w)
        })
        .collect();
    let (locals, worlds) = skeleton.eval_locals_and_worlds_with_ik_and_layers(
        clip_opt,
        anim_t,
        looping,
        &resolved,
        &layer_refs,
    );
    let clock = AnimationClock {
        clip: clip_opt,
        time: anim_t,
        duration: if looping { duration } else { 0.0 },
    };
    (locals, worlds, clock)
}

fn solve_links(actors: &[SkinnedActor], links: &[ActorLink], state: &FrameState) -> Vec<Option<Sample>> {
    // Pre-solve any active two-rig links (such as holding hands) in world space.
    let mut linked_samples: Vec<Option<Sample>> = vec![None; actors.len()];
    if !links.is_empty() {
        let active_links: Vec<(&ActorLink, f32)> = links
            .iter()
            .filter_map(|link| {
                let w = link_weight_at(link, state.tick);
                (w > 0.0).then_some((link, w))
            })
            .collect();
        if !active_links.is_empty() {
            let mut states: Vec<Option<(Vec<[[f64; 4]; 4]>, Vec<[[f64; 4]; 4]>, AnimationClock, WorldBox)>> =
                vec![None; actors.len()];
            for &(link, _) in &active_links {
                for idx in [link.actor_a, link.actor_b] {
                    if states[idx].is_none()
                        && actors[idx].free.is_none()
                        && actors[idx].retarget.is_none()
                    {
                        let actor = &actors[idx];
                        let space = state
                            .object(&actor.name)
                            .and_then(|o| o.space().ok())
                            .unwrap_or(actor.rest_box);
                        let (locals, worlds, clock) = actor_locals_and_worlds(actor, state, space);
                        states[idx] = Some((locals, worlds, clock, space));
                    }
                }
            }
            for (link, weight) in active_links {
                if link.actor_a == link.actor_b {
                    continue;
                }
                let (lo, hi, a_is_lo) = if link.actor_a < link.actor_b {
                    (link.actor_a, link.actor_b, true)
                } else {
                    (link.actor_b, link.actor_a, false)
                };
                let (left, right) = states.split_at_mut(hi);
                let (Some(st_lo), Some(st_hi)) = (&mut left[lo], &mut right[0]) else {
                    continue;
                };
                let (st_a, st_b) = if a_is_lo { (st_lo, st_hi) } else { (st_hi, st_lo) };
                let actor_a = &actors[link.actor_a];
                let actor_b = &actors[link.actor_b];
                let skel_a = actor_a.mesh.skeleton.as_ref().expect("skinned actor has skeleton");
                let skel_b = actor_b.mesh.skeleton.as_ref().expect("skinned actor has skeleton");
                let xf_a = RigTransform {
                    actor_middle: st_a.3.middle,
                    actor_turn: st_a.3.turn,
                    actor_size: st_a.3.size,
                    mesh_middle: actor_a.mesh.middle(),
                    mesh_size: actor_a.mesh.size(),
                };
                let xf_b = RigTransform {
                    actor_middle: st_b.3.middle,
                    actor_turn: st_b.3.turn,
                    actor_size: st_b.3.size,
                    mesh_middle: actor_b.mesh.middle(),
                    mesh_size: actor_b.mesh.size(),
                };
                solve_two_rig_hand_link_locals(
                    skel_a,
                    &mut st_a.0,
                    &mut st_a.1,
                    &xf_a,
                    link.chain_a,
                    skel_b,
                    &mut st_b.0,
                    &mut st_b.1,
                    &xf_b,
                    link.chain_b,
                    HandLinkParams {
                        bias: link.bias,
                        pull: link.pull,
                        weight,
                    },
                );
            }
            for (idx, st) in states.into_iter().enumerate() {
                if let Some((_, worlds, clock, space)) = st {
                    let skel = actors[idx]
                        .mesh
                        .skeleton
                        .as_ref()
                        .expect("skinned actor has skeleton");
                    let bones = skel.worlds_to_skin_bones(&worlds);
                    linked_samples[idx] = Some(Sample { bones, clock, space });
                }
            }
        }
    }
    linked_samples
}

/// Loads a retarget source `.glb`/`.gltf` reusing `cache.meshes` so clip changes in `rendom serve`
/// never re-read the source rig from disk or rebuild GPU BLASes/shaders.
fn load_retarget_source(
    shaders: &Shaders,
    file: &str,
    cache: Option<&mut Cache>,
    cached_hits: &mut usize,
    loaded_count: &mut usize,
) -> Result<(Arc<Mesh>, Digest), Error> {
    let disk_path = shaders.film_path(file);
    let stamp = file_stamp(&disk_path);
    let key = canonical_key(&disk_path);
    if let (Some(c), Some(now_stamp)) = (cache.as_deref(), stamp)
        && let Some(entry) = c.meshes.get(&key)
        && entry.stamp == now_stamp
    {
        *cached_hits += 1;
        return Ok((entry.mesh.clone(), entry.digest));
    }
    let mut bytes = Bytes::read(&disk_path)?;
    bytes.name = file.to_owned();
    let digest = rendom_mesh::digest(&bytes);
    let mesh = Arc::new(Mesh::of(&bytes)?);
    if let (Some(c), Some(now_stamp)) = (cache, stamp) {
        c.insert_mesh(
            key,
            CachedMesh {
                stamp: now_stamp,
                digest,
                mesh: mesh.clone(),
                clay_mesh: None,
            },
        );
    }
    *loaded_count += 1;
    Ok((mesh, digest))
}

fn build_actor_retarget(
    shaders: &Shaders,
    object_name: &str,
    target_skel: &rendom_mesh::Skeleton,
    target_triangles: &[[u32; 3]],
    spec: &RetargetSpec,
    cache: Option<&mut Cache>,
    cached_hits: &mut usize,
    loaded_count: &mut usize,
) -> Result<(RetargetSession, Digest, Digest), Error> {
    let (src_mesh, source_digest) = load_retarget_source(shaders, &spec.from, cache, cached_hits, loaded_count)?;
    let Some(src_skel) = src_mesh.skeleton.as_ref() else {
        return Err(Error::new(
            Failure::Refused,
            "retarget.no_skeleton",
            format!(
                "retarget source \"{}\" for \"{object_name}\" has no skeleton",
                spec.from
            ),
            "point retarget.from to a rigged .glb/.gltf with a skin and clips",
        ));
    };
    let (map, map_digest) = match &spec.map {
        Some(map_file) => {
            let map_path = shaders.film_file(map_file)?;
            let text = std::fs::read_to_string(&map_path).map_err(|e| {
                Error::new(
                    Failure::NotFound,
                    "retarget.invalid",
                    format!("cannot read retarget map \"{map_file}\" for \"{object_name}\": {e}"),
                    "generate the map with `rendom retarget map SRC.glb TGT.glb --out map.json`",
                )
            })?;
            (RetargetMap::from_json(&text)?, Digest::of(text.as_bytes()))
        }
        None => (RetargetMap::build(src_skel, target_skel, None)?, Digest::of(b"auto")),
    };
    let clip_idx = src_skel.clip_index(&spec.clip).ok_or_else(|| {
        let available: Vec<&str> = src_skel.clips.iter().map(|c| c.name.as_str()).collect();
        Error::new(
            Failure::NotFound,
            "retarget.unknown_clip",
            format!(
                "retarget source \"{}\" for \"{object_name}\" has no clip \"{}\"; available: {}",
                spec.from,
                spec.clip,
                if available.is_empty() {
                    "(none)".to_owned()
                } else {
                    available.join(", ")
                }
            ),
            "choose one of the source clips listed above",
        )
    })?;
    let session = RetargetSession::with_target_triangles(
        src_skel.clone(), target_skel.clone(), &map, clip_idx, target_triangles,
    )?;
    Ok((
        session,
        Digest::of_parts([("source", source_digest.0.as_slice()), ("map", &map_digest.0)]),
        source_digest,
    ))
}

fn scene_ik_to_mesh(target: &IkTarget) -> IkConstraint {
    let mut c = match target.kind {
        SceneIkKind::TwoBone => IkConstraint::two_bone(&target.bone, target.target),
        SceneIkKind::Fabrik => IkConstraint::fabrik(&target.bone, target.target),
        SceneIkKind::LookAt => IkConstraint::look_at(&target.bone, target.target),
    };
    c.root = target.root.clone();
    c.pole = target.pole;
    c.weight = target.weight;
    if let Some(max_angle) = target.max_angle {
        c.max_angle_deg = max_angle;
    }
    if let Some(aim_axis) = target.aim_axis {
        c.aim_axis = aim_axis;
    }
    c
}

/// Default values and channel names in the row order used by the card's forms.
#[derive(Default)]
struct FormTracks {
    defaults: Vec<f32>,
    bindings: Vec<(usize, Name)>,
}

impl FormTracks {
    fn add(&mut self, object: &Object, shape: &rendom_kit::Shape, values: &[f32]) {
        for (offset, knob) in shape.values.iter().enumerate() {
            if let Ok(name) = Name::new(&format!("{}.{}", object.name, knob.name)) {
                self.bindings.push((self.defaults.len() + offset, name));
            }
        }
        self.defaults.extend_from_slice(values);
    }

    fn keep_for(self, film: Film<'_>) -> Option<Self> {
        let has_shape_channel = self.bindings.iter()
            .any(|(_, name)| film.has_track_matching(|track| track == name));
        has_shape_channel.then_some(self)
    }

    fn sample(&self, state: &FrameState) -> Vec<f32> {
        let mut values = self.defaults.clone();
        for (index, name) in &self.bindings {
            if let Some(value) = state.values.get(name) {
                values[*index] = *value;
            }
        }
        values
    }
}

/// Hits and shadows of a film.
pub struct Geometry {
    own: rendom_geometry::Geometry,
    groups: Vec<parts::Group>,
    /// Skinned mesh actors in the exact order of `rendom_geometry`'s skinning actors.
    skinned: Vec<SkinnedActor>,
    /// Pre-validated two-rig contact links (holding hands) resolved to indices in `skinned`.
    links: Vec<ActorLink>,
    /// Resolved scene wind field for GPU foliage deformation when any standalone mesh carries a wind map.
    foliage_wind: Option<rendom_motion::wind::Field>,
    /// Groups with deforming meshes or performed poses stay out of the landed structure.
    deformed_groups: Vec<bool>,
    form_tracks: Option<FormTracks>,
    /// Loaded meshes by digest (shared Arcs for zero-copy reuse by `FastFoliage`).
    loaded_meshes: BTreeMap<Digest, Arc<Mesh>>,
    /// Retarget source `.glb` digests retained in `Cache::meshes` alongside `loaded_meshes`.
    retarget_source_digests: BTreeSet<Digest>,
    cloth_history: Histories,
    cloth_meshes: BTreeMap<Digest, Arc<Mesh>>,
    hanging_lights: BTreeMap<Name, Vec3>,
    lines: Vec<super::rope::Actor>,
    sheet_floor: f32,
    /// The values behind the names of the film's field, if it has one.
    numbers: Option<Track>,
    /// The frame whose passes are being written.
    now: Option<Now>,
    /// The colours of the meshes, if a look asks for them, and which hits have told their triangles.
    colours: MeshSkins,
    skins: RefCell<Vec<(BufferId, BufferId)>>,
    /// Resident cache counters from opening this geometry.
    cache_stats: GeometryLoadStats,
}

/// Cache counters recorded while opening [`Geometry`].
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct GeometryLoadStats {
    pub meshes_cached: usize,
    pub meshes_loaded: usize,
    pub blas_cached: usize,
    pub blas_built: usize,
    pub meshes_bundle_hit: bool,
    pub skins_cached: bool,
}

/// Lets the geometry compile with the compiler of the film, which remembers every file. Its
/// errors say more than those of the card, so they are kept.
struct With<'a> {
    shaders: &'a mut Shaders,
    error: Option<Error>,
}

impl Compile for With<'_> {
    fn kernel(&mut self, source: &ShaderSource) -> rendom_gpu::Result<Kernel> {
        self.shaders.kernel(source).map_err(|error| {
            let same = rendom_gpu::Error::new("render.shader", &error.message, &error.next);
            self.error = Some(error);
            same
        })
    }

    fn ahead(&mut self, sources: &[&ShaderSource]) {
        self.shaders.ahead(sources);
    }
}

/// The word of the scene for the geometry.
fn seen(word: rendom_scene::Seen) -> Seen {
    match word {
        rendom_scene::Seen::Both => Seen::Both,
        rendom_scene::Seen::Direct => Seen::Direct,
        rendom_scene::Seen::Mirror => Seen::Mirror,
    }
}

/// The layer of an object made of words, if it is the one the scene names and its words fit the size.
fn read_layer(shaders: &Shaders, object: &Object, layer: &LayerFile) -> Result<DistanceLayer, Error> {
    let path = shaders.film_file(&layer.file)?;
    let read = DistanceLayer::load(&path, Some(layer.digest))?;
    read.check_size(object.name.as_str(), object.size)?;
    Ok(read)
}

thread_local! {
    static MOMENT_TICK_INTERVALS: RefCell<Option<Vec<(Tick, Tick)>>> = const { RefCell::new(None) };
    static SIMULATION_REFERENCE: RefCell<Option<Arc<Scene>>> = const { RefCell::new(None) };
}

/// Runs `f` while restricting multi-frame baked mesh loading on the current thread to the moments
/// needed for `intervals` (each `(open, close)` inclusive tick interval).
///
/// Outside this scope, multi-frame meshes load all moments (e.g. for interactive scrubbing).
pub fn with_moment_ticks<R>(intervals: &[(Tick, Tick)], f: impl FnOnce() -> R) -> R {
    struct Guard(Option<Vec<(Tick, Tick)>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            MOMENT_TICK_INTERVALS.with(|cell| {
                *cell.borrow_mut() = self.0.take();
            });
        }
    }
    let previous = MOMENT_TICK_INTERVALS.with(|cell| cell.borrow_mut().replace(intervals.to_vec()));
    let _guard = Guard(previous);
    f()
}

/// During an interactive pose preview, use the unedited shot's simulation histories.
/// Discard this scope before drawing a committed edit so its new histories are solved normally.
pub fn with_simulation_reference<R>(reference: Option<Arc<Scene>>, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<Arc<Scene>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            SIMULATION_REFERENCE.with(|cell| {
                cell.replace(self.0.take());
            });
        }
    }
    let previous = SIMULATION_REFERENCE.with(|cell| cell.replace(reference));
    let _guard = Guard(previous);
    f()
}

/// Expands inclusive `(lo, hi)` tick intervals against `file_ticks` into the exact tick list that
/// covers every moment active at `lo` or beginning inside `(lo, hi]`.
fn expand_moment_intervals(intervals: &[(Tick, Tick)], file_ticks: &[Tick]) -> Vec<Tick> {
    let mut ticks = Vec::with_capacity(intervals.len());
    for &(a, b) in intervals {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        ticks.push(lo);
        for &m in file_ticks {
            if m > lo && m <= hi {
                ticks.push(m);
            }
        }
    }
    ticks
}

/// Each different mesh of the film once, by its digest, reusing unchanged `.glb` files from `cache`
/// and decoding only the moments requested via [`with_moment_ticks`] on cache misses.
fn read_meshes(
    shaders: &Shaders,
    scene: &Scene,
    mut cache: Option<&mut Cache>,
) -> Result<(BTreeMap<Digest, Arc<Mesh>>, usize, usize), Error> {
    let requested_intervals = MOMENT_TICK_INTERVALS.with(|cell| cell.borrow().clone());
    let mut all: BTreeMap<Digest, Arc<Mesh>> = BTreeMap::new();
    let mut ticks_by_digest: BTreeMap<Digest, Vec<Tick>> = BTreeMap::new();
    let mut cached_hits = 0usize;
    let mut loaded_count = 0usize;
    let mut seen: BTreeSet<Digest> = BTreeSet::new();
    let mut all_checks: Vec<(Digest, String, Vec<Tick>, String)> = Vec::new();
    let mut to_load: Vec<(
        Digest,
        std::path::PathBuf,
        std::path::PathBuf,
        Option<crate::cache::FileStamp>,
        String,
        Vec<Tick>,
        String,
    )> = Vec::new();

    let needed_models: BTreeSet<&Name> = scene
        .objects
        .iter()
        .filter(|o| !o.hidden)
        .filter_map(|o| match &o.build {
            Build::Copies { of, .. } => Some(of.iter()),
            _ => None,
        })
        .flatten()
        .collect();
    let mut kept_hidden: BTreeSet<&str> = BTreeSet::new();
    if let Some(fg) = &scene.film.fog_ground {
        kept_hidden.extend(fg.names().iter().map(String::as_str));
    }
    for o in scene.objects.iter().filter(|o| !o.hidden) {
        kept_hidden.extend(cloth::touched(o).into_iter().map(Name::as_str));
    }
    let visible_objects = scene
        .objects
        .iter()
        .filter(|o| !o.hidden || kept_hidden.contains(o.name.as_str()));
    let used_model_objects = scene
        .models
        .iter()
        .filter(|(name, _)| needed_models.contains(name))
        .flat_map(|(_, objs)| objs.iter());

    for object in visible_objects.chain(used_model_objects) {
        let Build::Mesh { file, digest, ticks, .. } = &object.build else {
            continue;
        };
        all_checks.push((*digest, file.clone(), ticks.clone(), object.name.to_string()));
        if !seen.insert(*digest) {
            continue;
        }
        let disk_path = shaders.film_path(file);
        let stamp = file_stamp(&disk_path);
        let key = canonical_key(&disk_path);
        if let (Some(c), Some(now_stamp)) = (cache.as_deref(), stamp)
            && let Some(entry) = c.meshes.get(&key)
            && entry.stamp == now_stamp
        {
            if entry.digest != *digest {
                return Err(Error::new(
                    Failure::Refused,
                    "mesh.digest",
                    format!(
                        "the mesh \"{file}\" of \"{}\" has the digest {}, the scene names {digest}",
                        object.name, entry.digest
                    ),
                    format!("if the new file is right, take it: rendom scene set {}.build.digest {}", object.name, entry.digest),
                ));
            }
            let actual_ticks = entry.mesh.ticks();
            if actual_ticks != *ticks {
                return Err(Error::new(
                    Failure::Refused,
                    "mesh.ticks",
                    format!("\"{file}\" changes its form at other ticks than \"{}\" says", object.name),
                    "add it anew with rendom scene mesh add, or write the ticks that rendom scene mesh show prints",
                ));
            }
            all.insert(*digest, entry.mesh.clone());
            ticks_by_digest.insert(*digest, actual_ticks);
            cached_hits += 1;
            continue;
        }
        to_load.push((*digest, disk_path, key, stamp, file.clone(), ticks.clone(), object.name.to_string()));
    }

    let load_one = |(digest, path, key, stamp, file, expected_ticks, obj_name): (
        Digest,
        std::path::PathBuf,
        std::path::PathBuf,
        Option<crate::cache::FileStamp>,
        String,
        Vec<Tick>,
        String,
    )|
     -> Result<(Digest, std::path::PathBuf, Option<crate::cache::FileStamp>, Arc<Mesh>, Vec<Tick>, bool), Error> {
        let mut bytes = Bytes::read(&path)?;
        bytes.name = file.clone();
        let found = rendom_mesh::digest(&bytes);
        if found != digest {
            return Err(Error::new(
                Failure::Refused,
                "mesh.digest",
                format!("the mesh \"{file}\" of \"{obj_name}\" has the digest {found}, the scene names {digest}"),
                format!("if the new file is right, take it: rendom scene set {obj_name}.build.digest {found}"),
            ));
        }
        let needed = requested_intervals
            .as_ref()
            .filter(|_| !expected_ticks.is_empty())
            .map(|intervals| expand_moment_intervals(intervals, &expected_ticks));
        let full_moments = needed.is_none();
        let mesh = Arc::new(Mesh::read_moments(&bytes, needed.as_deref())?);
        let actual_ticks = if needed.is_some() {
            Mesh::file_ticks(&bytes)?
        } else {
            mesh.ticks()
        };
        if actual_ticks != expected_ticks {
            return Err(Error::new(
                Failure::Refused,
                "mesh.ticks",
                format!("\"{file}\" changes its form at other ticks than \"{obj_name}\" says"),
                "add it anew with rendom scene mesh add, or write the ticks that rendom scene mesh show prints",
            ));
        }
        Ok((digest, key, stamp, mesh, actual_ticks, full_moments))
    };

    let loaded: Vec<_> = if to_load.len() > 1 {
        to_load.into_par_iter().map(load_one).collect()
    } else {
        to_load.into_iter().map(load_one).collect()
    };

    for item in loaded {
        let (digest, key, stamp, mesh, actual_ticks, full_moments) = item?;
        if full_moments && let (Some(c), Some(now_stamp)) = (cache.as_deref_mut(), stamp) {
            c.insert_mesh(
                key,
                CachedMesh {
                    stamp: now_stamp,
                    digest,
                    mesh: mesh.clone(),
                    clay_mesh: None,
                },
            );
        }
        all.insert(digest, mesh);
        ticks_by_digest.insert(digest, actual_ticks);
        loaded_count += 1;
    }

    for (digest, file, expected_ticks, obj_name) in all_checks {
        if ticks_by_digest.get(&digest).is_some_and(|actual| *actual != expected_ticks) {
            return Err(Error::new(
                Failure::Refused,
                "mesh.ticks",
                format!("\"{file}\" changes its form at other ticks than \"{obj_name}\" says"),
                "add it anew with rendom scene mesh add, or write the ticks that rendom scene mesh show prints",
            ));
        }
    }
    Ok((all, cached_hits, loaded_count))
}

/// Applies flat material/picture corner colours to one cloned mesh for clay/raw drawing.
fn colour_one_mesh(mesh: &mut Mesh) {
    let light = |byte: u8| rendom_image::srgb_to_linear(f32::from(byte) / 255.0);
    let means = mesh.pictures.iter().map(|picture| {
        // a few thousand dots say enough
        let step = 4 * (picture.pixels.len() / 16_384).max(1);
        let dots = picture.pixels.chunks_exact(4).step_by(step / 4).filter(|dot| dot[3] > 127);
        let sum = dots.fold([0.0; 4], |sum, dot| [sum[0] + light(dot[0]), sum[1] + light(dot[1]), sum[2] + light(dot[2]), sum[3] + 1.0]);
        [0, 1, 2].map(|i| sum[i] / f32::max(sum[3], 1.0))
    });
    let means: Vec<Vec3> = means.collect();
    let flat = mesh.materials.iter().map(|own| {
        let mean = own.colour_picture.map_or([1.0; 3], |paint| means[paint.picture as usize]);
        [0, 1, 2].map(|i| own.colour[i] * mean[i])
    });
    let flat: Vec<Vec3> = flat.collect();
    let mut done = vec![false; mesh.corners.len()];
    for part in &mesh.parts {
        for n in mesh.triangles[part.first as usize..(part.first + part.count) as usize].iter().flatten() {
            // a corner belongs to one material
            if !std::mem::replace(&mut done[*n as usize], true) {
                let colour = &mut mesh.corners[*n as usize].colour;
                (0..3).for_each(|i| colour[i] *= flat[part.material as usize][i]);
            }
        }
    }
}

/// Clay has no materials: there the corners take the colours of the file along, a picture as its mean, for every mesh that
/// nobody gives another look. Never mutates shared cached meshes in place.
fn colour_corners(
    scene: &Scene,
    meshes: &mut BTreeMap<Digest, Arc<Mesh>>,
    mut cache: Option<&mut Cache>,
) -> BTreeSet<Digest> {
    let mut coloured = BTreeSet::new();
    for (digest, mesh) in meshes.iter_mut() {
        let mut users = scene.objects.iter().chain(scene.model_objects());
        let own = |object: &Object| {
            let look = scene.looks.get(&object.look);
            look.is_some_and(|look| look.kind.as_str() == rendom_scene::OWN_COLOURS)
        };
        let is_this = |object: &Object| matches!(&object.build, Build::Mesh { digest: own, .. } if own == digest);
        if users.any(|object| is_this(object) && !own(object)) {
            continue;
        }
        coloured.insert(*digest);
        if let Some(c) = cache.as_deref_mut()
            && let Some(entry) = c.meshes.values_mut().find(|e| e.digest == *digest)
        {
            let clay = entry.clay_mesh.get_or_insert_with(|| {
                let mut cloned = (**mesh).clone();
                colour_one_mesh(&mut cloned);
                Arc::new(cloned)
            });
            *mesh = clay.clone();
            continue;
        }
        let mut cloned = (**mesh).clone();
        colour_one_mesh(&mut cloned);
        *mesh = Arc::new(cloned);
    }
    coloured
}

/// The look that the scene gives to each part of a mesh. A part may be named in three ways; the longest name counts.
fn looks_of_parts(object: &Object, mesh: &Mesh, parts: &BTreeMap<String, Name>) -> Result<Vec<Option<Name>>, Error> {
    let names: Vec<[String; 3]> = mesh.parts.iter().map(|part| mesh.names(part)).collect();
    if let Some(wrong) = parts.keys().find(|name| !names.iter().flatten().any(|known| known == *name)) {
        let known = names.iter().flat_map(|[_, node, material]| [node.as_str(), material.as_str()]);
        let known: std::collections::BTreeSet<&str> = known.collect();
        let near = rendom_look::nearest(wrong, known.iter().copied());
        return Err(Error::new(
            Failure::NotFound,
            "mesh.part",
            format!("the mesh of \"{}\" has no part \"{wrong}\"; nearest: {}", object.name, near.join(", ")),
            "see all its parts: rendom scene mesh show FILE",
        ));
    }
    Ok(names.iter().map(|names| names.iter().find_map(|name| parts.get(name)).cloned()).collect())
}

/// A grid of numbers for a named shape, and what of it the shape sees.
struct Sheet {
    count: [u32; 2],
    cells: Vec<[f32; 4]>,
    part: [f32; 4],
    wide: f32,
}

impl Sheet {
    fn numbers(&self) -> Numbers<'_> {
        Numbers {
            count: self.count,
            cells: &self.cells,
            part: self.part,
            wide: self.wide,
        }
    }
}

/// A layer that a named shape reads: words, or the first layer of an `.exr` with up to four channels.
fn read_sheet(path: &Path, layer: &LayerFile) -> Result<Sheet, Error> {
    if layer.file.to_lowercase().ends_with(".rdl") {
        let read = DistanceLayer::load(path, Some(layer.digest))?;
        let ([left, low, right, top], ink) = (read.bounds, read.ink_bounds);
        let share = |at: f32, from: f32, to: f32| (at - from) / (to - from);
        return Ok(Sheet {
            count: [read.width, read.height],
            part: [
                share(ink[0], left, right),
                share(ink[1], low, top),
                share(ink[2], left, right),
                share(ink[3], low, top),
            ],
            wide: ink[2] - ink[0],
            cells: read.texels,
        });
    }
    let wrong = |what: String, next: &str| {
        let message = format!("the layer \"{}\" {what}", layer.file);
        Error::new(Failure::Refused, "shape.layer", message, next)
    };
    let bytes = std::fs::read(path)
        .map_err(|error| wrong(format!("cannot be read: {error}"), "check the path of the file"))?;
    let digest = Digest::of(&bytes);
    if digest != layer.digest {
        return Err(wrong(
            format!("has the digest {digest}, the scene names {}", layer.digest),
            "write the digest of the new file into the scene, or bring back the old file",
        ));
    }
    let form = "write one layer of 16 or 32 bit floats with 1 to 4 channels, all of them finite";
    let frame = read_exr_from_reader(std::io::Cursor::new(bytes), Some(path))
        .map_err(|error| wrong(format!("is no image: {error}"), form))?;
    let first = frame.layers().first().ok_or_else(|| wrong("is empty".into(), form))?;
    let (sort, pixels) = (first.image().descriptor(), first.image().pixels());
    let numbers: Vec<f32> = match (pixels.as_f32(), pixels.as_f16()) {
        (Some(numbers), _) => numbers.to_vec(),
        (_, Some(numbers)) => numbers.iter().map(|number| number.to_f32()).collect(),
        _ => return Err(wrong("holds no floats".into(), form)),
    };
    if !numbers.iter().all(|number| number.is_finite()) {
        return Err(wrong("holds a number that is not finite".into(), form));
    }
    let cells = numbers.chunks(sort.format.channels()).map(|cell| {
        std::array::from_fn(|channel| cell.get(channel).copied().unwrap_or(0.0))
    });
    Ok(Sheet {
        count: [sort.size.width, sort.size.height],
        cells: cells.collect(),
        part: [0.0, 0.0, 1.0, 1.0],
        wide: 1.0,
    })
}

impl Geometry {
    pub(crate) fn has_pool_meshes(&self) -> bool {
        self.own.has_pool_meshes()
    }
    /// Compiles the passes, the film's distance function in three of them.
    pub fn new(shaders: &mut Shaders, world: &World, film: Film) -> Result<Self, Error> {
        Self::make(shaders, world, film, true, false, false, None)
    }

    /// As [`Geometry::new`], reusing unchanged meshes, static BLASes, and mesh skins from `cache`.
    pub fn new_with_cache(
        shaders: &mut Shaders,
        world: &World,
        film: Film,
        cache: Option<&mut Cache>,
    ) -> Result<Self, Error> {
        Self::make(shaders, world, film, true, false, false, cache)
    }

    /// As [`Geometry::new_with_cache`], additionally building/caching Cluster-LOD meshlet
    /// hierarchies for heavy static meshes (`>= 16,384` tris) when `want_meshlets` is `true` (`Way::Fast`),
    /// and skipping compilation of ray-traced `Way::Full` geometry shaders (`trace`/`layers`/`mask`).
    pub fn new_fast_with_cache(
        shaders: &mut Shaders,
        world: &World,
        film: Film,
        want_meshlets: bool,
        cache: Option<&mut Cache>,
    ) -> Result<Self, Error> {
        Self::make(shaders, world, film, true, want_meshlets, true, cache)
    }

    /// The same without the film's distance function and without the relief of stones: all shaders are the engine's own.
    pub fn bare(shaders: &mut Shaders, world: &World, film: Film) -> Result<Self, Error> {
        Self::make(shaders, world, film, false, false, false, None)
    }

    /// As [`Geometry::bare`], reusing unchanged meshes and static BLASes from `cache`.
    pub fn bare_with_cache(
        shaders: &mut Shaders,
        world: &World,
        film: Film,
        cache: Option<&mut Cache>,
    ) -> Result<Self, Error> {
        Self::make(shaders, world, film, false, false, false, cache)
    }

    /// Resident cache counters from opening this geometry.
    pub(crate) fn load_stats(&self) -> GeometryLoadStats {
        self.cache_stats
    }

    fn make(
        shaders: &mut Shaders,
        world: &World,
        film: Film,
        whole: bool,
        want_meshlets: bool,
        fast_only: bool,
        mut cache: Option<&mut Cache>,
    ) -> Result<Self, Error> {
        let stone_of = |kind: &str, values: &_| if whole { stone_of(kind, values) } else { Ok(None) };
        let scene = film.scene;
        let mut object_slots = BTreeMap::new();
        for (index, object) in scene.objects.iter().enumerate() {
            object_slots.entry(object.id()).or_insert(index);
        }
        let object_at = |id| object_slots.get(&id).map(|&index| &scene.objects[index]);
        let object = |group: &parts::Group| object_at(group.object);
        let rows = |group: &parts::Group| {
            let first = group.first as usize;
            &world.at_hand[first..first + group.table.rows()]
        };
        let rest: Vec<&[PieceRest]> = world.groups.iter().map(rows).collect();
        let layers = scene.objects.iter().filter_map(|object| {
            let Build::Letters { layer, .. } = &object.build else {
                return None;
            };
            Some(read_layer(shaders, object, layer).map(|read| (object.id(), read)))
        });
        let layers = layers.collect::<Result<BTreeMap<_, _>, Error>>()?;
        let words = |object: &Object| {
            let Build::Letters { bevel, .. } = object.build else {
                return None;
            };
            let layer = &layers[&object.id()];
            Some(Letters {
                layer: Layer {
                    size: [layer.width, layer.height],
                    bounds: layer.bounds,
                    ink: layer.ink_bounds,
                    grid: &layer.texels,
                },
                bevel,
            })
        };
        let (mut meshes, mut meshes_cached, mut meshes_loaded) = read_meshes(shaders, scene, cache.as_deref_mut())?;
        check_model_skeletons(scene, &meshes)?;
        let lines = scene.objects.iter().filter(|object| !object.hidden && matches!(object.build, Build::Copies { hang: Some(_), .. })).map(|object| {
            let mut matching = world.groups.iter().filter(|group| group.hanging == Some(object.id()));
            let first = matching.next().expect("a line has links").first;
            super::rope::Actor::new(shaders, scene, object, first, &meshes)
        }).collect::<Result<_, Error>>()?;
        let clay_coloured = if !whole {
            colour_corners(scene, &mut meshes, cache.as_deref_mut())
        } else {
            BTreeSet::new()
        };
        let mut cloth_sheets = BTreeMap::new();
        let mut free_sheets = BTreeMap::new();
        for object in scene.objects.iter().filter(|o| !o.hidden) {
            let Some(spec) = free::setup(object).and_then(|setup| setup.free.as_ref()) else { continue };
            let Build::Mesh { digest, .. } = &object.build else { unreachable!() };
            let (sheet, drawing) = free::Free::bind(&meshes[digest], object, spec)?;
            let key = Digest::of(&crate::identity::json(&("refined free sheet", digest, object.size, spec)));
            meshes.insert(key, Arc::new(drawing));
            free_sheets.insert(object.name.clone(), (key, Arc::new(sheet)));
        }
        if scene.wind.is_some() {
            for object in scene.objects.iter().filter(|o| !o.hidden) {
                let Build::Mesh { digest, cloth, cloth_setup: Some(setup), hang, .. } = &object.build else {
                    continue;
                };
                if setup.kind != rendom_scene::cloth::ClothSolver::Sheet || cloth.is_empty() {
                    continue;
                }
                let source = &meshes[digest];
                let prop = hang.as_ref().and_then(|hang| source.skeleton.as_ref()
                    .and_then(|skel| skel.joints.iter().position(|joint| joint.name == hang.joint)));
                let (sheet, drawing) = ClothSheet::bind(source, cloth, setup, prop)?;
                let key = Digest::of(&crate::identity::json(&("sheet", digest, cloth, setup)));
                meshes.insert(key, Arc::new(drawing));
                cloth_sheets.insert(object.name.clone(), (key, Arc::new(sheet)));
            }
        }
        let water = prepare_water(film, &mut meshes)?;
        let mesh = |object: &Object| match &object.build {
            Build::Mesh { digest, .. } => meshes.get(digest).map(Arc::as_ref),
            Build::Water { .. } => water.get(&object.name).map(|pool| meshes[&pool.mesh].as_ref()),
            _ => None,
        };
        let mesh_key = |object: &Object| match &object.build {
            Build::Mesh { digest, .. } => Some(*digest),
            Build::Water { .. } => water.get(&object.name).map(|pool| pool.mesh),
            _ => None,
        };
        let mesh_colour_key = |object: &Object| match &object.build {
            Build::Mesh { digest, .. } => u64::from(clay_coloured.contains(digest)),
            _ => 0,
        };
        // Only the kinds this film uses are compiled, in the order of their names.
        let mut kinds: BTreeMap<_, FormKind> = BTreeMap::new();
        let mut named = Vec::new();
        let mut form_tracks = FormTracks::default();
        for group in &world.groups {
            let own = if let Some(object) = object(group) {
                let own = scene.shape_of(object, &BTreeMap::new())?;
                if let Some((shape, values)) = &own {
                    form_tracks.add(object, shape, values);
                }
                own
            } else {
                None
            };
            if let Some((shape, _)) = &own
                && !kinds.contains_key(&shape.name)
            {
                let file = shape.file.as_ref().map(|file| shaders.film_file(file));
                let kind = FormKind {
                    shape: shape.clone(),
                    file: file.transpose()?,
                };
                kinds.insert(shape.name.clone(), kind);
            }
            named.push(own);
        }
        // Both authored tracks and performed channels can change named shapes.
        let form_tracks = form_tracks.keep_for(film);
        let form = |own: &Option<(rendom_kit::Shape, Vec<f32>)>| -> Option<usize> {
            let (shape, _) = own.as_ref()?;
            kinds.keys().position(|name| *name == shape.name)
        };
        let numbers: Vec<Option<usize>> = named.iter().map(form).collect();
        let bodies = scene.models.values().map(|objects| {
            let rest = objects.iter().map(|object| {
                let (table, _) = object.pieces().expect("a model is made of pieces");
                table.pieces(object.id())
            });
            rest.collect::<Result<Vec<_>, _>>()
        });
        let bodies = bodies.collect::<Result<Vec<_>, _>>()?;
        let mut models = Vec::new();
        for (objects, rest) in scene.models.values().zip(&bodies) {
            let own = objects.iter().zip(rest).map(|(object, rest)| {
                let look = scene.looks.get(&object.look);
                let stone =
                    look.map_or(Ok(None), |look| stone_of(look.kind.as_str(), &look.values))?;
                let (of, list) = object.shapes();
                Ok(Stones {
                    rest,
                    stone,
                    seen: Seen::Both,
                    casts: true,
                    shapes: Shapes {
                        of,
                        list,
                        mesh: mesh(object),
                        mesh_key: mesh_key(object),
                        mesh_colour_key: mesh_colour_key(object),
                        ..Shapes::default()
                    },
                    copies: None,
                })
            });
            models.push(Model {
                pieces: own.collect::<Result<_, Error>>()?,
            });
        }
        let models_by_name: Vec<_> = scene.models.keys().collect();
        let of = |object: &rendom_scene::Object| -> Vec<usize> {
            let Build::Copies { of, .. } = &object.build else {
                return Vec::new();
            };
            let place = |name| models_by_name.iter().position(|known| *known == name);
            of.iter().filter_map(place).collect()
        };
        let of: Vec<_> = world
            .groups
            .iter()
            .map(|group| object(group).map_or(Vec::new(), of))
            .collect();
        let mut pieces = Vec::new();
        // the layers of each named shape, in the order in which the shape declares them
        let sheets = world.groups.iter().zip(&named).map(|(group, own)| {
            let build = object(group).map(|object| &object.build);
            let (Some((shape, _)), Some(Build::Field { layers, .. })) = (own, build) else {
                return Ok(Vec::new());
            };
            let files = shape.layers.iter().filter_map(|name| layers.get(name));
            files.map(|layer| read_sheet(&shaders.film_file(&layer.file)?, layer)).collect()
        });
        let sheets = sheets.collect::<Result<Vec<Vec<Sheet>>, Error>>()?;
        let sheets: Vec<Vec<Numbers>> = sheets.iter().map(|own| own.iter().map(Sheet::numbers).collect()).collect();
        let named = named.iter().zip(&numbers).zip(&sheets);
        let forms: Vec<Option<Form>> = named
            .map(|((own, number), layers)| {
                let (_, values) = own.as_ref()?;
                Some(Form {
                    kind: (*number)?,
                    values,
                    layers,
                })
            })
            .collect();
        let mut skinned = Vec::new();
        let performed: BTreeSet<_> = film.rows.into_iter().flat_map(|rows| rows.shots.values())
            .flat_map(|shot| shot.led_bodies()).map(Name::object_id).collect();
        let mut deformed_groups: Vec<_> = world.groups.iter()
            .map(|group| performed.contains(&group.object)).collect();
        let mut model_objects = BTreeMap::new();
        for object in scene.model_objects() {
            model_objects.entry(object.id()).or_insert(object);
        }
        let mut retarget_source_digests = BTreeSet::new();
        for (group_index, (((rest, group), of), form)) in
            rest.iter().copied().zip(&world.groups).zip(&of).zip(forms).enumerate()
        {
            let parent = group.hanging.and_then(object_at);
            let object = if parent.is_some() {
                model_objects.get(&group.object).copied()
            } else {
                object(group)
            };
            let look = object.and_then(|object| scene.looks.get(&object.look));
            let copies = group.copies.then(|| Copies {
                of,
                variant: group.table.u32s("variant").unwrap_or_default(),
                scale: group.table.f32s("scale").unwrap_or_default(),
                lean: group.table.vec3s("lean").unwrap_or_default(),
            });
            let sheet = object.and_then(|object| cloth_sheets.get(&object.name));
            let free = object.and_then(|object| free_sheets.get(&object.name));
            let own_key = free.map(|(key, _)| *key).or_else(|| sheet.map(|(key, _)| *key));
            let own_mesh = own_key.map(|key| meshes[&key].as_ref()).or_else(|| object.and_then(mesh));
            if let (Some(object), Some(m_arc)) = (
                object,
                object.and_then(|o| match &o.build {
                    Build::Mesh { digest, .. } => meshes.get(&free.map_or(*digest, |(key, _)| *key)),
                    _ => None,
                }),
            ) {
                let (ik_targets, retarget_spec, cloth, cloth_setup, hang, layer_specs) = match &object.build {
                    Build::Mesh { ik, retarget, cloth, cloth_setup, hang, layers, .. } =>
                        (ik.as_slice(), retarget.as_ref(), cloth.as_slice(), cloth_setup.as_ref(), hang.as_ref(), layers.as_slice()),
                    _ => (&[][..], None, &[][..], None, None, &[][..]),
                };
                for shot in film.rows.into_iter().flat_map(|rows| rows.shots.values()) {
                    shot.check_clips(&object.name, m_arc.skeleton.as_ref().map_or(0, |s| s.clips.len()))?;
                }
                if let Some(skel) = m_arc.skeleton.as_ref() {
                    let mut actor_ik = Vec::with_capacity(ik_targets.len());
                    for target in ik_targets {
                        let base = skel.resolve_ik(&scene_ik_to_mesh(target))?;
                        actor_ik.push(ActorIk {
                            name: target.name.as_str().to_owned(),
                            space: target.space,
                            base,
                        });
                    }
                    let mut actor_layers = Vec::with_capacity(layer_specs.len());
                    for spec in layer_specs {
                        let clip_wanted = spec.clip.as_deref().unwrap_or(spec.name.as_str());
                        let clip = if let Some(rel_file) = spec.file.as_deref() {
                            let disk = shaders.film_path(rel_file);
                            let raw = std::fs::read(&disk).map_err(|e| {
                                Error::new(
                                    Failure::Refused,
                                    "hold.layer_file",
                                    format!("cannot read clip layer \"{rel_file}\" for \"{}\": {e}", object.name),
                                    "re-bake the hold with rendom scene hold",
                                )
                            })?;
                            rendom_mesh::hold::read_clip_glb(&raw, skel, Some(clip_wanted))?
                        } else {
                            let idx = skel.clip_index(clip_wanted).ok_or_else(|| {
                                Error::new(
                                    Failure::Refused,
                                    "hold.missing_layer_clip",
                                    format!("unknown clip layer \"{clip_wanted}\" on \"{}\"", object.name),
                                    "check build.layers clip names",
                                )
                            })?;
                            skel.clips[idx].clone()
                        };
                        actor_layers.push((spec.name.as_str().to_owned(), clip));
                    }
                    let (retarget, retarget_assets) = if let Some(spec) = retarget_spec {
                        let (session, digest, source_digest) = build_actor_retarget(
                            shaders,
                            object.name.as_str(),
                            skel,
                            &m_arc.triangles,
                            spec,
                            cache.as_deref_mut(),
                            &mut meshes_cached,
                            &mut meshes_loaded,
                        )?;
                        retarget_source_digests.insert(source_digest);
                        (Some(session), Some(digest))
                    } else {
                        (None, None)
                    };
                    let self_driven = cloth.iter().any(|c| c.stream.is_some())
                        || cloth_setup.as_ref().is_some_and(|s| s.coat_width.is_some());
                    let cloth = !cloth.is_empty() && (scene.wind.is_some() || self_driven);
                    skinned.push(SkinnedActor {
                        name: object.name.as_str().to_owned(),
                        group_index: Some(group_index),
                        mesh: m_arc.clone(),
                        ik: actor_ik,
                        layers: actor_layers,
                        retarget,
                        retarget_assets,
                        cloth,
                        hang: hang.map(|spec| hang::Binding::bind(spec, skel)).transpose()?,
                        sheet: sheet.map(|(_, sheet)| Arc::clone(sheet)),
                        free: free.map(|(_, sheet)| Arc::clone(sheet)),
                        cloth_history: RefCell::default(),
                        rest_box: WorldBox {
                            middle: object.at,
                            turn: object.turn(),
                            size: object.body(),
                        },
                    });
                } else {
                    if m_arc.foliage.is_some() && parent.is_none() {
                        deformed_groups[group_index] = true;
                    }
                    if hang.is_some() {
                        return Err(Error::new(
                            Failure::Refused, "hang.no_skeleton",
                            format!("object {:?} defines a hanging prop but its mesh has no skeleton", object.name),
                            "use build.hang on a skinned mesh",
                        ));
                    } else if !cloth.is_empty() {
                        return Err(Error::new(
                            Failure::Refused, "cloth.no_skeleton",
                            format!("object {:?} defines cloth chains but its mesh has no skeleton", object.name),
                            "use cloth chains on a skinned mesh",
                        ));
                    } else if !ik_targets.is_empty() {
                        return Err(Error::new(
                            Failure::Refused,
                            "ik.no_skeleton",
                            format!(
                                "object \"{}\" defines {} IK constraint(s), but its mesh has no skeleton",
                                object.name,
                                ik_targets.len()
                            ),
                            "attach IK constraints only to a rigged .glb/.gltf mesh with a skin",
                        ));
                    } else if retarget_spec.is_some() {
                        return Err(Error::new(
                            Failure::Refused,
                            "retarget.no_skeleton",
                            format!(
                                "object \"{}\" defines live retargeting, but its mesh has no skeleton",
                                object.name
                            ),
                            "attach retarget only to a rigged .glb/.gltf mesh with a skin",
                        ));
                    }
                }
            }
            pieces.push(Stones {
                copies,
                rest,
                seen: parent.or(object).map_or(Seen::Both, |object| seen(object.seen)),
                casts: group.casts,
                shapes: object.map_or(Shapes::default(), |object| {
                    let (of, list) = object.shapes();
                    Shapes {
                        of,
                        list,
                        letters: words(object),
                        form,
                        mesh: own_mesh,
                        mesh_key: own_key.or_else(|| mesh_key(object)),
                        mesh_colour_key: mesh_colour_key(object),
                    }
                }),
                stone: look.map_or(Ok(None), |look| stone_of(look.kind.as_str(), &look.values))?,
            });
        }
        let planes = scene.by_name().into_iter();
        let planes = planes.filter(|object| !object.hidden && matches!(object.build, Build::Plane));
        let live_objects = field_ids(scene);
        let (field, numbers) = match &scene.film.distance {
            _ if !whole => (None, None),
            _ if live_objects.is_empty() => (None, None),
            None => (None, None),
            Some(file) => {
                let path = shaders.film_file(file)?;
                let names = names(scene, None, &path, film.folder)?;
                let field = Field {
                    files: vec![("names.slang".into(), names.text.to_string())],
                    live_objects: Some(live_objects),
                    ..Field::new(path)
                };
                (Some(field), Some(names.numbers))
            }
        };
        let meshlet_cache = want_meshlets.then(|| rendom_shader::default_cache_dir().join("meshlets"));
        let there = There {
            skins: whole && asks_for_skins(scene),
            meshlets: want_meshlets,
            meshlet_cache: meshlet_cache.as_deref(),
            models,
            pieces,
            planes: planes
                .map(|o| Plane::new(o.id(), o.at, o.turn(), o.size).seen_by(seen(o.seen), o.casts))
                .collect(),
            field,
            forms: kinds.values().cloned().collect(),
            joined: Some(world.rest.clone()),
        };
        let gpu = shaders.gpu().clone();
        let mut with = With {
            shaders,
            error: None,
        };
        let need_shadow = scene
            .objects
            .iter()
            .any(|o| !o.hidden && matches!(&o.build, Build::Points { table, .. } if table.rows() > 0));
        let pools: Vec<_> = water.values().cloned().collect();
        let own = rendom_geometry::Geometry::new_with_pools(
            &gpu, &mut with, &there, &pools, fast_only, need_shadow,
            cache.as_deref_mut().map(|c| &mut c.geometry),
        );
        let own = own.map_err(|error| with.error.take().unwrap_or_else(|| of_card(error)))?;
        let geom_stats = cache
            .as_deref()
            .map_or_else(Default::default, |c| c.geometry.last_stats());
        let mut colours = MeshSkins::default();
        let mut skins_cached = false;
        if whole && asks_for_skins(scene) {
            let entry_keys = own.mesh_entry_keys();
            let all_keys: Option<Vec<Digest>> = entry_keys.iter().copied().collect();
            let asked = scene.objects.iter().chain(scene.model_objects()).any(|object| {
                let film = |look: &Name| scene.looks.get(look).is_some_and(|look| look.surface.is_some());
                matches!(object.build, Build::Mesh { .. }) && object.looks().any(film)
            });
            if let (Some(c), Some(keys)) = (cache.as_deref_mut(), &all_keys)
                && let Some(cached_bufs) = c.get_skins(&(keys.clone(), asked))
            {
                colours.buffers = cached_bufs;
                skins_cached = true;
            } else {
                let all: Vec<&Mesh> = if let Some(keys) = &all_keys {
                    keys.iter()
                        .filter_map(|digest| meshes.get(digest).map(Arc::as_ref))
                        .collect()
                } else {
                    own.mesh_entries()
                        .into_iter()
                        .filter_map(|ptr| meshes.values().map(Arc::as_ref).find(|m| std::ptr::eq(*m, ptr)))
                        .collect()
                };
                let bufs = super::skins::skins(&gpu, &all, asked)?;
                if let (Some(c), Some(keys)) = (cache.as_deref_mut(), all_keys) {
                    c.insert_skins((keys, asked), bufs.clone());
                }
                colours.buffers = bufs;
            }
            colours.has_overpaint = colours
                .buffers
                .iter()
                .any(|(name, _)| *name == "mesh_overpaints");
            for object in scene.objects.iter().chain(scene.model_objects()) {
                if let (Build::Mesh { parts, .. }, Some(mesh)) = (&object.build, mesh(object))
                    && !parts.is_empty()
                {
                    colours.parts.insert(object.name.clone(), looks_of_parts(object, mesh, parts)?);
                }
            }
        }
        let cloth_meshes = if scene.wind.is_none() && free_sheets.is_empty() {
            BTreeMap::new()
        } else {
            scene.objects.iter().flat_map(cloth::touched).filter_map(|name| {
                let object = scene.objects.iter().find(|object| object.name == *name)?;
                let digest = mesh_key(object)?;
                Some((digest, Arc::clone(meshes.get(&digest)?)))
            }).collect()
        };
        let mut links = Vec::with_capacity(scene.links.len());
        for link in &scene.links {
            let find_actor = |name: &Name| {
                skinned
                    .iter()
                    .position(|a| a.name.as_str() == name.as_str())
                    .ok_or_else(|| {
                        Error::new(
                            Failure::Refused,
                            "ik.no_skeleton",
                            format!(
                                "link \"{}\" references \"{}\" which is not a skinned mesh",
                                link.name, name
                            ),
                            "link only rigged .glb/.gltf mesh objects with skins",
                        )
                    })
            };
            let actor_a = find_actor(&link.a)?;
            let actor_b = find_actor(&link.b)?;
            let skel_a = skinned[actor_a]
                .mesh
                .skeleton
                .as_ref()
                .expect("skinned actor has skeleton");
            let skel_b = skinned[actor_b]
                .mesh
                .skeleton
                .as_ref()
                .expect("skinned actor has skeleton");
            let chain_a = skel_a.resolve_hand_link(&link.bone_a)?;
            let chain_b = skel_b.resolve_hand_link(&link.bone_b)?;
            let from_tick = match &link.from {
                Some(w) => Some(w.resolve(&film.time.strikes)?.0),
                None => None,
            };
            let to_tick = match &link.to {
                Some(w) => Some(w.resolve(&film.time.strikes)?.0),
                None => None,
            };
            links.push(ActorLink {
                actor_a,
                chain_a,
                actor_b,
                chain_b,
                from_tick,
                to_tick,
                fade_sec: link.fade,
                bias: link.bias,
                pull: link.pull,
                weight: link.weight,
            });
        }
        for index in skinned.iter().filter_map(|actor| actor.group_index) {
            deformed_groups[index] = true;
        }
        let foliage_wind = if own.has_foliage_meshes() {
            film.wind_field()?
        } else {
            None
        };
        Ok(Self {
            own,
            groups: world.groups.clone(),
            skinned,
            links,
            foliage_wind,
            deformed_groups,
            form_tracks,
            loaded_meshes: meshes,
            retarget_source_digests,
            cloth_history: cache.as_ref().map(|c| Arc::clone(&c.cloth)).unwrap_or_default(),
            cloth_meshes,
            hanging_lights: BTreeMap::new(),
            lines,
            sheet_floor: scene.wind.as_ref().map_or(0.0, |wind| wind.settings().ground),
            numbers,
            now: None,
            colours,
            skins: RefCell::default(),
            cache_stats: GeometryLoadStats {
                meshes_cached,
                meshes_loaded,
                blas_cached: geom_stats.blas_reused,
                blas_built: geom_stats.blas_built,
                meshes_bundle_hit: geom_stats.meshes_bundle_hit,
                skins_cached,
            },
        })
    }

    /// What the looks have to know of the colours of meshes.
    pub fn mesh_skins(&self) -> MeshSkins {
        self.colours.clone()
    }

    /// Loaded meshes keyed by SHA-256 digest (shared `Arc` handles, zero extra copies).
    pub(crate) fn loaded_meshes(&self) -> &BTreeMap<Digest, Arc<Mesh>> {
        &self.loaded_meshes
    }

    /// Drops cached CPU meshes and GPU geometry/skins not referenced by this geometry.
    pub(crate) fn retain_in_cache(&self, cache: &mut Cache) {
        let cpu_digests: BTreeSet<Digest> = self
            .loaded_meshes
            .keys()
            .copied()
            .chain(self.retarget_source_digests.iter().copied())
            .collect();
        let gpu_digests: BTreeSet<Digest> = self
            .own
            .mesh_entry_keys()
            .iter()
            .flatten()
            .copied()
            .collect();
        cache.retain_meshes(&cpu_digests, &gpu_digests);
    }

    /// What the looks have to know of copies, if the film has any.
    pub fn copies(&self) -> Option<Buffer> {
        let (_, buffer) = self.own.copies()?;
        Some(buffer.clone())
    }

    /// Resample track values without looking up objects or rebuilding the shape layout.
    fn form_values(&self, state: &FrameState) -> Option<Vec<f32>> {
        self.form_tracks.as_ref().map(|tracks| tracks.sample(state))
    }

    fn now(&self) -> &Now {
        self.now.as_ref().expect("begin comes before the rays")
    }

    /// Enables fast-rasterizer acceleration mode (skinned BLAS refit + skip unused unlit TLAS).
    pub fn set_fast_mode(&mut self, on: bool, reflections: bool) {
        let now = self.now.as_mut().expect("begin comes before set_fast_mode");
        now.set_fast_mode(on, reflections);
    }

    /// Zero-copy GPU buffers and draw list for hardware visibility rasterization of the current frame.
    /// Skips allocating the unused `unlit` TLAS in `Way::Fast` when no water reflections trace it.
    pub fn set_skip_unlit(&mut self, skip: bool) {
        self.own.set_skip_unlit(skip);
    }

    pub fn raster_data(&self, passes: &mut Passes) -> rendom_geometry::RasterData {
        self.now().raster_data(passes)
    }

    /// Like [`Geometry::raster_data`], skipping row ranges owned by GPU-resident instanced passes.
    pub fn raster_data_skip(
        &self,
        passes: &mut Passes,
        skip_ranges: &[(u32, u32)],
    ) -> rendom_geometry::RasterData {
        self.now().raster_data_skip(passes, skip_ranges)
    }

    /// Static per-row copy transform info (`first == u32::MAX` when not a copy).
    pub fn copy_row_info(&self) -> Option<&[rendom_geometry::CopyRowInfo]> {
        self.own.copy_row_info()
    }

    /// Static mesh draw triangle range `(first_triangle, solid_count, triangle_count, first_corner)` at rest.
    pub fn mesh_draw_for_row(&self, row: u32) -> Option<(u32, u32, u32, u32)> {
        self.own.mesh_draw_for_row(row)
    }

    /// Are any meshes present in this geometry?
    pub fn has_meshes(&self) -> bool {
        self.own.has_meshes()
    }

    /// Do any meshes carry `alphaMode: MASK` cut-out textures?
    pub fn has_cuts(&self) -> bool {
        self.own.has_cuts()
    }

    /// Do any meshes carry baked rest pattern coordinates?
    pub fn has_mesh_patterns(&self) -> bool {
        self.own.has_mesh_patterns()
    }

    /// Are any static meshes equipped with GPU-resident Cluster-LOD meshlet index buffers?
    pub fn has_lod_meshlets(&self) -> bool {
        self.own.has_lod_meshlets()
    }

    /// Do any GPU-resident Cluster-LOD static meshes carry multiple parts?
    pub fn has_lod_parts(&self) -> bool {
        self.own.has_lod_parts()
    }

    /// Stateless world-space foot center of a skinned actor at `seconds` (combining `world_box`
    /// and animated pelvis/root bone translation). Returns `None` if `name` is not skinned.
    pub(crate) fn actor_root_world_at(
        &self,
        name: &str,
        state: &FrameState,
        world_box: WorldBox,
        seconds: f32,
        performed: Option<rendom_scene::ClipShare>,
    ) -> Option<Vec3> {
        let actor = self.skinned.iter().find(|a| a.name.as_str() == name)?;
        crate::wake::root_at(&actor.mesh, name, state, world_box, seconds, performed, actor.hang.is_none())
    }
}

fn prepare_water(
    film: Film<'_>, meshes: &mut BTreeMap<Digest, Arc<Mesh>>,
) -> Result<BTreeMap<Name, rendom_geometry::water::Pool>, Error> {
    let mut pools = BTreeMap::new();
    for object in &film.scene.objects {
        if object.hidden || !matches!(object.build, Build::Water { .. }) {
            continue;
        }
        let water = Arc::new(rendom_water::Water::prepare(film, &object.name)?);
        let grid = water.grid();
        let key = Digest::of(&crate::identity::json(&("pool", &object.name, object.size, grid.cells, grid.cell)));
        meshes.insert(key, Arc::new(rendom_geometry::water::mesh(&water, object.size[2])));
        pools.insert(object.name.clone(), rendom_geometry::water::Pool { mesh: key, water });
    }
    Ok(pools)
}

/// The object IDs that a rendered shared field can hit.
pub(crate) fn field_ids(scene: &Scene) -> Vec<u32> {
    let mut ids: Vec<_> = scene
        .objects
        .iter()
        .filter(|o| !o.hidden && o.is_film_field())
        .map(|o| o.id().0)
        .collect();
    ids.sort_unstable();
    ids
}

/// The box around all objects that are parts of the field.
pub(crate) fn field_box(scene: &Scene, state: &FrameState) -> Result<[Vec3; 2], Error> {
    let objects = scene.objects.iter().zip(&state.objects);
    let parts = objects.filter(|(object, _)| object.is_film_field());
    let mut corners: Vec<Vec3> = Vec::new();
    for (_, state) in parts {
        corners.extend(state.space()?.corners());
    }
    if corners.is_empty() {
        return Ok([[0.0; 3]; 2]);
    }
    let of = |i: usize, pick: fn(f32, f32) -> f32| corners.iter().map(|c| c[i]).reduce(pick);
    Ok([
        std::array::from_fn(|i| of(i, f32::min).unwrap_or(0.0) - ROOM),
        std::array::from_fn(|i| of(i, f32::max).unwrap_or(0.0) + ROOM),
    ])
}

impl parts::Geometry for Geometry {
    fn begin(
        &mut self,
        passes: &mut Passes,
        film: Film,
        open: Tick,
        close: Tick,
    ) -> Result<(), Error> {
        let groups = self.groups.iter().enumerate();
        let landed = groups.map(|(gi, group)| {
            if group.changes_after(open) || self.deformed_groups[gi] {
                return Ok(0);
            }
            // Fast path for static copy/piece tables (e.g. 50k trees + 1M grass with no motion graph):
            // avoids rebuilding `Motion` across 1M+ rows on CPU every frame.
            if group.graph.nodes.is_empty()
                && group.table.column("birth").is_none()
                && group.table.column("arrive").is_none()
            {
                return Ok(group.table.rows());
            }
            let motion = Motion::new(&group.table, &group.graph, &film.time.strikes)?;
            let until = |tick: Tick| group.still.map_or(tick, |still| tick.min(still));
            // what lies in the structure of the landed is built once, so it keeps its form from then on
            Ok(motion.landed(until(open), until(close)))
        });
        let landed = landed.collect::<Result<Vec<_>, Error>>()?;
        self.now = Some(self.own.frame(passes, &landed).map_err(of_card)?);
        self.skins.borrow_mut().clear();
        Ok(())
    }

    fn build(&mut self, passes: &mut Passes, pieces: Pieces, moment: &Moment) -> Result<(), Error> {
        let at = rendom_geometry::Moment {
            tick: Tick(i64::from(moment.tick)),
            frame: moment.frame,
            field: field_box(moment.film.scene, moment.state)?,
            pixel: moment.pixel_size(),
            values: self.numbers.as_ref().map(|numbers| upload(passes, "values", &numbers(moment.state, None))),
            lean: pieces.values.iter().find(|value| value.name.as_str() == "lean" && value.kind == Kind::Vec3).map(|value| value.buffer),
        };
        let forms = self.form_values(moment.state);
        let now = self.now.as_mut().expect("begin comes before the samples");
        if let Some(forms) = forms {
            now.form_values(upload(passes, "values of shapes", &forms));
        }
        self.hanging_lights.clear();
        let previous = SIMULATION_REFERENCE.with(|cell| cell.borrow().clone());
        let simulation = previous.as_deref().map_or(moment.film, |scene| Film { scene, ..moment.film });
        let previous_state = if previous.is_some() && (!self.lines.is_empty()
            || self.skinned.iter().any(|actor| actor.cloth || actor.free.is_some() || actor.hang.is_some())) {
            Some(simulation.state_at(moment.state.tick)?)
        } else {
            None
        };
        let simulation_state = previous_state.as_ref().unwrap_or(moment.state);
        for line in &mut self.lines {
            line.record(passes, pieces.now, moment,
                previous_state.as_ref().map(|state| (simulation, state)),
                &mut self.hanging_lights)?;
        }
        if !self.skinned.is_empty() {
            let mut linked_samples = solve_links(&self.skinned, &self.links, moment.state);
            let mut all_bones = Vec::new();
            for (actor_idx, actor) in self.skinned.iter().enumerate() {
                if let Some(sheet) = &actor.free {
                    let mut resident = actor.cloth_history.borrow_mut();
                    if resident.as_ref().is_none_or(|(shot, _)| *shot != moment.state.shot) {
                        let object = simulation.scene.object(&actor.name).expect("free sheet");
                        let (history, _) = sheet.history(simulation, simulation_state, object, &actor.mesh,
                            &self.cloth_meshes, |name, tick, t| self.lines.iter().find_map(|line| line.cloth_point(name, tick, t)))?;
                        *resident = Some((moment.state.shot.clone(), Arc::new(history)));
                    }
                    let space = simulation_state.object(&actor.name).expect("free sheet pose").space()?;
                    sheet.draw_at(&resident.as_ref().expect("loaded shot").1, moment.state.tick,
                        &actor.mesh, space, self.sheet_floor, &mut all_bones);
                    continue;
                }
                let mut sample = if let Some(linked) = linked_samples[actor_idx].take() {
                    linked
                } else {
                    let space = if actor.ik.is_empty() && !actor.cloth && actor.hang.is_none() {
                        actor.rest_box
                    } else {
                        moment.state.object(&actor.name).and_then(|o| o.space().ok()).unwrap_or(actor.rest_box)
                    };
                    actor_sample(actor, moment.state, space)
                };
                if actor.cloth || actor.hang.is_some() {
                    let mut resident = actor.cloth_history.borrow_mut();
                    if resident.as_ref().is_none_or(|(shot, _)| *shot != moment.state.shot) {
                        let object = simulation.scene.objects.iter().find(|o| o.name.as_str() == actor.name)
                            .expect("cloth actor is an object");
                        let history = cloth::history(
                            &self.cloth_history, simulation, object, simulation_state, &actor.mesh,
                            actor.retarget_assets, &self.cloth_meshes, actor.sheet.as_deref(),
                            |state, space| {
                                // Authored films keep their original cloth bake. Performed films
                                // solve linked hands at every cloth tick before using their bones.
                                let coupled = (simulation.rows.is_some() && self.links.iter().any(|link|
                                    link.actor_a == actor_idx || link.actor_b == actor_idx
                                )).then(|| {
                                    solve_links(&self.skinned, &self.links, state)[actor_idx].take()
                                }).flatten();
                                coupled.unwrap_or_else(|| actor_sample(actor, state, space))
                            },
                        )?;
                        *resident = Some((moment.state.shot.clone(), history));
                    }
                    if let Some(sheet) = &actor.sheet {
                        sample.bones.resize(sample.bones.len() + sheet.joints, rendom_mesh::IDENTITY_BONE);
                    }
                    let authored = actor.hang.as_ref().map(|lamp| sample.bones[lamp.joint]);
                    resident.as_ref().expect("loaded shot").1.write_at(moment.state.tick, &mut sample.bones);
                    if let Some((lamp, authored)) = actor.hang.as_ref().zip(authored) {
                        let solved = std::mem::replace(&mut sample.bones[lamp.joint], authored);
                        lamp.apply(&mut sample, &actor.mesh, solved);
                        self.hanging_lights.extend(lamp.light(&sample, &actor.mesh));
                    }
                }
                all_bones.extend(sample.bones);
            }
            now.skin_bones(passes, &all_bones).map_err(of_card)?;
        }
        if self.own.has_foliage_meshes() {
            let t_sec = moment.tick as f32 / 48_000.0;
            let mut obstacles = Vec::new();
            // Any skinned actor or moving character/keyed solid brushes through grass, ferns, and low twigs.
            for actor in &self.skinned {
                if let Some(space) = moment.state.object(&actor.name).and_then(|o| o.space().ok()) {
                    let r = 0.5 * space.size[0].max(space.size[1]).clamp(0.25, 2.0);
                    obstacles.push(rendom_mesh::BrushObstacle {
                        center_radius: [space.middle[0], space.middle[1], space.middle[2] - 0.35 * space.size[2], r],
                        velocity_strength: [0.0, 0.0, 0.0, 1.0],
                    });
                }
            }
            for obj in &moment.film.scene.objects {
                if obj.hidden || !moment.film.can_lead(obj) {
                    continue;
                }
                if self.skinned.iter().any(|a| a.name == obj.name.as_str()) {
                    continue;
                }
                if let Some(space) = moment.state.object(obj.name.as_str()).and_then(|o| o.space().ok()) {
                    let r = 0.5 * space.size[0].max(space.size[1]).clamp(0.2, 2.5);
                    obstacles.push(rendom_mesh::BrushObstacle {
                        center_radius: [space.middle[0], space.middle[1], space.middle[2], r],
                        velocity_strength: [0.0, 0.0, 0.0, 1.0],
                    });
                }
            }
            let frame = if let Some(field) = &self.foliage_wind {
                let (mean, travel, scalar_speed, gust_strength, _) = field.clock_packet(t_sec);
                let s = &field.settings;
                let sources: Vec<FoliageWindSource> = field
                    .source_samples(t_sec)
                    .map(|src| FoliageWindSource {
                        position_radius: src.position_radius,
                        axis_height: src.axis_height,
                        speeds: src.speeds,
                    })
                    .collect();
                FoliageWindFrame {
                    state: FoliageWindState {
                        mean_time: [mean[0], mean[1], mean[2], t_sec],
                        travel_speed: [travel[0], travel[1], travel[2], scalar_speed],
                        gust_params: [gust_strength, s.gust_size, s.irregularity, s.turbulence],
                        height_params: [
                            s.ground,
                            s.reference_height,
                            s.height_exponent,
                            f32::from_bits(s.seed),
                        ],
                        counts: [sources.len() as u32, obstacles.len() as u32, 1, 0],
                    },
                    sources,
                    obstacles,
                }
            } else {
                FoliageWindFrame {
                    state: FoliageWindState {
                        mean_time: [0.0, 0.0, 0.0, t_sec],
                        counts: [0, obstacles.len() as u32, 0, 0],
                        ..FoliageWindState::default()
                    },
                    sources: Vec::new(),
                    obstacles,
                }
            };
            now.foliage_wind(passes, &frame);
        }
        now.sample(passes, Some(pieces.now), at).map_err(of_card)
    }

    fn hanging_lights(&self) -> Option<&BTreeMap<Name, Vec3>> {
        (!self.hanging_lights.is_empty()).then_some(&self.hanging_lights)
    }

    fn trace(
        &self,
        passes: &mut Passes,
        rays: BufferId,
        moment: &Moment,
        mirror: bool,
    ) -> BufferId {
        let hits = passes.temp_buffer("hits", HIT_BYTES * u64::from(moment.pixels()));
        let skins = self.now().trace(passes, rays, hits, moment.size, mirror);
        self.skins.borrow_mut().extend(skins.map(|skins| (hits, skins)));
        hits
    }

    fn prepare_wire(&mut self, shaders: &mut Shaders) -> Result<(), Error> {
        let mut with = With { shaders, error: None };
        let result = self.own.prepare_wire(&mut with);
        match with.error {
            Some(error) => Err(error),
            None => result.map_err(of_card),
        }
    }

    fn trace_wire(
        &self, passes: &mut Passes, rays: BufferId, moment: &Moment,
    ) -> (BufferId, Option<BufferId>) {
        let camera = moment.camera();
        let [right, forward, up] = camera.axes();
        let camera = rendom_geometry::WireCamera {
            right,
            pixel: camera.pixel_size(1.0, moment.size[1]),
            forward,
            unused: 0.0,
            up,
            unused2: 0.0,
        };
        let hits = passes.temp_buffer("wire hits", HIT_BYTES * u64::from(moment.pixels()));
        let wire = self.now().trace_wire(passes, rays, hits, moment.size, &camera);
        (hits, Some(wire))
    }

    fn skins(&self, hits: BufferId) -> Option<BufferId> {
        self.skins.borrow().iter().find(|(of, _)| *of == hits).map(|(_, skins)| *skins)
    }

    fn meshes(&self) -> Vec<(&'static str, BufferId)> {
        if self.colours.buffers.is_empty() { Vec::new() } else { self.now().mesh_buffers() }
    }

    fn shadow(&self, passes: &mut Passes, rays: BufferId, count: u32, moment: &Moment) -> BufferId {
        let free = passes.temp_buffer("free", 4 * u64::from(count));
        // `ask` gives each pixel the same number of places
        let each = count / moment.pixels();
        assert_eq!(
            count,
            each * moment.pixels(),
            "shadow rays of another picture"
        );
        self.now().shadow(passes, rays, free, moment.size, each);
        free
    }

    fn unlit(&self, passes: &mut Passes, rays: BufferId, moment: &Moment) -> BufferId {
        let free = passes.temp_buffer("bare", 4 * u64::from(moment.pixels()));
        self.now().unlit(passes, rays, free, moment.size, 1);
        free
    }

    fn only_landed(&mut self, on: bool) {
        let now = self.now.as_mut().expect("begin comes before the rays");
        now.only_landed(on);
    }

    fn skinned_groups(&self) -> Vec<usize> {
        self.skinned.iter().filter_map(|actor| actor.group_index).collect()
    }

    fn cache_stats(&self) -> crate::cache::CacheStats {
        crate::cache::CacheStats {
            meshes_cached: self.cache_stats.meshes_cached,
            meshes_loaded: self.cache_stats.meshes_loaded,
            blas_cached: self.cache_stats.blas_cached,
            blas_built: self.cache_stats.blas_built,
            meshes_bundle_hit: self.cache_stats.meshes_bundle_hit,
            skins_cached: self.cache_stats.skins_cached,
            ..Default::default()
        }
    }

    fn retain_in_cache(&self, cache: &mut Cache) {
        Geometry::retain_in_cache(self, cache);
    }

    fn end(&mut self, passes: &mut Passes) -> Option<Now> {
        let mut now = self.now.take()?;
        now.end(passes);
        Some(now)
    }

    fn finish(&mut self, done: &Finished, now: Now) -> Result<Counts, Error> {
        self.own.finish(done, now).map_err(of_card)
    }
}

/// A small table that is new in each sample.
pub(crate) fn upload<T: bytemuck::NoUninit>(
    passes: &mut Passes,
    name: &str,
    data: &[T],
) -> BufferId {
    let buffer = passes.temp_buffer(name, size_of_val(data) as u64);
    passes.upload(buffer, data);
    buffer
}

/// Refuses any model in `scene.models` that carries a skinned mesh: copies share one static structure,
/// whereas each animated person should be its own object sharing the same model on the card.
fn check_model_skeletons(scene: &Scene, meshes: &BTreeMap<Digest, Arc<Mesh>>) -> Result<(), Error> {
    for (model_name, objects) in &scene.models {
        for object in objects {
            if let Build::Mesh { digest, .. } = &object.build
                && meshes.get(digest).is_some_and(|m| m.skeleton.is_some())
            {
                return Err(Error::new(
                    rendom_core::Failure::Refused,
                    "mesh.copies_skinned",
                    format!(
                        "model \"{model_name}\" holds a mesh with a skeleton, which cannot be used in copies"
                    ),
                    "put one object for each person instead of copies; they share the model's triangles and rest pose on the card",
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rendom_image::{ColorSpace, Extent2D, Frame, FrameMetadata, Image, PixelFormat};
    use rendom_output::{ExrWriteOptions, write_exr};

    #[test]
    fn named_shape_values_can_come_from_performed_channels_alone() {
        use rendom_core::{FilmTime, Table};
        use rendom_scene::{Channel, Performance, Performed, ROW_STEP, SceneId};

        let scene = Scene::read("scene.json", r#"{
            "schema": "rendom.scene/1", "name": "channel_shape", "frame": [96,72], "seed": 3,
            "looks": {"paint": {"kind": "material.plain"}},
            "objects": [{"name": "crag", "class": "free", "at": [0,0,0.5], "size": [1,1,1],
                         "look": "paint", "build": {"kind":"field", "shape":"rock", "set":{"sharp":0.2}}}],
            "shots": [{"name":"a", "from":0, "to":1,
                       "camera":[{"at":0, "pos":[0,-6,2], "target":[0,0,0.5], "vfov":38}]}]
        }"#).unwrap();
        let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":48000,"strikes":{}}"#).unwrap();
        let channel = Name::new("crag.sharp").unwrap();
        let rows = Performed::new(
            Tick(0), ROW_STEP, Some(Tick(48_000)), BTreeMap::new(),
            BTreeMap::from([(channel.clone(), Channel { values: vec![0.25, 0.8], steps: false })]),
            Table::default(), Tick(0),
        );
        let rows = Performance {
            of: SceneId::of(0, &scene, &time),
            shots: BTreeMap::from([(scene.shots[0].name.clone(), Arc::new(rows))]),
        };
        let film = Film { scene: &scene, time: &time, folder: Path::new("."), rows: Some(&rows) };
        let object = &scene.objects[0];
        let (shape, defaults) = scene.shape_of(object, &BTreeMap::new()).unwrap().unwrap();
        let mut tracks = FormTracks::default();
        tracks.add(object, &shape, &defaults);
        let tracks = tracks.keep_for(film).expect("a performed shape channel enables sampling");
        let index = tracks.bindings.iter().find(|(_, name)| name == &channel).unwrap().0;
        assert_eq!(tracks.sample(&film.state_at(Tick(0)).unwrap())[index], 0.25);
        assert_eq!(tracks.sample(&film.state_at(ROW_STEP).unwrap())[index], 0.8);
    }

    #[test]
    fn a_layer_of_an_image_comes_as_it_was_written() {
        let folder = std::env::temp_dir().join(format!("rendom_layer_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("sheet.exr");
        // more than one means as a colour, and below zero
        let numbers: Vec<f32> = (0..18).map(|n| 100.5 * n as f32 - 700.0).collect();
        let image = Image::from_f32(Extent2D::new(3, 2).unwrap(), PixelFormat::Rgb32F, ColorSpace::LinearSrgb, numbers.clone());
        let image = image.unwrap();
        let frame = Frame::from_color(FrameMetadata::new(0), image).unwrap();
        write_exr(&path, &frame, ExrWriteOptions::default()).unwrap();
        let layer = |digest| LayerFile {
            file: "sheet.exr".into(),
            digest,
        };
        let digest = Digest::of(&std::fs::read(&path).unwrap());
        let sheet = read_sheet(&path, &layer(digest)).unwrap();
        assert_eq!((sheet.count, sheet.cells.len()), ([3, 2], 6));
        for (cell, own) in sheet.cells.iter().zip(numbers.chunks(3)) {
            assert_eq!((&cell[..3], cell[3]), (own, 0.0));
        }
        let error = read_sheet(&path, &layer(Digest::of(b"another"))).err().unwrap();
        assert_eq!(error.code, "shape.layer");
        std::fs::write(&path, b"no image").unwrap();
        let error = read_sheet(&path, &layer(Digest::of(b"no image"))).err().unwrap();
        assert!(error.message.contains("no image"), "{error:?}");
        std::fs::remove_dir_all(folder).unwrap();
    }

    /// A shape finds at uv the distances that the words have there, and uv from 0 to 1 is their ink.
    #[test]
    fn a_layer_of_words_shows_their_ink() {
        use rendom_letters::{BuiltinFont, LetteringSettings, LoadedFont, TextSpec, build_distance_layer, set_text};
        let mut settings = LetteringSettings::default();
        settings.fine.resolution = 80.0;
        let font = LoadedFont::builtin(BuiltinFont::Plain);
        let spec = TextSpec::new("Oak", 0.3).with_settings(settings);
        let words = build_distance_layer(&set_text(&font, &spec).unwrap()).unwrap();
        let folder = std::env::temp_dir().join(format!("rendom_words_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let saved = words.save_in(&folder, "oak").unwrap();
        let layer = |digest| LayerFile {
            file: "layers/oak.rdl".into(),
            digest,
        };
        let sheet = read_sheet(&saved.path, &layer(saved.digest)).unwrap();
        let [left, low, right, top] = words.ink_bounds;
        assert_eq!(sheet.count, [words.width, words.height]);
        assert_eq!(sheet.wide, right - left);
        // as `Numbers::at` of rendom/kit/numbers.slang reads it
        let at = |u: f32, v: f32| {
            let [across, down] = sheet.count.map(|count| count as f32);
            let part = sheet.part;
            let x = (part[0] + u * (part[2] - part[0])) * across - 0.5;
            let y = (1.0 - part[1] - v * (part[3] - part[1])) * down - 0.5;
            let cell = |x: f32, y: f32| sheet.cells[(y * across + x) as usize][3];
            let (a, b) = (x.floor(), y.floor());
            let row = |y| cell(a, y) + (cell(a + 1.0, y) - cell(a, y)) * (x - a);
            row(b) + (row(b + 1.0) - row(b)) * (y - b)
        };
        let mut inside = 0;
        for n in 0..400 {
            let [u, v] = [(n % 20) as f32 / 19.0, (n / 20) as f32 / 19.0];
            let truth = words.sample_true(left + u * (right - left), low + v * (top - low));
            assert!((at(u, v) - truth).abs() < 1e-5, "({u}, {v}): {} m, not {truth}", at(u, v));
            inside += usize::from(truth < 0.0);
        }
        assert!((40..360).contains(&inside), "{inside} of 400 places in the words");
        assert!(read_sheet(&saved.path, &layer(Digest::of(b"another"))).is_err());
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn skinned_mesh_in_model_for_copies_is_refused() {
        use rendom_mesh::{BoneNode, Corner, Joint, Material, Part, Skeleton, SkinWeight};
        use serde_json::json;

        let digest = Digest::of(b"skinned_walker");
        let scene_json = json!({
            "schema": "rendom.scene/1", "name": "t", "frame": [9, 16], "seed": 1,
            "models": {
                "crowd": [{
                    "name": "walker", "class": "free", "size": [1, 1, 2], "at": [0, 0, 1], "look": "paint",
                    "build": {"kind": "mesh", "file": "walker.glb", "digest": digest}
                }]
            },
            "objects": [{
                "name": "people", "class": "free", "size": [1, 1, 2], "at": [0, 0, 1], "look": "paint",
                "build": {"kind": "copies", "of": ["crowd"],
                    "table": {"id": {"u32": [1]}, "rest_place": {"vec3": [[0, 0, 0]]}}}
            }],
            "looks": {"paint": {"kind": "material.slate", "values": {}}},
            "shots": [{"name": "s", "from": 0, "to": 1, "shutter": 0.5,
                "camera": [{"at": 0, "pos": [0, -5, 2], "target": [0, 0, 1], "vfov": 40, "aperture": 0.0, "focus": 5}]}]
        });
        let scene = Scene::read("scene.json", &scene_json.to_string()).unwrap();
        let mesh = Mesh {
            corners: vec![
                Corner { place: [0.0, 0.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0; 2], colour: [1.0; 4] },
                Corner { place: [1.0, 0.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0; 2], colour: [1.0; 4] },
                Corner { place: [0.0, 1.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0; 2], colour: [1.0; 4] },
            ],
            triangles: vec![[0, 1, 2]],
            parts: vec![Part { node: "m".into(), material: 0, first: 0, count: 1, cut: false }],
            materials: vec![Material {
                name: "m".into(), colour: [1.0; 4], rough: 1.0, metal: 0.0, glow: [0.0; 3],
                colour_picture: None, rough_picture: None, glow_picture: None, normal_picture: None, occlusion_picture: None, paint_picture: None, cut: None,
            }],
            pictures: Vec::new(),
            bounds: [[0.0; 3], [1.0, 1.0, 1.0]],
            moments: Vec::new(),
            patterns: Vec::new(),
            skeleton: Some(Skeleton {
                nodes: vec![BoneNode {
                    name: "root".into(), parent: None,
                    translation: [0.0; 3], rotation: [0.0, 0.0, 0.0, 1.0], scale: [1.0; 3], matrix: None,
                }],
                joints: vec![Joint { name: "root".into(), node: 0, inverse_bind: rendom_mesh::IDENTITY_BONE }],
                rest_places: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                rest_normals: vec![[0.0, 0.0, 1.0]; 3],
                weights: vec![SkinWeight { joints: [0; 4], weights: [1.0, 0.0, 0.0, 0.0] }; 3],
                clips: Vec::new(),
                skin_mode: Default::default(),
            }),
            foliage: None,
            ignored: Vec::new(),
        };
        let mut loaded = BTreeMap::new();
        loaded.insert(digest, Arc::new(mesh));
        let err = check_model_skeletons(&scene, &loaded).unwrap_err();
        assert_eq!(err.code, "mesh.copies_skinned");
        assert!(err.next.contains("one object"), "way out must name one object per person: {err:?}");
    }

    #[test]
    fn expand_moment_intervals_covers_intermediate_shutter_ticks() {
        let file_ticks = [Tick(0), Tick(1000), Tick(2000), Tick(3000), Tick(4000)];
        // Closed shutter at 2000: only tick 2000
        assert_eq!(expand_moment_intervals(&[(Tick(2000), Tick(2000))], &file_ticks), vec![Tick(2000)]);
        // Open shutter spanning [500, 2500]: includes 500 (moment 0), 1000 (moment 1), 2000 (moment 2)
        assert_eq!(
            expand_moment_intervals(&[(Tick(500), Tick(2500))], &file_ticks),
            vec![Tick(500), Tick(1000), Tick(2000)]
        );
        // Scope guard restores previous state even after panic
        assert!(MOMENT_TICK_INTERVALS.with(|c| c.borrow().is_none()));
        let res = std::panic::catch_unwind(|| {
            with_moment_ticks(&[(Tick(1000), Tick(1500))], || {
                assert_eq!(
                    MOMENT_TICK_INTERVALS.with(|c| c.borrow().clone()),
                    Some(vec![(Tick(1000), Tick(1500))])
                );
                panic!("simulated failure");
            });
        });
        assert!(res.is_err());
        assert!(MOMENT_TICK_INTERVALS.with(|c| c.borrow().is_none()));
    }
}
