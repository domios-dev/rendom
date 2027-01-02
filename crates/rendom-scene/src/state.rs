//! The state of the film at one tick: a pure function, no graphics card.

use crate::check::{camera_of, check_camera, key_order, track_of};
use crate::performance::missing;
use crate::rows::Rows;
use crate::scene::{Build, CameraKey, Ease, Object, Scene, Shot, ShotPath};
use crate::{Base, Film, Performed, Pose};
use rendom_core::math::{Turn, Vec3, add, rotate};
use rendom_core::{Camera, Error, Failure, FilmTime, Name, ObjectId, Strikes, Tick, When};
use rendom_motion::evaluate::known_operators;
use rendom_motion::{Motion, Node, pieces_at};
use rendom_motion::wind::{Field as WindField, Source as WindSource, WakeTrack};
use std::collections::{BTreeMap, BTreeSet};

/// A box in the world, turned.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WorldBox {
    /// Its middle.
    pub middle: Vec3,
    /// From its own axes to the world.
    pub turn: Turn,
    /// Full width, depth and height. Zero in any direction: the thing is not there.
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
    /// Base and world-space goals shared by the transform and skeletal readers.
    pub pose: Pose,
    /// The box, or why only the card knows it.
    space: Result<WorldBox, Error>,
}

impl ObjectState {
    /// Where it is. A solid object is followed in flight. A thing of many pieces or points has
    /// the box it is built up to, at every moment; its pieces are not asked.
    ///
    /// `operator.no_cpu_version`: an operator of the film moves this solid object, so its place is
    /// known only on the card. From a `stop` or `strike` after it on, the place is known again.
    /// `operator.not_baked`: it is simulated at this tick, and its place lies in the stored result.
    pub fn space(&self) -> Result<WorldBox, Error> {
        self.space.clone()
    }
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

thread_local! {
    static VIEW_CAMERA: std::cell::Cell<Option<Camera>> = const { std::cell::Cell::new(None) };
}

/// Overrides the camera for viewport draws on this thread. The source shot keys stay available
/// through `camera_at` and no object, track or shutter state changes.
pub fn with_view_camera<T>(camera: Camera, draw: impl FnOnce() -> T) -> T {
    struct Restore(Option<Camera>);
    impl Drop for Restore {
        fn drop(&mut self) { VIEW_CAMERA.set(self.0); }
    }
    let _restore = Restore(VIEW_CAMERA.replace(Some(camera)));
    draw()
}

pub fn check_view_camera(camera: &Camera) -> Result<(), Error> {
    if let Some(message) = check_camera(camera) {
        return Err(Error::new(Failure::Refused, "scene.bad_camera", message,
            "give a finite position, target and lens without a vertical view"));
    }
    Ok(())
}

/// World pose of a keyframed object at one moment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectPose {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub scale: Vec3,
}

/// Evaluates an object's keyframe motion at `tick`, returning `None` if it has no `keys`.
/// Uses the same smooth monotone PCHIP spline as camera paths, with per-key `corner` and
/// per-stretch `ease`.
pub fn object_pose_at(
    scene: &Scene,
    object: &Object,
    strikes: &Strikes,
    tick: Tick,
) -> Result<Option<ObjectPose>, Error> {
    require_legacy(scene)?;
    authored_key_at(object, strikes, tick)
}

/// Reads the authored spline when editing keys. Use Film::pose_at for the rendered body.
pub fn authored_key_at(
    object: &Object,
    strikes: &Strikes,
    tick: Tick,
) -> Result<Option<ObjectPose>, Error> {
    if object.keys.is_empty() {
        return Ok(None);
    }
    let of = format!("{}.keys", object.name);
    let mut keys: Vec<(Tick, Ease, bool, [f64; 9])> = Vec::with_capacity(object.keys.len());
    for key in &object.keys {
        let at = key.at.resolve(strikes)?;
        if let Some((before, ..)) = keys.last()
            && at <= *before
        {
            return Err(key_order(&of, at, *before));
        }
        let pos = key.pos.unwrap_or(object.at);
        let yaw = key.yaw.unwrap_or(object.yaw);
        let pitch = key.pitch.unwrap_or(object.pitch);
        let roll = key.roll.unwrap_or(object.roll);
        let scale = key.scale.unwrap_or([1.0, 1.0, 1.0]);
        keys.push((
            at,
            key.ease,
            key.corner,
            [
                f64::from(pos[0]),
                f64::from(pos[1]),
                f64::from(pos[2]),
                f64::from(yaw),
                f64::from(pitch),
                f64::from(roll),
                f64::from(scale[0]),
                f64::from(scale[1]),
                f64::from(scale[2]),
            ],
        ));
    }
    let v = eval_camera_keys(ShotPath::Spline, &keys, tick)?;
    Ok(Some(ObjectPose {
        pos: [v[0] as f32, v[1] as f32, v[2] as f32],
        yaw: v[3] as f32,
        pitch: v[4] as f32,
        roll: v[5] as f32,
        scale: [
            (v[6] as f32).max(1e-4),
            (v[7] as f32).max(1e-4),
            (v[8] as f32).max(1e-4),
        ],
    }))
}

pub fn camera_at(scene: &Scene, strikes: &Strikes, tick: Tick) -> Result<Camera, Error> {
    evaluate_camera(shot_at(scene, strikes, tick)?.0, strikes, tick)
}

fn evaluate_camera(shot: &Shot, strikes: &Strikes, tick: Tick) -> Result<Camera, Error> {
    let of = camera_of(&shot.name);
    let mut keys: Vec<(Tick, Ease, bool, [f64; 11])> = Vec::with_capacity(shot.camera.len());
    for key in &shot.camera {
        let at = key.at.resolve(strikes)?;
        if let Some((before, ..)) = keys.last()
            && at <= *before
        {
            return Err(key_order(&of, at, *before));
        }
        keys.push((at, key.ease, key.corner, camera_to_array(&key.camera)));
    }
    let camera = array_to_camera(eval_camera_keys(shot.path, &keys, tick)?);
    // Each key is good, and still the way between two may lead through the target.
    if let Some(fault) = check_camera(&camera) {
        return Err(Error::new(
            Failure::Refused,
            "scene.bad_camera",
            format!("{of} at tick {}: {fault}", tick.0),
            "add a key, so that the camera goes around its target",
        ));
    }
    Ok(camera)
}

fn view_camera(shot: &Shot, strikes: &Strikes, tick: Tick) -> Result<Camera, Error> {
    VIEW_CAMERA.get().map_or_else(|| evaluate_camera(shot, strikes, tick), Ok)
}

/// The state of the film at a tick. The same question always has the same answer; no other
/// tick is looked at. A place that only the card knows is no error here, but in
/// [`ObjectState::space`].
pub fn state_at(scene: &Scene, strikes: &Strikes, tick: Tick) -> Result<FrameState, Error> {
    require_legacy(scene)?;
    let (shot, shot_end) = shot_at(scene, strikes, tick)?;
    frame_at(scene, strikes, tick, shot, shot_end, None)
}

fn require_legacy(scene: &Scene) -> Result<(), Error> {
    if !scene.acts.is_empty() || !scene.scripts.is_empty() {
        return Err(missing("the scene requires a finished performance"));
    }
    Ok(())
}

impl Film<'_> {
    /// Evaluates a body's base and goals at a tick, without looking at any earlier frame.
    pub fn pose_at(&self, object: &Object, tick: Tick) -> Result<Pose, Error> {
        let strikes = &self.time.strikes;
        if self.rows.is_none() && self.scene.acts.is_empty() && self.scene.scripts.is_empty() {
            return pose_on(object, strikes, tick, None, &[]);
        }
        let (shot, end) = self.shot_at(tick)?;
        pose_on(object, strikes, tick, self.performed(shot, tick, end)?, &self.scene.acts)
    }

    fn shot_at(&self, tick: Tick) -> Result<(&Shot, Tick), Error> {
        match shot_at(self.scene, &self.time.strikes, tick) {
            Err(error) if self.rows.is_some() && error.code == "clock.outside" => {
                let rows = self.rows.expect("checked for performance");
                if let Some(shot) = self.scene.shots.last()
                    && rows.shots.get(&shot.name).is_some_and(|window| window.end.is_none() && tick >= window.first)
                {
                    return Ok((shot, Tick(i64::from(i32::MAX) + 1)));
                }
                Err(crate::rows::outside(tick))
            }
            result => result,
        }
    }

    /// Camera, objects and named channels from the same film tick.
    pub fn state_at(&self, tick: Tick) -> Result<FrameState, Error> {
        if self.rows.is_none() && self.scene.acts.is_empty() && self.scene.scripts.is_empty() {
            return state_at(self.scene, &self.time.strikes, tick);
        }
        let (shot, end) = self.shot_at(tick)?;
        frame_at(self.scene, &self.time.strikes, tick, shot, end, self.performed(shot, tick, end)?)
    }

    /// Refreshes a state from the same film in place.
    pub fn update_state_at(&self, tick: Tick, state: &mut FrameState) -> Result<(), Error> {
        if self.rows.is_none() && self.scene.acts.is_empty() && self.scene.scripts.is_empty() {
            return update_state_at(self.scene, &self.time.strikes, tick, state);
        }
        let (shot, end) = self.shot_at(tick)?;
        let rows = self.performed(shot, tick, end)?;
        let camera = view_camera(shot, &self.time.strikes, tick)?;
        fill_frame(self.scene, &self.time.strikes, tick, (shot, end, camera), rows, state)

    }
}

fn frame_at(
    scene: &Scene, strikes: &Strikes, tick: Tick, shot: &Shot, shot_end: Tick,
    rows: Option<(&Performed, Rows)>,
) -> Result<FrameState, Error> {
    let camera = view_camera(shot, strikes, tick)?;
    let mut state = FrameState {
        tick,
        shot: shot.name.clone(),
        shot_end,
        shutter: shot.shutter,
        camera,
        objects: Vec::with_capacity(scene.objects.len()),
        values: Default::default(),
    };
    fill_frame(scene, strikes, tick, (shot, shot_end, camera), rows, &mut state)?;
    Ok(state)
}

fn fill_frame(
    scene: &Scene,
    strikes: &Strikes,
    tick: Tick,
    (shot, shot_end, camera): (&Shot, Tick, Camera),
    rows: Option<(&Performed, Rows)>,
    state: &mut FrameState,
) -> Result<(), Error> {
    let cut = state.shot != shot.name;
    for (index, object) in scene.objects.iter().enumerate() {
        let slot = state.objects.get_mut(index);
        if rows.is_none() && slot.as_ref().is_some_and(|slot| {
            !cut && slot.pose.goals.is_empty()
        }) && scene.acts.is_empty() && is_static_rest_object(object) {
            continue;
        }
        let pose = pose_on(object, strikes, tick, rows, &scene.acts)?;
        let space = space_with_pose(object, strikes, tick, &pose)?;
        if let Some(slot) = slot {
            slot.pose = pose;
            slot.space = space;
        } else {
            state.objects.push(ObjectState { name: object.name.clone(), id: object.id(), pose, space });
        }
    }
    if cut {
        state.values.retain(|name, _| scene.tracks.contains_key(name)
            || rows.is_some_and(|(shot, _)| shot.channels.contains_key(name)));
    }
    for (name, track) in &scene.tracks {
        if let [only] = track.keys.as_slice() {
            if !state.values.contains_key(name) {
                only.at.resolve(strikes)?;
                state.values.insert(name.clone(), only.value);
            }
            continue;
        }
        let keys = track.keys.iter().map(|key| (&key.at, key.ease, [f64::from(key.value)]));
        let keys = in_order(&track_of(name), keys, strikes)?;
        let value = eval_keys(&keys, tick)?[0] as f32;
        if let Some(slot) = state.values.get_mut(name) {
            *slot = value;
        } else {
            state.values.insert(name.clone(), value);
        }
    }
    if let Some((performed, indices)) = rows {
        performed.add_channels(indices, &mut state.values)?;
    }
    state.tick = tick;
    if cut {
        state.shot = shot.name.clone();
    }
    state.shot_end = shot_end;
    state.shutter = shot.shutter;
    state.camera = camera;
    Ok(())
}

/// Updates an existing [`FrameState`] (previously returned by [`state_at`] for the same `scene`
/// and `strikes`) in place for a new `tick`.
///
/// Produces a state bit-identical to [`state_at`] while skipping re-evaluation and heap cloning
/// of constant 1-key tracks and static objects with no operators.
pub fn update_state_at(
    scene: &Scene,
    strikes: &Strikes,
    tick: Tick,
    state: &mut FrameState,
) -> Result<(), Error> {
    require_legacy(scene)?;
    let (shot, shot_end) = shot_at(scene, strikes, tick)?;
    let camera = view_camera(shot, strikes, tick)?;
    fill_frame(scene, strikes, tick, (shot, shot_end, camera), None, state)
}

/// `true` when `space_at` is guaranteed constant (`Ok(own)`) for every tick.
pub(crate) fn is_static_rest_object(object: &Object) -> bool {
    if !object.keys.is_empty() {
        return false;
    }
    match &object.build {
        Build::Solid { extra, operators }
        | Build::Letters { extra, operators, .. }
        | Build::Mesh { extra, operators, .. }
        | Build::Field { shape: Some(_), extra, operators, .. } => {
            operators.nodes.is_empty() && extra.columns.is_empty()
        }
        _ => true,
    }
}

/// Does the camera rest at this moment: between two equal keys, after a key that holds, and outside the first and last
/// key? It follows from the keys and the moment alone.
pub fn camera_rests(scene: &Scene, strikes: &Strikes, state: &FrameState) -> bool {
    if VIEW_CAMERA.get().is_some() { return false; }
    let shot = scene.shots.iter().find(|s| s.name == state.shot);
    let Some(shot) = shot else { return false };
    let begun = |key: &CameraKey| {
        let at = key.at.resolve(strikes);
        at.is_ok_and(|at| at <= state.tick)
    };
    let next = shot.camera.partition_point(begun);
    let (Some(from), Some(to)) = (next.checked_sub(1), shot.camera.get(next)) else {
        return true;
    };
    let from = &shot.camera[from];
    from.ease == Ease::Hold || from.camera == to.camera
}

/// All strikes and cuts of the film as a sorted, deduplicated list of plain `i64` ticks
/// (48,000 per second) in the form `rendom-check` (`allowed_event_ticks: &[i64]`) takes.
///
/// Includes every strike in `time.strikes` within `[0, time.end]`, every shot boundary strictly
/// inside `(0, time.end)`, and every `Ease::Hold` step transition on tracks or cameras.
pub fn event_ticks(scene: &Scene, time: &FilmTime) -> Result<Vec<i64>, Error> {
    let mut ticks = BTreeSet::new();
    for tick in time.strikes.0.values() {
        if tick.0 >= 0 && tick.0 <= time.end.0 {
            ticks.insert(tick.0);
        }
    }
    for shot in &scene.shots {
        let from = shot.from.resolve(&time.strikes)?;
        let to = shot.to.resolve(&time.strikes)?;
        if from.0 > 0 && from.0 < time.end.0 {
            ticks.insert(from.0);
        }
        if to.0 > 0 && to.0 < time.end.0 {
            ticks.insert(to.0);
        }
        for pair in shot.camera.windows(2) {
            if pair[0].ease == Ease::Hold && pair[0].camera != pair[1].camera {
                let at = pair[1].at.resolve(&time.strikes)?;
                if at.0 > 0 && at.0 < time.end.0 {
                    ticks.insert(at.0);
                }
            }
        }
    }
    for track in scene.tracks.values() {
        for pair in track.keys.windows(2) {
            if pair[0].ease == Ease::Hold && pair[0].value != pair[1].value {
                let at = pair[1].at.resolve(&time.strikes)?;
                if at.0 > 0 && at.0 < time.end.0 {
                    ticks.insert(at.0);
                }
            }
        }
    }
    for object in &scene.objects {
        for pair in object.keys.windows(2) {
            if pair[0].ease == Ease::Hold && pair[0] != pair[1] {
                let at = pair[1].at.resolve(&time.strikes)?;
                if at.0 > 0 && at.0 < time.end.0 {
                    ticks.insert(at.0);
                }
            }
        }
    }
    Ok(ticks.into_iter().collect())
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

pub(crate) fn wake_solid(object: &Object) -> bool {
    matches!(&object.build, Build::Solid { .. } | Build::Letters { .. } | Build::Mesh { .. } |
        Build::Field { shape: Some(_), .. })
}

pub(crate) fn shelter_solid(object: &Object) -> bool {
    wake_solid(object) && is_static_rest_object(object)
}

/// Objects whose scene motion contributes to the wind and its render identity.
pub fn wake_objects(scene: &Scene) -> impl Iterator<Item = &Object> {
    let wind = scene.wind.as_ref().map(|wind| wind.settings());
    scene.objects.iter().filter(move |object| {
        wind.as_ref().is_some_and(|settings| settings.sources.iter().any(|source| {
            match source {
                WindSource::Wake { object: names, .. } => names.names().iter().any(|name| object.name.as_str() == name),
                WindSource::Shelter { object: name } => object.name.as_str() == name,
                _ => false,
            }
        }))
    })
}

/// Resolve named wake motion using the same boxes as the scene. The resulting
/// samples are reused by the CPU and card for arbitrary time queries.
pub fn wind_field(scene: &Scene, strikes: &Strikes) -> Result<Option<WindField>, Error> {
    require_legacy(scene)?;
    wind_on(scene, strikes, None)
}

impl Film<'_> {
    /// Resolve named wake motion from the same poses used for drawing.
    pub fn wind_field(&self) -> Result<Option<WindField>, Error> {
        if self.rows.is_none() && self.scene.acts.is_empty() && self.scene.scripts.is_empty() {
            return wind_field(self.scene, &self.time.strikes);
        }
        wind_on(self.scene, &self.time.strikes, Some(*self))
    }
}

fn wind_on(scene: &Scene, strikes: &Strikes, film: Option<Film<'_>>) -> Result<Option<WindField>, Error> {
    let Some(wind) = &scene.wind else { return Ok(None) };
    let settings = wind.settings();
    let err = |message: String| Error::new(
        Failure::Refused, "wind.wake", message,
        "name a solid scene object moved by an engine motion operator",
    );
    let shelters = settings.sources.iter().filter_map(|source| match source {
        WindSource::Shelter { object } => Some(object),
        _ => None,
    }).map(|name| {
        let object = scene.object(name).filter(|object| shelter_solid(object) && !film.is_some_and(|film| film.can_lead(object)))
            .ok_or_else(|| err(format!("wind shelter {name:?} needs a stationary solid")))?;
        let own = space_at(object, strikes, Tick(0))??;
        let half = own.corners().into_iter().fold([0.0_f32; 3], |half, corner| {
            std::array::from_fn(|i| half[i].max((corner[i] - own.middle[i]).abs()))
        });
        Ok((own.middle, half.map(|axis| axis.max(0.01))))
    }).collect::<Result<Vec<_>, Error>>()?;
    let mut tracks = Vec::new();
    let names = settings.sources.iter().flat_map(|source| match source {
        WindSource::Wake { object, .. } => object.names(),
        _ => &[],
    });
    let mut end = None;
    for name in names {
        let object = scene.objects.iter().find(|object| object.name.as_str() == name)
            .ok_or_else(|| err(format!("wind wake object {name:?} does not exist")))?;
        if !wake_solid(object) {
            return Err(err(format!("wind wake object {name:?} needs one moving solid")));
        }
        let performed = film.filter(|film| film.can_lead(object));
        if is_static_rest_object(object) && performed.is_none() {
            tracks.push(WakeTrack::new(0.0, 1.0, vec![(object.at, object.body()); 2], object.yaw));
            continue;
        }
        let end = match end {
            Some(end) => end,
            None => {
                let last = scene.shots.iter().try_fold(Tick(0), |end, shot| {
                    shot.to.resolve(strikes).map(|to| end.max(to))
                })?;
                end = Some(last);
                last
            }
        };
        let step = 800_i64.max(end.0.div_euclid(216_000) + 1);
        let count = end.0.max(0).div_euclid(step) + 2;
        let mut boxes = Vec::with_capacity(count as usize);
        for row in 0..count {
            let tick = Tick(row * step);
            let at = if let Some(film) = performed {
                let mut held = None;
                for shot in &scene.shots {
                    let from = shot.from.resolve(strikes)?;
                    let last = shot.to.resolve(strikes)? - Tick(1);
                    if tick <= last {
                        held = Some(tick.max(from));
                        break;
                    }
                    held = Some(last);
                }
                let tick = held.unwrap_or(tick);
                space_with_pose(object, strikes, tick, &film.pose_at(object, tick)?)??
            } else {
                space_at(object, strikes, tick)??
            };
            boxes.push((at.middle, at.size));
        }
        tracks.push(WakeTrack::new(0.0, Tick(step).seconds() as f32, boxes, object.yaw));
    }
    WindField::with_objects(settings, tracks, shelters).map(Some).map_err(|fault| err(fault.into()))
}

/// The inner error is the answer that only the card knows the place.
fn space_at(
    object: &Object,
    strikes: &Strikes,
    tick: Tick,
) -> Result<Result<WorldBox, Error>, Error> {
    space_with_pose(object, strikes, tick, &pose_on(object, strikes, tick, None, &[])?)
}

fn pose_on(
    object: &Object, strikes: &Strikes, tick: Tick, rows: Option<(&Performed, Rows)>, acts: &[crate::Act],
) -> Result<Pose, Error> {
    let mut pose = match rows {
        Some((performed, indices)) => performed.pose_at_tick(object, indices, tick)?,
        None => Pose::default(),
    };
    if !acts.is_empty() && let Build::Mesh { ik, .. } = &object.build {
        for target in ik {
            let mut first = None::<Tick>;
            for act in acts.iter().filter(|act| {
                act.who == object.name
                    && matches!(act.deed, crate::Deed::LookAt { .. })
                    && act.deed.leads_limb(&target.name)
            }) {
                let start = act.from.resolve(strikes)?;
                first = Some(first.map_or(start, |known| known.min(start)));
            }
            match first {
                Some(first) if tick < first => {
                    pose.goals.retain(|goal| goal.limb != target.name);
                }
                Some(_) if !pose.goals.iter().any(|goal| goal.limb == target.name) => {
                    pose.goals.push(crate::LimbGoal {
                        limb: target.name.clone(),
                        target: target.target,
                        pole: target.pole,
                        turn: None,
                        weight: 0.0,
                    });
                }
                _ => {}
            }
        }
    }
    if pose.base.is_some() {
        return Ok(pose);
    }
    if let Some(key) = authored_key_at(object, strikes, tick)? {
        pose.base = Some(Base {
            place: key.pos,
            turn: crate::scene::turn_from_angles(key.yaw, key.pitch, key.roll),
            scale: key.scale,
            clips: Default::default(),
        });
    } else if is_static_rest_object(object) {
        pose.base = Some(Base {
            place: object.at,
            turn: object.turn(),
            scale: [1.0; 3],
            clips: Default::default(),
        });
    }
    Ok(pose)
}

pub(crate) fn draft_body_at(
    object: &Object, strikes: &Strikes, tick: Tick, base: Option<Base>,
) -> Result<ObjectState, Error> {
    let pose = match base {
        Some(base) => Pose { base: Some(base), goals: Vec::new() },
        None => pose_on(object, strikes, tick, None, &[])?,
    };
    let space = space_with_pose(object, strikes, tick, &pose).and_then(|space| space);
    Ok(ObjectState { name: object.name.clone(), id: object.id(), pose, space })
}

fn space_with_pose(
    object: &Object, strikes: &Strikes, tick: Tick, pose: &Pose,
) -> Result<Result<WorldBox, Error>, Error> {
    if let Some(base) = pose.base {
        let body = object.body();
        return Ok(Ok(WorldBox {
            middle: base.place,
            turn: base.turn,
            size: std::array::from_fn(|axis| body[axis] * base.scale[axis]),
        }));
    }
    let own = WorldBox {
        middle: object.at,
        turn: object.turn(),
        size: object.body(),
    };
    let (Build::Solid { .. } | Build::Letters { .. } | Build::Mesh { .. } | Build::Field { shape: Some(_), .. }) = object.build
    else {
        return Ok(Ok(own));
    };
    if is_static_rest_object(object) {
        return Ok(Ok(own));
    }
    let (table, graph) = object.pieces().expect("a solid object has one piece");
    let engine = known_operators();
    let films = |node: &&Node| !engine.iter().any(|known| known.name == node.operator);
    if let Some(node) = graph.nodes.iter().find(films) {
        // Whatever the film's operator did, a stop or strike after it ends exactly at rest.
        if Motion::new(&table, graph, strikes)?.landed(tick, tick) > 0 {
            return Ok(Ok(own));
        }
        return Ok(Err(Error::new(
            Failure::Engine,
            "operator.no_cpu_version",
            format!(
                "\"{}\" is moved by the film's operator \"{}\"; its place at tick {} is known only on the card",
                object.name, node.operator, tick.0
            ),
            "ask for a moment after a stop or strike has ended this motion, or draw the frame",
        )));
    }
    let rest = table.pieces(object.id())?[0];
    let now = match pieces_at(&table, object.id(), graph, strikes, tick) {
        // its place is in the store of the simulation, which this function does not read
        Err(error) if error.code == "operator.not_baked" => return Ok(Err(error)),
        now => now?[0],
    };
    Ok(Ok(WorldBox {
        middle: rest.middle(&now),
        turn: now.turn,
        size: now.size,
    }))
}

/// Keys with their finished ticks. They must stand in the order of time.
fn in_order<'a, const N: usize>(
    of: &str,
    keys: impl Iterator<Item = (&'a When, Ease, [f64; N])>,
    strikes: &Strikes,
) -> Result<Vec<(Tick, Ease, [f64; N])>, Error> {
    let mut all: Vec<(Tick, Ease, [f64; N])> = Vec::new();
    for (at, ease, value) in keys {
        let tick = at.resolve(strikes)?;
        if let Some((before, ..)) = all.last()
            && tick <= *before
        {
            return Err(key_order(of, tick, *before));
        }
        all.push((tick, ease, value));
    }
    Ok(all)
}

fn camera_to_array(c: &Camera) -> [f64; 11] {
    [
        f64::from(c.pos[0]),
        f64::from(c.pos[1]),
        f64::from(c.pos[2]),
        f64::from(c.target[0]),
        f64::from(c.target[1]),
        f64::from(c.target[2]),
        f64::from(c.vfov),
        f64::from(c.focus),
        f64::from(c.aperture),
        f64::from(c.shift[0]),
        f64::from(c.shift[1]),
    ]
}

fn array_to_camera(a: [f64; 11]) -> Camera {
    Camera {
        pos: [a[0] as f32, a[1] as f32, a[2] as f32],
        target: [a[3] as f32, a[4] as f32, a[5] as f32],
        vfov: a[6] as f32,
        focus: a[7] as f32,
        aperture: a[8] as f32,
        shift: [a[9] as f32, a[10] as f32],
    }
}

/// Evaluates camera keys with shot-level path shape (`Line` or `Spline`), per-key `corner`, and
/// per-stretch speed `ease`.
fn eval_camera_keys<const N: usize>(
    path: ShotPath,
    keys: &[(Tick, Ease, bool, [f64; N])],
    tick: Tick,
) -> Result<[f64; N], Error> {
    if keys.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "scene.no_keys",
            "a track or camera has no keys",
            "give it at least one key",
        ));
    }
    if keys.len() == 1 || tick < keys[0].0 {
        return Ok(keys[0].3);
    }
    let mut i = 0usize;
    while i + 1 < keys.len() && keys[i + 1].0 <= tick {
        i += 1;
    }
    if i + 1 == keys.len() || keys[i].0 == tick {
        return Ok(keys[i].3);
    }

    let (t0, ease, _, v0) = keys[i];
    let (t1, _, _, v1) = keys[i + 1];
    let u = (tick - t0).0 as f64 / (t1 - t0).0 as f64;
    if ease == Ease::Hold {
        return Ok(v0);
    }
    let shaped = match ease {
        Ease::Line | Ease::Spline => u,
        Ease::Smooth => u * u * (3.0 - 2.0 * u),
        Ease::In => u * u,
        Ease::Out => {
            let r = 1.0 - u;
            1.0 - r * r
        }
        Ease::Hold => unreachable!(),
    };

    let use_spline = path == ShotPath::Spline || ease == Ease::Spline;
    if !use_spline {
        return Ok(std::array::from_fn(|c| v0[c] + (v1[c] - v0[c]) * shaped));
    }
    Ok(eval_pchip_camera_segment(keys, i, shaped, path == ShotPath::Spline))
}

/// Evaluates camera segment `(i, i + 1)` at parameter `u in (0, 1)` using monotone cubic Hermite
/// interpolation (Fritsch-Carlson / Fritsch-Butland PCHIP) over the maximal contiguous spline run
/// containing `i`, breaking at `Ease::Hold` stretches or any interior key with `corner == true`.
fn eval_pchip_camera_segment<const N: usize>(
    keys: &[(Tick, Ease, bool, [f64; N])],
    i: usize,
    u: f64,
    shot_spline: bool,
) -> [f64; N] {
    let seg_is_spline = |seg: usize| {
        if shot_spline {
            keys[seg].1 != Ease::Hold
        } else {
            keys[seg].1 == Ease::Spline
        }
    };
    let mut start = i;
    while start > 0
        && !keys[start].2
        && seg_is_spline(start - 1)
        && keys[start - 1].0 < keys[start].0
    {
        start -= 1;
    }
    let mut end = i + 1;
    while end + 1 < keys.len()
        && !keys[end].2
        && seg_is_spline(end)
        && keys[end].0 < keys[end + 1].0
    {
        end += 1;
    }

    let run_len = end - start + 1;
    let h_i = (keys[i + 1].0 - keys[i].0).seconds();
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;

    let seg_h = |k: usize| (keys[k + 1].0 - keys[k].0).seconds();
    let seg_d = |k: usize, c: usize| (keys[k + 1].3[c] - keys[k].3[c]) / seg_h(k);

    let slope = |k: usize, c: usize| -> f64 {
        if run_len == 2 {
            return seg_d(start, c);
        }
        if k == start {
            let h0 = seg_h(start);
            let h1 = seg_h(start + 1);
            let d0 = seg_d(start, c);
            let d1 = seg_d(start + 1, c);
            let m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
            clamp_endpoint_slope(m, d0)
        } else if k == end {
            let h0 = seg_h(end - 1);
            let h1 = seg_h(end - 2);
            let d0 = seg_d(end - 1, c);
            let d1 = seg_d(end - 2, c);
            let m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
            clamp_endpoint_slope(m, d0)
        } else {
            let h_prev = seg_h(k - 1);
            let h_next = seg_h(k);
            let d_prev = seg_d(k - 1, c);
            let d_next = seg_d(k, c);
            if d_prev * d_next <= 0.0 {
                0.0
            } else {
                let w1 = 2.0 * h_next + h_prev;
                let w2 = h_next + 2.0 * h_prev;
                (w1 + w2) / (w1 / d_prev + w2 / d_next)
            }
        }
    };

    std::array::from_fn(|c| {
        let y0 = keys[i].3[c];
        let y1 = keys[i + 1].3[c];
        let m0 = slope(i, c);
        let m1 = slope(i + 1, c);
        let y = h00 * y0 + h10 * h_i * m0 + h01 * y1 + h11 * h_i * m1;
        y.clamp(y0.min(y1), y0.max(y1))
    })
}

/// Evaluates a list of time-ordered keys at `tick`.
///
/// Before the first and after the last key, the value holds steady. Between adjacent keys,
/// `Ease::Spline` evaluates a Fritsch-Butland monotone cubic Hermite (PCHIP) spline across the
/// contiguous spline run: position and velocity are continuous across interior keys, and the
/// curve never overshoots its keys.
fn eval_keys<const N: usize>(
    keys: &[(Tick, Ease, [f64; N])],
    tick: Tick,
) -> Result<[f64; N], Error> {
    if keys.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "scene.no_keys",
            "a track or camera has no keys",
            "give it at least one key",
        ));
    }
    if keys.len() == 1 || tick < keys[0].0 {
        return Ok(keys[0].2);
    }

    // Find the last key with `at <= tick`.
    let mut i = 0usize;
    while i + 1 < keys.len() && keys[i + 1].0 <= tick {
        i += 1;
    }
    if i + 1 == keys.len() || keys[i].0 == tick {
        return Ok(keys[i].2);
    }

    let (t0, ease, v0) = keys[i];
    let (t1, _, v1) = keys[i + 1];
    let u = (tick - t0).0 as f64 / (t1 - t0).0 as f64;

    let lerp = |s: f64| -> [f64; N] { std::array::from_fn(|c| v0[c] + (v1[c] - v0[c]) * s) };

    Ok(match ease {
        Ease::Hold => v0,
        Ease::Line => lerp(u),
        Ease::Smooth => lerp(u * u * (3.0 - 2.0 * u)),
        Ease::In => lerp(u * u),
        Ease::Out => {
            let r = 1.0 - u;
            lerp(1.0 - r * r)
        }
        Ease::Spline => eval_pchip_segment(keys, i, u),
    })
}

/// Evaluates segment `(i, i + 1)` at normalized parameter `u in (0, 1)` using monotone cubic
/// Hermite interpolation (Fritsch-Carlson / Fritsch-Butland PCHIP) over the maximal contiguous
/// run of `Ease::Spline` segments containing `i`.
fn eval_pchip_segment<const N: usize>(
    keys: &[(Tick, Ease, [f64; N])],
    i: usize,
    u: f64,
) -> [f64; N] {
    let mut start = i;
    while start > 0 && keys[start - 1].1 == Ease::Spline && keys[start - 1].0 < keys[start].0 {
        start -= 1;
    }
    let mut end = i + 1;
    while end + 1 < keys.len() && keys[end].1 == Ease::Spline && keys[end].0 < keys[end + 1].0 {
        end += 1;
    }

    let run_len = end - start + 1;
    let h_i = (keys[i + 1].0 - keys[i].0).seconds();
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;

    let seg_h = |k: usize| (keys[k + 1].0 - keys[k].0).seconds();
    let seg_d = |k: usize, c: usize| (keys[k + 1].2[c] - keys[k].2[c]) / seg_h(k);

    let slope = |k: usize, c: usize| -> f64 {
        if run_len == 2 {
            return seg_d(start, c);
        }
        if k == start {
            let h0 = seg_h(start);
            let h1 = seg_h(start + 1);
            let d0 = seg_d(start, c);
            let d1 = seg_d(start + 1, c);
            let m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
            clamp_endpoint_slope(m, d0)
        } else if k == end {
            let h0 = seg_h(end - 1);
            let h1 = seg_h(end - 2);
            let d0 = seg_d(end - 1, c);
            let d1 = seg_d(end - 2, c);
            let m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
            clamp_endpoint_slope(m, d0)
        } else {
            let h_prev = seg_h(k - 1);
            let h_next = seg_h(k);
            let d_prev = seg_d(k - 1, c);
            let d_next = seg_d(k, c);
            if d_prev * d_next <= 0.0 {
                0.0
            } else {
                let w1 = 2.0 * h_next + h_prev;
                let w2 = h_next + 2.0 * h_prev;
                (w1 + w2) / (w1 / d_prev + w2 / d_next)
            }
        }
    };

    std::array::from_fn(|c| {
        let y0 = keys[i].2[c];
        let y1 = keys[i + 1].2[c];
        let m0 = slope(i, c);
        let m1 = slope(i + 1, c);
        let y = h00 * y0 + h10 * h_i * m0 + h01 * y1 + h11 * h_i * m1;
        // Clamp against 1-ULP floating-point rounding at flat/monotone bounds.
        y.clamp(y0.min(y1), y0.max(y1))
    })
}

/// Clamps an endpoint slope so it shares the sign of `d` and stays within `[0, 3 * |d|]`,
/// guaranteeing strict monotonicity (no overshoot) on the endpoint Hermite segment.
fn clamp_endpoint_slope(m: f64, d: f64) -> f64 {
    if m * d <= 0.0 {
        0.0
    } else if m.abs() > 3.0 * d.abs() {
        3.0 * d
    } else {
        m
    }
}

impl FrameState {
    /// The state of an object by name.
    pub fn object(&self, name: &str) -> Option<&ObjectState> {
        self.objects
            .iter()
            .find(|object| object.name.as_str() == name)
    }

    /// The box along the world's axes around several objects: lowest and highest corner.
    /// Things that are not there do not count. `None` if nothing is left. An object whose place
    /// only the card knows is an error, as in [`ObjectState::space`].
    pub fn bounds<'a>(
        &self,
        names: impl IntoIterator<Item = &'a str>,
    ) -> Result<Option<[Vec3; 2]>, Error> {
        let mut bounds: Option<[Vec3; 2]> = None;
        for object in names.into_iter().filter_map(|name| self.object(name)) {
            let space = object.space()?;
            if space.size.iter().any(|size| *size <= 0.0) {
                continue;
            }
            for corner in space.corners() {
                let [low, high] = bounds.unwrap_or([corner; 2]);
                bounds = Some([
                    std::array::from_fn(|i| low[i].min(corner[i])),
                    std::array::from_fn(|i| high[i].max(corner[i])),
                ]);
            }
        }
        Ok(bounds)
    }
}
