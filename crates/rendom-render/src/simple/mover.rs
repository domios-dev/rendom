//! The movers of `rendom-motion`, one for each object, behind the border of a frame.

use crate::parts::{Film, Group, Moment, Mover, Pieces, World};
use crate::names::names;
use crate::shaders::Shaders;
use crate::simple::geometry::upload;
use bytemuck::Zeroable;
use crate::error::{of_card, refused};
use rendom_core::math::{add, rotate, rotate_back, sub, turn_after};
use rendom_core::{Error, PieceNow, PieceRest, Table, Tick};
use rendom_geometry::{Field, with_field};
use rendom_gpu::{Buffer, Kernel};
use rendom_graph::{BufferId, Graph as Passes};
use rendom_motion::card::{self, FieldNow};
use rendom_motion::card_air::{Air, At, inherits};
use rendom_motion::operator::Port;
use rendom_look::Numbers;
use rendom_motion::{Graph, Motion, Stored};
use std::collections::HashMap;
use std::sync::Arc;

struct Object {
    mover: card::Mover,
    air: Option<Arc<Air>>,
    kernel: Kernel,
    first: u32,
    still: Option<Tick>,
    simulated: Option<Simulated>,
    keyed: Option<Keyed>,
    /// The values behind the names of the film's field, if an operator asks it.
    numbers: Option<Numbers>,
}

/// What a keyframed object needs to move its pieces along its spline path each sample.
struct Keyed {
    pieces: KeyedPieces,
    kernel: Kernel,
}

struct KeyedPieces {
    object: rendom_scene::Object,
    object_index: usize,
    first: u32,
    rest: Vec<PieceRest>,
}

impl KeyedPieces {
    fn pose(&self, moment: &Moment<'_>, tick: Tick) -> Result<Option<rendom_scene::Base>, Error> {
        let state = moment.state.objects.get(self.object_index);
        let state = state.filter(|state| state.name == self.object.name)
            .or_else(|| moment.state.object(self.object.name.as_str()));
        match state {
            Some(object) => Ok(object.pose.base),
            None => Ok(moment.film.pose_at(&self.object, tick)?.base),
        }
    }

    fn rest_inverse(&self) -> [f32; 4] {
        let [x, y, z, w] = self.object.turn();
        [-x, -y, -z, w]
    }

    fn append(&self, output: &mut Vec<PieceNow>, pose: rendom_scene::Base) {
        let rest_at = self.object.at;
        let rest_turn = self.object.turn();
        let new_turn = pose.turn;
        let delta_turn = turn_after(new_turn, self.rest_inverse());
        output.extend(self.rest.iter().enumerate().map(|(idx, piece)| {
            let local = rotate_back(rest_turn, sub(piece.rest_place, rest_at));
            let scaled = [
                local[0] * pose.scale[0],
                local[1] * pose.scale[1],
                local[2] * pose.scale[2],
            ];
            PieceNow {
                place: add(pose.place, rotate(new_turn, scaled)),
                row: self.first + idx as u32,
                turn: turn_after(delta_turn, piece.rest_turn),
                size: [
                    piece.full_size[0] * pose.scale[0],
                    piece.full_size[1] * pose.scale[1],
                    piece.full_size[2] * pose.scale[2],
                ],
                at_rest: 0,
            }
        }));
    }
}

/// What an object needs once its pieces are simulated: then its places are read, not calculated.
struct Simulated {
    /// The last tick of the script.
    at: Tick,
    stored: Arc<dyn Stored>,
    table: Table,
    /// Without what only writes values: those are calculated on the card.
    graph: Graph,
    rest: Vec<PieceRest>,
    kernel: Kernel,
}

/// `Params` in `stored.slang`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Params {
    first: u32,
    count: u32,
}

/// One mover for each object.
pub fn movers(
    shaders: &mut Shaders,
    world: &World,
    film: Film,
) -> Result<Vec<Box<dyn Mover>>, Error> {
    let groups: Vec<&Group> = world
        .groups
        .iter()
        .filter(|group| group.hanging.is_none())
        .collect();
    let movers = movers_for(shaders, groups, film)?;
    Ok(movers.into_iter().map(|mover| Box::new(mover) as Box<dyn Mover>).collect())
}

fn movers_for(
    shaders: &mut Shaders,
    groups: Vec<&Group>,
    film: Film<'_>,
) -> Result<Vec<Object>, Error> {
    let air = if film.scene.wind.is_some()
        && groups
            .iter()
            .any(|group| group.graph.nodes.iter().any(inherits))
    {
        let field = film.wind_field()?.expect("scene wind");
        Some(Arc::new(Air::with_field(shaders.gpu(), field)?))
    } else {
        None
    };

    // Prepare all movers first and precompile every distinct mover/stored shader in one parallel wave.
    let mut prepared = Vec::with_capacity(groups.len());
    let mut ahead_sources = Vec::new();
    let stored_src = shaders.engine("stored.slang");
    let mut need_stored = false;
    for group in groups {
        let p = prepare_object(shaders, group, film, air.as_ref())?;
        if p.need_stored {
            need_stored = true;
        }
        ahead_sources.push(p.source.clone());
        prepared.push(p);
    }
    if need_stored {
        ahead_sources.push(stored_src.clone());
    }
    let refs: Vec<&rendom_shader::ShaderSource> = ahead_sources.iter().collect();
    shaders.ahead(&refs);

    prepared
        .into_iter()
        .map(|p| finish_object(shaders, p, &stored_src))
        .collect()
}

/// Fast keeps a complete initial pose and only records the groups that can write something new.
pub(crate) struct FastMovers {
    template: Option<Buffer>,
    keyed: Option<KeyedBatch>,
    copies: Option<CopyPoseBatch>,
    others: Vec<Object>,
    has_hanging: bool,
}

impl FastMovers {
    pub(crate) fn new(shaders: &mut Shaders, world: &World, film: Film<'_>) -> Result<Self, Error> {
        let objects: HashMap<_, _> = film.scene.objects.iter().enumerate()
            .map(|(index, object)| (object.id(), (index, object)))
            .collect();
        let earliest_tick = film.time.rate.frame_to_tick(0);
        let mut initial = None;
        let mut keyed = Vec::new();
        let mut others = Vec::new();
        let mut has_hanging = false;
        for group in &world.groups {
            if group.hanging.is_some() {
                has_hanging = true;
                continue;
            }
            let Some(&(object_index, object)) = objects.get(&group.object) else {
                others.push(group);
                continue;
            };
            if (group.copies && group.keyed)
                || !group.graph.nodes.is_empty()
                || !group.changes.is_empty()
                || group.stored.is_some()
                || group.still.is_some()
                || group.skinned
            {
                others.push(group);
                continue;
            }
            if group.keyed {
                // World::for_film asks Film::can_lead, which includes performed base rows.
                keyed.push(KeyedPieces {
                    object: object.clone(),
                    object_index,
                    first: group.first,
                    rest: group.table.pieces(group.object)?,
                });
                continue;
            }

            let first = group.first as usize;
            let end = first + group.table.rows() as usize;
            let rest = &world.at_hand[first..end];
            if rest.iter().any(|piece| i64::from(piece.birth) > earliest_tick.0) {
                others.push(group);
                continue;
            }
            let initial = initial.get_or_insert_with(|| vec![PieceNow::zeroed(); world.rows as usize]);
            for (offset, piece) in rest.iter().enumerate() {
                let row = first + offset;
                initial[row] = piece.resting(row as u32);
            }
        }

        let template = initial
            .map(|rows| shaders.gpu().upload("static pieces now", &rows).map_err(of_card))
            .transpose()?;
        let keyed = if keyed.is_empty() {
            None
        } else {
            Some(KeyedBatch {
                pieces: keyed,
                scratch: Vec::new(),
                kernel: shaders.kernel(&card::piece_pose_scatter())?,
            })
        };
        let (copies, others) = CopyPoseBatch::split(shaders, others, film)?;
        Ok(Self { template, keyed, copies, others, has_hanging })
    }

    pub(crate) fn now(&self, passes: &mut Passes, label: &str, rows: u32) -> BufferId {
        let template = self.template.as_ref().map(|template| passes.buffer(template));
        if let Some(template) = template
            && self.keyed.is_none()
            && self.copies.is_none()
            && self.others.is_empty()
            && !self.has_hanging
        {
            return template;
        }

        // Every mixed frame starts from the same data. The writable buffer is local to this graph.
        let now = passes.temp_buffer(label, size_of::<PieceNow>() as u64 * u64::from(rows));
        match template {
            Some(template) => passes.copy(template, now),
            None => passes.fill(now, 0),
        }
        now
    }

    pub(crate) fn record(
        &mut self,
        passes: &mut Passes,
        pieces: Pieces<'_>,
        moment: &Moment<'_>,
    ) -> Result<(), Error> {
        if let Some(keyed) = &mut self.keyed {
            keyed.record(passes, pieces.now, moment)?;
        }
        for mover in &self.others {
            mover.record(passes, pieces, moment)?;
        }
        if let Some(copies) = &mut self.copies {
            copies.record(passes, pieces, moment)?;
        }
        Ok(())
    }
}

/// One pose shared by a whole group. Its rest rows already live on the card.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit, Zeroable)]
struct CopyGroupPose {
    place: [f32; 3],
    end_row: u32,
    scale: [f32; 3],
    _pad0: u32,
    rest_place: [f32; 3],
    _pad1: u32,
    turn: [f32; 4],
    inverse_rest_turn: [f32; 4],
    delta_turn: [f32; 4],
}

impl CopyGroupPose {
    fn new(group: &KeyedPieces, pose: rendom_scene::Base, rows: u32) -> Self {
        let inverse_rest_turn = group.rest_inverse();
        Self {
            place: pose.place,
            end_row: group.first + rows,
            scale: pose.scale,
            _pad0: 0,
            rest_place: group.object.at,
            _pad1: 0,
            turn: pose.turn,
            inverse_rest_turn,
            delta_turn: turn_after(pose.turn, inverse_rest_turn),
        }
    }
}

const COPY_POSE_TILE: u32 = 256;

struct CopyPoseBatch {
    movers: Vec<Object>,
    tiles: Buffer,
    tile_count: u32,
    poses: Vec<CopyGroupPose>,
    kernel: Kernel,
}

impl CopyPoseBatch {
    fn split(
        shaders: &mut Shaders,
        groups: Vec<&Group>,
        film: Film<'_>,
    ) -> Result<(Option<Self>, Vec<Object>), Error> {
        let movers = movers_for(shaders, groups.clone(), film)?;
        let uses_batch = |(group, mover): &(&Group, &Object)| group.copies && mover.keyed.is_some();
        let count = groups.iter().copied().zip(&movers)
            .filter(uses_batch)
            .map(|(group, _)| group.table.rows().div_ceil(COPY_POSE_TILE as usize))
            .sum::<usize>();
        // Vulkan guarantees this many groups in X. Enormous batches retain the per-group path.
        if count == 0 || count > 65_535 {
            return Ok((None, movers));
        }

        let mut batched = Vec::new();
        let mut points = Vec::with_capacity(count);
        let mut individual = Vec::new();
        for (group, mut mover) in groups.into_iter().zip(movers) {
            if uses_batch(&(group, &mover)) {
                let group_index = batched.len() as u32;
                let end = group.first + group.table.rows() as u32;
                points.extend((group.first..end).step_by(COPY_POSE_TILE as usize)
                    .map(|row| [group_index, row]));
                // These movers use PieceRest on the card. They only need the row count here.
                mover.keyed.as_mut().expect("batched keyed mover").pieces.rest = Vec::new();
                batched.push(mover);
            } else {
                individual.push(mover);
            }
        }
        let batch = Self {
            poses: Vec::with_capacity(batched.len()),
            movers: batched,
            tiles: shaders.gpu().upload("keyed copy pose tiles", &points).map_err(of_card)?,
            tile_count: points.len() as u32,
            kernel: shaders.kernel(&card::copy_group_poses())?,
        };
        Ok((Some(batch), individual))
    }

    fn record(
        &mut self,
        passes: &mut Passes,
        pieces: Pieces<'_>,
        moment: &Moment<'_>,
    ) -> Result<(), Error> {
        self.poses.clear();
        for mover in &self.movers {
            // An unposed group records its original mover instead. Zero endRow keeps
            // the copy expansion out of that group's rows.
            let mut pose = CopyGroupPose::zeroed();
            mover.record_moment(passes, pieces, moment, Some(&mut pose))?;
            self.poses.push(pose);
        }
        let poses = upload(passes, "keyed copy group poses", &self.poses);
        let tiles = passes.buffer(&self.tiles);
        passes
            .pass("keyed copy groups", &self.kernel)
            .constants("tileCount", &[self.tile_count, 0, 0, 0])
            .read("tiles", tiles)
            .read("groups", poses)
            .read("rest", pieces.rest)
            .update("now", pieces.now)
            .threads([self.tile_count * COPY_POSE_TILE, 1, 1]);
        Ok(())
    }
}

struct KeyedBatch {
    pieces: Vec<KeyedPieces>,
    scratch: Vec<PieceNow>,
    kernel: Kernel,
}

impl KeyedBatch {
    fn record(
        &mut self,
        passes: &mut Passes,
        now: BufferId,
        moment: &Moment<'_>,
    ) -> Result<(), Error> {
        self.scratch.clear();
        let tick = Tick(i64::from(moment.tick));
        for group in &self.pieces {
            if let Some(pose) = group.pose(moment, tick)? {
                group.append(&mut self.scratch, pose);
            } else {
                // In a shot without a base pose, the empty graph still evaluates birth.
                self.scratch.extend(group.rest.iter().enumerate().map(|(offset, rest)| {
                    let mut piece = rest.resting(group.first + offset as u32);
                    if moment.tick < rest.birth {
                        piece.size = [0.0; 3];
                        piece.at_rest = u32::from(rest.full_size.map(f32::to_bits) == [0; 3]);
                    }
                    piece
                }));
            }
        }
        let count = self.scratch.len() as u32;
        let poses = upload(passes, "keyed piece poses", &self.scratch);
        passes
            .pass("keyed poses", &self.kernel)
            .constants("count", &[count, 0, 0, 0])
            .read("poses", poses)
            .update("now", now)
            .threads([count, 1, 1]);
        Ok(())
    }
}

struct PreparedObject {
    mover: card::Mover,
    air: Option<Arc<Air>>,
    source: rendom_shader::ShaderSource,
    first: u32,
    still: Option<Tick>,
    sim_info: Option<(Tick, Arc<dyn Stored>, Table, Graph, Vec<PieceRest>)>,
    keyed_info: Option<KeyedPieces>,
    numbers: Option<Numbers>,
    need_stored: bool,
}

fn prepare_object(
    shaders: &mut Shaders,
    group: &Group,
    film: Film,
    air: Option<&Arc<Air>>,
) -> Result<PreparedObject, Error> {
    let own = card::Film {
        operators: &film.scene.film.operators,
        folder: film.folder,
    };
    let mover = if air.is_some() && group.graph.nodes.iter().any(inherits) {
        card::Mover::new_windy(shaders.gpu(), &group.table, &group.graph, &own)?
    } else {
        card::Mover::new(shaders.gpu(), &group.table, &group.graph, &own)?
    };
    let air = air.filter(|_| mover.asks_wind()).cloned();
    let mut source = mover.source().clone();
    let mut numbers = None;
    if mover.asks_field() {
        let Some(file) = &film.scene.film.distance else {
            return Err(refused(
                "operator.no_field",
                "an operator has the shape \"film\", but the film has no distance field",
                "name its file under \"film\": {\"distance\": \"field.slang\"}, or take ball, box or floor",
            ));
        };
        let path = shaders.film_file(file)?;
        let names = names(film.scene, None, &path, film.folder)?;
        let field = Field {
            files: vec![("names.slang".into(), names.text.to_string())],
            ..Field::new(path)
        };
        numbers = Some(names.numbers);
        source = with_field(source, Some(&field)).map_err(of_card)?;
    }
    let at = mover.simulated_at(&film.time.strikes)?;
    let sim_info = match (at, &group.stored) {
        (Some(at), Some(stored)) => Some((
            at,
            stored.clone(),
            group.table.clone(),
            rendom_motion::simulate::moving(&group.graph, &film.scene.film.operators),
            group.table.pieces(group.object)?,
        )),
        // without its store the mover refuses every moment after `at`
        _ => None,
    };
    let keyed_info = match film
        .scene
        .objects
        .iter()
        .enumerate()
        .find(|(_, o)| o.id() == group.object && film.can_lead(o))
    {
        Some((object_index, object)) => Some(KeyedPieces {
            object: object.clone(),
            object_index,
            first: group.first,
            rest: group.table.pieces(group.object)?,
        }),
        None => None,
    };
    let need_stored = sim_info.is_some() || keyed_info.is_some();
    Ok(PreparedObject {
        mover,
        air,
        source,
        first: group.first,
        still: group.still,
        sim_info,
        keyed_info,
        numbers,
        need_stored,
    })
}

fn finish_object(
    shaders: &mut Shaders,
    p: PreparedObject,
    stored_src: &rendom_shader::ShaderSource,
) -> Result<Object, Error> {
    let simulated = match p.sim_info {
        Some((at, stored, table, graph, rest)) => Some(Simulated {
            at,
            stored,
            table,
            graph,
            rest,
            kernel: shaders.kernel(stored_src)?,
        }),
        None => None,
    };
    let keyed = match p.keyed_info {
        Some(pieces) => Some(Keyed {
            pieces,
            kernel: shaders.kernel(stored_src)?,
        }),
        None => None,
    };
    Ok(Object {
        kernel: shaders.kernel(&p.source)?,
        mover: p.mover,
        air: p.air,
        first: p.first,
        still: p.still,
        simulated,
        keyed,
        numbers: p.numbers,
    })
}

impl Mover for Object {
    fn record(&self, passes: &mut Passes, pieces: Pieces, moment: &Moment) -> Result<(), Error> {
        self.record_moment(passes, pieces, moment, None)
    }
}

impl Object {
    fn record_moment(
        &self,
        passes: &mut Passes,
        pieces: Pieces<'_>,
        moment: &Moment<'_>,
        copy_pose: Option<&mut CopyGroupPose>,
    ) -> Result<(), Error> {
        let ours = |port: &Port| {
            let mut all = pieces.values.iter();
            let found = all.find(|value| value.name == port.name && value.kind == port.kind);
            found.expect("every written value has a buffer").buffer
        };
        let values: Vec<BufferId> = self.mover.values().iter().map(ours).collect();
        let to = card::Joined {
            rest: pieces.rest,
            now: pieces.now,
            rows: pieces.rows,
            first: self.first,
            values: &values,
        };
        let (strikes, tick) = (&moment.film.time.strikes, Tick(i64::from(moment.tick)));
        let tick = self.still.map_or(tick, |still| tick.min(still));
        let mut field = || {
            self.numbers.as_ref().map(|numbers| FieldNow {
                frame: moment.frame,
                values: Some(upload(passes, "values", &numbers(moment.state, None))),
            })
        };
        let field = field();
        let move_rows = |passes: &mut Passes, values_only| {
            if let Some(air) = &self.air {
                let at = At { air, sources: air.sample(passes, tick), shot: tick..tick, bake: None };
                self.mover.pass_in_air(passes, &self.kernel, &to, strikes, tick, field, &at, None)
            } else if values_only {
                self.mover.values_pass(passes, &self.kernel, &to, strikes, tick, field)
            } else {
                self.mover.pass_in_field(passes, &self.kernel, &to, strikes, tick, 0..self.mover.rows(), field)
            }
        };
        if let Some(keyed) = &self.keyed {
            if !values.is_empty() {
                move_rows(passes, true)?;
            }
            if let Some(pose) = keyed.pieces.pose(moment, tick)? {
                if let Some(copy_pose) = copy_pose {
                    *copy_pose = CopyGroupPose::new(&keyed.pieces, pose, self.mover.rows());
                    return Ok(());
                }
                let mut now = Vec::new();
                keyed.pieces.append(&mut now, pose);
                let from = upload(passes, "keyed pieces", &now);
                let params = Params {
                    first: self.first,
                    count: now.len() as u32,
                };
                passes
                    .pass("read stored", &keyed.kernel)
                    .constants("params", &params)
                    .read("from", from)
                    .update("now", pieces.now)
                    .threads([params.count, 1, 1]);
                return Ok(());
            }
        }
        if let Some(own) = self.simulated.as_ref().filter(|own| tick > own.at) {
            // a stone that glows goes on cooling while it falls
            if !values.is_empty() {
                move_rows(passes, true)?;
            }
            let motion = Motion::new(&own.table, &own.graph, strikes)?;
            let mut now = motion.with_stored(Some(&*own.stored)).pieces(&own.rest, tick)?;
            now.iter_mut().for_each(|piece| piece.row += self.first);
            let from = upload(passes, "stored pieces", &now);
            let params = Params {
                first: self.first,
                count: now.len() as u32,
            };
            passes
                .pass("read stored", &own.kernel)
                .constants("params", &params)
                .read("from", from)
                .update("now", pieces.now)
                .threads([params.count, 1, 1]);
            return Ok(());
        }
        move_rows(passes, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Quality, Renderer};
    use rendom_core::FilmTime;
    use rendom_gpu::{Device, DeviceOptions};
    use rendom_graph::Runner;
    use rendom_scene::Scene;
    use serde_json::json;

    #[test]
    fn fast_poses_survive_seeks_and_match_the_cpu_copy_rows() {
        let gpu = Device::new(DeviceOptions {
            validation: std::env::var_os("RENDOM_VALIDATION").is_some_and(|v| v != "0"),
            ..DeviceOptions::default()
        }).unwrap();
        let folder = tempfile::tempdir().unwrap();
        let rows = 257;
        let points: Vec<_> = (0..rows).map(|i| [
            (i % 23) as f32 * 0.075 - 0.825,
            (i / 23) as f32 * 0.075 - 0.375,
            0.015,
        ]).collect();
        let births: Vec<_> = (0..rows).map(|i| if i % 3 == 0 { 48_000 } else { 0 }).collect();
        let scene = Scene::read("scene.json", &json!({
            "schema": "rendom.scene/1", "name": "fast_poses", "frame": [96, 72], "seed": 3,
            "looks": {
                "paint": {"kind": "material.plain", "values": {"colour": [0.6, 0.3, 0.1]}},
                "key": {"kind": "light.key", "values": {"direction": [-0.6, -0.8, 0.7]}}
            },
            "models": {"chip": [{
                "name": "stone", "class": "wall", "at": [0, 0, 0], "size": [0.04, 0.035, 0.03],
                "look": "paint"
            }]},
            "objects": [
                {"name": "still", "class": "wall", "size": [0.3, 0.3, 0.7], "at": [-0.8, 0.3, 0.35], "look": "paint"},
                {"name": "late", "class": "wall", "size": [0.2, 0.2, 0.5], "at": [0.8, 0.3, 0.25], "look": "paint",
                 "build": {"kind": "solid", "extra": {"birth": {"i32": [36000]}}}},
                {"name": "moving", "class": "wall", "size": [0.22, 0.2, 0.6], "at": [-0.4, -0.3, 0.3], "look": "paint",
                 "keys": [{"at": 0}, {"at": 0.5, "pos": [0, -0.3, 0.3], "ease": "hold"},
                          {"at": 1.3, "pos": [0, -0.3, 0.3]}, {"at": 2, "pos": [0.5, -0.3, 0.3]}]},
                {"name": "chips", "class": "wall", "size": [2, 1, 0.2], "at": [0, 0, 0.1], "yaw": 11, "look": "paint",
                 "keys": [{"at": 0}, {"at": 1.5, "pos": [0.1, 0.2, 0.3], "yaw": 37,
                           "pitch": 13, "roll": -15, "scale": [1.25, 0.7, 1.15]}],
                 "build": {"kind": "copies", "of": ["chip"], "table": {
                     "id": {"u32": (1..=rows).collect::<Vec<_>>()},
                     "rest_place": {"vec3": points}, "birth": {"i32": births}
                 }}}
            ],
            "shots": [{"name": "a", "from": 0, "to": 2.5, "shutter": 0,
                       "camera": [{"at": 0, "pos": [0,-5,1.9], "target": [0,0,0.3], "vfov": 38}]}]
        }).to_string()).unwrap();
        let time = FilmTime::read("time.json", r#"{"rate":[24,1],"end":120000,"strikes":{}}"#).unwrap();
        let film = Film { scene: &scene, time: &time, folder: folder.path(), rows: None };
        let quality = Quality { size: [96, 72], ..Quality::named(Quality::FAST).unwrap() };
        let mut used = Renderer::new(&gpu, film, &quality).unwrap();
        let mut shaders = Shaders::new(&gpu, folder.path());
        let world = World::for_film(&shaders, film).unwrap();
        let mut fast = FastMovers::new(&mut shaders, &world, film).unwrap();
        assert!(fast.template.is_some());
        assert_eq!(fast.copies.as_ref().unwrap().tile_count, 2);
        let reference = movers(&mut shaders, &world, film).unwrap();
        let mut runner = Runner::new(&gpu);

        for frame in [5, 28, 47, 5] {
            let tick = time.rate.frame_to_tick(i64::from(frame));
            let state = film.state_at(tick).unwrap();
            let moment = Moment { film, state: &state, tick: tick.0 as i32, frame, sample: 0, size: quality.size };
            let mut passes = Passes::new("compare poses");
            let rest = passes.buffer(&world.rest);
            let now = fast.now(&mut passes, "fast poses", world.rows);
            let old = passes.temp_buffer("cpu poses", size_of::<PieceNow>() as u64 * u64::from(world.rows));
            passes.fill(old, 0);
            let pieces = Pieces { rest, now, rows: world.rows, values: &[] };
            fast.record(&mut passes, pieces, &moment).unwrap();
            // The individual keyed mover uses KeyedPieces::append on the host.
            for mover in &reference {
                mover.record(&mut passes, Pieces { now: old, ..pieces }, &moment).unwrap();
            }
            let actual = passes.read_back(now);
            let expected = passes.read_back(old);
            let poses = runner.run(passes).unwrap();
            let actual = poses.values::<PieceNow>(actual).unwrap();
            let expected = poses.values::<PieceNow>(expected).unwrap();
            assert_eq!(actual.len(), expected.len());
            for (row, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(actual, expected, "pose row {row} differs in frame {frame}");
            }

            let picture = |renderer: &mut Renderer<'_>| {
                let started = renderer.start(frame).unwrap();
                renderer.finish(started).unwrap().picture
            };
            let mut fresh = Renderer::new(&gpu, film, &quality).unwrap();
            let (now, alone) = (picture(&mut used), picture(&mut fresh));
            assert_eq!(now.pixels().as_u8().unwrap(), alone.pixels().as_u8().unwrap(),
                "fresh Fast frame {frame} differs after seeks");
        }
    }
}
