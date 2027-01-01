//! The movers of `rendom-motion`, one for each object, behind the border of a frame.

use crate::parts::{Film, Group, Moment, Mover, Pieces, World};
use crate::names::names;
use crate::shaders::Shaders;
use crate::simple::geometry::upload;
use crate::error::{of_card, refused};
use rendom_core::math::{add, rotate, rotate_back, sub, turn_after};
use rendom_core::{Error, PieceNow, PieceRest, Table, Tick};
use rendom_geometry::{Field, with_field};
use rendom_gpu::Kernel;
use rendom_graph::{BufferId, Graph as Passes};
use rendom_motion::card::{self, FieldNow};
use rendom_motion::card_air::{Air, At, inherits};
use rendom_motion::operator::Port;
use rendom_look::Numbers;
use rendom_motion::{Graph, Motion, Stored};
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
    object: rendom_scene::Object,
    rest: Vec<PieceRest>,
    kernel: Kernel,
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
    let air = if film.scene.wind.is_some()
        && groups
            .iter()
            .any(|group| group.graph.nodes.iter().any(inherits))
    {
        let field = rendom_scene::wind_field(film.scene, &film.time.strikes)?.expect("scene wind");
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
        .map(|p| Ok(Box::new(finish_object(shaders, p, &stored_src)?) as Box<dyn Mover>))
        .collect()
}

struct PreparedObject {
    mover: card::Mover,
    air: Option<Arc<Air>>,
    source: rendom_shader::ShaderSource,
    first: u32,
    still: Option<Tick>,
    sim_info: Option<(Tick, Arc<dyn Stored>, Table, Graph, Vec<PieceRest>)>,
    keyed_info: Option<(rendom_scene::Object, Vec<PieceRest>)>,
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
        .find(|o| o.id() == group.object && film.can_lead(o))
    {
        Some(obj) => Some((obj.clone(), group.table.pieces(group.object)?)),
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
        Some((object, rest)) => Some(Keyed {
            object,
            rest,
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
            let pose = match moment.state.object(keyed.object.name.as_str()) {
                Some(object) => object.pose.base,
                None => moment.film.pose_at(&keyed.object, tick)?.base,
            };
            if let Some(pose) = pose {
                let rest_at = keyed.object.at;
                let rest_turn = keyed.object.turn();
                let new_turn = pose.turn;
                let rest_turn_inv = [-rest_turn[0], -rest_turn[1], -rest_turn[2], rest_turn[3]];
                let delta_turn = turn_after(new_turn, rest_turn_inv);
                let now: Vec<PieceNow> = keyed
                    .rest
                    .iter()
                    .enumerate()
                    .map(|(idx, piece)| {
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
                    })
                    .collect();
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
