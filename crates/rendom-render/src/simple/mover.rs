//! The movers of `rendom-motion`, one for each object, behind the border of a frame.

use crate::error::refused;
use crate::parts::{Film, Group, Moment, Mover, Pieces, World};
use crate::shaders::Shaders;
use rendom_core::{Error, Tick};
use rendom_gpu::Kernel;
use rendom_graph::Graph as Passes;
use rendom_motion::card;

struct Object {
    mover: card::Mover,
    kernel: Kernel,
    first: u32,
}

/// One mover for each object.
pub fn movers(
    shaders: &mut Shaders,
    world: &World,
    film: Film,
) -> Result<Vec<Box<dyn Mover>>, Error> {
    let groups = world.groups.iter();
    groups
        .map(|group| Ok(Box::new(object(shaders, group, film)?) as Box<dyn Mover>))
        .collect()
}

fn object(shaders: &mut Shaders, group: &Group, film: Film) -> Result<Object, Error> {
    let own = card::Film {
        operators: &film.scene.film.operators,
        folder: film.folder,
    };
    let mover = card::Mover::new(shaders.gpu(), &group.table, &group.graph, &own)?;
    // No look can read such a value yet. Better no picture than one where it is missing.
    if let Some(value) = mover.values().first() {
        return Err(refused(
            "render.not_there_yet",
            format!(
                "an operator writes \"{}\", which no look can read yet",
                value.name
            ),
            "write place, turn or size only",
        ));
    }
    Ok(Object {
        kernel: shaders.kernel(mover.source())?,
        mover,
        first: group.first,
    })
}

impl Mover for Object {
    fn record(&self, passes: &mut Passes, pieces: Pieces, moment: &Moment) -> Result<(), Error> {
        let to = card::Joined {
            rest: pieces.rest,
            now: pieces.now,
            rows: pieces.rows,
            first: self.first,
            values: &[],
        };
        let (strikes, tick) = (&moment.film.time.strikes, Tick(i64::from(moment.tick)));
        let rows = 0..self.mover.rows();
        self.mover
            .pass(passes, &self.kernel, &to, strikes, tick, rows)
    }
}
