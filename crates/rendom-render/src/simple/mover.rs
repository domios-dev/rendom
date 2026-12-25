//! The movers of `rendom-motion`, one for each object, behind the border of a frame.

use crate::parts::{Film, Group, Moment, Mover, Pieces, World};
use crate::shaders::Shaders;
use rendom_core::{Error, Tick};
use rendom_gpu::Kernel;
use rendom_graph::{BufferId, Graph as Passes};
use rendom_motion::card;
use rendom_motion::operator::Port;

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
    Ok(Object {
        kernel: shaders.kernel(mover.source())?,
        mover,
        first: group.first,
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
        let rows = 0..self.mover.rows();
        self.mover
            .pass(passes, &self.kernel, &to, strikes, tick, rows)
    }
}
