//! Moves pieces on the card: at rest, or by one `arrival`.

use crate::error::{of_card, refused};
use crate::parts::{Film, Group, Moment, Mover, Pieces, World};
use crate::shaders::Shaders;
use rendom_core::{Column, Error};
use rendom_gpu::{Buffer, Kernel};
use rendom_graph::Graph as Passes;
use rendom_motion::arrival::Arrival;

/// The columns of the table that the operator reads, under their names in the shader.
const COLUMNS: [&str; 4] = ["start_place", "spin", "lift", "arrive"];

struct Simple {
    kernel: Kernel,
    first: u32,
    count: u32,
    /// Parameters and columns of the arrival.
    arrival: Option<(Arrival, Vec<Buffer>)>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Rows {
    first: u32,
    count: u32,
    tick: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Flight {
    rows: Rows,
    with: Arrival,
}

/// One mover for each object.
pub fn movers(
    shaders: &mut Shaders,
    world: &World,
    film: Film,
) -> Result<Vec<Box<dyn Mover>>, Error> {
    let groups = world.groups.iter();
    groups
        .map(|group| Ok(Box::new(mover(shaders, group, film)?) as Box<dyn Mover>))
        .collect()
}

fn mover(shaders: &mut Shaders, group: &Group, film: Film) -> Result<Simple, Error> {
    let arrival = match group.graph.nodes.as_slice() {
        [] => None,
        [node] if node.operator.as_str() == "arrival" => {
            let columns = COLUMNS.iter().map(|name| {
                // The scene has been checked: the columns are there and have their type.
                let column = group.table.column(name).map_or(&[][..], Column::bytes);
                shaders.gpu().upload(name, column).map_err(of_card)
            });
            let columns = columns.collect::<Result<_, _>>()?;
            Some((Arrival::of(node, &film.time.strikes)?, columns))
        }
        nodes => {
            return Err(refused(
                "render.no_mover",
                format!(
                    "\"{}\" cannot be calculated on the card yet",
                    nodes[nodes.len() - 1].name
                ),
                "use one arrival, or no operator",
            ));
        }
    };
    let source = shaders.engine("move.slang");
    let source = source.define("ARRIVAL", u32::from(arrival.is_some()));
    Ok(Simple {
        kernel: shaders.kernel(&source)?,
        first: group.first,
        count: group.table.rows() as u32,
        arrival,
    })
}

impl Mover for Simple {
    fn record(&self, passes: &mut Passes, pieces: Pieces, moment: &Moment) -> Result<(), Error> {
        let rows = Rows {
            first: self.first,
            count: self.count,
            tick: moment.tick,
        };
        let with = self.arrival.as_ref();
        let columns: Vec<_> = with
            .iter()
            .flat_map(|(_, columns)| columns)
            .map(|column| passes.buffer(column))
            .collect();
        let pass = passes
            .pass("move", &self.kernel)
            .read("rest", pieces.rest)
            .update("now", pieces.now);
        let pass = match with {
            None => pass.constants("params", &rows),
            Some((with, _)) => pass.constants("params", &Flight { rows, with: *with }),
        };
        COLUMNS
            .iter()
            .zip(columns)
            .fold(pass, |pass, (name, column)| pass.read(name, column))
            .threads([self.count, 1, 1]);
        Ok(())
    }
}
