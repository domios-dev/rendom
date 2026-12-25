//! What it costs to make very many elements: scatter and fracture, on the processor, once before the film.
//!
//! `cargo run --release -p rendom-motion --example makers`
use rendom_core::{Column, ObjectId, Table};
use rendom_motion::field::Field;
use rendom_motion::fracture::{Fracture, Way, fracture};
use rendom_motion::scatter::{Amount, Scatter, on_field, on_pieces};
use std::time::Instant;

/// A wall of cubes of 1 m.
fn wall(count: usize) -> Table {
    let side = (count as f64).sqrt().ceil() as usize;
    let place = |i: usize| [(i % side) as f32, 0.0, (i / side) as f32 + 0.5];
    Table::default()
        .with("id", Column::U32((0..count as u32).collect()))
        .with("rest_place", Column::Vec3((0..count).map(place).collect()))
        .with("full_size", Column::Vec3(vec![[1.0; 3]; count]))
}

fn say(what: &str, table: &Table, start: Instant) {
    let bytes: usize = table.columns.values().map(|column| column.bytes().len()).sum();
    println!(
        "{what}: {} elements, {:.2} s, table {:.1} MB",
        table.rows(),
        start.elapsed().as_secs_f64(),
        bytes as f64 / 1e6
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for count in [100_000, 1_000_000] {
        let how = Scatter {
            amount: Amount::Count(count),
            ..Scatter::default()
        };
        let start = Instant::now();
        let ball = Field::Ball([0.0; 3], 10.0);
        say("scatter on a ball", &on_field(&mut ball.clone(), [-11.0; 3], [11.0; 3], &how)?, start);
        let still = wall(count / 100).pieces(ObjectId::NONE)?;
        let start = Instant::now();
        say("scatter on pieces", &on_pieces(&still, (&[], &[]), &[], &how)?, start);
        for way in [Way::Blocks, Way::Bodies] {
            // about 27 parts of each cube
            let table = wall(count / 27);
            let how = Fracture {
                way,
                grain: 1.0 / 3.0,
                ..Fracture::default()
            };
            let start = Instant::now();
            let broken = fracture(&table, &[], ObjectId::NONE, &how, &|_| true)?;
            say(&format!("fracture into {way:?}"), &broken.table, start);
            let faces: usize = broken.shapes.iter().map(|shape| shape.faces.len()).sum();
            println!("    {} shapes, {:.1} MB of faces", broken.shapes.len(), faces as f64 * 16e-6);
        }
    }
    Ok(())
}
