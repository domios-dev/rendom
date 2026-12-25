//! The operator `simulate`: the script up to its moment, stored places after it, never a guess.

mod common;

use common::*;
use rendom_core::{Error, Tick};
use rendom_motion::evaluate::engine_operators;
use rendom_motion::simulate::{before, fall};
use rendom_motion::{Motion, Places, Stored, pieces_at, stored_pieces_at};
use std::sync::Arc;

const AT: i64 = HIT;

fn falling() -> rendom_motion::Graph {
    graph(
        r#"[{"name": "wait", "operator": "hang", "set": {"at": 0, "rise": 0}},
            {"name": "crash", "operator": "simulate", "inputs": ["wait"], "set": {"at": "tower.hit", "grip": 0.8}}]"#,
    )
}

/// Every piece at a height that follows the tick, and still from `AT + 1000` on.
#[derive(Debug)]
struct Made(usize);

impl Stored for Made {
    fn places(&self, tick: Tick) -> Result<Arc<Places>, Error> {
        let height = (tick.0.min(AT + 1000)) as f32;
        Ok(Arc::new(Places {
            place: vec![[1.0, 2.0, height]; self.0],
            turn: vec![[0.0, 0.0, 0.0, 1.0]; self.0],
        }))
    }
}

#[test]
fn the_script_moves_the_pieces_up_to_the_moment_and_the_store_afterwards() {
    let (table, graph) = (pieces(50), falling());
    let ask =
        |tick, stored| stored_pieces_at(&table, object(), &graph, &strikes(), Tick(tick), stored);
    let script = pieces_at(&table, object(), &before(&graph), &strikes(), Tick(AT)).unwrap();
    assert_eq!(ask(AT, None).unwrap(), script);
    assert_eq!(ask(AT + 1, None).unwrap_err().code, "operator.not_baked");
    let after = ask(AT + 1, Some(&Made(50))).unwrap();
    assert!(
        after
            .iter()
            .all(|p| p.place == [1.0, 2.0, (AT + 1) as f32] && p.at_rest == 0)
    );
    assert!(after.iter().zip(&script).all(|(a, b)| a.size == b.size));
    assert_eq!(
        ask(AT + 1, Some(&Made(49))).unwrap_err().code,
        "operator.stored_rows"
    );
}

#[test]
fn a_fallen_piece_never_counts_as_landed_but_a_still_pile_stands() {
    let (table, graph) = (pieces(50), falling());
    let graph = rendom_motion::Graph {
        nodes: vec![graph.nodes[1].clone()],
    };
    let graph = {
        let mut g = graph;
        g.nodes[0].inputs.clear();
        g
    };
    let rest = table.pieces(object()).unwrap();
    let motion = Motion::new(&table, &graph, &strikes()).unwrap();
    assert_eq!(motion.landed(Tick(0), Tick(AT)), 50);
    assert_eq!(motion.landed(Tick(0), Tick(AT + 1)), 0);
    let still = [Tick(AT + 1000), Tick(AT + 5000)];
    assert!(
        motion.standing(&rest, 0..50, &still).is_none(),
        "nobody knows without the store"
    );
    let made = Made(50);
    let motion = motion.with_stored(Some(&made));
    assert!(motion.standing(&rest, 0..50, &still).is_some());
    assert!(
        motion
            .standing(&rest, 0..50, &[Tick(AT + 10), Tick(AT + 20)])
            .is_none()
    );
}

#[test]
fn it_is_the_last_node_and_its_knobs_are_known() {
    let mut graph = falling();
    let knobs = fall(&graph, &strikes()).unwrap().unwrap();
    assert_eq!(
        (knobs.at, knobs.seconds, knobs.grip, knobs.bounce),
        (Tick(AT), Tick(0), 0.8, 0.1)
    );
    assert_eq!(fall(&before(&graph), &strikes()).unwrap(), None);
    let mut after = graph.nodes[0].clone();
    after.name = rendom_core::Name::new("again").unwrap();
    after.inputs = vec![graph.nodes[1].name.clone()];
    graph.nodes.push(after);
    let errors = graph.check(&engine_operators(), &pieces(5));
    assert_eq!(
        errors.iter().map(|e| e.code.as_str()).collect::<Vec<_>>(),
        ["operator.simulate_last"]
    );
}
