//! The check of a scene looks at its tables and does not copy them. A file of its own, because it
//! counts all memory of the process.

use rendom_core::{Column, Table};
use rendom_scene::{Build, Scene};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;
static ASKED: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes on to the system's allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ASKED.fetch_add(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

#[test]
fn a_check_copies_no_table() {
    const ROWS: usize = 100_000;
    let file = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/first/scene.json"
    );
    let mut scene = Scene::load_file(file).unwrap();
    let mut size = 0;
    for object in &mut scene.objects {
        let vec3 = || Column::Vec3(vec![[1.0; 3]; ROWS]);
        let table = Table::default()
            .with("id", Column::U32((0..ROWS as u32).collect()))
            .with("rest_place", vec3())
            .with("start_place", vec3())
            .with("spin", vec3())
            .with("lift", Column::F32(vec![0.0; ROWS]))
            .with("arrive", Column::I32(vec![0; ROWS]));
        let table = match &object.build {
            Build::Pieces { .. } => table.with("full_size", vec3()),
            Build::Field => table.with("rest_radius", Column::F32(vec![1.0; ROWS])),
            _ => continue,
        };
        size = table.columns.values().map(|c| c.bytes().len()).sum();
        let operators = Default::default();
        object.build = match object.build {
            Build::Field => Build::Points { table, operators },
            _ => Build::Pieces {
                table,
                operators,
                shapes: vec![],
            },
        };
    }
    let before = ASKED.load(Ordering::Relaxed);
    assert_eq!(scene.check(), []);
    let asked = ASKED.load(Ordering::Relaxed) - before;
    // Two tables; the search for ids that are there twice needs a little.
    assert!(asked < size, "{asked} bytes for two tables of {size}");
}
