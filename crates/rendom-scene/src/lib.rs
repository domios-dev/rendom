//! What a film consists of, as plain places, and its state at one moment.
//!
//! The scene knows nothing of the graphics card, of picture sizes, samples or files. It does
//! not depend on `rendom-render`, so nothing here can ask how well a frame is to be drawn.

mod check;
mod read;
pub mod scene;
pub mod state;
pub mod table_bin;
mod transform;

pub use check::{other_spelling, path_fault};
pub use read::{read_table_ref, shapes_twice};
pub use scene::{
    Build, CameraKey, Ease, End, FLAT, Film, Fit, Group, LayerFile, Look, Object, Picture, SCHEMA, Scene, Seen, Shot,
    Speed, OWN_COLOURS, TABLE_SCHEMA, TableFile, TableMaker, Track, TrackKey, own_colours,
};
pub use state::{FrameState, ObjectState, WorldBox, camera_rests, event_ticks, state_at};
pub use table_bin::{
    TABLE_ALIGN, TABLE_BIN_SCHEMA, TABLE_EXT, TABLE_HEADER_START, TABLE_MAGIC, TableColumnInfo,
    TableHeader,
};
