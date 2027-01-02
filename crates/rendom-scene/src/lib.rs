//! What a film consists of, as plain places, and its state at one moment.
//!
//! The scene knows nothing of the graphics card, of picture sizes, samples or files. It does
//! not depend on `rendom-render`, so nothing here can ask how well a frame is to be drawn.

mod check;
pub mod cloth;
pub mod hold;
mod performance;
pub use rendom_motion::wind;
mod read;
mod rows;
pub mod rope;
pub mod scene;
mod sound;
pub mod state;
pub mod table_bin;
mod transform;
mod writers;

pub use check::{other_spelling, path_fault};
pub use read::{OBJECT_RELATION_KEYS, keep_tables, read_table_ref, shapes_twice};
pub use performance::{Act, Base, BaseStep, Channel, ClipShare, DEFAULT_BODY_LEAD_DEG, DEFAULT_REAIM_LIMIT, DEFAULT_TOE_CLEARANCE_M, DEFAULT_TURN_RATE_DEG, Deed, DirectedAct, Draft, Event, Foot, Film, Goal, LimbGoal, MIN_CADENCE, Performance, PerformanceNotes, Performed, Pose, ROW_STEP, SceneId, Snapshot, WalkKnobs, act_strikes};
pub use sound::{Bus, FilledSound, Room, SOUND_KNOBS, Sound, SoundSettings, SoundStart, Under};
pub use writers::{Layer, WriterSpan, check_writers, is_foot};
pub use scene::{
    Build, CameraKey, Ease, BANDS, End, FLAT, Film as FilmHooks, Fit, Forest, Group, IkKind, IkSpace, IkTarget, LayerFile, LightMode, LightZone, Look, MOST_BANDS, Object, ObjectKey, Picture, RetargetSpec, RigLink, SCHEMA, Scene, Script, ScriptFile, Seen, Shot, ShotPath,
    Speed, TABLE_SCHEMA, TableFile, TableMaker, Track, TrackKey, OWN_COLOURS, own_colours, turn_from_angles, waits_for_script,
};
pub use state::{FrameState, ObjectPose, ObjectState, WorldBox, authored_key_at, camera_at, camera_rests, check_view_camera, event_ticks, object_pose_at, state_at, update_state_at, wake_objects, wind_field, with_view_camera};
pub use table_bin::{
    TABLE_ALIGN, TABLE_BIN_SCHEMA, TABLE_EXT, TABLE_HEADER_START, TABLE_MAGIC, TableColumnInfo,
    TableHeader,
};
