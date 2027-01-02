//! Multi-author ("Together") off-thread engine for the play window.
//!
//! Keeps ALL disk I/O, `SceneStore` locking, file watching, crash-recovery draft writes,
//! and multi-megabyte JSON manipulation strictly off the window thread so the UI loop never
//! stalls during drags, saves, external edits, or lock contention.

use super::edit::{self, Action};
use crate::commands::shown;
use crate::commands::watch::Files;
use crate::commands::words::of_store;
use rendom_core::Error;
use rendom_store::{
    FieldChange, KeptRemoved, LegacySidecarNotice, LiveEdits, MutateOptions, NoopHook,
    OWNER_AUTHOR, OverlayOutcome, SceneOp, SceneStore, SupersededEdit, apply_field_change,
    current_time_ms, parse_batch_text,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

const OPTS: MutateOptions = MutateOptions {
    dry_run: false,
    expect_rev: None,
};
const WATCH_POLL: Duration = Duration::from_millis(35);

/// Summary of an external author's change for arrival outlines and notices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ExternalChange {
    pub rev: u64,
    pub by: String,
    pub entity: String,
    pub summary: String,
}

/// Lightweight, window-thread-safe snapshot of the owner's edit state (~200 B, zero JSON).
#[derive(Clone, Default)]
pub(super) struct OwnerView {
    pub dirty: bool,
    pub can_undo: bool,
    pub can_redo: bool,
    pub saving: bool,
    pub author: String,
    pub base_rev: u64,
    pub rev: u64,
    pub steps_len: usize,
    pub superseded: Vec<SupersededEdit>,
    pub kept_removed: Vec<KeptRemoved>,
    pub legacy_notice: Option<LegacySidecarNotice>,
    pub edits: Arc<LiveEdits>,
}

/// Camera key editability precomputed off-thread from raw scene JSON so clicking or dragging
/// camera keys never reads `scene.json` on the window thread.
#[derive(Clone, Debug, Default)]
pub(super) struct ShotCameraSlots {
    shots: BTreeMap<String, ShotSlotKind>,
}

#[derive(Clone, Debug)]
enum ShotSlotKind {
    Array { wants: Vec<bool> },
    Single { want: bool },
    None,
}

impl ShotCameraSlots {
    pub fn from_value(source: &Value) -> Self {
        let mut shots = BTreeMap::new();
        if let Some(arr) = source.get("shots").and_then(Value::as_array) {
            for shot in arr {
                let Some(name) = shot.get("name").and_then(Value::as_str) else {
                    continue;
                };
                let kind = match shot.get("camera") {
                    Some(Value::Array(keys)) => ShotSlotKind::Array {
                        wants: keys.iter().map(|k| k.get("want").is_some()).collect(),
                    },
                    Some(Value::Object(obj)) => ShotSlotKind::Single {
                        want: obj.contains_key("want"),
                    },
                    _ => ShotSlotKind::None,
                };
                shots.insert(name.to_owned(), kind);
            }
        }
        Self { shots }
    }

    pub fn resolve(&self, shot_name: &str, key_index: usize) -> Result<Option<usize>, Error> {
        let kind = self
            .shots
            .get(shot_name)
            .ok_or_else(|| edit::refused(format!("No shot named {shot_name}")))?;
        match kind {
            ShotSlotKind::Array { wants } => {
                let want = wants.get(key_index).copied().ok_or_else(|| {
                    edit::refused(format!("Shot {shot_name} has no camera key {key_index}"))
                })?;
                if want {
                    return Err(edit::refused(
                        "This camera key is solved from want; author pos and target to edit it",
                    ));
                }
                Ok(Some(key_index))
            }
            ShotSlotKind::Single { want } => {
                if *want {
                    return Err(edit::refused(
                        "This shot camera is solved from want; author camera keys to edit its path",
                    ));
                }
                if key_index != 0 {
                    return Err(edit::refused(format!(
                        "Shot {shot_name} has only one camera key"
                    )));
                }
                Ok(None)
            }
            ShotSlotKind::None => Err(edit::refused(format!(
                "Shot {shot_name} has no editable camera keys"
            ))),
        }
    }
}

/// Asynchronous reply delivered back to the window thread (polled via `try_recv`, < 0.01 ms).
pub(super) enum TogetherEvent {
    /// Coalesced drag preview ready to hand to the render reload worker.
    PreviewReady {
        view: OwnerView,
        preview_edits: Arc<LiveEdits>,
        scene_json: Arc<Value>,
        required_edit: Option<String>,
    },
    /// Interactive edit / undo / redo / reclaim / apply-legacy completed off-thread.
    Updated {
        view: OwnerView,
        scene_json: Arc<Value>,
        reload: bool,
        required_edit: Option<String>,
        notice: Option<String>,
        choice_override: Option<Option<Arc<str>>>,
        control_id: Option<u64>,
    },
    /// Background save into `SceneStore` as `"owner"` finished.
    Saved {
        view: OwnerView,
        rev: u64,
        noop: bool,
        notice: String,
        control_id: Option<u64>,
    },
    /// Lightweight UI state update (e.g. superseded dismissed).
    StateOnly {
        view: OwnerView,
        control_id: Option<u64>,
    },
    /// One or more watched files changed externally on disk.
    ExternalReload {
        view: OwnerView,
        scene_json: Option<Arc<Value>>,
        changed_files: Vec<String>,
        #[allow(dead_code)]
        arrived: Vec<ExternalChange>,
    },
    /// An off-thread edit or save failed without blocking the window thread.
    Failed {
        view: OwnerView,
        is_save: bool,
        error: Error,
        control_id: Option<u64>,
    },
}

struct PreviewSlot {
    chosen: Option<String>,
    action: Action,
    required_edit: Option<String>,
}

enum WorkerCmd {
    Apply {
        chosen: Option<String>,
        action: Action,
        required_edit: Option<String>,
        notice: Option<String>,
        choice_override: Option<Option<Arc<str>>>,
        control_id: Option<u64>,
    },
    Save {
        control_id: Option<u64>,
    },
    Reclaim {
        field: Option<String>,
        control_id: Option<u64>,
    },
    DismissSuperseded {
        field: Option<String>,
        control_id: Option<u64>,
    },
    ApplyLegacy {
        control_id: Option<u64>,
    },
    FollowShaders(Vec<PathBuf>),
    DropJson(Arc<Value>),
    #[cfg(test)]
    Sync(mpsc::Sender<()>),
    Shutdown,
}

enum SaveOutcome {
    Ok {
        committed_edits: LiveEdits,
        rev: u64,
        noop: bool,
        notice: String,
        control_id: Option<u64>,
    },
    Err {
        error: Error,
        control_id: Option<u64>,
    },
}

/// Off-thread coordinator owning `OwnerSession`, file watching, draft auto-saving, and
/// non-blocking `SceneStore` saves (even under lock contention).
pub(super) struct TogetherWorker {
    tx: mpsc::Sender<WorkerCmd>,
    preview_mailbox: Arc<Mutex<Option<PreviewSlot>>>,
    rx: mpsc::Receiver<TogetherEvent>,
    pub view: OwnerView,
    thread: Option<thread::JoinHandle<Result<(), Error>>>,
}

impl TogetherWorker {
    /// Open the initial scene state (once at startup before the window loop begins) and spawn
    /// the background worker thread.
    pub fn start(
        scene_path: PathBuf,
        time_path: Option<PathBuf>,
    ) -> Result<(Self, Option<Arc<Value>>), Error> {
        let session = OwnerSession::open(&scene_path)?;
        let initial_view = session.view(false);
        let initial_json = (!session.overlaid_scene.is_null())
            .then(|| Arc::new(session.overlaid_scene.clone()));

        let (tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let (ev_tx, ev_rx) = mpsc::channel::<TogetherEvent>();
        let preview_mailbox: Arc<Mutex<Option<PreviewSlot>>> = Arc::new(Mutex::new(None));
        let preview_box = Arc::clone(&preview_mailbox);

        let handle = thread::Builder::new()
            .name("play together worker".into())
            .spawn(move || worker_loop(scene_path, time_path, session, cmd_rx, preview_box, ev_tx))
            .map_err(|e| {
                Error::new(
                    rendom_core::Failure::Engine,
                    "play.together",
                    format!("could not start together worker: {e}"),
                    "reopen play",
                )
            })?;

        Ok((
            Self {
                tx,
                preview_mailbox,
                rx: ev_rx,
                view: initial_view,
                thread: Some(handle),
            },
            initial_json,
        ))
    }

    /// Coalesced non-blocking drag preview (overwrites any unconsumed preview slot; < 0.01 ms).
    pub fn queue_preview(
        &self,
        chosen: Option<String>,
        action: Action,
        required_edit: Option<String>,
    ) {
        if let Ok(mut slot) = self.preview_mailbox.lock() {
            *slot = Some(PreviewSlot {
                chosen,
                action,
                required_edit,
            });
        }
    }

    /// Clear any unconsumed drag preview when a drag finishes or cancels.
    pub fn clear_preview(&self) {
        if let Ok(mut slot) = self.preview_mailbox.lock() {
            *slot = None;
        }
    }

    /// Queue an edit / undo / redo action off-thread (returns immediately; < 0.01 ms).
    pub fn send_action(
        &self,
        chosen: Option<String>,
        action: Action,
        required_edit: Option<String>,
        notice: Option<String>,
        choice_override: Option<Option<Arc<str>>>,
        control_id: Option<u64>,
    ) {
        if matches!(action, Action::Save) {
            self.send_save(control_id);
            return;
        }
        let _ = self.tx.send(WorkerCmd::Apply {
            chosen,
            action,
            required_edit,
            notice,
            choice_override,
            control_id,
        });
    }

    /// Queue a background commit into `SceneStore` as `"owner"` (< 0.01 ms on window thread).
    pub fn send_save(&self, control_id: Option<u64>) {
        let _ = self.tx.send(WorkerCmd::Save { control_id });
    }

    /// One-click "Mine again" off-thread (< 0.01 ms on window thread).
    pub fn send_reclaim(&self, field: Option<String>, control_id: Option<u64>) {
        let _ = self.tx.send(WorkerCmd::Reclaim { field, control_id });
    }

    /// Dismiss superseded banner off-thread (< 0.01 ms on window thread).
    pub fn send_dismiss_superseded(&self, field: Option<String>, control_id: Option<u64>) {
        let _ = self.tx.send(WorkerCmd::DismissSuperseded { field, control_id });
    }

    /// Explicitly apply an unapplied legacy `rendom.edits/1` file off-thread (< 0.01 ms).
    pub fn send_apply_legacy(&self, control_id: Option<u64>) {
        let _ = self.tx.send(WorkerCmd::ApplyLegacy { control_id });
    }

    /// Tell the off-thread watcher to follow newly compiled film shaders.
    pub fn follow_shaders(&self, shaders: Vec<PathBuf>) {
        let _ = self.tx.send(WorkerCmd::FollowShaders(shaders));
    }

    /// Hand an old `Arc<Value>` scene snapshot back to the worker thread so freeing a
    /// multi-megabyte JSON tree never stalls the window thread.
    pub fn recycle_json(&self, old: Option<Arc<Value>>) {
        if let Some(json) = old {
            let _ = self.tx.send(WorkerCmd::DropJson(json));
        }
    }

    /// Non-blocking drain of all ready replies from the background worker (< 0.01 ms).
    pub fn drain_events(&mut self) -> Vec<TogetherEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.rx.try_recv() {
            match &ev {
                TogetherEvent::PreviewReady { view, .. }
                | TogetherEvent::Updated { view, .. }
                | TogetherEvent::Saved { view, .. }
                | TogetherEvent::StateOnly { view, .. }
                | TogetherEvent::ExternalReload { view, .. }
                | TogetherEvent::Failed { view, .. } => {
                    self.view = view.clone();
                }
            }
            out.push(ev);
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn sync(&self) {
        let (tx, rx) = mpsc::channel();
        if self.tx.send(WorkerCmd::Sync(tx)).is_ok() {
            let _ = rx.recv();
        }
    }
}

impl Drop for TogetherWorker {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

impl TogetherWorker {
    pub fn finish(&mut self) -> Result<(), Error> {
        let _ = self.tx.send(WorkerCmd::Shutdown);
        if let Some(handle) = self.thread.take() {
            handle.join().map_err(|_| super::player::shutdown_error("The scene writer panicked"))??;
        }
        Ok(())
    }
}

fn worker_loop(
    scene_path: PathBuf,
    time_path: Option<PathBuf>,
    mut session: OwnerSession,
    cmd_rx: mpsc::Receiver<WorkerCmd>,
    preview_mailbox: Arc<Mutex<Option<PreviewSlot>>>,
    ev_tx: mpsc::Sender<TogetherEvent>,
) -> Result<(), Error> {
    let mut files = Files::for_film(&scene_path, time_path.as_deref(), &[]);
    let mut shaders: Vec<PathBuf> = Vec::new();
    let mut last_watch = Instant::now();
    let mut save_rx: Option<mpsc::Receiver<SaveOutcome>> = None;
    let mut closing = false;
    let mut write_error = None;

    loop {
        // 1. Check if a background Save thread has completed (never blocks drag/watch!).
        if let Some(rx) = &save_rx {
            let outcome = if closing {
                rx.recv().map_err(|_| mpsc::TryRecvError::Disconnected)
            } else {
                rx.try_recv()
            };
            match outcome {
                Ok(SaveOutcome::Ok {
                    committed_edits,
                    rev,
                    noop,
                    notice,
                    control_id,
                }) => {
                    save_rx = None;
                    if !noop || committed_edits.legacy_notice.is_none() {
                        session.accept_commit(&committed_edits, rev);
                    }
                    // ONLY worker_loop owns NAME.edits.json: if the owner finished another step
                    // while Save was running in the background, keep/refresh the draft on disk
                    // instead of deleting it!
                    if session.edits.dirty() {
                        if let Err(error) = session.edits.save_draft_sidecar(&scene_path) {
                            write_error = Some(super::player::shutdown_error(error));
                        }
                    } else if !noop || committed_edits.legacy_notice.is_none() {
                        session.edits.remove_draft_sidecar_if_safe(&scene_path);
                    }
                    if !noop {
                        let _ = session.sync_with_disk(&scene_path);
                        files = Files::for_film(&scene_path, time_path.as_deref(), &shaders);
                    }
                    let _ = ev_tx.send(TogetherEvent::Saved {
                        view: session.view(false),
                        rev,
                        noop,
                        notice,
                        control_id,
                    });
                }
                Ok(SaveOutcome::Err { error, control_id }) => {
                    save_rx = None;
                    write_error = Some(error.clone());
                    let _ = ev_tx.send(TogetherEvent::Failed {
                        view: session.view(false),
                        is_save: true,
                        error,
                        control_id,
                    });
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    save_rx = None;
                    write_error = Some(super::player::shutdown_error("The scene save worker stopped unexpectedly"));
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        if closing {
            break;
        }

        // 2. Process coalesced drag preview immediately (keeps mouse dragging instant!).
        let pending_preview = preview_mailbox
            .lock()
            .ok()
            .and_then(|mut slot| slot.take());
        if let Some(req) = pending_preview.filter(|_| !super::play_stop_requested()) {
            match session.preview_fast(&scene_path, req.chosen.as_deref(), &req.action) {
                Ok((preview_edits, preview_scene)) => {
                    let _ = ev_tx.send(TogetherEvent::PreviewReady {
                        view: session.view(save_rx.is_some()),
                        preview_edits: Arc::new(preview_edits),
                        scene_json: Arc::new(preview_scene),
                        required_edit: req.required_edit,
                    });
                }
                Err(error) => {
                    let _ = ev_tx.send(TogetherEvent::Failed {
                        view: session.view(save_rx.is_some()),
                        is_save: false,
                        error,
                        control_id: None,
                    });
                }
            }
        }

        // 3. Receive next command with a short timeout so file-watching & previews stay lively.
        match cmd_rx.recv_timeout(Duration::from_millis(8)) {
            Ok(WorkerCmd::Shutdown) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                closing = true;
                continue;
            }
            Ok(WorkerCmd::FollowShaders(next_shaders)) => {
                shaders = next_shaders;
                files.follow_shaders(&shaders);
            }
            Ok(WorkerCmd::DropJson(old)) => {
                drop(old);
            }
            #[cfg(test)]
            Ok(WorkerCmd::Sync(done)) => {
                let _ = done.send(());
            }
            Ok(WorkerCmd::Save { control_id }) => {
                if save_rx.is_some() {
                    let _ = ev_tx.send(TogetherEvent::Failed {
                        view: session.view(true),
                        is_save: true,
                        error: edit::refused("Save is already in progress"),
                        control_id,
                    });
                    continue;
                }
                let path_clone = scene_path.clone();
                let mut edits_clone = session.edits.clone();
                let (stx, srx) = mpsc::channel();
                save_rx = Some(srx);
                let _ = thread::Builder::new()
                    .name("play scene save".into())
                    .spawn(move || {
                        let store = SceneStore::open(&path_clone);
                        let outcome = match edits_clone
                            .commit_to_store_keeping_draft(&store, &OPTS, &NoopHook)
                        {
                            Ok(res) => {
                                let notice = if res.noop {
                                    if edits_clone.legacy_notice.is_some() {
                                        "Nothing to save (old edits file kept untouched)".into()
                                    } else {
                                        "Already saved".into()
                                    }
                                } else if !res.superseded.is_empty() {
                                    let first = &res.superseded[0];
                                    let entity = first
                                        .field
                                        .split('.')
                                        .next()
                                        .unwrap_or(&first.field);
                                    format!(
                                        "Saved rev {} to scene as owner (replaced {}'s edit on {})",
                                        res.rev, first.previous_by, entity
                                    )
                                } else {
                                    format!("Saved rev {} to scene as owner", res.rev)
                                };
                                SaveOutcome::Ok {
                                    committed_edits: edits_clone,
                                    rev: res.rev,
                                    noop: res.noop,
                                    notice,
                                    control_id,
                                }
                            }
                            Err(error) => SaveOutcome::Err {
                                error: of_store(error),
                                control_id,
                            },
                        };
                        let _ = stx.send(outcome);
                    });
            }
            Ok(WorkerCmd::Apply {
                chosen,
                action,
                required_edit,
                notice,
                choice_override,
                control_id,
            }) => match session.apply_action(&scene_path, chosen.as_deref(), &action) {
                Ok(changed) => {
                    if changed {
                        if let Err(error) = session.edits.save_draft_sidecar(&scene_path) {
                        write_error = Some(super::player::shutdown_error(error));
                    }
                    }
                    let _ = ev_tx.send(TogetherEvent::Updated {
                        view: session.view(save_rx.is_some()),
                        scene_json: Arc::new(session.overlaid_scene.clone()),
                        reload: changed,
                        required_edit,
                        notice,
                        choice_override,
                        control_id,
                    });
                }
                Err(error) => {
                    let _ = ev_tx.send(TogetherEvent::Failed {
                        view: session.view(save_rx.is_some()),
                        is_save: false,
                        error,
                        control_id,
                    });
                }
            },
            Ok(WorkerCmd::Reclaim { field, control_id }) => {
                let changed = session.reclaim(&scene_path, field.as_deref());
                if changed {
                    if let Err(error) = session.edits.save_draft_sidecar(&scene_path) {
                        write_error = Some(super::player::shutdown_error(error));
                    }
                }
                let _ = ev_tx.send(TogetherEvent::Updated {
                    view: session.view(save_rx.is_some()),
                    scene_json: Arc::new(session.overlaid_scene.clone()),
                    reload: changed,
                    required_edit: None,
                    notice: changed.then(|| "Restored your value".into()),
                    choice_override: None,
                    control_id,
                });
            }
            Ok(WorkerCmd::DismissSuperseded { field, control_id }) => {
                let _ = session.edits.dismiss_superseded(field.as_deref());
                session.superseded = session.edits.superseded.clone();
                if session.edits.dirty() {
                    if let Err(error) = session.edits.save_draft_sidecar(&scene_path) {
                        write_error = Some(super::player::shutdown_error(error));
                    }
                }
                let _ = ev_tx.send(TogetherEvent::StateOnly {
                    view: session.view(save_rx.is_some()),
                    control_id,
                });
            }
            Ok(WorkerCmd::ApplyLegacy { control_id }) => {
                match session.apply_legacy(&scene_path) {
                    Ok(changed) => {
                        let notice = if changed {
                            Some("Applied old edits — press Ctrl+S to save into scene".into())
                        } else {
                            Some("No pending old edits to apply".into())
                        };
                        let _ = ev_tx.send(TogetherEvent::Updated {
                            view: session.view(save_rx.is_some()),
                            scene_json: Arc::new(session.overlaid_scene.clone()),
                            reload: changed,
                            required_edit: None,
                            notice,
                            choice_override: None,
                            control_id,
                        });
                    }
                    Err(error) => {
                        let _ = ev_tx.send(TogetherEvent::Failed {
                            view: session.view(save_rx.is_some()),
                            is_save: false,
                            error,
                            control_id,
                        });
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }

        // 4. Poll watched files every 35 ms OFF the window thread!
        if !super::play_stop_requested() && last_watch.elapsed() >= WATCH_POLL {
            last_watch = Instant::now();
            let changed = files.changed();
            if !changed.is_empty() {
                let changed_files: Vec<String> =
                    changed.iter().map(|(path, _)| shown(path)).collect();
                files = Files::for_film(&scene_path, time_path.as_deref(), &shaders);
                let (scene_json, arrived) = match session.sync_with_disk(&scene_path) {
                    Ok(arrived) => (Some(Arc::new(session.overlaid_scene.clone())), arrived),
                    Err(_) => (None, Vec::new()),
                };
                let _ = ev_tx.send(TogetherEvent::ExternalReload {
                    view: session.view(save_rx.is_some()),
                    scene_json,
                    changed_files,
                    arrived,
                });
            }
        }
    }
    write_error.map_or(Ok(()), Err)
}

/// Pure session state (lives inside [`TogetherWorker`], never touched on the window thread).
#[derive(Clone)]
pub(super) struct OwnerSession {
    pub edits: LiveEdits,
    pub overlaid_scene: Value,
    pub last_seen_rev: u64,
    pub superseded: Vec<SupersededEdit>,
    pub kept_removed: Vec<KeptRemoved>,
    pub legacy_notice: Option<LegacySidecarNotice>,
}

impl OwnerSession {
    /// Open the scene (read-only; leaves old scenes byte-for-byte untouched) and load any
    /// `NAME.edits.json` sidecar beside it. Fresh windows NEVER undo prior sessions.
    pub fn open(scene_path: &Path) -> Result<Self, Error> {
        if !scene_path.exists() {
            return Ok(Self {
                edits: LiveEdits::default(),
                overlaid_scene: Value::Null,
                last_seen_rev: 0,
                superseded: Vec::new(),
                kept_removed: Vec::new(),
                legacy_notice: None,
            });
        }
        let store = SceneStore::open(scene_path);
        let (rev, scene) = store.load().map_err(of_store)?;
        let loaded = LiveEdits::load_sidecar(scene_path, rev).map_err(of_store)?;
        let mut edits = loaded.edits;
        let legacy_notice = loaded.legacy_notice;

        if !loaded.legacy_commands_to_convert.is_empty() {
            let ops = parse_edit_commands(&scene, &loaded.legacy_commands_to_convert)?;
            if !ops.is_empty() {
                let _ = edits
                    .record_ops_as_absolute(
                        &store,
                        &scene,
                        &ops,
                        "opened edits",
                        rev,
                        current_time_ms(),
                    )
                    .map_err(of_store)?;
            }
        }

        let mut session = Self {
            edits,
            overlaid_scene: scene,
            last_seen_rev: rev,
            superseded: Vec::new(),
            kept_removed: Vec::new(),
            legacy_notice,
        };
        if session.edits.dirty() || !session.edits.superseded.is_empty() {
            let _ = session.sync_with_disk(scene_path)?;
        }
        Ok(session)
    }

    pub fn view(&self, saving: bool) -> OwnerView {
        OwnerView {
            dirty: self.edits.dirty(),
            can_undo: self.edits.can_undo(),
            can_redo: self.edits.can_redo(),
            saving,
            author: self.edits.author.clone(),
            base_rev: self.edits.base_rev,
            rev: self.last_seen_rev,
            steps_len: self.edits.steps.len(),
            superseded: self.superseded.clone(),
            kept_removed: self.kept_removed.clone(),
            legacy_notice: self.legacy_notice.clone(),
            edits: Arc::new(self.edits.clone()),
        }
    }

    /// Merge the commit metadata from the background save lane back into `self.edits`
    /// without losing any steps added (or undone) while Save was waiting on an external lock!
    fn accept_commit(&mut self, committed_snapshot: &LiveEdits, rev: u64) {
        self.edits.adopt_commit_snapshot(committed_snapshot, rev);
        self.last_seen_rev = self.last_seen_rev.max(rev);
    }

    /// Re-overlay uncommitted session edits onto the newest `scene.json` on disk and report any
    /// external revisions that arrived since `self.last_seen_rev`.
    pub fn sync_with_disk(&mut self, scene_path: &Path) -> Result<Vec<ExternalChange>, Error> {
        let store = SceneStore::open(scene_path);
        let (latest_rev, latest_scene) = store.load().map_err(of_store)?;
        let since_base = if latest_rev > self.edits.base_rev {
            store
                .changes_since(self.edits.base_rev)
                .map_err(of_store)?
                .revisions
        } else {
            Vec::new()
        };

        let mut arrived = Vec::new();
        for entry in since_base.iter().filter(|e| e.rev > self.last_seen_rev) {
            if entry.by == OWNER_AUTHOR {
                continue;
            }
            for ch in &entry.changed {
                let entity = ch.what.split('.').next().unwrap_or(&ch.what).to_string();
                if !arrived
                    .iter()
                    .any(|a: &ExternalChange| a.rev == entry.rev && a.entity == entity)
                {
                    arrived.push(ExternalChange {
                        rev: entry.rev,
                        by: entry.by.clone(),
                        entity,
                        summary: ch.in_words(),
                    });
                }
            }
        }

        let outcome = self
            .edits
            .overlay_onto(&latest_scene, latest_rev, &since_base)
            .map_err(of_store)?;
        self.overlaid_scene = outcome.scene;
        self.last_seen_rev = latest_rev;
        self.superseded = outcome.superseded;
        self.kept_removed = outcome.kept_removed;
        self.legacy_notice = outcome.legacy_notice;
        Ok(arrived)
    }

    /// Apply an interactive edit, undo, or redo in this session (never reaches into prior
    /// sessions' commits; undoes/redoes one step at a time even across Save).
    pub fn apply_action(
        &mut self,
        scene_path: &Path,
        name: Option<&str>,
        action: &Action,
    ) -> Result<bool, Error> {
        match action {
            Action::Undo => {
                if self.edits.undo() {
                    let _ = self.sync_with_disk(scene_path);
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            Action::Redo => {
                if self.edits.redo() {
                    let _ = self.sync_with_disk(scene_path);
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            Action::Save => Ok(false),
            other => {
                let commands = other
                    .commands(name)
                    .ok_or_else(|| edit::refused("Choose a thing first"))?;
                let ops = parse_edit_commands(&self.overlaid_scene, &commands)?;
                if ops.is_empty() {
                    return Ok(false);
                }
                let store = SceneStore::open(scene_path);
                let label = action_label(other, name);
                let recorded = self
                    .edits
                    .record_ops_as_absolute(
                        &store,
                        &self.overlaid_scene,
                        &ops,
                        label,
                        self.last_seen_rev,
                        current_time_ms(),
                    )
                    .map_err(of_store)?;
                if recorded.is_none() {
                    return Ok(false);
                }
                // Apply the newly recorded absolute changes directly in-place on our cached
                // `overlaid_scene` (O(1) key patch instead of cloning 4.9 MB!).
                if let Some(step) = self.edits.steps.last() {
                    for ch in &step.changes {
                        apply_field_change(&mut self.overlaid_scene, ch, None).map_err(of_store)?;
                    }
                }
                self.superseded = self.edits.superseded.clone();
                Ok(true)
            }
        }
    }

    /// Fast drag preview: computes ONLY the single-entity absolute change and patches a clone
    /// off the window thread.
    pub fn preview_fast(
        &self,
        scene_path: &Path,
        name: Option<&str>,
        action: &Action,
    ) -> Result<(LiveEdits, Value), Error> {
        let mut next = self.edits.clone();
        let commands = action
            .commands(name)
            .ok_or_else(|| edit::refused("Choose a thing first"))?;
        let ops = parse_edit_commands(&self.overlaid_scene, &commands)?;
        let mut preview_scene = self.overlaid_scene.clone();
        if !ops.is_empty() {
            let store = SceneStore::open(scene_path);
            let _ = next
                .record_ops_as_absolute(
                    &store,
                    &self.overlaid_scene,
                    &ops,
                    "preview",
                    self.last_seen_rev,
                    current_time_ms(),
                )
                .map_err(of_store)?;
            if let Some(step) = next.steps.last() {
                for ch in &step.changes {
                    apply_field_change(&mut preview_scene, ch, None).map_err(of_store)?;
                }
            }
        }
        Ok((next, preview_scene))
    }

    pub fn reclaim(&mut self, scene_path: &Path, field: Option<&str>) -> bool {
        let now = current_time_ms();
        let changed = match field {
            Some(f) => self.edits.reclaim(f, now, self.last_seen_rev),
            None => self.edits.reclaim_all(now, self.last_seen_rev) > 0,
        };
        if changed {
            let _ = self.sync_with_disk(scene_path);
        }
        changed
    }

    pub fn apply_legacy(&mut self, scene_path: &Path) -> Result<bool, Error> {
        let store = SceneStore::open(scene_path);
        let applied = self
            .edits
            .apply_legacy(
                &store,
                &self.overlaid_scene,
                self.last_seen_rev,
                current_time_ms(),
            )
            .map_err(of_store)?;
        if applied {
            let _ = self.sync_with_disk(scene_path);
        }
        Ok(applied)
    }
}

/// Overlay `edits` onto `scene_path` off the window thread (fallback when `load_live` does not
/// already have a pre-overlaid JSON snapshot).
pub(super) fn overlay_live_edits(
    scene_path: &Path,
    edits: &LiveEdits,
) -> Result<OverlayOutcome, Error> {
    let store = SceneStore::open(scene_path);
    let (latest_rev, latest_scene) = store.load().map_err(of_store)?;
    let since = if latest_rev > edits.base_rev {
        store
            .changes_since(edits.base_rev)
            .map_err(of_store)?
            .revisions
    } else {
        Vec::new()
    };
    let mut copy = edits.clone();
    copy.overlay_onto(&latest_scene, latest_rev, &since)
        .map_err(of_store)
}

/// Off-thread short gizmo hold manager so acquiring/releasing `SceneStore::hold` never blocks
/// the window thread or waits behind a slow Save lock.
pub(super) struct GizmoHold {
    tx: mpsc::Sender<HoldCmd>,
    active_target: Option<String>,
    thread: Option<thread::JoinHandle<Result<(), Error>>>,
}

enum HoldCmd {
    Acquire(String),
    Release(String),
    #[cfg(test)]
    Sync(mpsc::Sender<()>),
    Shutdown,
}

impl GizmoHold {
    pub fn new(scene_path: PathBuf) -> Self {
        let (tx, rx) = mpsc::channel::<HoldCmd>();
        let handle = thread::Builder::new()
            .name("play gizmo hold".into())
            .spawn(move || {
                let store = SceneStore::open(&scene_path).by(OWNER_AUTHOR);
                let mut held: Option<String> = None;
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        HoldCmd::Acquire(target) => {
                            if held.as_deref() == Some(target.as_str()) {
                                continue;
                            }
                            if let Some(prev) = held.take() {
                                store.release(&prev, &OPTS).map_err(of_store)?;
                            }
                            if store.hold(&target, "gizmo drag", &OPTS).is_ok() {
                                held = Some(target);
                            }
                        }
                        HoldCmd::Release(target) => {
                            if held.as_deref() == Some(target.as_str()) {
                                store.release(&target, &OPTS).map_err(of_store)?;
                                held = None;
                            }
                        }
                        #[cfg(test)]
                        HoldCmd::Sync(done) => {
                            let _ = done.send(());
                        }
                        HoldCmd::Shutdown => break,
                    }
                }
                if let Some(prev) = held.take() {
                    store.release(&prev, &OPTS).map_err(of_store)?;
                }
                Ok(())
            })
            .expect("spawn play gizmo hold thread");
        Self {
            tx,
            active_target: None,
            thread: Some(handle),
        }
    }

    pub fn begin(&mut self, target: &str) {
        if self.active_target.as_deref() == Some(target) {
            return;
        }
        self.end();
        self.active_target = Some(target.to_owned());
        let _ = self.tx.send(HoldCmd::Acquire(target.to_owned()));
    }

    pub fn end(&mut self) {
        if let Some(target) = self.active_target.take() {
            let _ = self.tx.send(HoldCmd::Release(target));
        }
    }

    pub fn finish(&mut self) -> Result<(), Error> {
        self.active_target = None;
        if let Some(handle) = self.thread.take() {
            let _ = self.tx.send(HoldCmd::Shutdown);
            handle.join().map_err(|_| super::player::shutdown_error("The drag hold worker panicked"))??;
        }
        Ok(())
    }

    #[cfg(test)]
    fn sync(&self) {
        let (tx, rx) = mpsc::channel();
        if self.tx.send(HoldCmd::Sync(tx)).is_ok() {
            let _ = rx.recv();
        }
    }
}

impl Drop for GizmoHold {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

fn parse_edit_commands(source: &Value, commands: &[String]) -> Result<Vec<SceneOp>, Error> {
    let mut ops = Vec::new();
    for cmd in parse_batch_text(&commands.join("\n")).map_err(of_store)? {
        if let Some(name) = guarded_entity(&cmd.op) {
            rendom_parts::guard(source, name)?;
        }
        ops.push(cmd.op);
    }
    Ok(ops)
}

fn guarded_entity(op: &SceneOp) -> Option<&str> {
    match op {
        SceneOp::Move { name, .. } | SceneOp::Scale { name, .. } | SceneOp::Rm { name } => {
            Some(name.as_str())
        }
        SceneOp::Copy { source, .. } => Some(source.as_str()),
        SceneOp::Set { path, .. } => {
            let segs: Vec<&str> = path.split('.').collect();
            if matches!(segs.as_slice(), [_, "camera", ..] | [_, "path"]) {
                None
            } else {
                segs.first().copied()
            }
        }
        _ => None,
    }
}

fn action_label(action: &Action, name: Option<&str>) -> String {
    let target = name.unwrap_or("scene");
    match action {
        Action::Move(_) => format!("move {target}"),
        Action::Turn { .. } => format!("turn {target}"),
        Action::Size { .. } => format!("size {target}"),
        Action::Hide { name, hidden } => {
            format!("{} {name}", if *hidden { "hide" } else { "show" })
        }
        Action::UnhideAll(_) => "show all hidden".into(),
        Action::Delete(n) => format!("delete {n}"),
        Action::Duplicate { new_name, .. } => format!("copy {new_name}"),
        Action::ObjectKeys { name, .. } => format!("keys {name}"),
        Action::CameraKey { shot, .. } => format!("camera {shot}"),
        Action::ShotPath { shot, .. } => format!("path {shot}"),
        Action::Undo => "undo".into(),
        Action::Redo => "redo".into(),
        Action::Save => "save".into(),
    }
}

#[allow(dead_code)]
pub(super) fn summarize_changes(changes: &[FieldChange]) -> String {
    changes
        .iter()
        .take(3)
        .map(FieldChange::in_words)
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn make_scene(dir: &Path) -> PathBuf {
        let path = dir.join("stage.scene.json");
        let raw = json!({
            "schema": "rendom.scene/1",
            "name": "together_play_test",
            "frame": [16, 9],
            "seed": 1,
            "objects": [
                {"name": "floor", "class": "stage", "size": [10, 10, 0.2], "at": [0, 0, -0.1], "look": "g"},
                {"name": "pillar", "class": "block", "size": [1, 1, 2], "at": [0, 0, 1], "look": "g"},
                {"name": "lamp", "class": "prop", "size": [0.5, 0.5, 0.5], "at": [3, 0, 0.25], "look": "g"}
            ],
            "looks": {"g": {"kind": "material.plain", "values": {"colour": [0.5, 0.5, 0.5]}}},
            "shots": [{"name": "main", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -6, 2], "target": [0, 0, 1], "vfov": 40}]}]
        });
        let _ = SceneStore::create(&path, raw, &NoopHook).unwrap();
        path
    }

    #[test]
    fn together_worker_drag_save_undo_redo_across_save_and_crash_draft() {
        let dir = std::env::temp_dir().join(format!(
            "rendom-play-together-worker-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = make_scene(&dir);
        let store = SceneStore::open(&path);

        let (mut worker, _) = TogetherWorker::start(path.clone(), None).unwrap();
        assert!(!worker.view.dirty);
        assert!(!worker.view.can_undo);

        // Two moves -> auto-saves crash draft off-thread!
        worker.send_action(
            Some("pillar".into()),
            Action::Move([1.0, 0.0, 0.0]),
            None,
            None,
            None,
            None,
        );
        worker.send_action(
            Some("pillar".into()),
            Action::Move([1.0, 0.0, 0.0]),
            None,
            None,
            None,
            None,
        );
        worker.sync();
        let _ = worker.drain_events();
        assert!(worker.view.dirty);
        assert_eq!(worker.view.steps_len, 2);
        assert!(
            rendom_store::edits_sidecar_path(&path).exists(),
            "crash-recovery draft should be written off-thread after edits"
        );

        // Agent edits lamp externally.
        store
            .by("anna")
            .set(&[("lamp.look", json!("gold"))], &OPTS, &NoopHook)
            .unwrap();

        // Save off-thread -> commits pillar at x=2 while keeping anna's lamp.look, removes draft!
        worker.send_save(Some(1));
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut saved = false;
        while Instant::now() < deadline && !saved {
            for ev in worker.drain_events() {
                if matches!(ev, TogetherEvent::Saved { noop: false, .. }) {
                    saved = true;
                }
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(saved);
        assert!(!worker.view.dirty);
        assert!(worker.view.can_undo, "undo must remain available after Save!");
        assert!(!rendom_store::edits_sidecar_path(&path).exists());
        let (_, scene_saved) = store.load().unwrap();
        assert_eq!(scene_saved["objects"][1]["at"][0].as_f64().unwrap(), 2.0);
        assert_eq!(scene_saved["objects"][2]["look"], json!("gold"));

        // Ctrl+Z ONCE after Save undoes ONLY step 2 (pillar x: 2 -> 1), NOT step 1!
        worker.send_action(None, Action::Undo, None, None, None, None);
        worker.sync();
        let events = worker.drain_events();
        let last_scene = events
            .into_iter()
            .rev()
            .find_map(|e| match e {
                TogetherEvent::Updated { scene_json, .. } => Some(scene_json),
                _ => None,
            })
            .expect("undo scene");
        assert_eq!(last_scene["objects"][1]["at"][0].as_f64().unwrap(), 1.0);
        assert_eq!(last_scene["objects"][2]["look"], json!("gold"));
        assert!(worker.view.can_redo);

        // Ctrl+Shift+Z (Redo) brings pillar back to x = 2!
        worker.send_action(None, Action::Redo, None, None, None, None);
        worker.sync();
        let events = worker.drain_events();
        let redone_scene = events
            .into_iter()
            .rev()
            .find_map(|e| match e {
                TogetherEvent::Updated { scene_json, .. } => Some(scene_json),
                _ => None,
            })
            .expect("redo scene");
        assert_eq!(redone_scene["objects"][1]["at"][0].as_f64().unwrap(), 2.0);

        drop(worker);

        // Fresh window MUST NOT undo previous session's save!
        let (fresh, _) = TogetherWorker::start(path.clone(), None).unwrap();
        assert!(!fresh.view.can_undo);
        drop(fresh);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gizmo_hold_blocks_other_author_until_released() {
        let dir = std::env::temp_dir().join(format!(
            "rendom-play-gizmo-hold-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = make_scene(&dir);
        let store = SceneStore::open(&path);

        let mut hold = GizmoHold::new(path.clone());
        hold.begin("pillar");
        hold.sync();
        assert!(!store.locks().unwrap().is_empty());
        let err = store
            .by("anna")
            .later_wins()
            .move_by("pillar", [1.0, 0.0, 0.0], &OPTS, &NoopHook)
            .unwrap_err();
        assert_eq!(err.code, "scene.held");

        hold.finish().unwrap();
        assert!(store.locks().unwrap().is_empty());
        store
            .by("anna")
            .later_wins()
            .move_by("pillar", [1.0, 0.0, 0.0], &OPTS, &NoopHook)
            .unwrap();

        drop(hold);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn step_finished_during_slow_save_stays_unsaved_in_draft_and_undoable() {
        let dir = std::env::temp_dir().join(format!(
            "rendom-play-save-race-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = make_scene(&dir);
        let store = SceneStore::open(&path);
        // Seed history dir so `lock_path()` exists before we grab the OS lock.
        store
            .by("setup")
            .set(&[("seed", json!(2))], &OPTS, &NoopHook)
            .unwrap();

        let (mut worker, _) = TogetherWorker::start(path.clone(), None).unwrap();

        // Step 1: move pillar +1m.
        worker.send_action(
            Some("pillar".into()),
            Action::Move([1.0, 0.0, 0.0]),
            None,
            None,
            None,
            None,
        );
        worker.sync();
        let _ = worker.drain_events();
        assert!(worker.view.dirty);

        // Hold the SceneStore OS lock exclusively so the background save truly blocks in flight!
        let lock_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(store.lock_path())
            .unwrap();
        lock_file.lock().unwrap();

        // Start Save (runs in background save thread and blocks on our OS lock!).
        worker.send_save(Some(1));
        worker.sync();

        // Step 2 finished DURING the in-flight save: move lamp +2m!
        worker.send_action(
            Some("lamp".into()),
            Action::Move([2.0, 0.0, 0.0]),
            None,
            None,
            None,
            None,
        );
        worker.sync();
        let _ = worker.drain_events();
        assert!(worker.view.dirty);

        // Release OS lock so the background save finishes committing Step 1!
        lock_file.unlock().unwrap();
        drop(lock_file);

        // Wait for Saved event from background save thread.
        let mut saw_saved = false;
        for _ in 0..1000 {
            for ev in worker.drain_events() {
                if let TogetherEvent::Saved { noop, .. } = ev {
                    assert!(!noop);
                    saw_saved = true;
                }
            }
            if saw_saved {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert!(saw_saved, "background save should complete");

        // 1. Step 2 MUST still be unsaved (`dirty == true`)!
        assert!(
            worker.view.dirty,
            "step finished during slow save must stay unsaved"
        );
        // 2. Draft file MUST still exist on disk after Save finished (NOT deleted by the save thread)!
        let draft_path = rendom_store::edits_sidecar_path(&path);
        assert!(
            draft_path.exists(),
            "draft file must remain on disk with the step finished during save"
        );
        // 3. Scene on disk has Step 1 (pillar x=1) and NOT Step 2 (lamp still x=3)!
        let (_, disk_scene) = store.load().unwrap();
        assert_eq!(disk_scene["objects"][1]["at"][0].as_f64().unwrap(), 1.0);
        assert_eq!(disk_scene["objects"][2]["at"][0].as_f64().unwrap(), 3.0);

        // 4. Ctrl+Z undoes Step 2 cleanly (lamp back to x=3, pillar stays x=1, dirty == false)!
        worker.send_action(None, Action::Undo, None, None, None, None);
        worker.sync();
        let events = worker.drain_events();
        let after_undo1 = events
            .into_iter()
            .rev()
            .find_map(|e| match e {
                TogetherEvent::Updated { scene_json, .. } => Some(scene_json),
                _ => None,
            })
            .expect("undo step 2 scene");
        assert_eq!(after_undo1["objects"][1]["at"][0].as_f64().unwrap(), 1.0);
        assert_eq!(after_undo1["objects"][2]["at"][0].as_f64().unwrap(), 3.0);
        assert!(!worker.view.dirty);
        assert!(worker.view.can_undo);

        // 5. Second Ctrl+Z undoes Step 1 across the save (pillar back to x=0)!
        worker.send_action(None, Action::Undo, None, None, None, None);
        worker.sync();
        let events2 = worker.drain_events();
        let after_undo2 = events2
            .into_iter()
            .rev()
            .find_map(|e| match e {
                TogetherEvent::Updated { scene_json, .. } => Some(scene_json),
                _ => None,
            })
            .expect("undo step 1 scene");
        assert_eq!(after_undo2["objects"][1]["at"][0].as_f64().unwrap(), 0.0);

        drop(worker);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn crash_right_after_slow_save_recovers_step_finished_during_save() {
        let dir = std::env::temp_dir().join(format!(
            "rendom-play-save-crash-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = make_scene(&dir);
        let store = SceneStore::open(&path);
        store
            .by("setup")
            .set(&[("seed", json!(2))], &OPTS, &NoopHook)
            .unwrap();

        let (mut worker, _) = TogetherWorker::start(path.clone(), None).unwrap();

        // Step 1: move pillar +1m.
        worker.send_action(
            Some("pillar".into()),
            Action::Move([1.0, 0.0, 0.0]),
            None,
            None,
            None,
            None,
        );
        worker.sync();
        let _ = worker.drain_events();

        // Hold lock -> start Save -> finish Step 2 (move lamp +2m) DURING save -> release lock!
        let lock_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(store.lock_path())
            .unwrap();
        lock_file.lock().unwrap();

        worker.send_save(Some(1));
        worker.sync();
        worker.send_action(
            Some("lamp".into()),
            Action::Move([2.0, 0.0, 0.0]),
            None,
            None,
            None,
            None,
        );
        worker.sync();
        let _ = worker.drain_events();

        lock_file.unlock().unwrap();
        drop(lock_file);

        let mut saw_saved = false;
        for _ in 0..1000 {
            for ev in worker.drain_events() {
                if matches!(ev, TogetherEvent::Saved { .. }) {
                    saw_saved = true;
                }
            }
            if saw_saved {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert!(saw_saved);

        // Simulate crash immediately after Save finishes (drop window without saving Step 2).
        drop(worker);

        // Reopen window: Step 1 is in scene.json (x=1), Step 2 MUST be recovered as unsaved (lamp x=5)!
        let (reopened, recovered_json) = TogetherWorker::start(path.clone(), None).unwrap();
        assert!(
            reopened.view.dirty,
            "recovered step finished during save must reopen as unsaved"
        );
        let json = recovered_json.expect("recovered scene json");
        assert_eq!(json["objects"][1]["at"][0].as_f64().unwrap(), 1.0);
        assert_eq!(json["objects"][2]["at"][0].as_f64().unwrap(), 5.0);

        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn play7_object_keys_through_together_worker_merge_save_and_undo() {
        let dir = std::env::temp_dir().join(format!(
            "rendom-play-keys-worker-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = make_scene(&dir);
        let store = SceneStore::open(&path);
        // Seed initial keys at 0.0s and 1.0s on pillar.
        let init_keys = json!([
            {"at": 0.0, "pos": [0.0, 0.0, 1.0], "ease": "line"},
            {"at": 1.0, "pos": [1.0, 0.0, 1.0], "ease": "line"}
        ]);
        store
            .by("setup")
            .set(&[("pillar.keys", init_keys)], &OPTS, &NoopHook)
            .unwrap();

        let (mut worker, _) = TogetherWorker::start(path.clone(), None).unwrap();

        // Owner edits 1.0s key via Play7 Action::ObjectKeys (sets pos=[4,0,1], corner=true).
        let keys_action = Action::ObjectKeys {
            name: "pillar".into(),
            keys: vec![
                rendom_scene::ObjectKey {
                    at: rendom_core::When::tick(rendom_core::Tick(0)),
                    ease: rendom_scene::Ease::Line,
                    corner: false,
                    pos: Some([0.0, 0.0, 1.0]),
                    yaw: None,
                    pitch: None,
                    roll: None,
                    scale: None,
                },
                rendom_scene::ObjectKey {
                    at: rendom_core::When::tick(rendom_core::Tick(48_000)),
                    ease: rendom_scene::Ease::Smooth,
                    corner: true,
                    pos: Some([4.0, 0.0, 1.0]),
                    yaw: None,
                    pitch: None,
                    roll: None,
                    scale: None,
                },
            ],
        };
        worker.send_action(Some("pillar".into()), keys_action, None, None, None, None);
        worker.sync();
        let _ = worker.drain_events();
        assert!(worker.view.dirty);

        // Agent 'anna' concurrently moves 0.0s key to [0, 3, 1] and shifts 1.0s key to 1.5s!
        let anna_keys = json!([
            {"at": 0.0, "pos": [0.0, 3.0, 1.0], "ease": "line"},
            {"at": 1.5, "pos": [1.0, 0.0, 1.0], "ease": "line"}
        ]);
        store
            .by("anna")
            .set(&[("pillar.keys", anna_keys)], &OPTS, &NoopHook)
            .unwrap();

        // Save owner's key edit: BOTH anna's 0s key & 1.5s time move AND owner's [4,0,1]/smooth/corner survive!
        worker.send_save(Some(1));
        let mut saw_saved = false;
        for _ in 0..1000 {
            for ev in worker.drain_events() {
                if matches!(ev, TogetherEvent::Saved { .. }) {
                    saw_saved = true;
                }
            }
            if saw_saved {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert!(saw_saved);
        let (_, disk_scene) = store.load().unwrap();
        let keys = disk_scene["objects"][1]["keys"].as_array().unwrap();
        assert_eq!(keys.len(), 2);
        assert_eq!(keys[0]["pos"], json!([0.0, 3.0, 1.0]), "anna 0s key kept");
        assert_eq!(keys[1]["at"], json!(1.5), "anna 1.5s time move kept");
        assert_eq!(keys[1]["pos"], json!([4.0, 0.0, 1.0]), "owner pos kept");
        assert_eq!(keys[1]["ease"], json!("smooth"), "owner ease kept");
        assert_eq!(keys[1]["corner"], json!(true), "owner corner kept");

        drop(worker);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
