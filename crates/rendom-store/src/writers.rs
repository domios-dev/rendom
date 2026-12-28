//! Several writers in one scene: what the others have changed since the revision a change was
//! thought out on, and whether the two meet.

use crate::error::StoreError;
use crate::log::LogEntry;
use crate::path::{ChangeOp, FieldChange, diff_scenes, infer_collection, locate_root};
use crate::scene_lock::path_overlaps;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Stands in the log if a writer has not said a name.
pub const UNNAMED: &str = "unnamed";

/// Stands in the log for changes that did not come through the store.
pub const OUTSIDE: &str = "outside";

pub(crate) fn is_unnamed(by: &str) -> bool {
    by == UNNAMED
}

/// A field that this change and another writer's change both touch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldConflict {
    /// The field, for example `person.screen.x`.
    pub field: String,
    /// Its value in the revision the refused change was thought out on; null if it was not there.
    pub base_value: Value,
    /// Its value now.
    pub their_value: Value,
    /// Who wrote the value it has now, and in which revision.
    pub their_name: String,
    pub their_rev: u64,
    /// The value the refused change wanted to write.
    pub your_value: Value,
}

/// A previous author's value overwritten by a later edit to the same field.
/// Recorded on the winning revision so the earlier author is told and can restore it in one undo.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Superseded {
    pub field: String,
    pub previous_by: String,
    pub previous_rev: u64,
    pub previous_value: Value,
    pub new_value: Value,
}

/// Notification returned by [`crate::SceneStore::superseded_for`] when another author
/// overwrote one of this author's values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupersededNotice {
    pub rev: u64,
    pub by: String,
    #[serde(flatten)]
    pub superseded: Superseded,
}

/// An edit made to an entity that was already deleted since `base_rev`.
/// The delete stays in force in the live scene, and the entity's updated snapshot is stored
/// here so undoing the delete brings it back at its new place.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeptRemoved {
    pub name: String,
    pub collection: String,
    pub removed_by: String,
    pub removed_rev: u64,
    pub snapshot: Value,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fields: Vec<String>,
}

/// What happened to an entity from `base_rev` up to `present`.
#[derive(Debug, Clone)]
pub(crate) enum EntityStatus {
    Present,
    Renamed {
        to: String,
        by: String,
        rev: u64,
    },
    Removed {
        by: String,
        rev: u64,
        collection: String,
        snapshot: Value,
    },
}

/// The revision a change was thought out on, and what has happened since.
pub(crate) struct Base {
    pub(crate) scene: Value,
    /// Every revision since, oldest first, with its changes.
    pub(crate) since: Vec<LogEntry>,
    /// What is different now, whatever happened in between.
    pub(crate) theirs: Vec<FieldChange>,
}

/// Names that this change has given itself, with the names in the scene it started from.
#[derive(Default)]
pub(crate) struct Origins(BTreeMap<String, String>);

impl Origins {
    pub fn rename(&mut self, from: &str, to: &str) {
        let first = self.0.remove(from).unwrap_or_else(|| from.to_string());
        self.0.insert(to.to_string(), first);
    }

    pub fn of<'a>(&'a self, name: &'a str) -> &'a str {
        self.0.get(name).map_or(name, String::as_str)
    }

    pub(crate) fn path(&self, path: &str) -> String {
        match path.split_once('.') {
            Some((name, rest)) => format!("{}.{rest}", self.of(name)),
            None => self.of(path).to_string(),
        }
    }
}

impl Base {
    pub fn new(scene: Value, since: Vec<LogEntry>, present: &Value) -> Self {
        let theirs = diff_scenes(&scene, present);
        Self {
            scene,
            since,
            theirs,
        }
    }

    /// Refuses if the thing that had this name in the base has been removed or renamed since.
    /// Another thing may carry the name now.
    pub fn still_there(&self, name: &str) -> Result<(), StoreError> {
        match self.entity_status(name) {
            EntityStatus::Present => Ok(()),
            EntityStatus::Removed { by, rev, .. } => Err(StoreError::gone(name, None, &by, rev)),
            EntityStatus::Renamed { to, by, rev } => {
                Err(StoreError::gone(name, Some(&to), &by, rev))
            }
        }
    }

    /// Detailed status of `name` from `base` up to `present`, including the latest snapshot
    /// (with any earlier [`KeptRemoved`] edits already folded in) if the entity was removed.
    pub fn entity_status(&self, name: &str) -> EntityStatus {
        let Some(base_loc) = locate_root(&self.scene, name) else {
            return EntityStatus::Present;
        };
        let base_coll = infer_collection(&self.scene, name)
            .unwrap_or("objects")
            .to_string();
        let base_snapshot = crate::path::get_entity(&self.scene, &base_loc)
            .cloned()
            .unwrap_or(Value::Null);

        let mut states: Vec<(String, bool, Option<&LogEntry>, Option<Value>)> =
            vec![(name.into(), false, None, Some(base_snapshot.clone()))];
        for entry in &self.since {
            let base = entry.rev - states.len() as u64;
            if let Some(target) = entry.undone_to.filter(|target| *target >= base) {
                let (now, removed, _, snap) = states[(target - base) as usize].clone();
                states.push((now, removed, Some(entry), snap));
                continue;
            }
            let (mut now, mut removed, mut last, mut snap) = states[states.len() - 1].clone();
            if !removed {
                let before = now.clone();
                for step in &entry.renamed {
                    if step.from == now {
                        now.clone_from(&step.to);
                        last = Some(entry);
                    }
                }
                let removed_change = entry
                    .changed
                    .iter()
                    .find(|c| c.op == ChangeOp::Removed && c.what == now);
                let added_change = entry
                    .changed
                    .iter()
                    .find(|c| c.op == ChangeOp::Added && c.what == now);
                removed = if before == now {
                    removed_change.is_some()
                } else {
                    added_change.is_none()
                };
                if removed {
                    last = Some(entry);
                    if let Some(from) = removed_change.and_then(|c| c.from.clone()) {
                        snap = Some(from);
                    }
                }
            } else {
                // Only an undo brings the original entity back; a fresh add with the same name
                // is a different entity.
                if entry.undone_rev.is_some()
                    && entry
                        .changed
                        .iter()
                        .any(|c| c.op == ChangeOp::Added && c.what == now)
                {
                    removed = false;
                    last = Some(entry);
                } else if let Some(kept) = entry.kept_removed.iter().rev().find(|k| k.name == now) {
                    snap = Some(kept.snapshot.clone());
                }
            }
            states.push((now, removed, last, snap));
        }
        let (now, removed, last, snap) = states.pop().unwrap_or_default();
        match last {
            Some(entry) if removed => EntityStatus::Removed {
                by: entry.by.clone(),
                rev: entry.rev,
                collection: base_coll,
                snapshot: snap.unwrap_or(base_snapshot),
            },
            Some(entry) if now != name => EntityStatus::Renamed {
                to: now,
                by: entry.by.clone(),
                rev: entry.rev,
            },
            _ => EntityStatus::Present,
        }
    }

    /// Find the most recent writer and revision since `base` that touched `field`.
    pub(crate) fn latest_writer_for(&self, field: &str) -> (String, u64) {
        let writer = self
            .since
            .iter()
            .rev()
            .find(|e| e.changed.iter().any(|c| path_overlaps(&c.what, field)));
        (
            writer.map_or(UNNAMED, |e| &e.by).to_string(),
            writer.map_or(0, |e| e.rev),
        )
    }

    /// Converts conflicting field touches since `base` into [`Superseded`] notices when
    /// later-wins semantics are used.
    pub fn superseded_against(
        &self,
        mine: &[FieldChange],
        origins: &Origins,
        by: &str,
    ) -> Vec<Superseded> {
        self.conflicts(mine, origins)
            .into_iter()
            .filter(|c| c.their_name != by)
            .map(|c| Superseded {
                field: c.field,
                previous_by: c.their_name,
                previous_rev: c.their_rev,
                previous_value: c.their_value,
                new_value: c.your_value,
            })
            .collect()
    }

    /// The fields that `mine`, a difference to the present scene, takes away from the others.
    pub fn conflicts(&self, mine: &[FieldChange], origins: &Origins) -> Vec<FieldConflict> {
        let mut found = Vec::new();
        for my in mine {
            let what = origins.path(&my.what);
            for their in &self.theirs {
                if !path_overlaps(&what, &their.what) {
                    continue;
                }
                let field = if what.len() > their.what.len() {
                    &what
                } else {
                    &their.what
                };
                let your_value = inside(my.to.as_ref(), &what, field);
                let their_value = inside(their.to.as_ref(), &their.what, field);
                if your_value == their_value {
                    continue;
                }
                let writer = self
                    .since
                    .iter()
                    .rev()
                    .find(|e| e.changed.iter().any(|c| path_overlaps(&c.what, field)));
                found.push(FieldConflict {
                    field: field.clone(),
                    base_value: inside(their.from.as_ref(), &their.what, field),
                    their_value,
                    their_name: writer.map_or(UNNAMED, |e| &e.by).to_string(),
                    their_rev: writer.map_or(0, |e| e.rev),
                    your_value,
                });
            }
        }
        found
    }

    /// The conflict behind "this name exists already", if somebody else has added it since.
    pub fn taken(&self, name: &str, yours: Option<&Value>) -> Option<StoreError> {
        let mine = [FieldChange {
            op: ChangeOp::Added,
            what: name.to_string(),
            from: None,
            to: yours.cloned(),
        }];
        let added = locate_root(&self.scene, name).is_none();
        let found = self.conflicts(&mine, &Origins::default());
        (added && !found.is_empty()).then(|| StoreError::conflict(&found))
    }
}

/// The value at `field`, if `value` is the one at `path` and `field` lies in it.
fn inside(value: Option<&Value>, path: &str, field: &str) -> Value {
    let rest = field[path.len()..].split('.').filter(|key| !key.is_empty());
    let mut value = value;
    for key in rest {
        value = value.and_then(|v| v.get(key));
    }
    value.cloned().unwrap_or(Value::Null)
}
