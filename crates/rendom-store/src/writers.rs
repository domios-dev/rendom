//! Several writers in one scene: what the others have changed since the revision a change was
//! thought out on, and whether the two meet.

use crate::error::StoreError;
use crate::log::LogEntry;
use crate::path::{ChangeOp, FieldChange, diff_scenes, locate_root};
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

/// The revision a change was thought out on, and what has happened since.
pub(crate) struct Base {
    scene: Value,
    /// Every revision since, oldest first, with its changes.
    since: Vec<LogEntry>,
    /// What is different now, whatever happened in between.
    theirs: Vec<FieldChange>,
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

    fn path(&self, path: &str) -> String {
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
        if locate_root(&self.scene, name).is_none() {
            return Ok(());
        }
        // What it is called, whether it is gone, and who has done that last: at the base and
        // after each revision since.
        let mut states: Vec<(String, bool, Option<&LogEntry>)> = vec![(name.into(), false, None)];
        for entry in &self.since {
            let base = entry.rev - states.len() as u64;
            // An undo to a revision since the base brings back the state of that time.
            if let Some(target) = entry.undone_to.filter(|target| *target >= base) {
                let (now, removed, _) = states[(target - base) as usize].clone();
                states.push((now, removed, Some(entry)));
                continue;
            }
            let (mut now, mut removed, mut last) = states[states.len() - 1].clone();
            if !removed {
                let before = now.clone();
                for step in &entry.renamed {
                    if step.from == now {
                        now.clone_from(&step.to);
                        last = Some(entry);
                    }
                }
                let has = |op| entry.changed.iter().any(|c| c.op == op && c.what == now);
                // Renamed and removed in one step: the new name has never appeared.
                removed = if before == now {
                    has(ChangeOp::Removed)
                } else {
                    !has(ChangeOp::Added)
                };
                if removed {
                    last = Some(entry);
                }
            }
            states.push((now, removed, last));
        }
        let (now, removed, last) = states.pop().unwrap_or_default();
        match last {
            Some(entry) if removed => Err(StoreError::gone(name, None, &entry.by, entry.rev)),
            Some(entry) if now != name => {
                Err(StoreError::gone(name, Some(&now), &entry.by, entry.rev))
            }
            _ => Ok(()),
        }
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
