use crate::writers::FieldConflict;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;

/// CLI exit codes shared by the RENDOM command envelope (`docs/AGENT_WORKFLOW.md`, section 7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum ExitCode {
    Usage = 2,
    NotFound = 3,
    Conflict = 4,
    Engine = 5,
    RefusedByCheck = 6,
}

impl ExitCode {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// One conflicting key when applying a variant onto a scene that changed under it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VariantConflict {
    /// Path that conflicted (e.g. `"person.screen.x"`).
    pub what: String,
    /// Value at the variant's `base_rev`.
    pub base_value: Value,
    /// Current value in the scene.
    pub scene_value: Value,
    /// Value proposed by the variant.
    pub variant_value: Value,
}

/// Structured error returned by `rendom-store`, ready for the JSON CLI envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoreError {
    pub code: String,
    pub message: String,
    pub next: String,
    pub exit_code: ExitCode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
}

impl StoreError {
    pub fn new(
        code: impl Into<String>,
        message: impl Into<String>,
        next: impl Into<String>,
        exit_code: ExitCode,
    ) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            next: next.into(),
            exit_code,
            details: None,
        }
    }

    pub fn with_details(mut self, details: Value) -> Self {
        self.details = Some(details);
        self
    }

    /// Attach a 1-based line number from an `apply` batch file to this error.
    pub fn at_line(mut self, line: usize) -> Self {
        self.message = format!("line {line}: {}", self.message);
        match &mut self.details {
            Some(Value::Object(map)) => {
                map.insert("line".to_string(), Value::from(line));
            }
            Some(other) => {
                let prev = other.clone();
                self.details = Some(serde_json::json!({
                    "line": line,
                    "detail": prev,
                }));
            }
            None => {
                self.details = Some(serde_json::json!({ "line": line }));
            }
        }
        self
    }

    pub fn invalid_name(kind: &str, name: &str, reason: &str, next: impl Into<String>) -> Self {
        Self::new(
            "scene.invalid_name",
            format!("invalid {kind} name '{name}': {reason}"),
            next,
            ExitCode::Usage,
        )
        .with_details(serde_json::json!({
            "kind": kind,
            "name": name,
        }))
    }

    pub fn use_rename(entity: &str, path: &str, suggested_new: Option<&str>) -> Self {
        let new_arg = suggested_new.unwrap_or("<new_name>");
        Self::new(
            "scene.use_rename",
            format!(
                "cannot rename '{entity}' via set '{path}'; changing a name directly would leave references behind"
            ),
            format!("use: rendom scene rename {entity} {new_arg}"),
            ExitCode::Usage,
        )
        .with_details(serde_json::json!({
            "entity": entity,
            "path": path,
        }))
    }

    pub fn place_held(name: &str, axis: &str, key: &str, way_out: impl Into<String>) -> Self {
        let way_out = way_out.into();
        Self::new(
            "place.held",
            format!("cannot move '{name}' along {axis}: held by {key}"),
            way_out,
            ExitCode::RefusedByCheck,
        )
        .with_details(serde_json::json!({
            "name": name,
            "axis": axis,
            "key": key,
        }))
    }

    pub fn locked(target: &str, why: &str, how: impl Into<String>) -> Self {
        let how = how.into();
        Self::new(
            "scene.locked",
            format!("'{target}' is locked ({why}): {how}"),
            format!("unlock first with: rendom scene unlock {target}"),
            ExitCode::RefusedByCheck,
        )
        .with_details(serde_json::json!({
            "target": target,
            "why": why,
            "how": how,
        }))
    }

    /// Somebody else holds what the change would touch.
    pub fn held(target: &str, held_by: &str, why: &str, how: impl Into<String>) -> Self {
        let how = how.into();
        Self::new(
            "scene.held",
            format!("'{target}' is held by {held_by} ({why}): {how}"),
            format!(
                "leave it as it is, or ask {held_by} to release it: rendom scene release {target}"
            ),
            ExitCode::RefusedByCheck,
        )
        .with_details(serde_json::json!({
            "target": target,
            "held_by": held_by,
            "why": why,
            "how": how,
        }))
    }

    /// Two writers have changed the same field since the base of the refused change.
    pub fn conflict(conflicts: &[FieldConflict]) -> Self {
        let words: Vec<String> = conflicts
            .iter()
            .map(|c| {
                format!(
                    "{}: {} wrote {} in revision {}, you want {} (it was {})",
                    c.field, c.their_name, c.their_value, c.their_rev, c.your_value, c.base_value
                )
            })
            .collect();
        Self::new(
            "scene.conflict",
            format!("changed by somebody else since your base: {}", words.join("; ")),
            "read the scene again, decide between the two values, and repeat on the present revision",
            ExitCode::Conflict,
        )
        .with_details(serde_json::json!({ "conflicts": conflicts }))
    }

    /// The thing a change speaks about has been removed or renamed since its base.
    pub fn gone(name: &str, renamed_to: Option<&str>, by: &str, rev: u64) -> Self {
        let (message, next) = match renamed_to {
            Some(new) => (
                format!("'{name}' is called '{new}' now: renamed by {by} in revision {rev}"),
                format!("read the scene again and repeat for '{new}'"),
            ),
            None => (
                format!("'{name}' is gone: removed by {by} in revision {rev}"),
                format!(
                    "read the scene again; look at it before with: rendom scene diff {} {rev}",
                    rev - 1
                ),
            ),
        };
        Self::new("scene.conflict", message, next, ExitCode::Conflict).with_details(
            serde_json::json!({
                "name": name,
                "renamed_to": renamed_to,
                "removed": renamed_to.is_none(),
                "their_name": by,
                "their_rev": rev,
            }),
        )
    }

    /// An undo would take back what others have done. `lost` is a list of `(field, name, rev)`.
    pub fn undo_others(target: u64, lost: &[(&str, &str, u64)]) -> Self {
        let mut names: Vec<&str> = lost.iter().map(|(_, by, _)| *by).collect();
        names.sort_unstable();
        names.dedup();
        let words: Vec<String> = lost
            .iter()
            .map(|(field, by, rev)| format!("{field} ({by}, revision {rev})"))
            .collect();
        let changes: Vec<Value> = lost
            .iter()
            .map(|(field, by, rev)| serde_json::json!({"field": field, "by": by, "rev": rev}))
            .collect();
        Self::new(
            "scene.undo_others",
            format!(
                "going back to revision {target} would also take back changes of others: {}",
                words.join(", ")
            ),
            format!(
                "set only your own fields back, or say that theirs shall go too: rendom scene undo --to {target} --including {}",
                names.join(",")
            ),
            ExitCode::Conflict,
        )
        .with_details(serde_json::json!({
            "target_rev": target,
            "names": names,
            "changes": changes,
        }))
    }

    /// There is a film at this path already.
    pub fn exists(path: &std::path::Path, history: &std::path::Path) -> Self {
        Self::new(
            "scene.exists",
            format!(
                "there is a film already: {} or its history {}",
                path.display(),
                history.display()
            ),
            "choose another name, or change the film that is there",
            ExitCode::Conflict,
        )
    }

    /// A line in the middle of the log cannot be read.
    pub fn log_gap(path: &std::path::Path, rev: u64) -> Self {
        Self::new(
            "store.log_gap",
            format!("{} has no readable line for revision {rev}", path.display()),
            format!(
                "compare the revisions themselves: rendom scene diff {} {rev}",
                rev - 1
            ),
            ExitCode::Engine,
        )
        .with_details(serde_json::json!({ "rev": rev }))
    }

    /// Another program has written the scene file between reading and writing.
    pub fn changed_meanwhile(path: &std::path::Path) -> Self {
        Self::new(
            "scene.busy",
            format!("{} was changed by another program just now", path.display()),
            "nothing was written; repeat the change",
            ExitCode::Conflict,
        )
    }

    pub fn shader_uses_name(
        old_name: &str,
        new_name: &str,
        identifier: &str,
        files: &[Value],
    ) -> Self {
        let file_names: Vec<String> = files
            .iter()
            .filter_map(|v| {
                let file = v.get("file")?.as_str()?;
                let lines = v
                    .get("lines")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_u64)
                            .map(|n| n.to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                    })
                    .unwrap_or_default();
                if lines.is_empty() {
                    Some(file.to_string())
                } else {
                    Some(format!("{file}:{lines}"))
                }
            })
            .collect();
        Self::new(
            "scene.shader_uses_name",
            format!(
                "cannot rename '{old_name}' to '{new_name}' without confirmation: shader files use {identifier}: {}",
                file_names.join(", ")
            ),
            format!(
                "update {identifier} in those shader files, or repeat with confirm_shaders (--confirm): rendom scene rename {old_name} {new_name} --confirm"
            ),
            ExitCode::RefusedByCheck,
        )
        .with_details(serde_json::json!({
            "old_name": old_name,
            "new_name": new_name,
            "identifier": identifier,
            "files": files,
        }))
    }

    pub fn apply_syntax(line: usize, reason: &str, next: impl Into<String>) -> Self {
        Self::new(
            "scene.apply_syntax",
            format!("line {line}: {reason}"),
            next,
            ExitCode::Usage,
        )
        .with_details(serde_json::json!({
            "line": line,
        }))
    }

    pub fn invalid_value(what: &str, reason: &str, next: impl Into<String>) -> Self {
        Self::new(
            "scene.invalid_value",
            format!("invalid value for '{what}': {reason}"),
            next,
            ExitCode::Usage,
        )
        .with_details(serde_json::json!({
            "what": what,
        }))
    }

    pub fn io(context: &str, err: std::io::Error) -> Self {
        Self::new(
            "store.io",
            format!("{context}: {err}"),
            "check disk space and file permissions, then retry",
            ExitCode::Engine,
        )
    }

    pub fn not_found(path: &std::path::Path) -> Self {
        Self::new(
            "scene.not_found",
            format!("scene file {} does not exist", path.display()),
            "create one with: rendom scene new <file>",
            ExitCode::NotFound,
        )
    }

    pub fn invalid_json(context: &str, err: serde_json::Error) -> Self {
        Self::new(
            "scene.invalid_json",
            format!("{context}: invalid JSON: {err}"),
            "restore the last good revision with: rendom scene undo",
            ExitCode::Engine,
        )
    }

    pub fn rev_conflict(expected: u64, present: u64) -> Self {
        Self::new(
            "scene.rev_conflict",
            format!("expected revision {expected}, but scene is at revision {present}"),
            format!("re-read with: rendom scene show; or repeat with --expect-rev {present}"),
            ExitCode::Conflict,
        )
        .with_details(serde_json::json!({
            "expected_rev": expected,
            "present_rev": present,
        }))
    }

    pub fn busy(path: &std::path::Path, waited: std::time::Duration) -> Self {
        let waited_ms = waited.as_millis() as u64;
        Self::new(
            "scene.busy",
            format!(
                "scene file {} is locked by another writer (waited {waited_ms} ms)",
                path.display()
            ),
            "wait for the other writer to finish and retry",
            ExitCode::Conflict,
        )
        .with_details(serde_json::json!({
            "path": path.display().to_string(),
            "waited_ms": waited_ms,
        }))
    }

    pub fn unknown_name(name: &str, nearest: &[String]) -> Self {
        let next = if nearest.is_empty() {
            "inspect known names with: rendom scene show".to_string()
        } else {
            format!("nearest known names: {}", nearest.join(", "))
        };
        Self::new(
            "scene.unknown_name",
            format!("unknown scene name '{name}'"),
            next,
            ExitCode::NotFound,
        )
        .with_details(serde_json::json!({
            "name": name,
            "nearest": nearest,
        }))
    }

    pub fn unknown_key(key: &str, allowed: &[String]) -> Self {
        let next = if allowed.is_empty() {
            "check the target object with: rendom scene show".to_string()
        } else {
            format!("allowed keys: {}", allowed.join(", "))
        };
        Self::new(
            "scene.unknown_key",
            format!("unknown or invalid key '{key}'"),
            next,
            ExitCode::Usage,
        )
        .with_details(serde_json::json!({
            "key": key,
            "allowed": allowed,
        }))
    }

    pub fn duplicate_name(name: &str) -> Self {
        Self::new(
            "scene.duplicate_name",
            format!("an entry named '{name}' already exists with different content"),
            format!("update it with: rendom scene set {name}.<key> <value>"),
            ExitCode::Conflict,
        )
    }

    pub fn in_use(name: &str, users: &[String]) -> Self {
        let who = users.join(", ");
        Self::new(
            "scene.in_use",
            format!("cannot remove '{name}': still used by {who}"),
            format!("reparent or remove dependent entries first ({who})"),
            ExitCode::RefusedByCheck,
        )
        .with_details(serde_json::json!({
            "name": name,
            "used_by": users,
        }))
    }

    pub fn no_revision(requested: u64, last_ten: &[u64]) -> Self {
        let next = if last_ten.is_empty() {
            "no revisions exist yet; create a scene with: rendom scene new <file>".to_string()
        } else {
            let list = last_ten
                .iter()
                .map(|r| r.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            format!("last revisions: {list}; inspect with: rendom scene log")
        };
        Self::new(
            "scene.no_revision",
            format!("revision {requested} does not exist"),
            next,
            ExitCode::NotFound,
        )
        .with_details(serde_json::json!({
            "requested_rev": requested,
            "last_revisions": last_ten,
        }))
    }

    pub fn variant_not_found(name: &str, existing: &[String]) -> Self {
        let next = if existing.is_empty() {
            format!("no variants exist; create one with: rendom variant new {name} --set K V")
        } else {
            format!("existing variants: {}", existing.join(", "))
        };
        Self::new(
            "variant.not_found",
            format!("variant '{name}' does not exist"),
            next,
            ExitCode::NotFound,
        )
    }

    pub fn variant_exists(name: &str) -> Self {
        Self::new(
            "variant.exists",
            format!("variant '{name}' already exists with different values"),
            format!("drop it first with: rendom variant rm {name}; or choose another name"),
            ExitCode::Conflict,
        )
    }

    pub fn variant_conflict(name: &str, conflicts: Vec<VariantConflict>) -> Self {
        let summary = conflicts
            .iter()
            .map(|c| {
                format!(
                    "{}: scene has {}, variant wants {} (base was {})",
                    c.what, c.scene_value, c.variant_value, c.base_value
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        let next = format!(
            "resolve conflicts by recreating the variant against the current scene or dropping it: rendom variant rm {name}"
        );
        let details = serde_json::json!({
            "variant": name,
            "conflicts": conflicts,
        });
        Self::new(
            "variant.conflict",
            format!("variant '{name}' conflicts with scene changes: {summary}"),
            next,
            ExitCode::Conflict,
        )
        .with_details(details)
    }
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {} (next: {})", self.code, self.message, self.next)
    }
}

impl std::error::Error for StoreError {}
