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
