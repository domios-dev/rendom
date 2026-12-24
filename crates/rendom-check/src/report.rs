use serde::{Deserialize, Serialize};

/// Pass/fail outcome of a frame or sequence check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Pass,
    Fail,
}

/// One diagnostic finding produced when a check fails or flags a defect.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckFinding {
    pub check: String,
    pub code: String,
    pub frame_index: Option<u32>,
    pub tick: Option<i64>,
    pub message: String,
    pub next_step: String,
    pub measured: Option<f64>,
    pub limit: Option<f64>,
}

/// JSON-serializable result returned by every check in `rendom-check`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckResult<T> {
    pub check: String,
    pub verdict: Verdict,
    pub metrics: T,
    pub findings: Vec<CheckFinding>,
}

impl<T: Serialize> CheckResult<T> {
    /// Returns `true` when `verdict == Verdict::Pass`.
    pub const fn passed(&self) -> bool {
        matches!(self.verdict, Verdict::Pass)
    }

    /// Serializes the full check result to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).expect("CheckResult serialization cannot fail")
    }

    /// Serializes the full check result to compact JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("CheckResult serialization cannot fail")
    }
}
