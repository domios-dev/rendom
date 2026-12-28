use super::*;
use rendom_core::Digest;
use rendom_model::{Region, RegionKind, RegionMethod, Regions};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct FormulaRef {
    pub(super) function: String,
    pub(super) file: PathBuf,
    pub(super) origin: [f32; 3],
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "method", rename_all = "snake_case")]
pub(super) enum StoredMethod {
    Keep,
    Flat,
    Even { triangles: usize, adaptive: bool },
    Relax { passes: u32 },
}

impl StoredMethod {
    pub(super) fn to_model(self) -> RegionMethod {
        match self {
            Self::Keep => RegionMethod::Keep,
            Self::Flat => RegionMethod::Flat,
            Self::Even {
                triangles,
                adaptive,
            } => RegionMethod::Even {
                triangles,
                adaptive,
            },
            Self::Relax { passes } => RegionMethod::Relax { passes },
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct HistoryEntry {
    pub(super) round: u32,
    pub(super) parent: Option<u32>,
    pub(super) kind: String,
    pub(super) file: String,
    #[serde(default)]
    pub(super) spec_file: Option<String>,
    pub(super) sha256: String,
    pub(super) ops: Vec<String>,
    pub(super) methods: BTreeMap<u32, StoredMethod>,
    #[serde(default)]
    pub(super) bevel: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct WayRecord {
    pub(super) id: String,
    pub(super) way: String,
    #[serde(default)]
    pub(super) file: Option<String>,
    #[serde(default)]
    pub(super) metrics: Option<Value>,
    #[serde(default)]
    pub(super) error: Option<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct RoundManifest {
    pub(super) version: u32,
    pub(super) source: PathBuf,
    #[serde(default)]
    pub(super) parts_spec: Option<PathBuf>,
    #[serde(default = "default_region_error")]
    pub(super) region_error_mm: f32,
    #[serde(default)]
    pub(super) formula: Option<FormulaRef>,
    #[serde(default)]
    pub(super) ways: Vec<WayRecord>,
    #[serde(default)]
    pub(super) regions: Vec<Value>,
    #[serde(default)]
    pub(super) region_names: BTreeMap<u32, String>,
    #[serde(default)]
    pub(super) history: Vec<HistoryEntry>,
}

fn default_region_error() -> f32 {
    3.0
}

impl RoundManifest {
    pub(super) fn load(path: &Path) -> Result<(PathBuf, Self), Error> {
        let (folder, manifest_path) = if path.is_dir() {
            (path.to_path_buf(), path.join("rounds.json"))
        } else {
            let folder = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."))
                .to_path_buf();
            (folder, path.to_path_buf())
        };
        let bytes = std::fs::read(&manifest_path).map_err(|e| path_error(&manifest_path, e))?;
        let manifest: Self =
            serde_json::from_slice(&bytes).map_err(|e| path_error(&manifest_path, e))?;
        if manifest.version != 1 {
            return Err(Error::new(
                Failure::Refused,
                "model.round",
                format!("unsupported rounds.json version {}", manifest.version),
                "start a new round with rendom model try",
            ));
        }
        Ok((folder, manifest))
    }

    pub(super) fn way_by_column(&self, col: &str) -> Option<&WayRecord> {
        self.ways
            .iter()
            .find(|w| w.id.eq_ignore_ascii_case(col))
    }
}

pub(super) fn file_sha256(path: &Path) -> Result<String, Error> {
    let bytes = std::fs::read(path).map_err(|e| path_error(path, e))?;
    Ok(Digest::of(&bytes).to_string())
}

/// Resolve a region selector: `r7`, `7`, custom persisted names (`mouth`), `all`, `flat`, `strip`,
/// `free`, spatial names (`top`, `bottom`, `front`, `back`, `left`, `right`), or a picture box (`B:40,55,60,70`).
pub(super) fn resolve_selector(
    spec: &str,
    heavy: &Mesh,
    reference: &RoundReference,
    catalogue: &Regions,
    custom_names: &BTreeMap<u32, String>,
    words: &Words,
) -> Result<Vec<u32>, Error> {
    let mut ids = BTreeSet::new();
    for part in spec.split('+').map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(box_pct) = parse_box_spec(part)? {
            let found = reference.regions_in_box(catalogue, box_pct);
            if found.is_empty() {
                return Err(words.wrong(format!(
                    "picture box {part:?} did not cover any visible region"
                )));
            }
            ids.extend(found);
            continue;
        }
        let lower = part.to_ascii_lowercase();
        match lower.as_str() {
            "all" => ids.extend(catalogue.regions.iter().map(|r| r.id)),
            "flat" => ids.extend(
                catalogue
                    .regions
                    .iter()
                    .filter(|r| r.kind == RegionKind::Flat)
                    .map(|r| r.id),
            ),
            "strip" | "strips" | "bevel" => ids.extend(
                catalogue
                    .regions
                    .iter()
                    .filter(|r| r.kind == RegionKind::Strip)
                    .map(|r| r.id),
            ),
            "free" | "curved" => ids.extend(
                catalogue
                    .regions
                    .iter()
                    .filter(|r| r.kind == RegionKind::Free)
                    .map(|r| r.id),
            ),
            "top" | "upper" | "bottom" | "lower" | "left" | "right" | "front" | "back" => {
                let lo = heavy.bounds[0];
                let hi = heavy.bounds[1];
                let span = [
                    (hi[0] - lo[0]).max(1e-6),
                    (hi[1] - lo[1]).max(1e-6),
                    (hi[2] - lo[2]).max(1e-6),
                ];
                let matched: Vec<u32> = catalogue
                    .regions
                    .iter()
                    .filter(|r| {
                        let rel = [
                            (r.centre_m[0] - lo[0]) / span[0],
                            (r.centre_m[1] - lo[1]) / span[1],
                            (r.centre_m[2] - lo[2]) / span[2],
                        ];
                        match lower.as_str() {
                            "top" | "upper" => rel[2] >= 0.62,
                            "bottom" | "lower" => rel[2] <= 0.38,
                            "left" => rel[0] <= 0.42,
                            "right" => rel[0] >= 0.58,
                            "front" => rel[1] <= 0.45,
                            "back" => rel[1] >= 0.55,
                            _ => false,
                        }
                    })
                    .map(|r| r.id)
                    .collect();
                if matched.is_empty() {
                    return Err(words.wrong(format!(
                        "no region lies in {part:?}; pick an rN label from the sheet or a picture box B:x0,y0,x1,y1"
                    )));
                }
                ids.extend(matched);
            }
            _ => {
                let id = if let Some(rest) = lower.strip_prefix('r') {
                    rest.parse::<u32>().ok()
                } else {
                    lower.parse::<u32>().ok()
                };
                if let Some((&id, _)) = custom_names
                    .iter()
                    .find(|(_, label)| label.eq_ignore_ascii_case(part))
                    && catalogue.regions.iter().any(|r| r.id == id)
                {
                    ids.insert(id);
                } else if let Some(id) = id
                    && catalogue.regions.iter().any(|r| r.id == id)
                {
                    ids.insert(id);
                } else if let Some(region) = catalogue
                    .regions
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(part))
                {
                    ids.insert(region.id);
                } else {
                    let known: Vec<_> = catalogue
                        .regions
                        .iter()
                        .take(8)
                        .map(|r| r.name.as_str())
                        .collect();
                    return Err(words.wrong(format!(
                        "unknown region {part:?}; available include {} (or use a box like B:40,55,60,70)",
                        known.join(", ")
                    )));
                }
            }
        }
    }
    if ids.is_empty() {
        return Err(words.wrong(format!("empty region selector {spec:?}")));
    }
    Ok(ids.into_iter().collect())
}

/// Parse `B:40,55,60,70`, `box:40,55,60,70`, or `40,55,60,70` into `[x0, y0, x1, y1]`.
fn parse_box_spec(spec: &str) -> Result<Option<[f32; 4]>, Error> {
    let coords = if let Some((prefix, rest)) = spec.split_once(':') {
        let valid_prefix = prefix.eq_ignore_ascii_case("box")
            || (prefix.len() == 1 && prefix.bytes().all(|b| b.is_ascii_alphabetic()));
        if !valid_prefix || !rest.contains(',') {
            return Ok(None);
        }
        rest
    } else if spec.contains(',') {
        spec
    } else {
        return Ok(None);
    };
    let nums: Vec<f32> = coords
        .split(',')
        .map(|s| s.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            Error::new(
                Failure::Usage,
                "cli.usage",
                format!("invalid picture box {spec:?}; expected four percentages x0,y0,x1,y1"),
                "use B:40,55,60,70 with coordinates from 0 to 100",
            )
        })?;
    if nums.len() != 4 || nums.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 100.0) {
        return Err(Error::new(
            Failure::Usage,
            "cli.usage",
            format!("picture box {spec:?} needs four percentages in 0..100"),
            "use B:40,55,60,70",
        ));
    }
    Ok(Some([nums[0], nums[1], nums[2], nums[3]]))
}

/// Convert a column way (and optional density multiplier) into a `StoredMethod` for one region.
pub(super) fn method_from_way(
    way: Way,
    region: &Region,
    total_faces: usize,
    factor: f32,
) -> StoredMethod {
    let scaled = |target_total: usize| -> usize {
        let share = (target_total as f32) * (region.triangles as f32 / total_faces.max(1) as f32);
        (share * factor).round().max(8.0) as usize
    };
    let factor_is_one = (factor - 1.0).abs() < 1e-3;
    match way {
        Way::Source => {
            if factor_is_one {
                StoredMethod::Keep
            } else {
                StoredMethod::Even {
                    triangles: ((region.triangles as f32) * factor).round().max(8.0) as usize,
                    adaptive: false,
                }
            }
        }
        Way::Light(n) | Way::Mapped(n) | Way::Even(n, false) => StoredMethod::Even {
            triangles: scaled(n),
            adaptive: false,
        },
        Way::Even(n, true) => StoredMethod::Even {
            triangles: scaled(n),
            adaptive: true,
        },
        Way::Mixed(_) => {
            if region.kind == RegionKind::Flat && factor_is_one {
                StoredMethod::Flat
            } else {
                StoredMethod::Even {
                    triangles: ((region.triangles as f32) * 0.35 * factor)
                        .round()
                        .max(8.0) as usize,
                    adaptive: true,
                }
            }
        }
        Way::Planar(_) => {
            if region.kind == RegionKind::Flat && factor_is_one {
                StoredMethod::Flat
            } else if factor_is_one {
                StoredMethod::Keep
            } else {
                StoredMethod::Even {
                    triangles: ((region.triangles as f32) * factor).round().max(8.0) as usize,
                    adaptive: false,
                }
            }
        }
    }
}

/// Parse a target such as `C`, `A`, `C:x2`, `C:x0.5`, `flat`, `keep`, `even:400`, `adaptive:400`, `relax:3`.
pub(super) fn parse_region_target(
    target: &str,
    manifest: Option<&RoundManifest>,
    region: &Region,
    total_faces: usize,
    words: &Words,
) -> Result<StoredMethod, Error> {
    let trimmed = target.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower == "keep" || lower == "source" {
        return Ok(StoredMethod::Keep);
    }
    if lower == "flat" {
        return Ok(StoredMethod::Flat);
    }
    if lower == "relax" {
        return Ok(StoredMethod::Relax { passes: 3 });
    }
    if let Some(rest) = lower.strip_prefix("relax:") {
        let passes = rest
            .parse::<u32>()
            .ok()
            .filter(|&p| (1..=16).contains(&p))
            .ok_or_else(|| words.wrong("relax passes must be between 1 and 16"))?;
        return Ok(StoredMethod::Relax { passes });
    }
    if let Some(rest) = lower
        .strip_prefix("even:")
        .or_else(|| lower.strip_prefix("adaptive:"))
    {
        let adaptive = lower.starts_with("adaptive:");
        let triangles = rest
            .parse::<usize>()
            .ok()
            .filter(|&n| n >= 8)
            .ok_or_else(|| words.wrong("even/adaptive region target needs at least 8 triangles"))?;
        return Ok(StoredMethod::Even {
            triangles,
            adaptive,
        });
    }
    // Check column letter with optional `:x2` / `:x0.5` / `:flat` / `:relax` modifier.
    let (head, modifier) = match trimmed.split_once(':') {
        Some((h, m)) => (h.trim(), Some(m.trim())),
        None => (trimmed, None),
    };
    if let Some(manifest) = manifest
        && let Some(record) = manifest.way_by_column(head)
    {
        let way = Way::parse(&record.way, words)?;
        let factor = match modifier {
            None => 1.0,
            Some(m) if m.eq_ignore_ascii_case("flat") => return Ok(StoredMethod::Flat),
            Some(m) if m.eq_ignore_ascii_case("keep") => return Ok(StoredMethod::Keep),
            Some(m) if m.eq_ignore_ascii_case("relax") => {
                return Ok(StoredMethod::Relax { passes: 3 });
            }
            Some(m) => parse_density_factor(m, words)?,
        };
        return Ok(method_from_way(way, region, total_faces, factor));
    }
    if let Ok(way) = Way::parse(trimmed, words) {
        return Ok(method_from_way(way, region, total_faces, 1.0));
    }
    Err(words.wrong(format!(
        "unknown region target {target:?}; use a column letter (A, C, C:x2), flat, keep, even:N, or relax:N"
    )))
}

pub(super) fn parse_density_factor(raw: &str, words: &Words) -> Result<f32, Error> {
    let cleaned = raw
        .trim()
        .strip_prefix('x')
        .or_else(|| raw.trim().strip_prefix('X'))
        .or_else(|| raw.trim().strip_suffix('x'))
        .or_else(|| raw.trim().strip_suffix('X'))
        .unwrap_or(raw.trim());
    let factor = cleaned
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.05 && *v <= 16.0)
        .ok_or_else(|| {
            words.wrong(format!(
                "invalid density factor {raw:?}; use e.g. x2 or x0.5"
            ))
        })?;
    Ok(factor)
}

/// Apply `remesh_regions` with the stored method map, automatically falling back to `Keep` on
/// non-flat regions if `Flat` was requested on a whole-class selection, while refusing explicit bad IDs.
pub(super) fn apply_region_methods(
    heavy: &Mesh,
    catalogue: &Regions,
    methods: &BTreeMap<u32, StoredMethod>,
    error_mm: f32,
) -> Result<(Mesh, Vec<rendom_model::RegionalChange>), Error> {
    let model_methods: BTreeMap<u32, RegionMethod> = methods
        .iter()
        .map(|(&id, &method)| (id, method.to_model()))
        .collect();
    rendom_model::remesh_regions(heavy, catalogue, &model_methods, error_mm)
}

/// Default method map where every region starts from `Keep` (or a base column way).
pub(super) fn base_methods(
    catalogue: &Regions,
    total_faces: usize,
    way: Option<Way>,
) -> BTreeMap<u32, StoredMethod> {
    catalogue
        .regions
        .iter()
        .map(|region| {
            let method = match way {
                Some(way) => method_from_way(way, region, total_faces, 1.0),
                None => StoredMethod::Keep,
            };
            (region.id, method)
        })
        .collect()
}

/// Parse repeatable `--name r3=mouth` assignments and validate region IDs against the catalogue.
pub(super) fn parse_region_names(
    words: &Words,
    catalogue: &Regions,
    existing: &BTreeMap<u32, String>,
) -> Result<BTreeMap<u32, String>, Error> {
    let mut names = existing.clone();
    for (flag, value) in words.given() {
        if flag != "--name" {
            continue;
        }
        apply_name_assignment(value, catalogue, &mut names, words)?;
    }
    Ok(names)
}

pub(super) fn apply_name_assignment(
    value: &str,
    catalogue: &Regions,
    names: &mut BTreeMap<u32, String>,
    words: &Words,
) -> Result<(u32, String), Error> {
    let (raw_id, raw_label) = value
        .split_once('=')
        .ok_or_else(|| words.wrong(format!("invalid --name {value:?}; expected r3=mouth")))?;
    let raw_id = raw_id.trim().to_ascii_lowercase();
    let label = raw_label.trim();
    if label.is_empty()
        || !label
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
    {
        return Err(words.wrong(format!(
            "region name {label:?} must use letters, digits, '-' or '_'"
        )));
    }
    let id = raw_id
        .strip_prefix('r')
        .unwrap_or(&raw_id)
        .parse::<u32>()
        .ok()
        .filter(|&id| catalogue.regions.iter().any(|r| r.id == id))
        .ok_or_else(|| {
            words.wrong(format!(
                "unknown region {raw_id:?} in --name {value:?}"
            ))
        })?;
    names.insert(id, label.to_owned());
    Ok((id, label.to_owned()))
}

/// Nearest region name for a 3D point (used for human-readable error locations).
pub(super) fn nearest_region_name(
    catalogue: &Regions,
    custom_names: &BTreeMap<u32, String>,
    point: [f32; 3],
) -> Option<String> {
    catalogue
        .regions
        .iter()
        .min_by(|a, b| {
            let da = dist2(a.centre_m, point);
            let db = dist2(b.centre_m, point);
            da.total_cmp(&db)
        })
        .map(|r| {
            custom_names
                .get(&r.id)
                .cloned()
                .unwrap_or_else(|| r.name.clone())
        })
}

fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}
