use super::regions::{FormulaRef, HistoryEntry, RoundManifest, file_sha256};
use super::studio::{Studio, use_cpu};
use super::*;
use rendom_model::{ModelSpec, PartSpec, Primitive, Region, RegionKind, Regions, Wear};
use std::collections::BTreeMap;

pub(super) fn is_parts_spec(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().ends_with(".parts.json"))
}

pub(super) fn is_parts_round(path: &Path) -> bool {
    if is_parts_spec(path) {
        return true;
    }
    if let Ok((_, manifest)) = RoundManifest::load(path) {
        return manifest.parts_spec.is_some();
    }
    false
}

#[derive(Clone)]
struct PartWay {
    label: String,
    kind: PartWayKind,
    bake_map: bool,
}

#[derive(Clone)]
enum PartWayKind {
    Base,
    BevelMm(f32),
    BevelScale(f32),
    Segments(u32),
    WearMm(f32),
}

impl PartWay {
    fn parse(raw: &str, words: &Words) -> Result<Self, Error> {
        let trimmed = raw.trim();
        let (core, bake_map) = if let Some(prefix) = trimmed.strip_suffix("+map") {
            (prefix.trim(), true)
        } else if trimmed.eq_ignore_ascii_case("map") {
            ("base", true)
        } else {
            (trimmed, false)
        };
        let lower = core.to_ascii_lowercase();
        let kind = if lower == "base" || lower == "source" {
            PartWayKind::Base
        } else if let Some(val) = lower.strip_prefix("bevel:") {
            if let Some(scale) = val.strip_prefix('x') {
                let f = scale
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite() && *v > 0.05 && *v <= 5.0)
                    .ok_or_else(|| words.wrong(format!("invalid bevel scale {raw:?}")))?;
                PartWayKind::BevelScale(f)
            } else {
                let mm = val
                    .strip_suffix("mm")
                    .unwrap_or(val)
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 100.0)
                    .ok_or_else(|| words.wrong(format!("invalid bevel width {raw:?}")))?;
                PartWayKind::BevelMm(mm)
            }
        } else if let Some(val) = lower
            .strip_prefix("seg:")
            .or_else(|| lower.strip_prefix("segments:"))
        {
            let segs = val
                .parse::<u32>()
                .ok()
                .filter(|&n| (1..=3).contains(&n))
                .ok_or_else(|| words.wrong("bevel segments must be 1, 2 or 3"))?;
            PartWayKind::Segments(segs)
        } else if let Some(val) = lower.strip_prefix("wear:") {
            let mm = val
                .strip_suffix("mm")
                .unwrap_or(val)
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 30.0)
                .ok_or_else(|| words.wrong(format!("invalid wear amount {raw:?}")))?;
            PartWayKind::WearMm(mm)
        } else {
            return Err(words.wrong(format!(
                "unknown parts way {raw:?}; use base, bevel:4mm, bevel:x0.7, seg:2, wear:2mm, or add +map"
            )));
        };
        Ok(Self {
            label: trimmed.to_owned(),
            kind,
            bake_map,
        })
    }

    fn apply(&self, base: &ModelSpec) -> ModelSpec {
        let mut spec = base.clone();
        match self.kind {
            PartWayKind::Base => {}
            PartWayKind::BevelMm(mm) => {
                for part in &mut spec.parts {
                    if !matches!(part.primitive, Primitive::Knob { .. }) {
                        part.bevel_mm = mm;
                    }
                }
            }
            PartWayKind::BevelScale(factor) => {
                for part in &mut spec.parts {
                    if part.bevel_mm > 0.0 {
                        part.bevel_mm = (part.bevel_mm * factor).clamp(1.0, 80.0);
                    }
                }
            }
            PartWayKind::Segments(segs) => {
                for part in &mut spec.parts {
                    if part.bevel_mm > 0.0 {
                        part.bevel_segments = segs;
                    }
                }
            }
            PartWayKind::WearMm(mm) => {
                for part in &mut spec.parts {
                    part.wear = (mm > 0.0).then_some(Wear {
                        seed: 1,
                        amount_mm: mm,
                        frequency: 24.0,
                    });
                }
            }
        }
        spec
    }
}

fn bake_parts_map(
    mesh: &Mesh,
    heavy: Option<&Mesh>,
    map_size: u32,
    formula: Option<(&str, &Path, Vec3)>,
    studio: &mut Studio,
) -> Result<Mesh, Error> {
    let scratch = tempfile::tempdir().map_err(|e| path_error(Path::new("temp"), e))?;
    let maps_dir = scratch.path().join("maps");
    let padding = (map_size / 64).clamp(8, 16);
    if let Some((function, file, origin)) = formula {
        let cached = studio.open_formula(function, file, origin)?;
        let field = &mut cached.field;
        let mut distance = |points: &[Vec3]| {
            Ok(field
                .ask(points)?
                .into_iter()
                .map(|(v, _)| v)
                .collect::<Vec<_>>())
        };
        let formula_arg = rendom_model::Formula {
            distance: &mut distance,
            origin,
            colour: None,
            pattern: None,
        };
        let (baked, _) =
            rendom_model::formula_maps(mesh, map_size, padding, &maps_dir, formula_arg)?;
        Ok(baked)
    } else if let Some(heavy) = heavy {
        let (baked, _) = rendom_model::maps(heavy, mesh, map_size, padding, &maps_dir)?;
        Ok(baked)
    } else {
        Err(Error::new(
            Failure::Usage,
            "cli.usage",
            "baking maps on a parts model needs --function NAME=FILE.slang or --against HEAVY.glb",
            "pass --function NAME=FILE.slang --origin X,Y,Z",
        ))
    }
}

fn parts_regions(mesh: &Mesh) -> Regions {
    let mut face_region = vec![1u32; mesh.triangles.len()];
    let mut regions = Vec::with_capacity(mesh.parts.len());
    for (idx, part) in mesh.parts.iter().enumerate() {
        let id = (idx + 1) as u32;
        let start = part.first as usize;
        let end = (start + part.count as usize).min(mesh.triangles.len());
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for (fi, slot) in face_region[start..end].iter_mut().enumerate() {
            *slot = id;
            for vi in mesh.triangles[start + fi] {
                let p = mesh.corners[vi as usize].place;
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        let centre_m = if lo[0].is_finite() {
            std::array::from_fn(|k| 0.5 * (lo[k] + hi[k]))
        } else {
            mesh.middle()
        };
        let size_m = if lo[0].is_finite() {
            std::array::from_fn(|k| hi[k] - lo[k])
        } else {
            [0.0; 3]
        };
        regions.push(Region {
            id,
            name: part.node.clone(),
            kind: RegionKind::Flat,
            centre_m,
            size_m,
            triangles: end.saturating_sub(start),
            normal: [0.0, 0.0, 1.0],
        });
    }
    Regions {
        source_digest: rendom_core::Digest::of(&[]),
        face_region,
        regions,
        borders: Vec::new(),
    }
}

fn reference_for_parts(
    spec_path: &Path,
    base_mesh: &Mesh,
    against: Option<&Path>,
) -> Result<(Arc<Reference>, bool), Error> {
    if let Some(heavy_path) = against {
        let heavy = rendom_model::read(heavy_path)?;
        let preview = RoundReference::new(&heavy)?;
        let regions = parts_regions(base_mesh);
        let base_preview = RoundReference::new(base_mesh)?;
        let (region_pixels, region_tags) = base_preview.region_panel(&regions);
        let canonical =
            std::fs::canonicalize(heavy_path).unwrap_or_else(|_| heavy_path.to_path_buf());
        return Ok((
            Arc::new(Reference {
                source: canonical,
                region_error_mm: 3.0,
                mesh: heavy,
                preview,
                regions,
                region_pixels,
                region_tags,
            }),
            true,
        ));
    }
    let preview = RoundReference::new(base_mesh)?;
    let regions = parts_regions(base_mesh);
    let (region_pixels, region_tags) = preview.region_panel(&regions);
    let canonical = std::fs::canonicalize(spec_path).unwrap_or_else(|_| spec_path.to_path_buf());
    Ok((
        Arc::new(Reference {
            source: canonical,
            region_error_mm: 3.0,
            mesh: base_mesh.clone(),
            preview,
            regions,
            region_pixels,
            region_tags,
        }),
        false,
    ))
}

pub(super) fn try_parts(words: &Words, spec_path: &Path, studio: &mut Studio) -> Answer {
    let base_spec = rendom_model::read_parts_spec(spec_path)?;
    let (base_mesh, _) = rendom_model::build_parts(&base_spec)?;
    let formula = parse_formula(words)?;
    let against = words.get("--against").map(Path::new);
    let map_size = words.number::<u32>("--map-size")?.unwrap_or(512);
    let (reference, has_heavy) = reference_for_parts(spec_path, &base_mesh, against)?;

    let ways = if let Some(list) = words.get("--ways") {
        list.split(',')
            .map(|s| PartWay::parse(s, words))
            .collect::<Result<Vec<_>, _>>()?
    } else if formula.is_some() || has_heavy {
        vec![
            PartWay::parse("base", words)?,
            PartWay::parse("bevel:x0.7", words)?,
            PartWay::parse("bevel:x1.3", words)?,
            PartWay::parse("seg:1", words)?,
            PartWay::parse("wear:2mm", words)?,
            PartWay::parse("base+map", words)?,
        ]
    } else {
        vec![
            PartWay::parse("base", words)?,
            PartWay::parse("bevel:4mm", words)?,
            PartWay::parse("bevel:8mm", words)?,
            PartWay::parse("seg:1", words)?,
            PartWay::parse("seg:3", words)?,
            PartWay::parse("wear:2mm", words)?,
        ]
    };
    if !(1..=8).contains(&ways.len()) {
        return Err(words.wrong("choose at most eight ways"));
    }

    let mut specs = Vec::with_capacity(ways.len());
    let mut columns = Vec::with_capacity(ways.len());
    for way in &ways {
        let variant_spec = way.apply(&base_spec);
        let built = rendom_model::build_parts(&variant_spec).and_then(|(mut mesh, _)| {
            if way.bake_map {
                let f = formula.as_ref().map(|(n, p, o)| (n.as_str(), p.as_path(), *o));
                let heavy_opt = has_heavy.then_some(&reference.mesh);
                mesh = bake_parts_map(&mesh, heavy_opt, map_size, f, studio)?;
            }
            let preview = if let Some((name, file, origin)) = formula.as_ref() {
                let cached = studio.open_formula(name, file, *origin)?;
                let field = &mut cached.field;
                let mut dist = |points: &[Vec3]| {
                    Ok(field
                        .ask(points)?
                        .into_iter()
                        .map(|(v, _)| v)
                        .collect::<Vec<_>>())
                };
                reference.preview.inspect_with_formula(
                    &reference.mesh,
                    &mesh,
                    Some((&mut dist, *origin)),
                )?
            } else {
                reference.preview.inspect(&reference.mesh, &mesh)?
            };
            Ok(Candidate {
                mesh,
                preview,
                shaded_gpu: None,
            })
        });
        specs.push(variant_spec);
        let label = if way.bake_map && formula.is_some() {
            format!("{} (formula)", way.label)
        } else {
            way.label.clone()
        };
        columns.push(Column {
            label,
            result: built,
            diff_note: None,
        });
    }

    let folder = out(words, spec_path, "try");
    let stage = stage(&folder)?;
    let stage_path = stage.path();
    let mut glb_paths = Vec::with_capacity(columns.len());
    for (i, (column, variant_spec)) in columns.iter().zip(&specs).enumerate() {
        let id = letter(i);
        rendom_model::write_parts_spec(&stage_path.join(format!("{id}.parts.json")), variant_spec)?;
        match &column.result {
            Ok(cand) => {
                let path = stage_path.join(format!("{id}.glb"));
                rendom_model::write(&path, &cand.mesh)?;
                glb_paths.push(path);
            }
            Err(_) => glb_paths.push(PathBuf::new()),
        }
    }

    let cpu_only = use_cpu(words);
    render_column_shaded(&mut columns, &glb_paths, &reference, studio, cpu_only)?;

    let mut ways_json = Vec::new();
    for (i, column) in columns.iter().enumerate() {
        let id = letter(i);
        let mut row = json!({
            "id": id.to_string(),
            "way": column.label.split(' ').next().unwrap_or(&column.label),
            "spec": format!("{id}.parts.json"),
        });
        match &column.result {
            Ok(cand) => {
                row["file"] = json!(format!("{id}.glb"));
                row["metrics"] = json!(cand.preview.metrics);
                row["verdict"] = json!({
                    "accepted": cand.preview.verdict.accepted,
                    "summary": cand.preview.verdict.summary(),
                    "reasons": cand.preview.verdict.reasons,
                    "cures": cand.preview.verdict.cures,
                });
                if !cand.preview.face_fights.is_empty() {
                    row["face_fights"] = json!(cand.preview.face_fights);
                }
                if !cand.preview.bevel_checks.is_empty() {
                    row["bevel_checks"] = json!(cand.preview.bevel_checks);
                }
            }
            Err(err) => row["error"] = json!(err),
        }
        ways_json.push(row);
    }

    let error_label = if formula.is_some() {
        "Formula error"
    } else {
        "Surface error"
    };
    let empty_names = BTreeMap::new();
    sheet(
        &stage_path.join("sheet.png"),
        &columns,
        &reference,
        &empty_names,
        error_label,
    )?;

    let best_accepted = columns
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            c.result
                .as_ref()
                .ok()
                .filter(|cand| cand.preview.verdict.accepted)
                .map(|cand| (i, cand.preview.metrics))
        })
        .min_by(|(_, a), (_, b)| {
            a.shading_rms
                .total_cmp(&b.shading_rms)
                .then_with(|| a.max_sampled_mm.total_cmp(&b.max_sampled_mm))
                .then_with(|| a.triangles.cmp(&b.triangles))
        })
        .map(|(i, _)| letter(i));
    let stop_note = if best_accepted.is_none() {
        Some("No parts variant passed quality rules")
    } else {
        None
    };

    let canonical_spec =
        std::fs::canonicalize(spec_path).unwrap_or_else(|_| spec_path.to_path_buf());
    let manifest = json!({
        "version": 1,
        "source": reference.source,
        "parts_spec": canonical_spec,
        "region_error_mm": 3.0,
        "formula": formula.as_ref().map(|(function, file, origin)| json!({
            "function": function,
            "file": file,
            "origin": origin,
        })),
        "ways": ways_json,
        "regions": reference.region_summaries(),
        "region_names": {},
        "history": [],
    });
    write_json_atomic(&manifest, &stage_path.join("rounds.json"))?;
    std::fs::rename(stage_path, &folder).map_err(|e| path_error(&folder, e))?;

    let next = match best_accepted {
        Some(col) => vec![format!(
            "rendom model edit {} --do \"all bevel 6mm\"",
            quoted(&shown(&folder.join(format!("{col}.parts.json"))))
        )],
        None => {
            let mut lines = Vec::new();
            if let Some(cure) = columns.iter().find_map(|c| {
                c.result
                    .as_ref()
                    .ok()
                    .and_then(|cand| cand.preview.verdict.cures.first().cloned())
            }) {
                lines.push(format!("Cure: {cure}"));
            }
            lines.push(format!(
                "rendom model edit {} --do \"all bevel 4mm\"",
                quoted(&shown(&canonical_spec))
            ));
            lines
        }
    };
    let data = json!({
        "picture": shown(&folder.join("sheet.png")),
        "rounds": shown(&folder.join("rounds.json")),
        "ways": ways_json,
        "parts": base_spec.parts.len(),
        "error_reference": if formula.is_some() { "formula distance" } else { "parts surface" },
        "stop": stop_note,
    });
    Ok((data, next))
}

enum PartEditOp {
    BevelMm(String, f32),
    Segments(String, u32),
    Corners(String, u32),
    Taper(String, [f32; 2]),
    Lean(String, [f32; 2]),
    BendDeg(String, f32),
    Wear(String, Option<f32>),
    At(String, [f32; 3]),
    Move(String, [f32; 3]),
    Rotate(String, [f32; 3]),
    Size(String, [f32; 3]),
    Map,
}

fn parse_vec2(raw: &str, words: &Words) -> Result<[f32; 2], Error> {
    let vals: Vec<f32> = raw
        .split(',')
        .map(|s| s.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| words.wrong(format!("expected number or X,Y pair, got {raw:?}")))?;
    match vals.as_slice() {
        [a] if a.is_finite() => Ok([*a, *a]),
        [a, b] if a.is_finite() && b.is_finite() => Ok([*a, *b]),
        _ => Err(words.wrong(format!("expected 1 or 2 finite numbers, got {raw:?}"))),
    }
}

fn parse_vec3(raw: &str, words: &Words) -> Result<[f32; 3], Error> {
    let vals: Vec<f32> = raw
        .split(',')
        .map(|s| s.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| words.wrong(format!("expected X,Y,Z numbers, got {raw:?}")))?;
    match vals.as_slice() {
        [a, b, c] if a.is_finite() && b.is_finite() && c.is_finite() => Ok([*a, *b, *c]),
        _ => Err(words.wrong(format!("expected three finite numbers X,Y,Z, got {raw:?}"))),
    }
}

fn parse_part_ops(raw: &str, words: &Words) -> Result<Vec<PartEditOp>, Error> {
    let mut ops = Vec::new();
    for piece in raw.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let tokens: Vec<&str> = piece.split_whitespace().collect();
        if tokens.len() == 1 && tokens[0].eq_ignore_ascii_case("map") {
            ops.push(PartEditOp::Map);
            continue;
        }
        let [target, prop, val] = tokens.as_slice() else {
            return Err(words.wrong(format!(
                "expected 'PART PROPERTY VALUE' (for example 'seat bevel 6mm' or 'legs taper 0.9'), got {piece:?}"
            )));
        };
        let target = (*target).to_owned();
        let lower = prop.to_ascii_lowercase();
        match lower.as_str() {
            "bevel" => {
                let mm = val
                    .strip_suffix("mm")
                    .or_else(|| val.strip_suffix("MM"))
                    .unwrap_or(val)
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite() && (0.0..=100.0).contains(v))
                    .ok_or_else(|| words.wrong(format!("invalid bevel width {val:?}")))?;
                ops.push(PartEditOp::BevelMm(target, mm));
            }
            "seg" | "segments" => {
                let n = val
                    .parse::<u32>()
                    .ok()
                    .filter(|&n| (1..=6).contains(&n))
                    .ok_or_else(|| words.wrong("segments must be an integer 1..=6"))?;
                ops.push(PartEditOp::Segments(target, n));
            }
            "corners" | "corner_segments" => {
                let n = val
                    .parse::<u32>()
                    .ok()
                    .filter(|&n| (1..=16).contains(&n))
                    .ok_or_else(|| words.wrong("corners must be an integer 1..=16"))?;
                ops.push(PartEditOp::Corners(target, n));
            }
            "taper" => ops.push(PartEditOp::Taper(target, parse_vec2(val, words)?)),
            "lean" => {
                let lean = if let Some(deg) = val
                    .strip_suffix("deg")
                    .or_else(|| val.strip_suffix("DEG"))
                {
                    let d = deg
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite() && v.abs() < 60.0)
                        .ok_or_else(|| words.wrong(format!("invalid lean angle {val:?}")))?;
                    [0.0, d.to_radians().tan()]
                } else {
                    parse_vec2(val, words)?
                };
                ops.push(PartEditOp::Lean(target, lean));
            }
            "bend" => {
                let deg = val
                    .strip_suffix("deg")
                    .or_else(|| val.strip_suffix("DEG"))
                    .unwrap_or(val)
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite() && v.abs() <= 180.0)
                    .ok_or_else(|| words.wrong(format!("invalid bend angle {val:?}")))?;
                ops.push(PartEditOp::BendDeg(target, deg));
            }
            "wear" => {
                if val.eq_ignore_ascii_case("off") || *val == "0" || *val == "0mm" {
                    ops.push(PartEditOp::Wear(target, None));
                } else {
                    let mm = val
                        .strip_suffix("mm")
                        .or_else(|| val.strip_suffix("MM"))
                        .unwrap_or(val)
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 30.0)
                        .ok_or_else(|| words.wrong(format!("invalid wear amount {val:?}")))?;
                    ops.push(PartEditOp::Wear(target, Some(mm)));
                }
            }
            "at" => ops.push(PartEditOp::At(target, parse_vec3(val, words)?)),
            "move" => ops.push(PartEditOp::Move(target, parse_vec3(val, words)?)),
            "rotate" => ops.push(PartEditOp::Rotate(target, parse_vec3(val, words)?)),
            "size" => ops.push(PartEditOp::Size(target, parse_vec3(val, words)?)),
            _ => {
                return Err(words.wrong(format!(
                    "unknown part property {prop:?}; use bevel, segments, taper, lean, bend, wear, at, move, rotate, size or map"
                )));
            }
        }
    }
    if ops.is_empty() {
        return Err(words.wrong("--do needs at least one part edit"));
    }
    Ok(ops)
}

fn matching_parts<'a>(spec: &'a mut ModelSpec, selector: &str, words: &Words) -> Result<Vec<&'a mut PartSpec>, Error> {
    let lower = selector.to_ascii_lowercase();
    let stem = lower.strip_suffix('s').unwrap_or(&lower);
    let indices: Vec<usize> = if lower == "all" {
        (0..spec.parts.len()).collect()
    } else {
        let exact: Vec<usize> = spec
            .parts
            .iter()
            .enumerate()
            .filter(|(_, p)| p.name.eq_ignore_ascii_case(&lower))
            .map(|(i, _)| i)
            .collect();
        if !exact.is_empty() {
            exact
        } else {
            spec.parts
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    let n = p.name.to_ascii_lowercase();
                    n.starts_with(&lower) || n.contains(&lower) || (!stem.is_empty() && n.contains(stem))
                })
                .map(|(i, _)| i)
                .collect()
        }
    };
    if indices.is_empty() {
        let known: Vec<&str> = spec.parts.iter().map(|p| p.name.as_str()).collect();
        return Err(words.wrong(format!(
            "no part matched {selector:?}; available: {}",
            known.join(", ")
        )));
    }
    let mut out = Vec::with_capacity(indices.len());
    for (i, part) in spec.parts.iter_mut().enumerate() {
        if indices.contains(&i) {
            out.push(part);
        }
    }
    Ok(out)
}

pub(super) fn edit_parts(words: &Words, input_path: &Path, studio: &mut Studio) -> Answer {
    let do_text = words
        .get("--do")
        .ok_or_else(|| words.wrong("give --do \"OPS\""))?;
    let ops = parse_part_ops(do_text, words)?;

    let is_spec_file = is_parts_spec(input_path);
    let (existing_dir, mut manifest) = if is_spec_file {
        let canonical =
            std::fs::canonicalize(input_path).map_err(|e| path_error(input_path, e))?;
        (
            None,
            RoundManifest {
                version: 1,
                source: canonical.clone(),
                parts_spec: Some(canonical),
                region_error_mm: 3.0,
                formula: None,
                ways: Vec::new(),
                regions: Vec::new(),
                region_names: BTreeMap::new(),
                history: Vec::new(),
            },
        )
    } else {
        let (dir, m) = RoundManifest::load(input_path)?;
        (Some(dir), m)
    };

    let from_num = words.number::<u32>("--from")?;
    let base_entry = match from_num {
        Some(n) => Some(
            manifest
                .history
                .iter()
                .find(|h| h.round == n)
                .cloned()
                .ok_or_else(|| words.wrong(format!("round {n} was not found in history")))?,
        ),
        None => manifest.history.last().cloned(),
    };

    let (before_label, base_spec) = if let Some(ref entry) = base_entry {
        let dir = existing_dir.as_ref().expect("history comes from round dir");
        let spec_file = entry
            .spec_file
            .as_ref()
            .map(|f| dir.join(f))
            .unwrap_or_else(|| manifest.parts_spec.clone().unwrap());
        (
            format!("before (r{})", entry.round),
            rendom_model::read_parts_spec(&spec_file)?,
        )
    } else {
        let spec_path = manifest.parts_spec.as_ref().expect("parts_spec set");
        (
            "before (base)".into(),
            rendom_model::read_parts_spec(spec_path)?,
        )
    };

    let mut edited_spec = base_spec.clone();
    let mut want_map = words.has("--map");
    let mut op_labels = Vec::new();
    for op in &ops {
        match op {
            PartEditOp::BevelMm(sel, mm) => {
                for part in matching_parts(&mut edited_spec, sel, words)? {
                    part.bevel_mm = *mm;
                }
                op_labels.push(format!("{sel} bevel {mm}mm"));
            }
            PartEditOp::Segments(sel, n) => {
                for part in matching_parts(&mut edited_spec, sel, words)? {
                    match &mut part.primitive {
                        Primitive::Knob { segments, .. } => *segments = (*n).clamp(2, 6),
                        _ => part.bevel_segments = (*n).clamp(1, 3),
                    }
                }
                op_labels.push(format!("{sel} segments {n}"));
            }
            PartEditOp::Corners(sel, n) => {
                for part in matching_parts(&mut edited_spec, sel, words)? {
                    if let Primitive::Frame {
                        corner_segments, ..
                    } = &mut part.primitive
                    {
                        *corner_segments = (*n).clamp(1, 16);
                    }
                }
                op_labels.push(format!("{sel} corners {n}"));
            }
            PartEditOp::Taper(sel, t) => {
                for part in matching_parts(&mut edited_spec, sel, words)? {
                    part.taper = *t;
                }
                op_labels.push(format!("{sel} taper {},{}", t[0], t[1]));
            }
            PartEditOp::Lean(sel, l) => {
                for part in matching_parts(&mut edited_spec, sel, words)? {
                    part.lean = *l;
                }
                op_labels.push(format!("{sel} lean {:.3},{:.3}", l[0], l[1]));
            }
            PartEditOp::BendDeg(sel, deg) => {
                for part in matching_parts(&mut edited_spec, sel, words)? {
                    part.bend_deg = *deg;
                }
                op_labels.push(format!("{sel} bend {deg}deg"));
            }
            PartEditOp::Wear(sel, amount) => {
                for part in matching_parts(&mut edited_spec, sel, words)? {
                    part.wear = amount.map(|mm| Wear {
                        seed: 1,
                        amount_mm: mm,
                        frequency: 24.0,
                    });
                }
                op_labels.push(match amount {
                    Some(mm) => format!("{sel} wear {mm}mm"),
                    None => format!("{sel} wear off"),
                });
            }
            PartEditOp::At(sel, p) => {
                for part in matching_parts(&mut edited_spec, sel, words)? {
                    part.at_m = *p;
                }
                op_labels.push(format!("{sel} at {},{},{}", p[0], p[1], p[2]));
            }
            PartEditOp::Move(sel, d) => {
                for part in matching_parts(&mut edited_spec, sel, words)? {
                    for k in 0..3 {
                        part.at_m[k] += d[k];
                    }
                }
                op_labels.push(format!("{sel} move {},{},{}", d[0], d[1], d[2]));
            }
            PartEditOp::Rotate(sel, r) => {
                for part in matching_parts(&mut edited_spec, sel, words)? {
                    part.rotate_deg = *r;
                }
                op_labels.push(format!("{sel} rotate {},{},{}", r[0], r[1], r[2]));
            }
            PartEditOp::Size(sel, s) => {
                for part in matching_parts(&mut edited_spec, sel, words)? {
                    match &mut part.primitive {
                        Primitive::Board { size_m } | Primitive::Hewn { size_m, .. } => {
                            *size_m = *s;
                        }
                        Primitive::Roof {
                            bottom_m,
                            top_m,
                            height_m,
                        } => {
                            let sx = s[0] / bottom_m[0].max(1e-4);
                            let sy = s[1] / bottom_m[1].max(1e-4);
                            *bottom_m = [s[0], s[1]];
                            *top_m = [top_m[0] * sx, top_m[1] * sy];
                            *height_m = s[2];
                        }
                        Primitive::Knob { radius_m, .. } => {
                            *radius_m = [s[0] * 0.5, s[1] * 0.5, s[2] * 0.5];
                        }
                        Primitive::Post {
                            radius_m, height_m, ..
                        } => {
                            *radius_m = 0.25 * (s[0] + s[1]);
                            *height_m = s[2];
                        }
                        Primitive::Frame {
                            outer_m,
                            thickness_m,
                            ..
                        } => {
                            *outer_m = [s[0], s[2]];
                            *thickness_m = s[1];
                        }
                        _ => {}
                    }
                }
                op_labels.push(format!("{sel} size {},{},{}", s[0], s[1], s[2]));
            }
            PartEditOp::Map => {
                want_map = true;
                op_labels.push("map".into());
            }
        }
    }

    let formula = match parse_formula(words)? {
        Some(f) => Some(f),
        None => manifest
            .formula
            .as_ref()
            .map(|f| (f.function.clone(), f.file.clone(), f.origin)),
    };
    let against = words.get("--against").map(Path::new).or_else(|| {
        manifest
            .parts_spec
            .as_ref()
            .filter(|p| **p != manifest.source)
            .map(|_| manifest.source.as_path())
    });
    let map_size = words.number::<u32>("--map-size")?.unwrap_or(1024);

    let (before_mesh, _) = rendom_model::build_parts(&base_spec)?;
    let (mut after_mesh, _) = rendom_model::build_parts(&edited_spec)?;
    let (reference, has_heavy) = reference_for_parts(
        manifest.parts_spec.as_deref().unwrap_or(input_path),
        &after_mesh,
        against,
    )?;
    if want_map {
        let f = formula.as_ref().map(|(n, p, o)| (n.as_str(), p.as_path(), *o));
        let heavy_opt = has_heavy.then_some(&reference.mesh);
        after_mesh = bake_parts_map(&after_mesh, heavy_opt, map_size, f, studio)?;
    }

    let inspect_mesh = |mesh: &Mesh, studio: &mut Studio| -> Result<RoundPreview, Error> {
        if let Some((name, file, origin)) = formula.as_ref() {
            let cached = studio.open_formula(name, file, *origin)?;
            let field = &mut cached.field;
            let mut dist = |points: &[Vec3]| {
                Ok(field
                    .ask(points)?
                    .into_iter()
                    .map(|(v, _)| v)
                    .collect::<Vec<_>>())
            };
            reference.preview.inspect_with_formula(
                &reference.mesh,
                mesh,
                Some((&mut dist, *origin)),
            )
        } else {
            reference.preview.inspect(&reference.mesh, mesh)
        }
    };

    let before_preview = inspect_mesh(&before_mesh, studio)?;
    let after_preview = inspect_mesh(&after_mesh, studio)?;
    let next_round = manifest
        .history
        .iter()
        .map(|h| h.round)
        .max()
        .unwrap_or(0)
        + 1;

    let mut columns = vec![
        Column {
            label: before_label,
            result: Ok(Candidate {
                mesh: before_mesh,
                preview: before_preview,
                shaded_gpu: None,
            }),
            diff_note: None,
        },
        Column {
            label: format!("after (r{next_round})"),
            result: Ok(Candidate {
                mesh: after_mesh,
                preview: after_preview,
                shaded_gpu: None,
            }),
            diff_note: None,
        },
    ];

    let in_place = words.get("--out").is_none() && existing_dir.is_some();
    let target_folder = if in_place {
        existing_dir.clone().unwrap()
    } else {
        words.get("--out").map(PathBuf::from).unwrap_or_else(|| {
            if let Some(ref dir) = existing_dir {
                dir.with_extension(format!("r{next_round}"))
            } else {
                input_path.with_extension("edit")
            }
        })
    };

    let snap_rel = format!("history/{next_round:04}.glb");
    let spec_rel = format!("history/{next_round:04}.parts.json");
    let cpu_only = use_cpu(words);
    let error_label = if formula.is_some() {
        "Formula error"
    } else {
        "Surface error"
    };
    let empty_names = BTreeMap::new();

    if let Some((ref name, ref file, origin)) = formula {
        manifest.formula = Some(FormulaRef {
            function: name.clone(),
            file: file.clone(),
            origin,
        });
    }
    if has_heavy {
        manifest.source = reference.source.clone();
    }

    let sha = if in_place {
        let history_dir = target_folder.join("history");
        std::fs::create_dir_all(&history_dir).map_err(|e| path_error(&history_dir, e))?;
        let snap_path = target_folder.join(&snap_rel);
        let spec_snap_path = target_folder.join(&spec_rel);
        let before_tmp = target_folder.join(".before.glb");
        let current_path = target_folder.join("current.glb");
        let current_spec = target_folder.join("current.parts.json");
        rendom_model::write(&before_tmp, &columns[0].result.as_ref().unwrap().mesh)?;
        rendom_model::write(&snap_path, &columns[1].result.as_ref().unwrap().mesh)?;
        rendom_model::write_parts_spec(&spec_snap_path, &edited_spec)?;
        std::fs::copy(&snap_path, &current_path).map_err(|e| path_error(&current_path, e))?;
        std::fs::copy(&spec_snap_path, &current_spec).map_err(|e| path_error(&current_spec, e))?;
        let sha = file_sha256(&snap_path)?;
        render_column_shaded(
            &mut columns,
            &[before_tmp.clone(), current_path],
            &reference,
            studio,
            cpu_only,
        )?;
        let _ = std::fs::remove_file(&before_tmp);
        let before_m = columns[0].result.as_ref().unwrap().preview.metrics;
        let after_m = columns[1].result.as_ref().unwrap().preview.metrics;
        columns[1].diff_note = Some(format_delta(before_m, after_m));
        sheet(
            &target_folder.join("sheet.png"),
            &columns,
            &reference,
            &empty_names,
            error_label,
        )?;
        manifest.regions = reference.region_summaries();
        manifest.history.push(HistoryEntry {
            round: next_round,
            parent: base_entry.as_ref().map(|e| e.round),
            kind: "parts_edit".into(),
            file: snap_rel.clone(),
            spec_file: Some(spec_rel.clone()),
            sha256: sha.clone(),
            ops: op_labels.clone(),
            methods: BTreeMap::new(),
            bevel: None,
        });
        write_json_atomic(
            &serde_json::to_value(&manifest).map_err(|e| path_error(&target_folder, e))?,
            &target_folder.join("rounds.json"),
        )?;
        sha
    } else {
        let stage = stage(&target_folder)?;
        let stage_path = stage.path();
        let history_dir = stage_path.join("history");
        std::fs::create_dir_all(&history_dir).map_err(|e| path_error(&history_dir, e))?;
        if let Some(ref src_dir) = existing_dir {
            for entry in &manifest.history {
                for rel in [Some(&entry.file), entry.spec_file.as_ref()]
                    .into_iter()
                    .flatten()
                {
                    let from = src_dir.join(rel);
                    let to = stage_path.join(rel);
                    if from.is_file() {
                        std::fs::copy(&from, &to).map_err(|e| path_error(&to, e))?;
                    }
                }
            }
        }
        let before_path = stage_path.join("before.glb");
        let current_path = stage_path.join("current.glb");
        let current_spec = stage_path.join("current.parts.json");
        let snap_path = stage_path.join(&snap_rel);
        let spec_snap_path = stage_path.join(&spec_rel);
        rendom_model::write(&before_path, &columns[0].result.as_ref().unwrap().mesh)?;
        rendom_model::write(&snap_path, &columns[1].result.as_ref().unwrap().mesh)?;
        rendom_model::write_parts_spec(&spec_snap_path, &edited_spec)?;
        std::fs::copy(&snap_path, &current_path).map_err(|e| path_error(&current_path, e))?;
        std::fs::copy(&spec_snap_path, &current_spec).map_err(|e| path_error(&current_spec, e))?;
        let sha = file_sha256(&snap_path)?;
        render_column_shaded(
            &mut columns,
            &[before_path, current_path],
            &reference,
            studio,
            cpu_only,
        )?;
        let before_m = columns[0].result.as_ref().unwrap().preview.metrics;
        let after_m = columns[1].result.as_ref().unwrap().preview.metrics;
        columns[1].diff_note = Some(format_delta(before_m, after_m));
        sheet(
            &stage_path.join("sheet.png"),
            &columns,
            &reference,
            &empty_names,
            error_label,
        )?;
        manifest.regions = reference.region_summaries();
        manifest.history.push(HistoryEntry {
            round: next_round,
            parent: base_entry.as_ref().map(|e| e.round),
            kind: "parts_edit".into(),
            file: snap_rel.clone(),
            spec_file: Some(spec_rel.clone()),
            sha256: sha.clone(),
            ops: op_labels.clone(),
            methods: BTreeMap::new(),
            bevel: None,
        });
        write_json_atomic(
            &serde_json::to_value(&manifest).map_err(|e| path_error(stage_path, e))?,
            &stage_path.join("rounds.json"),
        )?;
        std::fs::rename(stage_path, &target_folder).map_err(|e| path_error(&target_folder, e))?;
        sha
    };

    let before_m = columns[0].result.as_ref().unwrap().preview.metrics;
    let after_m = columns[1].result.as_ref().unwrap().preview.metrics;
    let after_preview_ref = &columns[1].result.as_ref().unwrap().preview;
    let verdict = &after_preview_ref.verdict;
    let status = format!(
        "Round {next_round} · {} tris ({:+}) · {} stars · {:.2} mm · {}",
        after_m.triangles,
        after_m.triangles as isize - before_m.triangles as isize,
        after_m.stars,
        after_m.max_sampled_mm,
        verdict.summary()
    );
    let data = json!({
        "picture": shown(&target_folder.join("sheet.png")),
        "file": shown(&target_folder.join("current.glb")),
        "spec": shown(&target_folder.join("current.parts.json")),
        "rounds": shown(&target_folder.join("rounds.json")),
        "round": next_round,
        "parent": base_entry.as_ref().map(|e| e.round),
        "sha256": sha,
        "ops": op_labels,
        "before": before_m,
        "after": after_m,
        "face_fights": after_preview_ref.face_fights,
        "bevel_checks": after_preview_ref.bevel_checks,
        "verdict": {
            "accepted": verdict.accepted,
            "summary": verdict.summary(),
            "reasons": verdict.reasons,
            "cures": verdict.cures,
        },
        "stop": status,
    });
    let next = if verdict.accepted {
        vec![format!(
            "rendom model turn {} {}",
            quoted(&shown(&reference.source)),
            quoted(&shown(&target_folder.join("current.glb")))
        )]
    } else if !verdict.cures.is_empty() {
        let mut lines: Vec<String> = verdict
            .cures
            .iter()
            .take(3)
            .map(|c| format!("Cure: {c}"))
            .collect();
        lines.push(format!(
            "rendom model edit {} --do \"PART move DX,DY,DZ\"",
            quoted(&shown(&target_folder))
        ));
        lines
    } else {
        vec![verdict.next.clone().unwrap_or_else(|| {
            format!(
                "rendom model edit {} --do \"all bevel 4mm\"",
                quoted(&shown(&target_folder))
            )
        })]
    };
    Ok((data, next))
}
