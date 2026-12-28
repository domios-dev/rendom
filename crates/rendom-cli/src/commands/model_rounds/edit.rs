use super::regions::*;
use super::studio::{Studio, use_cpu};
use super::*;
use rendom_model::Bevel;

pub(super) const EDIT_COMMAND: Command = Command {
    path: &["model", "edit"],
    topic: "rounds",
    summary: "Apply a list of regional edits in one command with before/after view and history.",
    usage: "rendom model edit ROUND_OR_GLB|SPEC.parts.json --do \"OPS\" [--from N] [--against HEAVY.glb] [--function NAME=FILE.slang] [--origin X,Y,Z] [--map] [--map-size N] [--name ID=NAME]... [--error MM] [--cpu] [--out NEW_FOLDER] [--json]",
    args: &[
        super::JSON_ARG,
        Arg {
            name: "<input>",
            value: "",
            required: true,
            unit: "path",
            default: "none",
            about: "Existing round folder, rounds.json, .parts.json spec, or heavy reference GLB.",
        },
        Arg {
            name: "--do",
            value: "OPS",
            required: true,
            unit: "semicolon-separated",
            default: "none",
            about: "Mesh edits (more/less/relax/flat/keep/even/bevel/name) or parts edits (PART bevel|segments|taper|lean|bend|wear|at|move|rotate|size VALUE; map).",
        },
        Arg {
            name: "--from",
            value: "N",
            required: false,
            unit: "round number",
            default: "latest round",
            about: "Branch from an older round number instead of the latest round.",
        },
        AGAINST_ARG,
        FUNCTION_ARG,
        ORIGIN_ARG,
        MAP_SWITCH_ARG,
        MAP_SIZE_ARG,
        NAME_ARG,
        ERROR_ARG,
        CPU_ARG,
        OUT,
    ],
    example: Example {
        command: "rendom model edit mixed-one --do \"relax r1 1\" --cpu --out edited-one",
        needs_gpu: false,
        expect: "One before/after comparison sheet, closed updated GLB, and versioned round history.",
    },
    errors: ERRORS,
    next: "Inspect with rendom model turn or branch an older round with --from N.",
    needs_gpu: false,
    run: Action::TextOrJson(run_edit),
};

pub(super) const RECALL_COMMAND: Command = Command {
    path: &["model", "recall"],
    topic: "rounds",
    summary: "Restore an older round GLB byte for byte from round history.",
    usage: "rendom model recall ROUND_DIR --round N --out OUT.glb [--json]",
    args: &[
        super::JSON_ARG,
        Arg {
            name: "<round>",
            value: "",
            required: true,
            unit: "path",
            default: "none",
            about: "Round folder or rounds.json containing versioned history.",
        },
        Arg {
            name: "--round",
            value: "N",
            required: true,
            unit: "round number",
            default: "none",
            about: "Saved round number (1, 2, ...) to restore.",
        },
        Arg {
            name: "--out",
            value: "FILE.glb",
            required: true,
            unit: "path",
            default: "none",
            about: "Destination path for the restored GLB.",
        },
    ],
    example: Example {
        command: "rendom model recall mixed-one --round 1 --out round-1.glb",
        needs_gpu: false,
        expect: "The exact bytes of round 1 written to --out and verified by SHA-256.",
    },
    errors: ERRORS,
    next: "Compare or branch from the recalled mesh.",
    needs_gpu: false,
    run: Action::TextOrJson(run_recall),
};

fn run_edit(rest: &[String], json: bool) -> Output {
    answer(&EDIT_COMMAND, rest, json, |words| {
        let mut studio = Studio::new();
        execute_edit(words, None, &mut studio)
    })
}

fn run_recall(rest: &[String], json: bool) -> Output {
    answer(&RECALL_COMMAND, rest, json, execute_recall)
}

enum EditOp {
    More(String, f32),
    Less(String, f32),
    Even(String, usize, bool),
    Flat(String),
    Keep(String),
    Relax(String, u32),
    Bevel(Option<String>, Bevel, String),
    Loops(String, usize),
    Name(String),
}

fn parse_ops(raw: &str, words: &Words) -> Result<Vec<EditOp>, Error> {
    let mut ops = Vec::new();
    for piece in raw.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let tokens: Vec<&str> = piece.split_whitespace().collect();
        let Some((&verb, rest)) = tokens.split_first() else {
            continue;
        };
        let lower = verb.to_ascii_lowercase();
        match lower.as_str() {
            "more" => {
                let [spec, factor] = rest else {
                    return Err(words.wrong(format!("expected 'more SPEC FACTOR', got {piece:?}")));
                };
                ops.push(EditOp::More(
                    (*spec).to_owned(),
                    parse_density_factor(factor, words)?,
                ));
            }
            "less" => {
                let [spec, factor] = rest else {
                    return Err(words.wrong(format!("expected 'less SPEC FACTOR', got {piece:?}")));
                };
                ops.push(EditOp::Less(
                    (*spec).to_owned(),
                    parse_density_factor(factor, words)?,
                ));
            }
            "even" | "adaptive" => {
                let [spec, count] = rest else {
                    return Err(words.wrong(format!(
                        "expected '{lower} SPEC TRIANGLES', got {piece:?}"
                    )));
                };
                let n = count
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n >= 8)
                    .ok_or_else(|| words.wrong("triangle count must be at least 8"))?;
                ops.push(EditOp::Even((*spec).to_owned(), n, lower == "adaptive"));
            }
            "flat" => {
                let [spec] = rest else {
                    return Err(words.wrong(format!("expected 'flat SPEC', got {piece:?}")));
                };
                ops.push(EditOp::Flat((*spec).to_owned()));
            }
            "keep" => {
                let [spec] = rest else {
                    return Err(words.wrong(format!("expected 'keep SPEC', got {piece:?}")));
                };
                ops.push(EditOp::Keep((*spec).to_owned()));
            }
            "relax" => match rest {
                [spec] => ops.push(EditOp::Relax((*spec).to_owned(), 3)),
                [spec, passes] => {
                    let p = passes
                        .parse::<u32>()
                        .ok()
                        .filter(|&p| (1..=16).contains(&p))
                        .ok_or_else(|| words.wrong("relax passes must be between 1 and 16"))?;
                    ops.push(EditOp::Relax((*spec).to_owned(), p));
                }
                _ => {
                    return Err(words.wrong(format!(
                        "expected 'relax SPEC [PASSES]', got {piece:?}"
                    )));
                }
            },
            "bevel" => match rest {
                [width] => {
                    let (bevel, label) = parse_bevel(width, words)?;
                    ops.push(EditOp::Bevel(None, bevel, label));
                }
                [spec, width] => {
                    let (bevel, label) = parse_bevel(width, words)?;
                    ops.push(EditOp::Bevel(Some((*spec).to_owned()), bevel, label));
                }
                _ => {
                    return Err(words.wrong(format!(
                        "expected 'bevel [SPEC] WIDTH', got {piece:?}"
                    )));
                }
            },
            "loops" => {
                let [spec, count] = rest else {
                    return Err(words.wrong(format!("expected 'loops SPEC COUNT', got {piece:?}")));
                };
                let n = count
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n >= 3)
                    .ok_or_else(|| words.wrong("loop count must be at least 3"))?;
                ops.push(EditOp::Loops((*spec).to_owned(), n));
            }
            "name" => match rest {
                [pair] => ops.push(EditOp::Name((*pair).to_owned())),
                [id, label] => ops.push(EditOp::Name(format!("{id}={label}"))),
                _ => {
                    return Err(words.wrong(format!(
                        "expected 'name r3=mouth' or 'name r3 mouth', got {piece:?}"
                    )));
                }
            },
            _ => {
                return Err(words.wrong(format!(
                    "unknown edit operation {verb:?}; use more, less, even, adaptive, flat, keep, relax, bevel or loops"
                )));
            }
        }
    }
    if ops.is_empty() {
        return Err(words.wrong("--do needs at least one operation"));
    }
    Ok(ops)
}

fn parse_bevel(raw: &str, words: &Words) -> Result<(Bevel, String), Error> {
    if raw.eq_ignore_ascii_case("worn") {
        return Ok((Bevel::Worn, "worn".into()));
    }
    let cleaned = raw
        .trim()
        .strip_suffix("mm")
        .or_else(|| raw.trim().strip_suffix("MM"))
        .unwrap_or(raw.trim());
    let mm = cleaned
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && (0.05..=100.0).contains(v))
        .ok_or_else(|| words.wrong("bevel width must be 'worn' or 0.05..100 mm (e.g. 4mm)"))?;
    Ok((Bevel::Millimetres(mm), format!("{mm}mm")))
}

pub(super) fn execute_edit(
    words: &Words,
    cached: Option<&Arc<Reference>>,
    studio: &mut Studio,
) -> Answer {
    let [input_arg] = words.exactly("a round folder, rounds.json, .parts.json, or heavy GLB")?;
    let input_path = Path::new(input_arg);
    if parts::is_parts_round(input_path) {
        return parts::edit_parts(words, input_path, studio);
    }
    let do_text = words
        .get("--do")
        .ok_or_else(|| words.wrong("give --do \"OPS\""))?;
    let ops = parse_ops(do_text, words)?;

    let is_round = input_path.is_dir()
        || input_path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let (existing_dir, mut manifest) = if is_round {
        let (dir, m) = RoundManifest::load(input_path)?;
        (Some(dir), m)
    } else {
        let canonical =
            std::fs::canonicalize(input_path).map_err(|e| path_error(input_path, e))?;
        (
            None,
            RoundManifest {
                version: 1,
                source: canonical,
                parts_spec: None,
                region_error_mm: words.number::<f32>("--error")?.unwrap_or(3.0),
                formula: None,
                ways: Vec::new(),
                regions: Vec::new(),
                region_names: BTreeMap::new(),
                history: Vec::new(),
            },
        )
    };

    let error_mm = words
        .number::<f32>("--error")?
        .unwrap_or(manifest.region_error_mm);
    if !error_mm.is_finite() || error_mm <= 0.0 {
        return Err(words.wrong("--error must be a positive distance in mm"));
    }
    let reference = reference(&manifest.source, error_mm, cached)?;
    let heavy = &reference.mesh;
    let catalogue = &reference.regions;
    let mut region_names = parse_region_names(words, catalogue, &manifest.region_names)?;

    // Select base round (either --from N or latest saved round, or raw source).
    let from_num = words.number::<u32>("--from")?;
    let base_entry = match from_num {
        Some(n) => {
            let entry = manifest
                .history
                .iter()
                .find(|h| h.round == n)
                .cloned()
                .ok_or_else(|| {
                    words.wrong(format!(
                        "round {n} was not found in history (available: 1..={})",
                        manifest.history.len()
                    ))
                })?;
            Some(entry)
        }
        None => manifest.history.last().cloned(),
    };

    let (before_label, before_mesh, mut methods) = if let Some(ref entry) = base_entry {
        let dir = existing_dir.as_ref().expect("history comes from round dir");
        let path = dir.join(&entry.file);
        let mesh = rendom_model::read(&path)?;
        (
            format!("before (r{})", entry.round),
            mesh,
            entry.methods.clone(),
        )
    } else {
        let base_methods = base_methods(catalogue, heavy.triangles.len(), None);
        ("before (source)".into(), heavy.clone(), base_methods)
    };

    let mut bevel_request: Option<(Bevel, String)> = None;
    let mut op_labels = Vec::new();
    for op in &ops {
        match op {
            EditOp::More(spec, factor) => {
                let ids = resolve_selector(
                    spec,
                    heavy,
                    &reference.preview,
                    catalogue,
                    &region_names,
                    words,
                )?;
                for id in ids {
                    let region = catalogue
                        .regions
                        .iter()
                        .find(|r| r.id == id)
                        .expect("validated");
                    let current = current_triangles(methods.get(&id).copied(), region);
                    let target = ((current as f32) * factor).round().max(8.0) as usize;
                    methods.insert(
                        id,
                        StoredMethod::Even {
                            triangles: target,
                            adaptive: false,
                        },
                    );
                }
                op_labels.push(format!("more {spec} {factor}"));
            }
            EditOp::Less(spec, factor) => {
                let ids = resolve_selector(
                    spec,
                    heavy,
                    &reference.preview,
                    catalogue,
                    &region_names,
                    words,
                )?;
                for id in ids {
                    let region = catalogue
                        .regions
                        .iter()
                        .find(|r| r.id == id)
                        .expect("validated");
                    let current = current_triangles(methods.get(&id).copied(), region);
                    let target = ((current as f32) / factor).round().max(8.0) as usize;
                    methods.insert(
                        id,
                        StoredMethod::Even {
                            triangles: target,
                            adaptive: false,
                        },
                    );
                }
                op_labels.push(format!("less {spec} {factor}"));
            }
            EditOp::Even(spec, count, adaptive) => {
                let ids = resolve_selector(
                    spec,
                    heavy,
                    &reference.preview,
                    catalogue,
                    &region_names,
                    words,
                )?;
                for id in ids {
                    methods.insert(
                        id,
                        StoredMethod::Even {
                            triangles: *count,
                            adaptive: *adaptive,
                        },
                    );
                }
                op_labels.push(format!(
                    "{} {spec} {count}",
                    if *adaptive { "adaptive" } else { "even" }
                ));
            }
            EditOp::Flat(spec) => {
                let ids = resolve_selector(
                    spec,
                    heavy,
                    &reference.preview,
                    catalogue,
                    &region_names,
                    words,
                )?;
                for id in ids {
                    methods.insert(id, StoredMethod::Flat);
                }
                op_labels.push(format!("flat {spec}"));
            }
            EditOp::Keep(spec) => {
                let ids = resolve_selector(
                    spec,
                    heavy,
                    &reference.preview,
                    catalogue,
                    &region_names,
                    words,
                )?;
                for id in ids {
                    methods.insert(id, StoredMethod::Keep);
                }
                op_labels.push(format!("keep {spec}"));
            }
            EditOp::Relax(spec, passes) => {
                let ids = resolve_selector(
                    spec,
                    heavy,
                    &reference.preview,
                    catalogue,
                    &region_names,
                    words,
                )?;
                for id in ids {
                    methods.insert(id, StoredMethod::Relax { passes: *passes });
                }
                op_labels.push(format!("relax {spec} {passes}"));
            }
            EditOp::Bevel(spec, bevel, label) => {
                if let Some(s) = spec
                    && !s.eq_ignore_ascii_case("all")
                {
                    let _ = resolve_selector(
                        s,
                        heavy,
                        &reference.preview,
                        catalogue,
                        &region_names,
                        words,
                    )?;
                }
                bevel_request = Some((*bevel, label.clone()));
                op_labels.push(match spec {
                    Some(s) => format!("bevel {s} {label}"),
                    None => format!("bevel {label}"),
                });
            }
            EditOp::Loops(spec, count) => {
                let _ = resolve_selector(
                    spec,
                    heavy,
                    &reference.preview,
                    catalogue,
                    &region_names,
                    words,
                )?;
                return Err(Error::new(
                    Failure::Refused,
                    "model.surface",
                    format!(
                        "regional loop rings ('loops {spec} {count}') are not yet supported by rendom-model"
                    ),
                    "use 'more SPEC 2' or 'even SPEC N' for regional density until loop-ring remeshing lands",
                ));
            }
            EditOp::Name(pair) => {
                let (id, label) = apply_name_assignment(pair, catalogue, &mut region_names, words)?;
                op_labels.push(format!("name r{id}={label}"));
            }
        }
    }

    let (mut edited_mesh, changes) = apply_region_methods(heavy, catalogue, &methods, error_mm)?;
    let mut bevel_report = None;
    if let Some((bevel, _)) = bevel_request {
        let (beveled, report) = rendom_model::bevel(&edited_mesh, bevel)?;
        edited_mesh = beveled;
        bevel_report = Some(report);
    }

    let before_preview = reference.preview.inspect(heavy, &before_mesh)?;
    let after_preview = reference.preview.inspect(heavy, &edited_mesh)?;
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
                mesh: edited_mesh,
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
    let before_metrics = columns[0].result.as_ref().unwrap().preview.metrics;
    let after_metrics = columns[1].result.as_ref().unwrap().preview.metrics;
    columns[1].diff_note = Some(format_delta(before_metrics, after_metrics));
    let cpu_only = use_cpu(words);

    let sha = if in_place {
        let history_dir = target_folder.join("history");
        std::fs::create_dir_all(&history_dir).map_err(|e| path_error(&history_dir, e))?;
        let snap_path = target_folder.join(&snap_rel);
        let before_tmp = target_folder.join(".before.glb");
        let current_path = target_folder.join("current.glb");
        rendom_model::write(&before_tmp, &columns[0].result.as_ref().unwrap().mesh)?;
        rendom_model::write(&snap_path, &columns[1].result.as_ref().unwrap().mesh)?;
        std::fs::copy(&snap_path, &current_path).map_err(|e| path_error(&current_path, e))?;
        let sha = file_sha256(&snap_path)?;
        render_column_shaded(
            &mut columns,
            &[before_tmp.clone(), current_path],
            &reference,
            studio,
            cpu_only,
        )?;
        let _ = std::fs::remove_file(&before_tmp);
        sheet(
            &target_folder.join("sheet.png"),
            &columns,
            &reference,
            &region_names,
            "Surface error",
        )?;
        manifest.region_error_mm = error_mm;
        manifest.regions = reference.region_summaries();
        manifest.region_names = region_names.clone();
        manifest.history.push(HistoryEntry {
            round: next_round,
            parent: base_entry.as_ref().map(|e| e.round),
            kind: "edit".into(),
            file: snap_rel.clone(),
            spec_file: None,
            sha256: sha.clone(),
            ops: op_labels.clone(),
            methods,
            bevel: bevel_request.as_ref().map(|(_, l)| l.clone()),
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
        // Carry forward existing history snapshots so branched folders can recall any ancestor round.
        if let Some(ref src_dir) = existing_dir {
            for entry in &manifest.history {
                let from = src_dir.join(&entry.file);
                let to = stage_path.join(&entry.file);
                if from.is_file() {
                    std::fs::copy(&from, &to).map_err(|e| path_error(&to, e))?;
                }
            }
        }
        let before_path = stage_path.join("before.glb");
        let current_path = stage_path.join("current.glb");
        let snap_path = stage_path.join(&snap_rel);
        rendom_model::write(&before_path, &columns[0].result.as_ref().unwrap().mesh)?;
        rendom_model::write(&snap_path, &columns[1].result.as_ref().unwrap().mesh)?;
        std::fs::copy(&snap_path, &current_path).map_err(|e| path_error(&current_path, e))?;
        let sha = file_sha256(&snap_path)?;
        render_column_shaded(
            &mut columns,
            &[before_path, current_path],
            &reference,
            studio,
            cpu_only,
        )?;
        sheet(
            &stage_path.join("sheet.png"),
            &columns,
            &reference,
            &region_names,
            "Surface error",
        )?;
        manifest.region_error_mm = error_mm;
        manifest.regions = reference.region_summaries();
        manifest.region_names = region_names.clone();
        manifest.history.push(HistoryEntry {
            round: next_round,
            parent: base_entry.as_ref().map(|e| e.round),
            kind: "edit".into(),
            file: snap_rel.clone(),
            spec_file: None,
            sha256: sha.clone(),
            ops: op_labels.clone(),
            methods,
            bevel: bevel_request.as_ref().map(|(_, l)| l.clone()),
        });
        write_json_atomic(
            &serde_json::to_value(&manifest).map_err(|e| path_error(stage_path, e))?,
            &stage_path.join("rounds.json"),
        )?;
        std::fs::rename(stage_path, &target_folder).map_err(|e| path_error(&target_folder, e))?;
        sha
    };

    let after_preview_ref = &columns[1].result.as_ref().unwrap().preview;
    let verdict = &after_preview_ref.verdict;
    let status = format!(
        "Round {next_round} · {} tris ({:+}) · {} stars · {:.2} mm · {}",
        after_metrics.triangles,
        after_metrics.triangles as isize - before_metrics.triangles as isize,
        after_metrics.stars,
        after_metrics.max_sampled_mm,
        verdict.summary()
    );
    let data = json!({
        "picture": shown(&target_folder.join("sheet.png")),
        "file": shown(&target_folder.join("current.glb")),
        "rounds": shown(&target_folder.join("rounds.json")),
        "round": next_round,
        "parent": base_entry.as_ref().map(|e| e.round),
        "sha256": sha,
        "ops": op_labels,
        "changes": changes,
        "bevel": bevel_report,
        "before": before_metrics,
        "after": after_metrics,
        "face_fights": after_preview_ref.face_fights,
        "verdict": {
            "accepted": verdict.accepted,
            "summary": verdict.summary(),
            "reasons": verdict.reasons,
            "cures": verdict.cures,
        },
        "stop": status,
    });
    let next = if !verdict.accepted && !verdict.cures.is_empty() {
        verdict
            .cures
            .iter()
            .take(3)
            .map(|c| format!("Cure: {c}"))
            .collect()
    } else {
        vec![format!(
            "rendom model turn {} {}",
            quoted(&shown(&manifest.source)),
            quoted(&shown(&target_folder.join("current.glb")))
        )]
    };
    Ok((data, next))
}

fn current_triangles(method: Option<StoredMethod>, region: &rendom_model::Region) -> usize {
    match method {
        Some(StoredMethod::Even { triangles, .. }) => triangles,
        _ => region.triangles.max(8),
    }
}

pub(super) fn execute_recall(words: &Words) -> Answer {
    let [round_arg] = words.exactly("a round folder or rounds.json")?;
    let (dir, manifest) = RoundManifest::load(Path::new(round_arg))?;
    let number = words
        .number::<u32>("--round")?
        .ok_or_else(|| words.wrong("give --round N"))?;
    let out_path = PathBuf::from(
        words
            .get("--out")
            .ok_or_else(|| words.wrong("give --out FILE.glb"))?,
    );
    let entry = manifest
        .history
        .iter()
        .find(|h| h.round == number)
        .ok_or_else(|| {
            words.wrong(format!(
                "round {number} does not exist (saved: {})",
                manifest
                    .history
                    .iter()
                    .map(|h| h.round.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        })?;
    let src = dir.join(&entry.file);
    let actual_sha = file_sha256(&src)?;
    if actual_sha != entry.sha256 {
        return Err(Error::new(
            Failure::Engine,
            "model.round",
            format!(
                "saved round {number} failed SHA-256 verification (expected {}, got {actual_sha})",
                entry.sha256
            ),
            "check whether the round history folder was modified externally",
        ));
    }
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| path_error(parent, e))?;
    }
    std::fs::copy(&src, &out_path).map_err(|e| path_error(&out_path, e))?;
    let data = json!({
        "file": shown(&out_path),
        "rounds": shown(&dir.join("rounds.json")),
        "round": number,
        "sha256": actual_sha,
        "ops": entry.ops,
        "stop": format!("Restored round {number} byte for byte"),
    });
    Ok((
        data,
        vec![format!("rendom model check {}", quoted(&shown(&out_path)))],
    ))
}
