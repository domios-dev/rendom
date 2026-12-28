use super::regions::*;
use super::studio::{Studio, use_cpu};
use super::*;
use std::collections::BTreeMap;

pub(super) const COMMAND: Command = Command {
    path: &["model", "mix"],
    topic: "rounds",
    summary: "Combine methods across regions from a try sheet, keeping shared borders closed.",
    usage: "rendom model mix ROUND --take COL [--region SPEC=TARGET]... [--name ID=NAME]... [--error MM] [--cpu] [--out NEW_FOLDER] [--json]",
    args: &[
        super::JSON_ARG,
        Arg {
            name: "<round>",
            value: "",
            required: true,
            unit: "path",
            default: "none",
            about: "Folder or rounds.json produced by rendom model try.",
        },
        Arg {
            name: "--take",
            value: "COL",
            required: true,
            unit: "column or method",
            default: "none",
            about: "Base column letter (A..H) or method (keep, flat, even:N, mixed:MM).",
        },
        Arg {
            name: "--region",
            value: "SPEC=TARGET",
            required: false,
            unit: "repeatable",
            default: "none",
            about: "Override region(s) by ID (r7), persisted name (mouth), kind/side (flat, top), or picture box (B:40,55,60,70) with a column/method (A, C:x2, flat, relax:3).",
        },
        NAME_ARG,
        ERROR_ARG,
        CPU_ARG,
        OUT,
    ],
    example: Example {
        command: "rendom model mix round-one --take A --region r1=relax:1 --cpu --out mixed-one",
        needs_gpu: false,
        expect: "One before/after comparison sheet, a closed mixed GLB, and versioned round history.",
    },
    errors: ERRORS,
    next: "Refine regions with rendom model edit or check light movement with rendom model turn.",
    needs_gpu: false,
    run: Action::TextOrJson(run),
};

fn run(rest: &[String], json: bool) -> Output {
    answer(&COMMAND, rest, json, |words| {
        let mut studio = Studio::new();
        execute(words, None, &mut studio)
    })
}

pub(super) fn execute(
    words: &Words,
    cached: Option<&Arc<Reference>>,
    studio: &mut Studio,
) -> Answer {
    let [round_input] = words.exactly("a try folder or rounds.json path")?;
    let (round_dir, manifest) = RoundManifest::load(Path::new(round_input))?;
    let error_mm = words
        .number::<f32>("--error")?
        .unwrap_or(manifest.region_error_mm);
    if !error_mm.is_finite() || error_mm <= 0.0 {
        return Err(words.wrong("--error must be a positive distance in mm"));
    }
    let take = words
        .get("--take")
        .ok_or_else(|| words.wrong("give --take COL (for example --take C)"))?;
    let reference = reference(&manifest.source, error_mm, cached)?;
    let heavy = &reference.mesh;
    let catalogue = &reference.regions;
    let total_faces = heavy.triangles.len();
    let region_names = parse_region_names(words, catalogue, &manifest.region_names)?;

    let mut methods = BTreeMap::<u32, StoredMethod>::new();
    for region in &catalogue.regions {
        let method = parse_region_target(take, Some(&manifest), region, total_faces, words)?;
        methods.insert(region.id, method);
    }

    let mut ops = vec![format!("take {take}")];
    for (flag, value) in words.given() {
        if flag != "--region" {
            continue;
        }
        let (spec, target) = value.split_once('=').ok_or_else(|| {
            words.wrong(format!(
                "invalid --region {value:?}; expected SPEC=TARGET (for example r2=A or B:40,55,60,70=C:x2)"
            ))
        })?;
        let selected = resolve_selector(
            spec,
            heavy,
            &reference.preview,
            catalogue,
            &region_names,
            words,
        )?;
        for id in selected {
            let region = catalogue
                .regions
                .iter()
                .find(|r| r.id == id)
                .expect("validated region id");
            let method =
                parse_region_target(target, Some(&manifest), region, total_faces, words)?;
            methods.insert(id, method);
        }
        ops.push(format!("region {value}"));
    }

    let (mixed_mesh, changes) = apply_region_methods(heavy, catalogue, &methods, error_mm)?;
    let before_mesh = manifest
        .way_by_column(take)
        .and_then(|w| w.file.as_ref())
        .map(|f| round_dir.join(f))
        .filter(|p| p.is_file())
        .map(|p| rendom_model::read(&p))
        .transpose()?
        .unwrap_or_else(|| heavy.clone());

    let before_preview = reference.preview.inspect(heavy, &before_mesh)?;
    let after_preview = reference.preview.inspect(heavy, &mixed_mesh)?;
    let columns = vec![
        Column {
            label: format!("before ({take})"),
            result: Ok(Candidate {
                mesh: before_mesh,
                preview: before_preview,
                shaded_gpu: None,
            }),
            diff_note: None,
        },
        Column {
            label: "mixed".into(),
            result: Ok(Candidate {
                mesh: mixed_mesh,
                preview: after_preview,
                shaded_gpu: None,
            }),
            diff_note: None,
        },
    ];

    let folder = words
        .get("--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| round_dir.with_extension("mix"));
    let stage = stage(&folder)?;
    let stage_path = stage.path();
    let history_dir = stage_path.join("history");
    std::fs::create_dir_all(&history_dir).map_err(|e| path_error(&history_dir, e))?;

    let mut columns = columns;
    let before_path = stage_path.join("before.glb");
    let current_path = stage_path.join("current.glb");
    let snap_rel = "history/0001.glb";
    let snap_path = stage_path.join(snap_rel);

    rendom_model::write(&before_path, &columns[0].result.as_ref().unwrap().mesh)?;
    rendom_model::write(&current_path, &columns[1].result.as_ref().unwrap().mesh)?;
    std::fs::copy(&current_path, &snap_path).map_err(|e| path_error(&snap_path, e))?;
    let sha = file_sha256(&snap_path)?;

    let cpu_only = use_cpu(words);
    render_column_shaded(&mut columns, &[before_path, current_path], &reference, studio, cpu_only)?;

    let after_metrics = columns[1].result.as_ref().unwrap().preview.metrics;
    let before_metrics = columns[0].result.as_ref().unwrap().preview.metrics;
    columns[1].diff_note = Some(format_delta(before_metrics, after_metrics));

    sheet(
        &stage_path.join("sheet.png"),
        &columns,
        &reference,
        &region_names,
        "Surface error",
    )?;

    let out_manifest = RoundManifest {
        version: 1,
        source: std::fs::canonicalize(&manifest.source)
            .unwrap_or_else(|_| manifest.source.clone()),
        parts_spec: None,
        region_error_mm: error_mm,
        formula: manifest.formula.clone(),
        ways: manifest.ways.clone(),
        regions: reference.region_summaries(),
        region_names,
        history: vec![HistoryEntry {
            round: 1,
            parent: None,
            kind: "mix".into(),
            file: snap_rel.into(),
            spec_file: None,
            sha256: sha.clone(),
            ops: ops.clone(),
            methods,
            bevel: None,
        }],
    };
    write_json_atomic(
        &serde_json::to_value(&out_manifest).map_err(|e| path_error(stage_path, e))?,
        &stage_path.join("rounds.json"),
    )?;
    std::fs::rename(stage_path, &folder).map_err(|e| path_error(&folder, e))?;

    let status = format!(
        "Round 1 · {} tris ({:+}) · {} stars · {:.2} mm",
        after_metrics.triangles,
        after_metrics.triangles as isize - before_metrics.triangles as isize,
        after_metrics.stars,
        after_metrics.max_sampled_mm
    );
    let data = json!({
        "picture": shown(&folder.join("sheet.png")),
        "file": shown(&folder.join("current.glb")),
        "rounds": shown(&folder.join("rounds.json")),
        "round": 1,
        "sha256": sha,
        "ops": ops,
        "changes": changes,
        "before": before_metrics,
        "after": after_metrics,
        "stop": status,
    });
    let next = vec![format!(
        "rendom model edit {} --do \"relax r1\"",
        quoted(&shown(&folder))
    )];
    Ok((data, next))
}
