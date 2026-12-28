mod edit;
mod mix;
mod parts;
mod regions;
mod studio;
mod tune;
mod turn;

use super::model::ERRORS;
use super::model_formula::parse_formula;
use super::shown;
use super::words::{Words, quoted};
use crate::table::{Action, Arg, Command, Example, Output};
use rendom_core::math::Vec3;
use rendom_core::{Envelope, Error, Failure};
use rendom_mesh::Mesh;
use rendom_model::{
    BACKGROUND, BevelSpotCheck, EvenOptions, Limit, PANEL, RegionTag, Regions, RoundMetrics,
    RoundPreview, RoundReference, SHADED_PANEL,
};
use rendom_sheet::{
    Canvas,
    font::{draw_text, measure_text},
    write_json_atomic, write_sheet_png,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

type Answer = Result<(Value, Vec<String>), Error>;

const LABEL: [u8; 3] = [231, 236, 243];
const MUTED: [u8; 3] = [165, 181, 202];
const ACCENT: [u8; 3] = [126, 203, 255];
const RED: [u8; 3] = [255, 139, 128];
const PILL_BG: [u8; 3] = [16, 22, 30];
const TICK_COLOUR: [u8; 3] = [132, 148, 170];
const SHADED_SAMPLES: u32 = 16;

const INPUT: Arg = Arg {
    name: "<input>",
    value: "",
    required: true,
    unit: "path",
    default: "none",
    about: "Heavy reference GLB.",
};
const OUT: Arg = Arg {
    name: "--out",
    value: "FOLDER",
    required: false,
    unit: "path",
    default: "beside the input",
    about: "New folder for the sheet, GLBs and round manifest.",
};
const WAYS: Arg = Arg {
    name: "--ways",
    value: "LIST",
    required: false,
    unit: "comma-separated",
    default: "derived from the source triangle count",
    about: "Up to eight ways: source, light:N, mapped:N, even:N, adaptive:N, mixed:MM or planar:MM.",
};
const FUNCTION_ARG: Arg = Arg {
    name: "--function",
    value: "NAME=FILE.slang",
    required: false,
    unit: "formula",
    default: "none",
    about: "Distance formula for formula-error measurement and baking light+map.",
};
const ORIGIN_ARG: Arg = Arg {
    name: "--origin",
    value: "X,Y,Z",
    required: false,
    unit: "metres",
    default: "0,0,0",
    about: "Origin offset from bake form data.at for --function.",
};
const MAP_SIZE_ARG: Arg = Arg {
    name: "--map-size",
    value: "N",
    required: false,
    unit: "pixels",
    default: "512",
    about: "Square texture resolution for mapped:N normal/AO maps.",
};
const ERROR_ARG: Arg = Arg {
    name: "--error",
    value: "MM",
    required: false,
    unit: "millimetres",
    default: "3",
    about: "Plane fitting error used for regions and regional edits.",
};
const CPU_ARG: Arg = Arg {
    name: "--cpu",
    value: "",
    required: false,
    unit: "switch",
    default: "off",
    about: "Draw shaded views on CPU instead of the GPU studio path tracer.",
};
const JSON_ARG: Arg = Arg {
    name: "--json",
    value: "",
    required: false,
    unit: "switch",
    default: "off",
    about: "Print one JSON envelope instead of text.",
};
const NAME_ARG: Arg = Arg {
    name: "--name",
    value: "ID=NAME",
    required: false,
    unit: "repeatable",
    default: "none",
    about: "Persist a human name for a region (for example --name r3=mouth).",
};
const AGAINST_ARG: Arg = Arg {
    name: "--against",
    value: "HEAVY.glb",
    required: false,
    unit: "path",
    default: "none",
    about: "Optional heavy reference GLB for comparing a .parts.json build.",
};
const MAP_SWITCH_ARG: Arg = Arg {
    name: "--map",
    value: "",
    required: false,
    unit: "switch",
    default: "off",
    about: "Bake normal/AO/height maps from --function or --against onto the edited parts mesh.",
};

pub const COMMANDS: &[Command] = &[
    TRY,
    mix::COMMAND,
    edit::EDIT_COMMAND,
    edit::RECALL_COMMAND,
    tune::COMMAND,
    turn::COMMAND,
];

const TRY: Command = Command {
    path: &["model", "try"],
    topic: "rounds",
    summary: "Compare modelling methods on one sheet under engine grazing light.",
    usage: "rendom model try IN.glb|SPEC.parts.json [--ways LIST] [--against HEAVY.glb] [--function NAME=FILE.slang] [--origin X,Y,Z] [--map-size N] [--error MM] [--name ID=NAME]... [--cpu] [--out NEW_FOLDER] [--json]",
    args: &[
        JSON_ARG,
        INPUT,
        WAYS,
        AGAINST_ARG,
        FUNCTION_ARG,
        ORIGIN_ARG,
        MAP_SIZE_ARG,
        ERROR_ARG,
        NAME_ARG,
        CPU_ARG,
        OUT,
    ],
    example: Example {
        command: "rendom model try meshes/stone.glb --ways source,light:400 --cpu --out round-one",
        needs_gpu: false,
        expect: "One PNG with every way, GLBs, quality verdicts and rounds.json.",
    },
    errors: ERRORS,
    next: "Pick an accepted column, mix regions, or build hard-edged shapes from parts.",
    needs_gpu: false,
    run: Action::TextOrJson(run_try),
};

#[derive(Clone, Copy)]
pub(super) enum Way {
    Source,
    Light(usize),
    Mapped(usize),
    Even(usize, bool),
    Mixed(f32),
    Planar(f32),
}

impl Way {
    pub(super) fn parse(value: &str, words: &Words) -> Result<Self, Error> {
        if value == "source" {
            return Ok(Self::Source);
        }
        let invalid = || words.wrong(format!("unknown or invalid way {value:?}; see --ways"));
        let (method, value) = value.split_once(':').ok_or_else(invalid)?;
        match method {
            "light" | "mapped" | "map" | "light+map" | "even" | "adaptive" => {
                let n = value
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(invalid)?;
                Ok(match method {
                    "light" => Self::Light(n),
                    "mapped" | "map" | "light+map" => Self::Mapped(n),
                    _ => Self::Even(n, method == "adaptive"),
                })
            }
            "mixed" | "planar" => {
                let mm = value
                    .parse::<f32>()
                    .ok()
                    .filter(|mm| mm.is_finite() && *mm > 0.0)
                    .ok_or_else(invalid)?;
                Ok(if method == "mixed" {
                    Self::Mixed(mm)
                } else {
                    Self::Planar(mm)
                })
            }
            _ => Err(invalid()),
        }
    }

    pub(super) fn label(self) -> String {
        match self {
            Self::Source => "source".into(),
            Self::Light(n) => format!("light:{n}"),
            Self::Mapped(n) => format!("light+map:{n}"),
            Self::Even(n, false) => format!("even:{n}"),
            Self::Even(n, true) => format!("adaptive:{n}"),
            Self::Mixed(mm) => format!("mixed:{mm}"),
            Self::Planar(mm) => format!("planar:{mm}"),
        }
    }

    fn mesh_cpu(self, heavy: &Mesh) -> Result<(Mesh, Option<String>), Error> {
        match self {
            Self::Source => Ok((heavy.clone(), None)),
            Self::Light(n) | Self::Mapped(n) => {
                Ok((rendom_model::light(heavy, Limit::Triangles(n))?.0, None))
            }
            Self::Even(triangles, adaptive) => {
                let max_tris = heavy.triangles.len().max(triangles);
                let mut candidates = vec![triangles];
                for mult in [15usize, 22, 32, 48] {
                    let next = (triangles.saturating_mul(mult) / 10).min(max_tris);
                    if next > *candidates.last().unwrap() {
                        candidates.push(next);
                    }
                }
                let mut last_err = None;
                for (attempt, &target) in candidates.iter().enumerate() {
                    match rendom_model::even(
                        heavy,
                        EvenOptions {
                            triangles: target,
                            adaptive,
                            error_mm: 3.0,
                            feature_angle_degrees: 45.0,
                            passes: 1,
                        },
                        None,
                    ) {
                        Ok((mesh, _)) => {
                            let label = (attempt > 0).then(|| {
                                let kind = if adaptive { "adaptive" } else { "even" };
                                format!("{kind}:{} (auto)", mesh.triangles.len())
                            });
                            return Ok((mesh, label));
                        }
                        Err(err) => {
                            let is_error_limit = err
                                .message
                                .starts_with("even remeshing sampled ");
                            last_err = Some(err);
                            if !is_error_limit {
                                break;
                            }
                        }
                    }
                }
                Err(last_err.expect("at least one attempt"))
            }
            Self::Mixed(mm) => Ok((rendom_model::mixed(heavy, mm)?.0, None)),
            Self::Planar(mm) => Ok((rendom_model::planar(heavy, mm)?.0, None)),
        }
    }
}

pub(super) struct Candidate {
    pub(super) mesh: Mesh,
    pub(super) preview: RoundPreview,
    pub(super) shaded_gpu: Option<Vec<[u8; 3]>>,
}

pub(super) struct Column {
    pub(super) label: String,
    pub(super) result: Result<Candidate, Error>,
    pub(super) diff_note: Option<String>,
}

pub(super) struct Reference {
    pub(super) source: PathBuf,
    pub(super) region_error_mm: f32,
    pub(super) mesh: Mesh,
    pub(super) preview: RoundReference,
    pub(super) regions: Regions,
    pub(super) region_pixels: Vec<[u8; 3]>,
    pub(super) region_tags: Vec<RegionTag>,
}

impl Reference {
    pub(super) fn open(source: &Path, error_mm: f32) -> Result<Arc<Self>, Error> {
        let mesh = rendom_model::read(source)?;
        let preview = RoundReference::new(&mesh)?;
        let regions = rendom_model::regions(&mesh, error_mm).unwrap_or_else(|_| Regions {
            source_digest: rendom_core::Digest::of(&[]),
            face_region: vec![0; mesh.triangles.len()],
            regions: vec![rendom_model::Region {
                id: 0,
                name: "r0".into(),
                kind: rendom_model::RegionKind::Free,
                centre_m: mesh.middle(),
                size_m: mesh.size(),
                triangles: mesh.triangles.len(),
                normal: [0.0, 0.0, 1.0],
            }],
            borders: Vec::new(),
        });
        let (region_pixels, region_tags) = preview.region_panel(&regions);
        let canonical = std::fs::canonicalize(source).unwrap_or_else(|_| source.to_path_buf());
        Ok(Arc::new(Self {
            source: canonical,
            region_error_mm: error_mm,
            mesh,
            preview,
            regions,
            region_pixels,
            region_tags,
        }))
    }

    pub(super) fn region_summaries(&self) -> Vec<Value> {
        self.region_tags
            .iter()
            .take(64)
            .map(|t| {
                json!({
                    "id": t.id,
                    "name": t.name,
                    "kind": t.kind,
                    "triangles": t.triangles,
                    "box_pct": t.box_pct,
                })
            })
            .collect()
    }
}

/// Persistent warm session held by `rendom serve --model ...`.
pub(crate) struct Session {
    reference: Arc<Reference>,
    studio: studio::Studio,
    formula: Option<(String, PathBuf, Vec3)>,
    cpu_default: bool,
}

impl Session {
    pub(crate) fn open(
        source: &Path,
        error_mm: f32,
        formula: Option<(String, PathBuf, Vec3)>,
        cpu_default: bool,
    ) -> Result<Self, Error> {
        let reference = Reference::open(source, error_mm)?;
        let mut studio = studio::Studio::new();
        if !cpu_default {
            let _ = studio.gpu()?;
        }
        if let Some((ref name, ref file, origin)) = formula {
            let _ = studio.open_formula(name, file, origin)?;
        }
        Ok(Self {
            reference,
            studio,
            formula,
            cpu_default,
        })
    }

    pub(crate) fn summary(&self) -> Value {
        json!({
            "source": shown(&self.reference.source),
            "triangles": self.reference.mesh.triangles.len(),
            "regions": self.reference.regions.regions.len(),
            "formula": self.formula.as_ref().map(|(name, file, origin)| json!({
                "function": name,
                "file": shown(file),
                "origin": origin,
            })),
        })
    }

    pub(crate) fn serve(&mut self, words: &[String]) -> Envelope {
        let Some((verb, rest)) = words.split_first() else {
            return request_error("give a model verb (try, mix, edit, recall, tune or turn)");
        };
        let mut args: Vec<String> = Vec::new();
        let positional_count = count_positionals(rest);
        let needs_source = match verb.as_str() {
            "try" | "tune" => positional_count == 0,
            "turn" => positional_count <= 1,
            _ => false,
        };
        if needs_source {
            args.push(self.reference.source.to_string_lossy().into_owned());
        }
        args.extend_from_slice(rest);
        if self.cpu_default && !args.iter().any(|w| w == "--cpu") && verb != "recall" {
            args.push("--cpu".into());
        }
        if let Some((ref name, ref file, origin)) = self.formula
            && matches!(verb.as_str(), "try" | "tune")
            && !args.iter().any(|w| w == "--function")
        {
            args.push("--function".into());
            args.push(format!("{name}={}", file.display()));
            args.push("--origin".into());
            args.push(format!("{},{},{}", origin[0], origin[1], origin[2]));
        }

        let reference = Arc::clone(&self.reference);
        match verb.as_str() {
            "try" => command_envelope(&TRY, &args, |w| {
                try_round(w, Some(&reference), &mut self.studio)
            }),
            "mix" => command_envelope(&mix::COMMAND, &args, |w| {
                mix::execute(w, Some(&reference), &mut self.studio)
            }),
            "edit" => command_envelope(&edit::EDIT_COMMAND, &args, |w| {
                edit::execute_edit(w, Some(&reference), &mut self.studio)
            }),
            "recall" => command_envelope(&edit::RECALL_COMMAND, &args, edit::execute_recall),
            "tune" => command_envelope(&tune::COMMAND, &args, |w| {
                tune::execute(w, Some(&reference), &mut self.studio)
            }),
            "turn" => command_envelope(&turn::COMMAND, &args, |w| {
                turn::execute(w, Some(&reference), &mut self.studio)
            }),
            _ => request_error("model request needs try, mix, edit, recall, tune or turn"),
        }
    }
}

fn count_positionals(rest: &[String]) -> usize {
    let mut count = 0;
    let mut iter = rest.iter();
    while let Some(word) = iter.next() {
        if word == "--cpu" || word == "--json" {
            continue;
        }
        if word.starts_with("--") {
            let _ = iter.next();
            continue;
        }
        count += 1;
    }
    count
}

fn request_error(message: &str) -> Envelope {
    Envelope {
        command: "serve".into(),
        result: Err(Error::new(
            Failure::Usage,
            "cli.usage",
            message,
            r#"send {"model":["try","--out","round-one"]}"#,
        )),
    }
}

pub(super) fn reference(
    source: &Path,
    error_mm: f32,
    cached: Option<&Arc<Reference>>,
) -> Result<Arc<Reference>, Error> {
    let canonical = std::fs::canonicalize(source).unwrap_or_else(|_| source.to_path_buf());
    match cached
        .filter(|r| r.source == canonical && (r.region_error_mm - error_mm).abs() < 1e-4)
    {
        Some(reference) => Ok(Arc::clone(reference)),
        None => Reference::open(source, error_mm),
    }
}

fn bake_mapped_mesh(
    heavy: &Mesh,
    light: &Mesh,
    target_triangles: usize,
    map_size: u32,
    formula: Option<(&str, &Path, Vec3)>,
    studio: &mut studio::Studio,
) -> Result<Mesh, Error> {
    let scratch = tempfile::tempdir().map_err(|e| path_error(Path::new("temp"), e))?;
    let uv_png = scratch.path().join("uv.png");
    let maps_dir = scratch.path().join("maps");
    let mut size = map_size;
    let mut padding = (size / 128).clamp(4, 8);
    let mut uv_mesh = match rendom_model::unwrap(light, size, padding, &uv_png) {
        Ok((mesh, _)) => Ok(mesh),
        Err(first_err) => {
            // Retry with a slightly adjusted triangle count or larger atlas if a degenerate
            // sliver produced 1-2 UV overlap pairs in xatlas.
            let mut recovered = None;
            for pct in [92usize, 85] {
                let alt_n = (target_triangles.saturating_mul(pct) / 100).max(16);
                if let Ok((alt_light, _)) = rendom_model::light(heavy, Limit::Triangles(alt_n))
                    && let Ok((mesh, _)) = rendom_model::unwrap(&alt_light, size, padding, &uv_png)
                {
                    recovered = Some(mesh);
                    break;
                }
            }
            if let Some(mesh) = recovered {
                Ok(mesh)
            } else if size < 2048 {
                size = 2048;
                padding = 8;
                rendom_model::unwrap(light, size, padding, &uv_png)
                    .map(|(mesh, _)| mesh)
                    .map_err(|_| first_err)
            } else {
                Err(first_err)
            }
        }
    }?;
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
            rendom_model::formula_maps(&uv_mesh, size, padding, &maps_dir, formula_arg)?;
        uv_mesh = baked;
    } else {
        let (baked, _) = rendom_model::maps(heavy, &uv_mesh, size, padding, &maps_dir)?;
        uv_mesh = baked;
    }
    Ok(uv_mesh)
}

fn make_candidate_cpu(reference: &Reference, way: Way) -> (Way, Result<(Mesh, Option<String>), Error>) {
    let heavy = &reference.mesh;
    let mesh = if matches!(way, Way::Source) {
        Ok((heavy.clone(), None))
    } else {
        way.mesh_cpu(heavy)
    };
    (way, mesh)
}

pub(super) fn make_candidate(reference: &Reference, way: Way) -> Column {
    let heavy = &reference.mesh;
    let mut custom_label = None;
    let result = if matches!(way, Way::Source) {
        reference
            .preview
            .inspect(heavy, heavy)
            .map(|preview| Candidate {
                mesh: heavy.clone(),
                preview,
                shaded_gpu: None,
            })
    } else {
        way.mesh_cpu(heavy).and_then(|(mesh, lbl)| {
            custom_label = lbl;
            let preview = reference.preview.inspect(heavy, &mesh)?;
            Ok(Candidate {
                mesh,
                preview,
                shaded_gpu: None,
            })
        })
    };
    Column {
        label: custom_label.unwrap_or_else(|| way.label()),
        result,
        diff_note: None,
    }
}

fn evaluate(
    reference: &Reference,
    ways: &[Way],
    map_size: u32,
    formula: Option<&(String, PathBuf, Vec3)>,
    studio: &mut studio::Studio,
) -> Vec<Column> {
    // Step 1: Build all candidate meshes in parallel on CPU.
    let built: Vec<(Way, Result<(Mesh, Option<String>), Error>)> = std::thread::scope(|scope| {
        let jobs: Vec<_> = ways
            .iter()
            .map(|&way| (way, scope.spawn(move || make_candidate_cpu(reference, way))))
            .collect();
        jobs.into_iter()
            .map(|(way, job)| {
                job.join().unwrap_or_else(|_| {
                    (
                        way,
                        Err(Error::new(
                            Failure::Engine,
                            "model.round",
                            "candidate worker failed",
                            "retry with fewer ways",
                        )),
                    )
                })
            })
            .collect()
    });

    // Step 2: Bake maps for Way::Mapped and inspect candidates (using GPU formula field if provided).
    let heavy = &reference.mesh;
    let mut columns = Vec::with_capacity(built.len());
    for (way, mesh_res) in built {
        let mut override_label = None;
        let result = mesh_res.and_then(|(mut mesh, lbl)| {
            override_label = lbl;
            if let Way::Mapped(target_n) = way {
                let f = formula.map(|(n, p, o)| (n.as_str(), p.as_path(), *o));
                mesh = bake_mapped_mesh(heavy, &mesh, target_n, map_size, f, studio)?;
            }
            let preview = if let Some((name, file, origin)) = formula {
                let cached = studio.open_formula(name, file, *origin)?;
                let field = &mut cached.field;
                let mut dist = |points: &[Vec3]| {
                    Ok(field
                        .ask(points)?
                        .into_iter()
                        .map(|(v, _)| v)
                        .collect::<Vec<_>>())
                };
                reference
                    .preview
                    .inspect_with_formula(heavy, &mesh, Some((&mut dist, *origin)))?
            } else if matches!(way, Way::Source) {
                reference.preview.inspect(heavy, heavy)?
            } else {
                reference.preview.inspect(heavy, &mesh)?
            };
            Ok(Candidate {
                mesh,
                preview,
                shaded_gpu: None,
            })
        });
        let label = if let Some(lbl) = override_label {
            lbl
        } else if matches!(way, Way::Mapped(_)) && formula.is_some() {
            let tris = result
                .as_ref()
                .map_or_else(|_| way.label(), |c| format!("light+map:{}", c.mesh.triangles.len()));
            format!("{tris} (formula)")
        } else {
            way.label()
        };
        columns.push(Column {
            label,
            result,
            diff_note: None,
        });
    }
    columns
}

fn render_column_shaded(
    columns: &mut [Column],
    glb_paths: &[PathBuf],
    reference: &Reference,
    studio: &mut studio::Studio,
    cpu_only: bool,
) -> Result<(), Error> {
    if cpu_only {
        for column in columns.iter_mut() {
            let Ok(candidate) = column.result.as_mut() else {
                continue;
            };
            candidate.shaded_gpu = Some(reference.preview.shaded_cpu(
                &reference.mesh,
                &candidate.mesh,
                SHADED_PANEL,
            ));
        }
        return Ok(());
    }

    // Render the reference mesh under the main grazing light + 2 probe lights so shading Δ is
    // measured directly on the engine's own path-traced pictures (maps, shadows, AO included).
    const PROBE_SIZE: u32 = 192;
    const PROBE_SAMPLES: u32 = 8;
    let has_external_glb_ref = reference
        .source
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("glb") || e.eq_ignore_ascii_case("gltf"));
    let source_col = columns.iter().position(|c| {
        c.result.is_ok()
            && (c.label == "source" || (!has_external_glb_ref && c.label == "base"))
    });

    let mut ref_main: Option<Vec<[u8; 3]>> = None;
    let mut ref_probes: Vec<Vec<[u8; 3]>> = Vec::new();
    let ref_glb_path = source_col
        .map(|i| glb_paths[i].clone())
        .or_else(|| has_external_glb_ref.then(|| reference.source.clone()))
        .or_else(|| glb_paths.iter().find(|p| p.is_file()).cloned())
        .unwrap_or_else(|| reference.source.clone());

    for (i, (column, glb_path)) in columns.iter_mut().zip(glb_paths).enumerate() {
        let Ok(candidate) = column.result.as_mut() else {
            continue;
        };
        let main_pixels = studio.render_grazing(
            glb_path,
            &candidate.mesh,
            [SHADED_PANEL, SHADED_PANEL],
            studio::GRAZING_LIGHT,
            SHADED_SAMPLES,
        )?;
        if Some(i) == source_col {
            ref_main = Some(main_pixels.clone());
        }
        candidate.shaded_gpu = Some(main_pixels);
    }

    let ref_main = match ref_main {
        Some(px) => px,
        None => studio.render_grazing(
            &ref_glb_path,
            &reference.mesh,
            [SHADED_PANEL, SHADED_PANEL],
            studio::GRAZING_LIGHT,
            SHADED_SAMPLES,
        )?,
    };
    for &light in &studio::PROBE_LIGHTS {
        ref_probes.push(studio.render_grazing(
            &ref_glb_path,
            &reference.mesh,
            [PROBE_SIZE, PROBE_SIZE],
            light,
            PROBE_SAMPLES,
        )?);
    }

    for (i, (column, glb_path)) in columns.iter_mut().zip(glb_paths).enumerate() {
        let Ok(candidate) = column.result.as_mut() else {
            continue;
        };
        if Some(i) == source_col {
            candidate.preview.metrics.shading_rms = 0.0;
            continue;
        }
        let main_rms = studio::rms_luma_diff(
            &ref_main,
            candidate.shaded_gpu.as_deref().unwrap_or(&[]),
        );
        let mut sq_sum = f64::from(main_rms * main_rms);
        for (&light, ref_probe) in studio::PROBE_LIGHTS.iter().zip(&ref_probes) {
            let probe = studio.render_grazing(
                glb_path,
                &candidate.mesh,
                [PROBE_SIZE, PROBE_SIZE],
                light,
                PROBE_SAMPLES,
            )?;
            let r = studio::rms_luma_diff(ref_probe, &probe);
            sq_sum += f64::from(r * r);
        }
        candidate.preview.metrics.shading_rms =
            (sq_sum / (1 + studio::PROBE_LIGHTS.len()) as f64).sqrt() as f32;
    }

    // Cheap 4x bevel close-up shading check for mapped candidates against an external heavy mesh:
    // measures per-spot shading difference around foot/upper/mid bevels and flags severe breaks.
    let has_mapped_candidate = columns.iter().enumerate().any(|(i, c)| {
        Some(i) != source_col
            && c.result.as_ref().is_ok_and(|cand| {
                cand.mesh
                    .materials
                    .iter()
                    .any(|m| m.normal_picture.is_some())
            })
    });
    if has_mapped_candidate && has_external_glb_ref {
        const CROP_SIZE: u32 = 128;
        const CROP_SAMPLES: u32 = 16;
        const CROP_VFOV: f64 = 9.0;
        const BEVEL_BREAK_LIMIT: f32 = 0.18;
        let spots = studio::auto_bevel_spots(&reference.mesh);
        let mut ref_crops = Vec::with_capacity(spots.len());
        for &(_, _, tw, cw) in &spots {
            ref_crops.push(studio.render_bevel_crop(
                &ref_glb_path,
                &reference.mesh,
                [CROP_SIZE, CROP_SIZE],
                studio::GRAZING_LIGHT,
                cw,
                tw,
                CROP_VFOV,
                CROP_SAMPLES,
            )?);
        }
        for (i, (column, glb_path)) in columns.iter_mut().zip(glb_paths).enumerate() {
            if Some(i) == source_col || glb_path.as_os_str().is_empty() {
                continue;
            }
            let Ok(candidate) = column.result.as_mut() else {
                continue;
            };
            if !candidate
                .mesh
                .materials
                .iter()
                .any(|m| m.normal_picture.is_some())
            {
                continue;
            }
            let mut checks = Vec::with_capacity(spots.len());
            for (&(name, at_m, tw, cw), ref_img) in spots.iter().zip(&ref_crops) {
                let img = studio.render_bevel_crop(
                    glb_path,
                    &candidate.mesh,
                    [CROP_SIZE, CROP_SIZE],
                    studio::GRAZING_LIGHT,
                    cw,
                    tw,
                    CROP_VFOV,
                    CROP_SAMPLES,
                )?;
                checks.push(BevelSpotCheck {
                    spot: name.to_owned(),
                    at_m,
                    shading_rms: studio::rms_luma_diff(ref_img, &img),
                });
            }
            if let Some(worst) = checks
                .iter()
                .max_by(|a, b| a.shading_rms.total_cmp(&b.shading_rms))
                && worst.shading_rms > BEVEL_BREAK_LIMIT
            {
                candidate.preview.verdict.accepted = false;
                candidate.preview.verdict.reasons.push(format!(
                    "bevel shading breaks at {} (4x Δ {:.3})",
                    worst.spot, worst.shading_rms
                ));
                candidate.preview.conflict_points.push(worst.at_m);
            }
            candidate.preview.bevel_checks = checks;
        }
    }
    Ok(())
}

pub(super) fn draw_panel(canvas: &mut Canvas, left: i32, top: i32, pixels: &[[u8; 3]]) {
    draw_panel_sized(canvas, left, top, PANEL, PANEL, pixels);
}

pub(super) fn draw_panel_sized(
    canvas: &mut Canvas,
    left: i32,
    top: i32,
    width: u32,
    height: u32,
    pixels: &[[u8; 3]],
) {
    let w = width as i32;
    for (i, &pixel) in pixels.iter().take((width * height) as usize).enumerate() {
        let i = i as i32;
        canvas.set_pixel(left + i % w, top + i / w, pixel);
    }
}

pub(super) fn letter(i: usize) -> char {
    char::from(b'A' + i as u8)
}

fn format_int(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

pub(super) fn format_delta(before: RoundMetrics, after: RoundMetrics) -> String {
    let dt = after.triangles as isize - before.triangles as isize;
    let ds = after.stars as isize - before.stars as isize;
    let de = after.max_sampled_mm - before.max_sampled_mm;
    format!("{dt:+} tris  ·  {ds:+} stars  ·  {de:+.2} mm")
}

fn human_failure_lines(error: &Error) -> Vec<String> {
    // Make common model errors immediately clear in plain words.
    let msg = &error.message;
    let headline = if let Some(rest) = msg.strip_prefix("even remeshing sampled ") {
        if let Some((sampled, allowed)) = rest.split_once(" mm of error with ") {
            let allowed = allowed.trim_end_matches(" mm allowed").trim();
            format!("Could not hold {allowed} mm; sampled {sampled} mm.")
        } else {
            msg.clone()
        }
    } else {
        msg.clone()
    };
    let mut lines = wrap(&headline, 44);
    if !error.next.is_empty() {
        lines.push(String::new());
        lines.extend(wrap(&format!("Try: {}", error.next), 44));
    }
    lines
}

fn draw_pill(canvas: &mut Canvas, x: i32, y: i32, text: &str, color: [u8; 3]) {
    let (tw, th) = measure_text(text, 11.5, true);
    let pw = tw as i32 + 10;
    let ph = th as i32 + 4;
    canvas.fill_rect(x, y, pw, ph, PILL_BG);
    draw_text(canvas, x + 5, y + 2, text, 11.5, color, true);
}

fn draw_target_ring(canvas: &mut Canvas, cx: i32, cy: i32, radius: i32, color: [u8; 3]) {
    let r_out = (radius + 1) * (radius + 1);
    let r_in = (radius - 2).max(1) * (radius - 2).max(1);
    for dy in -(radius + 1)..=(radius + 1) {
        for dx in -(radius + 1)..=(radius + 1) {
            let d2 = dx * dx + dy * dy;
            if d2 >= r_in && d2 <= r_out {
                canvas.set_pixel(cx + dx, cy + dy, color);
            }
        }
    }
    for d in (radius + 3)..=(radius + 8) {
        canvas.set_pixel(cx + d, cy, color);
        canvas.set_pixel(cx - d, cy, color);
        canvas.set_pixel(cx, cy + d, color);
        canvas.set_pixel(cx, cy - d, color);
    }
}

fn draw_grid_ticks(canvas: &mut Canvas, left: i32, top: i32, size: i32) {
    for pct in [20, 40, 60, 80] {
        let offset = size * pct / 100;
        let label = format!("{pct}");
        // Top tick mark and number
        canvas.fill_rect(left + offset, top, 1, 5, TICK_COLOUR);
        draw_text(
            canvas,
            left + offset - 7,
            top + 5,
            &label,
            10.0,
            TICK_COLOUR,
            false,
        );
        // Left tick mark and number
        canvas.fill_rect(left, top + offset, 5, 1, TICK_COLOUR);
        draw_text(
            canvas,
            left + 6,
            top + offset - 5,
            &label,
            10.0,
            TICK_COLOUR,
            false,
        );
    }
}

fn draw_regions_tile(
    canvas: &mut Canvas,
    left: i32,
    top: i32,
    reference: &Reference,
    region_names: &BTreeMap<u32, String>,
) {
    draw_panel(canvas, left, top, &reference.region_pixels);
    let mut occupied: Vec<[i32; 4]> = Vec::new();
    let mut ordered: Vec<&RegionTag> = reference.region_tags.iter().collect();
    ordered.sort_by_key(|t| (!region_names.contains_key(&t.id), std::cmp::Reverse(t.triangles)));
    for tag in ordered {
        let is_custom = region_names.contains_key(&tag.id);
        let label = region_names
            .get(&tag.id)
            .cloned()
            .unwrap_or_else(|| tag.name.clone());
        let (tw, th) = measure_text(&label, 11.0, true);
        let w = tw as i32 + 6;
        let h = th as i32 + 2;
        let rx = (left + tag.x_px - w / 2).clamp(left + 2, left + PANEL as i32 - w - 2);
        let ry = (top + tag.y_px - h / 2).clamp(top + 20, top + PANEL as i32 - h - 2);
        let rect = [rx, ry, rx + w, ry + h];
        let overlaps = occupied
            .iter()
            .any(|o| rect[0] < o[2] + 2 && rect[2] + 2 > o[0] && rect[1] < o[3] + 2 && rect[3] + 2 > o[1]);
        if overlaps {
            continue;
        }
        occupied.push(rect);
        canvas.fill_rect(rx, ry, w, h, PILL_BG);
        draw_text(
            canvas,
            rx + 3,
            ry + 1,
            &label,
            11.0,
            if is_custom { ACCENT } else { LABEL },
            true,
        );
    }
    draw_pill(canvas, left + 4, top + 4, "Regions", ACCENT);
}

pub(super) fn sheet(
    path: &Path,
    columns: &[Column],
    reference: &Reference,
    region_names: &BTreeMap<u32, String>,
    error_label: &str,
) -> Result<(), Error> {
    const HEADER: i32 = 76;
    const GUTTER: i32 = 18;
    const SUB_GAP: i32 = 8;
    const SIDE: i32 = 114;
    const FOOTER: i32 = 34;

    let col_w = SHADED_PANEL as i32; // 480
    let tile = PANEL as i32; // 240
    let sub_w = tile * 2; // 480 (fits exactly under the 480 shaded panel!)
    let step_x = col_w.max(sub_w) + GUTTER;
    let shaded_top = HEADER;
    let diag_top = shaded_top + SHADED_PANEL as i32 + 12;
    let diag_row2_top = diag_top + tile + SUB_GAP;
    let total_w = (SIDE + step_x * columns.len().max(1) as i32) as u32;
    let total_h = (diag_row2_top + tile + FOOTER) as u32;

    let mut canvas = Canvas::new(total_w, total_h, [15, 20, 28])?;
    let scale = columns
        .iter()
        .filter_map(|c| c.result.as_ref().ok())
        .map(|c| c.preview.metrics.max_sampled_mm)
        .fold(0.1_f32, f32::max);

    // Left sidebar row labels
    draw_text(&mut canvas, 10, shaded_top + 14, "Shaded", 14.0, LABEL, true);
    draw_text(
        &mut canvas,
        10,
        shaded_top + 34,
        "grazing light",
        11.5,
        MUTED,
        false,
    );
    draw_text(&mut canvas, 10, diag_top + 12, "Wire /", 12.5, MUTED, true);
    draw_text(&mut canvas, 10, diag_top + 29, "Stars", 12.5, MUTED, true);
    draw_text(
        &mut canvas,
        10,
        diag_row2_top + 12,
        "Error /",
        12.5,
        MUTED,
        true,
    );
    draw_text(
        &mut canvas,
        10,
        diag_row2_top + 29,
        "Regions",
        12.5,
        MUTED,
        true,
    );

    if columns.is_empty() {
        draw_text(
            &mut canvas,
            SIDE + 12,
            shaded_top + 24,
            "No candidate finished within the budget.",
            16.0,
            RED,
            true,
        );
        return write_sheet_png(&canvas.into_image()?, path);
    }

    for (i, column) in columns.iter().enumerate() {
        let left = SIDE + i as i32 * step_x;
        let title = format!("{}  {}", letter(i), column.label);
        draw_text(&mut canvas, left + 4, 8, &title, 18.0, LABEL, true);

        let candidate = match &column.result {
            Ok(candidate) => candidate,
            Err(error) => {
                canvas.fill_rect(left, shaded_top, col_w, SHADED_PANEL as i32, BACKGROUND);
                canvas.fill_rect(left, diag_top, col_w, tile * 2 + SUB_GAP, BACKGROUND);
                draw_text(
                    &mut canvas,
                    left + 16,
                    shaded_top + 20,
                    "FAILED",
                    22.0,
                    RED,
                    true,
                );
                for (line_idx, text) in human_failure_lines(error).iter().take(16).enumerate() {
                    if !text.is_empty() {
                        draw_text(
                            &mut canvas,
                            left + 16,
                            shaded_top + 56 + line_idx as i32 * 22,
                            text,
                            15.0,
                            LABEL,
                            false,
                        );
                    }
                }
                continue;
            }
        };

        let p = &candidate.preview;
        let m = p.metrics;
        let numbers = format!(
            "{} tris   {} stars   {:.2} mm",
            format_int(m.triangles),
            format_int(m.stars),
            m.max_sampled_mm
        );
        draw_text(&mut canvas, left + 4, 32, &numbers, 13.5, MUTED, false);
        let is_source = column.label == "source" || column.label.starts_with("before");
        if !is_source && !p.verdict.accepted {
            let note = truncate_chars(&p.verdict.summary(), 68);
            draw_text(&mut canvas, left + 4, 52, &note, 11.5, RED, true);
        } else if let Some(worst_bevel) = p
            .bevel_checks
            .iter()
            .max_by(|a, b| a.shading_rms.total_cmp(&b.shading_rms))
        {
            let prefix = column
                .diff_note
                .as_deref()
                .map(|d| format!("{d}  ·  "))
                .unwrap_or_default();
            draw_text(
                &mut canvas,
                left + 4,
                52,
                &format!(
                    "{prefix}bevel 4x Δ {:.3} (worst: {})",
                    worst_bevel.shading_rms, worst_bevel.spot
                ),
                11.5,
                ACCENT,
                false,
            );
        } else if let Some(ref note) = column.diff_note {
            draw_text(&mut canvas, left + 4, 52, note, 12.5, ACCENT, false);
        } else if let Some(pt) = p.worst_point
            && m.max_sampled_mm > 0.01
            && let Some(rname) =
                regions::nearest_region_name(&reference.regions, region_names, pt)
        {
            draw_text(
                &mut canvas,
                left + 4,
                52,
                &format!("worst error near {rname}  ·  shading Δ {:.3}", m.shading_rms),
                12.0,
                MUTED,
                false,
            );
        }

        // Row 1: Large 480x480 shaded panel (engine GPU grazing light or CPU fallback)
        if let Some(ref pixels) = candidate.shaded_gpu {
            draw_panel_sized(&mut canvas, left, shaded_top, SHADED_PANEL, SHADED_PANEL, pixels);
            for &pt in p.conflict_points.iter().take(4) {
                if let Some([px, py]) =
                    studio::project_studio_point(&candidate.mesh, pt, SHADED_PANEL)
                {
                    let cx = left + (px.round() as i32).clamp(12, SHADED_PANEL as i32 - 12);
                    let cy = shaded_top + (py.round() as i32).clamp(12, SHADED_PANEL as i32 - 12);
                    draw_target_ring(&mut canvas, cx, cy, 13, [255, 72, 132]);
                }
            }
        } else {
            let cpu = reference
                .preview
                .shaded_cpu(&reference.mesh, &candidate.mesh, SHADED_PANEL);
            draw_panel_sized(&mut canvas, left, shaded_top, SHADED_PANEL, SHADED_PANEL, &cpu);
            for &pt in p.conflict_points.iter().take(4) {
                let pct = reference.preview.project_percent(pt);
                let cx = left
                    + ((pct[0] * SHADED_PANEL as f32 / 100.0).round() as i32)
                        .clamp(12, SHADED_PANEL as i32 - 12);
                let cy = shaded_top
                    + ((pct[1] * SHADED_PANEL as f32 / 100.0).round() as i32)
                        .clamp(12, SHADED_PANEL as i32 - 12);
                draw_target_ring(&mut canvas, cx, cy, 13, [255, 72, 132]);
            }
        }
        draw_grid_ticks(&mut canvas, left, shaded_top, SHADED_PANEL as i32);

        // Row 2 (2x2 diagnostic tiles): Wire (worst/fight zoom), Stars/slivers, Surface/Formula error, Regions
        draw_panel(&mut canvas, left, diag_top, &p.wire);
        let wire_title = if p.conflict_points.is_empty() {
            "Wire (worst zoom)"
        } else {
            "Wire (fight zoom)"
        };
        draw_pill(
            &mut canvas,
            left + 4,
            diag_top + 4,
            wire_title,
            if p.conflict_points.is_empty() { LABEL } else { RED },
        );

        draw_panel(&mut canvas, left + tile, diag_top, &p.quality);
        draw_pill(
            &mut canvas,
            left + tile + 4,
            diag_top + 4,
            "Stars / slivers",
            LABEL,
        );

        let err_pixels: Vec<_> = p
            .error_mm
            .iter()
            .map(|mm| {
                mm.map_or(BACKGROUND, |mm| {
                    let t = (mm / scale).sqrt().clamp(0.0, 1.0);
                    [
                        (35.0 + 217.0 * t) as u8,
                        (125.0 - 57.0 * t) as u8,
                        (216.0 - 183.0 * t) as u8,
                    ]
                })
            })
            .collect();
        draw_panel(&mut canvas, left, diag_row2_top, &err_pixels);
        draw_pill(&mut canvas, left + 4, diag_row2_top + 4, error_label, LABEL);

        draw_regions_tile(&mut canvas, left + tile, diag_row2_top, reference, region_names);
    }

    draw_text(
        &mut canvas,
        SIDE,
        diag_row2_top + tile + 10,
        &format!(
            "{error_label}: blue 0 mm to red {scale:.2} mm  |  yellow stars, red bent slivers & face fights  |  box select: {}:x0,y0,x1,y1 (%)",
            letter(0)
        ),
        13.0,
        MUTED,
        false,
    );
    write_sheet_png(&canvas.into_image()?, path)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{}...", head.trim_end())
    } else {
        head
    }
}

fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut lines = vec![String::new()];
    for word in text.split_whitespace() {
        let line = lines.last_mut().unwrap();
        if line.is_empty() {
            line.push_str(word);
        } else if line.chars().count() + word.chars().count() < width {
            line.push(' ');
            line.push_str(word);
        } else {
            lines.push(word.to_owned());
        }
    }
    lines
}

pub(super) fn path_error(path: &Path, error: impl std::fmt::Display) -> Error {
    Error::new(
        Failure::Engine,
        "model.round",
        format!("{}: {error}", path.display()),
        "choose a writable new output folder",
    )
}

pub(super) fn stage(folder: &Path) -> Result<tempfile::TempDir, Error> {
    let parent = folder
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| path_error(parent, e))?;
    if folder.try_exists().map_err(|e| path_error(folder, e))? {
        return Err(path_error(folder, "output folder already exists"));
    }
    tempfile::tempdir_in(parent).map_err(|e| path_error(parent, e))
}

fn publish(
    folder: &Path,
    source: &Path,
    reference: &Reference,
    columns: &mut [Column],
    region_names: &BTreeMap<u32, String>,
    formula: Option<&(String, PathBuf, Vec3)>,
    studio: &mut studio::Studio,
    cpu_only: bool,
    stop: Option<&str>,
) -> Result<Value, Error> {
    let stage = stage(folder)?;
    let stage_path = stage.path();
    let mut glb_paths = Vec::with_capacity(columns.len());
    for (i, column) in columns.iter().enumerate() {
        let id = letter(i);
        match &column.result {
            Ok(candidate) => {
                let file = format!("{id}.glb");
                let path = stage_path.join(&file);
                rendom_model::write(&path, &candidate.mesh)?;
                glb_paths.push(path);
            }
            Err(_) => glb_paths.push(PathBuf::new()),
        }
    }

    // Render shaded row & compute GPU multi-light shading_rms BEFORE recording metrics and drawing the sheet!
    render_column_shaded(columns, &glb_paths, reference, studio, cpu_only)?;

    let mut ways = Vec::new();
    for (i, column) in columns.iter().enumerate() {
        let id = letter(i);
        let mut row = json!({
            "id": id.to_string(),
            "way": column.label.split(' ').next().unwrap_or(&column.label)
        });
        match &column.result {
            Ok(candidate) => {
                row["file"] = json!(format!("{id}.glb"));
                row["metrics"] = json!(candidate.preview.metrics);
                row["verdict"] = json!({
                    "accepted": candidate.preview.verdict.accepted,
                    "summary": candidate.preview.verdict.summary(),
                    "reasons": candidate.preview.verdict.reasons,
                    "cures": candidate.preview.verdict.cures,
                });
                if !candidate.preview.face_fights.is_empty() {
                    row["face_fights"] = json!(candidate.preview.face_fights);
                }
                if !candidate.preview.bevel_checks.is_empty() {
                    row["bevel_checks"] = json!(candidate.preview.bevel_checks);
                }
                if let Some(pt) = candidate.preview.worst_point
                    && let Some(rname) =
                        regions::nearest_region_name(&reference.regions, region_names, pt)
                {
                    row["worst_region"] = json!(rname);
                }
            }
            Err(error) => {
                row["error"] = json!(error);
            }
        }
        ways.push(row);
    }

    let error_label = if formula.is_some() {
        "Formula error"
    } else {
        "Surface error"
    };
    sheet(
        &stage_path.join("sheet.png"),
        columns,
        reference,
        region_names,
        error_label,
    )?;

    let canonical_source =
        std::fs::canonicalize(source).map_err(|e| path_error(source, e))?;
    let manifest = json!({
        "version": 1,
        "source": canonical_source,
        "region_error_mm": reference.region_error_mm,
        "formula": formula.map(|(function, file, origin)| json!({
            "function": function,
            "file": file,
            "origin": origin,
        })),
        "ways": ways,
        "regions": reference.region_summaries(),
        "region_names": region_names,
        "history": [],
    });
    write_json_atomic(&manifest, &stage_path.join("rounds.json"))?;
    std::fs::rename(stage_path, folder).map_err(|e| path_error(folder, e))?;

    Ok(json!({
        "picture": shown(&folder.join("sheet.png")),
        "rounds": shown(&folder.join("rounds.json")),
        "ways": ways,
        "regions": reference.regions.regions.len(),
        "error_reference": if formula.is_some() { "formula distance" } else { "heavy surface" },
        "stop": stop,
    }))
}

fn command_envelope(
    command: &Command,
    rest: &[String],
    action: impl FnOnce(&Words) -> Answer,
) -> Envelope {
    match Words::read_repeating(command, rest, &["--region", "--name"]) {
        Ok(words) => words.envelope(command.name(), action(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

pub(super) fn answer(
    command: &Command,
    rest: &[String],
    json: bool,
    action: impl FnOnce(&Words) -> Answer,
) -> Output {
    let env = command_envelope(command, rest, action);
    if json {
        return Output::Json(env);
    }
    let exit = env.exit_code();
    let text = match env.result {
        Ok((data, next)) => {
            let mut lines: Vec<_> = ["picture", "clip", "file", "rounds"]
                .into_iter()
                .filter_map(|key| data[key].as_str().map(str::to_owned))
                .collect();
            let failed = data["ways"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|c| c.get("error").is_some())
                .count()
                + data["failures"].as_array().map_or(0, Vec::len);
            let status = data["stop"].as_str().unwrap_or("Complete");
            lines.push(if data.get("ways").is_some() {
                format!("{status} · {failed} failed")
            } else {
                status.to_owned()
            });
            lines.extend(next);
            format!("{}\n", lines.join("\n"))
        }
        Err(error) => format!("{error}\n"),
    };
    Output::Text { text, exit }
}

pub(super) fn out(words: &Words, source: &Path, suffix: &str) -> PathBuf {
    words
        .get("--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| source.with_extension(suffix))
}

fn run_try(rest: &[String], json: bool) -> Output {
    answer(&TRY, rest, json, |words| {
        let mut studio = studio::Studio::new();
        try_round(words, None, &mut studio)
    })
}

fn try_round(
    words: &Words,
    cached: Option<&Arc<Reference>>,
    studio: &mut studio::Studio,
) -> Answer {
    let [input] = words.exactly("one heavy GLB or .parts.json file")?;
    let source = Path::new(input);
    if parts::is_parts_spec(source) {
        return parts::try_parts(words, source, studio);
    }
    let error_mm = words.number::<f32>("--error")?.unwrap_or(3.0);
    if !error_mm.is_finite() || error_mm <= 0.0 {
        return Err(words.wrong("--error must be a positive distance in mm"));
    }
    let map_size = words.number::<u32>("--map-size")?.unwrap_or(512);
    let formula = parse_formula(words)?;
    let reference = reference(source, error_mm, cached)?;
    let region_names =
        regions::parse_region_names(words, &reference.regions, &BTreeMap::new())?;
    let n = reference.mesh.triangles.len();
    let ways = if let Some(ways) = words.get("--ways") {
        ways.split(',')
            .map(|s| Way::parse(s.trim(), words))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        vec![
            Way::Source,
            Way::Light((n / 5).max(1)),
            Way::Light((n / 15).max(1)),
            Way::Mapped((n / 15).max(1)),
            Way::Mixed(error_mm),
            Way::Even((n / 5).max(8), false),
        ]
    };
    if !(1..=8).contains(&ways.len()) {
        return Err(words.wrong("choose at most eight ways"));
    }
    let mut columns = evaluate(&reference, &ways, map_size, formula.as_ref(), studio);
    let folder = out(words, source, "try");
    let cpu_only = studio::use_cpu(words);
    let best_accepted = columns
        .iter()
        .enumerate()
        .filter(|(_, c)| c.label != "source")
        .filter_map(|(i, c)| {
            c.result
                .as_ref()
                .ok()
                .filter(|cand| cand.preview.verdict.accepted)
                .map(|cand| (i, cand.preview.metrics))
        })
        .min_by(|(_, a), (_, b)| a.shading_rms.total_cmp(&b.shading_rms))
        .map(|(i, _)| letter(i));
    let any_rejected = columns
        .iter()
        .filter(|c| c.label != "source")
        .any(|c| c.result.as_ref().is_ok_and(|cand| !cand.preview.verdict.accepted));
    let stop_note = if best_accepted.is_none() && any_rejected {
        Some("No way passed quality rules")
    } else {
        None
    };
    let data = publish(
        &folder,
        source,
        &reference,
        &mut columns,
        &region_names,
        formula.as_ref(),
        studio,
        cpu_only,
        stop_note,
    )?;
    let next = match best_accepted {
        Some(col) => vec![format!(
            "rendom model mix {} --take {col}",
            quoted(&shown(&folder))
        )],
        None => {
            let advice = columns
                .iter()
                .filter(|c| c.label != "source")
                .find_map(|c| {
                    c.result
                        .as_ref()
                        .ok()
                        .and_then(|cand| cand.preview.verdict.next.clone())
                })
                .unwrap_or_else(|| {
                    "For boards and hard-edged shapes: build it from parts (rendom model make)."
                        .into()
                });
            vec![advice]
        }
    };
    Ok((data, next))
}
