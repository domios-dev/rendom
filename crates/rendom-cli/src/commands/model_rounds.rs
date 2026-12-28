mod tune;
mod turn;

use super::model::ERRORS;
use super::shown;
use super::words::{Words, quoted};
use crate::table::{Action, Arg, Command, Example, Output};
use rendom_core::{Envelope, Error, Failure};
use rendom_mesh::Mesh;
use rendom_model::{BACKGROUND, EvenOptions, Limit, PANEL, RoundPreview, RoundReference};
use rendom_sheet::{Canvas, font::draw_text, write_json_atomic, write_sheet_png};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;

type Answer = Result<(Value, Vec<String>), Error>;
const LABEL: [u8; 3] = [231, 236, 243];
const MUTED: [u8; 3] = [165, 181, 202];
const RED: [u8; 3] = [255, 139, 128];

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
    about: "Up to eight ways: source, light:N, even:N, adaptive:N, mixed:MM or planar:MM.",
};

pub const COMMANDS: &[Command] = &[TRY, tune::COMMAND, turn::COMMAND];

const TRY: Command = Command {
    path: &["model", "try"],
    topic: "meshes",
    summary: "Compare modelling methods on one sheet under grazing light.",
    usage: "rendom model try IN.glb [--ways LIST] [--out NEW_FOLDER] [--json]",
    args: &[INPUT, WAYS, OUT],
    example: Example {
        command: "rendom model try heavy.glb --ways source,light:5000,mixed:3 --out round-one",
        needs_gpu: false,
        expect: "One PNG with every way, downloadable GLBs and a rounds.json manifest.",
    },
    errors: ERRORS,
    next: "Pick the column with the best shading.",
    needs_gpu: false,
    run: Action::TextOrJson(run_try),
};

#[derive(Clone, Copy)]
enum Way {
    Source,
    Light(usize),
    Even(usize, bool),
    Mixed(f32),
    Planar(f32),
}

impl Way {
    fn parse(value: &str, words: &Words) -> Result<Self, Error> {
        if value == "source" {
            return Ok(Self::Source);
        }
        let invalid = || words.wrong(format!("unknown or invalid way {value:?}; see --ways"));
        let (method, value) = value.split_once(':').ok_or_else(invalid)?;
        match method {
            "light" | "even" | "adaptive" => {
                let n = value
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(invalid)?;
                Ok(if method == "light" {
                    Self::Light(n)
                } else {
                    Self::Even(n, method == "adaptive")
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

    fn label(self) -> String {
        match self {
            Self::Source => "source".into(),
            Self::Light(n) => format!("light:{n}"),
            Self::Even(n, false) => format!("even:{n}"),
            Self::Even(n, true) => format!("adaptive:{n}"),
            Self::Mixed(mm) => format!("mixed:{mm}"),
            Self::Planar(mm) => format!("planar:{mm}"),
        }
    }

    fn mesh(self, heavy: &Mesh) -> Result<Mesh, Error> {
        match self {
            Self::Source => Ok(heavy.clone()),
            Self::Light(n) => Ok(rendom_model::light(heavy, Limit::Triangles(n))?.0),
            Self::Even(triangles, adaptive) => Ok(rendom_model::even(
                heavy,
                EvenOptions {
                    triangles,
                    adaptive,
                    error_mm: 3.0,
                    feature_angle_degrees: 45.0,
                    passes: 1,
                },
                None,
            )?
            .0),
            Self::Mixed(mm) => Ok(rendom_model::mixed(heavy, mm)?.0),
            Self::Planar(mm) => Ok(rendom_model::planar(heavy, mm)?.0),
        }
    }
}

struct Candidate {
    mesh: Mesh,
    preview: RoundPreview,
}

struct Column {
    label: String,
    result: Result<Candidate, Error>,
}

pub(super) struct Reference {
    pub(super) source: PathBuf,
    mesh: Mesh,
    preview: RoundReference,
}

impl Reference {
    pub(super) fn open(source: &Path) -> Result<Arc<Self>, Error> {
        let mesh = rendom_model::read(source)?;
        let preview = RoundReference::new(&mesh)?;
        Ok(Arc::new(Self {
            source: source.to_owned(),
            mesh,
            preview,
        }))
    }
}

fn reference(source: &Path, cached: Option<&Arc<Reference>>) -> Result<Arc<Reference>, Error> {
    match cached.filter(|r| r.source == source) {
        Some(reference) => Ok(Arc::clone(reference)),
        None => Reference::open(source),
    }
}

pub(super) fn serve(words: &[String], reference: &Arc<Reference>) -> Envelope {
    let Some((verb, rest)) = words.split_first() else {
        return request_error("give a model verb");
    };
    let (command, action): (&Command, fn(&Words, Option<&Arc<Reference>>) -> Answer) =
        match verb.as_str() {
            "try" => (&TRY, try_round),
            "tune" => (&tune::COMMAND, tune::execute),
            "turn" => (&turn::COMMAND, turn::execute),
            _ => return request_error("model request needs try, tune or turn"),
        };
    let mut args = vec![reference.source.to_string_lossy().into_owned()];
    args.extend_from_slice(rest);
    command_envelope(command, &args, |words| action(words, Some(reference)))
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

fn make_candidate(reference: &Reference, way: Way) -> Column {
    let heavy = &reference.mesh;
    let result = if matches!(way, Way::Source) {
        reference
            .preview
            .inspect(heavy, heavy)
            .map(|preview| Candidate {
                mesh: heavy.clone(),
                preview,
            })
    } else {
        way.mesh(heavy).and_then(|mesh| {
            let preview = reference.preview.inspect(heavy, &mesh)?;
            Ok(Candidate { mesh, preview })
        })
    };
    Column {
        label: way.label(),
        result,
    }
}

fn evaluate(reference: &Reference, ways: &[Way]) -> Vec<Column> {
    std::thread::scope(|scope| {
        let jobs: Vec<_> = ways
            .iter()
            .map(|&way| (way, scope.spawn(move || make_candidate(reference, way))))
            .collect();
        jobs.into_iter()
            .map(|(way, job)| {
                job.join().unwrap_or_else(|_| Column {
                    label: way.label(),
                    result: Err(Error::new(
                        Failure::Engine,
                        "model.round",
                        "candidate worker failed",
                        "retry with fewer ways",
                    )),
                })
            })
            .collect()
    })
}

fn draw_panel(canvas: &mut Canvas, left: i32, top: i32, pixels: &[[u8; 3]]) {
    for (i, &pixel) in pixels.iter().enumerate() {
        let i = i as i32;
        canvas.set_pixel(left + i % PANEL as i32, top + i / PANEL as i32, pixel);
    }
}

fn letter(i: usize) -> char {
    char::from(b'A' + i as u8)
}

fn sheet(path: &Path, columns: &[Column]) -> Result<(), Error> {
    const HEADER: i32 = 52;
    const GUTTER: i32 = 14;
    const SIDE: i32 = 134;
    let step = PANEL as i32 + GUTTER;
    let mut canvas = Canvas::new(
        (SIDE + step * columns.len() as i32) as u32,
        (HEADER + step * 4 + 30) as u32,
        [15, 20, 28],
    )?;
    let scale = columns
        .iter()
        .filter_map(|c| c.result.as_ref().ok())
        .map(|c| c.preview.metrics.max_sampled_mm)
        .fold(0.1_f32, f32::max);
    for (i, row) in ["Grazing light", "Wire", "Stars / slivers", "Surface error"]
        .iter()
        .enumerate()
    {
        draw_text(
            &mut canvas,
            9,
            HEADER + i as i32 * step + 10,
            row,
            12.0,
            MUTED,
            true,
        );
    }
    for (i, column) in columns.iter().enumerate() {
        let left = SIDE + i as i32 * step;
        draw_text(
            &mut canvas,
            left + 6,
            6,
            &format!("{}  {}", letter(i), column.label),
            17.0,
            LABEL,
            true,
        );
        let candidate = match &column.result {
            Ok(candidate) => candidate,
            Err(error) => {
                for j in 0..4 {
                    canvas.fill_rect(
                        left,
                        HEADER + step * j,
                        PANEL as i32,
                        PANEL as i32,
                        BACKGROUND,
                    );
                }
                draw_text(
                    &mut canvas,
                    left + 6,
                    HEADER + 15,
                    "FAILED",
                    18.0,
                    RED,
                    true,
                );
                for (line, chunk) in wrap(&error.message, 29).iter().take(7).enumerate() {
                    draw_text(
                        &mut canvas,
                        left + 6,
                        HEADER + 44 + line as i32 * 17,
                        chunk,
                        13.0,
                        MUTED,
                        false,
                    );
                }
                continue;
            }
        };
        let p = &candidate.preview;
        let m = p.metrics;
        let numbers = format!(
            "{} tris  {} stars  {:.2} mm",
            m.triangles, m.stars, m.max_sampled_mm
        );
        draw_text(&mut canvas, left + 6, 28, &numbers, 13.0, MUTED, false);
        draw_panel(&mut canvas, left, HEADER, &p.shaded);
        draw_panel(&mut canvas, left, HEADER + step, &p.wire);
        draw_panel(&mut canvas, left, HEADER + step * 2, &p.quality);
        let pixels: Vec<_> = p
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
        draw_panel(&mut canvas, left, HEADER + step * 3, &pixels);
    }
    draw_text(
        &mut canvas,
        SIDE,
        HEADER + step * 4 + 3,
        &format!(
            "Error scale: blue 0 mm to red {scale:.2} mm  |  yellow stars and fans, red angles below 15 degrees"
        ),
        13.0,
        MUTED,
        false,
    );
    write_sheet_png(&canvas.into_image()?, path)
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

fn path_error(path: &Path, error: impl std::fmt::Display) -> Error {
    Error::new(
        Failure::Engine,
        "model.round",
        format!("{}: {error}", path.display()),
        "choose a writable new output folder",
    )
}

fn stage(folder: &Path) -> Result<tempfile::TempDir, Error> {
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
    columns: &[Column],
    stop: Option<&str>,
) -> Result<Value, Error> {
    let stage = stage(folder)?;
    let stage_path = stage.path();
    let mut ways = Vec::new();
    for (i, column) in columns.iter().enumerate() {
        let id = letter(i);
        let mut row = json!({"id": id, "way": column.label});
        match &column.result {
            Ok(candidate) => {
                let file = format!("{id}.glb");
                rendom_model::write(&stage_path.join(&file), &candidate.mesh)?;
                row["file"] = json!(file);
                row["metrics"] = json!(candidate.preview.metrics);
            }
            Err(error) => row["error"] = json!(error),
        }
        ways.push(row);
    }
    sheet(&stage_path.join("sheet.png"), columns)?;
    let source = std::fs::canonicalize(source).map_err(|e| path_error(source, e))?;
    write_json_atomic(
        &json!({"version": 1, "source": source, "ways": ways}),
        &stage_path.join("rounds.json"),
    )?;
    std::fs::rename(stage_path, folder).map_err(|e| path_error(folder, e))?;
    Ok(json!({
        "picture": shown(&folder.join("sheet.png")),
        "rounds": shown(&folder.join("rounds.json")),
        "ways": ways,
        "error_reference": "heavy surface",
        "stop": stop,
    }))
}

fn command_envelope(
    command: &Command,
    rest: &[String],
    action: impl FnOnce(&Words) -> Answer,
) -> Envelope {
    match Words::read_repeating(command, rest, &["--region"]) {
        Ok(words) => words.envelope(command.name(), action(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn answer(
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
            let mut lines: Vec<_> = ["picture", "clip", "rounds"]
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

fn out(words: &Words, source: &Path, suffix: &str) -> PathBuf {
    words
        .get("--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| source.with_extension(suffix))
}

fn run_try(rest: &[String], json: bool) -> Output {
    answer(&TRY, rest, json, |words| try_round(words, None))
}

fn try_round(words: &Words, cached: Option<&Arc<Reference>>) -> Answer {
    let [input] = words.exactly("one heavy GLB")?;
    let source = Path::new(input);
    let reference = reference(source, cached)?;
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
            Way::Mixed(3.0),
            Way::Even((n / 5).max(8), false),
        ]
    };
    if !(1..=8).contains(&ways.len()) {
        return Err(words.wrong("choose at most eight ways"));
    }
    let columns = evaluate(&reference, &ways);
    let folder = out(words, source, "try");
    let data = publish(&folder, source, &columns, None)?;
    let next = columns
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            c.result
                .as_ref()
                .ok()
                .map(|candidate| (i, candidate.preview.metrics))
        })
        .filter(|&(_, m)| m.triangles < n)
        .min_by(|(_, a), (_, b)| a.shading_rms.total_cmp(&b.shading_rms))
        .map(|(i, _)| i)
        .map(|i| {
            format!(
                "rendom model check {}",
                quoted(&shown(&folder.join(format!("{}.glb", letter(i)))))
            )
        })
        .unwrap_or_else(|| format!("rendom model check {}", quoted(input)));
    Ok((data, vec![next]))
}
