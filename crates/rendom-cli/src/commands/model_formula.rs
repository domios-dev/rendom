use super::draw::open_gpu;
use super::words::Words;
use rendom_core::math::Vec3;
use rendom_core::{Error, Failure, FilmTime, FrameRate, Strikes, Tick};
use rendom_mesh::Mesh;
use rendom_model::FormulaMaps;
use rendom_render::{Film, field::Field};
use rendom_scene::Scene;
use serde_json::json;
use std::io::Write;
use std::path::Path;

pub fn bake(
    words: &Words,
    mesh: &Mesh,
    size: u32,
    padding: u32,
    out: &Path,
) -> Result<(Mesh, FormulaMaps), Error> {
    for key in ["--colour-function", "--pattern-function"] {
        if let Some(name) = words.get(key) {
            identifier(name, words)?;
        }
    }
    with_fields(words, |function, origin, open| {
        let mut distance = open(&format!("{function}(place)"))?;
        let open_vector = |flag| -> Result<Option<[Field; 3]>, Error> {
            let Some(name) = words.get(flag) else {
                return Ok(None);
            };
            Ok(Some([
                open(&format!("{name}(place).x"))?,
                open(&format!("{name}(place).y"))?,
                open(&format!("{name}(place).z"))?,
            ]))
        };
        let mut colour = open_vector("--colour-function")?;
        let mut pattern = open_vector("--pattern-function")?;
        let mut distance_at = |points: &[Vec3]| {
            Ok(distance
                .ask(points)?
                .into_iter()
                .map(|(value, _)| value)
                .collect())
        };
        let use_colour = colour.is_some();
        let use_pattern = pattern.is_some();
        let mut colour_at =
            |points: &[Vec3]| vector_at(colour.as_mut().expect("colour requested"), points);
        let mut pattern_at =
            |points: &[Vec3]| vector_at(pattern.as_mut().expect("pattern requested"), points);
        let formula = rendom_model::Formula {
            distance: &mut distance_at,
            origin,
            colour: use_colour.then_some(&mut colour_at as &mut rendom_model::VectorSampler),
            pattern: use_pattern.then_some(&mut pattern_at as &mut rendom_model::VectorSampler),
        };
        rendom_model::formula_maps(mesh, size, padding, out, formula)
    })
}

pub fn even(
    words: &Words,
    mesh: &Mesh,
    options: rendom_model::EvenOptions,
) -> Result<(Mesh, rendom_model::Even), Error> {
    with_fields(words, |function, origin, open| {
        let mut field = open(&format!("{function}(place)"))?;
        let limit = options.error_mm * 0.001;
        let mut distance = |points: &[Vec3]| {
            Ok(field
                .ask(points)?
                .into_iter()
                .map(|(value, _)| value)
                .collect::<Vec<_>>())
        };
        let mut project = |points: &[Vec3], normals: &[Vec3]| {
            rendom_model::project_formula(&mut distance, points, normals, origin, limit)
        };
        rendom_model::even(mesh, options, Some(&mut project))
    })
}

fn with_fields<T>(
    words: &Words,
    run: impl FnOnce(&str, Vec3, &dyn Fn(&str) -> Result<Field, Error>) -> Result<T, Error>,
) -> Result<T, Error> {
    let (function, file) = words
        .get("--function")
        .and_then(|s| s.split_once('='))
        .ok_or_else(|| words.wrong("give a function as --function NAME=FILE.slang"))?;
    let origin = if let Some(text) = words.get("--origin") {
        let coords: Vec<_> = text
            .split(',')
            .filter_map(|s| s.parse::<f32>().ok().filter(|x| x.is_finite()))
            .collect();
        if coords.len() != 3 || text.split(',').count() != 3 {
            return Err(words.wrong("--origin must be three finite metre coordinates X,Y,Z"));
        }
        [coords[0], coords[1], coords[2]]
    } else {
        return Err(words.wrong("give --origin X,Y,Z from data.at of bake form (0,0,0 if the model already uses function coordinates)"));
    };
    identifier(function, words)?;
    let file = std::fs::canonicalize(file).map_err(|why| {
        Error::new(
            Failure::NotFound,
            "model.function",
            format!("the Slang function file could not be opened: {why}"),
            "give --function NAME=FILE.slang",
        )
    })?;
    let source = file
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .replace('\\', "/");
    if source.contains(['\n', '\r', '"']) {
        return Err(words.wrong("the function path must not contain a quote or a line break"));
    }
    let folder = file.parent().unwrap_or(Path::new("."));
    let card = open_gpu()?;
    let open = |expression: &str| open_field_with_device(&card, &source, folder, expression);
    run(function, origin, &open)
}

/// Parse `--function NAME=FILE.slang` and optional `--origin X,Y,Z` (defaults to `0,0,0` when absent).
pub(super) fn parse_formula(words: &Words) -> Result<Option<(String, std::path::PathBuf, Vec3)>, Error> {
    let Some(spec) = words.get("--function") else {
        return Ok(None);
    };
    let (function, file) = spec
        .split_once('=')
        .ok_or_else(|| words.wrong("give a function as --function NAME=FILE.slang"))?;
    identifier(function, words)?;
    let origin = if let Some(text) = words.get("--origin") {
        let coords: Vec<_> = text
            .split(',')
            .filter_map(|s| s.parse::<f32>().ok().filter(|x| x.is_finite()))
            .collect();
        if coords.len() != 3 || text.split(',').count() != 3 {
            return Err(words.wrong("--origin must be three finite metre coordinates X,Y,Z"));
        }
        [coords[0], coords[1], coords[2]]
    } else {
        [0.0, 0.0, 0.0]
    };
    let canonical = std::fs::canonicalize(file).map_err(|why| {
        Error::new(
            Failure::NotFound,
            "model.function",
            format!("the Slang function file could not be opened: {why}"),
            "give --function NAME=FILE.slang",
        )
    })?;
    Ok(Some((function.to_owned(), canonical, origin)))
}

/// Open a distance `Field` on an existing GPU device so callers share one GPU start.
pub(super) fn open_distance_field(
    card: &rendom_gpu::Device,
    function: &str,
    file: &Path,
) -> Result<Field, Error> {
    let source = file
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .replace('\\', "/");
    if source.contains(['\n', '\r', '"']) {
        return Err(Error::new(
            Failure::Usage,
            "cli.usage",
            "the function path must not contain a quote or a line break",
            "pass a clean path in --function NAME=FILE.slang",
        ));
    }
    let folder = file.parent().unwrap_or(Path::new("."));
    open_field_with_device(card, &source, folder, &format!("{function}(place)"))
}

fn open_field_with_device(
    card: &rendom_gpu::Device,
    source: &str,
    folder: &Path,
    expression: &str,
) -> Result<Field, Error> {
    let scene = Scene::read(
        "model-formula.json",
        &json!({
            "schema":"rendom.scene/1", "name":"model_formula", "frame":[256,256], "seed":1, "objects":[], "looks":{},
            "shots":[{"name":"s1","from":0,"to":1,"camera":[{"at":0,"pos":[0,-5,0],"target":[0,0,0],"vfov":30}]}]
        })
        .to_string(),
    )?;
    let time = FilmTime {
        rate: FrameRate::new(24, 1)?,
        end: Tick(48000),
        strikes: Strikes::default(),
    };
    let film = Film {
        scene: &scene,
        time: &time,
        folder,
        rows: None,
    };
    let mut file = tempfile::Builder::new()
        .prefix("rendom_model_")
        .suffix(".slang")
        .tempfile()
        .map_err(wrapper_error)?;
    write!(file, "import film;\n#include \"{source}\"\nFieldPoint film_distance(float3 place, FilmMoment moment) {{ FieldPoint found; found.object = 1; found.pattern_point = place; found.distance = {expression}; return found; }}\n")
        .map_err(wrapper_error)?;
    file.flush().map_err(wrapper_error)?;
    Field::of_file(card, film, file.path(), Tick(0))
}

fn vector_at(fields: &mut [Field; 3], points: &[Vec3]) -> Result<Vec<Vec3>, Error> {
    let x = fields[0].ask(points)?;
    let y = fields[1].ask(points)?;
    let z = fields[2].ask(points)?;
    Ok(x.into_iter()
        .zip(y)
        .zip(z)
        .map(|(((x, _), (y, _)), (z, _))| [x, y, z])
        .collect())
}

fn identifier(name: &str, words: &Words) -> Result<(), Error> {
    let mut bytes = name.bytes();
    if bytes
        .next()
        .is_none_or(|b| b != b'_' && !b.is_ascii_alphabetic())
        || bytes.any(|b| b != b'_' && !b.is_ascii_alphanumeric())
    {
        return Err(words.wrong(format!("invalid Slang function name {name:?}")));
    }
    Ok(())
}

fn wrapper_error(error: std::io::Error) -> Error {
    Error::new(
        Failure::Engine,
        "model.function",
        format!("cannot write the formula wrapper: {error}"),
        "check the temporary directory",
    )
}
