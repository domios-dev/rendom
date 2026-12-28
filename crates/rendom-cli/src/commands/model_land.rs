//! `rendom model land`: procedural landscape mesh, maps, masks, and scatter generator.
//!
//! Runs GPU-accelerated Mei-Decaudin-Hu (2007) shallow-water hydraulic + thermal erosion
//! and user Slang height functions on Vulkan compute via `rendom-gpu` / `rendom-shader` /
//! `rendom-graph` (with automatic CPU fallback for erosion when `--no-gpu` is set).

use super::draw::open_gpu;
use super::shown;
use super::words::Words;
use crate::table::{Action, Arg, Command, ErrorDoc, Example};
use rendom_core::{Digest, Envelope, Error, Failure};
use rendom_gpu::Device;
use rendom_graph::{Graph as Passes, Runner};
use rendom_model::{
    CpuOnlyHooks, ErosionParams, LandGpuHooks, LandSpec, LayerSpec, MaterialPreset,
    build_land_with_hooks, export_maps_dir, read_land_spec, write,
};
use rendom_scene::table_bin::write_rtab_file;
use rendom_scene::{TABLE_BIN_SCHEMA, TableFile, TableMaker};
use rendom_shader::{Compiler, ShaderSource};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

type Answer = Result<(Value, Vec<String>), Error>;

const ERRORS: &[ErrorDoc] = &[
    ErrorDoc {
        code: "model.surface",
        failure: Failure::Refused,
        when: "The *.land.json specification or heightmap input is invalid.",
    },
    ErrorDoc {
        code: "model.function",
        failure: Failure::Engine,
        when: "A Slang height function or GPU erosion shader could not be compiled or run.",
    },
    ErrorDoc {
        code: "model.write",
        failure: Failure::Engine,
        when: "An output GLB, map, or scatter table could not be written.",
    },
    ErrorDoc {
        code: "model.png",
        failure: Failure::Engine,
        when: "A map or heightmap PNG could not be read or encoded.",
    },
];

pub const COMMANDS: &[Command] = &[Command {
    path: &["model", "land"],
    topic: "land",
    summary: "Build a crack-free adaptive landscape GLB, maps, masks and scatter tables from a *.land.json file or directly from an elevation picture.",
    usage: "rendom model land [SPEC.land.json] [--from-heightmap PNG] [--size W,H] [--relief M] [--min-height M] [--camera X,Y] [--target X,Y] [--preset NAME] [--flatten X,Y,W,D] --out OUT.glb [--maps DIR] [--scatter DIR] [--mask-size N] [--seed N] [--no-gpu]",
    args: &[
        Arg {
            name: "<spec>",
            value: "",
            required: false,
            unit: "path",
            default: "none (required unless --from-heightmap is set)",
            about: "JSON landscape specification (*.land.json, schema rendom.land/1).",
        },
        Arg {
            name: "--from-heightmap",
            value: "PNG",
            required: false,
            unit: "path",
            default: "none",
            about: "Build directly from a 16-bit or 8-bit elevation PNG (e.g. public-domain USGS 3DEP DEM) without writing a JSON spec.",
        },
        Arg {
            name: "--size",
            value: "W,H",
            required: false,
            unit: "metres",
            default: "10000,10000",
            about: "World width and depth in metres for --from-heightmap (e.g. 26000,26000).",
        },
        Arg {
            name: "--relief",
            value: "M",
            required: false,
            unit: "metres",
            default: "2000",
            about: "Elevation span from black to white in metres for --from-heightmap.",
        },
        Arg {
            name: "--min-height",
            value: "M",
            required: false,
            unit: "metres",
            default: "0",
            about: "Minimum elevation in metres for --from-heightmap.",
        },
        Arg {
            name: "--camera",
            value: "X,Y",
            required: false,
            unit: "metres",
            default: "0,0",
            about: "Near focus / camera ground coordinate for --from-heightmap.",
        },
        Arg {
            name: "--target",
            value: "X,Y",
            required: false,
            unit: "metres",
            default: "none",
            about: "Optional distant peak or face focus coordinate for --from-heightmap.",
        },
        Arg {
            name: "--preset",
            value: "NAME",
            required: false,
            unit: "name",
            default: "mountain",
            about: "Material & cliff preset for --from-heightmap: mountain, dunes, canyon, coast, basalt, meadow.",
        },
        Arg {
            name: "--flatten",
            value: "X,Y,W,D",
            required: false,
            unit: "metres",
            default: "none",
            about: "Optional level courtyard pad at X,Y of size W x D metres for --from-heightmap.",
        },
        Arg {
            name: "--out",
            value: "PATH",
            required: true,
            unit: "path",
            default: "none (required)",
            about: "Output GLB path.",
        },
        Arg {
            name: "--maps",
            value: "DIR",
            required: false,
            unit: "path",
            default: "none",
            about: "Write standalone height16.png, mask_{slope,height,wetness,wind}.png, masks_rgba.png, and per-ring normal/AO/albedo PNGs.",
        },
        Arg {
            name: "--scatter",
            value: "DIR",
            required: false,
            unit: "path",
            default: "none",
            about: "Write binary *.rtab copy tables for every scatter layer defined in the spec.",
        },
        Arg {
            name: "--mask-size",
            value: "N",
            required: false,
            unit: "pixels",
            default: "1024",
            about: "Square resolution for standalone mask and 16-bit heightmap PNGs under --maps.",
        },
        Arg {
            name: "--seed",
            value: "N",
            required: false,
            unit: "integer",
            default: "spec.seed",
            about: "Override the landscape random seed.",
        },
        Arg {
            name: "--no-gpu",
            value: "",
            required: false,
            unit: "switch",
            default: "off",
            about: "Run erosion on CPU without opening the graphics card (slang layers still require GPU).",
        },
    ],
    example: Example {
        command: "rendom model land valley.land.json --out valley.glb --maps maps --no-gpu",
        needs_gpu: false,
        expect: "data.file, triangles, tiles, lod_depths, interior_cracks=0, star_vertices=0, and elevation_range",
    },
    errors: ERRORS,
    next: "rendom scene mesh add terrain OUT.glb --by NAME",
    needs_gpu: false,
    run: Action::Json(run_land),
}];

fn run_land(rest: &[String]) -> Envelope {
    let command = &COMMANDS[0];
    match Words::read(command, rest) {
        Ok(words) => words.envelope(command.name(), exec_land(&words)),
        Err(error) => Envelope {
            command: command.name(),
            result: Err(error),
        },
    }
}

fn parse_pair(words: &Words, flag: &str, text: &str) -> Result<[f32; 2], Error> {
    let parts: Vec<&str> = text.split(',').collect();
    if parts.len() != 2 {
        return Err(words.wrong(format!("{flag} expects X,Y, got {text}")));
    }
    let a: f32 = parts[0]
        .trim()
        .parse()
        .map_err(|_| words.wrong(format!("{flag} first number invalid: {text}")))?;
    let b: f32 = parts[1]
        .trim()
        .parse()
        .map_err(|_| words.wrong(format!("{flag} second number invalid: {text}")))?;
    Ok([a, b])
}

fn parse_quad(words: &Words, flag: &str, text: &str) -> Result<[f32; 4], Error> {
    let parts: Vec<&str> = text.split(',').collect();
    if parts.len() != 4 {
        return Err(words.wrong(format!("{flag} expects X,Y,W,D, got {text}")));
    }
    let mut out = [0.0f32; 4];
    for (i, p) in parts.iter().enumerate() {
        out[i] = p
            .trim()
            .parse()
            .map_err(|_| words.wrong(format!("{flag} invalid number in {text}")))?;
    }
    Ok(out)
}

fn parse_preset(words: &Words, name: &str) -> Result<MaterialPreset, Error> {
    match name {
        "mountain" => Ok(MaterialPreset::Mountain),
        "dunes" => Ok(MaterialPreset::Dunes),
        "canyon" => Ok(MaterialPreset::Canyon),
        "coast" => Ok(MaterialPreset::Coast),
        "basalt" => Ok(MaterialPreset::Basalt),
        "meadow" => Ok(MaterialPreset::Meadow),
        other => Err(words.wrong(format!(
            "--preset {other} unknown; use mountain, dunes, canyon, coast, basalt or meadow"
        ))),
    }
}

fn exec_land(words: &Words) -> Answer {
    let out_arg = words
        .get("--out")
        .ok_or_else(|| words.wrong("--out PATH is required"))?;
    let out_path = Path::new(out_arg);

    let (mut spec, base_dir_buf) = if let Some(hm_arg) = words.get("--from-heightmap") {
        if !words.plain.is_empty() {
            return Err(words.wrong("pass either SPEC.land.json or --from-heightmap PNG, not both"));
        }
        let size = match words.get("--size") {
            Some(s) => parse_pair(words, "--size", s)?,
            None => [10_000.0, 10_000.0],
        };
        let relief = words.number::<f32>("--relief")?.unwrap_or(2000.0);
        let min_height = words.number::<f32>("--min-height")?.unwrap_or(0.0);
        let camera = match words.get("--camera") {
            Some(s) => parse_pair(words, "--camera", s)?,
            None => [0.0, 0.0],
        };
        let target = match words.get("--target") {
            Some(s) => Some(parse_pair(words, "--target", s)?),
            None => None,
        };
        let preset = match words.get("--preset") {
            Some(s) => parse_preset(words, s)?,
            None => MaterialPreset::Mountain,
        };
        let flatten = match words.get("--flatten") {
            Some(s) => Some(parse_quad(words, "--flatten", s)?),
            None => None,
        };
        let seed = words.number::<u32>("--seed")?.unwrap_or(314);
        let spec = LandSpec::from_heightmap(
            hm_arg.to_owned(),
            size,
            min_height,
            relief,
            camera,
            target,
            preset,
            flatten,
            seed,
        )?;
        (spec, std::path::PathBuf::from("."))
    } else {
        let [spec_arg] = words.exactly::<1>("a *.land.json specification (or pass --from-heightmap PNG)")?;
        let spec_path = Path::new(spec_arg);
        let mut spec = read_land_spec(spec_path)?;
        if let Some(seed_str) = words.get("--seed") {
            let seed: u32 = seed_str
                .parse()
                .map_err(|_| words.wrong(format!("--seed {seed_str} is not an unsigned integer")))?;
            spec.seed = seed;
        }
        let base_dir = spec_path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
        (spec, base_dir)
    };
    let spec_path_base = base_dir_buf.as_path();
    let _ = &mut spec;

    let mask_size: u32 = if let Some(ms) = words.get("--mask-size") {
        let n: u32 = ms
            .parse()
            .map_err(|_| words.wrong(format!("--mask-size {ms} is not an integer")))?;
        if !(32..=4096).contains(&n) {
            return Err(words.wrong("--mask-size must be in 32..=4096"));
        }
        n
    } else {
        1024
    };

    let base_dir = spec_path_base;

    let needs_gpu = !words.has("--no-gpu")
        && spec.layers.iter().any(|l| {
            matches!(
                l,
                LayerSpec::Slang { .. } | LayerSpec::Erosion { gpu: true, .. }
            )
        });

    let built = if needs_gpu {
        let gpu = open_gpu()?;
        let mut hooks = GpuLandHooks::new(&gpu);
        build_land_with_hooks(&spec, base_dir, &mut hooks)?
    } else {
        let mut hooks = CpuOnlyHooks;
        build_land_with_hooks(&spec, base_dir, &mut hooks)?
    };

    write(out_path, &built.mesh)?;

    let mut written_maps = Vec::new();
    if let Some(maps_dir) = words.get("--maps") {
        written_maps = export_maps_dir(
            Path::new(maps_dir),
            &built.heightfield,
            &built.baked_rings,
            &built.ring_names,
            mask_size,
        )?;
    }

    let mut written_scatter = Vec::new();
    if let Some(scatter_dir) = words.get("--scatter") {
        let dir = Path::new(scatter_dir);
        std::fs::create_dir_all(dir).map_err(|e| {
            Error::new(
                Failure::Engine,
                "model.write",
                format!("{}: {e}", dir.display()),
                "check the --scatter directory",
            )
        })?;
        for sc in &built.scatter {
            let file_path = dir.join(format!("{}.rtab", sc.name));
            let mut parameters = BTreeMap::new();
            parameters.insert("seed".to_owned(), json!(spec.seed));
            parameters.insert("layer".to_owned(), json!(sc.name));
            parameters.insert("models".to_owned(), json!(sc.models));
            let maker_digest = Digest::of(
                serde_json::to_vec(&parameters)
                    .unwrap_or_default()
                    .as_slice(),
            );
            let tf = TableFile {
                schema: TABLE_BIN_SCHEMA.to_owned(),
                maker: TableMaker {
                    script: "land_scatter".to_owned(),
                    parameters,
                    digest: maker_digest,
                },
                columns: sc.table.clone(),
                shapes: Vec::new(),
            };
            let digest = write_rtab_file(&tf, &file_path)?;
            written_scatter.push(json!({
                "name": sc.name,
                "file": shown(&file_path),
                "digest": digest.to_string(),
                "count": sc.count,
                "clumps": sc.clumps_placed,
                "models": sc.models,
                "bounds": sc.bounds,
            }));
        }
    }

    let r = &built.report;
    let size_xyz = [
        r.bounds[1][0] - r.bounds[0][0],
        r.bounds[1][1] - r.bounds[0][1],
        r.bounds[1][2] - r.bounds[0][2],
    ];
    let center = [
        0.5 * (r.bounds[0][0] + r.bounds[1][0]),
        0.5 * (r.bounds[0][1] + r.bounds[1][1]),
        0.5 * (r.bounds[0][2] + r.bounds[1][2]),
    ];

    let data = json!({
        "file": shown(out_path),
        "seed": r.seed,
        "size_xy": r.size_xy,
        "size": size_xyz,
        "at": center,
        "elevation_range": r.elevation_range,
        "bounds": r.bounds,
        "vertices": r.vertices,
        "triangles": r.triangles,
        "tiles": r.tiles,
        "lod_depths": r.lod_depths,
        "cell_range_m": r.cell_range_m,
        "interior_cracks": r.interior_cracks,
        "star_vertices": r.star_vertices,
        "max_valence": r.max_valence,
        "basalt_columns": r.basalt_columns,
        "used_gpu_erosion": r.used_gpu_erosion,
        "used_gpu_slang": r.used_gpu_slang,
        "rings": r.rings,
        "maps": written_maps,
        "scatter": written_scatter,
        "timing_ms": {
            "height": (r.height_ms * 100.0).round() / 100.0,
            "mesh": (r.mesh_ms * 100.0).round() / 100.0,
            "maps": (r.maps_ms * 100.0).round() / 100.0,
            "total": (r.total_ms * 100.0).round() / 100.0,
        },
    });

    let next = vec![format!(
        "rendom scene mesh add terrain {} --by NAME",
        shown(out_path)
    )];
    Ok((data, next))
}

// ---------------------------------------------------------------------------
// GPU compute acceleration (Slang + Vulkan): hydraulic/thermal erosion & Slang height layers
// ---------------------------------------------------------------------------

fn erosion_uniform_words(
    width: u32,
    height: u32,
    cell_x: f32,
    cell_y: f32,
    dt: f32,
    rain_step: f32,
    evap_keep: f32,
    k_c: f32,
    k_s: f32,
    k_d: f32,
    tan_talus: f32,
    thermal_rate: f32,
) -> [u32; 12] {
    [
        width,
        height,
        cell_x.to_bits(),
        cell_y.to_bits(),
        dt.to_bits(),
        rain_step.to_bits(),
        evap_keep.to_bits(),
        k_c.to_bits(),
        k_s.to_bits(),
        k_d.to_bits(),
        tan_talus.to_bits(),
        thermal_rate.to_bits(),
    ]
}

fn slang_height_uniform_words(
    width: u32,
    height: u32,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
) -> [u32; 8] {
    [
        width,
        height,
        min_x.to_bits(),
        min_y.to_bits(),
        max_x.to_bits(),
        max_y.to_bits(),
        0,
        0,
    ]
}

/// Shared push-constant header for GPU erosion compute passes.
const EROSION_HEADER_SLANG: &str = r#"
struct ErosionParams {
    uint width;
    uint height;
    float cell_x;
    float cell_y;
    float dt;
    float rain_step;
    float evap_keep;
    float k_c;
    float k_s;
    float k_d;
    float tan_talus;
    float thermal_rate;
};
[[vk::push_constant]] ConstantBuffer<ErosionParams> p;
"#;

/// Pass 1: rainfall + hydrostatic outflow flux update (Mei-Decaudin-Hu 2007).
const EROSION_FLUX_SLANG: &str = r#"
StructuredBuffer<float> terrain_in;
RWStructuredBuffer<float> water;
RWStructuredBuffer<float4> flux;

[shader("compute")]
[numthreads(16, 16, 1)]
void step_flux(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.width || id.y >= p.height) return;
    uint i = id.y * p.width + id.x;
    float w_here = water[i] + p.rain_step;
    water[i] = w_here;

    float h = terrain_in[i] + w_here;
    float pipe_len = 0.5 * (p.cell_x + p.cell_y);
    float flux_scale = p.dt * 9.81 / max(pipe_len, 0.25);
    float4 f = flux[i];

    f.x = (id.x > 0u) ? max(0.0, f.x + flux_scale * (h - (terrain_in[i - 1u] + water[i - 1u] + p.rain_step))) : 0.0;
    f.y = (id.x + 1u < p.width) ? max(0.0, f.y + flux_scale * (h - (terrain_in[i + 1u] + water[i + 1u] + p.rain_step))) : 0.0;
    f.z = (id.y > 0u) ? max(0.0, f.z + flux_scale * (h - (terrain_in[i - p.width] + water[i - p.width] + p.rain_step))) : 0.0;
    f.w = (id.y + 1u < p.height) ? max(0.0, f.w + flux_scale * (h - (terrain_in[i + p.width] + water[i + p.width] + p.rain_step))) : 0.0;

    float sum = f.x + f.y + f.z + f.w;
    if (sum > 1e-8) {
        float k = min(1.0, (w_here * p.cell_x * p.cell_y) / (sum * p.dt));
        f *= k;
    }
    flux[i] = f;
}
"#;

/// Pass 2: water depth, velocity, erosion & deposition, wetness accumulation.
const EROSION_ERODE_SLANG: &str = r#"
StructuredBuffer<float4> flux_in;
StructuredBuffer<float> water_in;
StructuredBuffer<float> terrain_in;
StructuredBuffer<float> sediment_in;
StructuredBuffer<float> sed_acc_in;
RWStructuredBuffer<float> water;
RWStructuredBuffer<float2> vel;
RWStructuredBuffer<float> terrain_out;
RWStructuredBuffer<float> sediment;
RWStructuredBuffer<float> sed_acc_out;
RWStructuredBuffer<float> wetness;

[shader("compute")]
[numthreads(16, 16, 1)]
void step_erode(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.width || id.y >= p.height) return;
    uint i = id.y * p.width + id.x;
    float cell_area = p.cell_x * p.cell_y;

    float4 f = flux_in[i];
    float in_l = (id.x > 0u) ? flux_in[i - 1u].y : 0.0;
    float in_r = (id.x + 1u < p.width) ? flux_in[i + 1u].x : 0.0;
    float in_t = (id.y > 0u) ? flux_in[i - p.width].w : 0.0;
    float in_b = (id.y + 1u < p.height) ? flux_in[i + p.width].z : 0.0;

    float d1 = water_in[i];
    float dv = p.dt * ((in_l + in_r + in_t + in_b) - (f.x + f.y + f.z + f.w));
    float d2 = max(0.0, d1 + dv / cell_area);
    water[i] = d2;

    float d_avg = 0.5 * (d1 + d2);
    float2 v = float2(0.0, 0.0);
    if (d_avg > 1e-5) {
        float wx = 0.5 * (in_l - f.x + f.y - in_r);
        float wy = 0.5 * (in_t - f.z + f.w - in_b);
        v = clamp(float2(wx / (p.cell_y * d_avg), wy / (p.cell_x * d_avg)), float2(-40.0), float2(40.0));
    }
    vel[i] = v;

    uint xm = (id.x > 0u) ? (id.x - 1u) : 0u;
    uint xp = (id.x + 1u < p.width) ? (id.x + 1u) : (p.width - 1u);
    uint ym = (id.y > 0u) ? (id.y - 1u) : 0u;
    uint yp = (id.y + 1u < p.height) ? (id.y + 1u) : (p.height - 1u);

    float gx = (terrain_in[id.y * p.width + xp] - terrain_in[id.y * p.width + xm]) / (float(max(xp - xm, 1u)) * p.cell_x);
    float gy = (terrain_in[yp * p.width + id.x] - terrain_in[ym * p.width + id.x]) / (float(max(yp - ym, 1u)) * p.cell_y);
    float grad = sqrt(gx * gx + gy * gy);
    float sin_a = max(0.03, grad / sqrt(1.0 + grad * grad));
    float speed = length(v);
    float cap = p.k_c * sin_a * speed;
    float cur_sed = sediment_in[i];
    float h = terrain_in[i];
    float s_acc = sed_acc_in[i];

    if (cap > cur_sed) {
        float delta = min(p.k_s * (cap - cur_sed), 0.25 * p.cell_x);
        h -= delta;
        cur_sed += delta;
        s_acc -= delta;
    } else {
        float delta = min(p.k_d * (cur_sed - cap), cur_sed);
        h += delta;
        cur_sed -= delta;
        s_acc += delta;
    }
    terrain_out[i] = h;
    sediment[i] = cur_sed;
    sed_acc_out[i] = s_acc;
    wetness[i] = wetness[i] + d2 * (0.25 + min(speed, 6.0));
}
"#;

/// Pass 3: semi-Lagrangian sediment advection + evaporation.
const EROSION_ADVECT_SLANG: &str = r#"
StructuredBuffer<float2> vel_in;
StructuredBuffer<float> sediment_in;
StructuredBuffer<float> water_in;
RWStructuredBuffer<float> sediment;
RWStructuredBuffer<float> water;

[shader("compute")]
[numthreads(16, 16, 1)]
void step_advect(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.width || id.y >= p.height) return;
    uint i = id.y * p.width + id.x;
    float2 v = vel_in[i];
    float sx = clamp(float(id.x) - v.x * p.dt / p.cell_x, 0.0, float(p.width - 1u));
    float sy = clamp(float(id.y) - v.y * p.dt / p.cell_y, 0.0, float(p.height - 1u));
    uint x0 = uint(floor(sx));
    uint y0 = uint(floor(sy));
    uint x1 = min(x0 + 1u, p.width - 1u);
    uint y1 = min(y0 + 1u, p.height - 1u);
    float fx = sx - float(x0);
    float fy = sy - float(y0);
    float s00 = sediment_in[y0 * p.width + x0];
    float s10 = sediment_in[y0 * p.width + x1];
    float s01 = sediment_in[y1 * p.width + x0];
    float s11 = sediment_in[y1 * p.width + x1];
    float top = lerp(s00, s10, fx);
    float bot = lerp(s01, s11, fx);
    sediment[i] = lerp(top, bot, fy);
    water[i] = water_in[i] * p.evap_keep;
}
"#;

/// Pass 4: thermal talus relaxation (pull/push gather formulation, race-free).
const EROSION_THERMAL_SLANG: &str = r#"
StructuredBuffer<float> terrain_in;
StructuredBuffer<float> sed_acc_in;
RWStructuredBuffer<float> terrain_out;
RWStructuredBuffer<float> sed_acc_out;

[shader("compute")]
[numthreads(16, 16, 1)]
void step_thermal(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.width || id.y >= p.height) return;
    uint i = id.y * p.width + id.x;
    float h = terrain_in[i];
    if (id.x == 0u || id.y == 0u || id.x + 1u >= p.width || id.y + 1u >= p.height) {
        terrain_out[i] = h;
        sed_acc_out[i] = sed_acc_in[i];
        return;
    }
    static const int2 OFF[8] = {
        int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
        int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1)
    };
    float ddiag = sqrt(p.cell_x * p.cell_x + p.cell_y * p.cell_y);
    float DIST[8] = { p.cell_x, p.cell_x, p.cell_y, p.cell_y, ddiag, ddiag, ddiag, ddiag };

    float max_out = 0.0;
    for (int k = 0; k < 8; k++) {
        uint ni = uint(int(id.y) + OFF[k].y) * p.width + uint(int(id.x) + OFF[k].x);
        float diff = h - terrain_in[ni];
        float thresh = p.tan_talus * DIST[k];
        if (diff > thresh) {
            max_out = max(max_out, diff - thresh);
        }
    }
    float outflow = 0.5 * p.thermal_rate * max_out;

    float inflow = 0.0;
    for (int k = 0; k < 8; k++) {
        int nx = int(id.x) + OFF[k].x;
        int ny = int(id.y) + OFF[k].y;
        if (nx <= 0 || ny <= 0 || nx + 1 >= int(p.width) || ny + 1 >= int(p.height)) continue;
        uint ni = uint(ny) * p.width + uint(nx);
        float nh = terrain_in[ni];
        float diff_to_me = nh - h;
        float thresh_me = p.tan_talus * DIST[k];
        if (diff_to_me <= thresh_me) continue;
        float ex_me = diff_to_me - thresh_me;
        float sum_n = 0.0;
        float max_n = 0.0;
        for (int j = 0; j < 8; j++) {
            uint nni = uint(ny + OFF[j].y) * p.width + uint(nx + OFF[j].x);
            float d2 = nh - terrain_in[nni];
            float t2 = p.tan_talus * DIST[j];
            if (d2 > t2) {
                float e2 = d2 - t2;
                sum_n += e2;
                max_n = max(max_n, e2);
            }
        }
        if (sum_n > 1e-6) {
            inflow += 0.5 * p.thermal_rate * max_n * (ex_me / sum_n);
        }
    }
    terrain_out[i] = h - outflow + inflow;
    sed_acc_out[i] = sed_acc_in[i] + inflow;
}
"#;

struct GpuLandHooks<'a> {
    gpu: &'a Device,
    compiler: Compiler,
}

impl<'a> GpuLandHooks<'a> {
    fn new(gpu: &'a Device) -> Self {
        Self {
            gpu,
            compiler: Compiler::new(),
        }
    }

    fn compile_kernel(&self, src: &ShaderSource) -> Result<rendom_gpu::Kernel, Error> {
        let shader = self.compiler.compile(src).map_err(|e| {
            Error::new(
                Failure::Engine,
                "model.function",
                format!("land shader compile failed: {e}"),
                "check the Slang syntax or run with --no-gpu",
            )
        })?;
        self.gpu.kernel(&shader).map_err(|e| {
            Error::new(
                Failure::Engine,
                "model.function",
                format!("land GPU kernel failed: {e}"),
                "check GPU driver status or run with --no-gpu",
            )
        })
    }
}

impl LandGpuHooks for GpuLandHooks<'_> {
    fn run_erosion(
        &mut self,
        width: usize,
        height: usize,
        cell_x: f32,
        cell_y: f32,
        params: &ErosionParams,
        terrain: &mut [f32],
        wetness: &mut [f32],
        sediment_acc: &mut [f32],
    ) -> Result<bool, Error> {
        let n = width * height;
        if n == 0 || width < 3 || height < 3 {
            return Ok(true);
        }

        let k_flux = self.compile_kernel(
            &ShaderSource::text(
                "land_erosion_flux.slang",
                format!("{EROSION_HEADER_SLANG}{EROSION_FLUX_SLANG}"),
            )
            .entry("step_flux"),
        )?;
        let k_erode = self.compile_kernel(
            &ShaderSource::text(
                "land_erosion_erode.slang",
                format!("{EROSION_HEADER_SLANG}{EROSION_ERODE_SLANG}"),
            )
            .entry("step_erode"),
        )?;
        let k_advect = self.compile_kernel(
            &ShaderSource::text(
                "land_erosion_advect.slang",
                format!("{EROSION_HEADER_SLANG}{EROSION_ADVECT_SLANG}"),
            )
            .entry("step_advect"),
        )?;
        let k_thermal = self.compile_kernel(
            &ShaderSource::text(
                "land_erosion_thermal.slang",
                format!("{EROSION_HEADER_SLANG}{EROSION_THERMAL_SLANG}"),
            )
            .entry("step_thermal"),
        )?;

        let dt: f32 = 0.025;
        let uniforms = erosion_uniform_words(
            width as u32,
            height as u32,
            cell_x.max(0.25),
            cell_y.max(0.25),
            dt,
            params.rain * dt * 20.0,
            (1.0 - params.evaporation.clamp(0.0, 0.9) * dt * 4.0).clamp(0.1, 1.0),
            params.capacity.max(0.0),
            params.dissolve.clamp(0.0, 1.0),
            params.deposit.clamp(0.0, 1.0),
            params.talus_degrees.clamp(5.0, 82.0).to_radians().tan(),
            params.thermal_rate.clamp(0.01, 0.5),
        );

        let gpu_err = |e: rendom_gpu::Error| {
            Error::new(
                Failure::Engine,
                "model.function",
                format!("land GPU erosion failed: {e}"),
                "retry or run with --no-gpu",
            )
        };

        let mut b_terrain_a = self.gpu.upload("land_terrain_a", terrain).map_err(gpu_err)?;
        let mut b_terrain_b = self.gpu.upload("land_terrain_b", terrain).map_err(gpu_err)?;
        let b_water_a = self.gpu.upload("land_water_a", &vec![0.0f32; n]).map_err(gpu_err)?;
        let b_water_b = self.gpu.upload("land_water_b", &vec![0.0f32; n]).map_err(gpu_err)?;
        let b_sed_a = self.gpu.upload("land_sed_a", &vec![0.0f32; n]).map_err(gpu_err)?;
        let b_sed_b = self.gpu.upload("land_sed_b", &vec![0.0f32; n]).map_err(gpu_err)?;
        let b_flux = self
            .gpu
            .upload("land_flux", &vec![[0.0f32; 4]; n])
            .map_err(gpu_err)?;
        let b_vel = self
            .gpu
            .upload("land_vel", &vec![[0.0f32; 2]; n])
            .map_err(gpu_err)?;
        let b_wet = self.gpu.upload("land_wetness", wetness).map_err(gpu_err)?;
        let mut b_sacc_a = self.gpu.upload("land_sacc_a", sediment_acc).map_err(gpu_err)?;
        let mut b_sacc_b = self.gpu.upload("land_sacc_b", sediment_acc).map_err(gpu_err)?;

        let mut runner = Runner::new(self.gpu);
        let threads = [width as u32, height as u32, 1];

        // Keep each Vulkan submission short (<= 16 iterations per batch) so we stay well below the 2 s TDR limit.
        let batch_size = 16u32;
        if params.iterations > 0 && params.rain > 0.0 {
            let mut rem = params.iterations;
            while rem > 0 {
                let steps = rem.min(batch_size);
                let mut g = Passes::new("land_hydraulic_erosion");
                let mut t_a = g.buffer(&b_terrain_a);
                let mut t_b = g.buffer(&b_terrain_b);
                let w_a = g.buffer(&b_water_a);
                let w_b = g.buffer(&b_water_b);
                let s_a = g.buffer(&b_sed_a);
                let s_b = g.buffer(&b_sed_b);
                let flux_id = g.buffer(&b_flux);
                let vel_id = g.buffer(&b_vel);
                let wet_id = g.buffer(&b_wet);
                let mut sa_a = g.buffer(&b_sacc_a);
                let mut sa_b = g.buffer(&b_sacc_b);

                for _ in 0..steps {
                    g.pass("flux", &k_flux)
                        .constants("p", &uniforms)
                        .read("terrain_in", t_a)
                        .update("water", w_a)
                        .update("flux", flux_id)
                        .threads(threads);

                    g.pass("erode", &k_erode)
                        .constants("p", &uniforms)
                        .read("flux_in", flux_id)
                        .read("water_in", w_a)
                        .read("terrain_in", t_a)
                        .read("sediment_in", s_a)
                        .read("sed_acc_in", sa_a)
                        .write("water", w_b)
                        .write("vel", vel_id)
                        .write("terrain_out", t_b)
                        .write("sediment", s_b)
                        .write("sed_acc_out", sa_b)
                        .update("wetness", wet_id)
                        .threads(threads);

                    g.pass("advect", &k_advect)
                        .constants("p", &uniforms)
                        .read("vel_in", vel_id)
                        .read("sediment_in", s_b)
                        .read("water_in", w_b)
                        .write("sediment", s_a)
                        .write("water", w_a)
                        .threads(threads);

                    std::mem::swap(&mut t_a, &mut t_b);
                    std::mem::swap(&mut sa_a, &mut sa_b);
                }
                runner.run(g).map_err(gpu_err)?;
                if steps % 2 == 1 {
                    std::mem::swap(&mut b_terrain_a, &mut b_terrain_b);
                    std::mem::swap(&mut b_sacc_a, &mut b_sacc_b);
                }
                rem -= steps;
            }
        }

        if params.thermal_iterations > 0 && params.thermal_rate > 0.0 {
            let mut rem = params.thermal_iterations;
            while rem > 0 {
                let steps = rem.min(batch_size);
                let mut g = Passes::new("land_thermal_erosion");
                let mut t_a = g.buffer(&b_terrain_a);
                let mut t_b = g.buffer(&b_terrain_b);
                let mut sa_a = g.buffer(&b_sacc_a);
                let mut sa_b = g.buffer(&b_sacc_b);
                for _ in 0..steps {
                    g.pass("thermal", &k_thermal)
                        .constants("p", &uniforms)
                        .read("terrain_in", t_a)
                        .read("sed_acc_in", sa_a)
                        .write("terrain_out", t_b)
                        .write("sed_acc_out", sa_b)
                        .threads(threads);
                    std::mem::swap(&mut t_a, &mut t_b);
                    std::mem::swap(&mut sa_a, &mut sa_b);
                }
                runner.run(g).map_err(gpu_err)?;
                if steps % 2 == 1 {
                    std::mem::swap(&mut b_terrain_a, &mut b_terrain_b);
                    std::mem::swap(&mut b_sacc_a, &mut b_sacc_b);
                }
                rem -= steps;
            }
        }

        // Read back final terrain, wetness, and sediment accumulation buffers.
        let mut g_rb = Passes::new("land_erosion_readback");
        let id_t = g_rb.buffer(&b_terrain_a);
        let id_w = g_rb.buffer(&b_wet);
        let id_s = g_rb.buffer(&b_sacc_a);
        let rb_t = g_rb.read_back(id_t);
        let rb_w = g_rb.read_back(id_w);
        let rb_s = g_rb.read_back(id_s);
        let done = runner.run(g_rb).map_err(gpu_err)?;
        let t_out: Vec<f32> = done.values(rb_t).map_err(gpu_err)?;
        let w_out: Vec<f32> = done.values(rb_w).map_err(gpu_err)?;
        let s_out: Vec<f32> = done.values(rb_s).map_err(gpu_err)?;
        terrain.copy_from_slice(&t_out[..n]);
        wetness.copy_from_slice(&w_out[..n]);
        sediment_acc.copy_from_slice(&s_out[..n]);
        Ok(true)
    }

    fn eval_slang_height(
        &mut self,
        file: &Path,
        function: &str,
        bounds: [f32; 4],
        width: usize,
        height: usize,
        current: &[f32],
    ) -> Result<Vec<f32>, Error> {
        if !function
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
            || function.is_empty()
        {
            return Err(Error::new(
                Failure::Refused,
                "model.function",
                format!("invalid Slang height function name \"{function}\""),
                "use a plain identifier like land_height",
            ));
        }
        let user_text = std::fs::read_to_string(file).map_err(|e| {
            Error::new(
                if e.kind() == std::io::ErrorKind::NotFound {
                    Failure::NotFound
                } else {
                    Failure::Engine
                },
                "model.function",
                format!("slang height file {}: {e}", file.display()),
                "check the slang layer file path",
            )
        })?;

        let wrapper = format!(
            r#"
{user_text}

struct LandSlangParams {{
    uint width;
    uint height;
    float min_x;
    float min_y;
    float max_x;
    float max_y;
    uint _pad0;
    uint _pad1;
}};
[[vk::push_constant]] ConstantBuffer<LandSlangParams> p;
StructuredBuffer<float> current_z;
RWStructuredBuffer<float> out_z;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    if (id.x >= p.width || id.y >= p.height) return;
    uint i = id.y * p.width + id.x;
    float u = float(id.x) / float(max(p.width - 1u, 1u));
    float v = float(id.y) / float(max(p.height - 1u, 1u));
    float2 place = float2(lerp(p.min_x, p.max_x, u), lerp(p.min_y, p.max_y, v));
    out_z[i] = {function}(place, current_z[i]);
}}
"#
        );

        let mut src = ShaderSource::text("land_slang_height.slang", wrapper);
        if let Some(parent) = file.parent()
            && !parent.as_os_str().is_empty()
        {
            src = src.include_dir(parent);
        }
        let kernel = self.compile_kernel(&src)?;
        let gpu_err = |e: rendom_gpu::Error| {
            Error::new(
                Failure::Engine,
                "model.function",
                format!("slang height GPU dispatch failed: {e}"),
                "check the Slang height function",
            )
        };
        let n = width * height;
        let b_in = self.gpu.upload("land_slang_in", current).map_err(gpu_err)?;
        let uniforms = slang_height_uniform_words(
            width as u32,
            height as u32,
            bounds[0],
            bounds[1],
            bounds[2],
            bounds[3],
        );
        let mut g = Passes::new("land_slang_height");
        let id_in = g.buffer(&b_in);
        let id_out = g.temp_buffer("land_slang_out", (n * 4) as u64);
        g.pass("eval", &kernel)
            .constants("p", &uniforms)
            .read("current_z", id_in)
            .write("out_z", id_out)
            .threads([width as u32, height as u32, 1]);
        let rb = g.read_back(id_out);
        let mut runner = Runner::new(self.gpu);
        let done = runner.run(g).map_err(gpu_err)?;
        let out: Vec<f32> = done.values(rb).map_err(gpu_err)?;
        Ok(out[..n].to_vec())
    }
}
