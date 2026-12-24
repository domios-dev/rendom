//! Question 5: a shader of about 1000 lines in both languages: cold, cached, after a one-line change, and with a mistake.
//! The engine part is the common scene; the film part is generated: look functions that all differ and are all used.
use crate::render::{Config, Kind};
use crate::shader::{DIR, Shaderc, Slang};
use crate::stat;
use crate::vk::{Priority, QueueKind, Vk};
use anyhow::Result;
use ash::vk;
use serde_json::{Value, json};
use std::fmt::Write;
use std::path::Path;
use std::time::Instant;

fn film(count: usize, seed: u32) -> String {
    let mut s = format!("// The film's own shader file.\n#define FILM_SEED {}.{:06}\n", 1, seed % 1_000_000);
    for i in 0..count {
        let f = |k: u32| 0.1 + 0.001 * (crate::shader_hash(i as u32 * 31 + k) % 900) as f32;
        let _ = write!(s, "vec3 look{i}(vec3 p, vec3 n, vec3 base) {{
  float a = vnoise(p * {:.3} + FILM_SEED);
  float b = vnoise(p.zxy * {:.3} + a);
  vec3 q = p + {:.3} * vec3(a, b, a * b);
  float ring = abs(fract(length(q.xz) * {:.3} + b) - 0.5);
  float seam = smoothstep({:.3} * 0.1, 0.12, ring);
  vec3 tint = mix(base, vec3({:.3}, {:.3}, {:.3}), a * seam);
  for (int k = 0; k < {}; k++) {{
    q = q * {:.3} + vec3(b, a, ring);
    tint += 0.02 * sin(q.yzx * {:.3} + tint);
  }}
  if (n.y > {:.3}) {{
    tint *= 0.8 + 0.4 * vnoise(q * 1.7);
  }} else {{
    tint = mix(tint, tint.zxy, b * 0.2);
  }}
  float grain = pow(clamp(dot(n, normalize(q + 0.01)), 0.0, 1.0), {:.3} * 9.0);
  return max(tint + grain * 0.05, vec3(0.0, 0.0, 0.0));
}}

", f(0) * 4.0, f(1) * 3.0, f(2), f(3) * 5.0, f(4), f(5), f(6), f(7), 2 + i % 4, 1.0 + f(8), f(9) * 6.0, f(10) - 0.4, f(11));
    }
    s += "vec3 filmLook(uint id, vec3 p, vec3 n, vec3 base) {\n  switch (id % ";
    let _ = writeln!(s, "{count}u) {{");
    for i in 0..count { let _ = writeln!(s, "    case {i}u: return look{i}(p, n, base);"); }
    s + "  }\n  return base;\n}\n"
}

fn read(p: impl AsRef<Path>) -> String { std::fs::read_to_string(p).unwrap() }

pub fn run(repeats: usize, lines: usize, validate: bool) -> Result<Value> {
    let dir = std::env::current_dir()?.join("out/compile");
    std::fs::create_dir_all(&dir)?;
    let dirs = dir.to_str().unwrap().to_string();
    for f in ["params.inc", "dialect_slang.inc", "dialect_glsl.inc", "scene.inc"] { std::fs::copy(format!("{DIR}/{f}"), dir.join(f))?; }
    // the film hooks into surface()
    let hook = |s: String| s.replace("#define ROCK_ID", "#include \"film.inc\"\n#define ROCK_ID").replace("    n = qrot(b.q, m);", "    n = qrot(b.q, m);\n    albedo = filmLook(id, l, n, vec3(0.5, 0.45, 0.4)); if (b.pos.w >= 0.0) return;");
    std::fs::write(dir.join("trace.inc"), hook(read(format!("{DIR}/trace.inc"))))?;
    std::fs::copy(format!("{DIR}/trace.slang"), dir.join("trace.slang"))?;
    std::fs::copy(format!("{DIR}/trace.comp"), dir.join("trace.comp"))?;
    let fixed: usize = ["params.inc", "dialect_slang.inc", "scene.inc", "trace.inc", "trace.slang"].iter().map(|f| read(dir.join(f)).lines().count()).sum();
    let count = (lines - fixed) / 24 + 1;
    let total = fixed + film(count, 0).lines().count();
    let fresh = |seed: u32| std::fs::write(dir.join("film.inc"), film(count, seed)).unwrap();
    let mut seed = (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_micros() % 900_000) as u32;

    let a = Instant::now(); let slang = Slang::open()?; let slang_open = a.elapsed().as_secs_f64() * 1e3;
    let a = Instant::now(); let shaderc = Shaderc::open()?; let shaderc_open = a.elapsed().as_secs_f64() * 1e3;
    let vk = Vk::new(validate, QueueKind::Graphics, Priority::Default, false)?;
    use vk::DescriptorType as D;
    let (_, pl) = vk.layout(&[D::ACCELERATION_STRUCTURE_KHR, D::STORAGE_BUFFER, D::STORAGE_BUFFER])?;
    let d = crate::render::defines(&Config { kind: Kind::Inst, ..Config::new(1) });

    // the driver without its optimizer: what a preview reload could cost
    let draft = |spv: &[u32]| -> Result<f64> {
        let a = Instant::now();
        let m = vk.module(spv)?;
        let ci = vk::ComputePipelineCreateInfo::default().layout(pl).flags(vk::PipelineCreateFlags::DISABLE_OPTIMIZATION).stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main"));
        let p = unsafe { vk.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None) }.map_err(|e| e.1)?[0];
        let ms = a.elapsed().as_secs_f64() * 1e3;
        unsafe { vk.dev.destroy_pipeline(p, None); vk.dev.destroy_shader_module(m, None); }
        Ok(ms)
    };
    let pipe = |spv: &[u32], cache: vk::PipelineCache| -> Result<f64> {
        let a = Instant::now();
        let m = vk.module(spv)?;
        let p = vk.compute(m, pl, cache)?;
        let ms = a.elapsed().as_secs_f64() * 1e3;
        unsafe { vk.dev.destroy_pipeline(p, None); vk.dev.destroy_shader_module(m, None); }
        Ok(ms)
    };
    let mut langs = vec![];
    for (name, opt) in [("slang", 1), ("glsl", 0), ("glsl", 1)] {
        let build = |opt| if name == "slang" { slang.build(&dirs, "trace", &d, opt, None) } else { shaderc.build(&dirs, "trace.comp", &d, opt) };
        let (mut front, mut cold, mut rough, mut warm, mut disk, mut size) = (vec![], vec![], vec![], vec![], vec![], 0);
        for _ in 0..repeats {
            // a new constant in the film's file: neither the front end nor the driver has seen this source
            seed += 1; fresh(seed);
            let a = Instant::now();
            let spv = build(opt)?;
            front.push(a.elapsed().as_secs_f64() * 1e3);
            size = spv.len() * 4;
            let cache = unsafe { vk.dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)? };
            cold.push(pipe(&spv, cache)?);
            seed += 1; fresh(seed);
            rough.push(draft(&build(opt)?)?);
            // the driver's own cache, as a second start of the program would find it
            warm.push(pipe(&spv, vk::PipelineCache::null())?);
            // our cache file
            let data = unsafe { vk.dev.get_pipeline_cache_data(cache)? };
            std::fs::write(dir.join("pipeline.cache"), &data)?;
            let a = Instant::now();
            let data = std::fs::read(dir.join("pipeline.cache"))?;
            let again = unsafe { vk.dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&data), None)? };
            pipe(&spv, again)?;
            disk.push(a.elapsed().as_secs_f64() * 1e3);
            unsafe { vk.dev.destroy_pipeline_cache(cache, None); vk.dev.destroy_pipeline_cache(again, None); }
        }
        let whole: Vec<f64> = front.iter().zip(&cold).map(|(a, b)| a + b).collect();
        let v = json!({ "language": name, "optimize": opt, "source_to_spirv_ms": stat(&front), "driver_cold_ms": stat(&cold), "one_line_change_to_pipeline_ms": stat(&whole), "driver_cold_no_optimizer_ms": stat(&rough), "driver_cache_ms": stat(&warm), "own_cache_file_ms": stat(&disk), "spirv_bytes": size });
        eprintln!("{name} -O{opt}: front {} driver cold {} (no optimizer {}) driver cached {} file {} spirv {size}", v["source_to_spirv_ms"]["median"], v["driver_cold_ms"]["median"], v["driver_cold_no_optimizer_ms"]["median"], v["driver_cache_ms"]["median"], v["own_cache_file_ms"]["median"]);
        langs.push(v);
    }

    // mistakes in the film's own file
    let mut mistakes = vec![];
    for (what, from, to) in [("unknown name", "  float seam = ", "  float seam = wobble * "), ("wrong type", "  float ring = ", "  float ring = p + "), ("missing semicolon", "ring);\n  vec3 tint", "ring)\n  vec3 tint")] {
        let good = film(count, 7);
        let at = good.match_indices(from).nth(3).unwrap().0;
        let bad = format!("{}{}{}", &good[..at], to, &good[at + from.len()..]);
        let line = good[..at].matches('\n').count() + 1;
        std::fs::write(dir.join("film.inc"), bad)?;
        let e = |r: Result<Vec<u32>>| r.err().map(|e| e.to_string().replace("\r\n", "\n"));
        let (s, g) = (e(slang.build(&dirs, "trace", &d, 1, None)), e(shaderc.build(&dirs, "trace.comp", &d, 1)));
        eprintln!("--- {what}, really at film.inc:{line}\n[slang]\n{}\n[glsl]\n{}", s.clone().unwrap_or_default(), g.clone().unwrap_or_default());
        mistakes.push(json!({ "mistake": what, "really_at": format!("film.inc:{line}"), "slang": s, "glsl": g }));
    }
    fresh(1);
    Ok(json!({ "question": 5, "lines": total, "film_lines": film(count, 0).lines().count(), "open_slang_ms": slang_open, "open_shaderc_ms": shaderc_open, "languages": langs, "mistakes": mistakes }))
}
