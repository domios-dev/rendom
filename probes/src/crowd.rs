//! Question 9: very many pieces, pieces that have landed, and millions of dust points in the same frame.
use crate::render::*;
use crate::shader::{DIR, Slang};
use crate::vk::{Accel, Buf, Item, Priority, QueueKind, Vk};
use anyhow::Result;
use ash::vk;
use std::collections::HashMap;
use std::time::Instant;
use vk::AccelerationStructureTypeKHR as Ty;
use vk::BuildAccelerationStructureFlagsKHR as Fl;

/// Where the pieces that have landed are: with the rest, in a second top level structure, or as one mesh in the first.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Landed { Rebuilt, Second, Mesh }
#[derive(Clone, Copy, PartialEq, Debug, clap::ValueEnum)]
pub enum Dust { None, Splat, Accel }
#[derive(Clone, Copy, Debug)]
pub struct Crowd { pub boxes: u32, pub still: u32, pub landed: Landed, pub dust: Dust, pub points: u32, pub validate: bool }

type Pipe = (vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet);
pub struct Stage {
    pub vk: Vk, pub cfg: Crowd, pub accum: Buf,
    move_: Pipe, trace: Pipe, light: Option<Pipe>, splat: Option<Pipe>, resolve: Option<Pipe>, shells: Option<Pipe>,
    geom: Buf, fixed: Buf, dust_boxes: Buf, dust_as: Option<Accel>, tlas: Accel,
    queries: vk::QueryPool, unit: u64,
    pub memory: HashMap<&'static str, u64>,
    pub still_build_ms: f64,
}
const W: u32 = 1080;
const H: u32 = 1920;
/// Slots in front of the moving pieces: the dust, the mesh of landed pieces.
const HEAD: u64 = 128;

fn vec_instance(id: u32, blas: u64, mask: u32) -> [u32; 16] { let mut i = instance(id, blas); i[12] = id | mask << 24; i }

impl Stage {
    pub fn new(cfg: Crowd) -> Result<Stage> {
        let vk = Vk::new(cfg.validate, QueueKind::Graphics, Priority::Default, false)?;
        let slang = Slang::open()?;
        let mut memory = HashMap::new();
        let n = cfg.boxes as u64;
        let first = if cfg.landed == Landed::Rebuilt { 0 } else { cfg.still };
        let moving = cfg.boxes - first;
        let boxes = vk.buffer(48 * n, false)?;
        let geom = vk.buffer(HEAD + 64 * moving as u64, false)?;
        let accum = vk.buffer(16 * (W * H) as u64, false)?;
        let on = cfg.dust != Dust::None;
        let pts = if on { cfg.points as u64 } else { 1 };
        let light = vk.buffer(4 * pts, false)?;
        let depth = vk.buffer(if on { 4 * (W * H) as u64 } else { 4 }, false)?;
        let fixed = vk.buffer(if on { 12 * (W * H) as u64 } else { 4 }, false)?;
        let dust_boxes = vk.buffer(if cfg.dust == Dust::Accel { 24 * pts } else { 4 }, false)?;
        memory.insert("piece_data", 48 * n + 64 * moving as u64);
        memory.insert("dust_data", light.size + depth.size + fixed.size + dust_boxes.size);

        // the unit box
        let cube: Vec<f32> = (0..8).flat_map(|v| [0, 1, 2].map(|b| if v >> b & 1 == 1 { 1f32 } else { -1.0 })).collect();
        let (verts, index) = (vk.host_buffer(&cube)?, vk.host_buffer(&CUBE)?);
        let g = [triangles(verts.addr, 8, index.addr)];
        let unit = vk.accel(Ty::BOTTOM_LEVEL, &g, 12, Fl::PREFER_FAST_TRACE)?;
        vk.once(|c| { vk.build(c, &unit, Ty::BOTTOM_LEVEL, &g, 12, Fl::PREFER_FAST_TRACE, false); Ok(()) })?;

        use vk::DescriptorType as D;
        let (mds, mpl) = vk.layout(&[D::STORAGE_BUFFER, D::STORAGE_BUFFER])?;
        let mover = |kind: &str, out: &Buf, off: u64| -> Result<Pipe> {
            let m = vk.module(&slang.build(DIR, "move", &[kind], 1, None)?)?;
            Ok((vk.compute(m, mpl, vk::PipelineCache::null())?, mpl, vk.set(mds, &[Item::Buf(&boxes, 0), Item::Buf(out, off)])?))
        };
        let st = vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::RAYGEN_KHR | vk::ShaderStageFlags::CLOSEST_HIT_KHR | vk::ShaderStageFlags::MISS_KHR;
        let q = unsafe { vk.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(4096), None)? };

        // pieces that lie still: moved once (to a time when all have landed), built once, for fast tracing
        let mut still_build_ms = 0.0;
        let mut second = None;
        let mut mesh_addr = 0;
        if cfg.landed != Landed::Rebuilt {
            let k = cfg.still;
            let as_mesh = cfg.landed == Landed::Mesh;
            let out = vk.buffer(if as_mesh { 96 } else { 64 } * k as u64, false)?;
            let mv = mover(if as_mesh { "BOX_MESH" } else { "BOX_INST" }, &out, 0)?;
            let p = Params { w: W, h: H, x0: 0, y0: 0, x1: W, y1: H, boxes: k, sample: 0, seed: 1, time: 100.0, blas: [unit.addr as u32, (unit.addr >> 32) as u32] };
            let (g, count, ty, idx);
            if as_mesh {
                let all: Vec<u32> = (0..k).flat_map(|i| CUBE.map(|v| v + 8 * i)).collect();
                idx = Some(vk.host_buffer(&all)?);
                (g, count, ty) = (triangles(out.addr, 8 * k, idx.as_ref().unwrap().addr), 12 * k, Ty::BOTTOM_LEVEL);
            } else { idx = None; (g, count, ty) = (instances(out.addr), k, Ty::TOP_LEVEL); }
            let a = vk.accel(ty, &[g], count, Fl::PREFER_FAST_TRACE)?;
            vk.once(|c| {
                let d = &vk.dev;
                unsafe {
                    d.cmd_reset_query_pool(c, q, 0, 2);
                    d.cmd_bind_pipeline(c, vk::PipelineBindPoint::COMPUTE, mv.0);
                    d.cmd_bind_descriptor_sets(c, vk::PipelineBindPoint::COMPUTE, mv.1, 0, &[mv.2], &[]);
                    d.cmd_push_constants(c, mv.1, st, 0, bytemuck::bytes_of(&p));
                    d.cmd_dispatch(c, k.div_ceil(64), 1, 1);
                    vk.barrier(c);
                    d.cmd_write_timestamp(c, vk::PipelineStageFlags::ALL_COMMANDS, q, 0);
                    vk.build(c, &a, ty, &[g], count, Fl::PREFER_FAST_TRACE, false);
                    vk.barrier(c);
                    d.cmd_write_timestamp(c, vk::PipelineStageFlags::ALL_COMMANDS, q, 1);
                }
                Ok(())
            })?;
            let mut v = [0u64; 2];
            unsafe { vk.dev.get_query_pool_results(q, 0, &mut v, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)? };
            still_build_ms = (v[1] - v[0]) as f64 * 1e-6;
            memory.insert("still_structure", a.size);
            memory.insert("still_scratch_and_input_only_while_building", a.scratch_size + out.size + idx.as_ref().map_or(0, |i| i.size));
            vk.free(&a.scratch); vk.free(&out);
            if let Some(i) = idx { vk.free(&i); }
            if as_mesh { mesh_addr = a.addr; } else { second = Some(a); }
        }

        let dust_as = if cfg.dust == Dust::Accel {
            let a = vk.accel(Ty::BOTTOM_LEVEL, &[aabbs(dust_boxes.addr)], cfg.points, Fl::PREFER_FAST_BUILD)?;
            memory.insert("dust_structure", a.size); memory.insert("dust_scratch", a.scratch_size);
            Some(a)
        } else { None };
        let head = [vec_instance(0xFF_FFFD, dust_as.as_ref().map_or(0, |a| a.addr), 2), vec_instance(0xFF_FFFE, mesh_addr, 1)];
        vk.once(|c| { unsafe { vk.dev.cmd_update_buffer(c, geom.buf, 0, bytemuck::cast_slice(&head)) }; Ok(()) })?;
        let skip = Self::skip(&cfg);
        let tlas = vk.accel(Ty::TOP_LEVEL, &[instances(geom.addr + skip)], moving + ((HEAD - skip) / 64) as u32, Fl::PREFER_FAST_BUILD)?;
        memory.insert("moving_structure", tlas.size); memory.insert("moving_scratch", tlas.scratch_size);

        let (ds, pl) = vk.layout(&[D::ACCELERATION_STRUCTURE_KHR, D::STORAGE_BUFFER, D::STORAGE_BUFFER, D::STORAGE_BUFFER, D::STORAGE_BUFFER, D::STORAGE_BUFFER, D::STORAGE_BUFFER, D::ACCELERATION_STRUCTURE_KHR])?;
        let set = vk.set(ds, &[Item::Accel(&tlas), Item::Buf(&boxes, 0), Item::Buf(&accum, 0), Item::Buf(&light, 0), Item::Buf(&depth, 0), Item::Buf(&fixed, 0), Item::Buf(&dust_boxes, 0), Item::Accel(second.as_ref().unwrap_or(&tlas))])?;
        let mut defs = vec!["BOX_INST", "CROWD"];
        if cfg.landed == Landed::Second { defs.push("LANDED_TWO") }
        if cfg.dust == Dust::Accel { defs.push("DUST_AS") }
        if cfg.dust == Dust::Splat { defs.push("DEPTH") }
        let pipe = |extra: &str| -> Result<Pipe> {
            let mut d = defs.clone();
            if !extra.is_empty() { d.push(extra) }
            Ok((vk.compute(vk.module(&slang.build(DIR, "trace", &d, 1, None)?)?, pl, vk::PipelineCache::null())?, pl, set))
        };
        let splats = cfg.dust == Dust::Splat;
        Ok(Stage {
            move_: mover("BOX_INST", &geom, HEAD)?, trace: pipe("")?,
            light: on.then(|| pipe("DUST_PASS=1")).transpose()?, splat: splats.then(|| pipe("DUST_PASS=2")).transpose()?,
            resolve: splats.then(|| pipe("DUST_PASS=3")).transpose()?, shells: dust_as.is_some().then(|| pipe("DUST_PASS=4")).transpose()?,
            geom, fixed, dust_boxes, dust_as, tlas, queries: q, unit: unit.addr, memory, still_build_ms, accum, vk, cfg,
        })
    }
    /// Bytes of the head that are not part of the structure: only what is there is built.
    fn skip(cfg: &Crowd) -> u64 { if cfg.dust == Dust::Accel { 0 } else if cfg.landed == Landed::Mesh { 64 } else { HEAD } }

    /// `chunk` time samples per submission.
    pub fn frame(&self, t: f32, n: u32, seed: u32, chunk: u32) -> Result<Times> {
        let (vk, d, cfg) = (&self.vk, &self.vk.dev, &self.cfg);
        let first = if cfg.landed == Landed::Rebuilt { 0 } else { cfg.still };
        let st = vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::RAYGEN_KHR | vk::ShaderStageFlags::CLOSEST_HIT_KHR | vk::ShaderStageFlags::MISS_KHR;
        let (c, f) = (vk.cmd()?, vk.fence()?);
        let mut out = Times::default();
        let start = Instant::now();
        let mut s0 = 0;
        while s0 < n {
            let s1 = (s0 + chunk).min(n);
            let mut labels = vec![""];
            let r = Instant::now();
            unsafe { d.reset_query_pool(self.queries, 0, 4096) };
            vk.begin(c)?;
            {
                let mut mark = |l| { vk.barrier(c); unsafe { d.cmd_write_timestamp(c, vk::PipelineStageFlags::ALL_COMMANDS, self.queries, labels.len() as u32 - 1) }; labels.push(l); };
                mark("");
                let run = |p: &Pipe, x: Params, a: u32, b: u32| unsafe {
                    d.cmd_bind_pipeline(c, vk::PipelineBindPoint::COMPUTE, p.0);
                    d.cmd_bind_descriptor_sets(c, vk::PipelineBindPoint::COMPUTE, p.1, 0, &[p.2], &[]);
                    d.cmd_push_constants(c, p.1, st, 0, bytemuck::bytes_of(&x));
                    d.cmd_dispatch(c, a, b, 1);
                };
                if s0 == 0 { unsafe { d.cmd_fill_buffer(c, self.accum.buf, 0, vk::WHOLE_SIZE, 0); d.cmd_fill_buffer(c, self.fixed.buf, 0, vk::WHOLE_SIZE, 0); } mark("clear"); }
                for s in s0..s1 {
                    let p = Params { w: W, h: H, x0: 0, y0: 0, x1: W, y1: H, boxes: cfg.boxes, sample: s, seed, time: t + SHUTTER * s as f32 / n as f32, blas: [0; 2] };
                    let u = [self.unit as u32, (self.unit >> 32) as u32];
                    run(&self.move_, Params { x0: first, blas: u, ..p }, (cfg.boxes - first).div_ceil(64), 1);
                    mark("move");
                    let points = Params { boxes: cfg.points, ..p };
                    if let (Some(sh), Some(a)) = (&self.shells, &self.dust_as) {
                        run(sh, points, cfg.points.div_ceil(64), 1);
                        mark("dust move");
                        vk.build(c, a, Ty::BOTTOM_LEVEL, &[aabbs(self.dust_boxes.addr)], cfg.points, Fl::PREFER_FAST_BUILD, false);
                        mark("dust build");
                    }
                    let skip = Self::skip(cfg);
                    vk.build(c, &self.tlas, Ty::TOP_LEVEL, &[instances(self.geom.addr + skip)], cfg.boxes - first + ((HEAD - skip) / 64) as u32, Fl::PREFER_FAST_BUILD, false);
                    mark("build");
                    if let (0, Some(l)) = (s, &self.light) { run(l, points, cfg.points.div_ceil(64), 1); mark("dust light"); }
                    run(&self.trace, p, W.div_ceil(8), H.div_ceil(8));
                    mark("trace");
                    if let Some(sp) = &self.splat { run(sp, points, cfg.points.div_ceil(64), 1); mark("dust splat"); }
                    if let (true, Some(r)) = (s + 1 == n, &self.resolve) { run(r, p, (W * H).div_ceil(64), 1); mark("dust add"); }
                }
            }
            unsafe { d.end_command_buffer(c)?; }
            out.record += r.elapsed().as_secs_f64() * 1e3;
            vk.submit(c, f)?; vk.wait(f)?;
            let mut v = vec![0u64; labels.len() - 1];
            unsafe { d.get_query_pool_results(self.queries, 0, &mut v, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)? };
            for i in 1..v.len() { out.passes.entry(labels[i + 1]).or_default().push((v[i] - v[i - 1]) as f64 * 1e-6); }
            out.gpu += (v[v.len() - 1] - v[0]) as f64 * 1e-6;
            s0 = s1;
        }
        out.wall = start.elapsed().as_secs_f64() * 1e3;
        unsafe { d.destroy_fence(f, None); d.free_command_buffers(vk.pool, &[c]); }
        Ok(out)
    }
    pub fn picture(&self) -> Result<Vec<u8>> { self.vk.read(&self.accum) }
}
