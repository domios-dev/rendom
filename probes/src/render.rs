//! One frame of the common scene on raw Vulkan, with every choice of the questions as a switch.
use crate::shader::{DIR, Shaderc, Slang};
use crate::vk::{Accel, Buf, Item, Priority, QueueKind, Vk};
use anyhow::{Result, bail};
use ash::vk;
use std::collections::HashMap;
use std::time::Instant;
use vk::AccelerationStructureTypeKHR as Ty;
use vk::BuildAccelerationStructureFlagsKHR as Fl;

#[derive(Clone, Copy, PartialEq, Debug, clap::ValueEnum)]
pub enum Kind { Inst, Mesh, Aabb }
#[derive(Clone, Copy, PartialEq, Debug, clap::ValueEnum)]
pub enum Mode { FastBuild, FastTrace, Refit }
#[derive(Clone, Copy, PartialEq, Debug, clap::ValueEnum)]
pub enum Api { Query, Pipeline, Reorder }
#[derive(Clone, Copy, PartialEq, Debug, clap::ValueEnum)]
pub enum Field { Shader, Accel }

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub boxes: u32, pub kind: Kind, pub mode: Mode, pub api: Api, pub field: Field, pub glsl: bool,
    pub w: u32, pub h: u32, pub validate: bool, pub queue: QueueKind, pub prio: Priority,
}
impl Config {
    pub fn new(boxes: u32) -> Self {
        Config { boxes, kind: Kind::Inst, mode: Mode::FastBuild, api: Api::Query, field: Field::Shader, glsl: false, w: 1080, h: 1920, validate: false, queue: QueueKind::Graphics, prio: Priority::Default }
    }
    pub fn name(&self) -> String { format!("{:?}/{:?}/{:?}/{:?}", self.kind, self.mode, self.api, self.field).to_lowercase() }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Params { pub w: u32, pub h: u32, pub x0: u32, pub y0: u32, pub x1: u32, pub y1: u32, pub boxes: u32, pub sample: u32, pub seed: u32, pub time: f32, pub blas: [u32; 2] }

pub const SHUTTER: f32 = 1.0 / 48.0;
pub const FILM_TIME: f32 = 2.0;
/// Vertices v of the unit box: bit 0 x, bit 1 y, bit 2 z.
pub const CUBE: [u32; 36] = [0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5];

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Unit { Clear, Build(u32), Trace(u32, u32, u32) }  // sample, rows y0..y1

#[derive(Clone, Copy, PartialEq)]
pub enum Marks { None, Ends, Passes }

#[derive(Default, Clone, Debug)]
pub struct Times { pub passes: HashMap<&'static str, Vec<f64>>, pub gpu: f64, pub wall: f64, pub record: f64 }
impl Times {
    pub fn sum(&self, k: &str) -> f64 { self.passes.get(k).map_or(0.0, |v| v.iter().sum()) }
    pub fn all(&self) -> f64 { self.passes.values().flatten().sum() }
}

pub struct Renderer {
    pub vk: Vk, pub cfg: Config,
    boxes: Buf, geom: Buf, index: Buf, top: Buf, pub accum: Buf, rock: Buf,
    piece: Accel, rock_as: Option<Accel>, tlas: Accel,
    move_: (vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet),
    trace: (vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet),
    sbt: Option<(Buf, u64)>,
    queries: vk::QueryPool,
    pub memory: HashMap<&'static str, u64>,
}
const QUERIES: u32 = 4096;

pub fn geo<'a>(ty: vk::GeometryTypeKHR, data: vk::AccelerationStructureGeometryDataKHR<'a>, opaque: bool) -> vk::AccelerationStructureGeometryKHR<'a> {
    vk::AccelerationStructureGeometryKHR::default().geometry_type(ty).geometry(data).flags(if opaque { vk::GeometryFlagsKHR::OPAQUE } else { vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION })
}
pub fn addr(a: u64) -> vk::DeviceOrHostAddressConstKHR { vk::DeviceOrHostAddressConstKHR { device_address: a } }
pub fn triangles(v: u64, verts: u32, i: u64) -> vk::AccelerationStructureGeometryKHR<'static> {
    geo(vk::GeometryTypeKHR::TRIANGLES, vk::AccelerationStructureGeometryDataKHR { triangles: vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(vk::Format::R32G32B32_SFLOAT).vertex_data(addr(v)).vertex_stride(12).max_vertex(verts - 1).index_type(vk::IndexType::UINT32).index_data(addr(i)) }, true)
}
pub fn aabbs(a: u64) -> vk::AccelerationStructureGeometryKHR<'static> {
    geo(vk::GeometryTypeKHR::AABBS, vk::AccelerationStructureGeometryDataKHR { aabbs: vk::AccelerationStructureGeometryAabbsDataKHR::default().data(addr(a)).stride(24) }, false)
}
pub fn instances(a: u64) -> vk::AccelerationStructureGeometryKHR<'static> {
    geo(vk::GeometryTypeKHR::INSTANCES, vk::AccelerationStructureGeometryDataKHR { instances: vk::AccelerationStructureGeometryInstancesDataKHR::default().data(addr(a)) }, true)
}
pub fn instance(id: u32, blas: u64) -> [u32; 16] {
    let o = 1f32.to_bits();
    [o, 0, 0, 0, 0, o, 0, 0, 0, 0, o, 0, id | 0xFF00_0000, 0, blas as u32, (blas >> 32) as u32]
}

pub fn defines(cfg: &Config) -> Vec<&'static str> {
    let mut d = vec![match cfg.kind { Kind::Inst => "BOX_INST", Kind::Mesh => "BOX_MESH", Kind::Aabb => "BOX_AABB" }];
    if cfg.field == Field::Accel { d.push("FIELD_AS") }
    if cfg.api != Api::Query { d.push("PIPELINE") }
    if cfg.api == Api::Reorder { d.push("REORDER") }
    d
}

impl Renderer {
    pub fn new(cfg: Config) -> Result<Self> {
        let slang = Slang::open()?;
        let d = defines(&cfg);
        let mv = slang.build(DIR, "move", &d[..1], 1, None)?;
        let tr = if cfg.glsl { Shaderc::open()?.build(DIR, "trace.comp", &d, 1)? } else { slang.build(DIR, "trace", &d, 1, None)? };
        Self::with(cfg, &mv, &tr)
    }
    pub fn with(cfg: Config, mv: &[u32], tr: &[u32]) -> Result<Self> {
        if cfg.api != Api::Query && (cfg.field == Field::Accel || cfg.kind == Kind::Aabb) { bail!("the pipeline probe has no intersection shaders: use --kind inst|mesh and --field shader") }
        let vk = Vk::new(cfg.validate, cfg.queue, cfg.prio, cfg.api == Api::Reorder)?;
        let n = cfg.boxes;
        let mut memory = HashMap::new();
        let boxes = vk.buffer(48 * n as u64, false)?;
        let stride = match cfg.kind { Kind::Inst => 64, Kind::Mesh => 96, Kind::Aabb => 24 };
        let geom = vk.buffer(stride * n as u64 + 64, false)?;
        let accum = vk.buffer(16 * cfg.w as u64 * cfg.h as u64, false)?;
        memory.insert("geometry", stride * n as u64);

        let rock = vk.host_buffer(&[-15f32, -8.0, -12.5, 15.0, 5.2, 12.5])?;
        let ft = Fl::PREFER_FAST_TRACE;
        let rock_as = if cfg.field == Field::Accel {
            let g = [aabbs(rock.addr)];
            let a = vk.accel(Ty::BOTTOM_LEVEL, &g, 1, ft)?;
            vk.once(|c| { vk.build(c, &a, Ty::BOTTOM_LEVEL, &g, 1, ft, false); Ok(()) })?;
            Some(a)
        } else { None };

        // the piece: one unit box (built once), or all boxes (built for every time sample)
        let index = match cfg.kind {
            Kind::Inst => vk.host_buffer(&CUBE)?,
            Kind::Mesh => {
                let all: Vec<u32> = (0..n).flat_map(|i| CUBE.map(|v| v + 8 * i)).collect();
                memory.insert("indices", 4 * all.len() as u64);
                let h = vk.host_buffer(&all)?;
                let d = vk.buffer(h.size, false)?;
                vk.once(|c| { unsafe { vk.dev.cmd_copy_buffer(c, h.buf, d.buf, &[vk::BufferCopy::default().size(h.size)]) }; Ok(()) })?;
                vk.free(&h);
                d
            }
            Kind::Aabb => vk.buffer(256, false)?,
        };
        let flags = Self::flags(cfg.mode);
        let piece = if cfg.kind == Kind::Inst {
            let cube: Vec<f32> = (0..8).flat_map(|v| [0, 1, 2].map(|b| if v >> b & 1 == 1 { 1f32 } else { -1.0 })).collect();
            let verts = vk.host_buffer(&cube)?;
            let g = [triangles(verts.addr, 8, index.addr)];
            let a = vk.accel(Ty::BOTTOM_LEVEL, &g, 12, ft)?;
            vk.once(|c| { vk.build(c, &a, Ty::BOTTOM_LEVEL, &g, 12, ft, false); Ok(()) })?;
            vk.free(&verts);
            a
        } else {
            let (g, count) = Self::piece_geo(cfg.kind, geom.addr, index.addr, n);
            vk.accel(Ty::BOTTOM_LEVEL, &[g], count, flags)?
        };
        memory.insert("blas", piece.size); memory.insert("blas_scratch", piece.scratch_size);

        // top level: slot 0 the rock (if it is there), then the pieces
        let rock_inst = instance(0xFF_FFFF, rock_as.as_ref().map_or(0, |a| a.addr));
        let top = vk.host_buffer(&[rock_inst, instance(0, piece.addr)])?;
        if cfg.kind == Kind::Inst {
            vk.once(|c| { unsafe { vk.dev.cmd_update_buffer(c, geom.buf, 0, bytemuck::cast_slice(&rock_inst)) }; Ok(()) })?;
        }
        let (g, count) = Self::top_geo(&cfg, &geom, &top);
        let tlas = vk.accel(Ty::TOP_LEVEL, &[g], count, flags)?;
        memory.insert("tlas", tlas.size); memory.insert("tlas_scratch", tlas.scratch_size);

        use vk::DescriptorType as D;
        let (ds, pl) = vk.layout(&[D::STORAGE_BUFFER, D::STORAGE_BUFFER])?;
        let m = vk.module(mv)?;
        let move_ = (vk.compute(m, pl, vk::PipelineCache::null())?, pl, vk.set(ds, &[Item::Buf(&boxes, 0), Item::Buf(&geom, if cfg.kind == Kind::Inst { 64 } else { 0 })])?);
        let (ds, pl) = vk.layout(&[D::ACCELERATION_STRUCTURE_KHR, D::STORAGE_BUFFER, D::STORAGE_BUFFER])?;
        let m = vk.module(tr)?;
        let set = vk.set(ds, &[Item::Accel(&tlas), Item::Buf(&boxes, 0), Item::Buf(&accum, 0)])?;
        let (pipe, sbt) = if cfg.api == Api::Query { (vk.compute(m, pl, vk::PipelineCache::null())?, None) } else { let (p, s, stride) = Self::pipeline(&vk, m, pl)?; (p, Some((s, stride))) };
        let queries = unsafe { vk.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(QUERIES), None)? };
        Ok(Renderer { boxes, geom, index, top, accum, rock, piece, rock_as, tlas, move_, trace: (pipe, pl, set), sbt, queries, memory, vk, cfg })
    }

    fn pipeline(vk: &Vk, m: vk::ShaderModule, pl: vk::PipelineLayout) -> Result<(vk::Pipeline, Buf, u64)> {
        use vk::{RayTracingShaderGroupTypeKHR as G, ShaderStageFlags as S};
        let st = [(S::RAYGEN_KHR, c"main"), (S::MISS_KHR, c"missMain"), (S::CLOSEST_HIT_KHR, c"hitMain")].map(|(s, n)| vk::PipelineShaderStageCreateInfo::default().stage(s).module(m).name(n));
        let no = vk::RayTracingShaderGroupCreateInfoKHR::default().general_shader(vk::SHADER_UNUSED_KHR).closest_hit_shader(vk::SHADER_UNUSED_KHR).any_hit_shader(vk::SHADER_UNUSED_KHR).intersection_shader(vk::SHADER_UNUSED_KHR);
        let gr = [no.ty(G::GENERAL).general_shader(0), no.ty(G::GENERAL).general_shader(1), no.ty(G::TRIANGLES_HIT_GROUP).closest_hit_shader(2)];
        let ci = vk::RayTracingPipelineCreateInfoKHR::default().stages(&st).groups(&gr).max_pipeline_ray_recursion_depth(1).layout(pl);
        unsafe {
            let p = vk.rt.create_ray_tracing_pipelines(vk::DeferredOperationKHR::null(), vk::PipelineCache::null(), &[ci], None).map_err(|e| e.1)?[0];
            let (size, align, base) = vk.sbt;
            let h = vk.rt.get_ray_tracing_shader_group_handles(p, 0, 3, 3 * size as usize)?;
            let stride = size.next_multiple_of(align).next_multiple_of(base);
            let mut data = vec![0u8; 3 * stride as usize];
            for i in 0..3 { data[i * stride as usize..][..size as usize].copy_from_slice(&h[i * size as usize..][..size as usize]) }
            Ok((p, vk.host_buffer(&data)?, stride))
        }
    }
    fn flags(m: Mode) -> Fl { match m { Mode::FastBuild => Fl::PREFER_FAST_BUILD, Mode::FastTrace => Fl::PREFER_FAST_TRACE, Mode::Refit => Fl::PREFER_FAST_TRACE | Fl::ALLOW_UPDATE } }
    fn piece_geo(k: Kind, g: u64, i: u64, n: u32) -> (vk::AccelerationStructureGeometryKHR<'static>, u32) {
        if k == Kind::Mesh { (triangles(g, 8 * n, i), 12 * n) } else { (aabbs(g), n) }
    }
    fn top_geo(cfg: &Config, geom: &Buf, top: &Buf) -> (vk::AccelerationStructureGeometryKHR<'static>, u32) {
        let (skip, b) = if cfg.field == Field::Accel { (0, 1) } else { (64, 0) };
        if cfg.kind == Kind::Inst { (instances(geom.addr + skip), cfg.boxes + b) } else { (instances(top.addr + skip), 1 + b) }
    }

    fn stamp(&self, c: vk::CommandBuffer, q: u32) { unsafe { self.vk.dev.cmd_write_timestamp(c, vk::PipelineStageFlags::ALL_COMMANDS, self.queries, q) } }

    /// Records units; `mark` gets (label, query) after every pass, when wanted.
    fn record(&self, c: vk::CommandBuffer, units: &[Unit], t: f32, n: u32, marks: Marks, q: &mut u32, out: &mut Vec<(&'static str, u32)>) {
        let d = &self.vk.dev;
        let cfg = &self.cfg;
        let mut mark = |l: &'static str| if marks == Marks::Passes { self.stamp(c, *q); out.push((l, *q)); *q += 1; };
        let mut p = Params { w: cfg.w, h: cfg.h, x0: 0, y0: 0, x1: cfg.w, y1: cfg.h, boxes: cfg.boxes, sample: 0, seed: 1, time: t, blas: [self.piece.addr as u32, (self.piece.addr >> 32) as u32] };
        let st = vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::RAYGEN_KHR | vk::ShaderStageFlags::CLOSEST_HIT_KHR | vk::ShaderStageFlags::MISS_KHR;
        let flags = Self::flags(cfg.mode);
        unsafe {
            for u in units {
                match *u {
                    Unit::Clear => { d.cmd_fill_buffer(c, self.accum.buf, 0, vk::WHOLE_SIZE, 0); self.vk.barrier(c); mark("clear"); }
                    Unit::Build(s) => {
                        p.sample = s; p.time = t + SHUTTER * s as f32 / n as f32;
                        d.cmd_bind_pipeline(c, vk::PipelineBindPoint::COMPUTE, self.move_.0);
                        d.cmd_bind_descriptor_sets(c, vk::PipelineBindPoint::COMPUTE, self.move_.1, 0, &[self.move_.2], &[]);
                        d.cmd_push_constants(c, self.move_.1, st, 0, bytemuck::bytes_of(&p));
                        d.cmd_dispatch(c, cfg.boxes.div_ceil(64), 1, 1);
                        self.vk.barrier(c); mark("move");
                        let update = cfg.mode == Mode::Refit && s > 0;
                        if cfg.kind != Kind::Inst {
                            let (g, count) = Self::piece_geo(cfg.kind, self.geom.addr, self.index.addr, cfg.boxes);
                            self.vk.build(c, &self.piece, Ty::BOTTOM_LEVEL, &[g], count, flags, update);
                            self.vk.barrier(c); mark("blas");
                        }
                        let (g, count) = Self::top_geo(cfg, &self.geom, &self.top);
                        self.vk.build(c, &self.tlas, Ty::TOP_LEVEL, &[g], count, flags, update);
                        self.vk.barrier(c); mark("tlas");
                    }
                    Unit::Trace(s, y0, y1) => {
                        p.sample = s; p.time = t + SHUTTER * s as f32 / n as f32; p.y0 = y0; p.y1 = y1;
                        let bp = if self.sbt.is_some() { vk::PipelineBindPoint::RAY_TRACING_KHR } else { vk::PipelineBindPoint::COMPUTE };
                        d.cmd_bind_pipeline(c, bp, self.trace.0);
                        d.cmd_bind_descriptor_sets(c, bp, self.trace.1, 0, &[self.trace.2], &[]);
                        d.cmd_push_constants(c, self.trace.1, st, 0, bytemuck::bytes_of(&p));
                        if let Some((b, stride)) = &self.sbt {
                            let r = |i: u64| vk::StridedDeviceAddressRegionKHR { device_address: b.addr + i * stride, stride: *stride, size: *stride };
                            self.vk.rt.cmd_trace_rays(c, &r(0), &r(1), &r(2), &vk::StridedDeviceAddressRegionKHR::default(), cfg.w, y1 - y0, 1);
                        } else { d.cmd_dispatch(c, cfg.w.div_ceil(8), (y1 - y0).div_ceil(8), 1); }
                        self.vk.barrier(c); mark("trace");
                    }
                }
            }
        }
    }

    pub fn units(n: u32, h: u32, band: u32) -> Vec<Unit> {
        let mut v = vec![Unit::Clear];
        for s in 0..n {
            v.push(Unit::Build(s));
            v.extend((0..h).step_by(band as usize).map(|y| Unit::Trace(s, y, (y + band).min(h))));
        }
        v
    }

    /// Everything in one submission.
    pub fn frame(&self, t: f32, n: u32, marks: Marks) -> Result<Times> { self.run(&[Self::units(n, self.cfg.h, self.cfg.h)], t, n, marks) }

    /// One submission per list, each waited for.
    pub fn run(&self, lists: &[Vec<Unit>], t: f32, n: u32, marks: Marks) -> Result<Times> {
        let d = &self.vk.dev;
        let (c, f) = (self.vk.cmd()?, self.vk.fence()?);
        let mut out = Times::default();
        let start = Instant::now();
        for list in lists {
            let (mut q, mut labels) = (0u32, vec![]);
            unsafe {
                let a = Instant::now();
                d.reset_query_pool(self.queries, 0, QUERIES);
                self.vk.begin(c)?;
                if marks != Marks::None { self.vk.barrier(c); self.stamp(c, 0); q = 1; }
                self.record(c, list, t, n, marks, &mut q, &mut labels);
                if marks == Marks::Ends { self.stamp(c, 1); q = 2; }
                d.end_command_buffer(c)?;
                out.record += a.elapsed().as_secs_f64() * 1e3;
                self.vk.submit(c, f)?;
                self.vk.wait(f)?;
                if q > 0 {
                    let v = self.stamps(0, q)?;
                    for (l, i) in labels { out.passes.entry(l).or_default().push(v[i as usize] - v[i as usize - 1]); }
                    out.gpu += v[q as usize - 1] - v[0];
                }
            }
        }
        out.wall = start.elapsed().as_secs_f64() * 1e3;
        unsafe { d.destroy_fence(f, None); d.free_command_buffers(self.vk.pool, &[c]); }
        Ok(out)
    }
    /// Timestamps in ms. One tick is one ns on this card (timestampPeriod = 1).
    fn stamps(&self, first: u32, n: u32) -> Result<Vec<f64>> {
        let mut v = vec![0u64; n as usize];
        unsafe { self.vk.dev.get_query_pool_results(self.queries, first, &mut v, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)? };
        Ok(v.iter().map(|x| x.wrapping_sub(v[0]) as f64 * 1e-6).collect())
    }

    /// Submissions filled up to `target` ms from learned costs, at most `depth` waiting on the card.
    /// Neighbouring bands of one time sample become one dispatch: every dispatch ends in a wait for its slowest ray,
    /// so many small ones are much dearer than one. Costs are therefore learned for the merged pieces.
    /// Returns the frame time (wall) and the length of every submission (GPU).
    pub fn gentle(&self, t: f32, n: u32, target: f64, depth: usize, costs: &mut HashMap<Unit, f64>) -> Result<(f64, Vec<f64>)> {
        const BAND: u32 = 64;
        const ROOM: u32 = 512;
        let d = &self.vk.dev;
        let units = Self::units(n, self.cfg.h, BAND);
        let guess = |u: &Unit| if let Unit::Trace(..) = u { target / 8.0 } else { 0.3 };
        let slots: Vec<_> = (0..depth).map(|_| Ok((self.vk.cmd()?, self.vk.fence()?))).collect::<Result<_>>()?;
        // slot, its passes with the bands each was made of, number of stamps
        let mut flying: std::collections::VecDeque<(usize, Vec<Vec<Unit>>, u32, Vec<(&str, u32)>)> = Default::default();
        let mut lengths = vec![];
        let start = Instant::now();
        let (mut i, mut k) = (0, 0);
        while i < units.len() || !flying.is_empty() {
            if flying.len() == depth || i == units.len() {
                let (s, list, q, labels) = flying.pop_front().unwrap();
                self.vk.wait(slots[s].1)?;
                let first = s as u32 * ROOM;
                let v = self.stamps(first, q)?;
                lengths.push(v[q as usize - 1]);
                let mut l = labels.iter().map(|(_, i)| v[(i - first) as usize] - v[(i - first) as usize - 1]);
                for bands in list {
                    let passes = match bands[0] { Unit::Build(_) if self.cfg.kind != Kind::Inst => 3, Unit::Build(_) => 2, _ => 1 };
                    let ms: f64 = l.by_ref().take(passes).sum();
                    let thought: f64 = bands.iter().map(|u| costs.get(u).copied().unwrap_or(guess(u))).sum();
                    let scale = (ms / thought).clamp(0.05, 20.0).powf(0.7);
                    for u in bands { let g = guess(&u); *costs.entry(u).or_insert(g) *= scale; }
                }
                continue;
            }
            let s = k % depth; k += 1;
            let (mut merged, mut sum): (Vec<Vec<Unit>>, f64) = (vec![], 0.0);
            while i < units.len() && merged.len() < 160 {
                let u = units[i];
                sum += costs.get(&u).copied().unwrap_or(guess(&u));
                if sum > target && !merged.is_empty() { break }
                match (merged.last_mut(), u) {
                    (Some(m), Unit::Trace(a, ..)) if matches!(m[0], Unit::Trace(b, ..) if a == b) => m.push(u),
                    _ => merged.push(vec![u]),
                }
                i += 1;
            }
            let list: Vec<Unit> = merged.iter().map(|m| match (m[0], m[m.len() - 1]) { (Unit::Trace(a, y0, _), Unit::Trace(_, _, y1)) => Unit::Trace(a, y0, y1), (u, _) => u }).collect();
            let first = s as u32 * ROOM;
            let (mut q, mut labels) = (first + 1, vec![]);
            unsafe {
                d.reset_query_pool(self.queries, first, ROOM);
                self.vk.begin(slots[s].0)?;
                self.vk.barrier(slots[s].0);
                self.stamp(slots[s].0, first);
                self.record(slots[s].0, &list, t, n, Marks::Passes, &mut q, &mut labels);
                d.end_command_buffer(slots[s].0)?;
            }
            self.vk.submit(slots[s].0, slots[s].1)?;
            flying.push_back((s, merged, q - first, labels));
        }
        let wall = start.elapsed().as_secs_f64() * 1e3;
        for (c, f) in slots { unsafe { d.destroy_fence(f, None); d.free_command_buffers(self.vk.pool, &[c]); } }
        Ok((wall, lengths))
    }

    pub fn picture(&self) -> Result<Vec<u8>> { self.vk.read(&self.accum) }
}
impl Drop for Renderer {
    fn drop(&mut self) {
        unsafe {
            let d = &self.vk.dev;
            d.device_wait_idle().ok();
            for a in [Some(&self.piece), Some(&self.tlas), self.rock_as.as_ref()].into_iter().flatten() {
                self.vk.accel.destroy_acceleration_structure(a.handle, None);
                self.vk.free(&a.buf); self.vk.free(&a.scratch);
            }
            for b in [&self.boxes, &self.geom, &self.index, &self.top, &self.accum, &self.rock] { self.vk.free(b); }
            // the rest goes with the process: these are probes
        }
    }
}
