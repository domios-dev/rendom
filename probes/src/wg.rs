//! The same frame on wgpu 31, as far as it goes: one mesh built from a GPU buffer, or instances given by the CPU
//! (wgpu takes the instances of a top level structure only from CPU memory).
use crate::render::{CUBE, Kind, Params, SHUTTER, Times};
use anyhow::{Context, Result};
use std::time::Instant;
use wgpu::*;
use wgpu::naga;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Code { Spirv, WgslChecked, WgslUnchecked }

pub struct Wg {
    pub dev: Device, queue: Queue, kind: Kind, boxes: u32, w: u32, h: u32,
    move_: (ComputePipeline, BindGroup), trace: (ComputePipeline, BindGroup),
    geom: Buffer, index: Buffer, accum: Buffer, blas: Blas, size: BlasTriangleGeometrySizeDescriptor, tlas: Tlas,
    qs: QuerySet, qbuf: Buffer, qread: Buffer,
}

/// Slang cannot write ray queries to WGSL, so the marked function gets its body here.
fn wgsl(name: &str, defs: &[&str], inst: bool) -> Result<String> {
    let mut c = std::process::Command::new(format!("{}/slang-2026.24.2/bin/slangc.exe", crate::shader::TOOLS));
    c.arg(format!("{}/{name}.slang", crate::shader::DIR)).args(defs.iter().map(|d| format!("-D{d}"))).args(["-DWGSL", "-target", "wgsl", "-entry", "main", "-stage", "compute"]);
    let mut s = String::from_utf8(c.output()?.stdout)?.replace("\r\n", "\n");
    s = s.replace("requires immediate_address_space;", "");
    if let Some(a) = s.find("fn rayQueryWgsl_0") {
        let a = a + s[a..].find("{\n").unwrap() + 2;
        let b = a + s[a..].find("\n}").unwrap();
        let id = if inst { "i.instance_custom_data" } else { "i.primitive_index / 12u" };
        s.replace_range(a..b, &format!("var q: ray_query;\nrayQueryInitialize(&q, tlas_, RayDesc(flags_0 | 1u, 255u, t0_0, t_0, o_0, d_0));\nwhile (rayQueryProceed(&q)) {{}}\nlet i = rayQueryGetCommittedIntersection(&q);\nreturn vec4<f32>(i.t, f32({id}), f32(i.kind), 0.0);"));
        s = format!("enable wgpu_ray_query;\nrequires immediate_address_space;\n@binding(0) @group(0) var tlas_: acceleration_structure;\n{s}");
    }
    if !s.starts_with("enable") { s = format!("requires immediate_address_space;\n{s}"); }
    if let Err(e) = naga::front::wgsl::parse_str(&s) { anyhow::bail!("{}", e.emit_to_string(&s)) }
    Ok(s)
}

impl Wg {
    pub fn new(boxes: u32, w: u32, h: u32, kind: Kind, code: Code, flags: AccelerationStructureFlags, validate: bool) -> Result<Wg> {
        let mut id = InstanceDescriptor::new_without_display_handle();
        id.backends = Backends::VULKAN;
        id.flags = if validate { InstanceFlags::VALIDATION | InstanceFlags::DEBUG } else { InstanceFlags::empty() };
        let inst = Instance::new(id);
        let ad = pollster::block_on(inst.request_adapter(&RequestAdapterOptions { power_preference: PowerPreference::HighPerformance, ..Default::default() }))?;
        let features = Features::EXPERIMENTAL_RAY_QUERY | Features::PASSTHROUGH_SHADERS | Features::TIMESTAMP_QUERY | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS | Features::IMMEDIATES;
        let limits = Limits { max_storage_buffer_binding_size: 1 << 30, max_buffer_size: 1 << 30, max_immediate_size: 48, ..Limits::default() }.using_acceleration_structure_values(ad.limits());
        let (dev, queue) = pollster::block_on(ad.request_device(&DeviceDescriptor { required_features: features, required_limits: limits, experimental_features: unsafe { ExperimentalFeatures::enabled() }, ..Default::default() }))?;

        let buf = |size: u64, usage| dev.create_buffer(&BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        use BufferUsages as U;
        let bx = buf(48 * boxes as u64, U::STORAGE);
        let geom = buf(96 * boxes as u64, U::STORAGE | U::BLAS_INPUT | U::COPY_DST);
        let accum = buf(16 * w as u64 * h as u64, U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let idx: Vec<u32> = if kind == Kind::Mesh { (0..boxes).flat_map(|i| CUBE.map(|v| v + 8 * i)).collect() } else { CUBE.to_vec() };
        let index = buf(4 * idx.len() as u64, U::BLAS_INPUT | U::COPY_DST);
        queue.write_buffer(&index, 0, bytemuck::cast_slice(&idx));
        if kind == Kind::Inst {
            let cube: Vec<f32> = (0..8).flat_map(|v| [0, 1, 2].map(|b| if v >> b & 1 == 1 { 1f32 } else { -1.0 })).collect();
            queue.write_buffer(&geom, 0, bytemuck::cast_slice(&cube));
        }
        let size = BlasTriangleGeometrySizeDescriptor { vertex_format: VertexFormat::Float32x3, vertex_count: if kind == Kind::Mesh { 8 * boxes } else { 8 }, index_format: Some(IndexFormat::Uint32), index_count: Some(idx.len() as u32), flags: AccelerationStructureGeometryFlags::OPAQUE };
        let blas = dev.create_blas(&CreateBlasDescriptor { label: None, flags: if kind == Kind::Inst { AccelerationStructureFlags::PREFER_FAST_TRACE } else { flags }, update_mode: AccelerationStructureUpdateMode::Build }, BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] });
        let mut tlas = dev.create_tlas(&CreateTlasDescriptor { label: None, max_instances: if kind == Kind::Mesh { 1 } else { boxes }, flags, update_mode: AccelerationStructureUpdateMode::Build });
        if kind == Kind::Mesh { tlas[0] = Some(TlasInstance::from_blas_untransformed(&blas)); }

        let storage = |ro| BindingType::Buffer { ty: BufferBindingType::Storage { read_only: ro }, has_dynamic_offset: false, min_binding_size: None };
        let pipe = |name: &str, kinds: &[BindingType], res: &[BindingResource]| -> Result<_> {
            let entries: Vec<_> = kinds.iter().enumerate().map(|(i, t)| BindGroupLayoutEntry { binding: i as u32, visibility: ShaderStages::COMPUTE, ty: *t, count: None }).collect();
            let bl = dev.create_bind_group_layout(&BindGroupLayoutDescriptor { label: None, entries: &entries });
            let pl = dev.create_pipeline_layout(&PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bl)], immediate_size: 48 });
            let def = [if kind == Kind::Mesh || name == "move" { "BOX_MESH" } else { "BOX_INST" }];
            let m = if code == Code::Spirv {
                let spv = crate::shader::Slang::open()?.build(crate::shader::DIR, name, &def, 1, None)?;
                let ep = [PassthroughShaderEntryPoint { name: "main".into(), workgroup_size: if name == "move" { (64, 1, 1) } else { (8, 8, 1) } }];
                unsafe { dev.create_shader_module_passthrough(ShaderModuleDescriptorPassthrough { entry_points: ep.as_slice().into(), spirv: Some(spv.into()), ..Default::default() }) }
            } else {
                let d = ShaderModuleDescriptor { label: Some(name), source: ShaderSource::Wgsl(wgsl(name, &def, kind == Kind::Inst)?.into()) };
                if code == Code::WgslChecked { dev.create_shader_module(d) } else { unsafe { dev.create_shader_module_trusted(d, ShaderRuntimeChecks::unchecked()) } }
            };
            let p = dev.create_compute_pipeline(&ComputePipelineDescriptor { label: None, layout: Some(&pl), module: &m, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
            let e: Vec<_> = res.iter().enumerate().map(|(i, r)| BindGroupEntry { binding: i as u32, resource: r.clone() }).collect();
            Ok((p, dev.create_bind_group(&BindGroupDescriptor { label: None, layout: &bl, entries: &e })))
        };
        // for instances the vertex buffer is the fixed unit box, so the move pass writes its vertices elsewhere
        let spare = buf(96 * boxes as u64, U::STORAGE);
        let move_ = pipe("move", &[storage(false), storage(false)], &[bx.as_entire_binding(), if kind == Kind::Mesh { geom.as_entire_binding() } else { spare.as_entire_binding() }])?;
        let trace = pipe("trace", &[BindingType::AccelerationStructure { vertex_return: false }, storage(true), storage(false)], &[tlas.as_binding(), bx.as_entire_binding(), accum.as_entire_binding()])?;
        let qs = dev.create_query_set(&QuerySetDescriptor { label: None, ty: QueryType::Timestamp, count: 256 });
        let (qbuf, qread) = (buf(2048, U::QUERY_RESOLVE | U::COPY_SRC), buf(2048, U::MAP_READ | U::COPY_DST));
        Ok(Wg { dev, queue, kind, boxes, w, h, move_, trace, geom, index, accum, blas, size, tlas, qs, qbuf, qread })
    }

    pub fn frame(&mut self, t: f32, n: u32) -> Result<Times> {
        let start = Instant::now();
        let mut e = self.dev.create_command_encoder(&Default::default());
        let mut labels = vec![];
        let mut mark = |e: &mut CommandEncoder, l| { e.write_timestamp(&self.qs, labels.len() as u32); labels.push(l); };
        mark(&mut e, "");
        e.clear_buffer(&self.accum, 0, None);
        mark(&mut e, "clear");
        for s in 0..n {
            let time = t + SHUTTER * s as f32 / n as f32;
            let p = Params { w: self.w, h: self.h, x0: 0, y0: 0, x1: self.w, y1: self.h, boxes: self.boxes, sample: s, seed: 1, time, blas: [0; 2] };
            let pass = |e: &mut CommandEncoder, (p_, b): &(ComputePipeline, BindGroup), x, y| {
                let mut c = e.begin_compute_pass(&Default::default());
                c.set_pipeline(p_);
                c.set_bind_group(0, b, &[]);
                c.set_immediates(0, bytemuck::bytes_of(&p));
                c.dispatch_workgroups(x, y, 1);
            };
            pass(&mut e, &self.move_, self.boxes.div_ceil(64), 1);
            mark(&mut e, "move");
            let entry = BlasBuildEntry { blas: &self.blas, geometry: BlasGeometries::TriangleGeometries(vec![BlasTriangleGeometry { size: &self.size, vertex_buffer: &self.geom, first_vertex: 0, vertex_stride: 12, index_buffer: Some(&self.index), first_index: Some(0), transform_buffer: None, transform_buffer_offset: None }]) };
            if self.kind == Kind::Mesh { e.build_acceleration_structures([&entry], [&self.tlas]); } else {
                let blas = &self.blas;
                for (i, slot) in self.tlas.get_mut_slice(0..self.boxes as usize).unwrap().iter_mut().enumerate() {
                    *slot = Some(TlasInstance::new(blas, pose(i as u32, time), i as u32, 255, 0, AccelerationStructureInstanceFlags::FORCE_OPAQUE));
                }
                if s == 0 { e.build_acceleration_structures([&entry], [&self.tlas]); } else { e.build_acceleration_structures([], [&self.tlas]); }
            }
            mark(&mut e, "build");
            pass(&mut e, &self.trace, self.w.div_ceil(8), self.h.div_ceil(8));
            mark(&mut e, "trace");
        }
        let q = labels.len() as u32;
        e.resolve_query_set(&self.qs, 0..q, &self.qbuf, 0);
        e.copy_buffer_to_buffer(&self.qbuf, 0, &self.qread, 0, 8 * q as u64);
        let c = e.finish();
        let mut out = Times { record: start.elapsed().as_secs_f64() * 1e3, ..Default::default() };
        self.queue.submit([c]);
        self.dev.poll(PollType::wait_indefinitely())?;
        out.wall = start.elapsed().as_secs_f64() * 1e3;
        let v: Vec<u64> = bytemuck::cast_slice(&self.map(&self.qread, 8 * q as u64)?).to_vec();
        for i in 1..q as usize { out.passes.entry(labels[i]).or_default().push((v[i] - v[i - 1]) as f64 * 1e-6 * self.queue.get_timestamp_period() as f64); }
        out.gpu = (v[q as usize - 1] - v[0]) as f64 * 1e-6;
        Ok(out)
    }
    fn map(&self, b: &Buffer, size: u64) -> Result<Vec<u8>> {
        let s = b.slice(0..size);
        s.map_async(MapMode::Read, |r| r.unwrap());
        self.dev.poll(PollType::wait_indefinitely())?;
        let v = s.get_mapped_range().context("map")?.to_vec();
        b.unmap();
        Ok(v)
    }
    pub fn picture(&self) -> Result<Vec<u8>> {
        let size = self.accum.size();
        let r = self.dev.create_buffer(&BufferDescriptor { label: None, size, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut e = self.dev.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(&self.accum, 0, &r, 0, size);
        self.queue.submit([e.finish()]);
        self.map(&r, size)
    }
}

/// pose() of scene.inc on the CPU: the row-major 3x4 transform of stone i.
fn pose(i: u32, t: f32) -> [f32; 12] {
    use crate::shader_hash as pcg;
    let mut s = pcg(i.wrapping_mul(7).wrapping_add(11));
    let mut rnd = || { s = pcg(s); (s >> 8) as f32 / 16777216.0 };
    let (tower, k) = (i / 3000, i % 3000);
    let course = k / 30;
    let (ta, tr) = (tower as f32 * 2.39996, 1.75 * (tower as f32 * 1.35).sqrt());
    let r = 1.5 - 0.175 * (tower % 3) as f32;
    let a = ((k % 30) as f32 + 0.5 * (course & 1) as f32) * 0.2094395;
    let home = [tr * ta.cos() + r * a.cos(), 1.6 + 0.16 * course as f32 - 0.09 * tr, 0.8 * tr * ta.sin() + r * a.sin()];
    let turn = [0.0, (-0.5 * a).sin(), 0.0, (-0.5 * a).cos()];
    let arrive = 0.04 * course as f32 + 0.7 * rnd();
    let u = ((t - arrive + 1.2) / 1.2).clamp(0.0, 1.0);
    let left = 1.0 - u * u;
    let da = 6.2831853 * rnd(); let h = rnd(); let far = 5.0 + 9.0 * rnd();
    let away = [far * da.cos(), 7.0 * h - 1.0 + 0.4 * (t * 1.7 + 6.0 * h).sin(), 0.9 * far * da.sin()];
    let ax = [rnd() - 0.499, rnd() - 0.499, rnd() - 0.499];
    let l = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt();
    let spin = left * (3.0 + 5.0 * rnd()) + 0.6 * t * left;
    let (sn, cs) = (0.5 * spin).sin_cos();
    let q = [ax[0] / l * sn, ax[1] / l * sn, ax[2] / l * sn, cs];
    let _shade = rnd();
    // q * turn
    let b = turn;
    let q = [q[3] * b[0] + b[3] * q[0] + q[1] * b[2] - q[2] * b[1], q[3] * b[1] + b[3] * q[1] + q[2] * b[0] - q[0] * b[2], q[3] * b[2] + b[3] * q[2] + q[0] * b[1] - q[1] * b[0], q[3] * b[3] - q[0] * b[0] - q[1] * b[1] - q[2] * b[2]];
    let hs = [0.13 + 0.05 * rnd(), 0.066 + 0.012 * rnd(), 0.13 + 0.03 * rnd()];
    let [x, y, z, w] = q;
    let m = [[1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)], [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)], [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)]];
    let mut o = [0f32; 12];
    for r in 0..3 { for c in 0..3 { o[r * 4 + c] = m[r][c] * hs[c]; } o[r * 4 + 3] = home[r] + away[r] * left; }
    o
}
