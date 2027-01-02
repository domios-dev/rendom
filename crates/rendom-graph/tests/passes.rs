//! Passes on the real card, small and with the validation layer: every finished frame also proves that it is silent.
use rendom_gpu::*;
use rendom_graph::*;
use rendom_shader::{Compiler, ShaderSource};
use sha2::{Digest, Sha256};
use std::sync::{LazyLock, Mutex, MutexGuard};

static GPU: LazyLock<Device> = LazyLock::new(|| {
    Device::new(DeviceOptions {
        validation: true,
        ..Default::default()
    })
    .unwrap()
});
static ONE: Mutex<()> = Mutex::new(());

/// One test at a time: the times of the passes are looked at.
fn gpu() -> (MutexGuard<'static, ()>, &'static Device) {
    (ONE.lock().unwrap_or_else(|e| e.into_inner()), &GPU)
}

fn kernel(text: &str) -> Kernel {
    GPU.kernel(
        &Compiler::new()
            .compile(&ShaderSource::text("test.slang", text))
            .unwrap(),
    )
    .unwrap()
}

const W: u32 = 200;
const H: u32 = 120;

const PLACE: &str = r#"
#include "rendom/accel.slang"
struct P { uint count; float time; ShapeRef shape; };
RENDOM_PUSH_CONSTANT ConstantBuffer<P> p;
RWStructuredBuffer<RayInstance> instances;
[shader("compute")] [numthreads(16, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.count) return;
    float a = id.x * 2.399 + p.time, r = sqrt((float)id.x) * 0.06;
    place_instance(instances, id.x, float3(0.03, 0.01, 0), float3(-0.01, 0.03, 0), float3(0, 0, 0.03), float3(cos(a) * r, sin(a) * r, 0.2 * sin(id.x)), p.shape, id.x, 255, 0, InstanceOpacity::Opaque);
}"#;

// work differs from row to row, so that bands of a plan cost differently
const TRACE: &str = r#"
struct P { uint2 size; uint sample; uint loops; };
ConstantBuffer<P> p;
RaytracingAccelerationStructure scene;
RWTexture2D<float4> sum;
[shader("compute")] [numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= p.size)) return;
    float2 uv = (float2(id.xy) + 0.37 * p.sample) / p.size * 2.0 - 1.0;
    RayDesc r = { float3(uv, -5), 0, float3(0, 0, 1), 100 };
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 255, r);
    q.Proceed();
    float4 c = q.CommittedStatus() == COMMITTED_NOTHING ? float4(0.01, 0.02, 0.05, 1) : float4(frac(q.CommittedInstanceID() * 0.618), q.CommittedRayT() / 7.0, 0.3, 1);
    float x = uv.x;
    for (uint i = 0; i < p.loops * (1 + id.y / 16); i++) x = sin(x * 1.7 + uv.y);
    c.z += x * 0.1;
    sum[id.xy] = (p.sample == 0 ? float4(0) : sum[id.xy]) + c / 3.0;
}"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Place {
    count: u32,
    time: f32,
    shape: ShapeRef,
}

struct Scene {
    place: Kernel,
    trace: Kernel,
    shape: ShapeRef,
    shape_table: InstanceShapes,
    scene: Accel,
}

impl Scene {
    fn new(gpu: &Device) -> Scene {
        let shapes = ShapeTable::from_shapes(vec![gpu.unit_box().unwrap()]);
        let shape = shapes.reference(0);
        let shape_table = gpu.upload_shapes(shapes).unwrap();
        Scene {
            place: kernel(PLACE),
            trace: kernel(TRACE),
            scene: gpu
                .scene_accel("scene", 300, &shape_table)
                .unwrap(),
            shape,
            shape_table,
        }
    }
    fn frame(&self, time: f32, loops: u32) -> (Graph, Readback) {
        let mut g = Graph::new(format!("time {time}"));
        let instances = g.temp_instances("instances", 300);
        let sum = g.temp_image("sum", ImageDesc::new(W, H, Format::Rgba32Float));
        let scene = g.accel(&self.scene);
        let shape_table = g.buffer(self.shape_table.buffer());
        for s in 0..3 {
            g.pass("place", &self.place)
                .constants(
                    "p",
                    &Place {
                        count: 300,
                        time: time + 0.01 * s as f32,
                        shape: self.shape,
                    },
                )
                .read("shape_table", shape_table)
                .write("instances", instances)
                .threads([300, 1, 1]);
            g.build_scene("build", scene, instances, 300);
            let t = g
                .pass("trace", &self.trace)
                .constants("p", &[W, H, s, loops])
                .read("scene", scene);
            if s == 0 {
                t.write("sum", sum)
            } else {
                t.update("sum", sum)
            }
            .threads([W, H, 1]);
        }
        let r = g.read_back(sum);
        (g, r)
    }
}

fn hash(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn hash_of(r: &mut Runner, (g, back): (Graph, Readback)) -> (String, Report) {
    let f = r.run(g).unwrap();
    let pixels = f.values::<[f32; 4]>(back).unwrap();
    assert!(
        pixels.iter().any(|p| p[1] > 0.3) && pixels.iter().all(|p| p.iter().all(|c| c.is_finite())),
        "the boxes are missing"
    );
    (hash(f.bytes(back).unwrap()), f.report)
}

#[test]
fn full_and_gentle_and_another_process_draw_the_same() {
    let (_one, gpu) = gpu();
    let s = Scene::new(gpu);
    let mut r = Runner::new(gpu);
    let (full, _) = hash_of(&mut r, s.frame(1.0, 3000));
    if std::env::var_os("RENDOM_TEST_CHILD").is_some() {
        println!("PIXELS {full}");
        return;
    }
    let mut most = 0;
    for target_ms in [4.0, 0.2, 0.05] {
        r.set_pace(Pace {
            target_ms,
            ..Speed::Gentle.into()
        });
        for _ in 0..3 {
            let (gentle, report) = hash_of(&mut r, s.frame(1.0, 3000));
            assert_eq!(full, gentle, "target {target_ms} ms");
            most = most.max(report.submissions);
        }
    }
    assert!(most > 10, "nothing was cut: {most} submissions");
    assert_ne!(
        full,
        hash_of(&mut r, s.frame(1.5, 3000)).0,
        "another time is another picture"
    );

    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "full_and_gentle_and_another_process_draw_the_same",
            "--nocapture",
        ])
        .env("RENDOM_TEST_CHILD", "1")
        .output()
        .unwrap();
    let out = String::from_utf8_lossy(&child.stdout).into_owned();
    assert!(
        out.contains(&format!("PIXELS {full}")),
        "{out}\n{}",
        String::from_utf8_lossy(&child.stderr)
    );
}

#[test]
fn the_passes_add_up_to_the_frame() {
    let (_one, gpu) = gpu();
    let s = Scene::new(gpu);
    let mut r = Runner::new(gpu);
    let mut off = vec![];
    for i in 0..12 {
        let (_, t) = hash_of(&mut r, s.frame(0.1 * i as f32, 3000));
        let names: Vec<_> = t.passes.iter().map(|p| (p.name.as_str(), p.runs)).collect();
        assert_eq!(
            names,
            [("place", 3), ("build", 3), ("trace", 3), ("read back", 1)]
        );
        assert!(t.passes.iter().all(|p| p.ms > 0.0));
        let sum: f64 = t.passes.iter().map(|p| p.ms).sum();
        if i >= 2 {
            off.push((sum / t.span_ms - 1.0).abs());
            assert!(
                t.span_ms < t.wall_ms,
                "the card worked {} ms in {} ms",
                t.span_ms,
                t.wall_ms
            );
        }
    }
    off.sort_by(f64::total_cmp);
    assert!(off[off.len() / 2] < 0.1, "{off:?}");
}

#[test]
fn a_frame_is_prepared_while_the_last_one_is_drawn() {
    let (_one, gpu) = gpu();
    let s = Scene::new(gpu);
    let mut r = Runner::new(gpu);
    let alone: Vec<_> = [0.0, 1.0, 2.0]
        .map(|t| hash_of(&mut r, s.frame(t, 100_000)).0)
        .into();
    let ((a, ra), (b, rb), (c, rc)) = (
        s.frame(0.0, 100_000),
        s.frame(1.0, 100_000),
        s.frame(2.0, 100_000),
    );
    let a = r.start(a).unwrap();
    assert!(
        !r.is_ready(&a).unwrap(),
        "the first frame should still be under way"
    );
    let b = r.start(b).unwrap();
    assert!(!r.is_ready(&b).unwrap());
    let c = r.start(c).unwrap(); // waits for the first: two at a time
    // and out of order
    let c = r.finish(c).unwrap();
    let a = r.finish(a).unwrap();
    let b = r.finish(b).unwrap();
    let hashes = [
        hash(a.bytes(ra).unwrap()),
        hash(b.bytes(rb).unwrap()),
        hash(c.bytes(rc).unwrap()),
    ];
    assert_eq!(alone, hashes);
    assert_eq!(a.bytes(rb).unwrap_err().code, "graph.foreign_id");
}

const ADD: &str = r#"
StructuredBuffer<uint> a; RWStructuredBuffer<uint> b;
[shader("compute")] [numthreads(4, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { b[id.x] = a[id.x] + 1; }"#;

const KEEP: &str = r#"
RWStructuredBuffer<uint> b;
[shader("compute")] [numthreads(4, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { b[id.x] *= 2; }"#;

#[test]
fn chains_share_temporary_room_and_skip_what_nobody_needs() {
    let (_one, gpu) = gpu();
    let (add, keep) = (kernel(ADD), kernel(KEEP));
    let mut r = Runner::new(gpu);
    let lasting = gpu.buffer("lasting", 256, Memory::Device).unwrap();
    for round in 0..3u32 {
        let mut g = Graph::new("chain");
        let mut at = g.temp_buffer("first", 256);
        g.upload(at, &(0..64).map(|i| i * 10 + round).collect::<Vec<u32>>());
        let useless = g.temp_buffer("useless", 256);
        g.pass("useless", &add)
            .read("a", at)
            .write("b", useless)
            .threads([64, 1, 1]);
        for i in 0..20 {
            let next = g.temp_buffer(&format!("step {i}"), 256);
            g.pass("add", &add)
                .read("a", at)
                .write("b", next)
                .threads([64, 1, 1]);
            at = next;
        }
        g.pass("double", &keep).update("b", at).threads([64, 1, 1]);
        let l = g.buffer(&lasting);
        g.copy(at, l);
        let back = g.read_back(l);
        let f = r.run(g).unwrap();
        assert_eq!(
            f.values::<u32>(back).unwrap(),
            (0..64)
                .map(|i| (i * 10 + round + 20) * 2)
                .collect::<Vec<_>>()
        );
        assert_eq!(f.report.skipped, ["useless"]);
        assert!(
            r.temporary_bytes() <= 2 * 256,
            "21 steps should share two buffers"
        );
    }
    // what lasts is still there in the next frame
    let mut g = Graph::new("later");
    let l = g.buffer(&lasting);
    g.pass("double", &keep).update("b", l).threads([64, 1, 1]);
    let back = g.read_back(l);
    assert_eq!(
        r.run(g).unwrap().values::<u32>(back).unwrap()[1],
        (10 + 2 + 20) * 4
    );
}

#[test]
fn images_are_sampled_copied_and_cleared() {
    let (_one, gpu) = gpu();
    let k = kernel(
        r#"
Texture2D<float4> small; SamplerState smooth; RWTexture2D<float4> big;
[shader("compute")] [numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) { if (all(id.xy < 8)) big[id.xy] = small.SampleLevel(smooth, (float2(id.xy) + 0.5) / 8.0, 0) + big[id.xy]; }"#,
    );
    let mut r = Runner::new(gpu);
    let mut g = Graph::new("images");
    let pixels = g.temp_buffer("pixels", 16);
    g.upload(
        pixels,
        &[
            0u8, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255, 255, 255, 0, 255,
        ],
    );
    let small = g.temp_image("small", ImageDesc::new(2, 2, Format::Rgba8));
    let big = g.temp_image("big", ImageDesc::new(8, 8, Format::Rgba16Float));
    g.copy(pixels, small);
    g.clear(big, [0.0, 0.0, 0.5, 0.0]);
    g.pass("enlarge", &k)
        .read("small", small)
        .sampler("smooth", Filter::Linear)
        .update("big", big)
        .threads([8, 8, 1]);
    let (back, same) = (g.read_back(big), g.read_back(small));
    let f = r.run(g).unwrap();
    let half = |b: &[u8], i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    let b = f.bytes(back).unwrap();
    let at = |x: usize, y: usize| (y * 8 + x) * 8;
    assert_eq!(
        (
            half(b, at(7, 0)),
            half(b, at(7, 0) + 2),
            half(b, at(7, 0) + 4)
        ),
        (0x3C00, 0, 0x3800),
        "top right: 1, 0, 0.5"
    );
    assert!(
        (0x3700..0x3900).contains(&half(b, at(4, 0))),
        "the middle is a mixture"
    );
    assert_eq!(f.bytes(same).unwrap()[..8], [0, 0, 0, 255, 255, 0, 0, 255]);
}

#[test]
fn a_staging_prefix_copy_uses_its_length_and_waits_for_the_earlier_reader() {
    let (_one, gpu) = gpu();
    let source = gpu.buffer("staging", 16, Memory::Upload).unwrap();
    source.write(0, &[1u32, 2, 3, 4]).unwrap();
    let next = gpu.buffer("later staging", 16, Memory::Upload).unwrap();
    next.write(0, &[7u32, 8, 9, 10]).unwrap();
    let empty = gpu.buffer("unused staging", 16, Memory::Upload).unwrap();
    let destination = gpu.buffer("selected data", 16, Memory::Device).unwrap();
    let mut runner = Runner::new(gpu);

    // Learn the simple passes so the two starts can submit without draining.
    let mut warm = Graph::new("warm copy and readback");
    let staged = warm.buffer(&source);
    let dst = warm.buffer(&destination);
    warm.fill(dst, 99);
    warm.copy_buffer_prefix(staged, dst, 8);
    warm.read_back(dst);
    runner.run(warm).unwrap();
    let mut first = Graph::new("selected prefix");
    let staged = first.buffer(&source);
    let dst = first.buffer(&destination);
    first.fill(dst, 99);
    first.copy_buffer_prefix(staged, dst, 8);
    let back = first.read_back(dst);
    let pending = runner.start(first).unwrap();

    let mut later = Graph::new("overwrite after the earlier read");
    let staged = later.buffer(&next);
    let unused = later.buffer(&empty);
    let dst = later.buffer(&destination);
    later.copy_buffer_prefix(staged, dst, 4);
    later.copy_buffer_prefix(unused, dst, 0);
    let after = later.read_back(dst);
    let following = runner.start(later).unwrap();

    assert_eq!(runner.finish(pending).unwrap().values::<u32>(back).unwrap(), [1, 2, 99, 99]);
    assert_eq!(runner.finish(following).unwrap().values::<u32>(after).unwrap(), [7, 2, 99, 99]);

    let mut too_long = Graph::new("staging prefix outside the source");
    let src = too_long.buffer(&source);
    let large = gpu.buffer("large destination", 32, Memory::Device).unwrap();
    let dst = too_long.buffer(&large);
    too_long.copy_buffer_prefix(src, dst, 20);
    assert_eq!(runner.start(too_long).err().unwrap().code, "gpu.buffer_size");
}

#[test]
fn validation_runs_a_pass_with_a_storage_only_temporary_image() {
    let (_one, gpu) = gpu();
    let k = kernel(r#"
RWTexture2D<float4> image;
RWStructuredBuffer<uint> result;
[shader("compute")] [numthreads(1, 1, 1)]
void main() {
    image[uint2(0, 0)] = float4(1, 2, 3, 4);
    result[0] = 9;
}
"#);
    let mut g = Graph::new("storage-only image");
    let image = g.temp_image("storage only", ImageDesc {
        usage: Some(ImageUsage::STORAGE),
        ..ImageDesc::new(1, 1, Format::Rgba32Float)
    });
    let result = g.temp_buffer("result", 4);
    g.pass("write", &k)
        .write("image", image)
        .write("result", result)
        .threads([1, 1, 1]);
    let back = g.read_back(result);
    let frame = Runner::new(gpu).run(g).unwrap();
    assert_eq!(frame.values::<u32>(back).unwrap()[0], 9);
}

#[test]
fn mistakes_in_a_declaration_point_at_their_line() {
    let (_one, gpu) = gpu();
    let add = kernel(ADD);
    let mut r = Runner::new(gpu);
    let mut fails = |code: &str, name: &str, line: u32, g: Graph| {
        let e = r
            .start(g)
            .err()
            .unwrap_or_else(|| panic!("{code} was not found"));
        assert_eq!(e.code, code, "{e}");
        assert!(e.message.contains(name) && !e.next_step.is_empty(), "{e}");
        let p = e.place.clone().unwrap();
        assert!(
            p.file.ends_with("tests/passes.rs") && p.line == line,
            "{e}, expected line {line}"
        );
    };
    let new = || {
        let mut g = Graph::new("bad");
        let (a, b) = (g.temp_buffer("stones", 256), g.temp_buffer("result", 256));
        (g, a, b)
    };

    let (mut g, a, b) = new();
    let line = line!() + 1;
    g.pass("add", &add)
        .read("a", a)
        .write("b", b)
        .threads([64, 1, 1]);
    g.read_back(b);
    fails("graph.read_before_write", "stones", line, g);

    let (mut g, a, b) = new();
    g.fill(a, 0);
    let line = line!() + 1;
    g.pass("add", &add)
        .read("a", a)
        .read("b", b)
        .threads([64, 1, 1]);
    fails("graph.access", "'b'", line, g);

    let (mut g, a, b) = new();
    let line = line!() + 1;
    g.pass("add", &add)
        .write("a", a)
        .write("b", b)
        .threads([64, 1, 1]);
    fails("graph.access", "'a'", line, g);

    let (mut g, _, b) = new();
    let line = line!() + 1;
    g.pass("add", &add).write("b", b).threads([64, 1, 1]);
    fails("graph.binding", "'a'", line, g);

    let (mut g, a, b) = new();
    let line = line!() + 1;
    g.pass("add", &add)
        .read("c", a)
        .write("b", b)
        .threads([64, 1, 1]);
    fails("graph.binding", "'c'", line, g);

    let (mut g, a, b) = new();
    g.fill(a, 0);
    let line = line!() + 1;
    g.pass("add", &add)
        .read("a", a)
        .write("b", b)
        .threads([0, 1, 1]);
    fails("graph.no_threads", "add", line, g);

    let (mut g, a, _) = new();
    g.fill(a, 0);
    let line = line!() + 1;
    g.pass("add", &add)
        .read("a", a)
        .update("b", a)
        .threads([64, 1, 1]);
    g.read_back(a);
    fails("graph.alias", "stones", line, g);

    // a kind that does not fit is found when the pass is recorded; the runner goes on working after it
    let (mut g, _, b) = new();
    let i = g.temp_image("picture", ImageDesc::new(8, 8, Format::Rgba8));
    g.clear(i, [0.0; 4]);
    let line = line!() + 1;
    g.pass("add", &add)
        .read("a", i)
        .write("b", b)
        .threads([64, 1, 1]);
    g.read_back(b);
    fails("gpu.binding", "'a'", line, g);

    let s = Scene::new(gpu);
    let mut g = Graph::new("bad");
    let (sum, scene) = (
        g.temp_image("sum", ImageDesc::new(8, 8, Format::Rgba32Float)),
        g.accel(&s.scene),
    );
    let line = line!() + 1;
    g.pass("trace", &s.trace)
        .constants("p", &[0u32; 3])
        .read("scene", scene)
        .write("sum", sum)
        .threads([8, 8, 1]);
    g.read_back(sum);
    fails("graph.constants_size", "12", line, g);

    hash_of(&mut r, s.frame(0.0, 1));
}

#[test]
fn an_edit_shows_in_the_next_frame_and_a_broken_one_does_not() {
    let (_one, gpu) = gpu();
    let dir = std::env::temp_dir().join(format!("rendom-reload-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
    write("colour.slang", "static const uint COLOUR = 7;\n");
    write(
        "film.slang",
        "#include \"colour.slang\"\nRWStructuredBuffer<uint> o;\n[shader(\"compute\")] [numthreads(4, 1, 1)] void main(uint3 i : SV_DispatchThreadID) { o[i.x] = COLOUR; }\n",
    );
    write(
        "other.slang",
        "RWStructuredBuffer<uint> o;\n[shader(\"compute\")] [numthreads(4, 1, 1)] void main(uint3 i : SV_DispatchThreadID) { o[i.x] += 100; }\n",
    );
    let mut kernels = Kernels::new(gpu, Compiler::new().cache_dir(None));
    let film = kernels
        .add(ShaderSource::file(dir.join("film.slang")))
        .unwrap();
    let other = kernels
        .add(ShaderSource::file(dir.join("other.slang")))
        .unwrap();
    let mut r = Runner::new(gpu);
    let mut draw = |k: &Kernels| {
        let mut g = Graph::new("live");
        let o = g.temp_buffer("o", 16);
        g.pass("film", k.get(film)).write("o", o).threads([4, 1, 1]);
        g.pass("other", k.get(other))
            .update("o", o)
            .threads([4, 1, 1]);
        let back = g.read_back(o);
        r.run(g).unwrap().values::<u32>(back).unwrap()[0]
    };
    assert_eq!(draw(&kernels), 107);
    assert!(kernels.reload().is_empty());

    write("colour.slang", "static const uint COLOUR = 8;\n");
    let changed = kernels.reload();
    assert_eq!(changed.len(), 1, "only the film depends on it: {changed:?}");
    assert!(changed[0].error.is_none());
    assert_eq!(draw(&kernels), 108);

    write("colour.slang", "\nstatic const uint COLOUR = 9 +;\n");
    let e = kernels.reload().remove(0).error.unwrap();
    let p = e.place.unwrap();
    assert!(p.file.ends_with("colour.slang") && p.line == 2, "{p:?}");
    assert_eq!(kernels.errors().count(), 1);
    assert_eq!(draw(&kernels), 108, "the old picture stays");

    write("colour.slang", "static const uint COLOUR = 9;\n");
    kernels.reload();
    assert_eq!((draw(&kernels), kernels.errors().count()), (109, 0));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn dispatches_may_be_cut_along_every_axis() {
    let (_one, gpu) = gpu();
    let k = kernel(
        r#"
RWStructuredBuffer<uint> o;
[shader("compute")] [numthreads(2, 3, 4)] void main(uint3 i : SV_DispatchThreadID, uint3 g : SV_GroupID) { uint at = i.x + 10 * (i.y + 9 * i.z); o[at] = o[at] * 1000 + at + g.z; }"#,
    );
    let mut r = Runner::new(gpu);
    for size in [[10, 9, 8], [10, 9, 1], [10, 1, 1]] {
        let mut all = vec![];
        for target_ms in [200.0, 0.0001] {
            r.set_pace(Pace {
                target_ms,
                ..Speed::Full.into()
            });
            let mut g = Graph::new("axes");
            let o = g.temp_buffer("o", 10 * 9 * 8 * 4);
            g.fill(o, 0);
            g.pass("axes", &k).update("o", o).threads(size);
            let back = g.read_back(o);
            all.push(r.run(g).unwrap().values::<u32>(back).unwrap());
        }
        assert_eq!(all[0], all[1]);
        assert!(all[0][1] == 1);
    }
}

#[test]
fn gentle_leaves_the_rest_of_the_card_to_others() {
    let (_one, gpu) = gpu();
    let s = Scene::new(gpu);
    let mut r = Runner::new(gpu);
    r.set_pace(Pace {
        target_ms: 1.0,
        share: 0.3,
        ..Speed::Gentle.into()
    });
    let mut shares = vec![];
    for _ in 0..8 {
        let (_, t) = hash_of(&mut r, s.frame(1.0, 60_000));
        shares.push(t.gpu_ms / t.wall_ms);
    }
    shares.sort_by(f64::total_cmp);
    assert!(shares[4] < 0.4, "{shares:?}");
}

#[test]
fn a_readback_has_exactly_the_bytes_of_its_image() {
    let (_one, gpu) = gpu();
    let mut r = Runner::new(gpu);
    let formats = [
        (Format::R8, &[255u8][..]),
        (Format::R16Float, &[0, 0x3C]),
        (Format::Rgba8, &[255; 4]),
        (Format::R32Float, &[0, 0, 0x80, 0x3F]),
        (Format::Rgba16Float, &[0, 0x3C, 0, 0x3C, 0, 0x3C, 0, 0x3C]),
    ];
    // sizes that need the same room follow each other, so that a buffer with old bytes is used again
    for (w, h) in [(4, 4), (1, 1), (3, 1), (3, 3), (5, 5), (7, 1), (101, 101)] {
        for (format, pixel) in formats {
            let desc = ImageDesc::new(w, h, format);
            let mut g = Graph::new("sizes");
            let i = g.temp_image("i", desc);
            g.clear(i, [1.0; 4]);
            let back = g.read_back(i);
            let f = r.run(g).unwrap();
            let bytes = f.bytes(back).unwrap();
            assert_eq!(bytes.len() as u64, desc.bytes(), "{desc:?}");
            assert_eq!(bytes, pixel.repeat((w * h) as usize), "{desc:?}");
        }
    }
}

const LOOP: &str = r#"
RWStructuredBuffer<uint> o;
[shader("compute")] [numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    uint x = id.x;
    for (uint i = 0; i < 30000; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; }
    o[id.x] = x;
}"#;

#[test]
fn a_pass_that_changes_its_size_each_frame_never_stops_the_card() {
    let (_one, gpu) = gpu();
    let k = kernel(LOOP);
    let mut r = Runner::new(gpu);
    let o = gpu.buffer("o", 64 * 4 * 1000, Memory::Device).unwrap();
    let frame = |r: &mut Runner, groups: u32| {
        let mut g = Graph::new("landing");
        let id = g.buffer(&o);
        g.pass("move", &k)
            .write("o", id)
            .threads([64 * groups, 1, 1]);
        r.run(g).unwrap().report
    };
    let first = frame(&mut r, 1000);
    assert!(first.stops > 0, "a pass nobody knows is looked at first");
    let mut known = 0;
    // stones land, and later many start at once
    for (from, step) in [(1000, -9), (110, 8)] {
        let mut stops = 0;
        for i in 0..100 {
            stops += frame(&mut r, (from + step * i) as u32).stops;
            known = known.max(r.known());
        }
        assert_eq!(stops, 0, "full stops in 100 frames from {from} groups on");
    }
    assert!(known <= 8, "{known} sizes remembered");

    // cut into small parts it does not stop either, and draws the same
    r.set_pace(Pace {
        target_ms: 0.05,
        ..Speed::Gentle.into()
    });
    let mut most = 0;
    for groups in 700..720 {
        let report = frame(&mut r, groups);
        assert_eq!(report.stops, 0, "{groups} groups");
        most = most.max(report.submissions);
    }
    assert!(most > 3, "nothing was cut: {most} submissions");
}

#[test]
fn a_size_too_large_for_any_card_is_an_error() {
    let (_one, gpu) = gpu();
    let mut r = Runner::new(gpu);
    let mut g = Graph::new("too large");
    let b = g.temp_buffer("mountain", u64::MAX);
    g.fill(b, 0);
    g.read_back(b);
    let e = r.run(g).err().expect("16 bytes instead of all bytes");
    assert_eq!(e.code, "gpu.out_of_memory");
}
