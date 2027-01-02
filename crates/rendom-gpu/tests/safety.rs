//! No safe call can harm memory, and a call that fails changes nothing. On the real card with the validation layer: it
//! must stay silent whatever is asked for.
use rendom_gpu::*;
use rendom_shader::{Compiler, ShaderSource};
use std::sync::{LazyLock, Mutex, MutexGuard};

static GPU: LazyLock<Device> = LazyLock::new(|| {
    Device::new(DeviceOptions {
        validation: true,
        ..Default::default()
    })
    .unwrap()
});
static ONE: Mutex<()> = Mutex::new(());

/// One test at a time, so that a complaint belongs to the test that finds it.
fn gpu() -> (MutexGuard<'static, ()>, &'static Device) {
    (ONE.lock().unwrap_or_else(|e| e.into_inner()), &GPU)
}

fn kernel(text: &str) -> Result<Kernel> {
    GPU.kernel(&Compiler::new().compile(&ShaderSource::text("test.slang", text))?)
}

fn run(work: impl FnOnce(&mut Commands) -> Result<()>) {
    let mut c = GPU.commands().unwrap();
    work(&mut c).unwrap();
    let s = GPU.submit(c).unwrap();
    GPU.wait(&s, "test").unwrap();
    GPU.check().unwrap();
}

fn code<T>(r: Result<T>) -> &'static str {
    r.err().map_or("no error", |e| {
        assert!(!e.next_step.is_empty());
        e.code
    })
}

#[test]
fn no_offset_and_no_size_leads_outside() {
    let (_one, gpu) = gpu();
    let up = gpu.buffer("up", 64, Memory::Upload).unwrap();
    let on_card = gpu.buffer("on card", 64, Memory::Device).unwrap();
    let mut c = gpu.commands().unwrap();
    for at in [u64::MAX, u64::MAX - 3, u64::MAX - 7, 1 << 63, 65, 64, 61] {
        assert_eq!(code(up.write(at, &[1u8; 4])), "gpu.buffer_write", "{at}");
        assert_eq!(
            code(c.upload(&on_card, at, &[1u8; 4])),
            "gpu.buffer_write",
            "{at}"
        );
    }
    for at in [u64::MAX, u64::MAX - 3, u64::MAX - 7, 1 << 63, 64, 60, 2, 1] {
        assert_eq!(code(c.mark(&on_card, at, 1)), "gpu.buffer_write", "{at}");
    }
    assert_eq!(code(c.copy_buffer(&on_card, &on_card)), "gpu.copy_self");
    assert_eq!(
        code(c.copy_buffer(&on_card, &on_card.clone())),
        "gpu.copy_self"
    );
    for size in [u64::MAX, u64::MAX - 14, u64::MAX - 15, 1 << 63] {
        let r = gpu.buffer("x", size, Memory::Device);
        assert_eq!(code(r), "gpu.out_of_memory", "{size}");
    }

    // the last places that are allowed, and the list is still good
    up.write(60, &[1u8; 4]).unwrap();
    up.write(64, &[0u8; 0]).unwrap();
    c.upload(&on_card, 60, &[7u8; 4]).unwrap();
    c.mark(&on_card, 48, u64::MAX).unwrap();
    let back = gpu.buffer("back", 64, Memory::Readback).unwrap();
    c.copy_buffer(&on_card, &back).unwrap();
    let s = gpu.submit(c).unwrap();
    gpu.wait(&s, "test").unwrap();
    let back = back.read().unwrap();
    assert_eq!((&back[48..56], &back[60..]), (&[255; 8][..], &[7; 4][..]));
    gpu.check().unwrap();
}

#[test]
fn threads_and_the_card_never_meet_in_the_same_memory() {
    let (_one, gpu) = gpu();
    // two threads write all of one buffer: at the end it holds what one of them wrote, not a mixture
    let up = gpu.buffer("shared", 1 << 20, Memory::Upload).unwrap();
    let back = gpu.buffer("back", 1 << 20, Memory::Readback).unwrap();
    for _ in 0..20 {
        std::thread::scope(|s| {
            for value in [1u8, 2, 3, 4] {
                let up = up.clone();
                s.spawn(move || up.write(0, &vec![value; 1 << 20]).unwrap());
            }
        });
        run(|c| c.copy_buffer(&up, &back));
        let b = back.read().unwrap();
        assert!(b.iter().all(|x| *x == b[0]), "a mixture of two writes");
    }

    // while a list uses a buffer it is closed from here
    let mut c = gpu.commands().unwrap();
    c.copy_buffer(&up, &back).unwrap();
    assert_eq!(code(up.write(0, &[9u8])), "gpu.buffer_busy");
    assert_eq!(code(back.read()), "gpu.buffer_busy");
    let s = gpu.submit(c).unwrap();
    gpu.wait(&s, "test").unwrap();
    up.write(0, &[9u8]).unwrap();

    // while it is read here, the card may read it too, but not write
    let bytes = back.read().unwrap();
    let before = bytes.to_vec();
    let mut c = gpu.commands().unwrap();
    assert_eq!(code(c.fill(&back, 0)), "gpu.buffer_busy");
    assert_eq!(code(c.mark(&back, 0, 0)), "gpu.buffer_busy");
    assert_eq!(code(c.upload(&back, 0, &[0; 4])), "gpu.buffer_busy");
    assert_eq!(code(c.copy_buffer(&up, &back)), "gpu.buffer_busy");
    let other = gpu.buffer("other", 1 << 20, Memory::Device).unwrap();
    c.copy_buffer(&back, &other).unwrap();
    let s = gpu.submit(c).unwrap();
    gpu.wait(&s, "test").unwrap();
    assert!(bytes[..] == before);
    drop(bytes);
    run(|c| c.fill(&back, 0));
    assert_eq!(back.read().unwrap()[0], 0);

    // a list that is dropped lets go of everything
    let mut c = gpu.commands().unwrap();
    c.copy_buffer(&up, &back).unwrap();
    drop(c);
    up.write(0, &[9u8]).unwrap();
    back.read().unwrap();
}

const TWO: &str = "struct P { uint a; }; ConstantBuffer<P> p; RWTexture2D<float4> image; RWStructuredBuffer<uint> o;
[shader(\"compute\")] [numthreads(4, 1, 1)] void main(uint3 i : SV_DispatchThreadID) { image[i.xy] = p.a; o[i.x] = p.a + i.x; }";

#[test]
fn a_failed_dispatch_leaves_everything_as_it_was() {
    let (_one, gpu) = gpu();
    let k = kernel(TWO).unwrap();
    let one = Binding::Constants([1, 0, 0, 0].into());
    // each fails later than the image, which is touched first
    type Wrong = fn(&Buffer) -> Vec<(&'static str, Binding)>;
    let wrong: [(&str, Wrong); 4] = [
        ("gpu.binding", |_| vec![]),
        ("gpu.binding", |_| {
            vec![("o", Binding::Sampler(Filter::Linear))]
        }),
        ("gpu.binding", |b| {
            vec![
                ("o", Binding::Buffer(b.clone())),
                ("more", Binding::Buffer(b.clone())),
            ]
        }),
        ("gpu.constants_size", |b| {
            vec![
                ("o", Binding::Buffer(b.clone())),
                ("p", Binding::Constants([1, 0].into())),
            ]
        }),
    ];
    for hand_in in [true, false] {
        for (expected, more) in wrong {
            let image = gpu
                .image("fresh", ImageDesc::new(4, 1, Format::Rgba32Float))
                .unwrap();
            let b = gpu.buffer("o", 16, Memory::Device).unwrap();
            let mut c = gpu.commands().unwrap();
            let mut bindings = vec![("image", Binding::Image(image.clone()))];
            bindings.extend(more(&b));
            if !bindings.iter().any(|(n, _)| *n == "p") {
                bindings.push(("p", one.clone()));
            }
            assert_eq!(code(c.dispatch(&k, &bindings, [0; 3], [1; 3])), expected);
            assert!(!image.is_filled() && !b.is_filled());
            if hand_in {
                gpu.submit(c).unwrap();
            } else {
                drop(c);
            }
            works(gpu, &k, &one, &image, &b);
        }
    }
}

/// The kernel runs and what it wrote arrives.
fn works(gpu: &Device, k: &Kernel, one: &Binding, image: &Image, b: &Buffer) {
    let pixels = gpu.buffer("pixels", 64, Memory::Readback).unwrap();
    let back = gpu.buffer("back", 16, Memory::Readback).unwrap();
    run(|c| {
        let all = [
            ("image", Binding::Image(image.clone())),
            ("o", Binding::Buffer(b.clone())),
            ("p", one.clone()),
        ];
        c.dispatch(k, &all, [0; 3], [1; 3])?;
        c.copy_image_to_buffer(image, &pixels)?;
        c.copy_buffer(b, &back)
    });
    let bytes = back.read().unwrap();
    let numbers: &[u32] = bytemuck::cast_slice(&bytes);
    assert_eq!(numbers, [1, 2, 3, 4]);
    let bytes = pixels.read().unwrap();
    let numbers: &[f32] = bytemuck::cast_slice(&bytes);
    assert_eq!(numbers, [1.0; 16]);
}

#[test]
fn a_list_that_is_dropped_never_happened() {
    let (_one, gpu) = gpu();
    let k = kernel(TWO).unwrap();
    let one = Binding::Constants([1, 0, 0, 0].into());
    let image = gpu
        .image("fresh", ImageDesc::new(4, 1, Format::Rgba32Float))
        .unwrap();
    // a real write by a copy, then a good dispatch that is never handed in, then the next use
    let b = gpu.upload("o", &[0u32; 4]).unwrap();
    let mut c = gpu.commands().unwrap();
    let all = [
        ("image", Binding::Image(image.clone())),
        ("o", Binding::Buffer(b.clone())),
        ("p", one.clone()),
    ];
    c.dispatch(&k, &all, [0; 3], [1; 3]).unwrap();
    drop(c);
    assert!(!image.is_filled(), "nobody wrote into it");
    works(gpu, &k, &one, &image, &b);
}

#[test]
fn a_refused_buffer_leaves_a_list_that_goes_on() {
    let (_one, gpu) = gpu();
    let b = gpu.buffer("b", 4 << 20, Memory::Device).unwrap();
    let mut c = gpu.commands().unwrap();
    gpu.inject(Fault::RefuseAllocation);
    // large enough to need room of its own
    let bytes = vec![5u8; 4 << 20];
    assert_eq!(code(c.upload(&b, 0, &bytes)), "gpu.out_of_memory");
    assert!(!b.is_filled());
    c.upload(&b, 0, &bytes).unwrap();
    let back = gpu.buffer("back", 4 << 20, Memory::Readback).unwrap();
    c.copy_buffer(&b, &back).unwrap();
    let s = gpu.submit(c).unwrap();
    gpu.wait(&s, "test").unwrap();
    assert!(back.read().unwrap().iter().all(|x| *x == 5));
    gpu.check().unwrap();
}

#[test]
fn push_constants_of_every_size_arrive() {
    let (_one, gpu) = gpu();
    let back = gpu.buffer("back", 16, Memory::Readback).unwrap();
    for n in 1..=9u8 {
        let k = kernel(&format!(
            "struct P {{ uint8_t a[{n}]; }}; [[vk::push_constant]] ConstantBuffer<P> p; RWStructuredBuffer<uint> o;
[shader(\"compute\")] [numthreads(1, 1, 1)] void main() {{ uint sum = 0; for (uint i = 0; i < {n}; i++) sum = sum * 3 + p.a[i]; o[0] = sum; }}"
        ))
        .unwrap();
        let bytes: Vec<u8> = (1..=n).collect();
        // also written by a shader straight into main memory
        run(|c| {
            let all = [
                ("p", Binding::Constants(bytes[..].into())),
                ("o", Binding::Buffer(back.clone())),
            ];
            c.dispatch(&k, &all, [0; 3], [1; 3])
        });
        let sum = bytes.iter().fold(0u32, |s, b| s * 3 + *b as u32);
        assert_eq!(back.read().unwrap()[..4], sum.to_le_bytes(), "{n} bytes");
    }
    let large = kernel(
        "struct P { uint a[2000]; }; [[vk::push_constant]] ConstantBuffer<P> p; RWStructuredBuffer<uint> o;
[shader(\"compute\")] [numthreads(1, 1, 1)] void main(uint3 i : SV_DispatchThreadID) { o[0] = p.a[i.x]; }",
    );
    assert_eq!(code(large), "gpu.constants_size");
    gpu.check().unwrap();
}

/// The file with what the driver made of a shader may be cut, empty or changed: that costs time and nothing else.
#[test]
fn a_damaged_pipeline_file_is_made_anew() {
    let (_one, _) = gpu();
    let text = "RWStructuredBuffer<float> o;\n[shader(\"compute\")] [numthreads(1, 1, 1)]\nvoid main(uint3 i : SV_DispatchThreadID) { o[i.x] = sin(o[i.x] * 0.8125); }\n";
    let name = format!("{}.pipe", kernel(text).unwrap().hash());
    let folders = std::fs::read_dir(rendom_shader::default_cache_dir().join("pipelines")).unwrap();
    // one folder for each driver that was ever here; the newest file is ours
    let files = folders.map(|folder| folder.unwrap().path().join(&name));
    let file = files
        .filter(|file| file.is_file())
        .max_by_key(|file| std::fs::metadata(file).unwrap().modified().unwrap())
        .unwrap();
    let good = std::fs::read(&file).unwrap();
    assert!(good.len() > 64);
    assert!(kernel(text).unwrap().from_cache());
    let mut changed = good.clone();
    changed[good.len() / 2] ^= 1;
    for bad in [&good[..good.len() - 1], &good[..20], &[], &good[64..], &changed] {
        std::fs::write(&file, bad).unwrap();
        kernel(text).unwrap();
        assert!(std::fs::read(&file).unwrap() == good, "{} bytes", bad.len());
    }
    GPU.check().unwrap();
}

/// Large tables of constants lie in a buffer that the kernel brings along, bit for bit as they were written, and small
/// ones stay in the program.
#[test]
fn a_large_table_of_a_shader_is_read_from_a_buffer() {
    let (_one, gpu) = gpu();
    let compile = |text: &str| Compiler::new().compile(&ShaderSource::text("test.slang", text)).unwrap();
    // one row: float3, uint[2], int, float2, uint4, float
    let row = |n: u32| -> [u32; 13] {
        let f = |v: f32| v.to_bits();
        let odd = [f(-0.0), 1, f(f32::MAX), f(0.1)][n as usize % 4];
        let x = n as f32;
        [f(x * 0.37), odd, f(-x), n * 7919, !n, (n as i32 - 50) as u32, f(x + 0.125), odd, n, n ^ 77, n << 20, 3 * n, f(x / 7.0)]
    };
    let float = |bits: u32| match bits {
        1 => "1.4e-45".into(), // the smallest there is
        _ => format!("{:?}", f32::from_bits(bits)),
    };
    let rows: Vec<_> = (0..100).map(row).collect();
    let write = |each: &dyn Fn(&[u32; 13]) -> String| rows.iter().map(each).collect::<Vec<_>>().join(",");
    let of_struct = write(&|r| {
        format!("{{ {{ {}, {}, {} }}, {{ {}u, {}u }}, {}, {{ {}, {} }} }}", float(r[0]), float(r[1]), float(r[2]), r[3], r[4], r[5] as i32, float(r[6]), float(r[7]))
    });
    let of_four = write(&|r| format!("uint4({}, {}, {}, {})", r[8], r[9], r[10], r[11]));
    let of_one = write(&|r| float(r[12])) + "," + &vec!["0.0"; 200].join(",");
    let text = format!(
        "struct Row {{ float3 a; uint b[2]; int c; float2 d; }};
static const Row ROWS[100] = {{ {of_struct} }};
static const uint4 FOUR[100] = {{ {of_four} }};
static const float ONE[300] = {{ {of_one} }};
static const uint SMALL[4] = {{ 5, 6, 7, 8 }};
StructuredBuffer<uint> from; RWStructuredBuffer<uint> o;
Row whole(uint i) {{ return ROWS[i]; }}
uint4 four(uint i) {{ return FOUR[i]; }}
[shader(\"compute\")] [numthreads(100, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {{
    uint i = from[id.x], at = 16 * id.x;
    Row row = whole(i);
    o[at] = asuint(row.a.x); o[at + 1] = asuint(row.a.y); o[at + 2] = asuint(row.a.z);
    o[at + 5] = asuint(row.c); o[at + 6] = asuint(row.d.x); o[at + 7] = asuint(row.d.y);
    [loop] for (uint k = 0; k < 2; k++) {{ o[at + 3 + k] = ROWS[i].b[k]; o[at + 8 + k] = four(i)[k]; o[at + 10 + k] = FOUR[i][k + 2]; }}
    o[at + 12] = asuint(ONE[i]); o[at + 13] = asuint(ONE[i + 100]); o[at + 14] = SMALL[i % 4]; o[at + 15] = 9;
}}"
    );
    let shader = compile(&text);
    let tables = shader.tables.as_ref().unwrap();
    assert_eq!(tables.words.len(), 100 * 8 + 100 * 4 + 300);
    assert_eq!(shader.layout.params.len(), 2, "the tables are no input");
    // the program itself is short now
    let bytes = shader.binary(gpu.target()).unwrap().len();
    assert!(bytes < 8000, "{bytes}");

    let order: Vec<u32> = (0..100).map(|n| n * 37 % 100).collect();
    let from = gpu.upload("order", &order).unwrap();
    let (to, back) = (gpu.buffer("to", 6400, Memory::Device).unwrap(), gpu.buffer("back", 6400, Memory::Readback).unwrap());
    let kernel = gpu.kernel(&shader).unwrap();
    run(|c| {
        c.dispatch(&kernel, &[("from", Binding::Buffer(from.clone())), ("o", Binding::Buffer(to.clone()))], [0; 3], [1; 3])?;
        c.copy_buffer(&to, &back)
    });
    let read = back.read().unwrap();
    for (n, got) in read.chunks(64).enumerate() {
        let got: Vec<u32> = got.as_chunks().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        let want = [&rows[order[n] as usize][..], &[0, 5 + order[n] % 4, 9]].concat();
        assert_eq!(got, want, "row {}", order[n]);
    }

    // another number in a table is another shader, though the program does not hold the numbers any more
    let other = compile(&text.replacen("uint4(0, 77,", "uint4(0, 78,", 1));
    assert!(other.tables != shader.tables && other.hash != shader.hash);
    let small = compile("static const uint T[4] = { 5, 6, 7, 8 }; RWStructuredBuffer<uint> o;\n[shader(\"compute\")] [numthreads(1, 1, 1)] void main(uint3 i : SV_DispatchThreadID) { o[i.x] = T[i.x & 3]; }");
    assert!(small.tables.is_none());
}

/// A `static` without a first value is 0 and not what another shader left in the register.
#[test]
fn a_static_without_a_first_value_is_zero() {
    let (_one, gpu) = gpu();
    let make = |first: &str| {
        kernel(&format!(
            "struct Kept {{ float4 a, b, c, d, e, f, g, h; }};
static Kept kept{first}; RWStructuredBuffer<float> o;
void take(uint i) {{
    kept.a += float4(i, 1, 2, 3); kept.b += kept.a; kept.c += kept.b; kept.d += kept.c;
    kept.e += kept.d; kept.f += kept.e; kept.g += kept.f; kept.h += kept.g;
}}
[shader(\"compute\")] [numthreads(64, 1, 1)] void main(uint3 i : SV_DispatchThreadID) {{
    if (o[i.x] > 0) take(i.x);
    float4 sum = abs(kept.a) + abs(kept.b) + abs(kept.c) + abs(kept.d) + abs(kept.e) + abs(kept.f) + abs(kept.g) + abs(kept.h);
    o[i.x] = dot(sum, 1);
}}"
        ))
        .unwrap()
    };
    let (to, back) = (gpu.buffer("to", 1 << 16, Memory::Device).unwrap(), gpu.buffer("back", 1 << 16, Memory::Readback).unwrap());
    let loud = kernel("RWStructuredBuffer<float> o; [shader(\"compute\")] [numthreads(64, 1, 1)] void main(uint3 i : SV_DispatchThreadID) { float4 a[24]; for (uint k = 0; k < 24; k++) a[k] = o[i.x + k] + k + 5; for (uint r = 0; r < 9; r++) for (uint k = 0; k < 24; k++) a[k] += a[(k + i.x) % 24]; float s = 0; for (uint k = 0; k < 24; k++) s += dot(a[k], 1); o[i.x] = s; }").unwrap();
    let kernel = make("");
    for _ in 0..20 {
        run(|c| {
            let o = [("o", Binding::Buffer(to.clone()))];
            c.dispatch(&loud, &o, [0; 3], [200, 1, 1])?;
            c.fill(&to, 0)?;
            c.dispatch(&kernel, &o, [0; 3], [256, 1, 1])?;
            c.copy_buffer(&to, &back)
        });
        let read = back.read().unwrap();
        assert!(read.iter().all(|b| *b == 0), "{:?}", &read[..64]);
    }
}
