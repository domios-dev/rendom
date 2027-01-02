//! What does one changed line in a film's shader cost, and which way of cutting the shader makes it cheaper?
//! Nothing is drawn: only Slang and the driver work. Every measurement compiles a text nobody has seen before.
//!
//! `cargo run --release -p rendom-gpu --example reload_cost -- 5 26` (repeats, looks)
use rendom_gpu::{Device, DeviceOptions, Result};
use rendom_shader::{Compiler, Optimize, ShaderSource};
use std::fmt::Write;

const NOISE: &str = r#"
float hash(float3 p) { p = frac(p * 0.3183 + 0.1); p *= 17.0; return frac(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(float3 x) {
    float3 i = floor(x), f = frac(x); f = f * f * (3.0 - 2.0 * f);
    return lerp(lerp(lerp(hash(i), hash(i + float3(1,0,0)), f.x), lerp(hash(i + float3(0,1,0)), hash(i + float3(1,1,0)), f.x), f.y),
                lerp(lerp(hash(i + float3(0,0,1)), hash(i + float3(1,0,1)), f.x), lerp(hash(i + float3(0,1,1)), hash(i + float3(1,1,1)), f.x), f.y), f.z);
}
struct Point { float3 place; uint material; float3 normal; float distance; };
"#;

/// One material: noise, seams, a loop, a branch. All differ in their numbers.
fn look(i: usize, line: u64, attribute: &str) -> String {
    let n = |k: usize| 0.2 + ((i * 37 + k * 61) % 97) as f32 * 0.031;
    format!(
        "{attribute}float3 look{i}(float3 p, float3 n) {{
    float edit = {line}.0e-6;
    float a = noise(p * {:.3} + edit), b = noise(p.zxy * {:.3} + a);
    float3 q = p + {:.3} * float3(a, b, a * b);
    float seam = smoothstep(0.02, 0.12, abs(frac(length(q.xz) * {:.3} + b) - 0.5));
    float3 c = lerp(float3({:.3}, 0.4, 0.3), float3(0.1, {:.3}, 0.2), a * seam);
    for (int k = 0; k < {}; k++) {{ q = q * {:.3} + float3(b, a, seam); c += 0.03 * sin(q.yzx * {:.3} + c) * noise(q); }}
    if (n.y > {:.3}) c *= 0.8 + 0.4 * noise(q * 1.7); else c = lerp(c, c.zxy, b * 0.2);
    return max(c + pow(saturate(dot(n, normalize(q + 0.01))), 9.0) * 0.05, 0.0);
}}\n",
        n(0) * 4.0, n(1) * 3.0, n(2), n(3) * 5.0, n(4) * 0.2, n(5) * 0.2, 2 + i % 4, 1.0 + n(6) * 0.3, n(7) * 3.0, n(8) * 0.2
    )
}

fn looks(count: usize, line: u64, attribute: &str) -> String {
    let mut s = String::new();
    for i in 0..count {
        // the edit is in one of them
        s += &look(i, if i == count / 2 { line } else { 1 }, attribute);
    }
    s += "float3 anyLook(Point p) {\n  switch (p.material) {\n";
    for i in 0..count {
        let _ = writeln!(s, "    case {i}: return look{i}(p.place, p.normal);");
    }
    s + "  }\n  return 0.0;\n}\n"
}

/// The engine's part: march a rock, ask the boxes, two bounces with shadows.
const ENGINE: &str = r#"
RaytracingAccelerationStructure scene;
RWStructuredBuffer<float4> sum;
float rock(float3 p) { float h = 0.0, a = 1.0; for (int i = 0; i < 5; i++) { h += a * noise(p); p = p * 2.03 + 1.7; a *= 0.5; } return p.y * 0.01 - h; }
bool hit(float3 o, float3 d, inout Point p, uint flags) {
    RayDesc r = { o, 0.001, d, 1e4 };
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q; q.TraceRayInline(scene, flags, 255, r); q.Proceed();
    float far = q.CommittedStatus() == COMMITTED_NOTHING ? 200.0 : q.CommittedRayT(), t = 0.01;
    p.material = q.CommittedInstanceID() % LOOKS;
    for (int i = 0; i < 160 && t < far; i++) { float h = rock(o + d * t); if (h < 0.001) { p.material = 0; break; } t += h * 0.6; }
    p.place = o + d * min(t, far); p.distance = min(t, far);
    float2 e = float2(0.001, 0);
    p.normal = normalize(float3(rock(p.place + e.xyy) - rock(p.place - e.xyy), rock(p.place + e.yxy) - rock(p.place - e.yxy), rock(p.place + e.yyx) - rock(p.place - e.yyx)));
    return p.distance < 199.0;
}
"#;

const WHOLE_MAIN: &str = r#"
[shader("compute")] [numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) {
    float3 o = float3(id.xy * 0.01, -5), d = normalize(float3(0.1, -0.1, 1)), c = 0.0, w = 1.0;
    for (int bounce = 0; bounce < 2; bounce++) {
        Point p, s;
        if (!hit(o, d, p, RAY_FLAG_NONE)) break;
        w *= anyLook(p);
        if (!hit(p.place, normalize(float3(1, 2, 0.5)), s, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH)) c += w;
        o = p.place; d = reflect(d, p.normal);
    }
    sum[id.x + id.y * 1080] += float4(c, 1);
}"#;

/// The film's part alone: a list of points in, colours out.
const LOOK_MAIN: &str = r#"
StructuredBuffer<Point> points; RWStructuredBuffer<float4> colours;
[shader("compute")] [numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { colours[id.x] = float4(LOOK, 1); }"#;

fn main() -> Result<()> {
    let mut a = std::env::args()
        .skip(1)
        .map(|v| v.parse::<usize>().expect("numbers: repeats, looks"));
    let (repeats, count) = (a.next().unwrap_or(5), a.next().unwrap_or(26));
    let gpu = Device::new(DeviceOptions {
        cache: None,
        ..Default::default()
    })?;
    let compiler = Compiler::new().cache_dir(None);
    let mut line = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
        % 8_000_000; // every one another f32
    // Slang's library is opened once for a process; keep that out of the numbers
    compiler.compile(&ShaderSource::text("warm.slang", "RWStructuredBuffer<uint> o; [shader(\"compute\")] [numthreads(1, 1, 1)] void main() { o[0] = 1; }"))?;

    let head = |text: &str| format!("#define LOOKS {count}\n{NOISE}{text}");
    let all = |line, attribute: &str| looks(count, line, attribute);
    let part = |line| {
        // a quarter of the looks: what a film gets with four look files
        looks(count.div_ceil(4), line, "")
    };
    let text = |which: usize, line: u64| match which {
        0 | 1 => head(&(all(line, "") + ENGINE + WHOLE_MAIN)),
        2 => head(&(all(line, "[noinline] ") + ENGINE + WHOLE_MAIN)),
        3 => head(&(all(line, "") + &LOOK_MAIN.replace("LOOK", "anyLook(points[id.x])"))),
        4 => head(&(part(line) + &LOOK_MAIN.replace("LOOK", "anyLook(points[id.x])"))),
        5 => head(
            &(look(0, line, "")
                + &LOOK_MAIN.replace("LOOK", "look0(points[id.x].place, points[id.x].normal)")),
        ),
        _ => head(&format!(
            "static const float EDIT = {line}.0e-6;\n{ENGINE}{}",
            WHOLE_MAIN.replace("anyLook(p)", "float3(p.normal.x + EDIT)")
        )),
    };
    let names = [
        "whole: rays, rock and all looks",
        "whole, Slang without optimizer",
        "whole, looks not inlined",
        "all looks in a pass of their own",
        "a quarter of the looks in a pass",
        "one look in a pass",
        "the rest: rays and rock without looks",
    ];
    let mut times = vec![(vec![], vec![], 0); names.len()];
    for _ in 0..repeats {
        for (i, t) in times.iter_mut().enumerate() {
            line += 1;
            let o = if i == 1 {
                Optimize::None
            } else {
                Optimize::Default
            };
            let s =
                compiler.compile(&ShaderSource::text("film.slang", text(i, line)).optimize(o))?;
            let k = gpu.kernel(&s)?;
            t.0.push(s.time.as_secs_f64() * 1e3);
            t.1.push(k.time().as_secs_f64() * 1e3);
            t.2 = s.binary(gpu.target())?.len();
        }
    }
    println!(
        "{count} looks, {} lines in the whole, {repeats} repeats, median (max) in ms",
        text(0, 1).lines().count()
    );
    println!("| shader | Slang | driver | together | Binary bytes |\n|---|---|---|---|---|");
    for (name, (slang, driver, bytes)) in names.iter().zip(times) {
        let sum: Vec<f64> = slang.iter().zip(&driver).map(|(a, b)| a + b).collect();
        let show = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            format!("{:.0} ({:.0})", v[v.len() / 2], v[v.len() - 1])
        };
        println!(
            "| {name} | {} | {} | {} | {bytes} |",
            show(slang),
            show(driver),
            show(sum)
        );
    }
    Ok(())
}
