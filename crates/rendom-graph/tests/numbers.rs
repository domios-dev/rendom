//! A pixel that is no number must reach main memory as one: only then the check of a frame can see it.
use rendom_gpu::*;
use rendom_graph::*;
use rendom_shader::{Compiler, Optimize, ShaderSource};

/// What a pixel is made of, and whether it is an infinity (true) or not a number (false). `p.zero` is 0 and `p.huge`
/// is 3e38, which only the card knows; the literals the compiler and the driver know as well.
const CASES: [(&str, bool); 24] = [
    // provable while compiling
    ("1.0 / 0.0", true),
    ("-1.0 / 0.0", true),
    ("asfloat(0x7f800000u)", true),
    ("3e38 * 10.0", true),
    ("-log(0.0)", true),
    ("exp(1000.0)", true),
    ("rcp(0.0)", true),
    ("float(id.x) + 1.0 / 0.0", true),
    ("asfloat(0x7fc00000u)", false),
    ("0.0 / 0.0", false),
    ("sqrt(-1.0)", false),
    ("log(-1.0)", false),
    ("1.0 / 0.0 - 1.0 / 0.0", false),
    ("float(id.x) * asfloat(0x7fc00000u)", false),
    ("normalize(float3(0.0)).x", false),
    ("(1.0 / 0.0) * 0.0", false),
    // known only at run time
    ("1.0 / p.zero", true),
    ("p.huge * 10.0", true),
    ("-log(p.zero)", true),
    ("p.zero / p.zero", false),
    ("sqrt(p.zero - 1.0)", false),
    ("(1.0 / p.zero) * 0.0", false),
    ("p.huge * 10.0 - p.huge * 10.0", false),
    ("normalize(float3(p.zero)).x", false),
];

/// Pixels 5 and 9 take the case, the others are 0.25; then the value goes through a second kernel, as light goes
/// through the sum of a frame.
fn shader(case: &str) -> String {
    format!(
        r#"
struct P {{ float zero; float huge; }};
ConstantBuffer<P> p;
RWStructuredBuffer<float3> o;
RWTexture2D<float4> picture;
[shader("compute")] [numthreads(16, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {{
    float3 c = float3(0.25);
    if (id.x == 5 || id.x == 9) c = float3(0.5, {case}, 0.75);
    o[id.x] = c;
    picture[id.xy] = float4(c, 1);
}}"#
    )
}

const SUM: &str = r#"
StructuredBuffer<float3> light; RWStructuredBuffer<float3> sum;
[shader("compute")] [numthreads(16, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    float3 total = float3(0.0) + light[id.x];
    sum[id.x] = total / 4.0;
}"#;

#[test]
fn what_is_no_number_arrives_as_no_number() {
    let gpu = Device::new(DeviceOptions {
        validation: true,
        ..Default::default()
    })
    .unwrap();
    let kernel = |text: &str, o: Optimize| {
        let source = ShaderSource::text("numbers.slang", text).optimize(o);
        gpu.kernel(&Compiler::new().compile(&source).unwrap())
            .unwrap()
    };
    let mut r = Runner::new(&gpu);
    let mut wrong = vec![];
    for o in [Optimize::None, Optimize::Default, Optimize::High] {
        let sum = kernel(SUM, o);
        for (case, infinite) in CASES {
            let mut g = Graph::new(case);
            let light = g.temp_buffer("light", 16 * 12);
            let total = g.temp_buffer("total", 16 * 12);
            let picture = g.temp_image("picture", ImageDesc::new(16, 1, Format::Rgba32Float));
            g.fill(light, 0);
            g.clear(picture, [0.0; 4]);
            g.pass("case", &kernel(&shader(case), o))
                .constants("p", &[0.0f32, 3e38])
                .update("o", light)
                .update("picture", picture)
                .threads([16, 1, 1]);
            g.pass("sum", &sum)
                .read("light", light)
                .write("sum", total)
                .threads([16, 1, 1]);
            let (a, b, c) = (g.read_back(light), g.read_back(total), g.read_back(picture));
            let f = r.run(g).unwrap();
            let all = [
                ("buffer", f.values::<[f32; 3]>(a).unwrap()),
                ("sum", f.values::<[f32; 3]>(b).unwrap()),
                (
                    "image",
                    f.values::<[f32; 4]>(c)
                        .unwrap()
                        .iter()
                        .map(|p| [p[0], p[1], p[2]])
                        .collect(),
                ),
            ];
            for (what, pixels) in all {
                let good = |i: usize| match i {
                    5 | 9 if infinite => pixels[i][1].is_infinite(),
                    5 | 9 => pixels[i][1].is_nan(),
                    _ => pixels[i].iter().all(|x| *x > 0.0 && x.is_finite()),
                };
                if !(0..16).all(good) {
                    wrong.push(format!("{o:?} {case}: {what} {:?}", pixels[5]));
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
