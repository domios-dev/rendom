//! Without a graphics card: lines in errors, the cache, and what an edit touches.
use rendom_shader::*;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

struct Film(PathBuf);

impl Film {
    /// A film shader with its own include, and one that stands alone.
    fn new() -> Film {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "rendom-shader-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(dir.join("look")).unwrap();
        let f = Film(dir);
        f.write("film.slang", MAIN);
        f.write("look/stone.slang", STONE);
        f.write("alone.slang", "RWStructuredBuffer<float> o;\n[shader(\"compute\")] [numthreads(1, 1, 1)]\nvoid main(uint3 i : SV_DispatchThreadID) { o[i.x] = 1.0; }\n");
        f
    }
    fn write(&self, name: &str, text: &str) {
        fs::write(self.0.join(name), text).unwrap();
    }
    fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().replace('\\', "/")
    }
    fn source(&self, name: &str) -> ShaderSource {
        ShaderSource::file(self.0.join(name))
    }
    fn compiler(&self) -> Compiler {
        Compiler::new().cache_dir(Some(self.0.join("cache")))
    }
}
impl Drop for Film {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).ok();
    }
}

const MAIN: &str = r#"#include "look/stone.slang"
struct Params { uint2 size; float3 sun; float time; uint64_t address; };
[[vk::push_constant]] ConstantBuffer<Params> params;
ConstantBuffer<Params> more;
StructuredBuffer<float4> stones;
RWTexture2D<float4> picture;
Texture2D<float4> before;
SamplerState smooth;
RaytracingAccelerationStructure scene;
[shader("compute")] [numthreads(8, 4, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    float3 colour = stone(params.time) * params.sun;
    picture[id.xy] = float4(colour, 1) + stones[id.x] + more.time + before.SampleLevel(smooth, float2(0.5), 0);
}
"#;

const STONE: &str = "// the look of stone\nfloat3 stone(float t)\n{\n    float seam = frac(t);\n    return float3(seam);\n}\n";

fn place(e: &Error) -> (&str, u32) {
    let p = e.place.as_ref().expect("the error has no place");
    (&p.file, p.line)
}

#[test]
fn errors_name_the_line_of_the_author() {
    let f = Film::new();
    let c = f.compiler();
    c.compile(&f.source("film.slang")).unwrap();

    f.write(
        "film.slang",
        &MAIN.replace("stone(params.time)", "wobble * stone(params.time)"),
    );
    let e = c.compile(&f.source("film.slang")).unwrap_err();
    assert_eq!(
        (e.code, place(&e)),
        ("shader.compile", (f.path("film.slang").as_str(), 13))
    );
    assert!(e.message.contains("wobble"), "{e}");
    let json: serde_json::Value =
        serde_json::from_str(&serde_json::to_string(&e).unwrap()).unwrap();
    assert_eq!(json["place"]["file"], f.path("film.slang"));
    assert_eq!(json["place"]["line"], 13);
    assert_eq!(json["code"], "shader.compile");
    assert!(json["next_step"].as_str().unwrap().contains("line 13"));

    f.write("film.slang", MAIN);
    f.write(
        "look/stone.slang",
        &STONE.replace("frac(t);", "frac(t) + cracks;"),
    );
    let e = c.compile(&f.source("film.slang")).unwrap_err();
    assert_eq!(place(&e), (f.path("look/stone.slang").as_str(), 4));
    let json = serde_json::to_value(&e).unwrap();
    assert_eq!(
        (
            json["place"]["file"].as_str().unwrap(),
            json["place"]["line"].as_u64().unwrap()
        ),
        (f.path("look/stone.slang").as_str(), 4)
    );

    // a mistake of the grammar, where compilers like to point elsewhere
    f.write(
        "look/stone.slang",
        &STONE.replace("return float3(seam);", "return float3(seam;"),
    );
    let e = c.compile(&f.source("film.slang")).unwrap_err();
    assert_eq!(place(&e), (f.path("look/stone.slang").as_str(), 5));
}

#[test]
fn errors_in_generated_code_name_the_file_it_came_from() {
    let f = Film::new();
    let made = format!(
        "static const int TABLE = 3;\n{}{}\n{}{}",
        line_mark(40, "C:/film/castle.toml"),
        "float height() { return towr; }",
        line_mark(1, &f.path("film.slang")),
        MAIN
    );
    let e = f
        .compiler()
        .compile(&ShaderSource::text(&f.path("made.slang"), made))
        .unwrap_err();
    assert_eq!(place(&e), ("C:/film/castle.toml", 40));

    // a generated include, given under a name
    let src = f.source("film.slang").with_file(
        "look/stone.slang",
        "float3 stone(float t)\n{\n  return bad; }\n",
    );
    let e = f.compiler().compile(&src).unwrap_err();
    assert_eq!(place(&e), (f.path("look/stone.slang").as_str(), 3));
}

#[test]
fn missing_files_and_entry_points_are_named() {
    let f = Film::new();
    let c = f.compiler();
    let e = c.compile(&f.source("nothing.slang")).unwrap_err();
    assert_eq!(e.code, "shader.file_missing");
    f.write(
        "film.slang",
        &MAIN.replace("look/stone.slang", "look/wood.slang"),
    );
    let e = c.compile(&f.source("film.slang")).unwrap_err();
    assert_eq!(place(&e), (f.path("film.slang").as_str(), 1));
    let e = c
        .compile(&f.source("alone.slang").entry("shade"))
        .unwrap_err();
    assert!(
        e.message.contains("shade") && !e.next_step.is_empty(),
        "{e}"
    );
}

#[test]
fn the_layout_is_that_of_the_shader() {
    let f = Film::new();
    let s = f.compiler().compile(&f.source("film.slang")).unwrap();
    use ParamKind::*;
    assert_eq!(s.layout.threads, [8, 4, 1]);
    // uint2 + float3 + float + uint64 without gaps, as #[repr(C)] in Rust: 8 + 12 + 4 + 8
    let kinds: Vec<_> = s
        .layout
        .params
        .iter()
        .map(|p| (p.name.as_str(), p.kind))
        .collect();
    assert_eq!(
        kinds,
        [
            ("params", Push { size: 32 }),
            ("more", Constants { size: 32 }),
            (
                "stones",
                Buffer {
                    writable: false,
                    stride: 16
                }
            ),
            ("picture", Image),
            ("before", Texture),
            ("smooth", Sampler),
            ("scene", Accel)
        ]
    );
}

#[test]
fn the_layout_shows_the_fields_of_a_buffer() {
    let f = Film::new();
    // b must lie on 8 bytes, so 4 stay free before it and 4 at the end of each element
    let text = "struct Stone { float3 a; uint64_t b; float c; };\nStructuredBuffer<Stone> stones; ByteAddressBuffer raw; RWStructuredBuffer<float3> o;\n[shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) { o[0] = stones[i.x].a + stones[i.x].c + raw.Load(0); }";
    let source = ShaderSource::text("made.slang", text);
    let first = f.compiler().compile(&source).unwrap();
    let again = f.compiler().compile(&source).unwrap();
    assert!(again.from_cache && again.layout == first.layout);
    let stones = first.layout.param("stones").unwrap();
    let fields: Vec<_> = stones
        .fields
        .iter()
        .map(|f| (f.name.as_str(), f.offset, f.size))
        .collect();
    assert_eq!(fields, [("a", 0, 12), ("b", 16, 8), ("c", 24, 4)]);
    let stride = |name: &str| match first.layout.param(name).unwrap().kind {
        ParamKind::Buffer { stride, .. } => stride,
        other => panic!("{other:?}"),
    };
    assert_eq!((stride("stones"), stride("raw"), stride("o")), (32, 0, 12));

    // the same fields the other way round are seen, though the size stays
    let swapped = text.replace(
        "float3 a; uint64_t b; float c;",
        "float c; uint64_t b; float3 a;",
    );
    let swapped = f
        .compiler()
        .compile(&ShaderSource::text("made.slang", swapped))
        .unwrap();
    assert_ne!(
        swapped.layout.param("stones").unwrap().fields,
        stones.fields
    );
}

#[test]
fn the_cache_knows_what_a_shader_is_made_of() {
    let f = Film::new();
    let (c, film, alone) = (
        f.compiler(),
        f.source("film.slang"),
        f.source("alone.slang"),
    );
    let first = c.compile(&film).unwrap();
    c.compile(&alone).unwrap();
    let again = c.compile(&film).unwrap();
    assert!(!first.from_cache && again.from_cache);
    assert_eq!(
        (first.binary(Target::default()).unwrap(), &first.layout, &first.hash),
        (again.binary(Target::default()).unwrap(), &again.layout, &again.hash)
    );
    assert_eq!(first.files, again.files);

    // the include belongs to one of them only
    f.write(
        "look/stone.slang",
        &STONE.replace("frac(t)", "frac(t * 2.0)"),
    );
    let changed = c.compile(&film).unwrap();
    assert!(!changed.from_cache && changed.hash != first.hash);
    assert!(c.compile(&alone).unwrap().from_cache);

    // back to the old text: that version is still there
    f.write("look/stone.slang", STONE);
    let back = c.compile(&film).unwrap();
    assert!(back.from_cache && back.hash == first.hash);

    // options and entry are part of the key
    assert!(!c.compile(&film.clone().define("X", 1)).unwrap().from_cache);
    assert!(
        !c.compile(&film.clone().optimize(Optimize::High))
            .unwrap()
            .from_cache
    );

    // a file that would now be found first
    fs::create_dir_all(f.0.join("lib/look")).unwrap();
    let with_lib = ShaderSource::text("made.slang", "#include \"look/stone.slang\"\nRWStructuredBuffer<float3> o;\n[shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) { o[0] = stone(1.5); }")
        .include_dir(f.0.join("lib")).include_dir(&f.0);
    let from_film = c.compile(&with_lib).unwrap();
    assert!(c.compile(&with_lib).unwrap().from_cache);
    f.write(
        "lib/look/stone.slang",
        &STONE.replace("frac(t)", "frac(t * 3.0)"),
    );
    let from_lib = c.compile(&with_lib).unwrap();
    assert!(!from_lib.from_cache && from_lib.hash != from_film.hash);

    // a damaged file is not handed out
    let spv = f.0.join("cache").join(format!("{}.spv", first.hash));
    let mut bytes = fs::read(&spv).unwrap();
    bytes[100] ^= 1;
    fs::write(&spv, bytes).unwrap();
    let healed = c.compile(&film).unwrap();
    assert!(!healed.from_cache && healed.hash == first.hash);
    assert!(c.compile(&film).unwrap().from_cache);
}

/// The passes of the engine are the same for every film. A film in another folder finds them compiled, but never one
/// that would look different there.
#[test]
fn another_film_finds_what_the_first_has_compiled() {
    let (one, two) = (Film::new(), Film::new());
    let c = one.compiler();
    // as a pass of the engine: its text comes from the program, and the folder of the film is searched
    let text = "#include \"look/stone.slang\"\nRWStructuredBuffer<float3> o;\n[shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) { o[0] = stone(1.5); }";
    let pass = |film: &Film| ShaderSource::text("<rendom>/any/pass.slang", text).include_dir(&film.0);
    let first = c.compile(&pass(&one)).unwrap();
    let same = c.compile(&pass(&two)).unwrap();
    assert!(!first.from_cache && same.from_cache && same.hash == first.hash);
    // each names its own file, so a change in it is noticed and an error points to it
    assert_eq!(same.files, [two.0.join("look/stone.slang")].map(|p| PathBuf::from(p.to_string_lossy().replace('\\', "/"))));

    two.write("look/stone.slang", &STONE.replace("frac(t)", "frac(t * 2.0)"));
    let own = c.compile(&pass(&two)).unwrap();
    assert!(!own.from_cache && own.hash != first.hash);
    assert!(c.compile(&pass(&one)).unwrap().from_cache);

    // something lies in the second film where the first one had looked in vain
    let lib = |film: &Film| pass(film).include_dir(one.0.join("../rendom-shader-lib"));
    fs::create_dir_all(one.0.join("../rendom-shader-lib/look")).unwrap();
    fs::write(one.0.join("../rendom-shader-lib/look/stone.slang"), STONE).unwrap();
    let three = Film::new();
    fs::remove_file(three.0.join("look/stone.slang")).unwrap();
    let from_lib = c.compile(&lib(&three)).unwrap();
    let shadowed = c.compile(&lib(&two)).unwrap();
    assert!(!from_lib.from_cache && from_lib.hash == first.hash);
    assert_eq!(shadowed.hash, own.hash, "its own stone and not that of the library");
    fs::remove_dir_all(one.0.join("../rendom-shader-lib")).ok();

    // folders in one another have two names for one file: then nothing is shared
    let inner = |film: &Film| pass(film).include_dir(film.0.join("look"));
    let first = c.compile(&inner(&one)).unwrap();
    assert!(!first.from_cache && c.compile(&inner(&one)).unwrap().from_cache);
    let four = Film::new();
    assert!(!c.compile(&inner(&four)).unwrap().from_cache);
}

/// Many scenes put files of their own into one pass of the engine. However many there are, none pushes out another.
#[test]
fn each_film_file_has_a_place_of_its_own() {
    let film = Film::new();
    let c = film.compiler();
    let text = "#include \"film_field.slang\"\nRWStructuredBuffer<float3> o;\n[shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) { o[0] = stone(1.5); }";
    let pass = |file: &str| {
        let own = format!("#include \"{}\"\n", film.path(file));
        ShaderSource::text("<rendom>/any/pass.slang", text).with_file("film_field.slang", own).include_dir(&film.0)
    };
    film.write("look/other.slang", STONE);
    c.compile(&pass("look/stone.slang")).unwrap();
    for n in 0..70 {
        film.write("look/other.slang", &STONE.replace("frac(t)", &format!("frac(t * {n}.5)")));
        assert!(!c.compile(&pass("look/other.slang")).unwrap().from_cache);
    }
    assert!(c.compile(&pass("look/stone.slang")).unwrap().from_cache);
}

/// Eight start with the same new shader at once: one compiles it, seven take it.
#[test]
fn only_one_compiles_what_many_ask_for() {
    let film = Film::new();
    let ask = || film.compiler().compile(&film.source("film.slang")).unwrap().from_cache;
    let kept = std::thread::scope(|s| {
        let all: Vec<_> = (0..8).map(|_| s.spawn(ask)).collect();
        all.into_iter().map(|one| one.join().unwrap()).filter(|kept| *kept).count()
    });
    assert_eq!(kept, 7);
}

#[test]
fn a_broken_edit_keeps_the_last_good_version() {
    let f = Film::new();
    let c = f.compiler();
    let mut film = Watched::new(&c, f.source("film.slang")).unwrap();
    let mut alone = Watched::new(&c, f.source("alone.slang")).unwrap();
    let first = film.shader().hash.clone();
    assert!(film.poll(&c).is_none() && alone.poll(&c).is_none());

    f.write("look/stone.slang", &STONE.replace("frac(t);", "frac(;"));
    assert!(film.poll(&c).unwrap().is_err());
    assert!(alone.poll(&c).is_none());
    assert_eq!(film.shader().hash, first);
    assert_eq!(place(film.error().unwrap()).1, 4);
    assert!(film.poll(&c).is_none(), "the same mistake is reported once");

    f.write(
        "look/stone.slang",
        &STONE.replace("frac(t)", "frac(t * 0.5)"),
    );
    assert!(film.poll(&c).unwrap().is_ok());
    assert!(film.error().is_none() && film.shader().hash != first);

    // an include that is not there yet
    f.write(
        "film.slang",
        &MAIN.replace("look/stone.slang", "look/wood.slang"),
    );
    assert!(film.poll(&c).unwrap().is_err());
    f.write("look/wood.slang", STONE);
    assert!(film.poll(&c).unwrap().is_ok());
}

#[test]
fn only_a_table_that_is_read_place_by_place_leaves_the_program() {
    let f = Film::new();
    let numbers = |n: usize| (0..n).map(|i| format!("{}", i * i + 3)).collect::<Vec<_>>().join(",");
    let tables = |n: usize, body: &str| {
        let numbers = numbers(n);
        let text = format!(
            "static const uint T[{n}] = {{ {numbers} }};\nStructuredBuffer<uint> from; RWStructuredBuffer<uint> o;\n[shader(\"compute\")] [numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) {{ uint at = from[i.x]; {body} }}"
        );
        let shader = f.compiler().compile(&ShaderSource::text("made.slang", text)).unwrap();
        shader.tables.as_ref().map(|t| (t.set, t.binding, t.words.clone()))
    };
    let all: Vec<u32> = (0..256).map(|i| i * i + 3).collect();
    // behind the two inputs of the shader
    assert_eq!(tables(256, "o[i.x] = T[at] + T[at + 1];"), Some((0, 2, all)));
    assert_eq!(tables(255, "o[i.x] = T[at];"), None, "a small one stays");
    assert_eq!(tables(256, "o[i.x] = T[5];"), None, "nothing is left to read");
    // a copy that is written holds other numbers than the table
    assert_eq!(tables(256, "uint t[256] = T; t[at] = 1; o[i.x] = t[at + 1];"), None);
    assert_eq!(tables(256, "uint t[256] = T; if (at > 3) t = { }; o[i.x] = t[at + 1];"), None);
}

#[test]
fn parameter_block_exposes_live_fields_on_vulkan_and_metal() {
    let f = Film::new();
    let text = r#"
#define SHARED_BUFFERS(ONE) \
    ONE(uint, used_a) \
    ONE(uint, unused_b) \
    ONE(uint, used_c)
#define FIELD(T, N) StructuredBuffer<T> N;
#define ALIAS(T, N) static const StructuredBuffer<T> N = shared_args.N;
struct SharedArgs { SHARED_BUFFERS(FIELD) };
ParameterBlock<SharedArgs> shared_args;
SHARED_BUFFERS(ALIAS)
RWStructuredBuffer<uint> out_buf;

[shader("compute")] [numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    out_buf[0] = used_a[0] + used_c[0];
}
"#;
    let source = ShaderSource::text("pb_contract.slang", text);

    let vk = f.compiler().compile(&source).unwrap();
    let vk_names: Vec<_> = vk
        .layout
        .params
        .iter()
        .map(|p| (p.name.as_str(), p.set, p.binding))
        .collect();
    assert!(vk_names.contains(&("used_a", 1, 0)), "{vk_names:?}");
    assert!(vk_names.contains(&("used_c", 1, 2)), "{vk_names:?}");
    assert!(vk_names.contains(&("out_buf", 0, 0)), "{vk_names:?}");
    assert!(
        vk.layout.param("unused_b").is_none(),
        "dead ParameterBlock fields must not appear in Vulkan layout: {vk_names:?}"
    );
    assert!(vk.layout.param("shared_args").is_none());

    let mtl = f
        .compiler()
        .target(rendom_shader::Target::Metal)
        .compile(&source)
        .unwrap();
    // On Metal, `layout.params` exposes the exact same live field names and kinds as Vulkan.
    for live in ["used_a", "used_c", "out_buf"] {
        let vp = vk.layout.param(live).unwrap();
        let mp = mtl
            .layout
            .param(live)
            .unwrap_or_else(|| panic!("Metal layout missing live param '{live}'"));
        assert_eq!(mp.kind, vp.kind, "param '{live}' kind mismatch");
    }
    assert!(
        mtl.layout.param("unused_b").is_none(),
        "dead ParameterBlock fields must not appear in Metal layout"
    );
    assert!(mtl.layout.param("shared_args").is_none());

    // Full packed argument buffer offsets remain intact in `metal_reflection()`.
    let refl: serde_json::Value = serde_json::from_str(mtl.metal_reflection().unwrap()).unwrap();
    let pb = refl["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "shared_args")
        .expect("Metal reflection keeps the full ParameterBlock");
    let offsets: Vec<_> = pb["type"]["elementType"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|field| {
            (
                field["name"].as_str().unwrap(),
                field["binding"]["offset"].as_u64().unwrap(),
                field["binding"]["size"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        offsets,
        [("used_a", 0, 8), ("unused_b", 8, 8), ("used_c", 16, 8)]
    );
    let msl = mtl.metal_source().unwrap();
    assert!(msl.contains("[[buffer(0)]]"), "{msl}");
    assert!(msl.contains("[[buffer(1)]]"), "{msl}");
    assert!(!msl.contains("[[buffer(2)]]"), "{msl}");
}

#[test]
fn parameter_block_refuses_unrepresented_live_inputs_and_duplicate_names() {
    let f = Film::new();
    let cases = [
        (
            "nested struct second member",
            r#"
struct Inner { StructuredBuffer<uint> x; StructuredBuffer<uint> y; };
struct Outer { StructuredBuffer<uint> a; Inner i; StructuredBuffer<uint> b; };
ParameterBlock<Outer> g;
RWStructuredBuffer<uint> o;
[shader("compute")] [numthreads(1, 1, 1)]
void main() { o[0] = g.i.y[0]; }
"#,
        ),
        (
            "nested struct first member",
            r#"
struct Inner { StructuredBuffer<uint> x; StructuredBuffer<uint> y; };
struct Outer { StructuredBuffer<uint> a; Inner i; StructuredBuffer<uint> b; };
ParameterBlock<Outer> g;
RWStructuredBuffer<uint> o;
[shader("compute")] [numthreads(1, 1, 1)]
void main() { o[0] = g.i.x[0]; }
"#,
        ),
        (
            "same name in two blocks",
            r#"
struct A { StructuredBuffer<uint> a; };
struct B { StructuredBuffer<uint> a; };
ParameterBlock<A> g;
ParameterBlock<B> h;
RWStructuredBuffer<uint> o;
[shader("compute")] [numthreads(1, 1, 1)]
void main() { o[0] = g.a[0] - h.a[0]; }
"#,
        ),
        (
            "same name global and block field",
            r#"
struct A { StructuredBuffer<uint> a; };
ParameterBlock<A> g;
StructuredBuffer<uint> a;
RWStructuredBuffer<uint> o;
[shader("compute")] [numthreads(1, 1, 1)]
void main() { o[0] = g.a[0] - a[0]; }
"#,
        ),
    ];
    for target in [rendom_shader::Target::Vulkan, rendom_shader::Target::Metal] {
        for (label, text) in cases {
            let err = f
                .compiler()
                .target(target)
                .compile(&ShaderSource::text("pb_invalid.slang", text))
                .expect_err(&format!("{target:?} {label} must be refused"));
            assert_eq!(err.code, "shader.layout", "{target:?} {label}: {err}");
        }
    }

    // Large static constant table beside a ParameterBlock still compiles cleanly on Vulkan.
    let table_vals = (0..300)
        .map(|i| format!("{}u", i * 7919 % 1009))
        .collect::<Vec<_>>()
        .join(",");
    let with_table = format!(
        "struct A {{ StructuredBuffer<uint> a; StructuredBuffer<uint> b; }};\n\
         ParameterBlock<A> g;\n\
         static const uint T[300] = {{ {table_vals} }};\n\
         RWStructuredBuffer<uint> o;\n\
         [shader(\"compute\")] [numthreads(1, 1, 1)]\n\
         void main(uint3 i : SV_DispatchThreadID) {{ o[0] = g.b[0] + T[i.x]; }}\n"
    );
    let ok = f
        .compiler()
        .compile(&ShaderSource::text("pb_table.slang", with_table))
        .expect("large static table beside ParameterBlock must remain valid");
    assert!(ok.layout.param("b").is_some());
    assert!(ok.layout.param("a").is_none());
    assert!(ok.tables.is_some());
}
