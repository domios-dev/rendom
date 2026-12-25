//! The records in Rust against what the shader compiler makes of their Slang declaration.

use rendom_core::{Hit, PieceNow, PieceRest, Ray};
use rendom_shader::{Compiler, Field, ParamKind, ShaderSource};
use std::mem::offset_of;

/// Fields and distance of the elements of a buffer of `name`, as the compiler lays them out.
fn slang(name: &str, change: impl Fn(String) -> String) -> (Vec<Field>, u32) {
    let text = format!(
        "import piece; import hit;\nStructuredBuffer<{name}> records; RWStructuredBuffer<{name}> o;\n\
         [shader(\"compute\")] [numthreads(1, 1, 1)] void main() {{ o[0] = records[0]; }}"
    );
    let mut source = ShaderSource::text("memory.slang", text);
    for file in ["piece.slang", "hit.slang"] {
        let text =
            rendom_shader::read_file(format!("{}/{file}", rendom_core::SLANG_FOLDER)).unwrap();
        source = source.with_file(file, change(String::from_utf8(text.to_vec()).unwrap()));
    }
    let compiler = Compiler::new().include_dir(rendom_core::SLANG_FOLDER);
    let layout = compiler.compile(&source).unwrap().layout;
    let records = layout.param("records").unwrap();
    let ParamKind::Buffer { stride, .. } = records.kind else {
        panic!("{records:?}");
    };
    (records.fields.clone(), stride)
}

/// The same from Rust: the size of a field reaches up to the next one, as there are no gaps.
macro_rules! rust {
    ($type:ident: $($field:ident),+) => {{
        let places = [$((stringify!($field), offset_of!($type, $field))),+];
        let ends = places.iter().skip(1).map(|p| p.1).chain([size_of::<$type>()]);
        let fields = places.iter().zip(ends).map(|((name, at), end)| Field {
            name: (*name).to_owned(),
            offset: *at as u32,
            size: (end - at) as u32,
        });
        (stringify!($type), (fields.collect::<Vec<_>>(), size_of::<$type>() as u32))
    }};
}

#[test]
fn records_agree_field_by_field() {
    let records = [
        rust!(PieceRest: rest_place, id, rest_turn, full_size, object, anchor_place, seed,
            anchor_turn, pattern_offset, group, colour, birth),
        rust!(PieceNow: place, row, turn, size, at_rest),
        rust!(Ray: from, farthest, way, travelled),
        rust!(Hit: place, distance, normal, object, pattern_point, piece, pattern_offset, seed,
            colour, row, turn),
    ];
    for (name, rust) in records {
        assert_eq!(slang(name, |text| text), rust, "{name}");
    }
}

#[test]
fn two_fields_changed_about_are_noticed() {
    // Both are float3, so size and stride stay the same.
    let swap = |text: String| {
        let text = text.replace("float3 rest_place;", "float3 SWAP;");
        let text = text.replace("float3 full_size;", "float3 rest_place;");
        text.replace("float3 SWAP;", "float3 full_size;")
    };
    let (good, bad) = (slang("PieceRest", |text| text), slang("PieceRest", swap));
    assert_eq!(good.1, bad.1);
    assert_ne!(good.0, bad.0);
}
