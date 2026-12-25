//! Named shapes on the card: which function each object has, and with which values.

use crate::world::{World, refused};
use bytemuck::{Pod, Zeroable};
use rendom_gpu::{Buffer, Device, Error, Result};
use rendom_kit::Shape;
use rendom_shader::ShaderSource;
use std::path::Path;

/// The buffers of forms.slang, in the order of [`Forms::buffers`].
pub(crate) const NAMES: [&str; 2] = ["form_rest", "form_values"];
/// In `shape_of`: the rest of the number counts the objects with a named shape.
pub(crate) const FORM: u32 = 3 << 30;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Record {
    kind: u32,
    first: u32,
}

pub(crate) struct Forms {
    pub buffers: [Buffer; 2],
    /// Length of the values of all objects.
    pub values: usize,
}

impl Forms {
    /// For each object its number, and all of them on the card.
    pub fn new(gpu: &Device, world: &World) -> Result<(Vec<Option<u32>>, Option<Self>)> {
        let (mut records, mut values): (Vec<Record>, Vec<f32>) = (Vec::new(), Vec::new());
        let mut of = Vec::new();
        for (object, pieces) in world.pieces.iter().enumerate() {
            let Some(form) = pieces.shapes.form else {
                of.push(None);
                continue;
            };
            let kind = world.forms.get(form.kind);
            if kind.is_none_or(|kind| kind.shape.values.len() != form.values.len()) {
                return refused(
                    "geometry.form",
                    format!("object {object} has a shape the world does not know, or another number of values"),
                    "Count `Form::kind` in the order of World::forms; take the values from Shape::values_of.",
                );
            }
            of.push(Some(records.len() as u32));
            records.push(Record {
                kind: form.kind as u32,
                first: values.len() as u32,
            });
            values.extend(form.values);
        }
        if records.is_empty() {
            return Ok((of, None));
        }
        let count = values.len();
        // a buffer cannot be empty
        values.resize(count.max(1), 0.0);
        let buffers = [
            gpu.upload("objects with a named shape", &records)?,
            gpu.upload("values of shapes", &values)?,
        ];
        let forms = Self {
            buffers,
            values: count,
        };
        Ok((of, Some(forms)))
    }
}

/// A kind of shape a world uses.
#[derive(Debug, Clone, PartialEq)]
pub struct FormKind {
    /// Its name and values.
    pub shape: Shape,
    /// Of a film: the full path of its file. `None`: a shape of `rendom-kit`.
    pub file: Option<std::path::PathBuf>,
}

/// Gives the source the module `form_kinds` with `formDistance`. Each shape becomes a module of its own, so that the helpers of
/// one file cannot collide with those of another. Without any kind the source stays as it is.
pub(crate) fn with_forms(mut source: ShaderSource, kinds: &[FormKind]) -> Result<ShaderSource> {
    if kinds.is_empty() {
        return Ok(source);
    }
    for (name, text) in rendom_kit::slang_files() {
        source = source.with_file(&name, text);
    }
    let mut imports = String::new();
    let mut cases = String::new();
    for (number, kind) in kinds.iter().enumerate() {
        let name = kind.shape.name.as_str();
        let include = match &kind.file {
            None => format!("rendom/kit/{name}.slang"),
            Some(file) => {
                let path = std::path::absolute(file).unwrap_or_else(|_| file.clone());
                if !path.is_file() {
                    return Err(Error::new(
                        "geometry.no_shape",
                        format!("the file {} of the shape \"{name}\" is not there", path.display()),
                        "Correct its \"file\" under \"film\": {\"shapes\": ...} in the scene.",
                    ));
                }
                source = source.include_dir(path.parent().unwrap_or(Path::new(".")));
                path.to_string_lossy().replace('\\', "/")
            }
        };
        let kind_type = kind.shape.slang_type();
        let values = kind.shape.values.iter().enumerate();
        let values: String = values
            .map(|(i, knob)| format!(" my.{} = values[first + {i}];", knob.name))
            .collect();
        let text = format!(
            "module form_{name};\n{}#include \"{include}\"\n\
             public float form_{name}_at(float3 place, float3 size, uint seed, StructuredBuffer<float> values, uint first)\n\
             {{ {kind_type} my; my.size = size; my.seed = seed;{values} return {name}(place, my); }}\n",
            kind.shape.slang_struct()
        );
        source = source.with_file(&format!("form_{name}.slang"), text);
        imports += &format!("import form_{name};\n");
        cases += &format!("        case {number}: return form_{name}_at(place, size, seed, values, first);\n");
    }
    let text = format!(
        "module form_kinds;\n{imports}\
         public float formDistance(uint kind, float3 place, float3 size, uint seed, StructuredBuffer<float> values, uint first)\n\
         {{\n    switch (kind)\n    {{\n{cases}        default: return 1.0;\n    }}\n}}\n"
    );
    Ok(source.with_file("form_kinds.slang", text).define("FORMS", 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SLANG_FOLDER, with_field};
    use rendom_shader::Compiler;

    /// The passes with every shape of the kit and one of a film, whose helper has the name of one of the kit, alone and
    /// together with letters and copies. No card is asked.
    #[test]
    fn the_passes_compile_with_every_shape() {
        let folder = std::env::temp_dir().join(format!("rendom_forms_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("bell.slang");
        let text = "float boxAt(float3 p) { return length(p); }\n\
                    float bell(float3 place, BellIn my) { return boxAt(place) - my.lip * my.size.x; }\n";
        std::fs::write(&file, text).unwrap();
        let bell = r#"{"name": "bell", "about": "a bell", "file": "bell.slang", "values": [
            {"name": "lip", "unit": "share", "range": [0, 1], "default": 0.3, "see": "the rim"}]}"#;
        let engine = |shape| FormKind { shape, file: None };
        let mut kinds: Vec<FormKind> = rendom_kit::shapes().into_iter().map(engine).collect();
        kinds.push(FormKind {
            shape: serde_json::from_str(bell).unwrap(),
            file: Some(file),
        });
        let mut compiler = Compiler::new();
        for name in ["trace", "shadow"] {
            for (letters, copies) in [(0, 0), (1, 4)] {
                let source = ShaderSource::file(format!("{SLANG_FOLDER}/{name}.slang"));
                let source = with_field(source, None).unwrap();
                let source = source.define("SHAPES", 1).define("LETTERS", letters);
                let source = source.define("COPY_BITS", copies);
                let source = with_forms(source, &kinds).unwrap();
                if let Err(error) = compiler.compile(&source) {
                    panic!("{name}, letters {letters}, copies {copies}: {error:?}");
                }
            }
        }
        std::fs::remove_dir_all(folder).unwrap();
    }
}
