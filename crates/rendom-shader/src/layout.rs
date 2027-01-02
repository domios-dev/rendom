use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;

/// What a shader wants to be given, read from the compiled program.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Layout {
    /// The numbers of `[numthreads(x, y, z)]`.
    pub threads: [u32; 3],
    pub params: Vec<Param>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Param {
    /// The name in the shader. Passes bind by this name.
    pub name: String,
    pub set: u32,
    pub binding: u32,
    pub kind: ParamKind,
    /// The fields of the structure in a buffer or in constants, in their order in memory. Empty
    /// for a buffer of plain numbers.
    pub fields: Vec<Field>,
}

/// One field of a structure as the shader reads it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Field {
    pub name: String,
    /// First byte.
    pub offset: u32,
    /// Bytes without the gap that may follow.
    pub size: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamKind {
    /// `[[vk::push_constant]] ConstantBuffer<T>`, with its size in bytes.
    Push {
        size: u32,
    },
    /// `ConstantBuffer<T>`, or the constant storage of a Metal argument block, with its size in bytes.
    Constants {
        size: u32,
    },
    /// `StructuredBuffer`, `ByteAddressBuffer`; writable for the `RW` forms. `stride` is the
    /// distance from one element to the next in bytes, 0 for a `ByteAddressBuffer`.
    Buffer {
        writable: bool,
        stride: u32,
    },
    /// `RWTexture2D`: read and written pixel by pixel.
    Image,
    /// `Texture2D`: only read, may be filtered with a sampler.
    Texture,
    Sampler,
    Accel,
}

impl Layout {
    pub(crate) fn read(
        json: &str,
        entry: &str,
        path: &str,
        stage: crate::Stage,
        target: crate::Target,
        used: Option<&HashSet<(u32, u32)>>,
    ) -> Result<Layout> {
        let bad = |m: String| {
            Error::new(
                "shader.layout",
                format!("{path}: {m}"),
                "Declare every input as a global: a buffer, RWTexture2D, Texture2D, SamplerState, RaytracingAccelerationStructure, or ConstantBuffer<YourStruct>. Put loose numbers into one struct.",
            )
        };
        let v: Value = serde_json::from_str(json).map_err(|e| {
            bad(format!(
                "cannot read the compiler's description of the parameters: {e}"
            ))
        })?;
        let n = |v: &Value| v.as_u64().unwrap_or(0) as u32;
        let e = v["entryPoints"]
            .as_array()
            .and_then(|a| a.iter().find(|e| e["name"] == entry))
            .ok_or_else(|| bad(format!("no entry point '{entry}'")))?;
        if stage == crate::Stage::Compute {
            for p in e["parameters"].as_array().into_iter().flatten() {
                if p["semanticName"].is_null() {
                    return Err(bad(format!(
                        "'{}' is a parameter of {entry}()",
                        p["name"].as_str().unwrap_or("?")
                    )));
                }
            }
        }
        let uniform = |t: &Value, key: &str| {
            t["sizes"]
                .as_array()
                .and_then(|s| s.iter().find(|s| s["kind"] == "uniform"))
                .map_or(0, |s| n(&s[key]))
        };
        let size = |t: &Value| uniform(&t["elementType"], "value");
        let fields_of = |t: &Value| -> Vec<Field> {
            let inside = [&t["resultType"], &t["elementType"]];
            inside
                .iter()
                .flat_map(|t| t["fields"].as_array().into_iter().flatten())
                .map(|f| Field {
                    name: f["name"].as_str().unwrap_or("?").to_string(),
                    offset: n(&f["binding"]["offset"]),
                    size: n(&f["binding"]["size"]),
                })
                .collect()
        };
        let parse_kind = |name: &str, t: &Value, b: &Value| -> Result<ParamKind> {
            let writable = t["access"] == "readWrite";
            match (
                t["kind"].as_str().unwrap_or(""),
                t["baseShape"].as_str().unwrap_or(""),
            ) {
                ("constantBuffer", _) if b["kind"] == "pushConstantBuffer" => {
                    Ok(ParamKind::Push { size: size(t) })
                }
                ("constantBuffer", _) => Ok(ParamKind::Constants { size: size(t) }),
                ("parameterBlock", _) if target == crate::Target::Metal => {
                    // Resource members and their encodings are in the full Metal reflection.
                    Ok(ParamKind::Constants { size: size(t) })
                }
                ("resource", "structuredBuffer" | "byteAddressBuffer") => {
                    let (size, step) = (
                        uniform(&t["resultType"], "value"),
                        uniform(&t["resultType"], "alignment"),
                    );
                    Ok(ParamKind::Buffer {
                        writable,
                        stride: size.next_multiple_of(step.max(1)),
                    })
                }
                ("resource", "texture2D" | "texture2DMS" | "texture3D") if writable => {
                    Ok(ParamKind::Image)
                }
                ("resource", "texture2D" | "texture2DMS" | "texture3D") => Ok(ParamKind::Texture),
                ("resource", "accelerationStructure") => Ok(ParamKind::Accel),
                ("samplerState", _) => Ok(ParamKind::Sampler),
                (k, s) => Err(bad(format!(
                    "'{name}' is of a kind that passes cannot fill ({k} {s})"
                ))),
            }
        };
        let mut params = vec![];
        for p in v["parameters"].as_array().into_iter().flatten() {
            let (name, t, b) = (
                p["name"].as_str().unwrap_or("?").to_string(),
                &p["type"],
                &p["binding"],
            );
            if t["kind"] == "parameterBlock" && target == crate::Target::Vulkan {
                // On Vulkan Slang maps a ParameterBlock to its own descriptor set and
                // strips unused fields from the SPIR-V entry-point interface.
                let set = if b["kind"] == "subElementRegisterSpace" {
                    n(&b["index"])
                } else {
                    n(&b["space"])
                };
                for f in t["elementType"]["fields"].as_array().into_iter().flatten() {
                    let fb = &f["binding"];
                    let binding = n(&fb["index"]);
                    if used.is_some_and(|live| !live.contains(&(set, binding))) {
                        continue;
                    }
                    let fname = f["name"].as_str().unwrap_or("?").to_string();
                    let ft = &f["type"];
                    let kind = parse_kind(&fname, ft, fb)?;
                    params.push(Param {
                        name: fname,
                        set,
                        binding,
                        kind,
                        fields: fields_of(ft),
                    });
                }
                continue;
            }
            let kind = parse_kind(&name, t, b)?;
            params.push(Param {
                name,
                set: n(&b["space"]),
                binding: n(&b["index"]),
                kind,
                fields: fields_of(t),
            });
        }
        let t = &e["threadGroupSize"];
        Ok(Layout {
            threads: [n(&t[0]).max(1), n(&t[1]).max(1), n(&t[2]).max(1)],
            params,
        })
    }

    pub fn param(&self, name: &str) -> Option<&Param> {
        self.params.iter().find(|p| p.name == name)
    }
}
