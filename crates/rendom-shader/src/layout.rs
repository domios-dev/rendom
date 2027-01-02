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
        metal: Option<&str>,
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
        let mut seen_names = HashSet::new();
        let mut push_param = |p: Param| -> Result<()> {
            if !seen_names.insert(p.name.clone()) {
                return Err(bad(format!("two inputs are named '{}'", p.name)));
            }
            params.push(p);
            Ok(())
        };
        for p in v["parameters"].as_array().into_iter().flatten() {
            let (name, t, b) = (
                p["name"].as_str().unwrap_or("?").to_string(),
                &p["type"],
                &p["binding"],
            );
            if t["kind"] == "parameterBlock" {
                match target {
                    crate::Target::Vulkan => {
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
                            push_param(Param {
                                name: fname,
                                set,
                                binding,
                                kind,
                                fields: fields_of(ft),
                            })?;
                        }
                    }
                    crate::Target::Metal => {
                        // On Metal expose the live ParameterBlock fields by name so
                        // `layout.param(name)` and `wants(...)` match Vulkan identically.
                        // Full packed block offsets remain in `Shader::metal_reflection()`.
                        let metal_src = metal.ok_or_else(|| {
                            bad(format!(
                                "missing Metal source to inspect live fields of parameter block '{name}'"
                            ))
                        })?;
                        let referenced = metal_used_block_fields(metal_src, &name);
                        let set = n(&b["index"]);
                        for (field_idx, f) in t["elementType"]["fields"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .enumerate()
                        {
                            let fname = f["name"].as_str().unwrap_or("?");
                            if !referenced
                                .iter()
                                .any(|ident| metal_ident_matches(ident, fname))
                            {
                                continue;
                            }
                            let ft = &f["type"];
                            let fb = &f["binding"];
                            let kind = parse_kind(fname, ft, fb)?;
                            push_param(Param {
                                name: fname.to_string(),
                                set,
                                binding: field_idx as u32,
                                kind,
                                fields: fields_of(ft),
                            })?;
                        }
                    }
                }
                continue;
            }
            let kind = parse_kind(&name, t, b)?;
            push_param(Param {
                name,
                set: n(&b["space"]),
                binding: n(&b["index"]),
                kind,
                fields: fields_of(t),
            })?;
        }
        if let Some(live) = used {
            let mut missing: Vec<_> = live
                .iter()
                .copied()
                .filter(|&(set, binding)| {
                    !params
                        .iter()
                        .any(|p| p.set == set && p.binding == binding)
                })
                .collect();
            missing.sort_unstable();
            if let Some((set, binding)) = missing.first() {
                return Err(bad(format!(
                    "live input at set {set} binding {binding} is not represented in the layout"
                )));
            }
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

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn metal_ident_matches(emitted: &str, field_name: &str) -> bool {
    if emitted == field_name {
        return true;
    }
    emitted
        .strip_prefix(field_name)
        .and_then(|rest| rest.strip_prefix('_'))
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

/// Scans Slang-emitted Metal source for member identifiers read from `<block_name>[_<digits>](->|.)<member>`.
fn metal_used_block_fields(metal: &str, block_name: &str) -> HashSet<String> {
    let mut fields = HashSet::new();
    let bytes = metal.as_bytes();
    let mut search_from = 0;
    while let Some(rel) = metal[search_from..].find(block_name) {
        let start = search_from + rel;
        search_from = start + block_name.len();
        if start > 0 && is_ident_byte(bytes[start - 1]) {
            continue;
        }
        let mut cursor = start + block_name.len();
        // Skip Slang's optional `_<digits>` suffix on the block identifier.
        if bytes.get(cursor) == Some(&b'_') {
            let digits_start = cursor + 1;
            let mut d = digits_start;
            while bytes.get(d).is_some_and(u8::is_ascii_digit) {
                d += 1;
            }
            if d > digits_start {
                cursor = d;
            }
        }
        if bytes.get(cursor).is_some_and(|&b| is_ident_byte(b)) {
            continue;
        }
        while bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
            cursor += 1;
        }
        if metal[cursor..].starts_with("->") {
            cursor += 2;
        } else if bytes.get(cursor) == Some(&b'.') {
            cursor += 1;
        } else {
            continue;
        }
        while bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
            cursor += 1;
        }
        let member_start = cursor;
        while bytes.get(cursor).is_some_and(|&b| is_ident_byte(b)) {
            cursor += 1;
        }
        if cursor > member_start {
            fields.insert(metal[member_start..cursor].to_string());
        }
    }
    fields
}
