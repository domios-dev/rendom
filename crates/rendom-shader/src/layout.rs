use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamKind {
    /// `[[vk::push_constant]] ConstantBuffer<T>`, with its size in bytes.
    Push {
        size: u32,
    },
    /// `ConstantBuffer<T>`, with its size in bytes.
    Constants {
        size: u32,
    },
    /// `StructuredBuffer`, `ByteAddressBuffer`; writable for the `RW` forms.
    Buffer {
        writable: bool,
    },
    /// `RWTexture2D`: read and written pixel by pixel.
    Image,
    /// `Texture2D`: only read, may be filtered with a sampler.
    Texture,
    Sampler,
    Accel,
}

impl Layout {
    pub(crate) fn read(json: &str, entry: &str, path: &str) -> Result<Layout> {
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
        for p in e["parameters"].as_array().into_iter().flatten() {
            if p["semanticName"].is_null() {
                return Err(bad(format!(
                    "'{}' is a parameter of {entry}()",
                    p["name"].as_str().unwrap_or("?")
                )));
            }
        }
        let size = |t: &Value| {
            t["elementType"]["sizes"]
                .as_array()
                .and_then(|s| s.iter().find(|s| s["kind"] == "uniform"))
                .map_or(0, |s| n(&s["value"]))
        };
        let mut params = vec![];
        for p in v["parameters"].as_array().into_iter().flatten() {
            let (name, t, b) = (
                p["name"].as_str().unwrap_or("?").to_string(),
                &p["type"],
                &p["binding"],
            );
            let writable = t["access"] == "readWrite";
            let kind = match (
                t["kind"].as_str().unwrap_or(""),
                t["baseShape"].as_str().unwrap_or(""),
            ) {
                ("constantBuffer", _) if b["kind"] == "pushConstantBuffer" => {
                    ParamKind::Push { size: size(t) }
                }
                ("constantBuffer", _) => ParamKind::Constants { size: size(t) },
                ("resource", "structuredBuffer" | "byteAddressBuffer") => {
                    ParamKind::Buffer { writable }
                }
                ("resource", "texture2D") if writable => ParamKind::Image,
                ("resource", "texture2D") => ParamKind::Texture,
                ("resource", "accelerationStructure") => ParamKind::Accel,
                ("samplerState", _) => ParamKind::Sampler,
                (k, s) => {
                    return Err(bad(format!(
                        "'{name}' is of a kind that passes cannot fill ({k} {s})"
                    )));
                }
            };
            params.push(Param {
                name,
                set: n(&b["space"]),
                binding: n(&b["index"]),
                kind,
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
