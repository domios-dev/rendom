/// The graphics system's shader binary and resource layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Target {
    #[default]
    Vulkan,
    /// Metal Shading Language source emitted by Slang.
    Metal,
}

impl Target {
    pub(crate) fn binary_extension(self) -> &'static str {
        match self {
            Self::Vulkan => "spv",
            Self::Metal => "metal",
        }
    }

    pub(crate) fn cached_words(self, binary: &[u8]) -> Option<Vec<u32>> {
        match self {
            Self::Vulkan => {
                let (words, tail) = binary.as_chunks();
                tail.is_empty()
                    .then(|| words.iter().map(|word| u32::from_le_bytes(*word)).collect())
            }
            Self::Metal => None,
        }
    }

    /// Ordered passes and their versions, including the layout used to reflect the result.
    pub(crate) fn cache_parts(self) -> [&'static [u8]; 5] {
        match self {
            Self::Vulkan => [
                b"vulkan/spirv-1.6",
                b"scalar layout 1",
                b"keep infinities 1",
                b"zero statics 1",
                b"tables to buffer 1",
            ],
            Self::Metal => [
                b"metal/msl",
                b"metal layout 1",
                b"slang infinities 1",
                b"slang zero-initialize 1",
                b"slang tables 1",
            ],
        }
    }

    pub(crate) fn constants(self) -> &'static str {
        match self {
            Self::Vulkan => "[[vk::push_constant]]",
            Self::Metal => "",
        }
    }

    pub(crate) fn library(self, name: &str) -> Option<&'static [u8]> {
        match name {
            "rendom/accel.slang" => match self {
                Self::Vulkan => Some(include_bytes!("../slang/rendom/accel.slang")),
                Self::Metal => Some(include_bytes!("instance_metal.slang")),
            },
            "rendom/shape_ref.slang" => Some(include_bytes!("shape_ref.slang")),
            "rendom/bindings.slang" => match self {
                Self::Vulkan => Some(include_bytes!("bindings.slang")),
                Self::Metal => Some(b"#define RENDOM_READ_BUFFER(Element, name, slot, set) StructuredBuffer<Element> name\n"),
            },
            "rendom/hit_metadata.slang" => match self {
                Self::Vulkan => Some(include_bytes!("hit_metadata.slang")),
                Self::Metal => Some(include_bytes!("hit_metadata_metal.slang")),
            },
            _ => None,
        }
    }
}
