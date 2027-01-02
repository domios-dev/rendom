/// The graphics system's shader binary and resource layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Target {
    #[default]
    Vulkan,
}

impl Target {
    pub(crate) fn binary_extension(self) -> &'static str {
        match self {
            Self::Vulkan => "spv",
        }
    }

    pub(crate) fn cached_words(self, binary: &[u8]) -> Option<Vec<u32>> {
        match self {
            Self::Vulkan => {
                let (words, tail) = binary.as_chunks();
                tail.is_empty()
                    .then(|| words.iter().map(|word| u32::from_le_bytes(*word)).collect())
            }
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
        }
    }

    pub(crate) fn constants(self) -> &'static str {
        match self {
            Self::Vulkan => "[[vk::push_constant]]",
        }
    }

    pub(crate) fn library(self, name: &str) -> Option<&'static [u8]> {
        match (self, name) {
            (Self::Vulkan, "rendom/accel.slang") => {
                Some(include_bytes!("../slang/rendom/accel.slang"))
            }
            (Self::Vulkan, "rendom/shape_ref.slang") => Some(include_bytes!("shape_ref.slang")),
            (Self::Vulkan, "rendom/bindings.slang") => Some(include_bytes!("bindings.slang")),
            (Self::Vulkan, "rendom/hit_metadata.slang") => {
                Some(include_bytes!("hit_metadata.slang"))
            }
            _ => None,
        }
    }
}
