use std::collections::HashMap;

use rendom_core::Error;
use rendom_gpu::Kernel;
use rendom_shader::ShaderSource;

use crate::shaders::Shaders;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum ShaderName {
    Pass(&'static str),
    Surface {
        pass: &'static str,
        family: u32,
        edge: bool,
    },
}

impl From<&'static str> for ShaderName {
    fn from(name: &'static str) -> Self {
        Self::Pass(name)
    }
}

/// Compile in declaration order, then hand each stage its kernels by name.
/// Several variants have the same Slang file and entry point, so these names
/// identify their uses without changing any shader source or diagnostic name.
pub(super) struct ShaderBatch(Vec<(ShaderName, ShaderSource)>);

impl ShaderBatch {
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self(Vec::with_capacity(capacity))
    }

    pub(super) fn push(&mut self, name: impl Into<ShaderName>, source: ShaderSource) {
        self.0.push((name.into(), source));
    }

    pub(super) fn source(&self, name: &'static str) -> &ShaderSource {
        let name = ShaderName::Pass(name);
        self.0
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, source)| source)
            .unwrap_or_else(|| panic!("missing Fast shader source {name:?}"))
    }

    pub(super) fn sources(&self) -> impl ExactSizeIterator<Item = &ShaderSource> {
        self.0.iter().map(|(_, source)| source)
    }

    pub(super) fn compile(self, shaders: &mut Shaders) -> Result<NamedKernels, Error> {
        let (names, sources): (Vec<_>, Vec<_>) = self.0.into_iter().unzip();
        let count = names.len();
        let kernels: HashMap<_, _> = names
            .into_iter()
            .zip(shaders.kernels_of(&sources)?)
            .collect();
        assert_eq!(kernels.len(), count, "Fast shader names must be unique");
        Ok(NamedKernels(kernels))
    }
}

pub(super) struct NamedKernels(HashMap<ShaderName, Kernel>);

impl NamedKernels {
    pub(super) fn take(&mut self, name: impl Into<ShaderName>) -> Kernel {
        let name = name.into();
        self.0
            .remove(&name)
            .unwrap_or_else(|| panic!("missing Fast kernel {name:?}"))
    }
}
