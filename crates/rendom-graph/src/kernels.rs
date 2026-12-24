use rendom_gpu::{Device, Error, Kernel, Result};
use rendom_shader::{Compiler, ShaderSource, Watched};
use serde::Serialize;
use std::time::Instant;

/// One shader in [`Kernels`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KernelId(usize);

/// What an edit has led to.
#[derive(Clone, Debug, Serialize)]
pub struct Reload {
    /// File and entry point.
    pub name: String,
    /// None: the new version is in use. Otherwise the last good one still is.
    pub error: Option<Error>,
    /// Slang and driver together.
    pub ms: f64,
}

/// The shaders of a running session. Call [`Kernels::reload`] between frames; a frame never changes under way, and a
/// final render that never calls it uses the same shaders to its end.
pub struct Kernels {
    gpu: Device,
    compiler: Compiler,
    items: Vec<(Watched, Kernel, Option<Error>)>,
}

impl Kernels {
    pub fn new(gpu: &Device, compiler: Compiler) -> Kernels {
        Kernels {
            gpu: gpu.clone(),
            compiler,
            items: vec![],
        }
    }

    /// Compiles a shader, or gives the one already here for the same source.
    pub fn add(&mut self, source: ShaderSource) -> Result<KernelId> {
        if let Some(i) = self.items.iter().position(|(w, ..)| *w.source() == source) {
            return Ok(KernelId(i));
        }
        let w = Watched::new(&self.compiler, source)?;
        let k = self.gpu.kernel(w.shader())?;
        self.items.push((w, k, None));
        Ok(KernelId(self.items.len() - 1))
    }

    /// The last good version.
    pub fn get(&self, id: KernelId) -> &Kernel {
        &self.items[id.0].1
    }

    /// Compiles again what depends on a changed file, and only that. Waits for the driver.
    pub fn reload(&mut self) -> Vec<Reload> {
        let mut out = vec![];
        for (w, kernel, error) in &mut self.items {
            let start = Instant::now();
            let made = match w.poll(&self.compiler) {
                None => continue,
                // only a comment has changed
                Some(Ok(s)) if s.hash == kernel.hash() => Ok(None),
                Some(Ok(s)) => self.gpu.kernel(s).map(Some),
                Some(Err(e)) => Err(e),
            };
            *error = match made {
                Ok(new) => {
                    if let Some(k) = new {
                        *kernel = k;
                    }
                    None
                }
                Err(e) => Some(e),
            };
            out.push(Reload {
                name: w.source().name(),
                error: error.clone(),
                ms: start.elapsed().as_secs_f64() * 1e3,
            });
        }
        out
    }

    /// The errors of all edits that are broken now: show them beside the picture.
    pub fn errors(&self) -> impl Iterator<Item = &Error> {
        self.items.iter().filter_map(|i| i.2.as_ref())
    }
}
