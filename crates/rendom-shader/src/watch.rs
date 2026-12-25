use crate::compiler::Seen;
use crate::{Compiler, Error, Result, Shader, ShaderSource};
use std::time::SystemTime;

/// A shader that follows its files while the program runs. It keeps the last good version: a broken edit changes
/// nothing but [`Watched::error`].
#[derive(Debug)]
pub struct Watched {
    source: ShaderSource,
    seen: Seen,
    stamps: Vec<Option<(SystemTime, u64)>>,
    good: Shader,
    error: Option<Error>,
}

fn stamps(seen: &Seen) -> Vec<Option<(SystemTime, u64)>> {
    seen.iter()
        .map(|(p, _)| {
            crate::engine::on_disk(p)
                .and_then(|p| std::fs::metadata(p).ok())
                .and_then(|m| Some((m.modified().ok()?, m.len())))
        })
        .collect()
}

impl Watched {
    /// The first version must be good.
    pub fn new(compiler: &Compiler, source: ShaderSource) -> Result<Watched> {
        let (seen, good) = compiler.attempt(&source);
        Ok(Watched {
            source,
            stamps: vec![],
            seen,
            good: good?,
            error: None,
        })
    }

    /// Looks whether a file it depends on has changed, and compiles again if so. Cheap when nothing has.
    /// None: nothing new. Some(Ok): a new good version. Some(Err): the edit is broken, the old version stays.
    pub fn poll(&mut self, compiler: &Compiler) -> Option<Result<&Shader>> {
        let now = stamps(&self.seen);
        if now == self.stamps {
            return None;
        }
        self.stamps = now;
        if !compiler.differs(&self.source, &self.seen) {
            return None;
        }
        let (seen, r) = compiler.attempt(&self.source);
        self.seen = seen;
        // A file saved during the compile would be missed if its stamp were taken now; with none, the next poll
        // compares the text itself.
        self.stamps.clear();
        Some(match r {
            Ok(s) => {
                self.error = None;
                self.good = s;
                Ok(&self.good)
            }
            Err(e) => {
                self.error = Some(e.clone());
                Err(e)
            }
        })
    }

    /// The last good version.
    pub fn shader(&self) -> &Shader {
        &self.good
    }
    /// What is wrong with the files as they are now, if anything is.
    pub fn error(&self) -> Option<&Error> {
        self.error.as_ref()
    }
    pub fn source(&self) -> &ShaderSource {
        &self.source
    }
}
