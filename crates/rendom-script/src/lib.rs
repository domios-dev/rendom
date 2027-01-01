//! Runs scene scripts with a bounded, deterministic Luau environment.

#[cfg(test)]
mod vm;

/// Source text and the API version it asks to run.
pub struct Source<'a> {
    pub text: &'a str,
    pub file: &'a str,
    pub api: u32,
}
