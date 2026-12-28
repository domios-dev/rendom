use crate::{refused, save};
use rendom_core::{Error, Failure};
use rendom_mesh::Mesh;
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};

#[derive(Default, Serialize, Deserialize)]
pub struct Settings {
    pub triangles: Option<usize>,
    pub error_mm: Option<f32>,
    pub method: String,
    pub bevel: Option<String>,
    pub automatic: bool,
}

#[derive(Serialize, Deserialize)]
pub struct Round {
    pub version: u32,
    pub number: u32,
    pub source: PathBuf,
    pub output: PathBuf,
    pub settings: Settings,
    pub result: serde_json::Value,
}

pub fn read_round(path: &Path) -> Result<Round, Error> {
    let bytes = std::fs::read(path).map_err(|e| round_error(path, e))?;
    let round: Round = serde_json::from_slice(&bytes).map_err(|e| round_error(path, e))?;
    if round.version != 1 || round.number == 0 {
        return Err(refused(
            "unsupported model settings version",
            "start a new model light round",
        ));
    }
    Ok(round)
}

fn round_error(path: &Path, why: impl std::fmt::Display) -> Error {
    Error::new(
        Failure::Engine,
        "model.round",
        format!("{}: {why}", path.display()),
        "check the model round path and settings",
    )
}

fn archive(path: &Path) -> PathBuf {
    path.with_extension("rounds")
}

pub struct History {
    output: PathBuf,
    state: PathBuf,
    _lock: File,
    pub number: u32,
}

impl History {
    pub fn open(output: &Path) -> Result<Self, Error> {
        let output = std::path::absolute(output).map_err(|e| round_error(output, e))?;
        let state = output.with_extension("model.json");
        if let Some(parent) = state.parent() {
            std::fs::create_dir_all(parent).map_err(|e| round_error(&state, e))?;
        }
        let lock_path = state.with_extension("lock");
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| round_error(&lock_path, e))?;
        lock.try_lock().map_err(|e| round_error(&lock_path, e))?;
        let mut number = 1;
        if state.is_file() {
            let previous = read_round(&state)?;
            if !output.is_file() || previous.output != output {
                return Err(refused(
                    "the saved round's GLB does not match the output path",
                    "choose a new output GLB",
                ));
            }
            number = previous
                .number
                .checked_add(1)
                .ok_or_else(|| refused("too many rounds", "choose a new output GLB"))?;
        }
        Ok(Self {
            output,
            state,
            _lock: lock,
            number,
        })
    }

    pub fn write(
        self,
        source: &Path,
        settings: Settings,
        mesh: &Mesh,
        result: serde_json::Value,
    ) -> Result<PathBuf, Error> {
        let source = std::path::absolute(source).map_err(|e| round_error(source, e))?;
        if self.number > 1 {
            let previous = read_round(&self.state)?;
            let state = &self.state;
            let output = &self.output;
            let folder = archive(&state);
            save(
                &folder.join(format!("{:05}.glb", previous.number)),
                &std::fs::read(&output).map_err(|e| round_error(&output, e))?,
            )?;
            let saved = serde_json::to_vec_pretty(&previous).map_err(|e| round_error(&state, e))?;
            save(
                &folder.join(format!("{:05}.model.json", previous.number)),
                &saved,
            )?;
        }
        crate::write(&self.output, mesh)?;
        let round = Round {
            version: 1,
            number: self.number,
            source,
            output: self.output,
            settings,
            result,
        };
        save(
            &self.state,
            &serde_json::to_vec_pretty(&round).map_err(|e| round_error(&self.state, e))?,
        )?;
        Ok(self.state)
    }
}

pub fn restore(state: &Path, number: u32, to: &Path) -> Result<PathBuf, Error> {
    let latest = read_round(state)?;
    let out = std::path::absolute(to).map_err(|e| round_error(to, e))?;
    if out == latest.output {
        return Err(refused(
            "restoring over the current round would invalidate its settings",
            "choose a separate --out GLB",
        ));
    }
    let source = if number == latest.number {
        latest.output
    } else {
        archive(state).join(format!("{number:05}.glb"))
    };
    let bytes = std::fs::read(&source).map_err(|e| round_error(&source, e))?;
    save(to, &bytes)?;
    Ok(source)
}
