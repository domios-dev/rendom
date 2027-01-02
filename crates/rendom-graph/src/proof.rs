//! Replay a production frame with the command contract's strict fake backend.

use crate::graph::{Graph, GraphData, Pass, RenderDraw, Resource, Use, Work};
use crate::runner::{BackendRunner, Report};
use rendom_gpu::backend::{Allocation, Fake, GraphBackend, Use as GpuUse};
use rendom_gpu::{Device, Error, Result};
use std::cell::RefCell;
use std::collections::HashMap;
use std::panic::Location;

struct Capture {
    label: String,
    outcome: Option<Result<Replay>>,
}

thread_local! {
    static CAPTURE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

pub(crate) fn observe(gpu: &Device, graph: &Graph) {
    CAPTURE.with_borrow_mut(|capture| {
        if let Some(capture) = capture {
            if capture.label == graph.name {
                capture.outcome = Some(replay(gpu, graph.clone()));
            }
        }
    });
}

pub struct Replay {
    pub frame: Report,
    pub reader: String,
    pub buffer: String,
    pub planted_error: &'static str,
}

/// Run scene preparation normally and capture the exact frame submitted to the runner.
/// Replay it twice, once faithfully and once with a declared read removed while
/// the command still consumes the input. A second submission overwrites that allocation.
pub fn fast_frame(frame: u32, draw: impl FnOnce()) -> Result<Replay> {
    CAPTURE.with_borrow_mut(|capture| {
        assert!(capture.is_none(), "captures cannot be nested");
        *capture = Some(Capture {
            label: format!("frame {frame}"),
            outcome: None,
        });
    });
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            CAPTURE.with_borrow_mut(|capture| {
                capture.take();
            });
        }
    }
    let _reset = Reset;
    draw();
    CAPTURE
        .with_borrow_mut(|capture| capture.take().and_then(|capture| capture.outcome))
        .ok_or_else(|| proof_error("The Fast runner did not receive the frame"))?
}

fn replay(gpu: &Device, native: Graph) -> Result<Replay> {
    let mut checked = native.clone();
    let live = checked.check(gpu)?;
    let mut counts = vec![0; native.resources.len()];
    for (pass, live) in native.passes.iter().zip(&live) {
        if *live {
            for &(id, _, _) in &pass.uses {
                counts[id.index as usize] += 1;
            }
        }
    }
    let (reader, access, resource) = native
        .passes
        .iter()
        .enumerate()
        .filter(|(index, _)| live[*index])
        .find_map(|(index, pass)| {
            pass.uses
                .iter()
                .enumerate()
                .find_map(|(access, &(id, use_, stage))| {
                    let at = id.index as usize;
                    let Resource::Imported(handle) = &native.resources[at] else {
                        return None;
                    };
                    (use_ == Use::Read
                        && stage == GpuUse::ShaderRead
                        && counts[at] == 1
                        && matches!(gpu.allocation(handle), Allocation::Buffer(_)))
                    .then_some((index, access, at))
                })
        })
        .ok_or_else(|| proof_error("The Fast frame has no single-use imported shader buffer"))?;

    let reader_name = native.passes[reader].name.clone();
    let buffer_name = native.resources[resource].name(gpu).to_owned();
    let fake = Fake::for_graph();
    let faithful = prepared(gpu, &fake, native.clone());
    let followup = overwrite(&faithful, resource);
    let mut runner = BackendRunner::new(&fake);
    let frame = runner.run(faithful)?.report;
    runner.run(followup)?;

    let fake = Fake::for_graph();
    let mut planted = prepared(gpu, &fake, native);
    planted.passes[reader].uses.remove(access);
    let overwrite = overwrite(&planted, resource);
    let mut runner = BackendRunner::new(&fake);
    runner.run(planted)?;
    let refused = runner
        .run(overwrite)
        .err()
        .ok_or_else(|| proof_error("The fake accepted the overwrite without its reader wait"))?;
    if refused.code != "fake.missing_wait" {
        return Err(refused);
    }
    Ok(Replay {
        frame,
        reader: reader_name,
        buffer: buffer_name,
        planted_error: refused.code,
    })
}

fn proof_error(message: &str) -> Error {
    Error::new(
        "graph.proof",
        message,
        "Run the Fast replay with the prepared scene fixture.",
    )
}

fn overwrite(frame: &GraphData<usize>, resource: usize) -> GraphData<usize> {
    let Resource::Imported(handle) = frame.resources[resource] else {
        unreachable!()
    };
    let empty = Graph::new("overwrite after the Fast frame");
    let id = crate::Id {
        graph: empty.id,
        index: 0,
    };
    GraphData {
        name: empty.name,
        id: empty.id,
        resources: vec![Resource::Imported(handle)],
        passes: vec![Pass {
            name: "overwrite imported buffer".into(),
            work: Work::Fill {
                buffer: id,
                value: 0,
            },
            uses: vec![(id, Use::Write, GpuUse::CopyTo)],
            place: Location::caller(),
        }],
        readbacks: 0,
        checkpoints: Vec::new(),
        error: None,
    }
}

fn prepared(gpu: &Device, fake: &Fake, native: Graph) -> GraphData<usize> {
    let mut imports = HashMap::new();
    let mut import = |handle| fake.import(gpu, &handle, &mut imports);
    let resources = native
        .resources
        .into_iter()
        .map(|resource| match resource {
            Resource::TempBuffer { name, size } => Resource::TempBuffer { name, size },
            Resource::TempImage { name, desc } => Resource::TempImage { name, desc },
            Resource::Imported(handle) => Resource::Imported(import(handle)),
        })
        .collect();
    let passes = native
        .passes
        .into_iter()
        .map(|pass| {
            let work = match pass.work {
                Work::Dispatch {
                    kernel,
                    key,
                    inputs,
                    groups,
                    whole,
                } => Work::Dispatch {
                    kernel: import(kernel),
                    key,
                    inputs,
                    groups,
                    whole,
                },
                Work::DispatchIndirect {
                    kernel,
                    inputs,
                    indirect_buffer,
                    offset,
                } => Work::DispatchIndirect {
                    kernel: import(kernel),
                    inputs,
                    indirect_buffer,
                    offset,
                },
                Work::Render {
                    width,
                    height,
                    colors,
                    depth,
                    draws,
                } => Work::Render {
                    width,
                    height,
                    colors,
                    depth,
                    draws: draws
                        .into_iter()
                        .map(|draw| RenderDraw {
                            pipeline: import(draw.pipeline),
                            inputs: draw.inputs,
                            geometry: draw.geometry,
                        })
                        .collect(),
                },
                Work::Build { accel, instances } => Work::Build { accel, instances },
                Work::Refit { accel } => Work::Refit { accel },
                Work::Fill { buffer, value } => Work::Fill { buffer, value },
                Work::Clear { image, colour } => Work::Clear { image, colour },
                Work::Upload { buffer, bytes } => Work::Upload { buffer, bytes },
                Work::Copy { from, to, region } => Work::Copy { from, to, region },
                Work::ReadBack { from, index } => Work::ReadBack { from, index },
            };
            Pass {
                work,
                name: pass.name,
                uses: pass.uses,
                place: pass.place,
            }
        })
        .collect();
    GraphData {
        name: native.name,
        id: native.id,
        resources,
        passes,
        readbacks: native.readbacks,
        checkpoints: native.checkpoints,
        error: native.error,
    }
}
