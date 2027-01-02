//! Replay a production frame with the command contract's strict fake backend.

use crate::graph::{Graph, GraphData, Pass, RenderDraw, Resource, Use, Work};
use crate::runner::{BackendRunner, Report};
use rendom_gpu::backend::{Allocation, Fake, GraphBackend, Use as GpuUse};
use rendom_gpu::{Device, Error, Result};
use std::cell::RefCell;
use std::collections::HashMap;
use std::panic::Location;

enum Capture {
    Frame {
        label: String,
        outcome: Option<Result<Replay>>,
    },
    Sequence {
        labels: Vec<String>,
        fake: Fake,
        runner: BackendRunner<Fake>,
        imports: HashMap<usize, usize>,
        retained: Vec<Graph>,
        outcomes: Vec<Result<Report>>,
    },
}

thread_local! {
    static CAPTURE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

pub(crate) fn observe(gpu: &Device, graph: &Graph) {
    CAPTURE.with_borrow_mut(|capture| {
        match capture {
            Some(Capture::Frame { label, outcome }) if *label == graph.name => {
                *outcome = Some(replay(gpu, graph.clone()));
            }
            Some(Capture::Sequence { labels, fake, runner, imports, retained, outcomes })
                if labels.get(outcomes.len()) == Some(&graph.name) =>
            {
                let prepared = prepared(gpu, fake, graph.clone(), imports);
                outcomes.push(runner.run(prepared).map(|frame| frame.report));
                // Keep native resource identities alive for the shared import map.
                retained.push(graph.clone());
            }
            _ => {}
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
    let result = capture(Capture::Frame { label: format!("frame {frame}"), outcome: None }, draw);
    let Capture::Frame { outcome, .. } = result else { unreachable!() };
    outcome.ok_or_else(|| proof_error("The Fast runner did not receive the frame"))?
}

/// Replay consecutive production frames on one fake queue and one runner.
pub fn fast_sequence(frames: &[u32], draw: impl FnOnce()) -> Result<Vec<Report>> {
    let fake = Fake::for_graph();
    let result = capture(Capture::Sequence {
        labels: frames.iter().map(|frame| format!("frame {frame}")).collect(),
        runner: BackendRunner::new(&fake),
        fake,
        imports: HashMap::new(),
        retained: Vec::new(),
        outcomes: Vec::new(),
    }, draw);
    let Capture::Sequence { outcomes, .. } = result else { unreachable!() };
    if outcomes.len() != frames.len() {
        return Err(proof_error("The Fast runner did not receive the entire frame sequence"));
    }
    outcomes.into_iter().collect()
}

fn capture(next: Capture, draw: impl FnOnce()) -> Capture {
    CAPTURE.with_borrow_mut(|capture| {
        assert!(capture.is_none(), "captures cannot be nested");
        *capture = Some(next);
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
    CAPTURE.with_borrow_mut(|capture| capture.take().expect("capture is active"))
}

fn replay(gpu: &Device, native: Graph) -> Result<Replay> {
    let mut checked = native.clone();
    let live = checked.check(gpu)?;
    let mut counts = vec![0; native.resources.len()];
    for (pass, live) in native.passes.iter().zip(&live) {
        if *live {
            for &(id, _, _) in pass.accesses() {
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
    let faithful = prepared(gpu, &fake, native.clone(), &mut HashMap::new());
    let followup = overwrite(&faithful, resource);
    let mut runner = BackendRunner::new(&fake);
    let frame = runner.run(faithful)?.report;
    runner.run(followup)?;

    let fake = Fake::for_graph();
    let mut planted = prepared(gpu, &fake, native, &mut HashMap::new());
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
            scene_reads: None,
            place: Location::caller(),
        }],
        readbacks: 0,
        checkpoints: Vec::new(),
        error: None,
        imports: Default::default(),
        scene_dependencies: Default::default(),
    }
}

fn prepared(
    gpu: &Device,
    fake: &Fake,
    native: Graph,
    imports: &mut HashMap<usize, usize>,
) -> GraphData<usize> {
    let mut import = |handle| fake.import(gpu, &handle, imports);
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
                scene_reads: pass.scene_reads,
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
        imports: Default::default(),
        scene_dependencies: Default::default(),
    }
}
