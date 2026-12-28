use super::studio::{Studio, use_cpu};
use super::*;
use rendom_model::RoundMetrics;
use std::cmp::Ordering;
use std::time::{Duration, Instant};

pub(super) const COMMAND: Command = Command {
    path: &["model", "tune"],
    topic: "rounds",
    summary: "Search for a light model within visual and topology goals.",
    usage: "rendom model tune IN.glb --goal GOAL [--seconds S] [--function NAME=FILE.slang] [--origin X,Y,Z] [--error MM] [--cpu] [--out NEW_FOLDER] [--json]",
    args: &[
        super::JSON_ARG,
        INPUT,
        OUT,
        FUNCTION_ARG,
        ORIGIN_ARG,
        ERROR_ARG,
        CPU_ARG,
        Arg {
            name: "--goal",
            value: "GOAL",
            required: true,
            unit: "comma-separated",
            default: "none",
            about: "Use triangles<N, error<Nmm, no stars, or any combination.",
        },
        Arg {
            name: "--seconds",
            value: "S",
            required: false,
            unit: "seconds",
            default: "60",
            about: "Search budget, checked between candidates. Writing the sheet follows the search.",
        },
    ],
    example: Example {
        command: "rendom model tune meshes/stone.glb --goal \"triangles<500, error<90mm\" --seconds 5 --cpu --out tuned-one",
        needs_gpu: false,
        expect: "The best measured candidates on one sheet with what differs and the stop reason.",
    },
    errors: ERRORS,
    next: "Look at the turning light for the best accepted candidate.",
    needs_gpu: false,
    run: Action::TextOrJson(run),
};

#[derive(Default)]
struct Goal {
    triangles: Option<usize>,
    error: Option<f32>,
    no_stars: bool,
}

impl Goal {
    fn read(words: &Words) -> Result<Self, Error> {
        let input = words
            .get("--goal")
            .ok_or_else(|| words.wrong("give a --goal"))?;
        let mut goal = Self::default();
        for condition in input.split(',').map(str::trim) {
            if condition == "no stars" && !goal.no_stars {
                goal.no_stars = true;
            } else if let Some(n) = condition
                .strip_prefix("triangles<")
                .filter(|_| goal.triangles.is_none())
            {
                goal.triangles = Some(
                    n.trim()
                        .parse::<usize>()
                        .ok()
                        .filter(|&n| n > 0)
                        .ok_or_else(|| {
                            words.wrong("triangle limit must be a positive whole number")
                        })?,
                );
            } else if let Some(mm) = condition
                .strip_prefix("error<")
                .filter(|_| goal.error.is_none())
            {
                goal.error = Some(
                    mm.trim()
                        .strip_suffix("mm")
                        .unwrap_or(mm)
                        .trim()
                        .parse::<f32>()
                        .ok()
                        .filter(|n| n.is_finite() && *n > 0.0)
                        .ok_or_else(|| {
                            words.wrong("error limit must be a positive distance in mm")
                        })?,
                );
            } else {
                return Err(words.wrong(format!("invalid or repeated goal {condition:?}")));
            }
        }
        Ok(goal)
    }

    fn misses(&self, m: RoundMetrics, accepted: bool) -> u8 {
        u8::from(!accepted)
            + u8::from(self.triangles.is_some_and(|n| m.triangles >= n))
            + u8::from(self.error.is_some_and(|mm| m.max_sampled_mm >= mm))
            + u8::from(self.no_stars && m.stars > 0)
    }

    fn cmp(&self, a: RoundMetrics, a_ok: bool, b: RoundMetrics, b_ok: bool) -> Ordering {
        self.misses(a, a_ok)
            .cmp(&self.misses(b, b_ok))
            .then_with(|| a.shading_rms.total_cmp(&b.shading_rms))
            .then_with(|| a.stars.cmp(&b.stars))
            .then_with(|| a.triangles.cmp(&b.triangles))
    }
}

fn run(rest: &[String], json: bool) -> Output {
    answer(&COMMAND, rest, json, |words| {
        let mut studio = Studio::new();
        execute(words, None, &mut studio)
    })
}

pub(super) fn execute(
    words: &Words,
    cached: Option<&Arc<Reference>>,
    studio: &mut Studio,
) -> Answer {
    let [input] = words.exactly("one heavy GLB")?;
    let source = Path::new(input);
    let goal = Goal::read(words)?;
    let error_mm = words.number::<f32>("--error")?.unwrap_or(3.0);
    let formula = parse_formula(words)?;
    let seconds = words.number::<f64>("--seconds")?.unwrap_or(60.0);
    if !seconds.is_finite() || !(0.0..=3600.0).contains(&seconds) {
        return Err(words.wrong("--seconds must be between 0 and 3600"));
    }
    let started = Instant::now();
    let budget = Duration::from_secs_f64(seconds);
    let reference = reference(source, error_mm, cached)?;
    let heavy = &reference.mesh;
    let n = heavy.triangles.len();
    let target = goal.triangles.map_or(n / 5, |n| n.saturating_sub(1)).max(1);
    let mm = goal.error.map_or(3.0, |mm| mm * 0.8);
    let mut pending = std::collections::VecDeque::from([
        Way::Light(target),
        Way::Mixed(mm),
        Way::Even(target.max(8), true),
        Way::Planar(mm),
        Way::Even(target.max(8), false),
    ]);
    let mut tried = std::collections::HashSet::new();
    let mut best = Vec::<Column>::new();
    let mut failures = Vec::new();
    let mut stale = 0;
    let stop = loop {
        if started.elapsed() >= budget {
            break "time";
        }
        let Some(way) = pending.pop_front() else {
            break "no improvement";
        };
        let label = way.label();
        if !tried.insert(label.clone()) {
            continue;
        }
        let column = make_candidate(&reference, way);
        let candidate = match &column.result {
            Ok(candidate) => candidate,
            Err(error) => {
                failures.push(json!({"way": label, "error": error}));
                if started.elapsed() >= budget {
                    break "time";
                }
                continue;
            }
        };
        let m = candidate.preview.metrics;
        let accepted = candidate.preview.verdict.accepted;
        let at = best.partition_point(|previous| {
            let prev = previous.result.as_ref().unwrap();
            goal.cmp(prev.preview.metrics, prev.preview.verdict.accepted, m, accepted)
                != Ordering::Greater
        });
        if at == 0 {
            stale = 0;
            match way {
                Way::Light(n) | Way::Mapped(n) => {
                    pending.push_back(Way::Light(n.saturating_mul(9).div_ceil(10).max(1)));
                    if goal.triangles.is_none() && n < heavy.triangles.len() / 2 {
                        pending.push_back(Way::Light(n.saturating_mul(5).div_ceil(4)));
                    }
                }
                Way::Mixed(mm) => {
                    pending.push_back(Way::Mixed(mm * 0.75));
                    pending.push_back(Way::Mixed(mm * 1.25));
                }
                Way::Planar(mm) => pending.push_back(Way::Planar(mm * 0.75)),
                Way::Even(n, adaptive) => {
                    pending.push_back(Way::Even(n.saturating_mul(4).div_ceil(5).max(8), adaptive))
                }
                Way::Source => {}
            }
        } else {
            stale += 1;
        }
        if at < 3 {
            best.insert(at, column);
            best.truncate(3);
        }
        if goal.misses(m, accepted) == 0 {
            break "goal";
        }
        if started.elapsed() >= budget {
            break "time";
        }
        if stale >= 4 {
            break "no improvement";
        }
    };
    let elapsed = started.elapsed();

    let best_accepted = best
        .first()
        .and_then(|c| c.result.as_ref().ok())
        .is_some_and(|c| c.preview.verdict.accepted);
    let final_stop = if stop != "time" && !best.is_empty() && !best_accepted {
        "not good enough"
    } else {
        stop
    };

    // Annotate what differs across the top three so the agent can choose at a glance.
    if let Some(top_metrics) = best
        .first()
        .and_then(|c| c.result.as_ref().ok())
        .map(|c| c.preview.metrics)
    {
        best[0].diff_note = Some(format!(
            "best match · shading Δ {:.3}",
            top_metrics.shading_rms
        ));
        for col in best.iter_mut().skip(1) {
            if let Ok(cand) = &col.result {
                col.diff_note = Some(format_delta(top_metrics, cand.preview.metrics));
            }
        }
    }

    let folder = out(words, source, "tune");
    let cpu_only = use_cpu(words);
    let empty_names = BTreeMap::new();
    let mut data = publish(
        &folder,
        source,
        &reference,
        &mut best,
        &empty_names,
        formula.as_ref(),
        studio,
        cpu_only,
        Some(final_stop),
    )?;
    data["failures"] = json!(failures);
    data["attempted"] = json!(tried.len());
    data["search_ms"] = json!(elapsed.as_millis());
    let next = if best.is_empty() {
        format!("rendom model try {}", quoted(input))
    } else if !best_accepted {
        best[0]
            .result
            .as_ref()
            .ok()
            .and_then(|c| c.preview.verdict.next.clone())
            .unwrap_or_else(|| {
                "No candidate met the quality rules; for boards and hard shapes, build it from parts (rendom model make)."
                    .into()
            })
    } else {
        format!(
            "rendom model turn {} {}",
            quoted(input),
            quoted(&shown(&folder.join("A.glb")))
        )
    };
    Ok((data, vec![next]))
}
