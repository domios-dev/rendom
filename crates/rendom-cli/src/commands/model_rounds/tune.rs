use super::*;
use rendom_model::RoundMetrics;
use std::time::{Duration, Instant};

pub(super) const COMMAND: Command = Command {
    path: &["model", "tune"],
    topic: "meshes",
    summary: "Search for a light model within visual and topology goals.",
    usage: "rendom model tune IN.glb --goal GOAL [--seconds S] [--out NEW_FOLDER] [--json]",
    args: &[
        INPUT,
        OUT,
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
        command: "rendom model tune heavy.glb --goal \"triangles<5000, error<3mm, no stars\"",
        needs_gpu: false,
        expect: "The best measured candidates on one sheet with the stop reason.",
    },
    errors: ERRORS,
    next: "Look at the turning light for the best candidate.",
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

    fn misses(&self, m: RoundMetrics) -> u8 {
        u8::from(self.triangles.is_some_and(|n| m.triangles >= n))
            + u8::from(self.error.is_some_and(|mm| m.max_sampled_mm >= mm))
            + u8::from(self.no_stars && m.stars > 0)
    }
}

fn run(rest: &[String], json: bool) -> Output {
    answer(&COMMAND, rest, json, |words| execute(words, None))
}

pub(super) fn execute(words: &Words, cached: Option<&Arc<Reference>>) -> Answer {
    let [input] = words.exactly("one heavy GLB")?;
    let source = Path::new(input);
    let goal = Goal::read(words)?;
    let seconds = words.number::<f64>("--seconds")?.unwrap_or(60.0);
    if !seconds.is_finite() || !(0.0..=3600.0).contains(&seconds) {
        return Err(words.wrong("--seconds must be between 0 and 3600"));
    }
    let started = Instant::now();
    let budget = Duration::from_secs_f64(seconds);
    let reference = reference(source, cached)?;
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
        if started.elapsed() >= budget {
            break "time";
        }
        let candidate = match &column.result {
            Ok(candidate) => candidate,
            Err(error) => {
                failures.push(json!({"way": label, "error": error}));
                continue;
            }
        };
        let m = candidate.preview.metrics;
        let rank = |m: RoundMetrics| (goal.misses(m), m.shading_rms, m.stars, m.triangles);
        let at = best.partition_point(|previous| {
            rank(previous.result.as_ref().unwrap().preview.metrics) <= rank(m)
        });
        if at == 0 {
            stale = 0;
            match way {
                Way::Light(n) => {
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
        if goal.misses(m) == 0 {
            break "goal";
        }
        if stale >= 4 {
            break "no improvement";
        }
    };
    let elapsed = started.elapsed();
    let folder = out(words, source, "tune");
    let mut data = publish(&folder, source, &best, Some(stop))?;
    data["failures"] = json!(failures);
    data["attempted"] = json!(tried.len());
    data["search_ms"] = json!(elapsed.as_millis());
    let next = if best.is_empty() {
        format!("rendom model try {}", quoted(input))
    } else {
        format!(
            "rendom model turn {} {}",
            quoted(input),
            quoted(&shown(&folder.join("A.glb")))
        )
    };
    Ok((data, vec![next]))
}
