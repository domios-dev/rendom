//! Which part of a body a source is allowed to lead.

use crate::{Build, Deed, Object, Scene};
use rendom_core::{Error, Failure, Name, Place, Strikes, Tick};
use std::collections::BTreeMap;
use std::ops::Range;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Layer {
    /// World transform and the choice of clips.
    Base,
    /// The goal of one named limb.
    Limb(Name),
}

impl Layer {
    /// Pose layer driven by an object track or channel, if it drives a pose at all.
    pub fn from_track(object: &Name, track: &Name) -> Option<Self> {
        let field = track.as_str().strip_prefix(object.as_str())?.strip_prefix('.')?;
        if matches!(field, "clip" | "time" | "pace" | "phase") {
            return Some(Self::Base);
        }
        let (limb, _) = field.strip_prefix("ik.")?.split_once('.')?;
        Some(Self::Limb(Name::new(limb).ok()?))
    }
}

#[derive(Debug, Clone)]
pub struct WriterSpan {
    /// Subject object.
    pub who: Name,
    /// Part of the subject controlled by the writer.
    pub layer: Layer,
    /// Half-open interval on the 48 kHz film clock.
    pub ticks: Range<Tick>,
    /// Name of the act, track or link.
    pub writer: Name,
    /// Source file and line if known.
    pub place: Option<Place>,
}

impl Deed {
    pub(crate) fn leads_limb(&self, limb: &Name) -> bool {
        match self {
            Self::LookAt { .. } => limb.as_str() == "gaze",
            Self::WalkTo { .. } => is_foot(limb),
            _ => false,
        }
    }

    /// The base and independent named IK goals that this deed supplies.
    pub fn layers(&self, object: &Object) -> Vec<Layer> {
        match self {
            Self::LookAt { .. } => vec![Layer::Limb(Name::new("gaze").unwrap())],
            Self::WalkTo { .. } => {
                let mut layers = vec![Layer::Base];
                if let Build::Mesh { ik, .. } = &object.build {
                    layers.extend(
                        ik.iter()
                            .filter(|goal| self.leads_limb(&goal.name))
                            .map(|goal| Layer::Limb(goal.name.clone())),
                    );
                }
                layers
            }
            _ => vec![Layer::Base],
        }
    }
}

pub fn is_foot(limb: &Name) -> bool {
    limb.as_str()
        .split(['_', '.'])
        .any(|word| word == "foot" || word == "feet")
}

/// All spans are half-open. Empty spans never write and touching spans can hand off.
pub fn check_writers(spans: &[WriterSpan]) -> Result<(), Error> {
    let mut sorted: Vec<_> = spans.iter().filter(|span| !span.ticks.is_empty()).collect();
    sorted.sort_by_key(|span| (&span.who, &span.layer, span.ticks.start));
    for pair in sorted.windows(2) {
        let [first, second] = [pair[0], pair[1]];
        if first.who != second.who
            || first.layer != second.layer
            || first.ticks.end <= second.ticks.start
        {
            continue;
        }
        let fault = |a: &WriterSpan, b: &WriterSpan| {
            let mut error = Error::new(
                Failure::Refused,
                "perform.two_writers",
                format!(
                    "{} and {} both lead {} {:?} at tick {}",
                    a.writer, b.writer, a.who, a.layer, second.ticks.start.0
                ),
                "give each layer one writer at each tick",
            );
            error.place = a.place.clone().map(Box::new);
            error
        };
        let mut error = fault(first, second);
        error.more.push(fault(second, first));
        return Err(error);
    }
    Ok(())
}

pub(crate) fn existing_writers(
    scene: &Scene,
    strikes: Option<&Strikes>,
) -> Result<Vec<WriterSpan>, Error> {
    let mut spans = Vec::new();
    let all = Tick(i64::MIN)..Tick(i64::MAX);
    for object in &scene.objects {
        let mut base = !object.keys.is_empty();
        let mut limbs = BTreeMap::new();
        for name in scene.tracks.keys() {
            match Layer::from_track(&object.name, name) {
                Some(Layer::Base) => base = true,
                Some(Layer::Limb(limb)) => {
                    limbs.entry(limb).or_insert_with(|| name.clone());
                }
                None => {}
            }
        }
        if base {
            spans.push(WriterSpan {
                who: object.name.clone(),
                layer: Layer::Base,
                ticks: all.clone(),
                writer: Name::new(&format!("{}.keys", object.name)).unwrap(),
                place: None,
            });
        }
        spans.extend(limbs.into_iter().map(|(limb, writer)| WriterSpan {
            who: object.name.clone(),
            layer: Layer::Limb(limb),
            ticks: all.clone(),
            writer,
            place: None,
        }));
    }
    for (strikes, link) in strikes
        .into_iter()
        .flat_map(|strikes| scene.links.iter().map(move |link| (strikes, link)))
    {
        if link.weight == 0.0 {
            continue;
        }
        let start = link
            .from
            .as_ref()
            .map(|when| when.resolve(strikes))
            .transpose()?
            .unwrap_or(all.start);
        let end = link
            .to
            .as_ref()
            .map(|when| when.resolve(strikes))
            .transpose()?
            .unwrap_or(all.end);
        for (name, bone) in [(&link.a, &link.bone_a), (&link.b, &link.bone_b)] {
            if let Some(Object {
                build: Build::Mesh { ik, .. },
                ..
            }) = scene.object(name.as_str())
            {
                spans.extend(
                    ik.iter()
                        .filter(|goal| &goal.bone == bone)
                        .map(|goal| WriterSpan {
                            who: name.clone(),
                            layer: Layer::Limb(goal.name.clone()),
                            ticks: start..end,
                            writer: link.name.clone(),
                            place: None,
                        }),
                );
            }
        }
    }
    Ok(spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(writer: &str, layer: Layer, start: i64, end: i64, line: u32) -> WriterSpan {
        WriterSpan {
            who: Name::new("hero").unwrap(),
            layer,
            ticks: Tick(start)..Tick(end),
            writer: Name::new(writer).unwrap(),
            place: Some(Place {
                file: "scene.json".into(),
                line,
            }),
        }
    }

    #[test]
    fn independent_limbs_and_base_can_share_time() {
        let gaze = Layer::Limb(Name::new("gaze").unwrap());
        let feet = Layer::Limb(Name::new("left_foot").unwrap());
        let walk = span("walk", Layer::Base, 0, 400, 4);
        let look = span("look", gaze.clone(), 20, 200, 8);
        let step = span("step", feet, 20, 200, 5);
        let next = span("stop", Layer::Base, 400, 800, 9);
        assert!(check_writers(&[walk.clone(), look.clone(), step, next]).is_ok());

        for (first, duplicate) in [
            (walk, span("stop", Layer::Base, 399, 800, 9)),
            (look, span("glance", gaze, 199, 300, 10)),
        ] {
            let expected = [
                first.place.clone().unwrap(),
                duplicate.place.clone().unwrap(),
            ];
            let error = check_writers(&[first, duplicate]).unwrap_err();
            assert_eq!(error.code, "perform.two_writers");
            assert_eq!(
                [*error.place.unwrap(), *error.more[0].place.clone().unwrap()],
                expected
            );
        }
    }
}

pub(crate) fn admits_rows(object: &Object) -> bool {
    match &object.build {
        Build::Solid { operators, .. }
        | Build::Mesh { operators, .. }
        | Build::Letters { operators, .. }
        | Build::Pieces { operators, .. }
        | Build::Field { operators, .. }
        | Build::Points { operators, .. } => operators.nodes.is_empty(),
        Build::Copies {
            operators, hang, ..
        } => operators.nodes.is_empty() && hang.is_none(),
        Build::Plane | Build::Volume { .. } | Build::Water { .. } => false,
    }
}
