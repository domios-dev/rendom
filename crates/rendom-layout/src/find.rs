//! Finding objects by class, group, look, proximity, or visibility in frame at a time.
//!
//! Asks and never places. Several conditions together narrow the answer; an empty answer names
//! which condition left nothing over.

use crate::camera::project_boxes_camera;
use crate::scale::{lookup_class, object_world_box, world_box_aabb};
use crate::solve::{SolvedLayout, nearest_names};
use rendom_core::{Camera, Error, Failure, Name, Strikes, When};
use rendom_scene::{ObjectState, Scene, WorldBox, state_at};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

/// Spatial proximity filter: objects within `within_m` metres (surface-to-surface) of `of`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NearFilter {
    /// Reference object or group name.
    pub of: Name,
    /// Maximum distance in metres (`>= 0`).
    pub within_m: f64,
    /// Optional moment to evaluate positions (defaults to resting layout).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<When>,
}

/// Conditions for `scene find`. All set conditions apply together (logical AND).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FindQuery {
    /// Match objects with this size class (aliases like `furniture` / `table_top` match).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<String>,
    /// Match objects belonging to this group (including nested groups).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<Name>,
    /// Match objects using this material look.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look: Option<Name>,
    /// Match objects within some metres of another object or group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub near: Option<NearFilter>,
    /// Match objects visible (at least partially) in the frame at this time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_frame_at: Option<When>,
}

/// Result of `scene find`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FindResult {
    /// Matching object names, sorted deterministically.
    pub names: Vec<Name>,
    /// Remaining match count after each condition was applied.
    pub trace: Vec<(String, usize)>,
    /// When `names` is empty, the exact condition that reduced the remaining set to zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emptied_by: Option<String>,
    /// Objects that `near` or `in_frame` could not judge, because an operator of the film moves
    /// them: their place is known only on the card. They are not among `names`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub known_only_on_the_card: Vec<Name>,
}

/// Finds matching object names in a [`SolvedLayout`] according to `query`.
pub fn find_in_layout(
    layout: &SolvedLayout,
    strikes: &Strikes,
    query: &FindQuery,
) -> Result<FindResult, Error> {
    find_internal(&layout.scene, Some(&layout.group_members), strikes, query)
}

/// Finds matching object names in a plain [`Scene`] according to `query`.
pub fn find_in_scene(
    scene: &Scene,
    strikes: &Strikes,
    query: &FindQuery,
) -> Result<FindResult, Error> {
    find_internal(scene, None, strikes, query)
}

fn find_internal(
    scene: &Scene,
    cached_groups: Option<&BTreeMap<Name, Vec<Name>>>,
    strikes: &Strikes,
    query: &FindQuery,
) -> Result<FindResult, Error> {
    let owned_groups;
    let group_members: &BTreeMap<Name, Vec<Name>> = match cached_groups {
        Some(g) => g,
        None => {
            owned_groups = expand_groups(scene);
            &owned_groups
        }
    };

    // Validate references before filtering so typos fail loudly instead of returning silent empty.
    if let Some(ref gname) = query.group
        && !group_members.contains_key(gname)
    {
        let known: Vec<&str> = scene.groups.iter().map(|g| g.name.as_str()).collect();
        let near = nearest_names(gname.as_str(), known, 5);
        return Err(Error::new(
            Failure::NotFound,
            "scene.unknown_name",
            format!("no group \"{gname}\"; nearest: {}", near.join(", ")),
            "rendom scene show",
        ));
    }

    if let Some(ref nf) = query.near {
        if !nf.within_m.is_finite() || nf.within_m < 0.0 {
            return Err(Error::new(
                Failure::Refused,
                "place.invalid",
                format!("near.within_m ({}) must be finite and >= 0", nf.within_m),
                "give a non-negative distance in metres, e.g. --within 5",
            ));
        }
        let exists = scene.object(nf.of.as_str()).is_some() || group_members.contains_key(&nf.of);
        if !exists {
            let known: Vec<&str> = scene
                .objects
                .iter()
                .map(|o| o.name.as_str())
                .chain(scene.groups.iter().map(|g| g.name.as_str()))
                .collect();
            let near = nearest_names(nf.of.as_str(), known, 5);
            return Err(Error::new(
                Failure::NotFound,
                "scene.unknown_name",
                format!(
                    "no object or group \"{}\"; nearest: {}",
                    nf.of,
                    near.join(", ")
                ),
                "rendom scene show",
            ));
        }
    }

    // Resolve time-dependent states up front so unknown strikes / out-of-range ticks fail cleanly.
    let near_state = if let Some(ref nf) = query.near
        && let Some(ref when) = nf.at
    {
        let tick = when.resolve(strikes)?;
        Some(state_at(scene, strikes, tick)?)
    } else {
        None
    };

    let frame_state = if let Some(ref when) = query.in_frame_at {
        let tick = when.resolve(strikes)?;
        Some((format_when(when), state_at(scene, strikes, tick)?))
    } else {
        None
    };

    // Start with all object names sorted deterministically.
    let mut current: Vec<Name> = scene.objects.iter().map(|o| o.name.clone()).collect();
    current.sort();

    let unknown: RefCell<BTreeSet<Name>> = RefCell::default();
    let mut trace: Vec<(String, usize)> = Vec::new();
    let mut emptied_by: Option<String> = if current.is_empty() {
        Some("scene has no objects".to_owned())
    } else {
        None
    };

    let mut apply = |label: String, keep: &dyn Fn(&Name) -> bool| {
        let before = current.len();
        current.retain(keep);
        let after = current.len();
        trace.push((label.clone(), after));
        if before > 0 && after == 0 && emptied_by.is_none() {
            emptied_by = Some(label);
        }
    };

    // 1. Class filter (canonicalizing aliases like `furniture` -> `table_top`).
    if let Some(ref want_class) = query.class {
        let want_canon = lookup_class(want_class.as_str()).map(|c| c.name);
        let label = format!("class = \"{want_class}\"");
        apply(label, &|name| {
            scene.object(name.as_str()).is_some_and(|o| {
                o.class == *want_class
                    || want_canon.is_some()
                        && lookup_class(o.class.as_str()).map(|c| c.name) == want_canon
            })
        });
    }

    // 2. Group filter (supports nested groups).
    if let Some(ref gname) = query.group {
        let members: BTreeSet<&Name> = group_members[gname].iter().collect();
        let label = format!("group = \"{gname}\"");
        apply(label, &|name| members.contains(name));
    }

    // 3. Look filter.
    if let Some(ref look) = query.look {
        let label = format!("look = \"{look}\"");
        apply(label, &|name| {
            scene
                .object(name.as_str())
                .is_some_and(|o| o.look == *look)
        });
    }

    // 4. Proximity filter (`near` another thing within `within_m` metres, box-to-box surface distance).
    if let Some(ref nf) = query.near {
        let box_of = |name: &Name| -> Option<Result<WorldBox, Error>> {
            if let Some(ref st) = near_state {
                st.object(name.as_str()).map(ObjectState::space)
            } else {
                scene.object(name.as_str()).map(object_world_box).map(Ok)
            }
        };

        let ref_members: Vec<Name> = group_members
            .get(&nf.of)
            .cloned()
            .unwrap_or_else(|| vec![nf.of.clone()]);
        let ref_set: BTreeSet<&Name> = ref_members.iter().collect();
        let ref_aabbs: Vec<([f64; 3], [f64; 3])> = ref_members
            .iter()
            .filter_map(|m| box_of(m).map(|wb| Ok(world_box_aabb(&wb?))))
            .collect::<Result<_, Error>>()?;

        let label = format!("near \"{}\" within {} m", nf.of, nf.within_m);
        let limit = nf.within_m + 1e-6;
        apply(label, &|name| {
            if ref_set.contains(name) {
                return false;
            }
            let wb = match box_of(name) {
                Some(Ok(wb)) => wb,
                Some(Err(_)) => {
                    unknown.borrow_mut().insert(name.clone());
                    return false;
                }
                None => return false,
            };
            let (lo, hi) = world_box_aabb(&wb);
            ref_aabbs
                .iter()
                .any(|&(rlo, rhi)| aabb_distance(lo, hi, rlo, rhi) <= limit)
        });
    }

    // 5. In-frame filter at a time.
    if let Some((when_label, ref st)) = frame_state {
        let aspect = if scene.frame[1] > 0 {
            scene.frame[0] as f32 / scene.frame[1] as f32
        } else {
            9.0 / 16.0
        };
        let label = format!("in_frame at {when_label}");
        apply(label, &|name| {
            match st.object(name.as_str()).map(ObjectState::space) {
                Some(Ok(wb)) => is_visible_in_frame(&wb, &st.camera, aspect),
                Some(Err(_)) => {
                    unknown.borrow_mut().insert(name.clone());
                    false
                }
                None => false,
            }
        });
    }

    Ok(FindResult {
        names: current,
        trace,
        emptied_by,
        known_only_on_the_card: unknown.into_inner().into_iter().collect(),
    })
}

fn aabb_distance(a_lo: [f64; 3], a_hi: [f64; 3], b_lo: [f64; 3], b_hi: [f64; 3]) -> f64 {
    let mut sq = 0.0_f64;
    for i in 0..3 {
        let d = (a_lo[i] - b_hi[i]).max(b_lo[i] - a_hi[i]).max(0.0);
        sq += d * d;
    }
    sq.sqrt()
}

fn is_visible_in_frame(wb: &WorldBox, camera: &Camera, aspect: f32) -> bool {
    if let Some(sb) = project_boxes_camera(&[*wb], camera, aspect) {
        return sb.x1 > 0.0 && sb.x0 < 100.0 && sb.y1 > 0.0 && sb.y0 < 100.0;
    }
    // Partial behind-camera box: check if any corner projects inside [0, 1] x [0, 1].
    wb.corners().iter().any(|&c| {
        camera
            .screen(c, aspect)
            .is_some_and(|([sx, sy], _)| (0.0..=1.0).contains(&sx) && (0.0..=1.0).contains(&sy))
    })
}

fn expand_groups(scene: &Scene) -> BTreeMap<Name, Vec<Name>> {
    let grp_map: BTreeMap<&Name, &Vec<Name>> = scene
        .groups
        .iter()
        .map(|g| (&g.name, &g.members))
        .collect();
    let mut out = BTreeMap::new();
    for g in &scene.groups {
        let mut flat = Vec::new();
        let mut seen = BTreeSet::new();
        let mut stack = vec![&g.name];
        let mut visited = BTreeSet::new();
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur) {
                continue;
            }
            if let Some(ms) = grp_map.get(cur) {
                for m in *ms {
                    if grp_map.contains_key(m) {
                        stack.push(m);
                    } else if seen.insert(m.clone()) {
                        flat.push(m.clone());
                    }
                }
            }
        }
        out.insert(g.name.clone(), flat);
    }
    out
}

fn format_when(when: &When) -> String {
    match &when.strike {
        Some(name) if when.plus.0 == 0 => name.to_string(),
        Some(name) => format!("{name}{:+}", when.plus.seconds()),
        None => format!("{:.3}s", when.plus.seconds()),
    }
}
