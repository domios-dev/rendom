//! What is cut out of its triangles by a picture: leaves on cards, fences, feathers.
//!
//! Whoever asks a picture whether something is there at the hit of a ray pays for it at every triangle on the way. So it is
//! asked here first, once for each triangle: most are wholly there, and then they are as solid as any other, or wholly
//! empty, and then they go. Only those with an edge in them are asked again for each ray. They stand behind the solid ones
//! of their moment.

use crate::{Beyond, Mesh, Moment, Paint, Part, Picture};

/// More dots than these are not looked through for one triangle; it counts as one with an edge.
const MOST_DOTS: i64 = 1 << 18;

#[derive(Clone, Copy, PartialEq, Eq)]
enum There {
    Wholly,
    Nowhere,
    Partly,
}

fn beyond(at: i64, size: i64, how: Beyond) -> i64 {
    match how {
        Beyond::Repeat => at.rem_euclid(size),
        Beyond::Hold => at.clamp(0, size - 1),
        Beyond::Mirror => {
            let own = at.rem_euclid(2 * size);
            if own < size { own } else { 2 * size - 1 - own }
        }
    }
}

/// Is what the picture has around a triangle all at least `cut`, all below it, or both?
fn around(picture: &Picture, paint: &Paint, uv: [[f32; 2]; 3], share: f32, cut: f32) -> There {
    let size = picture.size.map(i64::from);
    let of = |i: usize, pick: fn(f32, f32) -> f32| uv.iter().map(|uv| uv[i]).reduce(pick).unwrap_or(0.0) * picture.size[i] as f32;
    // a place between dots takes from both, so one more on each side
    let low = [0, 1].map(|i| (of(i, f32::min) - 0.5).floor() as i64);
    let high = [0, 1].map(|i| (of(i, f32::max) - 0.5).floor() as i64 + 1);
    if (high[0] - low[0] + 1).saturating_mul(high[1] - low[1] + 1) > MOST_DOTS {
        return There::Partly;
    }
    let (mut some, mut none) = (false, false);
    for y in low[1]..=high[1] {
        let y = beyond(y, size[1], paint.beyond[1]);
        for x in low[0]..=high[0] {
            let x = beyond(x, size[0], paint.beyond[0]);
            let there = f32::from(picture.pixels[(y * size[0] + x) as usize * 4 + 3]) / 255.0 * share >= cut;
            (some, none) = (some || there, none || !there);
            if some && none {
                return There::Partly;
            }
        }
    }
    if some { There::Wholly } else { There::Nowhere }
}

/// Sorts the triangles of materials that cut something out. False: a moment, or all of it, has nothing left.
pub(crate) fn sort(mesh: &mut Mesh) -> bool {
    if mesh.materials.iter().all(|material| material.cut.is_none()) {
        return true;
    }
    let ends: Vec<u32> = match mesh.moments.is_empty() {
        true => vec![mesh.triangles.len() as u32],
        false => mesh.moments.iter().map(|moment| moment.first + moment.count).collect(),
    };
    let (mut triangles, mut parts, mut moments) = (Vec::new(), Vec::new(), Vec::new());
    let mut rest = std::mem::take(&mut mesh.parts).into_iter().peekable();
    for (n, end) in ends.iter().enumerate() {
        let start = triangles.len() as u32;
        let (mut solid, mut asked) = (Vec::new(), Vec::new());
        while let Some(part) = rest.next_if(|part| part.first < *end) {
            let own = &mesh.triangles[part.first as usize..(part.first + part.count) as usize];
            let material = &mesh.materials[part.material as usize];
            let Some(cut) = material.cut else {
                solid.push((part.clone(), own.to_vec()));
                continue;
            };
            let share = material.colour[3];
            let judged = own.iter().map(|triangle| match &material.colour_picture {
                None if share >= cut => There::Wholly,
                None => There::Nowhere,
                Some(paint) => {
                    let uv = triangle.map(|n| mesh.corners[n as usize].uv);
                    around(&mesh.pictures[paint.picture as usize], paint, uv, share, cut)
                }
            });
            let judged: Vec<There> = judged.collect();
            let of = |what| own.iter().zip(&judged).filter(|(_, there)| **there == what).map(|(t, _)| *t).collect::<Vec<_>>();
            solid.push((part.clone(), of(There::Wholly)));
            asked.push((Part { cut: true, ..part }, of(There::Partly)));
        }
        for (part, own) in solid.into_iter().chain(asked).filter(|(_, own)| !own.is_empty()) {
            parts.push(Part { first: triangles.len() as u32, count: own.len() as u32, ..part });
            triangles.extend(own);
        }
        let count = triangles.len() as u32 - start;
        if count == 0 {
            return false;
        }
        if let Some(moment) = mesh.moments.get(n) {
            moments.push(Moment { first: start, count, ..*moment });
        }
    }
    (mesh.triangles, mesh.parts, mesh.moments) = (triangles, parts, moments);
    true
}
