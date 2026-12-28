use crate::check::topology;
use crate::mixed::fitted_patches;
use crate::view::{View, raster_view};
use crate::{png, refused, save};
use rendom_core::math::{Vec3, cross, dot, sub};
use rendom_core::{Digest, Error};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RegionKind {
    Flat,
    Strip,
    Free,
}

#[derive(Serialize)]
pub struct Region {
    pub id: u32,
    pub name: String,
    pub kind: RegionKind,
    pub centre_m: Vec3,
    pub size_m: Vec3,
    pub triangles: usize,
    pub normal: Vec3,
}

#[derive(Serialize)]
pub struct Border {
    pub pair: [u32; 2],
    pub links: Vec<[Vec3; 2]>,
}

#[derive(Serialize)]
pub struct Regions {
    pub source_digest: Digest,
    pub face_region: Vec<u32>,
    pub regions: Vec<Region>,
    pub borders: Vec<Border>,
}

/// Report the groups the mixed remesher sees in the original triangle order.
/// IDs depend on the input geometry and fitting error, so persist both with edits.
pub fn regions(mesh: &Mesh, error_mm: f32) -> Result<Regions, Error> {
    if !error_mm.is_finite() || error_mm <= 0.0 {
        return Err(refused(
            "a fitted region needs a positive plane error",
            "pass --error MM",
        ));
    }
    let (_, partition, patches) = fitted_patches(mesh, error_mm * 0.001);
    let edges = topology(mesh);
    let mut ids = vec![u32::MAX; mesh.triangles.len()];
    let mut regions = Vec::new();
    let mut add = |id_faces: &[usize], axis: Vec3, kind| {
        let id = regions.len() as u32;
        let mut low = [f32::INFINITY; 3];
        let mut high = [f32::NEG_INFINITY; 3];
        for &face in id_faces {
            ids[face] = id;
            for i in mesh.triangles[face] {
                let p = mesh.corners[i as usize].place;
                for j in 0..3 {
                    low[j] = low[j].min(p[j]);
                    high[j] = high[j].max(p[j]);
                }
            }
        }
        regions.push(Region {
            id,
            name: format!("r{id}"),
            kind,
            centre_m: std::array::from_fn(|i| 0.5 * (low[i] + high[i])),
            size_m: sub(high, low),
            triangles: id_faces.len(),
            normal: axis,
        });
    };
    for patch in patches.iter().filter(|p| p.flat && p.faces.len() >= 6) {
        add(&patch.faces, patch.axis, RegionKind::Flat);
    }
    let mut links = vec![Vec::<usize>::new(); mesh.triangles.len()];
    let mut neighbours = vec![BTreeSet::<usize>::new(); mesh.triangles.len()];
    for edge in edges.values() {
        let [a, b] = edge.faces.as_slice() else {
            continue;
        };
        let [a, b] = [*a, *b];
        let [p, q] = [partition[a], partition[b]];
        if (!patches[p].flat || patches[p].faces.len() < 6)
            && (!patches[q].flat || patches[q].faces.len() < 6)
            && edge.winding == 0
        {
            links[a].push(b);
            links[b].push(a);
        } else {
            if patches[p].flat && patches[p].faces.len() >= 6 {
                neighbours[b].insert(p);
            }
            if patches[q].flat && patches[q].faces.len() >= 6 {
                neighbours[a].insert(q);
            }
        }
    }
    let mut seen: Vec<_> = partition
        .iter()
        .map(|&p| patches[p].flat && patches[p].faces.len() >= 6)
        .collect();
    for seed in 0..seen.len() {
        if seen[seed] {
            continue;
        }
        seen[seed] = true;
        let mut faces = Vec::new();
        let mut queue = VecDeque::from([seed]);
        let mut anchors = BTreeSet::new();
        let mut area = 0.0_f32;
        let mut seam = 0;
        while let Some(face) = queue.pop_front() {
            faces.push(face);
            anchors.extend(neighbours[face].iter().copied());
            seam += neighbours[face].len();
            let [a, b, c] = mesh.triangles[face].map(|i| mesh.corners[i as usize].place);
            let area_normal = cross(sub(b, a), sub(c, a));
            area += 0.5 * dot(area_normal, area_normal).sqrt();
            for &next in &links[face] {
                if !seen[next] {
                    seen[next] = true;
                    queue.push_back(next);
                }
            }
        }
        let kind = if anchors.len() == 2
            && seam * 2 >= faces.len()
            && area < 0.03 * mesh.size().into_iter().fold(0.0_f32, f32::max).powi(2)
        {
            RegionKind::Strip
        } else {
            RegionKind::Free
        };
        add(&faces, [0.0; 3], kind);
    }
    let mut curves = BTreeMap::<[u32; 2], Vec<[Vec3; 2]>>::new();
    let mut edges: Vec<_> = edges.into_iter().collect();
    edges.sort_unstable_by_key(|e| e.0);
    for (_, edge) in edges {
        let [a, b] = edge.faces.as_slice() else {
            continue;
        };
        let [a, b] = [ids[*a], ids[*b]];
        if a != b {
            curves
                .entry([a.min(b), a.max(b)])
                .or_default()
                .push(edge.endpoints);
        }
    }
    let borders = curves
        .into_iter()
        .map(|(pair, links)| Border { pair, links })
        .collect();
    Ok(Regions {
        source_digest: region_digest(mesh),
        face_region: ids,
        regions,
        borders,
    })
}

pub fn region_picture(mesh: &Mesh, model: &Regions, path: &Path) -> Result<(), Error> {
    if model.source_digest != region_digest(mesh) || model.face_region.len() != mesh.triangles.len()
    {
        return Err(refused(
            "region indices do not match this mesh",
            "fit regions on the matching source mesh",
        ));
    }
    let size = 512;
    let axes = [
        [0.8660254, 0.5, 0.0],
        [0.12940952, -0.22414386, -0.9659258],
        [0.4829629, -0.8365163, 0.25881904],
    ];
    let view = View::new(mesh, axes, size);
    let visible = raster_view(mesh, view);
    let mut labels = BTreeMap::<u32, (usize, usize, usize)>::new();
    let mut pixels = Vec::with_capacity((size * size) as usize);
    for (i, sample) in visible.iter().enumerate() {
        let colour = if sample.face == u32::MAX {
            [24, 30, 36, 255]
        } else {
            let id = model.face_region[sample.face as usize];
            let (n, x, y) = labels.entry(id).or_default();
            *n += 1;
            *x += i % size as usize;
            *y += i / size as usize;
            let tag = id.wrapping_mul(0x9E37_79B9).wrapping_add(0x7365_8AC3);
            let c = |shift: u32| (82_u32 + ((tag >> shift) & 127)) as u8;
            let neighbours = [
                i.checked_sub(1),
                Some(i + 1),
                i.checked_sub(size as usize),
                Some(i + size as usize),
            ];
            let border = neighbours
                .into_iter()
                .flatten()
                .filter_map(|j| visible.get(j))
                .any(|s| s.face == u32::MAX || model.face_region[s.face as usize] != id);
            if border {
                [42, 50, 59, 255]
            } else {
                [c(0), c(8), c(16), 255]
            }
        };
        pixels.push(colour);
    }
    let mut labels: Vec<_> = labels.into_iter().filter(|(_, r)| r.0 >= 140).collect();
    labels.sort_by_key(|(_, r)| std::cmp::Reverse(r.0));
    let mut occupied = vec![false; (size * size) as usize];
    for (id, (n, x, y)) in labels {
        let [x, y] = [x / n, y / n];
        if x < 16 || y < 8 || x + 16 >= size as usize || y + 8 >= size as usize {
            continue;
        }
        let sample = visible[y * size as usize + x];
        if sample.face == u32::MAX || model.face_region[sample.face as usize] != id {
            continue;
        }
        let label = format!("r{id}");
        let width = label.len() * 8 + 6;
        let start = x.saturating_sub(width / 2);
        if start + width >= size as usize
            || (y - 7..=y + 7).any(|line| {
                occupied[line * size as usize + start..line * size as usize + start + width]
                    .iter()
                    .any(|&v| v)
            })
        {
            continue;
        }
        for line in y - 7..=y + 7 {
            let offset = line * size as usize + start;
            pixels[offset..offset + width].fill([25, 30, 36, 255]);
            occupied[offset..offset + width].fill(true);
        }
        for (i, digit) in label.bytes().enumerate() {
            let mask = GLYPHS[if digit == b'r' {
                10
            } else {
                (digit - b'0') as usize
            }];
            for dy in 0..5 {
                for dx in 0..3 {
                    if mask & (1 << ((4 - dy) * 3 + 2 - dx)) == 0 {
                        continue;
                    }
                    for yy in 0..2 {
                        for xx in 0..2 {
                            let at = (y - 5 + 2 * dy + yy) * size as usize
                                + start
                                + 3
                                + i * 8
                                + 2 * dx
                                + xx;
                            pixels[at] = [255, 250, 231, 255];
                        }
                    }
                }
            }
        }
    }
    save(path, &png([size; 2], pixels.as_flattened())?)
}

const GLYPHS: [u16; 11] = [
    0b111_101_101_101_111,
    0b010_110_010_010_111,
    0b111_001_111_100_111,
    0b111_001_111_001_111,
    0b101_101_111_001_001,
    0b111_100_111_001_111,
    0b111_100_111_101_111,
    0b111_001_010_010_010,
    0b111_101_111_101_111,
    0b111_101_111_001_111,
    0b000_110_101_100_100,
];

pub(crate) fn region_digest(mesh: &Mesh) -> Digest {
    let places: Vec<_> = mesh
        .corners
        .iter()
        .map(|corner| [corner.place, corner.normal])
        .collect();
    Digest::of_parts([
        (
            "places and normals",
            bytemuck::cast_slice(places.as_slice()),
        ),
        ("triangles", bytemuck::cast_slice(mesh.triangles.as_slice())),
    ])
}
