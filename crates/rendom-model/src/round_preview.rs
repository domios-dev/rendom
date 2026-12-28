use crate::check::{Check, check};
use crate::maps::{corners, place, source_picture, tangent};
use crate::part_conflicts::{FaceFight, FightKind, fighting_face_mask};
use crate::planar::make_tree;
use crate::quality::{TriangleQuality, audit, bad_slivers, key};
use crate::regions::{RegionKind, Regions};
use crate::view::{AXES, Sample, View, raster_view};
use parry3d::{math::Vector, query::PointQuery, shape::TriMesh};
use rendom_core::Error;
use rendom_core::math::{Vec3, add, dot, normalize, scale, sub};
use rendom_mesh::Mesh;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

pub const PANEL: u32 = 240;
pub const SHADED_PANEL: u32 = 480;
pub const BACKGROUND: [u8; 3] = [24, 30, 39];
const ANGLE: [Vec3; 3] = [
    [0.8660254, 0.5, 0.0],
    [0.12940952, -0.22414386, -0.9659258],
    [0.4829629, -0.8365163, 0.25881904],
];

type Pixel = [u8; 3];

#[derive(Clone, Copy, Serialize)]
pub struct RoundMetrics {
    pub triangles: usize,
    pub stars: usize,
    pub max_sampled_mm: f32,
    pub shading_rms: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct RegionTag {
    pub id: u32,
    pub name: String,
    pub kind: RegionKind,
    pub triangles: usize,
    pub x_px: i32,
    pub y_px: i32,
    pub box_pct: [f32; 4],
}

#[derive(Clone, Debug, Serialize)]
pub struct BevelSpotCheck {
    pub spot: String,
    pub at_m: Vec3,
    pub shading_rms: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct Verdict {
    pub accepted: bool,
    pub reasons: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cures: Vec<String>,
    pub next: Option<String>,
}

impl Verdict {
    pub fn summary(&self) -> String {
        if self.accepted {
            "accepted".into()
        } else {
            format!("not good enough: {}", self.reasons.join("; "))
        }
    }
}

/// Judge a candidate model against the project's mesh rules:
/// closed manifold surface, no stars on flat faces, bevelled hard edges (in geometry or normal
/// map), and reasonable triangle count for the model's size on screen.
pub fn judge_model(
    mesh: &Mesh,
    report: &Check,
    quality: &TriangleQuality,
    accept_sharp: bool,
) -> Verdict {
    let mut reasons = Vec::new();
    let mut cures = Vec::new();
    if !report.closed {
        reasons.push(format!(
            "not closed ({} boundary, {} non-manifold edges)",
            report.boundary_edges, report.non_manifold_edges
        ));
    }
    let is_living = mesh.skeleton.is_some();
    // Coplanar / shallow-poke face_fights checks architectural hard-part joins (boards, stones);
    // living skinned forms intentionally nest eyeballs, concentric eyelid collars, and whisker roots
    // into the head surface.
    if !is_living {
        let total_fights = report.face_fights.len();
        for fight in report.face_fights.iter().take(3) {
            let [x, y, z] = fight.at_m;
            match fight.kind {
                FightKind::Coplanar => {
                    let area = if fight.area_cm2 >= 1.0 {
                        format!("{:.1} cm2", fight.area_cm2)
                    } else {
                        format!("{:.2} cm2", fight.area_cm2)
                    };
                    reasons.push(format!(
                        "faces of {} and {} fight at ({x:.3},{y:.3},{z:.3}) ({area})",
                        fight.part_a, fight.part_b
                    ));
                }
                FightKind::ShallowPoke => {
                    let over = fight.overhang_mm.unwrap_or(fight.gap_mm);
                    let bev = fight.bevel_mm.unwrap_or(0.0);
                    reasons.push(format!(
                        "{} sticks out through {} by {:.1} mm (bevel {:.0} mm) at ({x:.3},{y:.3},{z:.3})",
                        fight.part_a, fight.part_b, over, bev
                    ));
                }
            }
        }
        if total_fights > 3 {
            reasons.push(format!("+{} more part conflicts", total_fights - 3));
        }
        for fight in &report.face_fights {
            if cures.len() >= 3 {
                break;
            }
            if !cures.contains(&fight.cure) {
                cures.push(fight.cure.clone());
            }
        }
    }
    if quality.flat_stars > 0 {
        reasons.push(format!("{} stars on flat faces", quality.flat_stars));
    }
    if is_living && quality.stars > 0 {
        reasons.push(format!("{} stars on deformable skin", quality.stars));
    }
    if let Some(skel) = &mesh.skeleton {
        let bad_weights = skel
            .weights
            .iter()
            .filter(|w| (w.weights.iter().sum::<f32>() - 1.0).abs() > 1e-3)
            .count();
        if bad_weights > 0 {
            reasons.push(format!(
                "{bad_weights} vertices have skin weights not summing to 1.0"
            ));
        }
    }
    let has_normal_map = mesh.materials.iter().any(|m| m.normal_picture.is_some());
    // Smooth-shaded skinned living forms (ear rims, beaks, claws, tail tips, far LOD limbs)
    // naturally have >55 deg face dihedrals with smooth shared vertex normals; architectural
    // bevel warnings apply to hard-edged static props, not living skins.
    if !is_living
        && !accept_sharp
        && !has_normal_map
        && report.hard_edges.razor_percent >= 5.0
        && report.hard_edges.razor_m > 0.05
    {
        reasons.push(format!(
            "{:.0}% of hard edges are razor-sharp (no bevel)",
            report.hard_edges.razor_percent
        ));
    }
    let genus = ((2 - report.euler_characteristic).max(0) / 2) as usize;
    let max_charts = ((report.triangles / 50).max(64) + genus * 9)
        .min((report.triangles / 8).max(64));
    if report.uv_faces > 0 && report.uv_charts > max_charts {
        reasons.push(format!(
            "fragmented UV unwrap ({} charts for {} triangles; keep under {}, ~1 chart per 50 triangles)",
            report.uv_charts, report.triangles, max_charts
        ));
    }
    let span = mesh.size().into_iter().fold(0.0_f32, f32::max);
    let total_edge_m: f32 = mesh
        .triangles
        .iter()
        .map(|t| {
            let p = t.map(|i| mesh.corners[i as usize].place);
            let e0 = sub(p[1], p[0]);
            let e1 = sub(p[2], p[1]);
            let e2 = sub(p[0], p[2]);
            0.5 * (dot(e0, e0).sqrt() + dot(e1, e1).sqrt() + dot(e2, e2).sqrt())
        })
        .sum();
    let sharp_edge_fraction = report.hard_edges.razor_m / total_edge_m.max(1e-6);
    let is_organic = is_living
        || (report.closed && report.triangles >= 4000 && sharp_edge_fraction < 0.03);
    let is_faceted =
        !is_organic && (report.hard_edges.hard_m > 0.25 * span || quality.flat_stars > 0);
    let has_clean_bevels = report.closed
        && quality.flat_stars == 0
        && report.hard_edges.razor_percent < 5.0;
    // Living / organic curved forms (e.g. a 0.5 m cat with face, ears, paws, eyes, and bending
    // joint loops) need up to 16,000..28,000 triangles at near hero distance regardless of small
    // physical span. For static/architectural models, count flat-interior triangles (all incident
    // edges coplanar within 2 degrees) so flat bloat on boxes/planks stays strictly capped while
    // cleanly bevelled curved, fluted, domed, or sculpted hero forms earn the unified hero budget.
    if is_living {
        let max_tris = ((span * 24000.0).round() as usize).clamp(16000, 28000);
        if mesh.triangles.len() > max_tris {
            reasons.push(format!(
                "too many triangles ({} for a {:.2} m living/organic form; aim under {} — keep dense detail on head, ears, eyes and paws)",
                mesh.triangles.len(),
                span,
                max_tris
            ));
        }
    } else {
        let flat_interior = flat_interior_triangles(mesh);
        let max_flat_tris = if has_clean_bevels {
            ((span * 4000.0).round() as usize).clamp(2500, 16000)
        } else {
            ((span * 2500.0).round() as usize).clamp(2000, 12000)
        };
        let max_tris = if !(has_clean_bevels || is_organic) || flat_interior > max_flat_tris {
            max_flat_tris
        } else {
            // Unified smooth-organic & curved/fluted/sculpted hero budget:
            // 16k at 0.2..0.5 m (football / organic cat), 24k at 1 m, up to 60k at 4 m.
            let organic = ((span * 24000.0).round() as usize).clamp(16000, 28000);
            let sculpted = ((span * 15000.0).round() as usize).clamp(12000, 60000);
            organic.max(sculpted)
        };
        if flat_interior > max_flat_tris {
            reasons.push(format!(
                "too many flat interior triangles ({} for a {:.2} m model; aim under {})",
                flat_interior, span, max_flat_tris
            ));
        } else if mesh.triangles.len() > max_tris {
            reasons.push(format!(
                "too many triangles ({} for a {:.2} m model; aim under {})",
                mesh.triangles.len(),
                span,
                max_tris
            ));
        }
    }
    let accepted = reasons.is_empty();
    let next = if accepted {
        None
    } else if let Some(first_cure) = cures.first() {
        Some(first_cure.clone())
    } else if is_faceted {
        Some(
            "For boards, stones and hard-edged props: build it from parts with direct bevels (rendom model make / parts.json) and bake surface grain into a normal map."
                .into(),
        )
    } else {
        Some(
            "Remesh cleanly with fewer triangles, remove flat stars, and bake relief into a formula normal map."
                .into(),
        )
    };
    Verdict {
        accepted,
        reasons,
        cures,
        next,
    }
}

fn flat_interior_triangles(mesh: &Mesh) -> usize {
    let normals: Vec<Vec3> = mesh
        .triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| mesh.corners[i as usize].place);
            let n = rendom_core::math::cross(sub(b, a), sub(c, a));
            let l = dot(n, n).sqrt();
            if l > 1e-12 {
                n.map(|v| v / l)
            } else {
                [0.0; 3]
            }
        })
        .collect();
    let cos_flat = 2.0_f32.to_radians().cos();
    let mut is_flat = vec![true; mesh.triangles.len()];
    for edge in crate::check::topology(mesh).values() {
        if let [a, b] = edge.faces.as_slice() {
            if dot(normals[*a], normals[*b]) < cos_flat {
                is_flat[*a] = false;
                is_flat[*b] = false;
            }
        } else {
            for &f in &edge.faces {
                is_flat[f] = false;
            }
        }
    }
    is_flat.into_iter().filter(|&f| f).count()
}

pub struct RoundPreview {
    pub metrics: RoundMetrics,
    pub verdict: Verdict,
    pub face_fights: Vec<FaceFight>,
    pub conflict_points: Vec<Vec3>,
    pub bevel_checks: Vec<BevelSpotCheck>,
    pub shaded: Vec<Pixel>,
    pub wire: Vec<Pixel>,
    pub quality: Vec<Pixel>,
    pub error_mm: Vec<Option<f32>>,
    pub worst_point: Option<Vec3>,
}

/// One reference index and set of rasterized reference views, shared by every candidate.
pub struct RoundReference {
    view: View,
    tree: TriMesh,
    main: Vec<Sample>,
    sides: Vec<(View, Vec<Sample>)>,
}

impl RoundReference {
    pub fn new(heavy: &Mesh) -> Result<Self, Error> {
        let view = View::new(heavy, ANGLE, PANEL);
        let sides = AXES
            .iter()
            .map(|&(_, x, y, z)| {
                let view = View::new(heavy, [x, y, z], 96);
                (view, raster_view(heavy, view))
            })
            .collect();
        Ok(Self {
            view,
            tree: make_tree(heavy)?,
            main: raster_view(heavy, view),
            sides,
        })
    }

    pub fn project_percent(&self, point: Vec3) -> [f32; 2] {
        let p = self.view.project(point);
        [p[0] * 100.0 / PANEL as f32, p[1] * 100.0 / PANEL as f32]
    }

    /// CPU grazing-light shading at arbitrary square size (map-aware fallback when GPU is skipped).
    pub fn shaded_cpu(&self, heavy: &Mesh, mesh: &Mesh, size: u32) -> Vec<Pixel> {
        let view = View::new(heavy, ANGLE, size);
        let faces = raster_view(mesh, view);
        let direction = light_direction(0);
        let face_materials = face_materials(mesh);
        faces
            .into_iter()
            .map(|sample| shaded(mesh, &face_materials, sample, view, direction))
            .collect()
    }

    /// Render the reference region overlay in the diagnostic view and return label positions.
    pub fn region_panel(&self, catalogue: &Regions) -> (Vec<Pixel>, Vec<RegionTag>) {
        let size = PANEL as usize;
        let mut pixels = Vec::with_capacity(self.main.len());
        struct Accum {
            pixels: usize,
            sum_x: usize,
            sum_y: usize,
            min_x: usize,
            min_y: usize,
            max_x: usize,
            max_y: usize,
            hits: Vec<(usize, usize)>,
        }
        let mut stats = BTreeMap::<u32, Accum>::new();
        for (i, sample) in self.main.iter().enumerate() {
            if sample.face == u32::MAX {
                pixels.push(BACKGROUND);
                continue;
            }
            let face = sample.face as usize;
            let Some(&id) = catalogue.face_region.get(face) else {
                pixels.push(BACKGROUND);
                continue;
            };
            let x = i % size;
            let y = i / size;
            let acc = stats.entry(id).or_insert_with(|| Accum {
                pixels: 0,
                sum_x: 0,
                sum_y: 0,
                min_x: x,
                min_y: y,
                max_x: x,
                max_y: y,
                hits: Vec::new(),
            });
            acc.pixels += 1;
            acc.sum_x += x;
            acc.sum_y += y;
            acc.min_x = acc.min_x.min(x);
            acc.min_y = acc.min_y.min(y);
            acc.max_x = acc.max_x.max(x);
            acc.max_y = acc.max_y.max(y);
            if acc.hits.len() < 512 || acc.pixels % 4 == 0 {
                acc.hits.push((x, y));
            }

            let tag = id.wrapping_mul(0x9E37_79B9).wrapping_add(0x7365_8AC3);
            let channel = |shift: u32| (78_u32 + ((tag >> shift) & 135)) as u8;
            let neighbours = [
                (x > 0).then(|| i - 1),
                (x + 1 < size).then(|| i + 1),
                (y > 0).then(|| i - size),
                (y + 1 < size).then(|| i + size),
            ];
            let border = neighbours
                .into_iter()
                .flatten()
                .filter_map(|j| self.main.get(j))
                .any(|s| {
                    s.face == u32::MAX || catalogue.face_region.get(s.face as usize) != Some(&id)
                });
            if border {
                pixels.push([36, 44, 54]);
            } else {
                pixels.push([channel(0), channel(8), channel(16)]);
            }
        }

        let by_id: HashMap<u32, &crate::regions::Region> =
            catalogue.regions.iter().map(|r| (r.id, r)).collect();
        let mut tags = Vec::new();
        for (id, acc) in stats {
            if acc.pixels < 18 {
                continue;
            }
            let cx = acc.sum_x / acc.pixels;
            let cy = acc.sum_y / acc.pixels;
            let (lx, ly) = if self.main[cy * size + cx].face != u32::MAX
                && catalogue
                    .face_region
                    .get(self.main[cy * size + cx].face as usize)
                    == Some(&id)
            {
                (cx, cy)
            } else {
                acc.hits
                    .iter()
                    .copied()
                    .min_by_key(|&(x, y)| {
                        let dx = x as isize - cx as isize;
                        let dy = y as isize - cy as isize;
                        dx * dx + dy * dy
                    })
                    .unwrap_or((cx, cy))
            };
            let info = by_id.get(&id);
            let scale = 100.0 / PANEL as f32;
            tags.push(RegionTag {
                id,
                name: info.map_or_else(|| format!("r{id}"), |r| r.name.clone()),
                kind: info.map_or(RegionKind::Free, |r| r.kind),
                triangles: info.map_or(0, |r| r.triangles),
                x_px: lx as i32,
                y_px: ly as i32,
                box_pct: [
                    acc.min_x as f32 * scale,
                    acc.min_y as f32 * scale,
                    (acc.max_x + 1) as f32 * scale,
                    (acc.max_y + 1) as f32 * scale,
                ],
            });
        }
        tags.sort_by_key(|t| std::cmp::Reverse(t.triangles));
        (pixels, tags)
    }

    /// Return distinct region IDs covered by a picture box `[x0, y0, x1, y1]` in `[0..100]%`.
    pub fn regions_in_box(&self, catalogue: &Regions, box_pct: [f32; 4]) -> Vec<u32> {
        let [x0, y0, x1, y1] = [
            box_pct[0].min(box_pct[2]).clamp(0.0, 100.0),
            box_pct[1].min(box_pct[3]).clamp(0.0, 100.0),
            box_pct[0].max(box_pct[2]).clamp(0.0, 100.0),
            box_pct[1].max(box_pct[3]).clamp(0.0, 100.0),
        ];
        let px0 = ((x0 / 100.0) * PANEL as f32).floor().max(0.0) as usize;
        let py0 = ((y0 / 100.0) * PANEL as f32).floor().max(0.0) as usize;
        let px1 = (((x1 / 100.0) * PANEL as f32).ceil() as usize).min(PANEL as usize);
        let py1 = (((y1 / 100.0) * PANEL as f32).ceil() as usize).min(PANEL as usize);
        let size = PANEL as usize;
        let mut counts = BTreeMap::<u32, usize>::new();
        for y in py0..py1 {
            for x in px0..px1 {
                let sample = self.main[y * size + x];
                if sample.face != u32::MAX
                    && let Some(&id) = catalogue.face_region.get(sample.face as usize)
                {
                    *counts.entry(id).or_default() += 1;
                }
            }
        }
        if !counts.is_empty() {
            let mut ids: Vec<_> = counts.into_iter().collect();
            ids.sort_by_key(|&(id, n)| (std::cmp::Reverse(n), id));
            return ids.into_iter().map(|(id, _)| id).collect();
        }
        catalogue
            .regions
            .iter()
            .filter(|r| {
                let p = self.project_percent(r.centre_m);
                p[0] >= x0 && p[0] <= x1 && p[1] >= y0 && p[1] <= y1
            })
            .map(|r| r.id)
            .collect()
    }

    pub fn inspect(&self, heavy: &Mesh, mesh: &Mesh) -> Result<RoundPreview, Error> {
        self.inspect_with_formula(heavy, mesh, None)
    }

    pub fn inspect_with_formula(
        &self,
        heavy: &Mesh,
        mesh: &Mesh,
        mut formula: Option<(&mut dyn FnMut(&[Vec3]) -> Result<Vec<f32>, Error>, Vec3)>,
    ) -> Result<RoundPreview, Error> {
        let faces = raster_view(mesh, self.view);
        let same = std::ptr::eq(heavy, mesh);
        let target = if same { None } else { Some(make_tree(mesh)?) };
        let (quality, marks, angles) = audit(mesh);
        let bad_sliver = bad_slivers(mesh, &marks, &angles);
        let check_report = check(mesh, 2048);
        let verdict = judge_model(mesh, &check_report, &quality, false);
        let fight_mask = fighting_face_mask(mesh, &check_report.face_fights);
        let conflict_points: Vec<Vec3> = check_report.face_fights.iter().map(|f| f.at_m).collect();
        let conflict_px: Vec<[f32; 2]> = conflict_points
            .iter()
            .take(6)
            .map(|&p| {
                let q = self.view.project(p);
                [q[0], q[1]]
            })
            .collect();
        let heavy_mats = face_materials(heavy);
        let mesh_mats = face_materials(mesh);
        let mut result = RoundPreview {
            metrics: RoundMetrics {
                triangles: mesh.triangles.len(),
                stars: quality.stars,
                max_sampled_mm: 0.0,
                shading_rms: 0.0,
            },
            verdict,
            face_fights: check_report.face_fights,
            conflict_points: conflict_points.clone(),
            bevel_checks: Vec::new(),
            shaded: Vec::with_capacity(faces.len()),
            wire: Vec::with_capacity(faces.len()),
            quality: Vec::with_capacity(faces.len()),
            error_mm: Vec::with_capacity(faces.len()),
            worst_point: None,
        };
        let direction = light_direction(0);
        let mut maximum = 0.0_f32;
        let mut worst_point = None;
        let mut main_worst_mm = -1.0_f32;
        let mut main_worst_point = None;

        let main_formula_mm: Option<Vec<Option<(f32, Vec3)>>> =
            if let Some((ref mut dist, origin)) = formula {
                let mut query_points = Vec::new();
                let mut slots = Vec::new();
                for (i, &b) in faces.iter().enumerate() {
                    if b.face != u32::MAX {
                        let p = place(corners(mesh, b.face), b.bary);
                        query_points.push(add(p, origin));
                        slots.push((i, p));
                    }
                }
                let values = if query_points.is_empty() {
                    Vec::new()
                } else {
                    dist(&query_points)?
                };
                let mut mapped = vec![None; faces.len()];
                for ((i, p), d) in slots.into_iter().zip(values) {
                    if d.is_finite() {
                        mapped[i] = Some((d.abs() * 1000.0, p));
                    }
                }
                Some(mapped)
            } else {
                None
            };

        for (i, (&a, &b)) in self.main.iter().zip(&faces).enumerate() {
            let (error, pt) = if let Some(ref fm) = main_formula_mm {
                match fm[i] {
                    Some((mm, p)) => (Some(mm), Some(p)),
                    None => (None, None),
                }
            } else {
                error_at_with_point(a, heavy, target.as_ref(), b, mesh, &self.tree)
            };
            if let Some(mm) = error {
                if mm > maximum {
                    maximum = mm;
                    worst_point = pt;
                }
                if mm > main_worst_mm {
                    main_worst_mm = mm;
                    main_worst_point = pt;
                }
            }
            result.error_mm.push(error);
            let tone = shaded(mesh, &mesh_mats, b, self.view, direction);
            result.shaded.push(tone);
            if b.face == u32::MAX {
                result.quality.push(BACKGROUND);
                continue;
            }

            let vertices = corners(mesh, b.face);
            let projected = vertices.map(|c| self.view.project(c.place));
            let x = (i % PANEL as usize) as f32 + 0.5;
            let y = (i / PANEL as usize) as f32 + 0.5;
            let on_fight_ring = conflict_px.iter().any(|c| {
                let r = (c[0] - x).hypot(c[1] - y);
                (6.0..=8.2).contains(&r)
            });
            let mark = (0..3).any(|j| {
                (projected[j][0] - x).hypot(projected[j][1] - y) < 2.4
                    && marks.contains(&key(vertices[j].place))
            });
            result.quality.push(if on_fight_ring {
                [255, 72, 132]
            } else if fight_mask.get(b.face as usize).copied().unwrap_or(false) {
                [235, 58, 108]
            } else if mark {
                [255, 213, 100]
            } else if bad_sliver[b.face as usize] {
                [216, 79, 74]
            } else {
                tone.map(|c| c / 2 + 25)
            });
        }

        // Render a 2.8x close-up wire crop centred on the worst face fight (if any),
        // otherwise the worst visible error place, or mesh centre.
        let focus_fight = conflict_points.first().copied();
        let focus = focus_fight
            .or_else(|| main_worst_point.filter(|_| main_worst_mm > 0.01))
            .unwrap_or_else(|| mesh.middle());
        let has_crosshair = focus_fight.is_some() || main_worst_mm > 0.01;
        let crop_view = View {
            axes: self.view.axes,
            middle: focus,
            step: self.view.step / 2.8,
            size: PANEL,
        };
        let crop_faces = raster_view(mesh, crop_view);
        let focus_px = crop_view.project(focus);
        for (i, &b) in crop_faces.iter().enumerate() {
            let x = (i % PANEL as usize) as f32 + 0.5;
            let y = (i / PANEL as usize) as f32 + 0.5;
            let dx = (x - focus_px[0]).abs();
            let dy = (y - focus_px[1]).abs();
            let on_crosshair = has_crosshair
                && ((dx < 1.0 && (4.0..=11.0).contains(&dy))
                    || (dy < 1.0 && (4.0..=11.0).contains(&dx)));
            if on_crosshair {
                result.wire.push([255, 110, 96]);
                continue;
            }
            if b.face == u32::MAX {
                result.wire.push(BACKGROUND);
                continue;
            }
            let tone = shaded(mesh, &mesh_mats, b, crop_view, direction);
            let vertices = corners(mesh, b.face);
            let projected = vertices.map(|c| crop_view.project(c.place));
            let [p, q, r] = projected;
            let twice_area = ((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])).abs();
            let distance = (0..3)
                .map(|j| {
                    let edge = sub(projected[(j + 1) % 3], projected[(j + 2) % 3]);
                    b.bary[j] * twice_area / edge[0].hypot(edge[1]).max(1.0e-8)
                })
                .fold(f32::INFINITY, f32::min);
            let line = (distance / 1.05).clamp(0.0, 1.0);
            result.wire.push(tone.map(|c| (28.0 + (c as f32 - 28.0) * line) as u8));
        }

        let mut squared = 0.0_f64;
        let mut count = 0;
        let mut side_query_points = Vec::new();
        let mut side_raw_points = Vec::new();
        for (view, original) in &self.sides {
            let candidate = raster_view(mesh, *view);
            for (&a, b) in original.iter().zip(candidate) {
                if formula.is_some() {
                    if b.face != u32::MAX {
                        let p = place(corners(mesh, b.face), b.bary);
                        side_raw_points.push(p);
                        side_query_points.push(add(p, formula.as_ref().unwrap().1));
                    }
                    if a.face != u32::MAX || b.face != u32::MAX {
                        let a = pixel_normal(heavy, &heavy_mats, a, *view);
                        let b = pixel_normal(mesh, &mesh_mats, b, *view);
                        for i in [0, 2, 4, 6] {
                            let light = light_direction(i);
                            let delta = luminance(a, light) - luminance(b, light);
                            squared += f64::from(delta * delta);
                            count += 1;
                        }
                    }
                } else {
                    let (error, pt) =
                        error_at_with_point(a, heavy, target.as_ref(), b, mesh, &self.tree);
                    if let Some(error) = error {
                        if error > maximum {
                            maximum = error;
                            worst_point = pt;
                        }
                        let a = pixel_normal(heavy, &heavy_mats, a, *view);
                        let b = pixel_normal(mesh, &mesh_mats, b, *view);
                        for i in [0, 2, 4, 6] {
                            let light = light_direction(i);
                            let delta = luminance(a, light) - luminance(b, light);
                            squared += f64::from(delta * delta);
                            count += 1;
                        }
                    }
                }
            }
        }
        if let Some((dist, _)) = formula
            && !side_query_points.is_empty()
        {
            for (d, p) in dist(&side_query_points)?.into_iter().zip(side_raw_points) {
                if d.is_finite() {
                    let mm = d.abs() * 1000.0;
                    if mm > maximum {
                        maximum = mm;
                        worst_point = Some(p);
                    }
                }
            }
        }
        result.metrics.max_sampled_mm = maximum;
        result.metrics.shading_rms = (squared / f64::from(count.max(1))).sqrt() as f32;
        result.worst_point = worst_point;
        Ok(result)
    }

    pub fn turn(&self, heavy: &Mesh, mesh: &Mesh) -> (Vec<[Vec<Pixel>; 2]>, f32) {
        let candidate = raster_view(mesh, self.view);
        let heavy_mats = face_materials(heavy);
        let mesh_mats = face_materials(mesh);
        let mut maximum = 0.0_f32;
        let frames = (0..8)
            .map(|i| {
                let light = light_direction(i);
                let mut a_pixels = Vec::with_capacity(candidate.len());
                let mut b_pixels = Vec::with_capacity(candidate.len());
                for (&a, &b) in self.main.iter().zip(&candidate) {
                    let a = pixel_normal(heavy, &heavy_mats, a, self.view);
                    let b = pixel_normal(mesh, &mesh_mats, b, self.view);
                    let l = luminance(a, light);
                    let r = luminance(b, light);
                    maximum = maximum.max((l - r).abs());
                    a_pixels.push(colour(a, l));
                    b_pixels.push(colour(b, r));
                }
                [a_pixels, b_pixels]
            })
            .collect();
        (frames, maximum)
    }
}

fn face_materials(mesh: &Mesh) -> Vec<usize> {
    let mut mats = vec![0usize; mesh.triangles.len()];
    for part in &mesh.parts {
        let start = part.first as usize;
        let end = (start + part.count as usize).min(mats.len());
        if start < end {
            mats[start..end].fill(part.material as usize);
        }
    }
    mats
}

fn error_at_with_point(
    a: Sample,
    heavy: &Mesh,
    target: Option<&TriMesh>,
    b: Sample,
    mesh: &Mesh,
    source: &TriMesh,
) -> (Option<f32>, Option<Vec3>) {
    let Some(target) = target else {
        if a.face == u32::MAX {
            return (None, None);
        }
        let p = place(corners(heavy, a.face), a.bary);
        return (Some(0.0), Some(p));
    };
    let mut best: Option<(f32, Vec3)> = None;
    for (s, m, other) in [(a, heavy, target), (b, mesh, source)] {
        if s.face == u32::MAX {
            continue;
        }
        let p = place(corners(m, s.face), s.bary);
        let mm = 1000.0
            * other
                .distance_to_local_point(Vector::from_array(p), false)
                .abs();
        if best.is_none_or(|(prev, _)| mm > prev) {
            best = Some((mm, p));
        }
    }
    match best {
        Some((mm, p)) => (Some(mm), Some(p)),
        None => (None, None),
    }
}

fn pixel_normal(mesh: &Mesh, materials: &[usize], sample: Sample, view: View) -> Option<Vec3> {
    if sample.face == u32::MAX {
        return None;
    }
    let vertices = corners(mesh, sample.face);
    let n: Vec3 = std::array::from_fn(|i| dot(vertices.map(|c| c.normal[i]), sample.bary));
    let mut n = if dot(n, n) > 1e-10 {
        normalize(n)
    } else {
        view.axes[2]
    };
    if let Some(&mat_idx) = materials.get(sample.face as usize)
        && let Some(mat) = mesh.materials.get(mat_idx)
        && let Some((paint, strength)) = mat.normal_picture
        && let Some(pic) = mesh.pictures.get(paint.picture as usize)
    {
        let uv = std::array::from_fn(|i| dot(vertices.map(|c| c.uv[i]), sample.bary));
        let map = source_picture(pic, paint, uv, true).map(|v| 2.0 * v - 1.0);
        let (t, b) = tangent(vertices, n);
        if t.iter().all(|v| v.is_finite()) && b.iter().all(|v| v.is_finite()) {
            let perturbed = add(
                scale(n, map[2]),
                add(scale(t, strength * map[0]), scale(b, strength * map[1])),
            );
            if dot(perturbed, perturbed) > 1e-10 {
                n = normalize(perturbed);
            }
        }
    }
    Some(view.axes.map(|axis| dot(axis, n)))
}

fn light_direction(i: u32) -> Vec3 {
    let radians = (i as f32 - 1.0) * std::f32::consts::FRAC_PI_4 - 0.8;
    let (sin, cos) = radians.sin_cos();
    [0.94 * cos, 0.94 * sin, 0.34]
}

fn luminance(normal: Option<Vec3>, direction: Vec3) -> f32 {
    normal.map_or(0.0, |n| 0.16 + 0.8 * dot(n, direction).max(0.0))
}

fn colour(normal: Option<Vec3>, level: f32) -> Pixel {
    normal.map_or(BACKGROUND, |_| {
        [235.0, 212.0, 186.0].map(|c| (c * level.sqrt()) as u8)
    })
}

fn shaded(
    mesh: &Mesh,
    materials: &[usize],
    sample: Sample,
    view: View,
    direction: Vec3,
) -> Pixel {
    let n = pixel_normal(mesh, materials, sample, view);
    colour(n, luminance(n, direction))
}
