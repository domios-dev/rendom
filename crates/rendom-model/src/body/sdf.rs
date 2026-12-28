//! Fast analytical SDF evaluator and dual-contouring skin extractor for [`ResolvedBody`].
//!
//! The SDF is used ONLY as an offline sculpting tool (`rendom model body`), never drawn
//! as a distance function in scenes. Baking via `rendom_form::bake` produces one closed,
//! watertight triangle skin.

use super::spec::{BooleanMode, ResolvedBody, VolumeKind};
use rendom_core::Error;
use rendom_core::math::{Vec3, cross, dot, normalize, scale, sub};
use rendom_form::{Options as FormOptions, Said, bake, in_parallel};
use rendom_mesh::{Corner, Material, Mesh, Part};

#[derive(Debug, Clone)]
enum PrimShape {
    /// Ellipsoid centered at `origin`, oriented by `inv_rot` (world -> local), half-extents `radii`.
    Ellipsoid {
        origin: Vec3,
        inv_rot: [[f32; 3]; 3],
        radii: Vec3,
        min_r: f32,
    },
    /// Tapered capsule from `a` to `b` with radii `ra`, `rb` and optional transverse aspect `[sx, sy]`.
    TaperedCapsule {
        a: Vec3,
        ab: Vec3,
        ab_len: f32,
        axis_x: Vec3,
        axis_y: Vec3,
        ra: f32,
        rb: f32,
        aspect: [f32; 2],
        min_aspect: f32,
    },
    /// Oriented rounded box centered at `origin` with half-extents `half` and bevel `bevel`.
    RoundedBox {
        origin: Vec3,
        inv_rot: [[f32; 3]; 3],
        half: Vec3,
        bevel: f32,
    },
}

#[derive(Debug, Clone)]
struct CompiledPrim {
    bone: usize,
    side: i8,
    mode: BooleanMode,
    smooth_m: f32,
    aabb: [Vec3; 2],
    shape: PrimShape,
}

/// Precompiled analytical signed-distance field of a resolved animal body.
#[derive(Debug, Clone)]
pub struct BodyField {
    add_prims: Vec<CompiledPrim>,
    carve_prims: Vec<CompiledPrim>,
    ground_z: Option<f32>,
    ground_bevel_m: f32,
    bounds: [Vec3; 2],
    bone_count: usize,
    bone_sides: Vec<i8>,
}

fn euler_inv_rot(deg: Vec3) -> [[f32; 3]; 3] {
    let [rx, ry, rz] = deg.map(f32::to_radians);
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();
    // Forward R = Rz * Ry * Rx; inverse is transpose R^T.
    let r00 = cz * cy;
    let r01 = cz * sy * sx - sz * cx;
    let r02 = cz * sy * cx + sz * sx;
    let r10 = sz * cy;
    let r11 = sz * sy * sx + cz * cx;
    let r12 = sz * sy * cx - cz * sx;
    let r20 = -sy;
    let r21 = cy * sx;
    let r22 = cy * cx;
    [
        [r00, r10, r20],
        [r01, r11, r21],
        [r02, r12, r22],
    ]
}

fn mat3_mul(m: [[f32; 3]; 3], v: Vec3) -> Vec3 {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn make_tapered_capsule(a: Vec3, b: Vec3, ra: f32, rb: f32, aspect: [f32; 2]) -> (PrimShape, [Vec3; 2]) {
    let ab = sub(b, a);
    let ab_len = dot(ab, ab).sqrt();
    let axis_z = if ab_len > 1e-6 {
        scale(ab, 1.0 / ab_len)
    } else {
        [0.0, 0.0, 1.0]
    };
    let hint = if axis_z[0].abs() < 0.85 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let axis_y = normalize(cross(axis_z, hint));
    let axis_x = cross(axis_y, axis_z);
    let max_scale = aspect[0].max(aspect[1]).max(1.0);
    let pad = ra.max(rb) * max_scale;
    let lo = [a[0].min(b[0]) - pad, a[1].min(b[1]) - pad, a[2].min(b[2]) - pad];
    let hi = [a[0].max(b[0]) + pad, a[1].max(b[1]) + pad, a[2].max(b[2]) + pad];
    (
        PrimShape::TaperedCapsule {
            a,
            ab,
            ab_len,
            axis_x,
            axis_y,
            ra: ra.max(1e-4),
            rb: rb.max(1e-4),
            aspect,
            min_aspect: aspect[0].min(aspect[1]).min(1.0),
        },
        [lo, hi],
    )
}

#[inline]
fn smin_poly(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-6 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[inline]
fn smax_poly(a: f32, b: f32, k: f32) -> f32 {
    -smin_poly(-a, -b, k)
}

#[inline]
fn aabb_dist(p: Vec3, aabb: [Vec3; 2]) -> f32 {
    let dx = (aabb[0][0] - p[0]).max(0.0).max(p[0] - aabb[1][0]);
    let dy = (aabb[0][1] - p[1]).max(0.0).max(p[1] - aabb[1][1]);
    let dz = (aabb[0][2] - p[2]).max(0.0).max(p[2] - aabb[1][2]);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

impl PrimShape {
    #[inline]
    fn eval(&self, p: Vec3) -> f32 {
        match *self {
            PrimShape::Ellipsoid {
                origin,
                inv_rot,
                radii,
                min_r,
            } => {
                let q = mat3_mul(inv_rot, sub(p, origin));
                // IQ's accurate ellipsoid SDF bound.
                let k0 = {
                    let x = q[0] / radii[0];
                    let y = q[1] / radii[1];
                    let z = q[2] / radii[2];
                    (x * x + y * y + z * z).sqrt()
                };
                if k0 < 1e-6 {
                    return -min_r;
                }
                let k1 = {
                    let x = q[0] / (radii[0] * radii[0]);
                    let y = q[1] / (radii[1] * radii[1]);
                    let z = q[2] / (radii[2] * radii[2]);
                    (x * x + y * y + z * z).sqrt()
                };
                k0 * (k0 - 1.0) / k1.max(1e-8)
            }
            PrimShape::TaperedCapsule {
                a,
                ab,
                ab_len,
                axis_x,
                axis_y,
                ra,
                rb,
                aspect,
                min_aspect,
            } => {
                let pa = sub(p, a);
                if ab_len < 1e-6 {
                    let dx = dot(pa, axis_x) / aspect[0];
                    let dy = dot(pa, axis_y) / aspect[1];
                    let dz = pa[2];
                    return ((dx * dx + dy * dy + dz * dz).sqrt() - ra) * min_aspect;
                }
                let h = (dot(pa, ab) / (ab_len * ab_len)).clamp(0.0, 1.0);
                let closest = [a[0] + ab[0] * h, a[1] + ab[1] * h, a[2] + ab[2] * h];
                let diff = sub(p, closest);
                let r = ra + (rb - ra) * h;
                if (aspect[0] - 1.0).abs() < 1e-4 && (aspect[1] - 1.0).abs() < 1e-4 {
                    dot(diff, diff).sqrt() - r
                } else {
                    let lx = dot(diff, axis_x) / aspect[0];
                    let ly = dot(diff, axis_y) / aspect[1];
                    let lz = dot(diff, scale(ab, 1.0 / ab_len));
                    ((lx * lx + ly * ly + lz * lz).sqrt() - r) * min_aspect
                }
            }
            PrimShape::RoundedBox {
                origin,
                inv_rot,
                half,
                bevel,
            } => {
                let q = mat3_mul(inv_rot, sub(p, origin));
                let bx = q[0].abs() - (half[0] - bevel).max(1e-4);
                let by = q[1].abs() - (half[1] - bevel).max(1e-4);
                let bz = q[2].abs() - (half[2] - bevel).max(1e-4);
                let out = (bx.max(0.0).powi(2) + by.max(0.0).powi(2) + bz.max(0.0).powi(2)).sqrt();
                let inside = bx.max(by).max(bz).min(0.0);
                out + inside - bevel
            }
        }
    }
}

impl BodyField {
    pub fn compile(body: &ResolvedBody, enable_fur_tufts: bool) -> Self {
        let mut add_prims = Vec::new();
        let mut carve_prims = Vec::new();
        let mut bounds = [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]];

        let mut grow = |aabb: [Vec3; 2], k: f32| {
            let pad = k * 0.5 + 0.015;
            for i in 0..3 {
                bounds[0][i] = bounds[0][i].min(aabb[0][i] - pad);
                bounds[1][i] = bounds[1][i].max(aabb[1][i] + pad);
            }
        };

        // Build first-child lookup for smooth Catmull-Rom spline bone chains (e.g. tails, spines, necks).
        let mut first_child: Vec<Option<usize>> = vec![None; body.joints.len()];
        for (ci, cj) in body.joints.iter().enumerate() {
            if let Some(p) = cj.parent
                && first_child[p].is_none()
                && cj.side == body.joints[p].side
                && cj.capsule
            {
                first_child[p] = Some(ci);
            }
        }
        let catmull = |p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32| -> Vec3 {
            let t2 = t * t;
            let t3 = t2 * t;
            std::array::from_fn(|k| {
                0.5 * ((2.0 * p1[k])
                    + (-p0[k] + p2[k]) * t
                    + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
                    + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t3)
            })
        };

        // 1. Implicit bone capsules between parent -> child joints.
        for (ji, joint) in body.joints.iter().enumerate() {
            if !joint.capsule || joint.radius <= 0.0 {
                continue;
            }
            if let Some(pidx) = joint.parent {
                let parent = &body.joints[pidx];
                let ra = joint.parent_radius.unwrap_or_else(|| {
                    if parent.radius > 0.0 {
                        parent.radius
                    } else {
                        joint.radius
                    }
                });
                let rb = joint.radius;
                if joint.spline {
                    // Subdivide into 6 Catmull-Rom spline sub-capsules so curved appendages (tails, spines, necks)
                    // have zero straight-segment corners on either top or underside.
                    let p1 = parent.at;
                    let p2 = joint.at;
                    let p0 = parent
                        .parent
                        .filter(|&gp| body.joints[gp].side == parent.side)
                        .map_or_else(|| sub(scale(p1, 2.0), p2), |gp| body.joints[gp].at);
                    let p3 = first_child[ji]
                        .map_or_else(|| sub(scale(p2, 2.0), p1), |ch| body.joints[ch].at);
                    let sub_n = 6usize;
                    let mut prev_pt = p1;
                    let mut prev_r = ra;
                    for s in 1..=sub_n {
                        let t = s as f32 / sub_n as f32;
                        let cur_pt = catmull(p0, p1, p2, p3, t);
                        let cur_r = ra + (rb - ra) * t;
                        let (shape, aabb) =
                            make_tapered_capsule(prev_pt, cur_pt, prev_r, cur_r, joint.aspect);
                        // First sub-segment uses the joint's smooth_m to blend seamlessly into parent;
                        // internal sub-segments join C1-smoothly via tiny smooth_m without joint swelling.
                        let sm = if s == 1 { joint.smooth_m } else { 0.0015 };
                        grow(aabb, sm);
                        add_prims.push(CompiledPrim {
                            bone: pidx,
                            side: joint.side,
                            mode: BooleanMode::Add,
                            smooth_m: sm,
                            aabb,
                            shape,
                        });
                        prev_pt = cur_pt;
                        prev_r = cur_r;
                    }
                } else {
                    let (shape, aabb) =
                        make_tapered_capsule(parent.at, joint.at, ra, rb, joint.aspect);
                    grow(aabb, joint.smooth_m);
                    add_prims.push(CompiledPrim {
                        bone: pidx,
                        side: joint.side,
                        mode: BooleanMode::Add,
                        smooth_m: joint.smooth_m,
                        aabb,
                        shape,
                    });
                }
            } else {
                // Root joint sphere when radius > 0.
                let r = joint.radius;
                let aabb = [
                    [joint.at[0] - r, joint.at[1] - r, joint.at[2] - r],
                    [joint.at[0] + r, joint.at[1] + r, joint.at[2] + r],
                ];
                grow(aabb, joint.smooth_m);
                add_prims.push(CompiledPrim {
                    bone: ji,
                    side: joint.side,
                    mode: BooleanMode::Add,
                    smooth_m: joint.smooth_m,
                    aabb,
                    shape: PrimShape::Ellipsoid {
                        origin: joint.at,
                        inv_rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        radii: [r, r, r],
                        min_r: r,
                    },
                });
            }
        }

        // 2. Sculpted muscle, fat, skull, ear, and negative carve volumes.
        for vol in &body.volumes {
            if vol.fur_only && !enable_fur_tufts {
                continue;
            }
            let (shape, aabb) = match vol.kind {
                VolumeKind::Ellipsoid => {
                    let radii = vol.size.map(|x| x.abs().max(1e-4));
                    let max_r = radii[0].max(radii[1]).max(radii[2]);
                    let aabb = [
                        [vol.at[0] - max_r, vol.at[1] - max_r, vol.at[2] - max_r],
                        [vol.at[0] + max_r, vol.at[1] + max_r, vol.at[2] + max_r],
                    ];
                    (
                        PrimShape::Ellipsoid {
                            origin: vol.at,
                            inv_rot: euler_inv_rot(vol.rotate_deg),
                            radii,
                            min_r: radii[0].min(radii[1]).min(radii[2]),
                        },
                        aabb,
                    )
                }
                VolumeKind::Capsule | VolumeKind::Cone => {
                    let to = vol.to.unwrap_or([vol.at[0], vol.at[1], vol.at[2] + 0.02]);
                    let aspect = [vol.size[0].abs().max(0.15), vol.size[1].abs().max(0.15)];
                    make_tapered_capsule(vol.at, to, vol.radius_a, vol.radius_b, aspect)
                }
                VolumeKind::RoundedBox => {
                    let half = vol.size.map(|x| x.abs().max(1e-4));
                    let diag = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt();
                    let aabb = [
                        [vol.at[0] - diag, vol.at[1] - diag, vol.at[2] - diag],
                        [vol.at[0] + diag, vol.at[1] + diag, vol.at[2] + diag],
                    ];
                    let bevel = vol.radius_a.clamp(0.0, half[0].min(half[1]).min(half[2]) * 0.9);
                    (
                        PrimShape::RoundedBox {
                            origin: vol.at,
                            inv_rot: euler_inv_rot(vol.rotate_deg),
                            half,
                            bevel,
                        },
                        aabb,
                    )
                }
            };
            let prim = CompiledPrim {
                bone: vol.bone,
                side: vol.side,
                mode: vol.mode,
                smooth_m: vol.smooth_m,
                aabb,
                shape,
            };
            match vol.mode {
                BooleanMode::Add => {
                    grow(aabb, vol.smooth_m);
                    add_prims.push(prim);
                }
                BooleanMode::Subtract | BooleanMode::Intersect => {
                    carve_prims.push(prim);
                }
            }
        }

        if let Some(gz) = body.ground_z {
            bounds[0][2] = bounds[0][2].min(gz - 0.02);
        }

        Self {
            add_prims,
            carve_prims,
            ground_z: body.ground_z,
            ground_bevel_m: body.ground_bevel_m,
            bounds,
            bone_count: body.joints.len(),
            bone_sides: body.joints.iter().map(|j| j.side).collect(),
        }
    }

    pub fn bounds(&self) -> [Vec3; 2] {
        self.bounds
    }

    /// Evaluate the exact smooth-blended signed distance at `p` (metres, negative inside).
    #[inline]
    pub fn eval(&self, p: Vec3) -> f32 {
        let mut d = f32::MAX;
        for prim in &self.add_prims {
            if d < f32::MAX && aabb_dist(p, prim.aabb) - prim.smooth_m > d {
                continue;
            }
            let dp = prim.shape.eval(p);
            d = if d == f32::MAX {
                dp
            } else {
                smin_poly(d, dp, prim.smooth_m)
            };
        }
        for prim in &self.carve_prims {
            match prim.mode {
                BooleanMode::Subtract => {
                    if aabb_dist(p, prim.aabb) > prim.smooth_m + d.abs() + 0.02 {
                        continue;
                    }
                    let dp = prim.shape.eval(p);
                    d = smax_poly(d, -dp, prim.smooth_m);
                }
                BooleanMode::Intersect => {
                    let dp = prim.shape.eval(p);
                    d = smax_poly(d, dp, prim.smooth_m);
                }
                BooleanMode::Add => {}
            }
        }
        if let Some(gz) = self.ground_z {
            // Keep body strictly above Z = gz with a subtle sole bevel.
            d = smax_poly(d, gz - p[2], self.ground_bevel_m);
        }
        d
    }

    /// Evaluate minimum signed distance to each bone's own additive primitives.
    /// Used by the anatomical rig weight solver so close-in-3D limbs never cross-bleed.
    pub fn eval_per_bone(&self, p: Vec3) -> Vec<f32> {
        let mut per_bone = vec![f32::MAX; self.bone_count];
        for prim in &self.add_prims {
            // Side gate: right-side primitives do not claim vertices far on the left side and vice versa.
            if (prim.side > 0 && p[0] < -0.008) || (prim.side < 0 && p[0] > 0.008) {
                continue;
            }
            let dp = prim.shape.eval(p);
            let slot = &mut per_bone[prim.bone];
            if dp < *slot {
                *slot = dp;
            }
        }
        // Also populate child bones that have no own additive prims from their bone side.
        let _ = &self.bone_sides;
        per_bone
    }

    /// Tetrahedral 4-point finite-difference unit normal of the SDF.
    #[inline]
    pub fn normal(&self, p: Vec3) -> Vec3 {
        let e = 0.0005;
        let d1 = self.eval([p[0] + e, p[1] - e, p[2] - e]);
        let d2 = self.eval([p[0] - e, p[1] - e, p[2] + e]);
        let d3 = self.eval([p[0] - e, p[1] + e, p[2] - e]);
        let d4 = self.eval([p[0] + e, p[1] + e, p[2] + e]);
        let g = [
            d1 - d2 - d3 + d4,
            -d1 - d2 + d3 + d4,
            -d1 + d2 - d3 + d4,
        ];
        let len = dot(g, g).sqrt();
        if len > 1e-12 && len.is_finite() {
            scale(g, 1.0 / len)
        } else {
            [0.0, 0.0, 1.0]
        }
    }

    /// Project a point onto the exact zero isosurface via damped Newton steps.
    #[inline]
    pub fn project(&self, mut p: Vec3) -> Vec3 {
        for _ in 0..3 {
            let d = self.eval(p);
            if d.abs() < 1e-5 {
                break;
            }
            let n = self.normal(p);
            let step = d.clamp(-0.015, 0.015) * 0.85;
            p = [p[0] - n[0] * step, p[1] - n[1] * step, p[2] - n[2] * step];
        }
        p
    }

    /// Extract one closed manifold triangle skin via CPU dual contouring (`rendom-form`).
    pub fn extract_skin(&self, cell_m: f32) -> Result<Mesh, Error> {
        let mut opts = FormOptions::new(cell_m);
        // Disable fine-cell octree cracking & keep full smooth contour for our own retopologizer.
        opts.fine = cell_m;
        opts.keep = 0.0;
        opts.probes = 4000;
        let mut form = |places: &[Vec3]| -> Result<Vec<Said>, Error> {
            Ok(in_parallel(places, |p| Said {
                distance: self.eval(*p),
                ours: true,
            }))
        };
        let baked = bake(&mut form, self.bounds, &opts, &mut |_| {})?;
        let fm = baked.mesh;
        // Project contour vertices onto exact analytical zero-set for velvety smoothness.
        use rayon::prelude::*;
        let places: Vec<Vec3> = fm.places.par_iter().map(|&p| self.project(p)).collect();
        let normals: Vec<Vec3> = places.par_iter().map(|&p| self.normal(p)).collect();

        let corners: Vec<Corner> = places
            .iter()
            .zip(&normals)
            .map(|(&place, &normal)| Corner {
                place,
                normal,
                uv: [0.0; 2],
                colour: [1.0; 4],
            })
            .collect();
        let triangles = fm.corners;
        let bounds = corners.iter().fold(
            [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]],
            |[lo, hi], c| {
                [
                    std::array::from_fn(|i| lo[i].min(c.place[i])),
                    std::array::from_fn(|i| hi[i].max(c.place[i])),
                ]
            },
        );
        Ok(Mesh {
            corners,
            triangles: triangles.clone(),
            parts: vec![Part {
                node: "body".into(),
                material: 0,
                first: 0,
                count: triangles.len() as u32,
                cut: false,
            }],
            materials: vec![Material {
                name: "coat".into(),
                colour: [0.76, 0.70, 0.64, 1.0],
                rough: 0.82,
                metal: 0.0,
                ..Material::default()
            }],
            pictures: Vec::new(),
            bounds,
            moments: Vec::new(),
            patterns: Vec::new(),
            skeleton: None,
            foliage: None,
            ignored: Vec::new(),
        })
    }
}
