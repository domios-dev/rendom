//! Pure deterministic CPU renderers that draw ONLY from baked files (`.rdl`, `.paths.json`,
//! `.table.json`) with ZERO font dependency.
//!
//! Used to prove the baked layers until the shapes task wires data layers into the GPU renderer:
//! - Glowing sign standing in a winter night scene (`render_glow_sign_scene`)
//! - Solid 3D bevelled letters with real raymarched shadows (`render_solid_shadow_scene`)
//! - Stroke-by-stroke hand-writing animation frame at any standalone moment (`render_writing_frame`)
//! - Point cloud fall-apart-and-return frame (`render_points_frame`)
//! - 2D contrast panel & mask renderer (`render_contrast_panel`)

use crate::distance::DistanceLayer;
use crate::error::engine;
use crate::knobs::LetteringSettings;
use crate::paths::PathSet;
use crate::points::scatter_and_return;
use rendom_core::math::{Vec3, add, dot, normalize, scale};
use rendom_core::{Camera, Error, Table, random};
use rendom_image::{ColorSpace, Extent2D, Image, PixelFormat, linear_to_srgb};

/// Output of a scene render: sRGB colour image + single-channel `R32F` word coverage mask.
#[derive(Debug, Clone)]
pub struct RenderedPicture {
    /// Final display sRGB `Rgb8` picture.
    pub color: Image,
    /// Word coverage mask (`R32F`, `ColorSpace::Data`, `[0, 1]`).
    pub mask: Image,
}

/// Renders a baked distance layer as a **glowing sign** standing in a moody winter night scene
/// (sky gradient, painted dusk clouds, drifting snow specks, dark silhouette ridge & towers).
///
/// Requires NO font file. Pure deterministic function of the baked `DistanceLayer` and `settings`.
pub fn render_glow_sign_scene(
    layer: &DistanceLayer,
    settings: &LetteringSettings,
    width: u32,
    height: u32,
) -> Result<RenderedPicture, Error> {
    let w = width as usize;
    let h = height as usize;
    let aspect = width as f32 / height as f32;

    // Adapt vertical placement to portrait (upper-third title over winter scene) vs landscape (centered tile).
    let text_w = (layer.ink_bounds[2] - layer.ink_bounds[0]).max(0.1);
    let text_h = (layer.ink_bounds[3] - layer.ink_bounds[1]).max(0.1);
    let portrait = height > width;
    let tan_half = (30.0f32.to_radians() * 0.5).tan();
    let dist_for_w = (text_w / if portrait { 0.74 } else { 0.76 }) / (2.0 * tan_half * aspect);
    let dist_for_h = (text_h / if portrait { 0.28 } else { 0.66 }) / (2.0 * tan_half);
    let cam_dist = dist_for_w.max(dist_for_h);
    let sign_center = if portrait {
        [0.0f32, 0.0, cam_dist * tan_half * 0.42]
    } else {
        [0.0f32, 0.0, 0.0]
    };
    let camera = Camera {
        pos: [0.0, -cam_dist, 0.0],
        target: [0.0, 0.0, 0.0],
        vfov: 30.0,
        focus: cam_dist,
        aperture: 0.0,
        shift: [0.0, 0.0],
    };

    let h_m = layer.cap_height;
    let weight_off = settings.weight_offset_m(h_m);
    let halo_m = settings.halo_m(h_m).max(1e-4);
    // Perceptually linear glow intensity curve across 0.0 .. 1.0 .. 2.0 stops.
    let glow_norm = (settings.glow / 2.0).clamp(0.0, 1.0);
    let core_boost = 0.34 + 1.28 * glow_norm;
    let halo_strength = 0.0 + 0.62 * glow_norm.powf(0.85);

    let mut rgb_out = vec![0u8; w * h * 3];
    let mut mask_out = vec![0.0f32; w * h];

    let px_size_at_sign = camera.pixel_size(cam_dist, height);
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(1);
    let rows_per_chunk = h.div_ceil(n_threads).max(1);

    std::thread::scope(|scope| {
        for (chunk_idx, (rgb_chunk, mask_chunk)) in rgb_out
            .chunks_mut(rows_per_chunk * w * 3)
            .zip(mask_out.chunks_mut(rows_per_chunk * w))
            .enumerate()
        {
            let row_start = chunk_idx * rows_per_chunk;
            let row_count = mask_chunk.len() / w;
            scope.spawn(move || {
                for local_y in 0..row_count {
                    let py = row_start + local_y;
                    let v = (py as f32 + 0.5) / h as f32;
                    for px in 0..w {
                        let u = (px as f32 + 0.5) / w as f32;
                        let dir = camera.direction([u, v], aspect);

                        let mut col = winter_night_backdrop(u, v, portrait);

                        if dir[1] > 1e-5 {
                            let t = (sign_center[1] - camera.pos[1]) / dir[1];
                            let hit = add(camera.pos, scale(dir, t));
                            let lx = hit[0] - sign_center[0];
                            let lz = hit[2] - sign_center[2];

                            let d_sharp = layer.sample_sharp(lx, lz) - weight_off;
                            let d_true = (layer.sample_true(lx, lz) - weight_off).max(0.0);

                            let aa = (px_size_at_sign * 0.65).max(1e-5);
                            let coverage = smoothstep(aa, -aa, d_sharp);
                            mask_chunk[local_y * w + px] = coverage;

                            if halo_strength > 1e-4 && d_true < halo_m * 4.5 {
                                let g_near = (-d_true / halo_m).exp();
                                let g_wide = (-(d_true / (halo_m * 2.4)).powi(2)).exp();
                                let aura = halo_strength * (0.68 * g_near + 0.32 * g_wide);
                                let aura_col = [1.0, 0.80, 0.48];
                                col[0] += aura * aura_col[0];
                                col[1] += aura * aura_col[1];
                                col[2] += aura * aura_col[2];
                            }

                            if coverage > 1e-4 {
                                let inner = (-d_sharp / (h_m * 0.06)).clamp(0.0, 1.0);
                                let letter_col = [
                                    (0.95 + 0.08 * inner) * core_boost,
                                    (0.84 + 0.08 * inner) * core_boost,
                                    (0.64 + 0.10 * inner) * core_boost,
                                ];
                                col[0] = col[0] * (1.0 - coverage) + letter_col[0] * coverage;
                                col[1] = col[1] * (1.0 - coverage) + letter_col[1] * coverage;
                                col[2] = col[2] * (1.0 - coverage) + letter_col[2] * coverage;
                            }
                        }

                        let snow = snow_speck(u, v, width, height);
                        if snow > 0.0 {
                            col[0] += snow * 0.65;
                            col[1] += snow * 0.72;
                            col[2] += snow * 0.84;
                        }

                        let mapped = tone_map_srgb(col);
                        let o = (local_y * w + px) * 3;
                        rgb_chunk[o] = mapped[0];
                        rgb_chunk[o + 1] = mapped[1];
                        rgb_chunk[o + 2] = mapped[2];
                    }
                }
            });
        }
    });

    let extent = Extent2D::new(width, height).map_err(img_err)?;
    let color =
        Image::from_u8(extent, PixelFormat::Rgb8, ColorSpace::Srgb, rgb_out).map_err(img_err)?;
    let mask =
        Image::from_f32(extent, PixelFormat::R32F, ColorSpace::Data, mask_out).map_err(img_err)?;
    Ok(RenderedPicture { color, mask })
}

/// Renders a baked distance layer as **solid 3D extruded bevelled letters with a real raymarched
/// shadow** cast onto a lit architectural stone wall and snowy plinth behind/below them.
///
/// Requires NO font file. Pure deterministic sphere-tracing on `DistanceLayer::sample_solid_3d`.
pub fn render_solid_shadow_scene(
    layer: &DistanceLayer,
    settings: &LetteringSettings,
    width: u32,
    height: u32,
) -> Result<RenderedPicture, Error> {
    let w = width as usize;
    let h = height as usize;
    let aspect = width as f32 / height as f32;

    let h_m = layer.cap_height;
    let text_w = (layer.ink_bounds[2] - layer.ink_bounds[0]).max(0.1);
    let text_h = (layer.ink_bounds[3] - layer.ink_bounds[1]).max(0.1);
    let thickness_m = settings.thickness_m(h_m);
    let bevel_m = settings.effective_bevel_m(h_m);
    let weight_off = settings.weight_offset_m(h_m);

    // Place the solid letters standing upright above a stone ledge and slightly forward of a
    // dark slate masonry wall so the warm key light casts a bold, grounded 3D shadow.
    let portrait = height > width;
    let wall_y = thickness_m * 0.5 + h_m * if portrait { 0.36 } else { 0.32 };
    let plinth_z = layer.ink_bounds[1] - h_m * if portrait { 0.32 } else { 0.28 };

    // Three-quarter camera angle so thickness, bevel highlight, and cast shadow all read clearly.
    let tan_half = (30.0f32.to_radians() * 0.5).tan();
    let dist_for_w = (text_w / if portrait { 0.76 } else { 0.78 }) / (2.0 * tan_half * aspect);
    let dist_for_h = (text_h / if portrait { 0.32 } else { 0.64 }) / (2.0 * tan_half);
    let cam_dist = dist_for_w.max(dist_for_h);
    let side_angle = if portrait { 0.24f32 } else { 0.42f32 };
    let camera = Camera {
        pos: [
            -cam_dist * side_angle.sin(),
            -cam_dist * side_angle.cos(),
            text_h * if portrait { 0.10 } else { 0.22 },
        ],
        target: [text_w * 0.04, wall_y * 0.20, -text_h * 0.04],
        vfov: 30.0,
        focus: cam_dist,
        aperture: 0.0,
        shift: [0.0, 0.0],
    };

    // Warm golden key light from upper-left-front casting crisp soft shadows to lower-right-back.
    let light_dir = normalize([-0.42, -0.60, 0.68]);
    let light_col = [1.85f32, 1.62, 1.32];
    let rim_dir = normalize([0.65, -0.30, 0.42]);
    let rim_col = [0.32f32, 0.48, 0.76];
    let sky_fill = [0.11f32, 0.145, 0.21];

    // Tight 3D AABB around the extruded letters for fast ray-box skipping.
    let box_pad = h_m * 0.15;
    let bmin = [
        layer.ink_bounds[0] - box_pad,
        -thickness_m * 0.5 - box_pad,
        layer.ink_bounds[1] - box_pad,
    ];
    let bmax = [
        layer.ink_bounds[2] + box_pad,
        thickness_m * 0.5 + box_pad,
        layer.ink_bounds[3] + box_pad,
    ];

    let eps = (h_m * 0.0018).max(1e-4);
    let mut rgb_out = vec![0u8; w * h * 3];
    let mut mask_out = vec![0.0f32; w * h];

    let eval_letters =
        |p: Vec3| -> f32 { layer.sample_solid_3d(p, thickness_m, bevel_m, weight_off) };

    let scene_sdf = |p: Vec3| -> (f32, u8) {
        let d_let = eval_letters(p);
        let d_wall = wall_y - p[1];
        let d_plinth = p[2] - plinth_z;
        if d_let <= d_wall && d_let <= d_plinth {
            (d_let, 1) // 1 = solid letters
        } else if d_plinth <= d_wall {
            (d_plinth, 2) // 2 = snowy stone plinth
        } else {
            (d_wall, 3) // 3 = slate backdrop wall
        }
    };

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(1);
    let rows_per_chunk = h.div_ceil(n_threads).max(1);
    let eval_ref = &eval_letters;
    let scene_ref = &scene_sdf;

    std::thread::scope(|scope| {
        for (chunk_idx, (rgb_chunk, mask_chunk)) in rgb_out
            .chunks_mut(rows_per_chunk * w * 3)
            .zip(mask_out.chunks_mut(rows_per_chunk * w))
            .enumerate()
        {
            let row_start = chunk_idx * rows_per_chunk;
            let row_count = mask_chunk.len() / w;
            scope.spawn(move || {
                for local_y in 0..row_count {
                    let py = row_start + local_y;
                    let v = (py as f32 + 0.5) / h as f32;
                    for px in 0..w {
                        let u = (px as f32 + 0.5) / w as f32;
                        let rd = camera.direction([u, v], aspect);
                        let ro = camera.pos;

                        let t_wall = if rd[1] > 1e-5 {
                            (wall_y - ro[1]) / rd[1]
                        } else {
                            200.0
                        };
                        let t_plinth = if rd[2] < -1e-5 {
                            (plinth_z - ro[2]) / rd[2]
                        } else {
                            200.0
                        };
                        let t_bg = t_wall.min(t_plinth).max(0.0);

                        let mut hit_mat = 0u8;
                        let mut hit_t = t_bg;

                        if let Some((t_enter, t_exit)) = ray_aabb(ro, rd, bmin, bmax) {
                            let t_start = t_enter.max(0.0);
                            let t_end = t_exit.min(t_bg);
                            if t_start < t_end {
                                let mut t = t_start;
                                for _ in 0..96 {
                                    let p = add(ro, scale(rd, t));
                                    let d = eval_ref(p);
                                    if d < eps {
                                        hit_mat = 1;
                                        hit_t = t;
                                        break;
                                    }
                                    t += (d * 0.85).max(eps * 0.75);
                                    if t > t_end {
                                        break;
                                    }
                                }
                            }
                        }

                        if hit_mat == 0 && t_bg < 199.0 {
                            hit_mat = if t_plinth < t_wall { 2 } else { 3 };
                        }

                        let col = if hit_mat == 0 {
                            winter_night_backdrop(u, v, portrait)
                        } else {
                            let hp = add(ro, scale(rd, hit_t));
                            let (normal, albedo, rough): (Vec3, [f32; 3], f32) = match hit_mat {
                                1 => {
                                    mask_chunk[local_y * w + px] = 1.0;
                                    let n = sdf_normal(hp, eps * 1.4, eval_ref);
                                    let grain = 0.94
                                        + 0.06
                                            * value_noise3(hp[0] * 4.5, hp[1] * 4.5, hp[2] * 4.5);
                                    // Warm carved limestone/ivory letters with crisp bevel specular response.
                                    (
                                        [n[0], n[1], n[2]],
                                        [0.88 * grain, 0.81 * grain, 0.69 * grain],
                                        0.26,
                                    )
                                }
                                2 => {
                                    let n_grain = value_noise3(hp[0] * 1.8, hp[1] * 1.8, 0.5);
                                    let stone = [
                                        0.10 + 0.04 * n_grain,
                                        0.13 + 0.05 * n_grain,
                                        0.19 + 0.06 * n_grain,
                                    ];
                                    ([0.0, 0.0, 1.0], stone, 0.72)
                                }
                                _ => {
                                    // Seamless dark-slate masonry wall (rem_euclid works on negative X & Z!).
                                    let course_f = hp[2] / (h_m * 0.48);
                                    let course = course_f.floor() as i32;
                                    let stagger = if course.rem_euclid(2) == 0 { 0.0 } else { 0.5 };
                                    let bx = (hp[0] / (h_m * 1.05) + stagger).rem_euclid(1.0);
                                    let bz = course_f.rem_euclid(1.0);
                                    let mortar =
                                        if bx < 0.035 || bx > 0.965 || bz < 0.055 || bz > 0.945 {
                                            0.52
                                        } else {
                                            1.0
                                        };
                                    let block_id = ((hp[0] / (h_m * 1.05) + stagger).floor() as i32)
                                        .wrapping_mul(374_761_393)
                                        as u32
                                        ^ (course.wrapping_mul(668_265_263) as u32);
                                    let block_var =
                                        0.84 + 0.28 * random::unit(random::of_element(block_id, 5));
                                    let fine_noise =
                                        0.88 + 0.24 * value_noise3(hp[0] * 1.7, hp[2] * 1.9, 2.0);
                                    let tone = block_var * fine_noise * mortar;
                                    // Subtle spotlight vignette focused on the lettering.
                                    let r_spot =
                                        (hp[0] / (text_w * 0.85)).hypot(hp[2] / (text_h * 1.35));
                                    let spot = (1.0 - 0.42 * r_spot * r_spot).clamp(0.42, 1.0);
                                    (
                                        [0.0, -1.0, 0.0],
                                        [
                                            0.052 * tone * spot,
                                            0.070 * tone * spot,
                                            0.105 * tone * spot,
                                        ],
                                        0.84,
                                    )
                                }
                            };

                            let shadow = if dot(normal, light_dir) > 0.0 {
                                let s_ro = add(hp, scale(normal, eps * 4.0));
                                soft_shadow_letters(s_ro, light_dir, bmin, bmax, eps, eval_ref)
                            } else {
                                0.0
                            };

                            let ao = local_ao(hp, normal, h_m * 0.12, scene_ref);

                            let ndl = dot(normal, light_dir).max(0.0);
                            let ndr = dot(normal, rim_dir).max(0.0);
                            let view = scale(rd, -1.0);
                            let half_v = normalize(add(light_dir, view));
                            let spec_pow = (2.0 / (rough * rough).max(0.04) - 2.0).clamp(4.0, 64.0);
                            let spec = dot(normal, half_v).max(0.0).powf(spec_pow)
                                * (1.0 - rough)
                                * 0.42
                                * shadow;

                            let mut c = [0.0f32; 3];
                            for i in 0..3 {
                                let diff = albedo[i]
                                    * (light_col[i] * ndl * shadow
                                        + rim_col[i] * ndr * ao
                                        + sky_fill[i] * ao);
                                c[i] = diff + light_col[i] * spec;
                            }
                            c
                        };

                        let mapped = tone_map_srgb(col);
                        let o = (local_y * w + px) * 3;
                        rgb_chunk[o] = mapped[0];
                        rgb_chunk[o + 1] = mapped[1];
                        rgb_chunk[o + 2] = mapped[2];
                    }
                }
            });
        }
    });

    let extent = Extent2D::new(width, height).map_err(img_err)?;
    let color =
        Image::from_u8(extent, PixelFormat::Rgb8, ColorSpace::Srgb, rgb_out).map_err(img_err)?;
    let mask =
        Image::from_f32(extent, PixelFormat::R32F, ColorSpace::Data, mask_out).map_err(img_err)?;
    Ok(RenderedPicture { color, mask })
}

/// Renders one standalone frame of the stroke-by-stroke hand-writing animation from a baked
/// [`PathSet`] at normalized progress `t in [0, 1]`.
///
/// Requires NO font file and NO prior frame history: asking for frame `k` alone yields the exact
/// same bytes as rendering the full 48-frame clip.
pub fn render_writing_frame(
    paths: &PathSet,
    progress: f32,
    width: u32,
    height: u32,
) -> Result<Image, Error> {
    let w = width as usize;
    let h = height as usize;
    let [min_x, min_z, max_x, max_z] = paths.bounds;
    let span_x = (max_x - min_x).max(1e-4);
    let span_z = (max_z - min_z).max(1e-4);

    // Fit paths cleanly inside 82% of width and 65% of height, centered on the canvas.
    let scale_x = (width as f32 * 0.82) / span_x;
    let scale_z = (height as f32 * 0.62) / span_z;
    let px_per_m = scale_x.min(scale_z);
    let cx = 0.5 * (min_x + max_x);
    let cz = 0.5 * (min_z + max_z);
    let mid_px = width as f32 * 0.5;
    let mid_py = height as f32 * 0.5;

    let active_strokes = paths.prefix_at(progress);
    let pen_tip = if progress > 0.0 && progress < 0.995 {
        paths.pen_tip_at(progress)
    } else {
        None
    };

    // Pre-collect active capsule segments in pixel coordinates with tight bounding boxes.
    let default_r_px = (paths.cap_height * 0.032 * px_per_m).max(1.8);
    struct PxCapsule {
        ax: f32,
        ay: f32,
        bx: f32,
        by: f32,
        ra: f32,
        rb: f32,
        min_x: i32,
        min_y: i32,
        max_x: i32,
        max_y: i32,
    }
    let to_px = |p: [f32; 2]| -> (f32, f32) {
        (
            mid_px + (p[0] - cx) * px_per_m,
            mid_py - (p[1] - cz) * px_per_m,
        )
    };

    let mut capsules = Vec::new();
    for st in &active_strokes {
        for pair in st.points.windows(2) {
            let (ax, ay) = to_px(pair[0].at);
            let (bx, by) = to_px(pair[1].at);
            let ra = if pair[0].radius > 1e-6 {
                (pair[0].radius * px_per_m * 1.02).max(1.4)
            } else {
                default_r_px
            };
            let rb = if pair[1].radius > 1e-6 {
                (pair[1].radius * px_per_m * 1.02).max(1.4)
            } else {
                default_r_px
            };
            let pad = ra.max(rb) + 6.0;
            capsules.push(PxCapsule {
                ax,
                ay,
                bx,
                by,
                ra,
                rb,
                min_x: (ax.min(bx) - pad).floor() as i32,
                min_y: (ay.min(by) - pad).floor() as i32,
                max_x: (ax.max(bx) + pad).ceil() as i32,
                max_y: (ay.max(by) + pad).ceil() as i32,
            });
        }
    }

    // Rasterize ink signed distance into a compact pixel buffer (only touching capsule bboxes!).
    let mut dist_px = vec![1e6f32; w * h];
    for cap in &capsules {
        let x0 = cap.min_x.max(0) as usize;
        let y0 = cap.min_y.max(0) as usize;
        let x1 = (cap.max_x.min(width as i32 - 1)).max(0) as usize;
        let y1 = (cap.max_y.min(height as i32 - 1)).max(0) as usize;
        let abx = cap.bx - cap.ax;
        let aby = cap.by - cap.ay;
        let len_sq = abx * abx + aby * aby;
        for py in y0..=y1 {
            let fy = py as f32 + 0.5;
            for px in x0..=x1 {
                let fx = px as f32 + 0.5;
                let t = if len_sq > 1e-6 {
                    (((fx - cap.ax) * abx + (fy - cap.ay) * aby) / len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let d = (fx - (cap.ax + abx * t)).hypot(fy - (cap.ay + aby * t));
                let r = cap.ra + (cap.rb - cap.ra) * t;
                let sd = d - r;
                let idx = py * w + px;
                if sd < dist_px[idx] {
                    dist_px[idx] = sd;
                }
            }
        }
    }

    let tip_px = pen_tip.map(|pt| to_px(pt.at));
    let mut rgb_out = vec![0u8; w * h * 3];
    for py in 0..h {
        let v = (py as f32 + 0.5) / h as f32;
        for px in 0..w {
            let mut col = [
                0.025 + 0.030 * (1.0 - v),
                0.042 + 0.055 * (1.0 - v),
                0.088 + 0.095 * (1.0 - v),
            ];

            let sd = dist_px[py * w + px];
            if sd < 6.0 {
                // Soft warm ink glow + crisp luminous handwritten stroke.
                let aura = (-sd.max(0.0) / 3.2).exp() * 0.28;
                col[0] += aura * 1.0;
                col[1] += aura * 0.80;
                col[2] += aura * 0.45;
                let cov = smoothstep(0.85, -0.85, sd);
                let ink = [1.05, 0.94, 0.76];
                col[0] = col[0] * (1.0 - cov) + ink[0] * cov;
                col[1] = col[1] * (1.0 - cov) + ink[1] * cov;
                col[2] = col[2] * (1.0 - cov) + ink[2] * cov;
            }

            if let Some((tx, ty)) = tip_px {
                let td = (px as f32 + 0.5 - tx).hypot(py as f32 + 0.5 - ty);
                if td < 20.0 {
                    let spark = (-td / 5.0).exp() * 0.95;
                    col[0] += spark * 1.2;
                    col[1] += spark * 0.92;
                    col[2] += spark * 0.52;
                }
            }

            let mapped = tone_map_srgb(col);
            let o = (py * w + px) * 3;
            rgb_out[o] = mapped[0];
            rgb_out[o + 1] = mapped[1];
            rgb_out[o + 2] = mapped[2];
        }
    }

    let extent = Extent2D::new(width, height).map_err(img_err)?;
    Image::from_u8(extent, PixelFormat::Rgb8, ColorSpace::Srgb, rgb_out).map_err(img_err)
}

/// Renders one standalone frame of points falling apart and returning to their exact rest places
/// from a baked `rendom.table/1` point table (ZERO font dependency).
pub fn render_points_frame(
    table: &Table,
    bounds: [f32; 4],
    progress: f32,
    spread_m: f32,
    width: u32,
    height: u32,
) -> Result<Image, Error> {
    let places = scatter_and_return(table, progress, spread_m)?;
    let radii = table.f32s("rest_radius").unwrap_or_default();
    let seeds = table.u32s("seed");

    let w = width as usize;
    let h = height as usize;
    let aspect = width as f32 / height as f32;
    let text_w = (bounds[2] - bounds[0]).max(0.2);
    let cam_dist = (text_w * 1.45) / (2.0 * (30.0f32.to_radians() * 0.5).tan() * aspect);
    let camera = Camera {
        pos: [0.0, -cam_dist, 0.0],
        target: [0.0, 0.0, 0.0],
        vfov: 30.0,
        focus: cam_dist,
        aperture: 0.0,
        shift: [0.0, 0.0],
    };

    let mut accum = vec![[0.0f32; 3]; w * h];
    for py in 0..h {
        let v = (py as f32 + 0.5) / h as f32;
        for px in 0..w {
            accum[py * w + px] = [
                0.018 + 0.020 * (1.0 - v),
                0.028 + 0.036 * (1.0 - v),
                0.055 + 0.068 * (1.0 - v),
            ];
        }
    }

    for (i, &p) in places.iter().enumerate() {
        let Some(([sx, sy], depth)) = camera.screen(p, aspect) else {
            continue;
        };
        let px_c = sx * width as f32;
        let py_c = sy * height as f32;
        let r_m = radii.get(i).copied().unwrap_or(0.02);
        let r_px = (r_m / camera.pixel_size(depth, height)).clamp(1.6, 12.0);
        let pad = (r_px * 2.2).ceil() as i32;
        let x0 = (px_c.floor() as i32 - pad).max(0) as usize;
        let y0 = (py_c.floor() as i32 - pad).max(0) as usize;
        let x1 = (px_c.ceil() as i32 + pad).min(width as i32 - 1).max(0) as usize;
        let y1 = (py_c.ceil() as i32 + pad).min(height as i32 - 1).max(0) as usize;

        let seed = seeds.map(|s| s[i]).unwrap_or(i as u32);
        let warm = 0.85 + 0.3 * random::unit(random::of_element(seed, 7));
        let pcol = [1.05 * warm, 0.86 * warm, 0.58 * warm];

        for py in y0..=y1 {
            for px in x0..=x1 {
                let d = (px as f32 + 0.5 - px_c).hypot(py as f32 + 0.5 - py_c);
                if d < r_px * 2.2 {
                    let core = smoothstep(r_px * 1.15, r_px * 0.25, d);
                    let glow = (-d / (r_px * 0.9)).exp() * 0.35;
                    let wgt = core + glow;
                    let c = &mut accum[py * w + px];
                    c[0] += pcol[0] * wgt;
                    c[1] += pcol[1] * wgt;
                    c[2] += pcol[2] * wgt;
                }
            }
        }
    }

    let mut rgb_out = vec![0u8; w * h * 3];
    for (i, c) in accum.into_iter().enumerate() {
        let mapped = tone_map_srgb(c);
        rgb_out[i * 3] = mapped[0];
        rgb_out[i * 3 + 1] = mapped[1];
        rgb_out[i * 3 + 2] = mapped[2];
    }
    let extent = Extent2D::new(width, height).map_err(img_err)?;
    Image::from_u8(extent, PixelFormat::Rgb8, ColorSpace::Srgb, rgb_out).map_err(img_err)
}

/// Renders one flat contrast calibration panel (picture + exact word mask) for testing
/// `check_contrast` across combinations of letter brightness and ground brightness/texture.
pub fn render_contrast_panel(
    layer: &DistanceLayer,
    letter_srgb: [f32; 3],
    ground_left_srgb: [f32; 3],
    ground_right_srgb: [f32; 3],
    cloud_patch: bool,
    width: u32,
    height: u32,
) -> Result<RenderedPicture, Error> {
    let w = width as usize;
    let h = height as usize;
    let [min_x, min_z, max_x, max_z] = layer.ink_bounds;
    let span_x = (max_x - min_x).max(1e-4);
    let span_z = (max_z - min_z).max(1e-4);
    let px_per_m = ((width as f32 * 0.78) / span_x).min((height as f32 * 0.52) / span_z);
    let cx = 0.5 * (min_x + max_x);
    let cz = 0.5 * (min_z + max_z);
    let aa_m = 0.75 / px_per_m;

    let mut rgb_out = vec![0u8; w * h * 3];
    let mut mask_out = vec![0.0f32; w * h];

    for py in 0..h {
        let v = (py as f32 + 0.5) / h as f32;
        let wz = cz + (height as f32 * 0.5 - (py as f32 + 0.5)) / px_per_m;
        for px in 0..w {
            let u = (px as f32 + 0.5) / w as f32;
            let wx = cx + ((px as f32 + 0.5) - width as f32 * 0.5) / px_per_m;

            let mut bg = [
                ground_left_srgb[0] * (1.0 - u) + ground_right_srgb[0] * u,
                ground_left_srgb[1] * (1.0 - u) + ground_right_srgb[1] * u,
                ground_left_srgb[2] * (1.0 - u) + ground_right_srgb[2] * u,
            ];
            if cloud_patch {
                // Bright cloud bank across the right half of the panel.
                let cloud =
                    smoothstep(0.38, 0.62, u) * (0.72 + 0.28 * value_noise3(u * 6.0, v * 4.0, 1.0));
                bg[0] = bg[0] * (1.0 - cloud) + 0.90 * cloud;
                bg[1] = bg[1] * (1.0 - cloud) + 0.89 * cloud;
                bg[2] = bg[2] * (1.0 - cloud) + 0.86 * cloud;
            }

            let d = layer.sample_sharp(wx, wz);
            let cov = smoothstep(aa_m, -aa_m, d);
            mask_out[py * w + px] = cov;

            let o = (py * w + px) * 3;
            for c in 0..3 {
                let s = (bg[c] * (1.0 - cov) + letter_srgb[c] * cov).clamp(0.0, 1.0);
                rgb_out[o + c] = (s * 255.0).round() as u8;
            }
        }
    }

    let extent = Extent2D::new(width, height).map_err(img_err)?;
    let color =
        Image::from_u8(extent, PixelFormat::Rgb8, ColorSpace::Srgb, rgb_out).map_err(img_err)?;
    let mask =
        Image::from_f32(extent, PixelFormat::R32F, ColorSpace::Data, mask_out).map_err(img_err)?;
    Ok(RenderedPicture { color, mask })
}

fn winter_night_backdrop(u: f32, v: f32, with_silhouette: bool) -> [f32; 3] {
    // Deep winter midnight-indigo sky gradient from top (v=0) to dusk horizon (v=0.72).
    let sky_t = (v / 0.76).clamp(0.0, 1.0);
    let top = [0.014f32, 0.036, 0.105];
    let mid = [0.044f32, 0.105, 0.235];
    let mut col = [
        top[0] * (1.0 - sky_t) + mid[0] * sky_t,
        top[1] * (1.0 - sky_t) + mid[1] * sky_t,
        top[2] * (1.0 - sky_t) + mid[2] * sky_t,
    ];

    // Layered soft painted winter clouds.
    let n1 = value_noise3(u * 3.8 + 1.3, v * 5.8, 0.5);
    let n2 = value_noise3(u * 8.5 + 4.1, v * 11.5, 2.2);
    let cloud = smoothstep(0.55, 0.82, 0.68 * n1 + 0.32 * n2) * smoothstep(0.75, 0.06, v);
    let cloud_col = [0.095f32, 0.118, 0.160];
    for c in 0..3 {
        col[c] = col[c] * (1.0 - cloud * 0.55) + cloud_col[c] * (cloud * 0.55);
    }

    if !with_silhouette {
        return col;
    }

    // Subtle dark architectural silhouette (central spire & flanking towers) on a winter ridge
    // above dark mirror water so the portrait glowing sign feels grounded in a real scene.
    let ridge_v = 0.71 + 0.018 * (u * 8.0 + 0.4).sin() + 0.008 * (u * 21.0).cos();
    let spire_v = tower_silhouette_top(u, ridge_v);
    if v > spire_v && v <= 0.76 {
        let dark = [0.012f32, 0.018, 0.034];
        let snow_cap = smoothstep(spire_v + 0.012, spire_v, v) * 0.12;
        col = [
            dark[0] + snow_cap * 0.6,
            dark[1] + snow_cap * 0.7,
            dark[2] + snow_cap * 0.9,
        ];
        // Tiny warm lit castle windows on the distant silhouette.
        let wx = (u * 54.0).rem_euclid(1.0);
        let wy = (v * 92.0).rem_euclid(1.0);
        if v > spire_v + 0.025
            && v < 0.73
            && (u - 0.5).abs() < 0.26
            && wx > 0.38
            && wx < 0.62
            && wy > 0.25
            && wy < 0.72
        {
            let wid = (u * 54.0).floor() as u32 * 31 ^ (v * 92.0).floor() as u32 * 97;
            if random::unit(random::of_element(wid, 9)) > 0.42 {
                col = [0.55, 0.36, 0.14];
            }
        }
    } else if v > 0.76 {
        // Dark winter mirror water reflecting faint warm window glow.
        let lake_t = ((v - 0.76) / 0.24).clamp(0.0, 1.0);
        col = [
            0.009 + 0.014 * (1.0 - lake_t),
            0.015 + 0.022 * (1.0 - lake_t),
            0.028 + 0.042 * (1.0 - lake_t),
        ];
        let ripple = 0.5 + 0.5 * (v * 115.0 + n1 * 5.0).sin();
        let refl = (-(u - 0.5).abs() * 5.5).exp() * smoothstep(0.0, 0.25, lake_t) * ripple;
        col[0] += refl * 0.065;
        col[1] += refl * 0.045;
        col[2] += refl * 0.020;
    }
    col
}

fn tower_silhouette_top(u: f32, ridge_v: f32) -> f32 {
    let mut top = ridge_v;
    // Five varied conical-roof towers across the horizon (own generic silhouette).
    let towers = [
        (0.32f32, 0.028f32, 0.58f32, 0.06f32),
        (0.41f32, 0.032f32, 0.54f32, 0.07f32),
        (0.50f32, 0.042f32, 0.47f32, 0.095f32),
        (0.60f32, 0.030f32, 0.55f32, 0.065f32),
        (0.68f32, 0.026f32, 0.60f32, 0.055f32),
    ];
    for (cx, hw, wall_top, cone_h) in towers {
        let dx = (u - cx).abs();
        if dx < hw {
            let roof_v = wall_top - cone_h * (1.0 - dx / hw);
            top = top.min(roof_v);
        }
    }
    // Connecting hall roofline.
    if u > 0.28 && u < 0.72 {
        top = top.min(0.645);
    }
    top
}

fn snow_speck(u: f32, v: f32, width: u32, height: u32) -> f32 {
    // Crisp deterministic falling snowflakes scattered on a sparse cell grid.
    let gx = (u * 26.0).floor() as u32;
    let gy = (v * 46.0).floor() as u32;
    let h = random::of_element(gx.wrapping_mul(73856093) ^ gy.wrapping_mul(19349663), 11);
    if random::unit(h) > 0.24 {
        return 0.0;
    }
    let fx = (gx as f32 + 0.2 + 0.6 * random::unit(random::of_element(h, 1))) / 26.0;
    let fy = (gy as f32 + 0.2 + 0.6 * random::unit(random::of_element(h, 2))) / 46.0;
    let dx = (u - fx) * width as f32;
    let dy = (v - fy) * height as f32;
    let r = (1.1 + 1.9 * random::unit(random::of_element(h, 3))) * (width as f32 / 1080.0);
    let d = dx.hypot(dy);
    smoothstep(r + 0.8, r * 0.2, d)
}

fn sdf_normal(p: Vec3, eps: f32, f: &impl Fn(Vec3) -> f32) -> Vec3 {
    let k0 = [1.0, -1.0, -1.0];
    let k1 = [-1.0, -1.0, 1.0];
    let k2 = [-1.0, 1.0, -1.0];
    let k3 = [1.0, 1.0, 1.0];
    let f0 = f(add(p, scale(k0, eps)));
    let f1 = f(add(p, scale(k1, eps)));
    let f2 = f(add(p, scale(k2, eps)));
    let f3 = f(add(p, scale(k3, eps)));
    normalize([
        k0[0] * f0 + k1[0] * f1 + k2[0] * f2 + k3[0] * f3,
        k0[1] * f0 + k1[1] * f1 + k2[1] * f2 + k3[1] * f3,
        k0[2] * f0 + k1[2] * f1 + k2[2] * f2 + k3[2] * f3,
    ])
}

fn soft_shadow_letters(
    ro: Vec3,
    rd: Vec3,
    bmin: Vec3,
    bmax: Vec3,
    eps: f32,
    eval_letters: &impl Fn(Vec3) -> f32,
) -> f32 {
    let Some((t_enter, t_exit)) = ray_aabb(ro, rd, bmin, bmax) else {
        return 1.0;
    };
    let mut t = t_enter.max(eps * 2.0);
    let t_max = t_exit;
    if t >= t_max {
        return 1.0;
    }
    let mut res = 1.0f32;
    let k = 14.0f32;
    for _ in 0..48 {
        let p = add(ro, scale(rd, t));
        let d = eval_letters(p);
        if d < eps * 0.5 {
            return 0.0;
        }
        res = res.min(k * d / t.max(eps));
        t += (d * 0.85).max(eps * 1.5);
        if t > t_max {
            break;
        }
    }
    res.clamp(0.0, 1.0)
}

fn local_ao(p: Vec3, n: Vec3, step: f32, scene: &impl Fn(Vec3) -> (f32, u8)) -> f32 {
    let mut occ = 0.0f32;
    let mut weight = 0.5f32;
    for i in 1..=3 {
        let dist = step * i as f32;
        let d = scene(add(p, scale(n, dist))).0;
        occ += weight * ((dist - d) / dist).clamp(0.0, 1.0);
        weight *= 0.55;
    }
    (1.0 - occ * 0.85).clamp(0.25, 1.0)
}

fn ray_aabb(ro: Vec3, rd: Vec3, bmin: Vec3, bmax: Vec3) -> Option<(f32, f32)> {
    let mut tmin = f32::NEG_INFINITY;
    let mut tmax = f32::INFINITY;
    for i in 0..3 {
        if rd[i].abs() < 1e-8 {
            if ro[i] < bmin[i] || ro[i] > bmax[i] {
                return None;
            }
        } else {
            let inv = 1.0 / rd[i];
            let mut t0 = (bmin[i] - ro[i]) * inv;
            let mut t1 = (bmax[i] - ro[i]) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
    }
    (tmax >= 0.0).then_some((tmin, tmax))
}

fn value_noise3(x: f32, y: f32, z: f32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let fz = z - iz as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let h = |dx: i32, dy: i32, dz: i32| -> f32 {
        let s = (ix + dx).wrapping_mul(374_761_393) as u32
            ^ (iy + dy).wrapping_mul(668_265_263) as u32
            ^ (iz + dz).wrapping_mul(2_147_483_647) as u32;
        random::unit(random::of_element(s, 3))
    };

    let c000 = h(0, 0, 0);
    let c100 = h(1, 0, 0);
    let c010 = h(0, 1, 0);
    let c110 = h(1, 1, 0);
    let c001 = h(0, 0, 1);
    let c101 = h(1, 0, 1);
    let c011 = h(0, 1, 1);
    let c111 = h(1, 1, 1);

    let x00 = c000 + (c100 - c000) * ux;
    let x10 = c010 + (c110 - c010) * ux;
    let x01 = c001 + (c101 - c001) * ux;
    let x11 = c011 + (c111 - c011) * ux;
    let y0 = x00 + (x10 - x00) * uy;
    let y1 = x01 + (x11 - x01) * uy;
    y0 + (y1 - y0) * uz
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn tone_map_srgb(lin: [f32; 3]) -> [u8; 3] {
    // Gentle ACES-inspired filmic curve preserving warm highlights without hue shifts.
    let map = |v: f32| -> u8 {
        let x = v.max(0.0);
        let mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
        let s = linear_to_srgb(mapped.clamp(0.0, 1.0));
        (s.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    [map(lin[0]), map(lin[1]), map(lin[2])]
}

fn img_err(err: rendom_image::ImageError) -> Error {
    engine("letters.image", err.to_string(), "check render dimensions")
}
