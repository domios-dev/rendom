//! Fast CPU diagnostic renderers for living forms:
//! - 6-view pure-black silhouette sheet (side, front, top, opposite side, back, 3/4)
//! - 6-view studio clay sheet with warm key, cool bounce, rim light, and ground baseline
//! - Wireframe + live skinned bend-test sheet (verifying clean joint deformation)

use super::rig::{pose_mesh, quat_axis_angle};
use crate::view::{View, raster_view};
use crate::{png, save};
use rendom_core::Error;
use rendom_core::math::{Vec3, add, dot, normalize, scale};
use rendom_mesh::Mesh;
use std::path::Path;

const PANEL: u32 = 480;

/// Orthographic camera bases `(label, screen_right, screen_down, toward_camera)` in engine axes
/// (Z up, front -Y, left +X).
const SIX_VIEWS: [(&str, [Vec3; 3]); 6] = [
    // Left side profile (cat facing left on screen)
    ("SIDE LEFT", [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]),
    // Front elevation (cat looking at viewer)
    ("FRONT", [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]]),
    // Top plan view (nose pointing up on screen)
    ("TOP", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    // Right side profile (cat facing right on screen)
    ("SIDE RIGHT", [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]),
    // Back elevation
    ("BACK", [[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
    // 3/4 front-left studio view
    (
        "THREE QUARTER",
        [
            [0.70710677, 0.70710677, 0.0],
            [0.1830127, -0.1830127, -0.9659258],
            [0.6830127, -0.6830127, 0.25881904],
        ],
    ),
];

fn make_view(mesh: &Mesh, axes: [Vec3; 3], size: u32, zoom: f32, center_override: Option<Vec3>) -> View {
    let span = mesh.size().into_iter().fold(0.0f32, f32::max).max(1e-4);
    View {
        axes,
        middle: center_override.unwrap_or_else(|| mesh.middle()),
        step: (1.16 * span / zoom) / size as f32,
        size,
    }
}

/// Render a 3x2 pure-black silhouette sheet (Side Left, Front, Top / Side Right, Back, 3/4).
pub fn render_silhouettes_sheet(mesh: &Mesh, path: &Path) -> Result<(), Error> {
    let cols = 3u32;
    let rows = 2u32;
    let w = cols * PANEL;
    let h = rows * PANEL;
    let mut canvas = vec![[243u8, 241, 235, 255]; (w * h) as usize];

    for (idx, &(label, axes)) in SIX_VIEWS.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let view = make_view(mesh, axes, PANEL, 1.0, None);
        let samples = raster_view(mesh, view);

        // Compute ground line y if view has vertical Z axis (not top view).
        let ground_y = if axes[2][2].abs() < 0.7 {
            let p = view.project([mesh.middle()[0], mesh.middle()[1], 0.0]);
            Some(p[1].round() as i32)
        } else {
            None
        };

        for py in 0..PANEL {
            for px in 0..PANEL {
                let s = samples[(py * PANEL + px) as usize];
                let mut col_px = if s.face != u32::MAX {
                    [20u8, 23, 28, 255]
                } else if ground_y == Some(py as i32) {
                    [192, 187, 178, 255]
                } else {
                    [243, 241, 235, 255]
                };
                // Subtle panel border.
                if px == 0 || py == 0 {
                    col_px = [212, 208, 200, 255];
                }
                let gx = col * PANEL + px;
                let gy = row * PANEL + py;
                canvas[(gy * w + gx) as usize] = col_px;
            }
        }
        draw_label(&mut canvas, w, h, col * PANEL + 14, row * PANEL + 14, label, [72, 76, 84, 255]);
    }
    save(path, &png([w, h], bytemuck::cast_slice(&canvas))?)
}

/// Render a 3x2 warm studio clay sheet from 6 sides (Front, Side Left, Back, Side Right, Top, 3/4).
pub fn render_clay_sheet(mesh: &Mesh, path: &Path) -> Result<(), Error> {
    let cols = 3u32;
    let rows = 2u32;
    let w = cols * PANEL;
    let h = rows * PANEL;
    let mut canvas = vec![[34u8, 39, 47, 255]; (w * h) as usize];

    for (idx, &(label, axes)) in SIX_VIEWS.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let view = make_view(mesh, axes, PANEL, 1.0, None);
        render_clay_panel(mesh, view, false, &mut canvas, w, col * PANEL, row * PANEL);
        draw_label(&mut canvas, w, h, col * PANEL + 14, row * PANEL + 14, label, [225, 228, 234, 255]);
    }
    save(path, &png([w, h], bytemuck::cast_slice(&canvas))?)
}

/// Render a 3x2 Wireframe + Live Skinned Bend-Test sheet:
/// Top row: Wire Side Left, Wire 3/4, Wire Head Close-Up
/// Bottom row: Bend Test 1 (Sit/Knee+Hip+Spine), Bend Test 2 (Stride/Limbs), Bend Test 3 (Neck Turn + Arch + Tail Curl)
pub fn render_wire_bend_sheet(mesh: &Mesh, path: &Path) -> Result<(), Error> {
    let cols = 3u32;
    let rows = 2u32;
    let w = cols * PANEL;
    let h = rows * PANEL;
    let mut canvas = vec![[30u8, 35, 43, 255]; (w * h) as usize];

    // Row 0: Neutral wireframes (Side, 3/4, Head Close-Up).
    let v_side = make_view(mesh, SIX_VIEWS[0].1, PANEL, 1.0, None);
    render_clay_panel(mesh, v_side, true, &mut canvas, w, 0, 0);
    draw_label(&mut canvas, w, h, 14, 14, "WIRE SIDE", [235, 238, 242, 255]);

    let v_34 = make_view(mesh, SIX_VIEWS[5].1, PANEL, 1.0, None);
    render_clay_panel(mesh, v_34, true, &mut canvas, w, PANEL, 0);
    draw_label(&mut canvas, w, h, PANEL + 14, 14, "WIRE THREE QUARTER", [235, 238, 242, 255]);

    // Head focus: locate `head` joint or fallback to front-top bounds.
    let head_center = mesh
        .skeleton
        .as_ref()
        .and_then(|s| s.joints.iter().find(|j| j.name == "head"))
        .map(|j| [-j.inverse_bind[0][3], -j.inverse_bind[1][3], -j.inverse_bind[2][3]])
        .unwrap_or_else(|| {
            let b = mesh.bounds;
            [0.0, b[0][1] + 0.12 * (b[1][1] - b[0][1]), b[1][2] - 0.25 * (b[1][2] - b[0][2])]
        });
    let v_head = make_view(mesh, SIX_VIEWS[5].1, PANEL, 2.7, Some(head_center));
    render_clay_panel(mesh, v_head, true, &mut canvas, w, 2 * PANEL, 0);
    draw_label(&mut canvas, w, h, 2 * PANEL + 14, 14, "WIRE HEAD CLOSE", [235, 238, 242, 255]);

    // Row 1: Three extreme bend tests verifying zero collapse / candy-wrapper twist.
    let deg = f32::to_radians;
    let sample_clip = |clip_name: &str, t: f32| -> Option<Mesh> {
        let skel = mesh.skeleton.as_ref()?;
        let ci = skel.clip_index(clip_name)?;
        let bones = skel.bones_at(ci, t, true);
        let skinned = skel.skin(&bones);
        let mut out = mesh.clone();
        for (c, (&p, &n)) in out
            .corners
            .iter_mut()
            .zip(skinned.places.iter().zip(&skinned.normals))
        {
            c.place = p;
            c.normal = n;
        }
        out.bounds = out.corners.iter().fold(
            [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]],
            |[lo, hi], c| {
                [
                    std::array::from_fn(|i| lo[i].min(c.place[i])),
                    std::array::from_fn(|i| hi[i].max(c.place[i])),
                ]
            },
        );
        Some(out)
    };

    let bend_squat = sample_clip("sit", 1.0).unwrap_or_else(|| {
        pose_mesh(
            mesh,
            &[
                ("pelvis", quat_axis_angle([1.0, 0.0, 0.0], deg(-42.0))),
                ("hip_L", quat_axis_angle([1.0, 0.0, 0.0], deg(-55.0))),
                ("hip_R", quat_axis_angle([1.0, 0.0, 0.0], deg(-55.0))),
                ("knee_L", quat_axis_angle([1.0, 0.0, 0.0], deg(82.0))),
                ("knee_R", quat_axis_angle([1.0, 0.0, 0.0], deg(82.0))),
            ],
            Some([0.0, 0.0, -0.10]),
        )
    });
    let v_b1 = make_view(&bend_squat, SIX_VIEWS[0].1, PANEL, 1.0, None);
    render_clay_panel(&bend_squat, v_b1, true, &mut canvas, w, 0, PANEL);
    draw_label(&mut canvas, w, h, 14, PANEL + 14, "BEND SIT HIP KNEE", [235, 238, 242, 255]);

    let bend_stride = sample_clip("walk_in_place", 0.35).unwrap_or_else(|| {
        pose_mesh(
            mesh,
            &[
                ("shoulder_L", quat_axis_angle([1.0, 0.0, 0.0], deg(-34.0))),
                ("elbow_L", quat_axis_angle([1.0, 0.0, 0.0], deg(55.0))),
                ("hip_L", quat_axis_angle([1.0, 0.0, 0.0], deg(-35.0))),
                ("knee_L", quat_axis_angle([1.0, 0.0, 0.0], deg(35.0))),
            ],
            None,
        )
    });
    let v_b2 = make_view(&bend_stride, SIX_VIEWS[5].1, PANEL, 1.0, None);
    render_clay_panel(&bend_stride, v_b2, true, &mut canvas, w, PANEL, PANEL);
    draw_label(&mut canvas, w, h, PANEL + 14, PANEL + 14, "BEND WALK STRIDE", [235, 238, 242, 255]);

    let bend_neck_tail = pose_mesh(
        mesh,
        &[
            ("spine_mid", quat_axis_angle([1.0, 0.0, 0.0], deg(18.0))),
            ("chest", quat_axis_angle([1.0, 0.0, 0.0], deg(14.0))),
            ("neck_base", quat_axis_angle([0.0, 0.0, 1.0], deg(24.0))),
            ("neck_mid", quat_axis_angle([0.0, 0.0, 1.0], deg(20.0))),
            ("head", quat_axis_angle([0.0, 1.0, 0.0], deg(16.0))),
            ("tail_1", quat_axis_angle([1.0, 0.0, 0.0], deg(32.0))),
            ("tail_2", quat_axis_angle([1.0, 0.0, 0.0], deg(34.0))),
            ("tail_3", quat_axis_angle([1.0, 0.0, 0.0], deg(34.0))),
            ("tail_4", quat_axis_angle([1.0, 0.0, 0.0], deg(30.0))),
        ],
        None,
    );
    let v_b3 = make_view(&bend_neck_tail, SIX_VIEWS[5].1, PANEL, 1.0, None);
    render_clay_panel(&bend_neck_tail, v_b3, true, &mut canvas, w, 2 * PANEL, PANEL);
    draw_label(&mut canvas, w, h, 2 * PANEL + 14, PANEL + 14, "BEND NECK SPINE TAIL", [235, 238, 242, 255]);

    save(path, &png([w, h], bytemuck::cast_slice(&canvas))?)
}

fn render_clay_panel(
    mesh: &Mesh,
    view: View,
    wire: bool,
    canvas: &mut [[u8; 4]],
    canvas_w: u32,
    ox: u32,
    oy: u32,
) {
    let samples = raster_view(mesh, view);
    let cam_dir = normalize(view.axes[2]);
    let right_dir = normalize(view.axes[0]);
    let up_dir = normalize(scale(view.axes[1], -1.0));
    let key_dir = normalize(add(add(scale(cam_dir, 0.65), scale(up_dir, 0.60)), scale(right_dir, -0.45)));
    let fill_dir = normalize(add(add(scale(cam_dir, 0.45), scale(right_dir, 0.72)), scale(up_dir, -0.15)));

    let ground_y = if view.axes[2][2].abs() < 0.7 {
        let p = view.project([mesh.middle()[0], mesh.middle()[1], 0.0]);
        Some(p[1].round() as i32)
    } else {
        None
    };

    for py in 0..view.size {
        for px in 0..view.size {
            let s = samples[(py * view.size + px) as usize];
            let mut rgba = if s.face == u32::MAX {
                let t = py as f32 / view.size as f32;
                let bg = [
                    (36.0 + 12.0 * (1.0 - t)) as u8,
                    (42.0 + 12.0 * (1.0 - t)) as u8,
                    (50.0 + 14.0 * (1.0 - t)) as u8,
                    255,
                ];
                if ground_y == Some(py as i32) {
                    [78, 86, 98, 255]
                } else {
                    bg
                }
            } else {
                let tri = mesh.triangles[s.face as usize];
                let cs = tri.map(|i| mesh.corners[i as usize]);
                let n_raw = [
                    dot(cs.map(|c| c.normal[0]), s.bary),
                    dot(cs.map(|c| c.normal[1]), s.bary),
                    dot(cs.map(|c| c.normal[2]), s.bary),
                ];
                let n = normalize(n_raw);
                let ndl = dot(n, key_dir).max(0.0);
                let wrap = (dot(n, key_dir) * 0.5 + 0.5).clamp(0.0, 1.0);
                let fill = dot(n, fill_dir).max(0.0);
                let hemi = (n[2] * 0.5 + 0.5).clamp(0.0, 1.0);
                let ndv = dot(n, cam_dir).abs();
                let rim = (1.0 - ndv).powf(2.6) * (0.35 + 0.65 * hemi);
                // Specular highlight (subtle clay sheen).
                let half_v = normalize(add(key_dir, cam_dir));
                let spec = dot(n, half_v).max(0.0).powf(24.0) * 0.14;

                // Warm sculptor's clay palette.
                let base = [0.80f32, 0.71, 0.61];
                let lit = [
                    base[0] * (0.18 + 0.72 * ndl + 0.16 * wrap) + 0.08 * fill + 0.16 * rim + spec,
                    base[1] * (0.18 + 0.68 * ndl + 0.15 * wrap) + 0.10 * fill + 0.18 * rim + spec,
                    base[2] * (0.21 + 0.62 * ndl + 0.14 * wrap) + 0.14 * fill + 0.22 * rim + spec,
                ];
                let mut rgb = lit.map(|v| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8);

                if wire {
                    let edge_d = s.bary[0].min(s.bary[1]).min(s.bary[2]);
                    if edge_d < 0.055 {
                        let a = 1.0 - (edge_d / 0.055).clamp(0.0, 1.0);
                        for k in 0..3 {
                            rgb[k] = ((rgb[k] as f32) * (1.0 - 0.68 * a) + 22.0 * (0.68 * a)) as u8;
                        }
                    }
                }
                [rgb[0], rgb[1], rgb[2], 255]
            };
            if px == 0 || py == 0 {
                rgba = [56, 63, 74, 255];
            }
            canvas[((oy + py) * canvas_w + (ox + px)) as usize] = rgba;
        }
    }
}

/// Minimal 5x7 uppercase bitmap label renderer for panel headers.
fn draw_label(canvas: &mut [[u8; 4]], w: u32, h: u32, mut x: u32, y: u32, text: &str, col: [u8; 4]) {
    for ch in text.chars() {
        let bits = glyph_5x7(ch);
        for (ry, &row) in bits.iter().enumerate() {
            for rx in 0..5u32 {
                if (row >> (4 - rx)) & 1 != 0 {
                    // 2x scale for crisp legibility at 1440x960.
                    for dy in 0..2u32 {
                        for dx in 0..2u32 {
                            let px = x + rx * 2 + dx;
                            let py = y + (ry as u32) * 2 + dy;
                            if px < w && py < h {
                                canvas[(py * w + px) as usize] = col;
                            }
                        }
                    }
                }
            }
        }
        x += 12;
    }
}

fn glyph_5x7(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x0E, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        _ => [0; 7],
    }
}
