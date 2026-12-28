//! Focused tests for `rendom-brush::hand` coarse-to-fine by-error overpainting:
//! - Reduces perceptual error from softened ground
//! - Deterministic same-seed output and valid `rendom.stone.plan/1` schema
//! - Keeps outer silhouettes of dark planes clean (no strokes splashing across sky borders)
//! - End-to-end unified material render (`render_overpaint_material`)

use rendom_brush::follow::STONE_PLAN_SCHEMA;
use rendom_brush::hand::{
    Manner, OverpaintBuffers, OverpaintConfig, plan_overpaint_by_error, render_overpaint_material,
    render_overpaint_plan_map,
};

fn synthetic_dunes_and_arch(w: u32, h: u32) -> OverpaintBuffers {
    let n = (w * h) as usize;
    let mut look_lin = Vec::with_capacity(n);
    let mut look_rgba = Vec::with_capacity(n * 4);
    let mut obj_ids = Vec::with_capacity(n);
    for y in 0..h {
        for x in 0..w {
            // Top sky (`id=0`), dark purple arch band (`id=1`, lum ~0.02), warm sunlit dune (`id=2`).
            let (id, c) = if y < h * 30 / 100 {
                (0u32, [0.55f32, 0.64, 0.78])
            } else if y < h * 58 / 100 && x < w * 60 / 100 {
                (1u32, [0.028f32, 0.016, 0.044])
            } else if x < w * 68 / 100 {
                (2u32, [0.68f32, 0.36, 0.18])
            } else {
                (3u32, [0.16f32, 0.10, 0.08])
            };
            obj_ids.push(id);
            look_lin.push(c);
            look_rgba.extend_from_slice(&[
                (c[0].sqrt() * 255.0) as u8,
                (c[1].sqrt() * 255.0) as u8,
                (c[2].sqrt() * 255.0) as u8,
                255,
            ]);
        }
    }
    OverpaintBuffers {
        width: w,
        height: h,
        look_lin,
        look_rgba,
        obj_ids: Some(obj_ids),
        depth: None,
    }
}

#[test]
fn overpaint_by_error_reduces_error_and_is_deterministic() {
    let buf = synthetic_dunes_and_arch(240, 150);
    let cfg = OverpaintConfig::from_knobs(Manner::Gouache, 320, 0.36, Some([0.65, 0.65]), 0, 701);
    let plan_a = plan_overpaint_by_error(&buf, &cfg);
    let plan_b = plan_overpaint_by_error(&buf, &cfg);

    assert!(plan_a.stats.total > 10, "expected coarse-to-fine by-error strokes");
    assert!(
        plan_a.stats.mean_error_after < plan_a.stats.mean_error_before,
        "by-error painting must reduce perceptual error ({:.4} -> {:.4})",
        plan_a.stats.mean_error_before,
        plan_a.stats.mean_error_after
    );
    assert_eq!(plan_a.shared.schema, STONE_PLAN_SCHEMA);
    assert_eq!(
        serde_json::to_string(&plan_a.shared).unwrap(),
        serde_json::to_string(&plan_b.shared).unwrap(),
        "same seed must produce bit-identical plan"
    );

    let out_a = render_overpaint_material(&buf, &plan_a, None, 701);
    let out_b = render_overpaint_material(&buf, &plan_b, None, 701);
    assert_eq!(out_a.len(), (buf.width * buf.height * 4) as usize);
    assert_eq!(out_a, out_b, "same plan + seed must render bit-identically");
    assert_eq!(
        render_overpaint_plan_map(&buf, &plan_a).len(),
        (buf.width * buf.height * 4) as usize
    );
}

#[test]
fn overpaint_keeps_dark_plane_outer_silhouettes_clean() {
    let buf = synthetic_dunes_and_arch(240, 150);
    let cfg = OverpaintConfig::from_knobs(Manner::Gouache, 600, 0.36, Some([0.5, 0.5]), 0, 901);
    let plan = plan_overpaint_by_error(&buf, &cfg);

    // No dark-plane stroke point may cross up into the sky region (`y < h * 30 / 100`)!
    let sky_y = (buf.height * 30 / 100) as f32;
    for st in &plan.shared.strokes {
        let lum = 0.299 * st.colour[0] + 0.587 * st.colour[1] + 0.114 * st.colour[2];
        if lum < 0.10 {
            for p in &st.points {
                assert!(
                    p.y >= sky_y + 1.0,
                    "dark stroke point y={:.1} crossed outer sky silhouette at y={:.1}",
                    p.y,
                    sky_y
                );
            }
        }
    }
}
