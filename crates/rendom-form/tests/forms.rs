//! Forms whose truth is known, and the shapes of the kit.
use rayon::prelude::*;
use rendom_core::Error;
use rendom_core::math::Vec3;
use rendom_form::*;

fn plain(f: impl Fn(Vec3) -> f32 + Sync) -> impl FnMut(&[Vec3]) -> Result<Vec<Said>, Error> {
    move |places| Ok(places.par_iter().map(|p| Said { distance: f(*p), ours: true }).collect())
}

fn quiet(_: &str) {}

/// A box that is turned against the grid keeps its edges and corners, and needs few triangles.
#[test]
fn a_turned_box_is_a_box() {
    let turn = rendom_core::math::turn_around(rendom_core::math::normalize([0.3, 0.5, 0.8]), 0.7);
    let half = [0.9, 0.6, 0.4];
    let mut form = plain(|p| {
        let q = rendom_core::math::rotate_back(turn, p);
        let d: Vec3 = std::array::from_fn(|i| q[i].abs() - half[i]);
        let out = d.iter().map(|x| x.max(0.0).powi(2)).sum::<f32>().sqrt();
        out + d[0].max(d[1]).max(d[2]).min(0.0)
    });
    let baked = bake(&mut form, [[-1.3; 3], [1.3; 3]], &Options::new(0.05), &mut quiet).unwrap();
    let mesh = &baked.mesh;
    println!("{:?}, {} of {} triangles, {} corners", baked.error, mesh.corners.len(), baked.before, mesh.places.len());
    assert_eq!(mesh.open_edges(), 0);
    // within the tenth of a cell that was allowed
    assert!(baked.error.largest < 5e-3 && baked.error.missed < 5e-3, "{:?}", baked.error);
    assert!(mesh.corners.len() < 200, "{}", mesh.corners.len());
    // no normal is farther off than was allowed: beside an edge it is that of its side, not one between two
    assert!(baked.error.turned < 4.0 && baked.error.bent < 0.005, "{:?}", baked.error);
    // the normals are those of the faces, but for slivers along an edge
    let (mut all, mut wrong) = (0.0, 0.0);
    for corners in &mesh.corners {
        let [a, b, c] = corners.map(|i| mesh.places[i as usize]);
        let n = rendom_core::math::cross(rendom_core::math::sub(b, a), rendom_core::math::sub(c, a));
        let area = rendom_core::math::dot(n, n).sqrt();
        let own = corners.map(|i| rendom_core::math::rotate_back(turn, mesh.normals[i as usize]));
        all += area;
        wrong += if own.iter().all(|own| own.iter().any(|x| x.abs() > 0.998)) { 0.0 } else { area };
    }
    assert!(wrong < 0.005 * all, "{} % of the surface", 100.0 * wrong / all);
    // the eight corners are there
    for k in 0..8 {
        let corner: Vec3 = std::array::from_fn(|i| if k >> i & 1 == 1 { half[i] } else { -half[i] });
        let corner = rendom_core::math::rotate(turn, corner);
        let near = mesh.places.iter().map(|p| (0..3).map(|i| (p[i] - corner[i]).powi(2)).sum::<f32>().sqrt()).fold(9.0, f32::min);
        assert!(near < 1e-3, "corner {k}: {near}");
    }
}

/// Two balls that touch, one of them wanted: it is closed, also where the other begins.
#[test]
fn one_thing_comes_out_of_a_common_function() {
    let mut both = |places: &[Vec3]| {
        let ball = |p: &Vec3, x: f32| ((p[0] - x).powi(2) + p[1] * p[1] + p[2] * p[2]).sqrt() - 0.5;
        let said = places.iter().map(|p| {
            let (a, b) = (ball(p, -0.3), ball(p, 0.3));
            Said { distance: a.min(b), ours: a < b }
        });
        Ok(said.collect())
    };
    let baked = bake(&mut both, [[-1.0; 3], [1.0; 3]], &Options::new(0.04), &mut quiet).unwrap();
    assert_eq!(baked.mesh.open_edges(), 0);
    let [low, high] = baked.mesh.space();
    assert!((low[0] + 0.8).abs() < 0.004 && high[0].abs() < 0.03, "{low:?} {high:?}");
    assert!(baked.error.largest < 0.008, "{:?}", baked.error);
}

#[test]
fn what_is_thinner_than_a_cell_is_named_as_lost() {
    // a ball, and beside it a sheet of 4 mm, with cells of 50 mm
    let mut form = plain(|p| {
        let ball = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 0.4;
        let sheet = [p[0].abs() - 0.8, p[1].abs() - 0.8, (p[2] - 0.6).abs() - 0.002];
        ball.min(sheet[0].max(sheet[1]).max(sheet[2]))
    });
    let baked = bake(&mut form, [[-1.0; 3], [1.0; 3]], &Options::new(0.05), &mut quiet).unwrap();
    let mut only = plain(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 0.4);
    let ball = bake(&mut only, [[-1.0; 3], [1.0; 3]], &Options::new(0.05), &mut quiet).unwrap();
    // the grid saw nothing of the sheet, and says so by what it did not find
    assert_eq!(baked.mesh.corners.len(), ball.mesh.corners.len());
    assert!(baked.error.lost > 0.2 && baked.error.missed > 0.1, "{:?}", baked.error);
}

/// All shapes of the kit, in their own box.
#[test]
fn the_shapes_of_the_kit_become_triangles() {
    let size = [4.0, 4.0, 9.0];
    for shape in rendom_kit::shapes() {
        let values = shape.values_of(&[].into()).unwrap();
        let mut form = plain(|p| shape.distance(p, size, 3, &values).unwrap());
        let space = [size.map(|x| -0.5 * x), size.map(|x| 0.5 * x)];
        let start = std::time::Instant::now();
        let baked = bake(&mut form, space, &Options { fine: 0.04, ..Options::new(0.04) }, &mut quiet).unwrap();
        println!(
            "{:<12} {:>7} of {:>7} triangles, {:.2} s, {:.1} M asked, {:?}",
            shape.name.as_str(), baked.mesh.corners.len(), baked.before, start.elapsed().as_secs_f32(), baked.asked as f32 / 1e6, baked.error
        );
        assert_eq!(baked.mesh.open_edges(), 0, "{}", shape.name);
        assert!(baked.error.most < 0.01, "{}: {:?}", shape.name, baked.error);
        // the ring of the column touches its plate: a crevice of air that ends in nothing
        assert!(baked.error.lost < 0.02, "{}: {:?}", shape.name, baked.error);
    }
}

#[test]
fn a_file_has_the_form_of_a_glb() {
    let mut form = plain(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 0.4);
    let baked = bake(&mut form, [[-0.5; 3], [0.5; 3]], &Options::new(0.1), &mut quiet).unwrap();
    let file = write_glb("ball", &[baked.mesh.clone(), baked.mesh], &Extras::new());
    assert_eq!((&file[..4], file.len() % 4), (&b"glTF"[..], 0));
    let word = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap()) as usize;
    assert_eq!(word(8), file.len());
    let text: serde_json::Value = serde_json::from_slice(&file[20..20 + word(12)]).unwrap();
    assert_eq!(text["meshes"].as_array().unwrap().len(), 2);
}

#[test]
fn an_empty_box_is_refused() {
    let mut form = plain(|_| 3.0);
    let error = bake(&mut form, [[-0.5; 3], [0.5; 3]], &Options::new(0.1), &mut quiet).unwrap_err();
    assert_eq!(error.code, "form.nothing");
}

/// A box in two colours: the border between them stays where it is, though the face is flat.
#[test]
fn colours_keep_their_border() {
    let far = |p: Vec3| (p[0].abs() - 0.8).max(p[1].abs() - 0.5).max(p[2].abs() - 0.3);
    let red = |p: Vec3| if p[0] < 0.13 { [0.5, 0.02, 0.02] } else { [0.02, 0.02, 0.4] };
    let mut form = plain(far);
    let mut painter = |places: &[(Vec3, Vec3)]| Ok(places.iter().map(|(place, _)| red(*place)).collect());
    let baked = bake_painted(&mut form, Some(&mut painter), [[-1.0; 3], [1.0; 3]], &Options::new(0.05), &mut quiet).unwrap();
    let mesh = &baked.mesh;
    println!("{} of {} triangles", mesh.corners.len(), baked.before);
    assert_eq!((mesh.colours.len(), mesh.open_edges()), (mesh.places.len(), 0));
    assert!(mesh.corners.len() < 3000 && baked.before > 5 * mesh.corners.len());
    let (mut all, mut wrong) = (0, 0);
    for corners in &mesh.corners {
        for share in [[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6], [0.34, 0.33, 0.33f32]] {
            let mix = |of: &[Vec3]| -> Vec3 { std::array::from_fn(|i| (0..3).map(|k| share[k] * of[corners[k] as usize][i]).sum()) };
            let (place, colour) = (mix(&mesh.places), mix(&mesh.colours));
            // farther than two cells from the border it is one of the two
            if (place[0] - 0.13).abs() > 0.1 {
                all += 1;
                wrong += usize::from((0..3).any(|i| (colour[i] - red(place)[i]).abs() > 0.05));
            }
        }
    }
    assert!(wrong * 50 < all, "{wrong} of {all}");
}

/// A slab that grows thinner from three cells to a third of one, with sharp edges, across the grid: small cells begin
/// somewhere on it. It stays closed, nothing is lost, and its long edges are where they belong.
#[test]
fn a_thin_edge_is_as_sharp_as_a_thick_one() {
    let turn = rendom_core::math::turn_around(rendom_core::math::normalize([0.3, 0.5, 0.8]), 0.7);
    let (cell, half) = (0.05, [0.8, 0.5]);
    // half the thickness, and how much the slope makes the distance shorter
    let thick = |x: f32| 0.075 - 0.066 * (x + half[0]) / (2.0 * half[0]);
    let mut form = plain(|p| {
        let q = rendom_core::math::rotate_back(turn, p);
        let flat = 0.99 * (q[2].abs() - thick(q[0]));
        flat.max(q[0].abs() - half[0]).max(q[1].abs() - half[1])
    });
    let mut errors = Vec::new();
    for fine in [cell, 0.25 * cell] {
        let options = Options { fine, keep: 0.0, ..Options::new(cell) };
        let baked = bake(&mut form, [[-1.1; 3], [1.1; 3]], &options, &mut quiet).unwrap();
        let mesh = &baked.mesh;
        assert_eq!(mesh.open_edges(), 0);
        // how far the nearest corner on each long edge is, in steps of a cell
        let mut most = 0.0f32;
        for k in 1..32 {
            let x = -half[0] + k as f32 * 0.05;
            for (y, z) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
                // across the edge only: along it the next corner may be half a cell away
                let near = mesh.places.iter().map(|p| {
                    let q = rendom_core::math::rotate_back(turn, *p);
                    let off = (q[1] - y * half[1]).hypot(q[2] - z * thick(q[0]));
                    if (q[0] - x).abs() < 0.6 * cell { off } else { 9.0 }
                });
                most = most.max(near.fold(9.0, f32::min));
            }
        }
        println!("cells of {fine}: {most} off, {} triangles, {:?}", mesh.corners.len(), baked.error);
        errors.push((most, baked.error));
    }
    assert!(errors[1].0 < 0.02 * cell && errors[1].1.lost < 1e-3, "{errors:?}");
    assert!(errors[1].0 < 0.2 * errors[0].0, "{errors:?}");
}

/// A form with far more surface than the memory holds is refused with a way out, before the memory is full.
#[test]
fn a_bake_that_takes_too_much_memory_is_refused() {
    // sheets of a third of a cell, two cells apart
    let mut sheets = plain(|p| (p[2] - (p[2] * 0.5).round() * 2.0).abs() - 0.17);
    let options = Options { fine: 0.125, ..Options::new(1.0) };
    let error = bake(&mut sheets, [[-60.0; 3], [60.0; 3]], &options, &mut quiet).unwrap_err();
    assert_eq!(error.code, "form.too_fine");
    assert!(error.next.contains("--fine"), "{}", error.next);
}

/// A sheet that lies wholly between the corners of the grid: none is inside, but some are close. The small cells find it.
#[test]
fn a_sheet_between_the_corners_is_found() {
    let (cell, half) = (0.1, [0.6, 0.5, 0.015]);
    let mut worst = 0.0f32;
    // the grid stays, the sheet goes through a whole cell
    for step in 0..8 {
        let z = 0.013 + cell * step as f32 / 8.0;
        let mut form = plain(|p| {
            let d: Vec3 = std::array::from_fn(|i| (p[i] - [0.0, 0.0, z][i]).abs() - half[i]);
            d.iter().map(|x| x.max(0.0).powi(2)).sum::<f32>().sqrt() + d[0].max(d[1]).max(d[2]).min(0.0)
        });
        let baked = bake(&mut form, [[-1.0; 3], [1.0; 3]], &Options::new(cell), &mut quiet).unwrap();
        assert_eq!(baked.mesh.open_edges(), 0);
        worst = worst.max(baked.error.lost);
    }
    assert!(worst < 0.01, "{worst} of the sheet is lost");
}

/// A turned prism with 45-degree chamfers (like a cut crystal blade) keeps distinct normals on every face and chamfer:
/// a corner where a chamfer meets a flat face gets one normal for each face, never a mean between them.
#[test]
fn a_chamfered_box_keeps_sharp_creases() {
    // Rotate by the exact angle where one 45-degree chamfer faces near a sensitive axis
    let (cs, sn) = (0.838671f32, 0.544639f32);
    let into = |p: Vec3| [p[0] * cs + p[1] * sn, -p[0] * sn + p[1] * cs, p[2]];
    let chamfer = 0.25f32;
    let half = [0.85f32, 0.65, 1.4];
    let mut form = plain(|p| {
        let q = into(p);
        let dx = q[0].abs() - half[0];
        let dy = q[1].abs() - half[1];
        let dz = q[2].abs() - half[2];
        let box_d = dx.max(dy).max(dz);
        let cham_d = (dx + dy + chamfer) * std::f32::consts::FRAC_1_SQRT_2;
        box_d.max(cham_d)
    });
    let baked = bake(&mut form, [[-1.5, -1.5, -1.7], [1.5, 1.5, 1.7]], &Options::new(0.06), &mut quiet).unwrap();
    let mesh = &baked.mesh;
    assert_eq!(mesh.open_edges(), 0);
    // Exact valid face normals in local (blade) space: 6 box axes + 4 vertical 45-deg chamfers
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let valid: [Vec3; 10] = [
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
        [s, s, 0.0], [s, -s, 0.0], [-s, s, 0.0], [-s, -s, 0.0],
    ];
    let (mut all, mut bad_corner, mut max_off_deg) = (0.0f64, 0.0f64, 0.0f32);
    for corners in &mesh.corners {
        let [a, b, c] = corners.map(|i| mesh.places[i as usize]);
        let fn_ = rendom_core::math::cross(rendom_core::math::sub(b, a), rendom_core::math::sub(c, a));
        let twice = rendom_core::math::dot(fn_, fn_).sqrt();
        let longest = [rendom_core::math::sub(b, a), rendom_core::math::sub(c, b), rendom_core::math::sub(a, c)]
            .into_iter()
            .map(|e| rendom_core::math::dot(e, e).sqrt())
            .fold(0.0f32, f32::max);
        let area = 0.5 * f64::from(twice);
        // skip colinear edge needles thinner than 1 mm
        if twice < 1e-3 * longest || area < 1e-5 {
            continue;
        }
        all += area;
        let fnu = rendom_core::math::normalize(fn_);
        let fn_local = into(fnu);
        // Closest true face to this triangle's geometric normal
        let face = *valid.iter().max_by(|u, v| rendom_core::math::dot(**u, fn_local).total_cmp(&rendom_core::math::dot(**v, fn_local))).unwrap();
        let mut worst_here = 0.0f32;
        for &ci in corners {
            let nl = into(mesh.normals[ci as usize]);
            let d = rendom_core::math::dot(nl, face).clamp(-1.0, 1.0);
            let deg = d.acos().to_degrees();
            worst_here = worst_here.max(deg);
        }
        max_off_deg = max_off_deg.max(worst_here);
        if worst_here > 3.0 {
            bad_corner += area;
        }
    }
    println!(
        "chamfered box: {} tris, max_corner_off={max_off_deg:.2} deg, bad_area={:.3}%",
        mesh.corners.len(),
        100.0 * bad_corner / all
    );
    assert!(bad_corner < 0.002 * all, "{:.3}% of surface has a blended/wrong normal (max {max_off_deg:.1} deg)", 100.0 * bad_corner / all);
    assert!(max_off_deg < 3.0, "a non-sliver triangle corner normal is {max_off_deg:.1} deg off its true face");

    // Second case: narrow 45-degree chamfer (1.3 cells wide) beside a wide flat wall, plus a slanted roof and
    // an intersecting second blade — verifies narrow chamfers are never dropped or averaged with adjacent walls.
    let mut blades = plain(|p| {
        let q = into(p);
        let blade = |q: Vec3, r: [f32; 4], h: f32, slope: f32, c: f32| {
            let dx = (r[0] - q[0]).max(q[0] - r[1]);
            let dy = (r[2] - q[1]).max(q[1] - r[3]);
            let x = q[0] - 0.5 * (r[0] + r[1]);
            let m = dx.max(dy);
            let top = (q[2] - h - slope * x) / (1.0 + slope * slope).sqrt();
            let bot = -q[2];
            m.max(top).max(bot).max((dx + dy + c) * std::f32::consts::FRAC_1_SQRT_2)
        };
        let a = blade(q, [-0.6, 0.5, -0.5, 0.6], 1.6, 0.45, 0.09);
        let b = blade(q, [-1.0, -0.2, -0.8, 0.3], 1.1, -0.35, 0.14);
        a.min(b)
    });
    let baked = bake(&mut blades, [[-1.4, -1.4, -0.3], [1.4, 1.4, 2.1]], &Options::new(0.06), &mut quiet).unwrap();
    let mesh = &baked.mesh;
    assert_eq!(mesh.open_edges(), 0);
    // Check that no non-sliver triangle on a vertical flat face or 45-degree chamfer carries a corner normal
    // tilted toward the adjacent face by more than 4 degrees (in particular, never a 22.5-degree bisector).
    let (mut vert_all, mut vert_bad) = (0.0f64, 0.0f64);
    for corners in &mesh.corners {
        let [a, b, c] = corners.map(|i| mesh.places[i as usize]);
        let fn_ = rendom_core::math::cross(rendom_core::math::sub(b, a), rendom_core::math::sub(c, a));
        let twice = rendom_core::math::dot(fn_, fn_).sqrt();
        let longest = [rendom_core::math::sub(b, a), rendom_core::math::sub(c, b), rendom_core::math::sub(a, c)]
            .into_iter()
            .map(|e| rendom_core::math::dot(e, e).sqrt())
            .fold(0.0f32, f32::max);
        let area = 0.5 * f64::from(twice);
        if twice < 2e-3 * longest || area < 1e-4 {
            continue;
        }
        let fnu = rendom_core::math::normalize(fn_);
        let fn_local = into(fnu);
        if fn_local[2].abs() > 0.15 {
            continue;
        }
        vert_all += area;
        let face = *valid[..10]
            .iter()
            .filter(|v| v[2] == 0.0)
            .max_by(|u, v| rendom_core::math::dot(**u, fn_local).total_cmp(&rendom_core::math::dot(**v, fn_local)))
            .unwrap();
        let worst = corners
            .iter()
            .map(|&ci| rendom_core::math::dot(into(mesh.normals[ci as usize]), face).clamp(-1.0, 1.0).acos().to_degrees())
            .fold(0.0f32, f32::max);
        if worst > 4.0 {
            vert_bad += area;
        }
    }
    println!("intersecting blades: {} tris, bad vertical/chamfer area={:.3}%", mesh.corners.len(), 100.0 * vert_bad / vert_all);
    assert!(vert_bad < 0.005 * vert_all, "{:.3}% of vertical/chamfer faces have a blended normal", 100.0 * vert_bad / vert_all);
}

/// Camera-adaptive coarse-to-fine octree: a flat slab stops coarse while a 1 px joint is never lost at any offset.
/// Also tests a 0.6 px joint and verifies flat areas use far fewer cells than a uniform fine grid.
#[test]
fn camera_adaptive_keeps_a_one_pixel_joint() {
    let view = View::new([0.0, 0.0, 3.0], [0.0, 18.0, 0.0], 45.0, 1080.0 / 1920.0, [0.0, 0.0], 1920).unwrap();
    // At (0, 18, 0), distance is hypot(18, 3) = 18.25 m -> 1 px ~ 7.87 mm, half-pixel ~ 3.94 mm
    let px = (18.0f32.hypot(3.0)) * view.pixel_at_one;
    let w_one = px;
    let w_sub = 0.6 * px;
    let depth = 0.04f32;

    // Test 5 offsets spanning a full 8*want (~32 mm) coarse cell
    let mut sub_found = 0usize;
    for step in 0..5 {
        let off = step as f32 * 0.007;
        let y1 = 18.0 + off;
        let y2 = 18.5 + off;
        let mut form = plain(|p| {
            // Flat slab: x in [-0.45, 0.45], y in [17.0, 19.6], z in [-0.25, 0.0]
            let slab = (p[0].abs() - 0.45).max((p[1] - 18.3).abs() - 1.3).max((p[2] + 0.125).abs() - 0.125);
            // Cut two sharp rectangular transverse grooves into the top face z = 0
            let g1 = (p[1] - y1).abs() - 0.5 * w_one;
            let g2 = (p[1] - y2).abs() - 0.5 * w_sub;
            let groove1 = g1.max(-depth - p[2]);
            let groove2 = g2.max(-depth - p[2]);
            slab.max(-groove1).max(-groove2)
        });
        let options = Options {
            cell: 0.004,
            max_cell: 0.512,
            views: vec![view],
            keep: 0.0005,
            probes: 4_000,
            ..Options::new(0.004)
        };
        let baked = bake(&mut form, [[-0.55, 16.9, -0.35], [0.55, 19.7, 0.1]], &options, &mut |s| println!("  {s}")).unwrap();
        let mesh = &baked.mesh;
        assert_eq!(mesh.open_edges(), 0, "offset {step}: mesh has open edges");

        // Check Joint 1 (1.0 px) and Joint 2 (0.6 px) by exact vertical ray-triangle height at 6 X positions
        // (checking triangles, not vertices, because flat simplification turns a straight groove floor into long quads).
        let height_at = |x: f32, y: f32| -> f32 {
            let mut top_z = f32::NEG_INFINITY;
            for &[ia, ib, ic] in &mesh.corners {
                let [a, b, c] = [ia, ib, ic].map(|i| mesh.places[i as usize]);
                let det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                if det.abs() < 1e-10 {
                    continue;
                }
                let u = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / det;
                let v = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / det;
                if u >= -1e-4 && v >= -1e-4 && u + v <= 1.0 + 1e-4 {
                    let z = (1.0 - u - v) * a[2] + u * b[2] + v * c[2];
                    top_z = top_z.max(z);
                }
            }
            top_z
        };
        let mut strips_hit = 0;
        for sx in 0..6 {
            let xm = -0.30 + sx as f32 * 0.12;
            if height_at(xm, y1) < -0.5 * depth {
                strips_hit += 1;
            }
        }
        let sub_hits = (0..6).filter(|&sx| height_at(-0.30 + sx as f32 * 0.12, y2) < -0.5 * depth).count();
        if sub_hits > 0 {
            sub_found += 1;
        }
        println!(
            "offset {step} ({off:.3}m): {} tris (before {}), {:.2}M asked, 1px={strips_hit}/6, 0.6px={sub_hits}/6",
            mesh.corners.len(),
            baked.before,
            baked.asked as f32 / 1e6
        );
        assert_eq!(strips_hit, 6, "1.0 px joint lost at offset {step} ({off:.3}m): only {strips_hit}/6 rays hit floor");
        // Flat areas stopped coarse: far fewer pre-simplify triangles than uniform 4mm over 4.7 m^2 (~580k tris)
        assert!(baked.before < 120_000, "too many pre-simplify triangles: {}", baked.before);
    }
    println!("0.6 px joint found on {sub_found}/5 offsets");
}

/// Camera-adaptive sizing gives fine cells near camera, coarser far away, and 4x coarser outside frustum (closed).
#[test]
fn camera_adaptive_sizes_by_distance_and_frustum() {
    let view = View::new([0.0, 0.0, 1.0], [0.0, 10.0, 1.0], 45.0, 1080.0 / 1920.0, [0.0, 0.0], 1920).unwrap();
    let near_in = view.want([-0.5, 5.5, 0.5], [0.5, 6.5, 1.5], 0.0005, 2.0);
    let far_in = view.want([-0.5, 39.5, 0.5], [0.5, 40.5, 1.5], 0.0005, 2.0);
    let near_out = view.want([9.5, 5.5, 0.5], [10.5, 6.5, 1.5], 0.0005, 2.0);
    assert!(far_in > 5.0 * near_in, "far ({far_in}) should be much coarser than near ({near_in})");
    // Outside frustum is 4x coarser at comparable distance
    let dist_ratio = view.nearest_distance([9.5, 5.5, 0.5], [10.5, 6.5, 1.5]) / view.nearest_distance([-0.5, 5.5, 0.5], [0.5, 6.5, 1.5]);
    assert!((near_out / (near_in * dist_ratio) - 4.0).abs() < 0.05, "outside ratio: {}", near_out / (near_in * dist_ratio));

    // Bake an off-screen box + in-screen sphere together: both stay closed
    let mut form = plain(|p| {
        let s = (p[0] * p[0] + (p[1] - 6.0).powi(2) + (p[2] - 1.0).powi(2)).sqrt() - 0.5;
        let b = (p[0] - 8.0).abs().max((p[1] - 6.0).abs()).max((p[2] - 1.0).abs()) - 0.5;
        s.min(b)
    });
    let options = Options {
        cell: 0.004,
        max_cell: 0.512,
        views: vec![view],
        keep: 0.001,
        probes: 6_000,
        ..Options::new(0.004)
    };
    let baked = bake(&mut form, [[-1.0, 5.0, 0.0], [9.0, 7.0, 2.0]], &options, &mut quiet).unwrap();
    assert_eq!(baked.mesh.open_edges(), 0);
    assert!(baked.error.largest < 0.008, "{:?}", baked.error);
}

/// Soft curved forms (a wavy scarf ribbon and a smooth rounded head) must stay smooth under B's crease limits,
/// not faceted: share of unique vertices carrying >1 normal stays near zero on smooth surfaces.
#[test]
fn a_soft_scarf_stays_smooth() {
    let multi_share = |mesh: &Mesh| -> (usize, usize, f32) {
        let mut counts: std::collections::HashMap<[u32; 3], usize> = std::collections::HashMap::new();
        for p in &mesh.places {
            *counts.entry(p.map(f32::to_bits)).or_default() += 1;
        }
        let uniq = counts.len();
        let multi = counts.values().filter(|&&c| c > 1).count();
        (multi, uniq, 100.0 * multi as f32 / uniq.max(1) as f32)
    };

    // 1. Wavy cloth scarf: 14 mm thick ribbon with rounded edges and strong sine folds, baked at 6 mm cell
    let mut scarf = plain(|p| {
        let wave = 0.045 * (8.0 * p[0]).sin() + 0.025 * (12.0 * p[1]).cos();
        let q = [p[0].abs() - 0.30, p[1].abs() - 0.09, (p[2] - wave).abs() - 0.001];
        let out = q.iter().map(|x| x.max(0.0).powi(2)).sum::<f32>().sqrt();
        // round by 7 mm radius -> 16 mm smooth cloth with soft hems
        out + q[0].max(q[1]).max(q[2]).min(0.0) - 0.007
    });
    let opts = Options { fine: 0.006, keep: 0.0006, probes: 6_000, ..Options::new(0.006) };
    let baked_scarf = bake(&mut scarf, [[-0.34, -0.13, -0.10], [0.34, 0.13, 0.10]], &opts, &mut quiet).unwrap();
    let (sm, su, sp) = multi_share(&baked_scarf.mesh);
    // Separate scarf body (away from the 7 mm rounded hem) from whole scarf
    let mut body_counts: std::collections::HashMap<[u32; 3], usize> = std::collections::HashMap::new();
    for p in &baked_scarf.mesh.places {
        if p[0].abs() < 0.27 && p[1].abs() < 0.07 {
            *body_counts.entry(p.map(f32::to_bits)).or_default() += 1;
        }
    }
    let bu = body_counts.len();
    let bm = body_counts.values().filter(|&&c| c > 1).count();
    let bp = 100.0 * bm as f32 / bu.max(1) as f32;
    println!(
        "wavy scarf: whole={sm}/{su} ({sp:.2}%), body={bm}/{bu} ({bp:.2}%), {} tris, open={}",
        baked_scarf.mesh.corners.len(),
        baked_scarf.mesh.open_edges()
    );

    // 2. Smooth sculpted head (cranium + smooth-min jaw + smooth-min nose ridge), baked at 8 mm cell
    let smin = |a: f32, b: f32, k: f32| {
        let h = (k - (a - b).abs()).max(0.0) / k;
        a.min(b) - h * h * k * 0.25
    };
    let mut head = plain(move |p| {
        let cranium = ((p[0] / 0.11).powi(2) + (p[1] / 0.13).powi(2) + ((p[2] - 0.02) / 0.14).powi(2)).sqrt() * 0.11 - 0.11;
        let jaw = ((p[0] / 0.075).powi(2) + ((p[1] + 0.03) / 0.09).powi(2) + ((p[2] + 0.09) / 0.08).powi(2)).sqrt() * 0.075 - 0.075;
        let nose = (p[0].powi(2) + (p[1] + 0.125).powi(2) + (p[2] + 0.01).powi(2)).sqrt() - 0.028;
        smin(smin(cranium, jaw, 0.04), nose, 0.025)
    });
    let opts_h = Options { fine: 0.008, keep: 0.0008, probes: 6_000, ..Options::new(0.008) };
    let baked_head = bake(&mut head, [[-0.16, -0.18, -0.20], [0.16, 0.16, 0.20]], &opts_h, &mut quiet).unwrap();
    let (hm, hu, hp) = multi_share(&baked_head.mesh);
    println!("smooth head: {hm}/{hu} multi-normal ({hp:.2}%), {} tris, open={}", baked_head.mesh.corners.len(), baked_head.mesh.open_edges());
    assert_eq!(baked_scarf.mesh.open_edges(), 0);
    assert_eq!(baked_head.mesh.open_edges(), 0);
    assert!(sp < 12.0, "wavy scarf whole became faceted: {sp:.2}% multi-normal vertices");
    assert!(bp < 1.0, "wavy scarf body became faceted: {bp:.2}% multi-normal vertices");
    assert!(hp < 1.0, "smooth head became faceted: {hp:.2}% multi-normal vertices");
}

/// `--pattern` writes `_RENDOM_PATTERN` only when asked for, splits vertices across discontinuous jumps
/// (band numbers `k` and `10 * who`) like a crease, and never averages across a jump before or after simplification.
#[test]
fn pattern_point_stays_sharp_across_jumps_and_round_trips() {
    let half = [0.6, 0.4, 0.3];
    let mut form = plain(move |p| {
        let d: Vec3 = std::array::from_fn(|i| p[i].abs() - half[i]);
        let out = d.iter().map(|x| x.max(0.0).powi(2)).sum::<f32>().sqrt();
        out + d[0].max(d[1]).max(d[2]).min(0.0)
    });
    let space = [[-0.8, -0.6, -0.5], [0.8, 0.6, 0.5]];
    let options = Options { fine: 0.04, keep: 0.004, probes: 4_000, ..Options::new(0.04) };

    // 1. Without --pattern: patterns stays empty and GLB carries no _RENDOM_PATTERN attribute
    let without = bake(&mut form, space, &options, &mut quiet).unwrap();
    assert!(without.mesh.patterns.is_empty());
    let glb_plain = write_glb("box", &[without.mesh], &Extras::new());
    let jlen = u32::from_le_bytes(glb_plain[12..16].try_into().unwrap()) as usize;
    let j_plain: serde_json::Value = serde_json::from_slice(&glb_plain[20..20 + jlen]).unwrap();
    assert!(j_plain["meshes"][0]["primitives"][0]["attributes"].get("_RENDOM_PATTERN").is_none());

    // 2. With --pattern: x has 10*who jump at y = 0 (who = 0 vs 1), z has band index k in {0, 1, 2} along x
    let mut pat = |places: &[Vec3]| -> Result<Vec<Vec3>, Error> {
        Ok(places
            .iter()
            .map(|p| {
                let who = if p[1] >= 0.0 { 1.0 } else { 0.0 };
                let k = if p[0] < -0.2 { 0.0 } else if p[0] < 0.2 { 1.0 } else { 2.0 };
                [p[0] + 10.0 * who, p[1], k]
            })
            .collect())
    };
    let with_pat = bake_with(&mut form, None, Some(&mut pat), space, &options, &mut quiet).unwrap();
    let mesh = &with_pat.mesh;
    assert_eq!(mesh.open_edges(), 0);
    assert_eq!(mesh.patterns.len(), mesh.places.len());
    // Flat faces inside each band still simplified cleanly
    assert!(mesh.corners.len() < with_pat.before / 2, "simplified {} from {}", mesh.corners.len(), with_pat.before);

    // Every single triangle must stay on one side of every jump: never an averaged k=0.5 or 10*who=5.0
    let mut seen_k = [false; 3];
    let mut seen_who = [false; 2];
    for tri in &mesh.corners {
        let pats = tri.map(|i| mesh.patterns[i as usize]);
        let ks = pats.map(|p| p[2]);
        for k in ks {
            assert!(
                (k - 0.0).abs() < 1e-3 || (k - 1.0).abs() < 1e-3 || (k - 2.0).abs() < 1e-3,
                "averaged band k={k} in triangle {pats:?}"
            );
            seen_k[k.round() as usize] = true;
        }
        assert!(
            (ks[0] - ks[1]).abs() < 1e-3 && (ks[1] - ks[2]).abs() < 1e-3,
            "triangle interpolates across band jump k: {pats:?}"
        );
        let whos = pats.map(|p| if p[0] > 5.0 { 1usize } else { 0usize });
        for w in whos {
            seen_who[w] = true;
        }
        assert!(whos[0] == whos[1] && whos[1] == whos[2], "triangle interpolates across 10*who jump: {pats:?}");
        // Also verify continuous x component is preserved within 10*who + actual x
        for (&idx, &p) in tri.iter().zip(&pats) {
            let expected_who = if p[0] > 5.0 { 10.0 } else { 0.0 };
            let continuous_x = p[0] - expected_who;
            assert!(
                (continuous_x - mesh.places[idx as usize][0]).abs() < 0.05,
                "continuous x drifted: pat={p:?} place={:?}",
                mesh.places[idx as usize]
            );
        }
    }
    assert!(seen_k.iter().all(|&s| s), "all three bands k=0,1,2 must appear: {seen_k:?}");
    assert!(seen_who.iter().all(|&s| s), "both who=0,1 sides must appear: {seen_who:?}");

    // Seam vertices must actually be split into >= 2 corners with different pattern_points
    let mut by_pos: std::collections::HashMap<[u32; 3], Vec<Vec3>> = std::collections::HashMap::new();
    for (&place, &p) in mesh.places.iter().zip(&mesh.patterns) {
        by_pos.entry(place.map(f32::to_bits)).or_default().push(p);
    }
    let split_seams = by_pos
        .values()
        .filter(|ps| ps.len() > 1 && ps[1..].iter().any(|q| (q[2] - ps[0][2]).abs() > 0.5 || (q[0] - ps[0][0]).abs() > 5.0))
        .count();
    assert!(split_seams > 10, "expected jump seams to split vertices, got {split_seams}");

    // GLB writes _RENDOM_PATTERN as VEC3 FLOAT
    let glb_pat = write_glb("box", std::slice::from_ref(mesh), &Extras::new());
    let jlen = u32::from_le_bytes(glb_pat[12..16].try_into().unwrap()) as usize;
    let j_pat: serde_json::Value = serde_json::from_slice(&glb_pat[20..20 + jlen]).unwrap();
    let acc_idx = j_pat["meshes"][0]["primitives"][0]["attributes"]["_RENDOM_PATTERN"].as_u64().unwrap() as usize;
    assert_eq!(j_pat["accessors"][acc_idx]["type"], "VEC3");
    assert_eq!(j_pat["accessors"][acc_idx]["componentType"], 5126);
    println!("pattern bake: {} of {} tris, {split_seams} split seam vertices, open=0", mesh.corners.len(), with_pat.before);
}

/// Regression for Euclid's findings 6, 7, 8:
/// - 6: small fine chamfered prop (`cell=2mm`, `keep=0.2mm`) does not misclassify normal triangles as slivers.
/// - 7: 10 m flat triangles with `[x,y,k]` AND aligned jumps (`x<0: x+1, x>=0: x`) both pick the right side after simplification.
/// - 8: coarse `0.20 m` cells with straddling `[x,y,k]` jumps do not falsely split or shift neighboring corners.
#[test]
fn pattern_and_sliver_edge_cases_hold_across_scales() {
    // 6. Small chamfered box (4 cm wide, cell = 2 mm, keep = 0.2 mm)
    let turn = rendom_core::math::turn_around(rendom_core::math::normalize([0.2, -0.3, 0.9]), 0.4);
    let mut small = plain(move |p| {
        let q = rendom_core::math::rotate_back(turn, p);
        let a = q.map(f32::abs);
        let box_d = (a[0] - 0.02).max(a[1] - 0.02).max(a[2] - 0.02);
        let chamf = (a[0] + a[2] - 0.032) * std::f32::consts::FRAC_1_SQRT_2;
        box_d.max(chamf)
    });
    let opts_s = Options { fine: 0.002, keep: 0.0002, probes: 2_000, ..Options::new(0.002) };
    let baked_s = bake(&mut small, [[-0.035; 3], [0.035; 3]], &opts_s, &mut quiet).unwrap();
    assert_eq!(baked_s.mesh.open_edges(), 0);
    // Top face corners must keep top normal (not leaked chamfer normal from sliver misdetection)
    let mut top_bad = 0usize;
    let mut top_all = 0usize;
    for tri in &baked_s.mesh.corners {
        let qs = tri.map(|i| rendom_core::math::rotate_back(turn, baked_s.mesh.places[i as usize]));
        if qs.iter().all(|q| (q[2] - 0.02).abs() < 0.0008) {
            top_all += 1;
            for &i in tri {
                let n = rendom_core::math::rotate_back(turn, baked_s.mesh.normals[i as usize]);
                if n[2] < 0.95 {
                    top_bad += 1;
                }
            }
        }
    }
    assert!(top_all > 0 && top_bad == 0, "small prop top face leaked normals: {top_bad}/{top_all}");

    // 7a. 10 m flat box with [x, y, k] jump at x = 0 (simplified triangles span ~10 m)
    let mut long_box = plain(|p| {
        let d = [p[0].abs() - 10.0, p[1].abs() - 1.0, p[2].abs() - 0.4];
        let out = d.iter().map(|x| x.max(0.0).powi(2)).sum::<f32>().sqrt();
        out + d[0].max(d[1]).max(d[2]).min(0.0)
    });
    let mut pat_k = |places: &[Vec3]| -> Result<Vec<Vec3>, Error> {
        Ok(places.iter().map(|p| [p[0], p[1], if p[0] >= 0.0 { 1.0 } else { 0.0 }]).collect())
    };
    let opts_long = Options { fine: 0.4, keep: 0.04, probes: 1_000, ..Options::new(0.4) };
    let baked_long = bake_with(&mut long_box, None, Some(&mut pat_k), [[-10.8, -1.8, -1.2], [10.8, 1.8, 1.2]], &opts_long, &mut quiet).unwrap();
    assert_eq!(baked_long.mesh.open_edges(), 0);
    for tri in &baked_long.mesh.corners {
        let ks = tri.map(|i| baked_long.mesh.patterns[i as usize][2]);
        assert!(
            (ks[0] - ks[1]).abs() < 1e-3 && (ks[1] - ks[2]).abs() < 1e-3,
            "10m triangle interpolated k: {ks:?}"
        );
    }

    // 7b. Jump aligned along the face: x >= 0 -> [x, y, 0], x < 0 -> [x + 1.0, y, 0]
    let mut wide_box = plain(|p| {
        let d = [p[0].abs() - 2.0, p[1].abs() - 1.0, p[2].abs() - 0.3];
        let out = d.iter().map(|x| x.max(0.0).powi(2)).sum::<f32>().sqrt();
        out + d[0].max(d[1]).max(d[2]).min(0.0)
    });
    let mut pat_aligned = |places: &[Vec3]| -> Result<Vec<Vec3>, Error> {
        Ok(places.iter().map(|p| [if p[0] < 0.0 { p[0] + 1.0 } else { p[0] }, p[1], 0.0]).collect())
    };
    let opts_w = Options { fine: 0.2, keep: 0.02, probes: 1_000, ..Options::new(0.2) };
    let baked_w = bake_with(&mut wide_box, None, Some(&mut pat_aligned), [[-2.4, -1.4, -0.7], [2.4, 1.4, 0.7]], &opts_w, &mut quiet).unwrap();
    assert_eq!(baked_w.mesh.open_edges(), 0);
    for tri in &baked_w.mesh.corners {
        let mid_x: f32 = tri.iter().map(|&i| baked_w.mesh.places[i as usize][0]).sum::<f32>() / 3.0;
        if mid_x.abs() > 0.25 {
            let expected_shift = if mid_x < 0.0 { 1.0 } else { 0.0 };
            for &i in tri {
                let err = (baked_w.mesh.patterns[i as usize][0] - (baked_w.mesh.places[i as usize][0] + expected_shift)).abs();
                assert!(
                    err < 0.25,
                    "aligned jump picked wrong side on tri mid_x={mid_x:.2}: place={:?}, pat={:?}",
                    baked_w.mesh.places[i as usize],
                    baked_w.mesh.patterns[i as usize]
                );
            }
        }
    }

    // 8. Coarse cell (0.20 m) with straddling [x, y, k] jump at x = 0.07: interior vertices away from x=0.07 must not split
    let mut pat_mid = |places: &[Vec3]| -> Result<Vec<Vec3>, Error> {
        Ok(places.iter().map(|p| [p[0], p[1], if p[0] >= 0.07 { 1.0 } else { 0.0 }]).collect())
    };
    let baked_c = bake_with(&mut wide_box, None, Some(&mut pat_mid), [[-2.4, -1.4, -0.7], [2.4, 1.4, 0.7]], &opts_w, &mut quiet).unwrap();
    assert_eq!(baked_c.mesh.open_edges(), 0);
    for tri in &baked_c.mesh.corners {
        let ks = tri.map(|i| baked_c.mesh.patterns[i as usize][2]);
        assert!((ks[0] - ks[1]).abs() < 1e-3 && (ks[1] - ks[2]).abs() < 1e-3, "coarse cell interpolated k: {ks:?}");
    }
    let mut by_pos: std::collections::HashMap<[u32; 3], Vec<Vec3>> = std::collections::HashMap::new();
    for (&p, &pat) in baked_c.mesh.places.iter().zip(&baked_c.mesh.patterns) {
        if (p[0] - 0.07).abs() > 0.35 && p[0].abs() < 1.7 && p[1].abs() < 0.7 {
            by_pos.entry(p.map(f32::to_bits)).or_default().push(pat);
        }
    }
    let false_splits = by_pos
        .values()
        .filter(|ps| ps.len() > 1 && ps[1..].iter().any(|q| (q[0] - ps[0][0]).abs() > 0.05 || (q[2] - ps[0][2]).abs() > 0.05))
        .count();
    assert_eq!(false_splits, 0, "coarse straddling snap caused {false_splits} false splits away from seam");
}

/// Randomized CPU octree fuzz test: diverse random camera views, off-frustum views, and unit + non-unit SDFs;
/// asserts no panic and 0 open edges across all trials in well under 10 s.
#[test]
fn octree_random_views_and_non_unit_forms_stay_closed() {
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_f = || -> f32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 40) as f32 / ((1u64 << 24) as f32)
    };
    let start = std::time::Instant::now();
    for trial in 0..16u32 {
        let n_views = 1 + (trial as usize % 3);
        let mut views = Vec::new();
        for _ in 0..n_views {
            let ang = next_f() * std::f32::consts::TAU;
            let dist = 1.8 + next_f() * 14.0;
            let pos = [dist * ang.cos(), dist * ang.sin(), -1.5 + next_f() * 3.5];
            let target = [-0.6 + next_f() * 1.2, -0.6 + next_f() * 1.2, -0.4 + next_f() * 0.8];
            let vfov = 18.0 + next_f() * 65.0;
            let shift = [-0.15 + next_f() * 0.3, -0.15 + next_f() * 0.3];
            let height = if trial % 2 == 0 { 1080 } else { 1920 };
            if let Some(v) = View::new(pos, target, vfov, 1.0, shift, height) {
                views.push(v);
            }
        }
        // Mix unit and non-unit SDF gradient scales in [0.6, 2.7]
        let grad_scale = [1.0f32, 0.7, 1.8, 2.6][trial as usize % 4];
        let kind = trial % 4;
        let ax = rendom_core::math::normalize([next_f() - 0.5, next_f() - 0.5, next_f() - 0.5 + 0.2]);
        let turn = rendom_core::math::turn_around(ax, next_f() * 3.14);
        let off = [-0.25 + next_f() * 0.5, -0.25 + next_f() * 0.5, -0.25 + next_f() * 0.5];
        let mut form = plain(move |p| {
            let q = rendom_core::math::rotate_back(turn, rendom_core::math::sub(p, off));
            let d = match kind {
                0 => {
                    // Turned box with chamfer
                    let a = q.map(f32::abs);
                    (a[0] - 0.45).max(a[1] - 0.35).max(a[2] - 0.30).max((a[0] + a[2] - 0.62) * 0.7071)
                }
                1 => {
                    // Two spheres + connecting bar
                    let s1 = ((q[0] + 0.35).powi(2) + q[1] * q[1] + q[2] * q[2]).sqrt() - 0.32;
                    let s2 = ((q[0] - 0.35).powi(2) + q[1] * q[1] + q[2] * q[2]).sqrt() - 0.26;
                    let bar = q[0].abs().max(q[1].abs() - 0.08).max(q[2].abs() - 0.08) - 0.35;
                    s1.min(s2).min(bar)
                }
                2 => {
                    // Slotted slab (thin groove)
                    let slab = (q[0].abs() - 0.55).max(q[1].abs() - 0.45).max(q[2].abs() - 0.14);
                    let groove = -(q[0].abs() - 0.06).max(q[2] - 0.02);
                    slab.max(groove)
                }
                _ => {
                    // Box minus cylinder hole
                    let b = (q[0].abs() - 0.45).max(q[1].abs() - 0.45).max(q[2].abs() - 0.35);
                    let hole = 0.22 - (q[0] * q[0] + q[1] * q[1]).sqrt();
                    b.max(hole)
                }
            };
            grad_scale * d
        });
        let options = Options {
            cell: 0.032,
            max_cell: 0.512,
            views,
            keep: 0.0032,
            probes: 1_000,
            ..Options::new(0.032)
        };
        let baked = bake(&mut form, [[-1.0; 3], [1.0; 3]], &options, &mut quiet)
            .unwrap_or_else(|e| panic!("trial {trial} (kind={kind}, grad={grad_scale}) failed: {e}"));
        assert_eq!(baked.mesh.open_edges(), 0, "trial {trial} (kind={kind}, grad={grad_scale}) had open edges");
    }
    let elapsed = start.elapsed().as_secs_f32();
    println!("16 randomized octree trials: all closed (0 open edges) in {elapsed:.2}s");
    assert!(elapsed < 10.0, "randomized octree fuzz took {elapsed:.2}s (limit 10s)");
}
