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
