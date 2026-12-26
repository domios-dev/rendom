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
