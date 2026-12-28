use parry3d::shape::Ball;
use rendom_mesh::{Corner, Material, Mesh, Part, Picture};
use rendom_model::{Limit, check, light, maps, read, unwrap, write};

fn sphere() -> Mesh {
    let (vertices, triangles) = Ball::new(1.0).to_trimesh(32, 18);
    let count = triangles.len() as u32;
    Mesh {
        corners: vertices
            .iter()
            .map(|point| Corner {
                place: point.to_array(),
                normal: point.normalize().to_array(),
                ..Corner::default()
            })
            .collect(),
        triangles,
        parts: vec![Part {
            node: "sphere".into(),
            material: 0,
            first: 0,
            count,
            cut: false,
        }],
        materials: vec![Material::default()],
        pictures: Vec::<Picture>::new(),
        bounds: [[-1.0; 3], [1.0; 3]],
        moments: Vec::new(),
        patterns: Vec::new(),
        skeleton: None,
        ignored: Vec::new(),
    }
}

#[test]
fn closed_simplified_surface_keeps_topology_and_unwraps_without_overlap() {
    let folder = tempfile::tempdir().unwrap();
    let heavy = sphere();
    let before = check(&heavy, 256);
    assert!(before.closed);
    let (light, note) = light(&heavy, Limit::Triangles(380)).unwrap();
    assert!(note.output_triangles < note.input_triangles);
    let (uv, atlas) = unwrap(&light, 256, 4, &folder.path().join("layout.png")).unwrap();
    assert!(atlas.texels_per_metre > 0.0);
    let file = folder.path().join("uv.glb");
    write(&file, &uv).unwrap();
    let saved = read(&file).unwrap();
    let after = check(&saved, 256);
    assert!(after.closed);
    assert_eq!(after.components, before.components);
    assert_eq!(after.euler_characteristic, before.euler_characteristic);
    assert_eq!(after.uv_faces, after.triangles);
    assert_eq!(after.uv_overlap_pairs, 0);
    assert_eq!(after.uv_outside_faces, 0);
}

#[test]
fn check_distinguishes_shared_uv_edges_from_overlapping_interiors() {
    let mut mesh = sphere();
    mesh.corners.truncate(4);
    for (corner, uv) in
        mesh.corners
            .iter_mut()
            .zip([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    {
        corner.uv = uv;
    }
    mesh.triangles = vec![[0, 1, 2], [0, 2, 3]];
    assert_eq!(check(&mesh, 256).uv_overlap_pairs, 0);
    mesh.triangles.push([0, 1, 2]);
    assert_eq!(check(&mesh, 256).uv_overlap_pairs, 1);
}

#[test]
fn map_files_repeat_bit_for_bit_and_glb_keeps_the_maps() {
    let folder = tempfile::tempdir().unwrap();
    let source = sphere();
    let (light, _) = light(&source, Limit::Triangles(250)).unwrap();
    let (uv, _) = unwrap(&light, 128, 4, &folder.path().join("layout.png")).unwrap();
    let first = folder.path().join("first");
    let second = folder.path().join("second");
    let (baked, report) = maps(&source, &uv, 128, 4, &first).unwrap();
    assert!(report.covered_texels > 0);
    maps(&source, &uv, 128, 4, &second).unwrap();
    for file in [
        "colour.png",
        "normal.png",
        "ao.png",
        "position.png",
        "id.png",
        "roughness.png",
    ] {
        assert_eq!(
            std::fs::read(first.join(file)).unwrap(),
            std::fs::read(second.join(file)).unwrap(),
            "{file}"
        );
    }
    let file = folder.path().join("baked.glb");
    write(&file, &baked).unwrap();
    let read = read(&file).unwrap();
    for picture in &baked.pictures {
        assert_eq!(
            read.pictures.iter().find(|p| p.name == picture.name),
            Some(picture)
        );
    }
    assert!(read.materials[0].normal_picture.is_some());
    assert!(read.materials[0].colour_picture.is_some());
    assert!(read.materials[0].rough_picture.is_some());
    assert!(read.materials[0].occlusion_picture.is_some());
}

#[test]
fn bevel_replaces_a_box_crease_with_a_watertight_strip() {
    use parry3d::{math::Vector, shape::Cuboid};
    let (vertices, triangles) = Cuboid::new(Vector::new(0.3, 0.3, 0.4)).to_trimesh();
    let mut cube = sphere();
    cube.corners = vertices
        .iter()
        .map(|p| Corner {
            place: p.to_array(),
            ..Corner::default()
        })
        .collect();
    cube.parts[0].count = triangles.len() as u32;
    cube.triangles = triangles;
    let (bevel, proof) = rendom_model::bevel(&cube, rendom_model::Bevel::Millimetres(4.0)).unwrap();
    let check = check(&bevel, 256);
    assert!(check.closed);
    assert_eq!(proof.strips, 12);
    assert_eq!(proof.corner_patches, 8);
    assert_eq!(check.hard_edges.razor_m, 0.0);
}

#[test]
fn separates_closed_boxes_touching_at_an_edge() {
    use parry3d::{math::Vector, shape::Cuboid};
    let (vertices, triangles) = Cuboid::new(Vector::splat(0.5)).to_trimesh();
    let mut mesh = sphere();
    mesh.corners.clear();
    mesh.triangles.clear();
    for offset in [Vector::ZERO, Vector::new(1.0, 1.0, 0.0)] {
        let start = mesh.corners.len() as u32;
        mesh.corners.extend(vertices.iter().map(|p| Corner {
            place: (*p + offset).to_array(),
            normal: p.normalize().to_array(),
            ..Corner::default()
        }));
        mesh.triangles
            .extend(triangles.iter().map(|t| t.map(|i| i + start)));
    }
    mesh.parts[0].count = mesh.triangles.len() as u32;
    assert!(!check(&mesh, 128).closed);
    let (separated, report) = rendom_model::separate(&mesh, 0.05).unwrap();
    let after = check(&separated, 128);
    assert!(after.closed);
    assert_eq!(after.components, 2);
    assert_eq!(report.separated_positions, 2);
}

#[test]
fn locally_retriangulated_plane_keeps_the_shared_border_closed() {
    use std::collections::BTreeMap;
    let mut mesh = sphere();
    mesh.corners.clear();
    mesh.triangles.clear();
    const N: u32 = 8;
    for axis in 0..3 {
        for sign in [-1.0, 1.0] {
            let start = mesh.corners.len() as u32;
            for y in 0..=N {
                for x in 0..=N {
                    let mut place = [0.0; 3];
                    let mut normal = [0.0; 3];
                    normal[axis] = sign;
                    place[axis] = sign;
                    place[(axis + 1) % 3] = 2.0 * x as f32 / N as f32 - 1.0;
                    place[(axis + 2) % 3] = 2.0 * y as f32 / N as f32 - 1.0;
                    mesh.corners.push(Corner {
                        place,
                        normal,
                        ..Corner::default()
                    });
                }
            }
            for y in 0..N {
                for x in 0..N {
                    let a = start + y * (N + 1) + x;
                    let b = a + 1;
                    let d = a + N + 1;
                    let c = d + 1;
                    let faces = if sign > 0.0 {
                        [[a, b, c], [a, c, d]]
                    } else {
                        [[a, c, b], [a, d, c]]
                    };
                    mesh.triangles.extend(faces);
                }
            }
        }
    }
    mesh.parts[0].count = mesh.triangles.len() as u32;
    let catalog = rendom_model::regions(&mesh, 2.0).unwrap();
    let first = &catalog.regions[0];
    assert_eq!(catalog.regions.len(), 6);
    let methods = BTreeMap::from([(first.id, rendom_model::RegionMethod::Flat)]);
    let (new, changes) = rendom_model::remesh_regions(&mesh, &catalog, &methods, 2.0).unwrap();
    assert!(check(&new, 256).closed);
    assert_eq!(check(&new, 256).euler_characteristic, 2);
    assert!(changes[0].after_triangles < changes[0].before_triangles);
    assert!(new.triangles.len() < mesh.triangles.len());
}

#[test]
fn freeform_regions_are_capped_and_numbered_one_based_by_size() {
    let ball = sphere();
    let catalog = rendom_model::regions(&ball, 2.0).unwrap();
    assert!(!catalog.regions.is_empty());
    assert!(catalog.regions.len() <= 16);
    assert_eq!(catalog.regions[0].id, 1);
    assert_eq!(catalog.regions[0].name, "r1");
    for w in catalog.regions.windows(2) {
        assert!(w[0].triangles >= w[1].triangles);
        assert_eq!(w[1].id, w[0].id + 1);
    }
}
