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
        foliage: None,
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

#[test]
fn direct_part_primitives_are_closed_zero_star_and_uv_clean() {
    use rendom_model::{
        Axis, ModelSpec, PartSpec, Primitive, Wear, build_parts, parts_slang, triangle_quality,
    };

    // 1-segment chamfered board is exactly 44 triangles, 2-segment rounded board is 108.
    let mut b1 = PartSpec::board("chamfer", [0.4, 0.3, 0.08]);
    b1.bevel_mm = 10.0;
    b1.bevel_segments = 1;
    let (m1, r1) = build_parts(&ModelSpec {
        name: "b1".into(),
        uv_size: Some(1024),
        uv_texels_per_metre: None,
        grain: None,
        materials: Vec::new(),
        parts: vec![b1],
    })
    .unwrap();
    assert_eq!(r1.triangles, 44);
    let c1 = check(&m1, 1024);
    assert!(c1.closed && c1.uv_overlap_pairs == 0 && c1.uv_outside_faces == 0);
    assert_eq!(triangle_quality(&m1, None).unwrap().stars, 0);

    // Multi-part suite covering Board, Post, Cone, Turned, Swept, Plate, Roof, Knob, Hewn + mirror/lean/wear.
    let mut board = PartSpec::board("seat", [0.59, 0.538, 0.096]);
    board.bevel_mm = 12.0;
    board.bevel_segments = 2;

    let mut leg = PartSpec::board("rear_leg", [0.078, 0.078, 1.004]);
    leg.at_m = [0.225, 0.216, -0.013];
    leg.bevel_mm = 12.0;
    leg.lean = [0.0, 0.095];
    leg.mirror = vec![Axis::X];

    let mut post = PartSpec::board("post", [0.1; 3]);
    post.primitive = Primitive::Post {
        radius_m: 0.05,
        height_m: 0.4,
        sides: 16,
    };
    post.at_m = [0.8, 0.0, 0.0];
    post.bevel_mm = 6.0;

    let mut cone = PartSpec::board("cone", [0.1; 3]);
    cone.primitive = Primitive::Cone {
        bottom_radius_m: 0.08,
        top_radius_m: 0.03,
        height_m: 0.3,
        sides: 16,
    };
    cone.at_m = [1.2, 0.0, 0.0];
    cone.bevel_mm = 4.0;

    let mut turned = PartSpec::board("turned", [0.1; 3]);
    turned.primitive = Primitive::Turned {
        profile_rz: vec![[0.04, -0.2], [0.06, -0.05], [0.03, 0.1], [0.05, 0.2]],
        sides: 16,
    };
    turned.at_m = [1.6, 0.0, 0.0];

    let mut swept = PartSpec::board("swept", [0.1; 3]);
    swept.primitive = Primitive::Swept {
        path_m: vec![[0.0, 0.0, 0.0], [0.0, 0.05, 0.15], [0.0, 0.0, 0.3]],
        radius_m: 0.025,
        sides: 10,
    };
    swept.at_m = [2.0, 0.0, 0.0];
    swept.bevel_mm = 4.0;

    let mut plate = PartSpec::board("plate", [0.1; 3]);
    plate.primitive = Primitive::Plate {
        outline_m: vec![
            [-0.1, -0.1],
            [0.1, -0.1],
            [0.12, 0.08],
            [0.0, 0.14],
            [-0.12, 0.06],
        ],
        thickness_m: 0.04,
    };
    plate.at_m = [2.4, 0.0, 0.0];
    plate.bevel_mm = 4.0;

    let mut roof = PartSpec::board("roof", [0.1; 3]);
    roof.primitive = Primitive::Roof {
        bottom_m: [0.68, 0.68],
        top_m: [0.32, 0.32],
        height_m: 0.28,
    };
    roof.at_m = [3.2, 0.0, 0.0];
    roof.bevel_mm = 14.0;

    let mut knob = PartSpec::board("knob", [0.1; 3]);
    knob.primitive = Primitive::Knob {
        radius_m: [0.083, 0.083, 0.075],
        segments: 4,
    };
    knob.at_m = [3.2, 0.0, 0.22];

    let mut hewn = PartSpec::board("hewn", [0.1; 3]);
    hewn.primitive = Primitive::Hewn {
        size_m: [0.3, 0.25, 0.18],
        seed: 7,
        chip_mm: 4.0,
    };
    hewn.at_m = [4.0, 0.0, 0.0];
    hewn.wear = Some(Wear {
        seed: 7,
        amount_mm: 4.0,
        frequency: 24.0,
    });

    let mut frame = PartSpec::board("frame", [0.1; 3]);
    frame.primitive = Primitive::Frame {
        outer_m: [0.49, 0.64],
        inner_m: [0.264, 0.392],
        thickness_m: 0.061,
        outer_corner_mm: 0.0,
        inner_corner_mm: 46.0,
        corner_segments: 3,
        opening_offset_m: [0.0, 0.02],
    };
    frame.at_m = [4.8, 0.0, 0.0];
    frame.bevel_mm = 12.0;
    frame.bevel_segments = 2;

    let spec = ModelSpec {
        name: "suite".into(),
        uv_size: Some(2048),
        uv_texels_per_metre: None,
        grain: Some("wood".into()),
        materials: Vec::new(),
        parts: vec![
            board, leg, post, cone, turned, swept, plate, frame, roof, knob, hewn,
        ],
    };
    let (mesh, report) = build_parts(&spec).unwrap();
    assert_eq!(report.part_count, 12); // rear_leg mirrors into 2
    let audit = check(&mesh, 2048);
    assert!(audit.closed, "expected closed parts: {audit:?}");
    assert!(
        audit.open_parts.is_empty(),
        "open parts: {:?}",
        audit.open_parts
    );
    assert_eq!(audit.components, 12);
    assert_eq!(audit.non_manifold_edges, 0);
    assert_eq!(audit.turned_faces, 0);
    assert_eq!(audit.uv_faces, audit.triangles);
    assert_eq!(audit.uv_overlap_pairs, 0);
    assert_eq!(audit.uv_outside_faces, 0);
    let q = triangle_quality(&mesh, None).unwrap();
    assert_eq!(q.stars, 0, "expected 0 stars: {q:?}");
    assert_eq!(q.flat_stars, 0);
    let slang = parts_slang(&spec, "suite");
    assert!(slang.contains("float suite(float3 p)"));
    assert!(slang.contains("float3 suite_colour(float3 p)"));
}
