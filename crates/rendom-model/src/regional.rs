use crate::check::shape;
use crate::mixed::{Region, triangulate};
use crate::regions::{RegionKind, Regions, region_digest};
use crate::{EvenOptions, refused, relax};
use rendom_core::Error;
use rendom_mesh::Mesh;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum RegionMethod {
    Flat,
    Even { triangles: usize, adaptive: bool },
    Relax { passes: u32 },
    Keep,
}

#[derive(Serialize)]
pub struct RegionalChange {
    pub region: u32,
    pub method: RegionMethod,
    pub before_triangles: usize,
    pub after_triangles: usize,
}

/// Apply different methods to a reference catalogue, leaving unselected faces
/// and all shared borders in place. The catalogue belongs to the source mesh;
/// generate it once and use that same source for each alternative.
pub fn remesh_regions(
    input: &Mesh,
    reference: &Regions,
    methods: &BTreeMap<u32, RegionMethod>,
    error_mm: f32,
) -> Result<(Mesh, Vec<RegionalChange>), Error> {
    if !error_mm.is_finite() || error_mm <= 0.0 {
        return Err(refused(
            "a regional operation needs a positive error",
            "pass the permitted error in millimetres",
        ));
    }
    if reference.source_digest != region_digest(input)
        || reference.face_region.len() != input.triangles.len()
    {
        return Err(refused(
            "this region catalogue belongs to different geometry",
            "fit regions on the original input",
        ));
    }
    if input.parts.len() != 1
        || !input.pictures.is_empty()
        || !input.patterns.is_empty()
        || input.corners.iter().any(|c| c.colour != [1.0; 4])
    {
        return Err(refused(
            "regional remeshing needs a single unpainted part",
            "apply regional geometry changes before painting",
        ));
    }
    let before = shape(input);
    if !before.closed {
        return Err(refused(
            "regional remeshing needs a closed input surface",
            "inspect the source edges first",
        ));
    }
    let mut index = BTreeMap::<u32, Vec<usize>>::new();
    for (face, &id) in reference.face_region.iter().enumerate() {
        index.entry(id).or_default().push(face);
    }
    let mut positions = HashMap::new();
    let canonical: Vec<_> = input
        .corners
        .iter()
        .map(|corner| {
            let next = positions.len() as u32;
            *positions
                .entry(corner.place.map(|v| if v == 0.0 { 0 } else { v.to_bits() }))
                .or_insert(next)
        })
        .collect();
    let mut mesh = input.clone();
    mesh.triangles.clear();
    let mut results = Vec::new();
    for (id, method) in methods {
        let faces = index.get(id).ok_or_else(|| {
            refused(
                format!("unknown region r{id}"),
                "read the region catalogue for this source",
            )
        })?;
        let source_faces = faces.iter().map(|&f| input.triangles[f]);
        let start = mesh.triangles.len();
        match *method {
            RegionMethod::Keep => mesh.triangles.extend(source_faces),
            RegionMethod::Flat => {
                let info = reference
                    .regions
                    .iter()
                    .find(|region| region.id == *id && region.kind == RegionKind::Flat)
                    .ok_or_else(|| {
                        refused(
                            format!("r{id} is not a fitted plane"),
                            "use even remeshing or keep the region",
                        )
                    })?;
                let region = Region {
                    faces: faces.clone(),
                    axis: info.normal,
                    flat: true,
                };
                let faces = triangulate(input, &canonical, &region, &BTreeSet::new(), &|_| true)
                    .ok_or_else(|| {
                        refused(
                            format!("r{id} cannot be retriangulated with the fixed border"),
                            "keep this region or try even remeshing",
                        )
                    })?;
                mesh.triangles.extend(faces);
            }
            RegionMethod::Even { .. } | RegionMethod::Relax { .. } => {
                let mut patch = input.clone();
                patch.corners.clear();
                let mut local = HashMap::new();
                patch.triangles = source_faces
                    .map(|triangle| {
                        triangle.map(|index| {
                            *local.entry(index).or_insert_with(|| {
                                let local = patch.corners.len() as u32;
                                patch.corners.push(input.corners[index as usize]);
                                local
                            })
                        })
                    })
                    .collect();
                patch.parts[0].count = patch.triangles.len() as u32;
                let edited = match *method {
                    RegionMethod::Even {
                        triangles,
                        adaptive,
                    } => {
                        crate::even::remesh(
                            &patch,
                            EvenOptions {
                                triangles,
                                error_mm,
                                passes: 8,
                                adaptive,
                                feature_angle_degrees: 50.0,
                            },
                            None,
                            true,
                        )?
                        .0
                    }
                    RegionMethod::Relax { passes } => relax(&patch, &patch, error_mm, passes)?.0,
                    _ => unreachable!("mesh-editing methods"),
                };
                let base = mesh.corners.len() as u32;
                mesh.corners.extend(edited.corners);
                mesh.triangles
                    .extend(edited.triangles.into_iter().map(|t| t.map(|i| i + base)));
            }
        }
        results.push(RegionalChange {
            region: *id,
            method: *method,
            before_triangles: faces.len(),
            after_triangles: mesh.triangles.len() - start,
        });
    }
    mesh.triangles.extend(
        input
            .triangles
            .iter()
            .zip(&reference.face_region)
            .filter_map(|(&t, id)| (!methods.contains_key(id)).then_some(t)),
    );
    mesh.parts[0].count = mesh.triangles.len() as u32;
    let after = shape(&mesh);
    if !after.closed
        || before.components != after.components
        || before.euler_characteristic != after.euler_characteristic
    {
        return Err(refused(
            "the regional edits did not preserve the closed shared borders",
            "reduce the number of edits or keep the affected regions",
        ));
    }
    Ok((mesh, results))
}
