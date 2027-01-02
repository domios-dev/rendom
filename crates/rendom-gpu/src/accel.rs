use crate::device::Core;
use crate::backend::{Backend, Command, Raw};
use crate::memory::{BufferInner, Memory, Touched};
use crate::{Buffer, Device, Error, Result};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use std::sync::{Arc, Mutex};

pub(crate) const INSTANCE_RECORD_SIZE: u64 = size_of::<vk::AccelerationStructureInstanceKHR>() as u64;

/// An opaque reference in a shape table. The empty reference places no shape.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct ShapeRef(u64);

impl ShapeRef {
    /// The reference for the given position in a backend's ordered shape table.
    pub fn in_table(index: usize) -> Self {
        Self(index as u64 + 1)
    }
}

/// The shapes a shader may place. Appending shapes keeps existing references valid.
#[derive(Clone, Default)]
pub struct ShapeTable(Vec<Accel>);

/// One ordered shape table shared by instance placement and scene construction.
pub struct InstanceShapes {
    shapes: ShapeTable,
    buffer: Buffer,
}

impl InstanceShapes {
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }
}

impl ShapeTable {
    pub fn from_shapes(shapes: Vec<Accel>) -> Self {
        Self(shapes)
    }

    pub fn shapes(&self) -> &[Accel] {
        &self.0
    }

    pub fn reference(&self, index: usize) -> ShapeRef {
        assert!(index < self.0.len());
        ShapeRef::in_table(index)
    }

    pub fn push(&mut self, shape: Accel) -> ShapeRef {
        let index = self.0.len();
        self.0.push(shape);
        self.reference(index)
    }

    pub fn get(&self, shape: ShapeRef) -> Option<&Accel> {
        self.0.get(usize::try_from(shape.0.checked_sub(1)?).ok()?)
    }
}

/// A mesh for a bottom level structure: `[f32; 3]` corners and `u32` indices, three for each triangle.
#[derive(Clone)]
pub struct Mesh {
    pub corners: Buffer,
    pub corner_count: u32,
    pub indices: Buffer,
    pub triangles: u32,
    /// Behind these in `indices` so many more that are a second part of the shape and not opaque: a ray query asks the
    /// shader about each. `CandidatePrimitiveIndex` counts from 0 in both parts.
    pub asked: u32,
}

impl Mesh {
    fn check(&self, name: &str) -> Result<()> {
        let triangles = u64::from(self.triangles) + u64::from(self.asked);
        if self.corners.size() >= u64::from(self.corner_count) * 12 && self.indices.size() >= triangles * 12 {
            return Ok(());
        }
        Err(Error::new(
            "gpu.mesh_size",
            format!(
                "The buffers of the mesh '{name}' are smaller than its {} corners and {triangles} triangles",
                self.corner_count
            ),
            "Corners are three f32 without padding, indices are u32, three for each triangle.",
        ))
    }
}

pub(crate) enum Kind {
    Mesh(Mesh),
    /// A mesh whose corners change from frame to frame (e.g. skinned): built with `PREFER_FAST_BUILD`.
    DynamicMesh(Mesh),
    /// A mesh for ever: [`Device::packed_meshes`] builds it, lets the card write it anew without gaps, and forgets what
    /// it was made of.
    Packing(Mesh),
    Packed,
    Instances { most: u32, shapes: Vec<Accel> },
}

/// A ray structure: a shape made of triangles, or a scene made of placed shapes.
#[derive(Clone)]
pub struct Accel(pub(crate) Arc<AccelInner>);

pub(crate) struct AccelInner {
    core: Arc<Core>,
    pub name: String,
    pub kind: Kind,
    pub handle: vk::AccelerationStructureKHR,
    addr: u64,
    bytes: u64,
    _store: BufferInner,
    /// Room for building; a packed one is never built again.
    pub scratch: Option<BufferInner>,
    pub touched: Mutex<Touched>,
}

fn at(device_address: u64) -> vk::DeviceOrHostAddressConstKHR {
    vk::DeviceOrHostAddressConstKHR { device_address }
}

impl Kind {
    /// The parts of a structure with the number of things in each. `count`: that of the instances.
    pub fn parts(
        &self,
        instances: u64,
        count: u32,
    ) -> Vec<(vk::AccelerationStructureGeometryKHR<'static>, u32)> {
        let first = self.geometry(instances);
        let (Kind::Mesh(m) | Kind::DynamicMesh(m) | Kind::Packing(m)) = self else {
            return vec![(first, count)];
        };
        let mut parts = vec![(first, m.triangles)];
        if m.asked > 0 {
            let mut second = self.geometry(instances).flags(vk::GeometryFlagsKHR::empty());
            second.geometry.triangles.index_data =
                at(m.indices.address() + 12 * u64::from(m.triangles));
            parts.push((second, m.asked));
        }
        parts
    }
    fn geometry(&self, instances: u64) -> vk::AccelerationStructureGeometryKHR<'static> {
        let g = vk::AccelerationStructureGeometryKHR::default().flags(vk::GeometryFlagsKHR::OPAQUE);
        match self {
            Kind::Packed => g,
            Kind::Mesh(m) | Kind::DynamicMesh(m) | Kind::Packing(m) => g.geometry_type(vk::GeometryTypeKHR::TRIANGLES).geometry(
                vk::AccelerationStructureGeometryDataKHR {
                    triangles: vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                        .vertex_format(vk::Format::R32G32B32_SFLOAT)
                        .vertex_stride(12)
                        .vertex_data(at(m.corners.address()))
                        .max_vertex(m.corner_count.saturating_sub(1))
                        .index_type(vk::IndexType::UINT32)
                        .index_data(at(m.indices.address())),
                },
            ),
            Kind::Instances { .. } => g.geometry_type(vk::GeometryTypeKHR::INSTANCES).geometry(
                vk::AccelerationStructureGeometryDataKHR {
                    instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                        .data(at(instances)),
                },
            ),
        }
    }
    pub fn ty(&self) -> vk::AccelerationStructureTypeKHR {
        match self {
            Kind::Mesh(_) | Kind::DynamicMesh(_) | Kind::Packing(_) | Kind::Packed => {
                vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL
            }
            Kind::Instances { .. } => vk::AccelerationStructureTypeKHR::TOP_LEVEL,
        }
    }
    /// A shape is built once and hit often; a scene or skinned mesh is built for every time sample.
    pub fn flags(&self) -> vk::BuildAccelerationStructureFlagsKHR {
        match self {
            Kind::Mesh(_) => vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE,
            Kind::DynamicMesh(_) => {
                vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD
                    | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE
            }
            Kind::Packing(_) | Kind::Packed => {
                vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
                    | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION
            }
            Kind::Instances { .. } => vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD,
        }
    }
}

/// The triangles of [`Device::unit_box`], two for each side: -x +x -y +y -z +z. Corner `c` lies at the high end of axis
/// `a` where bit `a` of `c` is set.
pub const UNIT_BOX_SIDES: [u32; 36] = [
    0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 1, 3, 0, 3, 2, 4, 6,
    7, 4, 7, 5,
];

impl Device {
    /// Bytes in one instance record for this device's shader target.
    pub fn instance_record_size(&self) -> u64 {
        INSTANCE_RECORD_SIZE
    }

    /// Storage for instances written by the target's `place_instance`.
    pub fn instance_buffer(&self, name: &str, count: u32) -> Result<Buffer> {
        let bytes = (u64::from(count) * self.instance_record_size()).max(16);
        let mut buffer = self.0.core.buffer(name, bytes, Memory::Device)?;
        buffer.instances = Some(count);
        Ok(Buffer(Arc::new(buffer)))
    }

    /// Uploads the ordered table that `place_instance` and the scene builder share.
    pub fn upload_shapes(&self, shapes: ShapeTable) -> Result<InstanceShapes> {
        if u32::try_from(shapes.shapes().len()).is_err() || shapes.shapes().iter()
            .any(|shape| matches!(shape.0.kind, Kind::Instances { .. }))
        {
            return Err(Error::new("gpu.shape_table", "The shape table needs a supported number of bottom-level structures", "Give it shapes built from meshes."));
        }
        let addresses: Vec<_> = std::iter::once(0)
            .chain(shapes.shapes().iter().map(|shape| shape.0.addr))
            .collect();
        let buffer = self.upload("instance shapes", &addresses)?;
        Ok(InstanceShapes { shapes, buffer })
    }

    /// Room for a structure over the triangles of a mesh. Build it with `Commands::build` or in a pass list.
    pub fn mesh_accel(&self, name: &str, mesh: Mesh) -> Result<Accel> {
        mesh.check(name)?;
        let n = mesh.triangles;
        self.accel(name, Kind::Mesh(mesh), n)
    }

    /// Room for a dynamic mesh structure whose corners are updated per sample (e.g. skinned meshes).
    /// Built with `PREFER_FAST_BUILD` for fast deterministic rebuilds on every pose.
    pub fn dynamic_mesh_accel(&self, name: &str, mesh: Mesh) -> Result<Accel> {
        mesh.check(name)?;
        let n = mesh.triangles;
        self.accel(name, Kind::DynamicMesh(mesh), n)
    }

    pub(crate) fn compactable_mesh(&self, name: &str, mesh: Mesh) -> Result<Accel> {
        mesh.check(name)?;
        let n = mesh.triangles;
        self.accel(name, Kind::Packing(mesh), n)
    }

    pub(crate) fn packed_mesh(&self, name: &str, bytes: u64) -> Result<Accel> {
        let store = self.0.core.buffer(name, bytes, Memory::Device)?;
        self.accel_in(name, Kind::Packed, store, bytes, None)
    }

    /// Structures over meshes that are built once and hit often, ready to use: no gaps are left in them, and neither
    /// room for building nor the meshes themselves are kept. Waits for the card.
    pub fn packed_meshes(&self, meshes: Vec<(String, Mesh)>) -> Result<Vec<Accel>> {
        let mut all = Vec::new();
        // a few at a time, so that the room for building does not grow with their number
        let mut rest = meshes.into_iter().peekable();
        while rest.peek().is_some() {
            let (mut some, mut triangles) = (Vec::new(), 0);
            while let Some((name, mesh)) = rest.next_if(|(_, m)| some.is_empty() || triangles + m.triangles < 4_000_000) {
                triangles += mesh.triangles + mesh.asked;
                some.push(self.compactable_mesh(&name, mesh)?);
            }
            all.extend(self.pack(&some)?);
        }
        Ok(all)
    }

    fn pack(&self, loose: &[Accel]) -> Result<Vec<Accel>> {
        let meshes: Vec<_> = loose.iter().map(Raw::from).collect();
        let mut commands = self.begin()?;
        for mesh in &meshes {
            self.record(&mut commands, Command::Build { to: mesh, instances: None })?;
        }
        self.record(&mut commands, Command::AskPackedSizes { meshes: &meshes })?;
        let work = self.submit(commands)?;
        let sizes = &self.wait_answers(&work, "build meshes")?.packed_sizes;
        let mut packed = Vec::new();
        let mut commands = self.begin()?;
        for ((from, raw), &size) in loose.iter().zip(&meshes).zip(sizes) {
            let to = self.packed_mesh(from.name(), size)?;
            self.record(&mut commands, Command::Pack { from: raw, to: &Raw::from(&to) })?;
            packed.push(to);
        }
        let work = self.submit(commands)?;
        self.wait(&work, "pack meshes")?;
        Ok(packed)
    }

    /// Room for a structure over at most `most` placed shapes. `shapes` are all shapes the instances may point to.
    pub fn scene_accel(&self, name: &str, most: u32, shapes: &InstanceShapes) -> Result<Accel> {
        self.accel(
            name,
            Kind::Instances {
                most,
                shapes: shapes.shapes.shapes().to_vec(),
            },
            most,
        )
    }

    /// A built scene with no placed shapes.
    pub fn empty_scene_accel(&self) -> Result<Accel> {
        let empty = self.accel("no pieces", Kind::Instances { most: 1, shapes: vec![] }, 1)?;
        let nothing = self.instance_buffer("no instance", 1)?;
        let mut commands = self.commands()?;
        commands.fill(&nothing, 0)?;
        commands.build(&empty, Some((&nothing, 1)))?;
        self.submit(commands)?;
        Ok(empty)
    }

    /// The unit box, corners at -1 and 1, built and ready: the shape of all pieces.
    pub fn unit_box(&self) -> Result<Accel> {
        let corners: Vec<[f32; 3]> = (0..8)
            .map(|c| [0, 1, 2].map(|axis| if c >> axis & 1 == 1 { 1.0 } else { -1.0 }))
            .collect();
        let mesh = Mesh {
            corners: self.upload("unit box corners", &corners)?,
            corner_count: 8,
            indices: self.upload("unit box indices", &UNIT_BOX_SIDES)?,
            triangles: 12,
            asked: 0,
        };
        let shape = self.mesh_accel("unit box", mesh)?;
        let mut c = self.commands()?;
        c.build(&shape, None)?;
        self.submit(c)?;
        Ok(shape)
    }

    fn accel(&self, name: &str, kind: Kind, count: u32) -> Result<Accel> {
        let core = &self.0.core;
        core.alive()?;
        let (g, counts): (Vec<_>, Vec<u32>) = kind.parts(0, count).into_iter().unzip();
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(kind.ty())
            .flags(kind.flags())
            .geometries(&g);
        let mut s = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            core.accel.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &info,
                &counts,
                &mut s,
            );
        }
        let size = s.acceleration_structure_size;
        let store = core.buffer(name, size, Memory::Device)?;
        let scratch = core.buffer(
            &format!("{name} (scratch)"),
            s.build_scratch_size.max(s.update_scratch_size) + core.scratch_align,
            Memory::Device,
        )?;
        self.accel_in(name, kind, store, size, Some(scratch))
    }

    fn accel_in(
        &self,
        name: &str,
        kind: Kind,
        store: BufferInner,
        size: u64,
        scratch: Option<BufferInner>,
    ) -> Result<Accel> {
        let core = &self.0.core;
        unsafe {
            let handle = core
                .accel
                .create_acceleration_structure(
                    &vk::AccelerationStructureCreateInfoKHR::default()
                        .buffer(store.buf)
                        .size(size)
                        .ty(kind.ty()),
                    None,
                )
                .map_err(|r| core.error(&format!("make the ray structure '{name}'"), r))?;
            let addr = core.accel.get_acceleration_structure_device_address(
                &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                    .acceleration_structure(handle),
            );
            Ok(Accel(Arc::new(AccelInner {
                core: core.clone(),
                name: name.into(),
                kind,
                handle,
                addr,
                bytes: store.size + scratch.as_ref().map_or(0, |s| s.size),
                _store: store,
                scratch,
                touched: Mutex::default(),
            })))
        }
    }
}

impl Accel {
    /// Whether both handles refer to the same structure.
    pub fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn name(&self) -> &str {
        &self.0.name
    }
    /// Memory on the card, with the room needed while building.
    pub fn bytes(&self) -> u64 {
        self.0.bytes
    }
    /// The most instances it can hold; 0 for a mesh.
    pub fn capacity(&self) -> u32 {
        if let Kind::Instances { most, .. } = &self.0.kind {
            *most
        } else {
            0
        }
    }
    /// Has it been built yet?
    pub fn is_filled(&self) -> bool {
        crate::device::lock(&self.0.touched).filled
    }
}

impl Drop for AccelInner {
    fn drop(&mut self) {
        unsafe {
            self.core
                .accel
                .destroy_acceleration_structure(self.handle, None)
        };
    }
}
