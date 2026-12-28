use crate::parts::{Film, Moment, World};
use crate::shaders::Shaders;
use rendom_core::math::Vec3;
use rendom_core::{Camera, Error, Ray};
use rendom_gpu::{Device, Kernel};
use rendom_graph::{BufferId, Graph as Passes};
use rendom_look::with_library;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct Params {
    size: [u32; 2],
    view: u32,
    write_linear: u32,
    eye: Vec3,
    near: f32,
    forward: Vec3,
    far: f32,
    key: Vec3,
    ground_count: u32,
    pixel: f32,
}

pub(crate) struct Samples {
    pub hits: BufferId,
    pub edges: Option<Edges>,
    pub normals: Option<[BufferId; 2]>,
    pub wire: Option<BufferId>,
}

pub(crate) struct Edges {
    pub hits: BufferId,
    pub msaa: BufferId,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::NoUninit)]
struct RayParams {
    eye: Vec3,
    sample: u32,
    right: Vec3,
    unused: u32,
    middle: Vec3,
    farthest: f32,
    up: Vec3,
    unused2: u32,
    size: [u32; 2],
}

pub(crate) const VIEW_ALBEDO_CODE: u32 = 6;

pub(crate) struct Views {
    kernel: Kernel,
    rays: Option<Kernel>,
    depth_range: [f32; 2],
    ground: Vec<u32>,
}

impl Views {
    pub(crate) fn new(
        gpu: &Device,
        film: Film<'_>,
        world: &World,
        raster: bool,
    ) -> Result<Self, Error> {
        let mut shaders = Shaders::with_cache(gpu, film.folder, None);
        let source =
            with_library(shaders.engine("views.slang")).define("RASTER_VIEW", u32::from(raster));
        let kernel = shaders.kernel(&source)?;
        let depth_range = depth_range(film, world);
        let ground = film.scene.objects.iter().filter(|object| {
            let [x, y, z] = object.size;
            matches!(object.build, rendom_scene::Build::Plane)
                || (matches!(object.build, rendom_scene::Build::Solid { .. }) && x.min(y) >= 5.0 * z && x.min(y) >= 2.0)
                || object.class == "ground"
        }).map(|object| object.id().0).collect();
        let rays = if raster {
            None
        } else {
            let source = shaders
                .engine("clay_rays.slang")
                .include_dir(rendom_core::SLANG_FOLDER)
                .define("CENTER_SAMPLE", 1);
            Some(shaders.kernel(&source)?)
        };
        Ok(Self {
            kernel,
            rays,
            depth_range,
            ground,
        })
    }

    pub(crate) fn camera_rays(&self, passes: &mut Passes, moment: &Moment) -> BufferId {
        let size = moment.size;
        let camera = moment.camera();
        let [right, middle, up] = camera.frame(size[0] as f32 / size[1] as f32);
        let params = RayParams {
            eye: camera.pos,
            sample: 0,
            right,
            unused: 0,
            middle,
            farthest: 1e6,
            up,
            unused2: 0,
            size,
        };
        let rays = passes.temp_buffer(
            "view rays",
            size_of::<Ray>() as u64 * u64::from(moment.pixels()),
        );
        passes
            .pass("view rays", self.rays.as_ref().expect("ray view camera"))
            .constants("params", &params)
            .write("rays", rays)
            .threads([size[0], size[1], 1]);
        rays
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &self,
        passes: &mut Passes,
        view_code: u32,
        size: [u32; 2],
        camera: &Camera,
        samples: Samples,
        write_linear: bool,
    ) -> (BufferId, BufferId) {
        let pixels = u64::from(size[0]) * u64::from(size[1]);
        let picture = passes.temp_buffer("view picture", 12 * pixels);
        let colour = passes.temp_buffer("view colour", if write_linear { 12 * pixels } else { 16 });
        let [near, far] = self.depth_range;
        let [right, forward, up] = camera.axes();
        let key = std::array::from_fn(|i| -0.65 * right[i] + 0.72 * up[i] - 0.63 * forward[i]);
        let ground = if self.ground.is_empty() { &[u32::MAX] } else { self.ground.as_slice() };
        let ground_ids = passes.temp_buffer("view ground ids", ground.len() as u64 * 4);
        passes.upload(ground_ids, ground);
        let params = Params {
            size,
            view: view_code,
            write_linear: u32::from(write_linear),
            eye: camera.pos,
            near,
            forward,
            far,
            key,
            ground_count: self.ground.len() as u32,
            pixel: camera.pixel_size(1.0, size[1]),
        };
        let hits = samples.hits;
        let mut pass = passes
            .pass("scene view", &self.kernel)
            .constants("view_params", &params)
            .read("hits", hits)
            .read("ground_ids", ground_ids)
            .read("shown", samples.normals.map_or(hits, |n| n[0]))
            .read("wire_coverage", samples.wire.unwrap_or(hits))
            .write("picture", picture)
            .write("colour", colour);
        if let Some(edges) = samples.edges {
            let edge_shown = samples.normals.map_or(edges.hits, |n| n[1]);
            pass = pass
                .read("edge_hits", edges.hits)
                .read("edge_shown", edge_shown)
                .read("msaa_meta", edges.msaa);
        }
        pass.threads([size[0], size[1], 1]);
        (picture, colour)
    }
}

/// A fixed range derived from scene bounds and authored camera positions, independent of the frame.
fn depth_range(film: Film<'_>, world: &World) -> [f32; 2] {
    let length = |v: Vec3| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    let mut include = |at: Vec3, size: Vec3| {
        let r = 0.5 * length(size);
        for i in 0..3 {
            low[i] = low[i].min(at[i] - r);
            high[i] = high[i].max(at[i] + r);
        }
    };
    for object in &film.scene.objects {
        include(object.at, object.size);
    }
    for piece in world.at_hand.iter() {
        include(piece.rest_place, piece.full_size);
    }
    if !low[0].is_finite() {
        return [0.02, 10.0];
    }
    let middle: Vec3 = std::array::from_fn(|i| (high[i] + low[i]) * 0.5);
    let radius = 0.5 * length(std::array::from_fn(|i| high[i] - low[i]));
    let distance = film
        .scene
        .shots
        .iter()
        .flat_map(|shot| &shot.camera)
        .map(|key| length(std::array::from_fn(|i| key.camera.pos[i] - middle[i])))
        .fold(0.0, f32::max);
    [0.02, (distance + radius).max(0.1)]
}
