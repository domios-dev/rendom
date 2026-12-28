use super::Bind;
use crate::View;
use crate::parts::{Film, World};
use crate::shaders::Shaders;
use rendom_core::Error;
use rendom_core::math::Vec3;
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
}

pub(super) struct Views {
    kernel: Kernel,
    depth_range: [f32; 2],
}

impl Views {
    pub(super) fn new(gpu: &Device, film: Film<'_>, world: &World) -> Result<Self, Error> {
        let mut shaders = Shaders::with_cache(gpu, film.folder, None);
        let source = with_library(shaders.engine("fast/views.slang"));
        let kernel = shaders.kernel(&source)?;
        let depth_range = depth_range(film, world);
        Ok(Self {
            kernel,
            depth_range,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &self,
        passes: &mut Passes,
        view: View,
        size: [u32; 2],
        eye: Vec3,
        forward: Vec3,
        hits: [BufferId; 2],
        shown: [BufferId; 2],
        msaa: BufferId,
        write_linear: bool,
    ) -> (BufferId, BufferId) {
        let pixels = u64::from(size[0]) * u64::from(size[1]);
        let picture = passes.temp_buffer("view picture", 12 * pixels);
        let colour = passes.temp_buffer("view colour", if write_linear { 12 * pixels } else { 16 });
        let [near, far] = self.depth_range;
        let params = Params {
            size,
            view: view as u32,
            write_linear: u32::from(write_linear),
            eye,
            near,
            forward,
            far,
        };
        Bind::new(passes, "fast view", &self.kernel)
            .constants("view_params", &params)
            .read("hits", hits[0])
            .read("edge_hits", hits[1])
            .read("shown", shown[0])
            .read("edge_shown", shown[1])
            .read("msaa_meta", msaa)
            .write("picture", picture)
            .write("colour", colour)
            .threads(size);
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
