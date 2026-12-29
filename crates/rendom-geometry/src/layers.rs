//! Depth, normal, motion, ids and masks from finished hits.

use crate::geometry::{Now, Range, VALUES, top_ranges};
use crate::world::refused;
use bytemuck::{Pod, Zeroable};
use rendom_core::math::{Vec3, add, dot, scale, sub};
use rendom_core::{Camera, Tick};
use rendom_gpu::Result;
use rendom_graph::{BufferId, Graph};

/// The buffers of the data layers, one value for each pixel, row by row from the top. The
/// background is 0 everywhere but in the motion, where it moves with the camera.
#[derive(Debug, Clone, Copy)]
pub struct Layers {
    /// `f32`: metres along the view axis.
    pub depth: BufferId,
    /// `[f32; 3]`: in the world, length 1.
    pub normals: BufferId,
    /// `[f32; 2]`: way to the next frame in pixels, x right, y down.
    pub motion: BufferId,
    /// `[u32; 2]`: object and piece.
    pub ids: BufferId,
}

/// Camera and moment of the frame and of the next one. At a cut the next one would be another
/// picture: give the camera of this frame twice.
#[derive(Debug, Clone, Copy)]
pub struct View {
    /// The camera of sample 0.
    pub camera: Camera,
    /// The camera when the next frame begins.
    pub next_camera: Camera,
    /// When the next frame begins.
    pub next_tick: Tick,
    /// Width and height in pixels.
    pub size: [u32; 2],
}

/// The pieces when the next frame begins.
#[derive(Debug, Clone, Copy)]
pub struct Next<'a> {
    /// A [`rendom_core::PieceNow`] for each row of the world.
    pub places: BufferId,
    /// For each object the rows from the top that rest from the opening of this shutter until
    /// the next frame begins (`rendom_motion::Motion::landed`). They are not read in `places`.
    pub standing: &'a [usize],
}

/// What a mask covers: any of these objects, and pieces with any of these group bits.
#[derive(Debug, Clone, Default)]
pub struct Wanted {
    /// Numbers of objects.
    pub objects: Vec<u32>,
    /// Bits as in `PieceRest::group`.
    pub groups: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Eye {
    pos: Vec3,
    unused: f32,
    forward: Vec3,
    unused2: f32,
    corner: Vec3,
    unused3: f32,
    across: Vec3,
    unused4: f32,
    down: Vec3,
    unused5: f32,
}

impl Eye {
    /// `Camera::frame` says where a pixel looks; this turns it round.
    fn new(camera: &Camera, aspect: f32) -> Self {
        let [right, middle, up] = camera.frame(aspect);
        let along = |v: Vec3| scale(v, 0.5 / dot(v, v));
        Self {
            pos: camera.pos,
            forward: camera.axes()[1],
            corner: add(sub(middle, right), up),
            across: along(right),
            down: scale(along(up), -1.0),
            ..Self::zeroed()
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LayerParams {
    now: Eye,
    next: Eye,
    size: [u32; 2],
    tick: i32,
    frame: u32,
    next_tick: i32,
    landed_ranges: u32,
    same_eye: u32,
    standing_ranges: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaskParams {
    size: [u32; 2],
    objects: u32,
    groups: u32,
    sample: u32,
    samples: u32,
}

impl Now {
    /// The data layers, right after the camera rays of sample 0 were traced. `next` tells where
    /// the pieces are when the next frame begins; it may only be left out when all have landed
    /// and none leaves before.
    pub fn layers(
        &self,
        g: &mut Graph,
        rays: BufferId,
        hits: BufferId,
        next: Option<Next>,
        view: &View,
    ) -> Result<Layers> {
        let Some(moment) = self.moment else {
            return refused(
                "geometry.no_moment",
                "the layers were asked before any sample".into(),
                "Call Now::sample and Now::trace for sample 0 first.",
            );
        };
        if self.now.is_some() && next.is_none() {
            return refused(
                "geometry.no_places",
                "nobody says where the flying pieces are in the next frame".into(),
                "Give the buffer of PieceNow for the tick at which the next frame begins.",
            );
        }
        let standing = match next {
            Some(next) => top_ranges(&self.objects, next.standing)?,
            None => self.landed_ranges.clone(),
        };
        let pixels = u64::from(view.size[0]) * u64::from(view.size[1]);
        let layers = Layers {
            depth: g.temp_buffer("depth", 4 * pixels),
            normals: g.temp_buffer("normals", 12 * pixels),
            motion: g.temp_buffer("motion", 8 * pixels),
            ids: g.temp_buffer("ids", 8 * pixels),
        };
        let aspect = view.size[0] as f32 / view.size[1] as f32;
        let params = LayerParams {
            now: Eye::new(&view.camera, aspect),
            next: Eye::new(&view.next_camera, aspect),
            size: view.size,
            tick: moment.tick.0 as i32,
            frame: moment.frame,
            next_tick: view.next_tick.0 as i32,
            landed_ranges: self.landed_ranges.len() as u32,
            same_eye: u32::from(view.camera == view.next_camera),
            standing_ranges: standing.len() as u32,
        };
        let list = |g: &mut Graph, name: &str, ranges: &[Range]| {
            let mut ranges = ranges.to_vec();
            ranges.resize(ranges.len().max(1), Range::zeroed());
            let list = g.temp_buffer(name, size_of_val(&ranges[..]) as u64);
            g.upload(list, &ranges);
            list
        };
        let landed = list(g, "landed rows", &self.landed_ranges);
        let standing = list(g, "standing rows", &standing);
        let nobody = g.buffer(&self.unused_now);
        let kernel = self.kernels.layers.as_ref().expect("full geometry layers kernel");
        let pass = g.pass("layers", kernel);
        let pass = match moment.values {
            Some(values) if kernel.layout().param(VALUES).is_some() => pass.read(VALUES, values),
            _ => pass,
        };
        let pass = match self.copies {
            Some(([copy_rest, ..], _)) => pass.read("copy_rest", copy_rest),
            None => pass,
        };
        pass.constants("params", &params)
            .read("rays", rays)
            .read("hits", hits)
            .read("now", self.now.unwrap_or(nobody))
            .read("next", next.map_or(nobody, |n| n.places))
            .read("landed", landed)
            .read("standing", standing)
            .read("rest", self.graph_rest)
            .write("depth", layers.depth)
            .write("normals", layers.normals)
            .write("motion", layers.motion)
            .write("ids", layers.ids)
            .threads([view.size[0], view.size[1], 1]);
        Ok(layers)
    }

    /// Adds the camera hits of one sample to a mask: one `f32` for each pixel, which is the
    /// covered share, 0 to 1, after the last of `samples`.
    #[allow(clippy::too_many_arguments)]
    pub fn mask(
        &self,
        g: &mut Graph,
        wanted: &Wanted,
        hits: BufferId,
        share: BufferId,
        size: [u32; 2],
        sample: u32,
        samples: u32,
    ) {
        let params = MaskParams {
            size,
            objects: wanted.objects.len() as u32,
            groups: wanted.groups,
            sample,
            samples,
        };
        let mut list = wanted.objects.clone();
        list.resize(list.len().max(1), 0);
        let objects = g.temp_buffer("objects of the mask", 4 * list.len() as u64);
        g.upload(objects, &list);
        let pass = g
            .pass("mask", self.kernels.mask.as_ref().expect("full geometry mask kernel"))
            .constants("params", &params)
            .read("objects", objects)
            .read("rest", self.graph_rest)
            .read("hits", hits);
        let pass = match self.copies {
            Some(([copy_rest, ..], _)) => pass.read("copy_rest", copy_rest),
            None => pass,
        };
        if sample == 0 {
            pass.write("share", share)
        } else {
            pass.update("share", share)
        }
        .threads([size[0], size[1], 1]);
    }
}

/// Where a place in the world is in the picture of a camera: a helper for tests of the layers.
#[cfg(test)]
fn seen(eye: &Eye, place: Vec3) -> [f32; 2] {
    let way = sub(place, eye.pos);
    let plane = sub(scale(way, 1.0 / dot(way, eye.forward)), eye.corner);
    [dot(plane, eye.across), dot(plane, eye.down)]
}

#[test]
fn the_eye_sees_what_the_camera_sees() {
    let camera = Camera {
        pos: [3.0, -9.0, 2.0],
        target: [-1.0, 2.0, 1.0],
        vfov: 34.0,
        focus: 9.0,
        aperture: 0.0,
        shift: [0.1, -0.05],
    };
    let eye = Eye::new(&camera, 0.5625);
    for place in [[0.0, 0.0, 0.0], [-1.0, 8.0, 3.0], [1.0, -2.0, 1.5]] {
        let ([x, y], _) = camera.screen(place, 0.5625).unwrap();
        let [a, b] = seen(&eye, place);
        assert!(
            (a - x).abs() < 1e-5 && (b - y).abs() < 1e-5,
            "{a} {b} {x} {y}"
        );
    }
}
