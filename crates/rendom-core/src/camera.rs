//! The camera of one moment.

use crate::math::{Vec3, add, cross, dot, normalize, scale, sub};
use serde::{Deserialize, Serialize};

/// A camera without roll. X is right in the picture, and looking level it looks towards +Y.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    /// Where it stands, in metres.
    pub pos: Vec3,
    /// The place in the middle of the picture. Never straight above or below `pos`.
    pub target: Vec3,
    /// Vertical field of view in degrees.
    pub vfov: f32,
    /// Distance along the view axis that is sharp, in metres.
    #[serde(default = "one")]
    pub focus: f32,
    /// Diameter of the lens opening in metres; 0 means everything is sharp.
    #[serde(default)]
    pub aperture: f32,
}

fn one() -> f32 {
    1.0
}

impl Camera {
    /// Right, forward and up in the world, each of length 1.
    pub fn axes(&self) -> [Vec3; 3] {
        let forward = normalize(sub(self.target, self.pos));
        let right = normalize(cross(forward, [0.0, 0.0, 1.0]));
        [right, forward, cross(right, forward)]
    }

    /// Half the height of the picture one metre in front of the camera.
    fn half_height(&self) -> f32 {
        (self.vfov.to_radians() * 0.5).tan()
    }

    /// The direction through a place in the picture: x from 0 (left) to 1, y from 0 (top) to 1.
    /// `aspect` is width divided by height.
    pub fn direction(&self, screen: [f32; 2], aspect: f32) -> Vec3 {
        let [right, forward, up] = self.axes();
        let half = self.half_height();
        let x = (2.0 * screen[0] - 1.0) * half * aspect;
        let y = (1.0 - 2.0 * screen[1]) * half;
        normalize(add(forward, add(scale(right, x), scale(up, y))))
    }

    /// Where a place in the world is in the picture, x and y as in [`Camera::direction`], and
    /// its depth along the view axis in metres. `None` for a place beside or behind the camera.
    pub fn screen(&self, place: Vec3, aspect: f32) -> Option<([f32; 2], f32)> {
        let [right, forward, up] = self.axes();
        let way = sub(place, self.pos);
        let depth = dot(way, forward);
        let half = self.half_height() * depth;
        (depth > 0.0).then(|| {
            let x = 0.5 + 0.5 * dot(way, right) / (half * aspect);
            ([x, 0.5 - 0.5 * dot(way, up) / half], depth)
        })
    }

    /// The height of one pixel in metres after a way of `distance` metres, reflections included.
    pub fn pixel_size(&self, distance: f32, picture_height: u32) -> f32 {
        2.0 * self.half_height() * distance / picture_height as f32
    }
}
