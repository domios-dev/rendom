//! The slot for points, drawn as splats against the depth of the same sample. `rendom-dust`
//! fills it; until then a film with points is refused, so that none are missing unseen.

use crate::error::refused;
use rendom_core::Error;
use rendom_scene::{Build, Scene};

/// Everything in the scene that cannot be drawn yet.
pub fn check(scene: &Scene) -> Vec<Error> {
    let points = |build: &Build| matches!(build, Build::Points { .. });
    let objects = scene.objects.iter().filter(|object| points(&object.build));
    objects
        .map(|object| {
            refused(
                "render.no_points",
                format!(
                    "\"{}\" is made of points; they cannot be drawn yet",
                    object.name
                ),
                "remove the object until rendom-dust is there",
            )
        })
        .collect()
}
