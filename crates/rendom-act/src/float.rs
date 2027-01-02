//! The yaw fixes the footprint of a hull. Four points on the pool define its heave and lean.

use crate::order::refused;
use rendom_core::math::{Vec3, dot, rotate};
use rendom_core::{Digest, Error, Name, Tick};
use rendom_scene::{Base, Build, Film, turn_from_angles};
use rendom_water::Water;
use std::sync::Arc;

pub(crate) struct Pool {
    name: Name,
    pub(crate) bed: Option<Name>,
    water: Water,
    identity: Digest,
    amplitude: f32,
}

impl Pool {
    pub(crate) fn prepare(film: Film<'_>, name: &Name) -> Result<Self, Error> {
        let water = Water::prepare(film, name)?;
        let object = film.scene.object(name.as_str()).expect("validated pool");
        let Build::Water { waves, ref bed, .. } = object.build else {
            unreachable!()
        };
        let geometry = crate::stored::serial(&(object.at, object.size, object.yaw, &object.build))?;
        let identity = Digest::of_parts([
            ("pool", geometry.as_slice()),
            ("bed", &water.bed_digest().0),
        ]);
        Ok(Self {
            name: name.clone(),
            bed: bed.clone(),
            water,
            identity,
            amplitude: waves,
        })
    }
}

#[derive(serde::Serialize)]
pub(crate) struct Hull {
    entry: Base,
    size: Vec3,
    identity: Digest,
    #[serde(skip)]
    pool: Arc<Pool>,
    #[serde(skip)]
    corners: [[f32; 2]; 4],
    #[serde(skip)]
    yaw: f32,
}

impl std::fmt::Debug for Hull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Hull")
            .field("pool", &self.pool.name)
            .field("entry", &self.entry)
            .field("size", &self.size)
            .finish()
    }
}

impl Hull {
    pub(crate) fn new(entry: Base, size: Vec3, pool: Arc<Pool>) -> Result<Self, Error> {
        if !size
            .into_iter()
            .all(|length| length.is_finite() && length > 0.0)
        {
            return Err(refused(
                "water.hull",
                "the boat needs a box with three positive dimensions",
                "give the boat a visible size",
            ));
        }
        let forward = rotate(entry.turn, [0.0, 1.0, 0.0]);
        let yaw = (-forward[0]).atan2(forward[1]);
        let (sin, cos) = yaw.sin_cos();
        let [width, length, _] = size;
        let corners = [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]].map(|[a, b]| {
            let (x, y) = (a * width, b * length);
            [
                entry.place[0] + (x * cos - y * sin),
                entry.place[1] + (x * sin + y * cos),
            ]
        });
        Ok(Self {
            entry,
            size,
            identity: pool.identity,
            pool,
            corners,
            yaw,
        })
    }

    pub(crate) fn pose(&self, tick: Tick) -> Result<Base, Error> {
        let phases = self.pool.water.waves_at(tick);
        let mut heights = [0.0; 4];
        for (height, corner) in heights.iter_mut().zip(self.corners) {
            let hit = self
                .pool
                .water
                .at_with_waves(corner, &phases)
                .filter(|surface| surface.depth > 0.0)
                .ok_or_else(|| {
                    refused(
                        "water.hull_dry",
                        format!(
                            "a hull corner [{}, {}] is outside wet water in {} at tick {}",
                            corner[0], corner[1], self.pool.name, tick.0
                        ),
                        "place all four corners of the boat over water",
                    )
                })?;
            *height = hit.height;
        }
        let [a, b, c, d] = heights;
        let [width, length, _] = self.size;
        // The least-squares plane across the four corners, in the unpitched hull axes.
        let rise_x = 0.5 * ((b - a) + (d - c)) / width;
        let rise_y = 0.5 * ((c - a) + (d - b)) / length;
        let pitch = rise_y.atan();
        let roll = (-rise_x).atan2(rise_y.hypot(1.0));
        let mut base = self.entry;
        base.place[2] = a + 0.25 * ((b - a) + (c - a) + (d - a));
        base.turn = turn_from_angles(self.yaw.to_degrees(), pitch.to_degrees(), roll.to_degrees());
        Ok(base)
    }

    /// Bounds any pose of the hull, so route planning can discard only disjoint obstacles.
    pub(crate) fn bounds(&self) -> [Vec3; 2] {
        let radius = 0.5 * dot(self.size, self.size).sqrt();
        let centre = [
            self.entry.place[0],
            self.entry.place[1],
            self.pool.water.grid().centre[2],
        ];
        let border = [radius, radius, radius + self.pool.amplitude];
        [
            rendom_core::math::sub(centre, border),
            rendom_core::math::add(centre, border),
        ]
    }
}
