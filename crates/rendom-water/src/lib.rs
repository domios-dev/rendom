//! World-fixed pool geometry. A query interpolates the same three vertices that a renderer draws.

use rendom_core::math::{Vec3, cross, normalize, sub};
use rendom_core::{Digest, Error, Failure, Name, Tick};
use rendom_scene::{Build, Film, Object, Snapshot, WorldBox};
use rendom_solid::{Solid, What};
use std::f64::consts::TAU;

const MAX_CELLS: u32 = 512;
const DEFAULT_CELL: f32 = 0.1;
const WAVE_COUNT: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surface {
    pub height: f32,
    /// Upward normal of the triangle under the query.
    pub up: Vec3,
    /// Vertical water column in metres.
    pub depth: f32,
}

/// One harmonic ready for evaluation in the local XY axes of the grid.
#[derive(Clone, Copy, Debug)]
pub struct Wave {
    pub across: [f32; 2],
    pub amplitude: f32,
    pub phase: f32,
}

#[derive(Clone, Copy)]
struct Harmonic {
    across: [f32; 2],
    amplitude: f32,
    speed: f64,
    offset: f64,
}

#[derive(Clone, Copy)]
pub struct Grid {
    pub centre: Vec3,
    pub size: [f32; 2],
    /// Cosine and sine of the footprint rotation.
    pub turn: [f32; 2],
    pub cells: [u32; 2],
    /// The last cell on each axis may be shorter.
    pub cell: f32,
}

impl Grid {
    fn new(object: &Object, cell: Option<f32>) -> Result<Self, Error> {
        let [width, length, _] = object.size;
        let size = [width, length];
        let cell = cell.unwrap_or(DEFAULT_CELL);
        if !size
            .into_iter()
            .chain([cell])
            .all(|n| n.is_finite() && n > 0.0)
        {
            return Err(refuse(
                "water.cell",
                object,
                "has an invalid grid size",
                "use positive, finite dimensions and cell size",
            ));
        }
        let cells = size.map(|size| {
            let count = (f64::from(size) / f64::from(cell)).ceil() as u32;
            if count > 1 && (count - 1) as f32 * cell >= size {
                count - 1
            } else {
                count
            }
        });
        if cells.into_iter().any(|count| count > MAX_CELLS) {
            let minimum = width.max(length) / MAX_CELLS as f32;
            return Err(refuse(
                "water.too_fine",
                object,
                "needs more than 512 cells on an axis",
                format!("set build.cell to at least {minimum} metres"),
            ));
        }
        let (sine, cosine) = object.yaw.to_radians().sin_cos();
        Ok(Self {
            centre: object.at,
            size,
            turn: [cosine, sine],
            cells,
            cell,
        })
    }

    /// XY in metres from the first corner, before rotation.
    pub fn local_corner(&self, x: u32, y: u32) -> [f32; 2] {
        let [width, length] = self.size;
        [
            (x as f32 * self.cell).min(width),
            (y as f32 * self.cell).min(length),
        ]
    }

    pub fn world_xy(&self, local: [f32; 2]) -> [f32; 2] {
        let [x, y] = std::array::from_fn(|axis| local[axis] - 0.5 * self.size[axis]);
        let [cosine, sine] = self.turn;
        [
            self.centre[0] + (x * cosine - y * sine),
            self.centre[1] + (x * sine + y * cosine),
        ]
    }

    /// Row-major corners. Each cell has the same diagonal, from near-right to far-left.
    pub fn triangles(&self) -> impl Iterator<Item = [u32; 3]> + '_ {
        let [width, length] = self.cells;
        (0..length).flat_map(move |y| {
            (0..width).flat_map(move |x| {
                let [a, b, c, d] = cell_corners(width, x, y);
                [[a, b, c], [d, c, b]]
            })
        })
    }

    fn overlaps(&self, other: &Self) -> bool {
        let axes = |[x, y]: [f32; 2]| [[x, y], [-y, x]];
        let a = axes(self.turn);
        let b = axes(other.turn);
        let delta = [
            other.centre[0] - self.centre[0],
            other.centre[1] - self.centre[1],
        ];
        a.into_iter().chain(b).all(|axis| {
            let projected = |axes: [[f32; 2]; 2], size: [f32; 2]| {
                0.5 * (size[0] * dot_xy(axes[0], axis).abs()
                    + size[1] * dot_xy(axes[1], axis).abs())
            };
            dot_xy(delta, axis).abs() < projected(a, self.size) + projected(b, other.size)
        })
    }
}

pub struct Water {
    grid: Grid,
    waves: [Harmonic; WAVE_COUNT],
    bed: Vec<f32>,
    bed_digest: Digest,
}

impl Water {
    pub fn prepare(snapshot: &Snapshot, pool: &Name, solid: &Solid) -> Result<Self, Error> {
        let film = snapshot.film();
        let Some(object) = film.scene.object(pool.as_str()) else {
            return Err(Error::new(
                Failure::Refused,
                "water.unknown",
                format!("no pool named {pool}"),
                "name a water object",
            ));
        };
        let Build::Water {
            waves,
            length,
            wind,
            cell,
            ref bed,
        } = object.build
        else {
            return Err(refuse(
                "water.unknown",
                object,
                "is not a pool",
                "name an object with build.kind water",
            ));
        };
        if film.scene.film.rules != Some(2) {
            return Err(refuse(
                "water.rules",
                object,
                "requires drawing rules 2",
                "set film.rules to 2",
            ));
        }
        if object.pitch != 0.0 || object.roll != 0.0 || externally_moved(film, object) {
            return Err(refuse(
                "water.pool_moves",
                object,
                "needs a fixed, level footprint",
                "remove tilt, object keys and acts from the pool",
            ));
        }
        let grid = Grid::new(object, cell)?;
        for other in &film.scene.objects {
            if let Build::Water { cell, .. } = other.build
                && other.name != object.name
                && !other.hidden
                && grid.overlaps(&Grid::new(other, cell)?)
            {
                return Err(refuse(
                    "water.overlap",
                    object,
                    format!("overlaps pool {}", other.name),
                    "separate their footprints",
                ));
            }
        }
        let wave_set = harmonics(object, waves, length, wind)?;
        let bed = sample_bed(film, solid, object, &grid, bed.as_ref())?;
        let bytes: Vec<_> = bed.iter().flat_map(|z| z.to_le_bytes()).collect();
        Ok(Self {
            grid,
            waves: wave_set,
            bed,
            bed_digest: Digest::of(&bytes),
        })
    }

    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// Heights of the named bed at grid corners, in the same row-major order as the grid.
    pub fn bed(&self) -> &[f32] {
        &self.bed
    }

    pub fn bed_digest(&self) -> Digest {
        self.bed_digest
    }

    /// Reduce the temporal phase on the CPU before converting it to the card's precision.
    pub fn waves_at(&self, tick: Tick) -> [Wave; WAVE_COUNT] {
        self.waves.map(|wave| Wave {
            across: wave.across,
            amplitude: wave.amplitude,
            phase: (wave.offset - wave.speed * tick.seconds()).rem_euclid(TAU) as f32,
        })
    }

    pub fn at(&self, place: [f32; 2], tick: Tick) -> Option<Surface> {
        let grid = self.grid;
        let [cosine, sine] = grid.turn;
        let [x, y] = std::array::from_fn(|axis| place[axis] - grid.centre[axis]);
        let [width, length] = grid.size;
        let local = [
            x * cosine + y * sine + width * 0.5,
            -x * sine + y * cosine + length * 0.5,
        ];
        if !local
            .into_iter()
            .zip(grid.size)
            .all(|(p, size)| (0.0..=size).contains(&p))
        {
            return None;
        }
        let across = grid.cells[0];
        let [x, y] = std::array::from_fn(|axis| {
            ((local[axis] / grid.cell) as u32).min(grid.cells[axis] - 1)
        });
        let near = grid.local_corner(x, y);
        let far = grid.local_corner(x + 1, y + 1);
        let [u, v] =
            std::array::from_fn(|axis| (local[axis] - near[axis]) / (far[axis] - near[axis]));
        let [a, b, c, d] = cell_corners(across, x, y);
        let (corners, weights) = if u + v <= 1.0 {
            ([a, b, c], [1.0 - u - v, u, v])
        } else {
            ([d, c, b], [u + v - 1.0, 1.0 - u, 1.0 - v])
        };
        let waves = self.waves_at(tick);
        let points = corners.map(|corner| self.vertex(corner, &waves));
        let interpolate = |values: [f32; 3]| {
            values
                .into_iter()
                .zip(weights)
                .map(|(value, weight)| value * weight)
                .sum::<f32>()
        };
        let height = interpolate(points.map(|point| point[2]));
        let depth = height - interpolate(corners.map(|corner| self.bed[corner as usize]));
        let up = normalize(cross(sub(points[1], points[0]), sub(points[2], points[0])));
        (depth > 0.0).then_some(Surface { height, up, depth })
    }

    pub fn vertex(&self, corner: u32, waves: &[Wave]) -> Vec3 {
        let stride = self.grid.cells[0] + 1;
        let local = self.grid.local_corner(corner % stride, corner / stride);
        let [x, y] = self.grid.world_xy(local);
        let offset = waves
            .iter()
            .map(|wave| wave.amplitude * (dot_xy(wave.across, local) + wave.phase).sin())
            .sum::<f32>();
        [x, y, self.grid.centre[2] + offset]
    }
}

fn cell_corners(width: u32, x: u32, y: u32) -> [u32; 4] {
    let stride = width + 1;
    let a = y * stride + x;
    [a, a + 1, a + stride, a + stride + 1]
}

fn dot_xy(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

fn harmonics(
    object: &Object,
    height: f32,
    length: f32,
    wind: f32,
) -> Result<[Harmonic; WAVE_COUNT], Error> {
    if !height.is_finite()
        || height < 0.0
        || !length.is_finite()
        || length <= 0.0
        || !wind.is_finite()
        || TAU / (f64::from(length) * 0.25) > f64::from(f32::MAX)
    {
        return Err(refuse(
            "water.waves",
            object,
            "has invalid waves",
            "use a finite nonnegative height, positive wavelength and finite wind direction",
        ));
    }
    let norm = (0..WAVE_COUNT)
        .map(|i| 0.75_f32.powi(i as i32))
        .sum::<f32>();
    let direction = (f64::from(wind) - f64::from(object.yaw)).to_radians();
    Ok(std::array::from_fn(|i| {
        let part = i as f64 / (WAVE_COUNT - 1) as f64;
        let k = TAU / (f64::from(length) * (-2.0 * part).exp2());
        let (sin, cos) = (direction + (i as f64 * 2.4).sin() * part * 0.6).sin_cos();
        Harmonic {
            across: [(k * cos) as f32, (k * sin) as f32],
            amplitude: (0.75_f32.powi(i as i32) / norm) * height,
            speed: (9.81 * k).sqrt(),
            offset: i as f64 * 2.4,
        }
    }))
}

fn externally_moved(film: Film<'_>, object: &Object) -> bool {
    !object.keys.is_empty()
        || film.scene.acts.iter().any(|act| act.who == object.name)
        || film
            .rows
            .is_some_and(|rows| rows.shots.values().any(|shot| shot.has_body(&object.name)))
}

fn sample_bed(
    film: Film<'_>,
    solid: &Solid,
    pool: &Object,
    grid: &Grid,
    name: Option<&Name>,
) -> Result<Vec<f32>, Error> {
    let [width, length] = grid.cells;
    let fallback = pool.at[2] - 0.5 * pool.size[2];
    let Some(name) = name else {
        return Ok(vec![fallback; ((width + 1) * (length + 1)) as usize]);
    };
    let object = film.scene.object(name.as_str()).ok_or_else(|| {
        refuse(
            "water.bed",
            pool,
            format!("names an unknown bed {name}"),
            "name a rigid solid or mesh",
        )
    })?;
    let moving = match &object.build {
        Build::Solid { extra, operators } => {
            !extra.columns.is_empty() || !operators.nodes.is_empty()
        }
        Build::Mesh {
            extra,
            operators,
            ticks,
            hang,
            ..
        } => {
            !extra.columns.is_empty()
                || !operators.nodes.is_empty()
                || !ticks.is_empty()
                || hang.is_some()
        }
        _ => {
            return Err(refuse(
                "water.bed",
                pool,
                format!("cannot use {name} as its bed"),
                "name a rigid solid or mesh",
            ));
        }
    };
    let moving_error = || {
        refuse(
            "water.bed_moves",
            pool,
            format!("has a bed {name} that is not static"),
            "name a stationary rigid bed",
        )
    };
    if moving || externally_moved(film, object) {
        return Err(moving_error());
    }
    if solid.left_out().contains(name) {
        return Err(moving_error());
    }
    let first = film
        .scene
        .shots
        .first()
        .map(|shot| shot.from.resolve(&film.time.strikes))
        .transpose()?
        .unwrap_or(Tick(0));
    let state = film.state_at(first)?;
    let here = solid.at(film, &state)?;
    let bounds = WorldBox {
        middle: object.at,
        size: object.body(),
        turn: object.turn(),
    }
    .corners();
    let above = bounds
        .iter()
        .map(|p| p[2])
        .fold(f32::NEG_INFINITY, f32::max);
    let below = bounds.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
    let mut depths = Vec::with_capacity(((width + 1) * (length + 1)) as usize);
    for y in 0..=length {
        for x in 0..=width {
            let [x, y] = grid.world_xy(grid.local_corner(x, y));
            let hit = here.below([x, y, above], above - below, What::Only(name))?;
            depths.push(hit.map_or(fallback, |hit| hit.place[2]));
        }
    }
    Ok(depths)
}

fn refuse(
    code: &'static str,
    object: &Object,
    message: impl std::fmt::Display,
    next: impl Into<String>,
) -> Error {
    Error::new(
        Failure::Refused,
        code,
        format!("water object {} {message}", object.name),
        next,
    )
}
