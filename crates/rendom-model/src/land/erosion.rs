//! Deterministic hydraulic (Mei-Decaudin-Hu 2007 shallow-water pipe model) and
//! thermal (Musgrave 1989 / Benes-Forsbach 2001 talus angle) erosion.
//!
//! Pure CPU reference implementation here; `rendom-cli` supplies a matching Vulkan/Slang
//! GPU compute accelerator through [`ErosionHooks`].

use rendom_core::Error;

/// Parameters for one erosion pass on a heightfield grid.
#[derive(Debug, Clone, Copy)]
pub struct ErosionParams {
    pub iterations: u32,
    pub rain: f32,
    pub evaporation: f32,
    pub capacity: f32,
    pub dissolve: f32,
    pub deposit: f32,
    pub talus_degrees: f32,
    pub thermal_iterations: u32,
    pub thermal_rate: f32,
    pub gpu: bool,
}

/// Optional GPU compute hooks supplied by a caller that has a Vulkan device (such as `rendom-cli`).
pub trait LandGpuHooks {
    /// Run hydraulic + thermal erosion on the GPU; returns `Ok(true)` if executed on GPU,
    /// `Ok(false)` to fall back to the CPU reference implementation.
    fn run_erosion(
        &mut self,
        width: usize,
        height: usize,
        cell_x: f32,
        cell_y: f32,
        params: &ErosionParams,
        terrain: &mut [f32],
        wetness: &mut [f32],
        sediment: &mut [f32],
    ) -> Result<bool, Error>;

    /// Evaluate a user Slang height function `float FUNCTION(float2 place, float height)`
    /// over a regular grid of `(x, y)` coordinates and current heights.
    fn eval_slang_height(
        &mut self,
        file: &std::path::Path,
        function: &str,
        bounds: [f32; 4],
        width: usize,
        height: usize,
        current: &[f32],
    ) -> Result<Vec<f32>, Error>;
}

/// CPU-only no-op hooks (runs CPU reference erosion; refuses `slang` layers without GPU).
pub struct CpuOnlyHooks;

impl LandGpuHooks for CpuOnlyHooks {
    fn run_erosion(
        &mut self,
        _width: usize,
        _height: usize,
        _cell_x: f32,
        _cell_y: f32,
        _params: &ErosionParams,
        _terrain: &mut [f32],
        _wetness: &mut [f32],
        _sediment: &mut [f32],
    ) -> Result<bool, Error> {
        Ok(false)
    }

    fn eval_slang_height(
        &mut self,
        file: &std::path::Path,
        _function: &str,
        _bounds: [f32; 4],
        _width: usize,
        _height: usize,
        _current: &[f32],
    ) -> Result<Vec<f32>, Error> {
        Err(Error::new(
            rendom_core::Failure::Refused,
            "model.function",
            format!(
                "slang height layer \"{}\" requires GPU evaluation",
                file.display()
            ),
            "run `rendom model land` without `--no-gpu`",
        ))
    }
}

/// Runs Mei-Decaudin-Hu (2007) shallow-water hydraulic erosion + thermal talus relaxation on CPU.
///
/// Fully deterministic (no non-deterministic atomics or thread-order dependence): every step
/// reads from the previous state and writes to ping-pong buffers.
pub fn erode_cpu(
    width: usize,
    height: usize,
    cell_x: f32,
    cell_y: f32,
    params: &ErosionParams,
    terrain: &mut [f32],
    wetness: &mut [f32],
    sediment_acc: &mut [f32],
) {
    let n = width * height;
    if n == 0 || width < 3 || height < 3 {
        return;
    }

    // 1. Shallow-water pipe hydraulic erosion (Mei, Decaudin & Hu 2007).
    if params.iterations > 0 && params.rain > 0.0 {
        let dt: f32 = 0.025;
        let gravity: f32 = 9.81;
        let pipe_area: f32 = 1.0;
        let lx = cell_x.max(0.25);
        let ly = cell_y.max(0.25);
        let cell_area = lx * ly;
        let pipe_len = 0.5 * (lx + ly);

        let mut water = vec![0.0f32; n];
        let mut water_next = vec![0.0f32; n];
        let mut sed = vec![0.0f32; n];
        let mut sed_next = vec![0.0f32; n];
        // Outflow flux per cell: [left, right, top (-y), bottom (+y)].
        let mut flux = vec![[0.0f32; 4]; n];
        let mut vel = vec![[0.0f32; 2]; n];

        let rain_step = params.rain * dt * 20.0;
        let evap_keep = (1.0 - params.evaporation.clamp(0.0, 0.9) * dt * 4.0).clamp(0.1, 1.0);
        let sin_min = 0.03f32;
        let k_c = params.capacity.max(0.0);
        let k_s = params.dissolve.clamp(0.0, 1.0);
        let k_d = params.deposit.clamp(0.0, 1.0);

        for _ in 0..params.iterations {
            // (a) Add rainfall.
            for w in &mut water {
                *w += rain_step;
            }

            // (b) Update outflow fluxes from hydrostatic height differences.
            let flux_scale = dt * pipe_area * gravity / pipe_len;
            for y in 0..height {
                for x in 0..width {
                    let i = y * width + x;
                    let h = terrain[i] + water[i];
                    let mut f = flux[i];
                    f[0] = if x > 0 {
                        (f[0] + flux_scale * (h - (terrain[i - 1] + water[i - 1]))).max(0.0)
                    } else {
                        0.0
                    };
                    f[1] = if x + 1 < width {
                        (f[1] + flux_scale * (h - (terrain[i + 1] + water[i + 1]))).max(0.0)
                    } else {
                        0.0
                    };
                    f[2] = if y > 0 {
                        (f[2] + flux_scale * (h - (terrain[i - width] + water[i - width]))).max(0.0)
                    } else {
                        0.0
                    };
                    f[3] = if y + 1 < height {
                        (f[3] + flux_scale * (h - (terrain[i + width] + water[i + width]))).max(0.0)
                    } else {
                        0.0
                    };
                    let sum = f[0] + f[1] + f[2] + f[3];
                    if sum > 1e-8 {
                        let k = (water[i] * cell_area / (sum * dt)).min(1.0);
                        f[0] *= k;
                        f[1] *= k;
                        f[2] *= k;
                        f[3] *= k;
                    }
                    flux[i] = f;
                }
            }

            // (c) Update water depth & velocity field.
            for y in 0..height {
                for x in 0..width {
                    let i = y * width + x;
                    let f = flux[i];
                    let in_l = if x > 0 { flux[i - 1][1] } else { 0.0 };
                    let in_r = if x + 1 < width { flux[i + 1][0] } else { 0.0 };
                    let in_t = if y > 0 { flux[i - width][3] } else { 0.0 };
                    let in_b = if y + 1 < height { flux[i + width][2] } else { 0.0 };
                    let dv = dt * ((in_l + in_r + in_t + in_b) - (f[0] + f[1] + f[2] + f[3]));
                    let d1 = water[i];
                    let d2 = (d1 + dv / cell_area).max(0.0);
                    water_next[i] = d2;

                    let d_avg = 0.5 * (d1 + d2);
                    if d_avg > 1e-5 {
                        let wx = 0.5 * (in_l - f[0] + f[1] - in_r);
                        let wy = 0.5 * (in_t - f[2] + f[3] - in_b);
                        vel[i] = [
                            (wx / (ly * d_avg)).clamp(-40.0, 40.0),
                            (wy / (lx * d_avg)).clamp(-40.0, 40.0),
                        ];
                    } else {
                        vel[i] = [0.0, 0.0];
                    }
                }
            }
            water.copy_from_slice(&water_next);

            // (d) Erosion and deposition based on local slope and flow speed.
            for y in 0..height {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(height - 1);
                for x in 0..width {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(width - 1);
                    let i = y * width + x;
                    let gx = (terrain[y * width + xp] - terrain[y * width + xm])
                        / (((xp - xm).max(1) as f32) * lx);
                    let gy = (terrain[yp * width + x] - terrain[ym * width + x])
                        / (((yp - ym).max(1) as f32) * ly);
                    let grad = (gx * gx + gy * gy).sqrt();
                    let sin_alpha = (grad / (1.0 + grad * grad).sqrt()).max(sin_min);
                    let speed = (vel[i][0] * vel[i][0] + vel[i][1] * vel[i][1]).sqrt();
                    let cap = k_c * sin_alpha * speed;
                    let cur_sed = sed[i];
                    if cap > cur_sed {
                        let delta = (k_s * (cap - cur_sed)).min(0.25 * lx);
                        terrain[i] -= delta;
                        sed[i] = cur_sed + delta;
                        sediment_acc[i] -= delta;
                    } else {
                        let delta = (k_d * (cur_sed - cap)).min(cur_sed);
                        terrain[i] += delta;
                        sed[i] = cur_sed - delta;
                        sediment_acc[i] += delta;
                    }
                    // Track cumulative water discharge for wetness / riverbed mask.
                    wetness[i] += water[i] * (0.25 + speed.min(6.0));
                }
            }

            // (e) Semi-Lagrangian sediment advection & evaporation.
            for y in 0..height {
                for x in 0..width {
                    let i = y * width + x;
                    let sx = (x as f32 - vel[i][0] * dt / lx).clamp(0.0, (width - 1) as f32);
                    let sy = (y as f32 - vel[i][1] * dt / ly).clamp(0.0, (height - 1) as f32);
                    let x0 = sx.floor() as usize;
                    let y0 = sy.floor() as usize;
                    let x1 = (x0 + 1).min(width - 1);
                    let y1 = (y0 + 1).min(height - 1);
                    let fx = sx - x0 as f32;
                    let fy = sy - y0 as f32;
                    let s00 = sed[y0 * width + x0];
                    let s10 = sed[y0 * width + x1];
                    let s01 = sed[y1 * width + x0];
                    let s11 = sed[y1 * width + x1];
                    let top = s00 + (s10 - s00) * fx;
                    let bot = s01 + (s11 - s01) * fx;
                    sed_next[i] = top + (bot - top) * fy;
                    water[i] *= evap_keep;
                }
            }
            sed.copy_from_slice(&sed_next);
        }
    }

    // 2. Thermal erosion / talus slope relaxation (Musgrave 1989 / Benes-Forsbach 2001).
    if params.thermal_iterations > 0 && params.thermal_rate > 0.0 {
        let tan_talus = params.talus_degrees.clamp(5.0, 82.0).to_radians().tan();
        let rate = params.thermal_rate.clamp(0.01, 0.5);
        let dx = cell_x.max(0.25);
        let dy = cell_y.max(0.25);
        let ddiag = (dx * dx + dy * dy).sqrt();
        let offsets: [(isize, isize, f32); 8] = [
            (-1, 0, dx),
            (1, 0, dx),
            (0, -1, dy),
            (0, 1, dy),
            (-1, -1, ddiag),
            (1, -1, ddiag),
            (-1, 1, ddiag),
            (1, 1, ddiag),
        ];
        let mut delta = vec![0.0f32; n];
        for _ in 0..params.thermal_iterations {
            delta.fill(0.0);
            for y in 1..height - 1 {
                for x in 1..width - 1 {
                    let i = y * width + x;
                    let h = terrain[i];
                    let mut excess = [0.0f32; 8];
                    let mut sum_excess = 0.0f32;
                    let mut max_excess = 0.0f32;
                    for (k, &(ox, oy, dist)) in offsets.iter().enumerate() {
                        let ni = ((y as isize + oy) as usize) * width + (x as isize + ox) as usize;
                        let diff = h - terrain[ni];
                        let thresh = tan_talus * dist;
                        if diff > thresh {
                            let ex = diff - thresh;
                            excess[k] = ex;
                            sum_excess += ex;
                            max_excess = max_excess.max(ex);
                        }
                    }
                    if sum_excess > 1e-6 {
                        let move_total = 0.5 * rate * max_excess;
                        delta[i] -= move_total;
                        for (k, &(ox, oy, _)) in offsets.iter().enumerate() {
                            if excess[k] > 0.0 {
                                let ni = ((y as isize + oy) as usize) * width
                                    + (x as isize + ox) as usize;
                                let share = move_total * (excess[k] / sum_excess);
                                delta[ni] += share;
                                sediment_acc[ni] += share;
                            }
                        }
                    }
                }
            }
            for i in 0..n {
                terrain[i] += delta[i];
            }
        }
    }
}
