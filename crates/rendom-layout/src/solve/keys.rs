//! Camera key evaluation across shots, matching `rendom_scene::state_at` (including `shift` and
//! all `Ease` modes).

use rendom_core::{Camera, Error, Failure, Strikes, Tick};
use rendom_scene::{Ease, Shot};

/// Evaluates the interpolated camera across `shots` at `tick`, including `shift: [f32; 2]` and
/// all `Ease` modes (`Line`, `Hold`, `Smooth`, `In`, `Out`, `Spline`).
pub(crate) fn camera_at_tick(
    shots: &[Shot],
    strikes: &Strikes,
    tick: Tick,
) -> Result<Camera, Error> {
    let shot = shots
        .iter()
        .find(|s| {
            let Ok(from) = s.from.resolve(strikes) else {
                return false;
            };
            let Ok(to) = s.to.resolve(strikes) else {
                return false;
            };
            (from..to).contains(&tick)
        })
        .ok_or_else(|| {
            Error::new(
                Failure::NotFound,
                "clock.outside",
                format!("no shot at tick {} ({:.3} s)", tick.0, tick.seconds()),
                "rendom scene show",
            )
        })?;

    let keys: Vec<(Tick, Ease, [f64; 11])> = shot
        .camera
        .iter()
        .map(|k| Ok((k.at.resolve(strikes)?, k.ease, camera_to_array(&k.camera))))
        .collect::<Result<_, Error>>()?;

    eval_keys(&keys, tick, &shot.name).map(array_to_camera)
}

fn camera_to_array(c: &Camera) -> [f64; 11] {
    [
        f64::from(c.pos[0]),
        f64::from(c.pos[1]),
        f64::from(c.pos[2]),
        f64::from(c.target[0]),
        f64::from(c.target[1]),
        f64::from(c.target[2]),
        f64::from(c.vfov),
        f64::from(c.focus),
        f64::from(c.aperture),
        f64::from(c.shift[0]),
        f64::from(c.shift[1]),
    ]
}

fn array_to_camera(a: [f64; 11]) -> Camera {
    Camera {
        pos: [a[0] as f32, a[1] as f32, a[2] as f32],
        target: [a[3] as f32, a[4] as f32, a[5] as f32],
        vfov: a[6] as f32,
        focus: a[7] as f32,
        aperture: a[8] as f32,
        shift: [a[9] as f32, a[10] as f32],
    }
}

fn eval_keys(
    keys: &[(Tick, Ease, [f64; 11])],
    tick: Tick,
    shot_name: &rendom_core::Name,
) -> Result<[f64; 11], Error> {
    if keys.is_empty() {
        return Err(Error::new(
            Failure::Refused,
            "scene.no_keys",
            format!("shot \"{shot_name}\" has no camera keys"),
            "give it at least one camera key",
        ));
    }
    if keys.len() == 1 || tick < keys[0].0 {
        return Ok(keys[0].2);
    }
    let mut i = 0usize;
    while i + 1 < keys.len() && keys[i + 1].0 <= tick {
        i += 1;
    }
    if i + 1 == keys.len() || keys[i].0 == tick {
        return Ok(keys[i].2);
    }

    let (t0, ease, v0) = keys[i];
    let (t1, _, v1) = keys[i + 1];
    let u = (tick - t0).0 as f64 / (t1 - t0).0 as f64;
    let lerp = |s: f64| -> [f64; 11] { std::array::from_fn(|c| v0[c] + (v1[c] - v0[c]) * s) };

    Ok(match ease {
        Ease::Hold => v0,
        Ease::Line => lerp(u),
        Ease::Smooth => lerp(u * u * (3.0 - 2.0 * u)),
        Ease::In => lerp(u * u),
        Ease::Out => {
            let r = 1.0 - u;
            lerp(1.0 - r * r)
        }
        Ease::Spline => eval_pchip_segment(keys, i, u),
    })
}

fn eval_pchip_segment(keys: &[(Tick, Ease, [f64; 11])], i: usize, u: f64) -> [f64; 11] {
    let mut start = i;
    while start > 0 && keys[start - 1].1 == Ease::Spline && keys[start - 1].0 < keys[start].0 {
        start -= 1;
    }
    let mut end = i + 1;
    while end + 1 < keys.len() && keys[end].1 == Ease::Spline && keys[end].0 < keys[end + 1].0 {
        end += 1;
    }

    let run_len = end - start + 1;
    let h_i = (keys[i + 1].0 - keys[i].0).seconds();
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;

    let seg_h = |k: usize| (keys[k + 1].0 - keys[k].0).seconds();
    let seg_d = |k: usize, c: usize| (keys[k + 1].2[c] - keys[k].2[c]) / seg_h(k);

    let slope = |k: usize, c: usize| -> f64 {
        if run_len == 2 {
            return seg_d(start, c);
        }
        if k == start {
            let h0 = seg_h(start);
            let h1 = seg_h(start + 1);
            let d0 = seg_d(start, c);
            let d1 = seg_d(start + 1, c);
            clamp_endpoint_slope(((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1), d0)
        } else if k == end {
            let h0 = seg_h(end - 1);
            let h1 = seg_h(end - 2);
            let d0 = seg_d(end - 1, c);
            let d1 = seg_d(end - 2, c);
            clamp_endpoint_slope(((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1), d0)
        } else {
            let h_prev = seg_h(k - 1);
            let h_next = seg_h(k);
            let d_prev = seg_d(k - 1, c);
            let d_next = seg_d(k, c);
            if d_prev * d_next <= 0.0 {
                0.0
            } else {
                let w1 = 2.0 * h_next + h_prev;
                let w2 = h_next + 2.0 * h_prev;
                (w1 + w2) / (w1 / d_prev + w2 / d_next)
            }
        }
    };

    std::array::from_fn(|c| {
        let y0 = keys[i].2[c];
        let y1 = keys[i + 1].2[c];
        let m0 = slope(i, c);
        let m1 = slope(i + 1, c);
        let y = h00 * y0 + h10 * h_i * m0 + h01 * y1 + h11 * h_i * m1;
        y.clamp(y0.min(y1), y0.max(y1))
    })
}

fn clamp_endpoint_slope(m: f64, d: f64) -> f64 {
    if m * d <= 0.0 {
        0.0
    } else if m.abs() > 3.0 * d.abs() {
        3.0 * d
    } else {
        m
    }
}
