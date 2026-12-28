//! The few calculations the contracts need, on plain arrays.
//!
//! Metres, Z up, right-handed: X right, Y away from the camera, Z up. A turn is a unit
//! quaternion `[x, y, z, w]` from a thing's own axes to the world; positive is
//! counterclockwise, seen from the tip of the axis.

/// A place or a direction.
pub type Vec3 = [f32; 3];
/// A turn `[x, y, z, w]`.
pub type Turn = [f32; 4];

/// No turn.
pub const UPRIGHT: Turn = [0.0, 0.0, 0.0, 1.0];

/// Is this a turn, a quaternion of length 1? Four decimals in a text are exact enough. Any other
/// quaternion would shear and scale, or give no number at all.
pub fn is_turn(turn: Turn) -> bool {
    let square: f32 = turn.iter().map(|x| x * x).sum();
    (square - 1.0).abs() <= 1e-3
}

/// `a + b`
#[inline]
pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// `a - b`
#[inline]
pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `a * s`
#[inline]
pub fn scale(a: Vec3, s: f32) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Scalar product.
#[inline]
pub fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Vector product, right-handed: `cross(X, Y) = Z`.
#[inline]
pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The same direction with length 1.
pub fn normalize(a: Vec3) -> Vec3 {
    scale(a, 1.0 / dot(a, a).sqrt())
}

/// The straight way from `a` (0) to `b` (1).
pub fn mix(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    add(a, scale(sub(b, a), t))
}

/// A turn around an axis of length 1.
pub fn turn_around(axis: Vec3, radians: f32) -> Turn {
    let (sin, cos) = (radians * 0.5).sin_cos();
    [axis[0] * sin, axis[1] * sin, axis[2] * sin, cos]
}

/// Turns a vector from a thing's own axes into the world.
#[inline]
pub fn rotate(turn: Turn, v: Vec3) -> Vec3 {
    let axis = [turn[0], turn[1], turn[2]];
    let t = scale(cross(axis, v), 2.0);
    add(add(v, scale(t, turn[3])), cross(axis, t))
}

/// Turns a vector from the world into a thing's own axes.
#[inline]
pub fn rotate_back(turn: Turn, v: Vec3) -> Vec3 {
    rotate([-turn[0], -turn[1], -turn[2], turn[3]], v)
}

/// First `b`, then `a`.
pub fn turn_after(a: Turn, b: Turn) -> Turn {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

/// The turn from `a` (0) to `b` (1) by the shorter way at even speed.
pub fn slerp(a: Turn, b: Turn, t: f32) -> Turn {
    let mut cos = (0..4).map(|i| a[i] * b[i]).sum::<f32>();
    let sign = if cos < 0.0 { -1.0 } else { 1.0 };
    cos *= sign;
    let (wa, wb) = if cos > 0.9995 {
        (1.0 - t, t)
    } else {
        let angle = cos.acos();
        (((1.0 - t) * angle).sin(), (t * angle).sin())
    };
    let q: Turn = std::array::from_fn(|i| a[i] * wa + b[i] * wb * sign);
    let length = q.iter().map(|x| x * x).sum::<f32>().sqrt();
    q.map(|x| x / length)
}
