//! The shapes on the processor: the same functions as in slang/rendom/kit, for tests and for whoever has no card.

use rendom_core::math::Vec3;
use rendom_core::random::{of_element, unit};

type V2 = [f32; 2];

fn long(v: V2) -> f32 {
    v[0].hypot(v[1])
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn soft_max(a: f32, b: f32, soft: f32) -> f32 {
    if soft <= 0.0 {
        return a.max(b);
    }
    let h = (0.5 + 0.5 * (a - b) / soft).clamp(0.0, 1.0);
    mix(b, a, h) + soft * h * (1.0 - h)
}

fn box_at(place: Vec3, half: Vec3) -> f32 {
    let d: Vec3 = std::array::from_fn(|i| place[i].abs() - half[i]);
    let out = d.map(|x| x.max(0.0));
    let inside = d[0].max(d[1]).max(d[2]).min(0.0);
    (out[0] * out[0] + out[1] * out[1] + out[2] * out[2]).sqrt() + inside
}

fn slab_at(z: f32, low: f32, high: f32) -> f32 {
    (low - z).max(z - high)
}

fn cone_at(r: f32, z: f32, low: V2, high: V2) -> f32 {
    let slope = (high[1] - low[1]) / (high[0] - low[0]);
    (r - low[1] - slope * (z - low[0])) / (1.0 + slope * slope).sqrt()
}

fn sector_of(x: f32, y: f32, count: f32) -> V2 {
    let wide = std::f32::consts::TAU / count;
    let mut angle = x.atan2(y);
    angle -= wide * (angle / wide).round();
    let r = x.hypot(y);
    [r * angle.sin().abs(), r * angle.cos()]
}

fn arch_at(x: f32, z: f32, half_width: f32, rise: f32) -> f32 {
    let back = ((rise * rise - half_width * half_width) / (2.0 * half_width)).max(0.0);
    long([x + back, z.max(0.0)]) - half_width - back
}

fn chance(seed: u32, which: u32) -> f32 {
    unit(of_element(seed, which))
}

pub(crate) fn round_tower(p: Vec3, size: Vec3, _: u32, v: &[f32]) -> f32 {
    let [taper, crown, crenels] = [v[0], v[1], v[2]];
    let (half, wide, r) = (0.5 * size[2], 0.5 * size[0].min(size[1]), p[0].hypot(p[1]));
    let foot = wide / 1f32.max((1.0 - taper) * (1.0 + crown));
    let neck = foot * (1.0 - taper);
    let (out_r, in_r) = (neck * (1.0 + crown), 0.78 * neck);
    let merlon = match crenels >= 1.0 {
        true => (0.45 * neck).min(0.3 * size[2]),
        false => 0.0,
    };
    let high = (0.7 * neck).min(0.3 * size[2]);
    let top = half - merlon;
    let mut body = cone_at(r, p[2], [-half, foot], [half, neck]).max(slab_at(p[2], -half, top));
    let ring = cone_at(r, p[2], [top - high, neck], [top - 0.6 * high, out_r]).max(r - out_r);
    body = body.min(ring.max(slab_at(p[2], top - high, top)));
    if merlon <= 0.0 {
        return body;
    }
    let count = crenels.floor();
    let q = sector_of(p[0], p[1], count);
    let gap = (q[0] - 0.42 * std::f32::consts::PI * in_r / count).max(-q[1]);
    let wall = (r - out_r).max(in_r - r);
    let wall = wall.max(slab_at(p[2], top - 0.01 * neck, half));
    body.min(wall.max(-gap))
}

fn rock_part(p: Vec3, half: Vec3, sharp: f32, faces: u32, soft: f32, seed: u32) -> f32 {
    let sides = (p[0].abs() - half[0]).max(p[1].abs() - half[1]);
    let mut d = (p[2].abs() - half[2]).max(sides);
    let turn = std::f32::consts::TAU * chance(seed, 0);
    for i in 0..faces {
        let at = i as f32;
        let around = turn + 2.399_963_2 * at + 0.9 * (chance(seed, 3 * i + 1) - 0.5);
        let up = mix(-0.25, 0.8, (at + chance(seed, 3 * i + 2)) / faces as f32);
        let up = up * 1f32.min(half[0].max(half[1]) / half[2]);
        let level = (1.0 - up * up).sqrt();
        let n = [level * around.cos(), level * around.sin(), up];
        let oval = long([half[0] * n[0], half[1] * n[1]]);
        let top = oval * (1.0 - sharp) + half[2] * n[2];
        let mut reach = (oval - half[2] * n[2]).max(top);
        let most = (0.22 * oval).min(reach - top + 0.25 * half[2] * n[2].abs());
        reach -= chance(seed, 3 * i + 3) * most;
        d = soft_max(d, n[0] * p[0] + n[1] * p[1] + n[2] * p[2] - reach, soft);
    }
    d
}

pub(crate) fn rock(p: Vec3, size: Vec3, seed: u32, v: &[f32]) -> f32 {
    let [sharp, faces, parts, soft, ledges] = [v[0], v[1], v[2], v[3], v[4]];
    let half = size.map(|x| 0.5 * x);
    let (parts, faces) = ((parts.max(1.0) as u32).min(5), faces.max(5.0) as u32);
    let mut d = 1e9f32;
    for i in 0..parts {
        let of = of_element(seed, 9000 + i);
        let share = match parts {
            1 => 1.0,
            _ => 0.62 - 0.05 * i as f32,
        };
        let high = match i {
            0 => 1.0,
            _ => 0.85 - 0.6 * chance(of, 9100),
        };
        let own = [half[0] * share, half[1] * share, half[2] * high];
        let around = std::f32::consts::TAU * (i as f32 / parts as f32 + 0.2 * chance(of, 9101));
        let aside = match parts {
            1 => [0.0; 2],
            _ => [
                (half[0] - own[0]) * around.cos(),
                (half[1] - own[1]) * around.sin(),
            ],
        };
        let soft = 0.2 * (1.0 - 0.6 * sharp) * soft * own[0].min(own[1]).min(own[2]);
        let at = [p[0] - aside[0], p[1] - aside[1], p[2] - own[2] + half[2]];
        d = d.min(rock_part(at, own, sharp, faces, soft, of));
    }
    if ledges <= 0.0 {
        return d;
    }
    let bed = 0.16 * half[2].min(half[0].max(half[1]));
    let deep = 0.35 * ledges * bed;
    let at = (p[2] / bed + 1000.0).max(0.0);
    let (low, part) = (at.floor(), at - at.floor());
    let part = part * part * (3.0 - 2.0 * part);
    let in_by = mix(
        chance(seed, low as u32),
        chance(seed, low as u32 + 1),
        part,
    );
    (d + deep * in_by) / (1.0 + 1.5 * deep / bed)
}

pub(crate) fn arch(p: Vec3, size: Vec3, _: u32, v: &[f32]) -> f32 {
    let [opening, height, pointed, frame] = [v[0], v[1], v[2], v[3]];
    let half = size.map(|x| 0.5 * x);
    let high = height * size[2];
    let half_width = (opening * half[0]).min(high);
    let rise = (half_width * (1.0 + pointed)).min(high);
    let way = arch_at(p[0].abs(), p[2] + half[2] - (high - rise), half_width, rise);
    let frame = frame * half_width;
    let back = if frame > 0.0 { 0.12 * half[1] } else { 0.0 };
    let mut body = box_at(p, [half[0], half[1] - back, half[2]]);
    if frame > 0.0 {
        body = body.min((way - frame).max(box_at(p, half)));
    }
    body.max(-way)
}

pub(crate) fn column(p: Vec3, size: Vec3, _: u32, v: &[f32]) -> f32 {
    let [taper, flutes, deep] = [v[0], v[1], v[2]];
    let (half, wide, r) = (0.5 * size[2], 0.5 * size[0].min(size[1]), p[0].hypot(p[1]));
    let foot = 0.74 * wide;
    let neck = foot * (1.0 - taper);
    let plate = (0.28 * wide).min(0.06 * size[2]);
    let ring = 0.9 * plate;
    let mut shaft = cone_at(r, p[2], [-half, foot], [half, neck]);
    let count = flutes.floor();
    if count >= 1.0 && deep > 0.0 {
        let q = sector_of(p[0], p[1], count);
        let slope = (neck - foot) / size[2];
        let at = foot + slope * (p[2] + half);
        let radius = 0.42 * std::f32::consts::TAU * neck / count;
        let out = (q[1] - at) / (1.0 + slope * slope).sqrt() - (1.0 - deep) * radius;
        let beside = long([q[0], out]) - radius;
        let end = half - plate - 1.5 * ring;
        shaft = shaft.max(-beside.max(p[2].abs() - end));
    }
    let body = shaft.max(p[2].abs() - half);
    let at = half - plate - 0.5 * ring;
    let low = long([(r - foot).max(0.0), p[2] + at]) - 0.5 * ring;
    let high = long([(r - neck).max(0.0), p[2] - at]) - 0.5 * ring;
    let end = [p[0], p[1], p[2].abs() - half + 0.5 * plate];
    let plates = box_at(end, [wide, wide, 0.5 * plate]);
    body.min(plates).min(low.min(high))
}

fn dome_at(r: f32, z: f32, radius: f32, rise: f32) -> f32 {
    if rise >= radius {
        return arch_at(r, z, radius, rise);
    }
    let ball = (radius * radius + rise * rise) / (2.0 * rise);
    (long([r, (z + ball - rise).max(0.0)]) - ball).max(r - radius)
}

pub(crate) fn dome(p: Vec3, size: Vec3, _: u32, v: &[f32]) -> f32 {
    let [drum, ribs, rib] = [v[0], v[1], v[2]];
    let (half, wide, r) = (0.5 * size[2], 0.5 * size[0].min(size[1]), p[0].hypot(p[1]));
    let count = ribs.floor();
    let deep = if count >= 1.0 { 0.08 * rib * wide } else { 0.0 };
    let drum = drum * size[2];
    let z = p[2] + half - drum;
    let mut skin = dome_at(r, z, wide - deep, size[2] - drum - deep);
    if deep > 0.0 {
        let q = sector_of(p[0], p[1], count);
        let thin = (1.5 * deep).min(0.8 * wide / count);
        let rib = dome_at(r, z, wide, size[2] - drum).max((q[0] - thin).max(-q[1]));
        skin = skin.min(rib);
    }
    skin.max(-p[2] - half)
}
