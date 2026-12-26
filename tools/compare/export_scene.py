"""Shared RENDOM scene exporter for Blender (Cycles + EEVEE) and Unreal Engine.

Reads a RENDOM ``scene.json`` (plus optional ``clock.json`` / ``time.json``) without
touching the GPU, and writes one self-contained portable folder with relative paths:

    <out>/
      scene_export.json   full resolved scene, frames, transforms, camera, lights, tones
      tones.tsv           plain table of flat-tone light steps (colour, edge, outline)
      verify_points.json  20 reference points (world m, RENDOM screen uv, Unreal cm)
      meshes/             .glb files (single-frame, per-frame split, unit box/plane, pieces, models)
      instances/          instance tables (.json + .tsv) for Build::Copies
      unreal/             step-by-step README.md, TSV tables, and build_unreal.py

Nothing of any film is ever written back into its source folder or the repository.
Pure Python standard library (zero external dependencies, zero GPL/Unreal code).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

TICKS_PER_SECOND = 48_000
MOST_BANDS = 8
RTAB_MAGIC = b"RNDMTABL"
RTAB_HEADER_START = 48

# ---------------------------------------------------------------------------
# Vector & quaternion math (matches crates/rendom-core/src/math.rs)
# ---------------------------------------------------------------------------

def v_add(a: list[float], b: list[float]) -> list[float]:
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def v_sub(a: list[float], b: list[float]) -> list[float]:
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def v_scale(a: list[float], s: float) -> list[float]:
    return [a[0] * s, a[1] * s, a[2] * s]


def v_mul(a: list[float], b: list[float]) -> list[float]:
    return [a[0] * b[0], a[1] * b[1], a[2] * b[2]]


def v_dot(a: list[float], b: list[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: list[float], b: list[float]) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def v_len(a: list[float]) -> float:
    return math.sqrt(v_dot(a, a))


def v_norm(a: list[float]) -> list[float]:
    n = v_len(a)
    return [a[0] / n, a[1] / n, a[2] / n] if n > 1e-20 else [0.0, 0.0, 0.0]


def quat_from_yaw_deg(yaw_deg: float) -> list[float]:
    """Turn around +Z in [x, y, z, w] order (matches Object::turn())."""
    half = math.radians(yaw_deg) * 0.5
    return [0.0, 0.0, math.sin(half), math.cos(half)]


def quat_mul(a: list[float], b: list[float]) -> list[float]:
    """First b, then a (matches turn_after(a, b) in rendom-core)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]


def quat_rotate(q: list[float], v: list[float]) -> list[float]:
    qx, qy, qz, qw = q
    u = [qx, qy, qz]
    t = v_scale(v_cross(u, v), 2.0)
    return v_add(v_add(v, v_scale(t, qw)), v_cross(u, t))


def lean_by(lean: list[float], p: list[float]) -> list[float]:
    return [p[0] + lean[0] * p[2], p[1] + lean[1] * p[2], p[2]]


def rendom_to_gltf(v: list[float]) -> list[float]:
    """RENDOM (Z-up, -Y front) -> glTF (Y-up, +Z front): (x, y, z) -> (x, z, -y)."""
    return [float(v[0]), float(v[2]), float(-v[1])]


def gltf_to_rendom(v: list[float]) -> list[float]:
    """glTF (Y-up, +Z front) -> RENDOM (Z-up, -Y front): (x, y, z) -> (x, -z, y)."""
    return [float(v[0]), float(-v[2]), float(v[1])]


def rendom_to_unreal_cm(v: list[float]) -> list[float]:
    """RENDOM RH Z-up (+X right, +Y forward, +Z up, m) -> UE LH Z-up (+X forward, +Y right, +Z up, cm)."""
    return [float(v[1]) * 100.0, float(v[0]) * 100.0, float(v[2]) * 100.0]


def rendom_dir_to_unreal(v: list[float]) -> list[float]:
    """Unit direction RENDOM -> Unreal LH (+X forward, +Y right, +Z up)."""
    return v_norm([float(v[1]), float(v[0]), float(v[2])])


def unreal_rotator_from_forward(fwd_ue: list[float]) -> dict[str, float]:
    """UE Rotator (pitch, yaw, roll in degrees) for a forward direction (+X forward, +Y right, +Z up)."""
    f = v_norm(fwd_ue)
    yaw = math.degrees(math.atan2(f[1], f[0]))
    horiz = math.hypot(f[0], f[1])
    pitch = math.degrees(math.atan2(f[2], horiz))
    return {"pitch": pitch, "yaw": yaw, "roll": 0.0}


# ---------------------------------------------------------------------------
# Camera math (matches crates/rendom-core/src/camera.rs)
# ---------------------------------------------------------------------------

def camera_axes(pos: list[float], target: list[float]) -> tuple[list[float], list[float], list[float]]:
    fwd = v_norm(v_sub(target, pos))
    world_up = [0.0, 0.0, 1.0] if abs(fwd[2]) < 0.999 else [0.0, 1.0, 0.0]
    right = v_norm(v_cross(fwd, world_up))
    up = v_cross(right, fwd)
    return right, fwd, up


def camera_screen(
    pos: list[float],
    target: list[float],
    vfov: float,
    shift: list[float],
    aspect: float,
    place: list[float],
) -> dict[str, Any] | None:
    right, fwd, up = camera_axes(pos, target)
    way = v_sub(place, pos)
    depth = v_dot(way, fwd)
    if depth <= 0.0:
        return None
    half = math.tan(math.radians(vfov) * 0.5) * depth
    sx = 0.5 + 0.5 * v_dot(way, right) / (half * aspect) - shift[0] / aspect
    sy = 0.5 - 0.5 * v_dot(way, up) / half + shift[1]
    return {"sx": sx, "sy": sy, "depth": depth}


# ---------------------------------------------------------------------------
# Time, strikes, and keyframe evaluation (matches crates/rendom-scene/src/state.rs)
# ---------------------------------------------------------------------------

def load_time_file(scene_path: Path, explicit_time: Path | None, scene: dict[str, Any]) -> dict[str, Any]:
    candidates: list[Path] = []
    if explicit_time is not None:
        candidates.append(explicit_time)
    else:
        candidates.append(scene_path.with_name("clock.json"))
        candidates.append(scene_path.with_name("time.json"))
    for cand in candidates:
        if cand.is_file():
            data = json.loads(cand.read_text(encoding="utf-8"))
            rate = data.get("rate", [24, 1])
            if isinstance(rate, int):
                rate = [rate, 1]
            strikes: dict[str, int] = {}
            for k, v in data.get("strikes", {}).items():
                strikes[k] = int(v) if isinstance(v, int) else int(round(float(v) * TICKS_PER_SECOND))
            return {
                "rate": [int(rate[0]), int(rate[1])],
                "end": int(data.get("end", TICKS_PER_SECOND)),
                "strikes": strikes,
                "source": str(cand),
            }
    return {"rate": [24, 1], "end": TICKS_PER_SECOND, "strikes": {}, "source": None}


def frame_to_tick(frame: int, rate: list[int]) -> int:
    return int(round(frame * TICKS_PER_SECOND * rate[1] / rate[0]))


def tick_to_frame(tick: int, rate: list[int]) -> int:
    return int(round(tick * rate[0] / (TICKS_PER_SECOND * rate[1])))


def resolve_when(when: Any, strikes: Mapping[str, int], rate: list[int]) -> int:
    if isinstance(when, int):
        return int(when * TICKS_PER_SECOND)
    if isinstance(when, float):
        return int(round(when * TICKS_PER_SECOND))
    if isinstance(when, str):
        s = when.strip()
        if s.endswith("f") and s[:-1].lstrip("+-").isdigit():
            return frame_to_tick(int(s[:-1]), rate)
        if "+" in s:
            name, off = s.split("+", 1)
            return strikes.get(name.strip(), 0) + int(round(float(off) * TICKS_PER_SECOND))
        if "-" in s and not s.startswith("-"):
            name, off = s.split("-", 1)
            return strikes.get(name.strip(), 0) - int(round(float(off) * TICKS_PER_SECOND))
        if s in strikes:
            return strikes[s]
        return int(round(float(s) * TICKS_PER_SECOND))
    if isinstance(when, dict):
        if "tick" in when:
            return int(when["tick"])
        if "seconds" in when:
            return int(round(float(when["seconds"]) * TICKS_PER_SECOND))
        if "frame" in when:
            return frame_to_tick(int(when["frame"]), rate)
        if "strike" in when:
            base = strikes.get(when["strike"], 0)
            off = float(when.get("offset", 0.0))
            return base + int(round(off * TICKS_PER_SECOND))
    raise ValueError(f"unsupported When value: {when!r}")


def _eval_pchip_segment(keys: list[tuple[int, str, list[float]]], i: int, u: float) -> list[float]:
    start = i
    while start > 0 and keys[start - 1][1] == "spline" and keys[start - 1][0] < keys[start][0]:
        start -= 1
    end = i + 1
    while end + 1 < len(keys) and keys[end][1] == "spline" and keys[end][0] < keys[end + 1][0]:
        end += 1
    run_len = end - start + 1
    dim = len(keys[0][2])
    h_i = (keys[i + 1][0] - keys[i][0]) / TICKS_PER_SECOND
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2

    def seg_h(k: int) -> float:
        return (keys[k + 1][0] - keys[k][0]) / TICKS_PER_SECOND

    def seg_d(k: int, c: int) -> float:
        return (keys[k + 1][2][c] - keys[k][2][c]) / seg_h(k)

    def slope(k: int, c: int) -> float:
        if run_len == 2:
            return seg_d(start, c)
        if k == start:
            h0, h1 = seg_h(start), seg_h(start + 1)
            d0, d1 = seg_d(start, c), seg_d(start + 1, c)
            m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
            if m * d0 <= 0.0:
                return 0.0
            if d0 * d1 <= 0.0 and abs(m) > 3.0 * abs(d0):
                return 3.0 * d0
            return m
        if k == end:
            hm2, hm1 = seg_h(end - 2), seg_h(end - 1)
            dm2, dm1 = seg_d(end - 2, c), seg_d(end - 1, c)
            m = ((2.0 * hm1 + hm2) * dm1 - hm1 * dm2) / (hm1 + hm2)
            if m * dm1 <= 0.0:
                return 0.0
            if dm1 * dm2 <= 0.0 and abs(m) > 3.0 * abs(dm1):
                return 3.0 * dm1
            return m
        h_prev, h_next = seg_h(k - 1), seg_h(k)
        d_prev, d_next = seg_d(k - 1, c), seg_d(k, c)
        if d_prev * d_next <= 0.0:
            return 0.0
        w1 = 2.0 * h_next + h_prev
        w2 = h_next + 2.0 * h_prev
        return (w1 + w2) / (w1 / d_prev + w2 / d_next)

    out: list[float] = []
    for c in range(dim):
        v0 = keys[i][2][c]
        v1 = keys[i + 1][2][c]
        m0 = slope(i, c)
        m1 = slope(i + 1, c)
        out.append(h00 * v0 + h10 * h_i * m0 + h01 * v1 + h11 * h_i * m1)
    return out


def eval_keys(keys: list[tuple[int, str, list[float]]], tick: int) -> list[float]:
    if len(keys) == 1 or tick <= keys[0][0]:
        return list(keys[0][2])
    i = 0
    while i + 1 < len(keys) and keys[i + 1][0] <= tick:
        i += 1
    if i + 1 == len(keys) or keys[i][0] == tick:
        return list(keys[i][2])
    t0, ease, v0 = keys[i]
    t1, _, v1 = keys[i + 1]
    u = (tick - t0) / float(t1 - t0)
    if ease == "hold":
        return list(v0)
    if ease == "line":
        s = u
    elif ease == "smooth":
        s = u * u * (3.0 - 2.0 * u)
    elif ease == "in":
        s = u * u
    elif ease == "out":
        r = 1.0 - u
        s = 1.0 - r * r
    elif ease == "spline":
        return _eval_pchip_segment(keys, i, u)
    else:
        s = u
    return [v0[c] + (v1[c] - v0[c]) * s for c in range(len(v0))]


def camera_at_tick(scene: dict[str, Any], strikes: Mapping[str, int], rate: list[int], tick: int) -> tuple[str, dict[str, Any]]:
    chosen = scene["shots"][0]
    for shot in scene["shots"]:
        t_from = resolve_when(shot["from"], strikes, rate)
        t_to = resolve_when(shot["to"], strikes, rate)
        if t_from <= tick < t_to:
            chosen = shot
            break
    keys: list[tuple[int, str, list[float]]] = []
    for k in chosen["camera"]:
        t = resolve_when(k["at"], strikes, rate)
        ease = k.get("ease", "smooth")
        pos = k["pos"]
        tgt = k["target"]
        sh = k.get("shift", [0.0, 0.0])
        vec = [
            float(pos[0]), float(pos[1]), float(pos[2]),
            float(tgt[0]), float(tgt[1]), float(tgt[2]),
            float(k["vfov"]),
            float(k.get("focus", 1.0)),
            float(k.get("aperture", 0.0)),
            float(sh[0]), float(sh[1]),
        ]
        keys.append((t, ease, vec))
    keys.sort(key=lambda item: item[0])
    v = eval_keys(keys, tick)
    cam = {
        "pos": v[0:3],
        "target": v[3:6],
        "vfov": v[6],
        "focus": v[7],
        "aperture": v[8],
        "shift": v[9:11],
    }
    return chosen["name"], cam


def eval_track(scene: dict[str, Any], name: str, strikes: Mapping[str, int], rate: list[int], tick: int) -> float | None:
    tracks = scene.get("tracks", {})
    raw = tracks.get(name)
    if not raw:
        return None
    key_list = raw["keys"] if isinstance(raw, dict) else raw
    keys: list[tuple[int, str, list[float]]] = []
    for k in key_list:
        t = resolve_when(k["at"], strikes, rate)
        keys.append((t, k.get("ease", "smooth"), [float(k["value"])]))
    keys.sort(key=lambda item: item[0])
    return eval_keys(keys, tick)[0]


# ---------------------------------------------------------------------------
# Look defaults & aimed lights (matches crates/rendom-look/src/{kinds,aim}.rs)
# ---------------------------------------------------------------------------

LOOK_DEFAULTS: dict[str, dict[str, Any]] = {
    "light.key": {
        "direction": [-0.80, 0.42, 0.36],
        "colour": [0.62, 0.80, 1.0],
        "strength": 1.0,
        "size": 2.5,
        "aim": [0.0, 0.0, 0.0],
        "pool": 1000000.0,
        "pool_edge": 0.5,
        "shape": 0.0,
        "draw": 0.0,
        "glint": 1.0,
        "edges": 0.0,
        "edge_wide": 0.03,
        "draw_wide": 0.30,
        "aside": 0.0,
        "above": 0.0,
    },
    "light.rim": {
        "direction": [0.62, 0.74, 0.30],
        "colour": [0.45, 0.68, 1.0],
        "strength": 0.6,
        "size": 6.0,
        "aim": [0.0, 0.0, 0.0],
        "pool": 1000000.0,
        "pool_edge": 0.5,
        "shape": 0.0,
        "draw": 0.0,
        "glint": 1.0,
        "edges": 0.0,
        "edge_wide": 0.03,
        "draw_wide": 0.30,
        "aside": 0.0,
        "above": 0.0,
    },
    "light.spot": {
        "place": [0.0, -6.0, 8.0],
        "target": [0.0, 0.0, 0.0],
        "colour": [1.0, 0.72, 0.45],
        "strength": 1.0,
        "angle": 24.0,
        "edge": 0.35,
        "size": 0.10,
        "beam": 1.0,
        "aside": -35.0,
        "above": 35.0,
    },
    "light.small": {
        "place": [0.0, 0.0, 1.0],
        "colour": [1.0, 0.56, 0.24],
        "strength": 1.0,
        "size": 0.05,
        "aside": -35.0,
        "above": 35.0,
    },
    "light.sky": {
        "low": [0.0150, 0.0230, 0.0370],
        "high": [0.0016, 0.0026, 0.0044],
        "fall": 0.50,
        "glow": [0.0, 0.0, 0.0],
        "glow_way": [0.0, 1.0, 0.1],
        "glow_size": 22.0,
        "fill": [0.0, 0.0, 0.0],
        "fill_up": 0.6,
        "dawn": 0.0,
        "dawn_low": [0.21, 0.120, 0.070],
        "dawn_high": [0.012, 0.030, 0.080],
        "dawn_glow": [0.62, 0.27, 0.075],
        "dawn_fill": [0.026, 0.034, 0.060],
    },
    "air.fog": {
        "colour": [0.0150, 0.0230, 0.0370],
        "haze": 0.0004,
        "floor": 0.0,
        "dense": 0.02,
        "height": 2.5,
        "far": 4000.0,
    },
    "material.plain": {
        "colour": [0.18, 0.18, 0.18],
        "roughness": 0.6,
        "metal": 0.0,
        "mirror": 0.04,
        "glow": [0.0, 0.0, 0.0],
    },
    "material.mesh": {
        "tint": [1.0, 1.0, 1.0],
        "roughness": 1.0,
        "glow": 1.0,
    },
    "material.slate": {"colour_light": [0.14, 0.16, 0.19], "colour_dark": [0.05, 0.06, 0.08], "roughness": 0.72},
    "material.honey": {"colour_light": [0.46, 0.34, 0.20], "colour_dark": [0.22, 0.15, 0.09], "roughness": 0.78},
    "material.rock": {"colour_light": [0.18, 0.17, 0.16], "colour_dark": [0.06, 0.06, 0.06], "roughness": 0.85},
    "material.metal": {"colour": [0.22, 0.23, 0.25], "roughness": 0.42, "metal": 1.0},
    "material.water": {"colour": [0.02, 0.03, 0.04], "roughness": 0.08},
    "material.pane": {"colour": [0.95, 0.62, 0.24], "glow": 2.0, "roughness": 0.2},
}


def _turned_dir(way: list[float], aside_deg: float, above_deg: float) -> list[float]:
    level = math.hypot(way[0], way[1])
    right = math.atan2(way[0], way[1]) + math.radians(aside_deg)
    up = max(-1.55, min(1.55, math.atan2(way[2], level) + math.radians(above_deg)))
    return [math.sin(right) * math.cos(up), math.cos(right) * math.cos(up), math.sin(up)]


def _group_members(scene: dict[str, Any], name: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    open_names = [name]
    seen: set[str] = set()
    by_name = {o["name"]: o for o in scene.get("objects", [])}
    groups = {g["name"]: g.get("members", []) for g in scene.get("groups", [])}
    while open_names:
        cur = open_names.pop()
        if cur in seen:
            continue
        seen.add(cur)
        if cur in by_name:
            found.append(by_name[cur])
        if cur in groups:
            open_names.extend(groups[cur])
    return found


def _aabb_of_objects(objs: list[dict[str, Any]]) -> tuple[list[float], list[float]] | None:
    lo = [math.inf, math.inf, math.inf]
    hi = [-math.inf, -math.inf, -math.inf]
    for o in objs:
        at = [float(x) for x in o["at"]]
        sz = [float(x) for x in o["size"]]
        q = quat_from_yaw_deg(float(o.get("yaw", 0.0)))
        for corner in range(8):
            local = [(((corner >> i) & 1) - 0.5) * sz[i] for i in range(3)]
            p = v_add(at, quat_rotate(q, local))
            for i in range(3):
                lo[i] = min(lo[i], p[i])
                hi[i] = max(hi[i], p[i])
    return (lo, hi) if math.isfinite(lo[0]) else None


def resolve_look_values(
    scene: dict[str, Any],
    name: str,
    look: dict[str, Any],
    shot_name: str,
    strikes: Mapping[str, int],
    rate: list[int],
    tick: int,
) -> dict[str, Any]:
    kind = look["kind"]
    vals: dict[str, Any] = {}
    for k, default in LOOK_DEFAULTS.get(kind, {}).items():
        vals[k] = list(default) if isinstance(default, list) else default
    for k, raw in look.get("values", {}).items():
        if isinstance(raw, list) and len(raw) == 1 and not isinstance(vals.get(k), list) and not isinstance(raw[0], list):
            vals[k] = float(raw[0])
        elif isinstance(raw, list):
            if raw and isinstance(raw[0], list):
                vals[k] = [[float(y) for y in x] for x in raw]
            else:
                vals[k] = [float(x) for x in raw]
        elif isinstance(raw, (int, float)):
            vals[k] = float(raw)
        else:
            vals[k] = raw
    # Apply scalar tracks `<look>.<param>`
    for k in list(vals.keys()):
        if isinstance(vals[k], (int, float)):
            tr = eval_track(scene, f"{name}.{k}", strikes, rate, tick)
            if tr is not None:
                vals[k] = tr
    # Resolve `lights` / `behind` aiming (matches crates/rendom-look/src/aim.rs)
    target_name = look.get("behind") or look.get("lights")
    if target_name and kind in ("light.key", "light.rim", "light.spot", "light.small", "light.moon"):
        shot = next((s for s in scene["shots"] if s["name"] == shot_name), scene["shots"][0])
        eye = [float(x) for x in shot["camera"][0]["pos"]]
        bounds = _aabb_of_objects(_group_members(scene, target_name))
        if bounds is not None:
            lo, hi = bounds
            middle = v_scale(v_add(lo, hi), 0.5)
            reach = max(0.5 * v_len(v_sub(hi, lo)), 1e-3)
            sight = v_sub(middle, eye)
            if v_dot(sight, sight) >= 1e-9:
                sight = v_norm(sight)
                aside = float(vals.get("aside", 0.0))
                above = float(vals.get("above", 0.0))
                if look.get("behind"):
                    way = _turned_dir(sight, aside, above)
                else:
                    way = _turned_dir([-sight[0], -sight[1], 0.0], -aside, above)
                far = (2.6 if kind == "light.spot" else 1.4) * reach
                if kind in ("light.key", "light.rim"):
                    vals["direction"] = way
                elif kind == "light.spot":
                    vals["place"] = v_add(middle, v_scale(way, far))
                    vals["target"] = middle
                    vals["angle"] = min(170.0, 2.0 * math.degrees(math.asin(1.12 / 2.6)))
                elif kind == "light.small":
                    vals["place"] = v_add(middle, v_scale(way, far))
                    vals["strength"] = float(vals.get("strength", 1.0)) * (far * far)
    return vals


# ---------------------------------------------------------------------------
# Table reading: JSON (rendom.table/1) & binary .rtab (rendom.table/2)
# ---------------------------------------------------------------------------

_RTAB_FMT = {
    "u32": ("<I", 1, 4),
    "i32": ("<i", 1, 4),
    "f32": ("<f", 1, 4),
    "vec3": ("<3f", 3, 12),
    "vec4": ("<4f", 4, 16),
    "turn": ("<4f", 4, 16),
}


def read_rtab(path: Path) -> tuple[dict[str, tuple[str, list[Any]]], list[Any]]:
    data = path.read_bytes()
    if len(data) < RTAB_HEADER_START or data[:8] != RTAB_MAGIC:
        raise ValueError(f"not a valid .rtab file: {path}")
    (hdr_len,) = struct.unpack_from("<Q", data, 8)
    hdr_end = RTAB_HEADER_START + hdr_len
    header = json.loads(data[RTAB_HEADER_START:hdr_end].decode("utf-8"))
    data_start = (hdr_end + 15) & ~15
    rows = int(header["rows"])
    cols: dict[str, tuple[str, list[Any]]] = {}
    for col in header["columns"]:
        name = col["name"]
        kind = col["kind"]
        fmt, width, stride = _RTAB_FMT[kind]
        off = data_start + int(col["offset"])
        if width == 1:
            vals = list(struct.unpack_from(f"<{rows}{fmt[1]}", data, off))
        else:
            raw = struct.unpack_from(f"<{rows * width}f", data, off)
            vals = [list(raw[i : i + width]) for i in range(0, rows * width, width)]
        cols[name] = (kind, vals)
    return cols, header.get("shapes", [])


def load_table(table_spec: Any, scene_folder: Path) -> tuple[dict[str, tuple[str, list[Any]]], list[Any]]:
    """Loads an inline JSON table, external .json table, or binary .rtab table."""
    if isinstance(table_spec, dict) and "file" in table_spec and "digest" in table_spec:
        ref = scene_folder / table_spec["file"]
        if ref.suffix.lower() == ".rtab":
            return read_rtab(ref)
        raw = json.loads(ref.read_text(encoding="utf-8"))
        col_map = raw.get("columns", {})
        shapes = raw.get("shapes", [])
    else:
        col_map = table_spec if isinstance(table_spec, dict) else {}
        shapes = []
    cols: dict[str, tuple[str, list[Any]]] = {}
    for name, entry in col_map.items():
        if isinstance(entry, dict) and len(entry) == 1:
            kind, vals = next(iter(entry.items()))
            cols[name] = (kind, vals)
    return cols, shapes


# ---------------------------------------------------------------------------
# Minimal glTF 2.0 (.glb) writer, inspector, and multi-moment splitter
# ---------------------------------------------------------------------------

def write_glb_bytes(
    name: str,
    positions_rendom: list[list[float]],
    normals_rendom: list[list[float]],
    indices: list[int],
    colours: list[list[float]] | None = None,
    extras: dict[str, Any] | None = None,
) -> bytes:
    """Writes a single-mesh glTF 2.0 .glb (converting RENDOM Z-up to glTF Y-up)."""
    pos_gltf = [rendom_to_gltf(p) for p in positions_rendom]
    nrm_gltf = [rendom_to_gltf(n) for n in normals_rendom]
    count = len(pos_gltf)
    lo = [min(p[i] for p in pos_gltf) for i in range(3)]
    hi = [max(p[i] for p in pos_gltf) for i in range(3)]

    bin_chunks: list[bytes] = []
    views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    offset = 0

    def push_view(raw: bytes, target: int) -> int:
        nonlocal offset
        at = offset
        bin_chunks.append(raw)
        offset += len(raw)
        pad = (-offset) % 4
        if pad:
            bin_chunks.append(b"\x00" * pad)
            offset += pad
        views.append({"buffer": 0, "byteOffset": at, "byteLength": len(raw), "target": target})
        return len(views) - 1

    pos_raw = struct.pack(f"<{3 * count}f", *(c for p in pos_gltf for c in p))
    v_pos = push_view(pos_raw, 34962)
    accessors.append({"bufferView": v_pos, "componentType": 5126, "count": count, "type": "VEC3", "min": lo, "max": hi})
    acc_pos = 0

    nrm_raw = struct.pack(f"<{3 * count}f", *(c for n in nrm_gltf for c in n))
    v_nrm = push_view(nrm_raw, 34962)
    accessors.append({"bufferView": v_nrm, "componentType": 5126, "count": count, "type": "VEC3"})
    acc_nrm = 1

    attrs: dict[str, int] = {"POSITION": acc_pos, "NORMAL": acc_nrm}
    if colours is not None and len(colours) == count:
        col_raw = struct.pack(f"<{3 * count}f", *(float(c) for rgb in colours for c in rgb[:3]))
        v_col = push_view(col_raw, 34962)
        accessors.append({"bufferView": v_col, "componentType": 5126, "count": count, "type": "VEC3"})
        attrs["COLOR_0"] = len(accessors) - 1

    idx_raw = struct.pack(f"<{len(indices)}I", *indices)
    v_idx = push_view(idx_raw, 34963)
    accessors.append({"bufferView": v_idx, "componentType": 5125, "count": len(indices), "type": "SCALAR"})
    acc_idx = len(accessors) - 1

    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "rendom tools/compare/export_scene.py"},
        "materials": [{"name": "plain", "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.9}}],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "meshes": [{"name": name, "primitives": [{"attributes": attrs, "indices": acc_idx, "material": 0, "mode": 4}]}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": offset}],
    }
    if extras:
        doc["asset"]["extras"] = {"rendom": extras}

    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((-len(json_bytes)) % 4)
    bin_bytes = b"".join(bin_chunks)
    bin_bytes += b"\x00" * ((-len(bin_bytes)) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = b"glTF" + struct.pack("<III", 2, total, len(json_bytes)) + b"JSON"
    return header + json_bytes + struct.pack("<I", len(bin_bytes)) + b"BIN\x00" + bin_bytes


def parse_glb(data: bytes) -> tuple[dict[str, Any], bytes]:
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError("not a .glb file")
    _, total_len, json_len = struct.unpack_from("<III", data, 4)
    doc = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_data = b""
    if bin_off + 8 <= len(data):
        (bin_len,) = struct.unpack_from("<I", data, bin_off)
        bin_data = data[bin_off + 8 : bin_off + 8 + bin_len]
    return doc, bin_data


def _mat4_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Column-major 4x4 matrix multiply."""
    return [
        [sum(a[k][r] * b[c][k] for k in range(4)) for r in range(4)]
        for c in range(4)
    ]


def _mat4_from_node(node: dict[str, Any]) -> list[list[float]]:
    if "matrix" in node:
        m = [float(x) for x in node["matrix"]]
        return [m[0:4], m[4:8], m[8:12], m[12:16]]
    t = [float(x) for x in node.get("translation", [0.0, 0.0, 0.0])]
    s = [float(x) for x in node.get("scale", [1.0, 1.0, 1.0])]
    qx, qy, qz, qw = [float(x) for x in node.get("rotation", [0.0, 0.0, 0.0, 1.0])]
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return [
        [(1.0 - 2.0 * (yy + zz)) * s[0], (2.0 * (xy + wz)) * s[0], (2.0 * (xz - wy)) * s[0], 0.0],
        [(2.0 * (xy - wz)) * s[1], (1.0 - 2.0 * (xx + zz)) * s[1], (2.0 * (yz + wx)) * s[1], 0.0],
        [(2.0 * (xz + wy)) * s[2], (2.0 * (yz - wx)) * s[2], (1.0 - 2.0 * (xx + yy)) * s[2], 0.0],
        [t[0], t[1], t[2], 1.0],
    ]


def _mat4_point(m: list[list[float]], p: list[float]) -> list[float]:
    return [m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r] for r in range(3)]


def inspect_glb_bounds_and_moments(glb_path: Path) -> dict[str, Any]:
    """Reads Z-up bounds and optional rendom moment ticks from a .glb without touching the GPU."""
    doc, bin_data = parse_glb(glb_path.read_bytes())
    extras = doc.get("asset", {}).get("extras", {}).get("rendom", {})
    ticks = [int(t) for t in extras.get("ticks", [])] if isinstance(extras, dict) else []

    nodes = doc.get("nodes", [])
    scenes = doc.get("scenes", [])
    default_scene = doc.get("scene", 0)
    if scenes and 0 <= default_scene < len(scenes):
        roots = scenes[default_scene].get("nodes", [])
    else:
        held = {c for n in nodes for c in n.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in held]

    ident = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    stack: list[tuple[int, list[list[float]]]] = [(r, ident) for r in reversed(roots)]
    ordered_mesh_nodes: list[tuple[int, list[list[float]]]] = []
    while stack:
        ni, above = stack.pop()
        node = nodes[ni]
        world = _mat4_mul(above, _mat4_from_node(node))
        if "mesh" in node:
            ordered_mesh_nodes.append((ni, world))
        for ch in reversed(node.get("children", [])):
            stack.append((ch, world))

    lo = [math.inf, math.inf, math.inf]
    hi = [-math.inf, -math.inf, -math.inf]
    meshes = doc.get("meshes", [])
    accessors = doc.get("accessors", [])
    views = doc.get("bufferViews", [])
    for ni, world in ordered_mesh_nodes:
        mesh = meshes[nodes[ni]["mesh"]]
        for prim in mesh.get("primitives", []):
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is None:
                continue
            acc = accessors[pos_idx]
            if "min" in acc and "max" in acc and world == ident:
                for corner in range(8):
                    g = [acc["max"][i] if (corner >> i) & 1 else acc["min"][i] for i in range(3)]
                    p = gltf_to_rendom(g)
                    for i in range(3):
                        lo[i] = min(lo[i], p[i])
                        hi[i] = max(hi[i], p[i])
            else:
                bv = views[acc["bufferView"]]
                off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
                stride = int(bv.get("byteStride", 12))
                cnt = int(acc["count"])
                for k in range(cnt):
                    gx, gy, gz = struct.unpack_from("<3f", bin_data, off + k * stride)
                    p = gltf_to_rendom(_mat4_point(world, [gx, gy, gz]))
                    for i in range(3):
                        lo[i] = min(lo[i], p[i])
                        hi[i] = max(hi[i], p[i])

    # Union with asset.extras.rendom.box if present (matches crates/rendom-mesh/src/walk.rs:439)
    if isinstance(extras, dict) and isinstance(extras.get("box"), list) and len(extras["box"]) == 2:
        b0, b1 = extras["box"]
        for i in range(3):
            lo[i] = min(lo[i], float(b0[i]))
            hi[i] = max(hi[i], float(b1[i]))

    size = [hi[i] - lo[i] for i in range(3)]
    least = 1e-3 * max(size) if max(size) > 0.0 else 1.0
    safe_size = [x if x > 0.0 else least for x in size]
    center = [0.5 * (lo[i] + hi[i]) for i in range(3)]
    return {
        "bounds": [lo, hi],
        "center": center,
        "size": safe_size,
        "ticks": ticks,
        "mesh_nodes": [ni for ni, _ in ordered_mesh_nodes],
    }


def extract_single_node_glb(src_glb: Path, node_index: int) -> bytes:
    """Writes a compact .glb containing only one moment node and its own binary buffer slices."""
    doc, bin_data = parse_glb(src_glb.read_bytes())
    node = dict(doc["nodes"][node_index])
    old_mesh_idx = node["mesh"]
    mesh = json.loads(json.dumps(doc["meshes"][old_mesh_idx]))
    old_accessors = doc.get("accessors", [])
    old_views = doc.get("bufferViews", [])

    new_views: list[dict[str, Any]] = []
    new_accessors: list[dict[str, Any]] = []
    new_chunks: list[bytes] = []
    new_offset = 0
    acc_remap: dict[int, int] = {}

    def copy_accessor(old_idx: int) -> int:
        nonlocal new_offset
        if old_idx in acc_remap:
            return acc_remap[old_idx]
        acc = dict(old_accessors[old_idx])
        if "bufferView" in acc:
            bv = dict(old_views[acc["bufferView"]])
            src_off = int(bv.get("byteOffset", 0))
            src_len = int(bv["byteLength"])
            raw = bin_data[src_off : src_off + src_len]
            at = new_offset
            new_chunks.append(raw)
            new_offset += len(raw)
            pad = (-new_offset) % 4
            if pad:
                new_chunks.append(b"\x00" * pad)
                new_offset += pad
            bv["buffer"] = 0
            bv["byteOffset"] = at
            bv["byteLength"] = len(raw)
            acc["bufferView"] = len(new_views)
            new_views.append(bv)
        ni = len(new_accessors)
        new_accessors.append(acc)
        acc_remap[old_idx] = ni
        return ni

    for prim in mesh.get("primitives", []):
        if "indices" in prim:
            prim["indices"] = copy_accessor(int(prim["indices"]))
        attrs = prim.get("attributes", {})
        for k in list(attrs.keys()):
            attrs[k] = copy_accessor(int(attrs[k]))

    node["mesh"] = 0
    new_doc: dict[str, Any] = {
        "asset": json.loads(json.dumps(doc.get("asset", {"version": "2.0"}))),
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [node],
        "meshes": [mesh],
        "accessors": new_accessors,
        "bufferViews": new_views,
        "buffers": [{"byteLength": new_offset}],
    }
    if "materials" in doc:
        new_doc["materials"] = doc["materials"]
    if "extras" in new_doc.get("asset", {}) and isinstance(new_doc["asset"]["extras"].get("rendom"), dict):
        new_doc["asset"]["extras"]["rendom"] = {
            k: v for k, v in new_doc["asset"]["extras"]["rendom"].items() if k not in ("ticks", "box")
        }
    json_bytes = json.dumps(new_doc, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((-len(json_bytes)) % 4)
    bin_padded = b"".join(new_chunks)
    bin_padded += b"\x00" * ((-len(bin_padded)) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_padded)
    header = b"glTF" + struct.pack("<III", 2, total, len(json_bytes)) + b"JSON"
    return header + json_bytes + struct.pack("<I", len(bin_padded)) + b"BIN\x00" + bin_padded


# ---------------------------------------------------------------------------
# Procedural unit box, unit plane, and Build::Pieces -> .glb builders
# ---------------------------------------------------------------------------

_BOX_FACES: list[tuple[list[float], list[list[float]]]] = [
    ([-1.0, 0.0, 0.0], [[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]]),
    ([1.0, 0.0, 0.0], [[0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5]]),
    ([0.0, -1.0, 0.0], [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]]),
    ([0.0, 1.0, 0.0], [[-0.5, 0.5, -0.5], [-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5]]),
    ([0.0, 0.0, -1.0], [[-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5], [0.5, -0.5, -0.5]]),
    ([0.0, 0.0, 1.0], [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]]),
]


def unit_box_glb() -> bytes:
    pos: list[list[float]] = []
    nrm: list[list[float]] = []
    idx: list[int] = []
    for n, verts in _BOX_FACES:
        base = len(pos)
        pos.extend(verts)
        nrm.extend([n] * 4)
        idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    return write_glb_bytes("unit_box", pos, nrm, idx)


def unit_plane_glb() -> bytes:
    pos = [[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]]
    nrm = [[0.0, 0.0, 1.0]] * 4
    idx = [0, 1, 2, 0, 2, 3]
    return write_glb_bytes("unit_plane", pos, nrm, idx)


def build_pieces_glb(
    name: str,
    obj: dict[str, Any],
    cols: Mapping[str, tuple[str, list[Any]]],
) -> tuple[bytes, dict[str, Any]]:
    """Merges a Build::Pieces table into one world-space .glb centered at its AABB middle."""
    places = cols.get("rest_place", ("vec3", []))[1]
    sizes = cols.get("full_size", ("vec3", []))[1]
    turns = cols.get("rest_turn", ("turn", []))[1]
    colours_col = cols.get("colour", ("vec3", []))[1]
    count = len(places)
    obj_at = [float(x) for x in obj["at"]]
    obj_turn = quat_from_yaw_deg(float(obj.get("yaw", 0.0)))
    has_yaw = float(obj.get("yaw", 0.0)) != 0.0

    world_places: list[list[float]] = []
    world_turns: list[list[float]] = []
    lo = [math.inf, math.inf, math.inf]
    hi = [-math.inf, -math.inf, -math.inf]

    for r in range(count):
        rp = [float(x) for x in places[r]]
        wp = v_add(obj_at, quat_rotate(obj_turn, rp) if has_yaw else rp)
        rt = [float(x) for x in turns[r]] if r < len(turns) else [0.0, 0.0, 0.0, 1.0]
        wt = quat_mul(obj_turn, rt) if has_yaw else rt
        world_places.append(wp)
        world_turns.append(wt)
        sz = [float(x) for x in sizes[r]] if r < len(sizes) else [1.0, 1.0, 1.0]
        half = 0.5 * v_len(sz)
        for i in range(3):
            lo[i] = min(lo[i], wp[i] - half)
            hi[i] = max(hi[i], wp[i] + half)

    center = [0.5 * (lo[i] + hi[i]) for i in range(3)] if count > 0 else list(obj_at)
    pos: list[list[float]] = []
    nrm: list[list[float]] = []
    idx: list[int] = []
    cols_out: list[list[float]] | None = [] if len(colours_col) == count and count > 0 else None

    exact_lo = [math.inf, math.inf, math.inf]
    exact_hi = [-math.inf, -math.inf, -math.inf]
    for r in range(count):
        wp = v_sub(world_places[r], center)
        wt = world_turns[r]
        sz = [float(x) for x in sizes[r]] if r < len(sizes) else [1.0, 1.0, 1.0]
        col = [float(x) for x in colours_col[r]] if cols_out is not None else None
        for face_n, verts in _BOX_FACES:
            base = len(pos)
            rn = quat_rotate(wt, face_n)
            for v in verts:
                p = v_add(wp, quat_rotate(wt, v_mul(v, sz)))
                pos.append(p)
                nrm.append(rn)
                if cols_out is not None and col is not None:
                    cols_out.append(col)
                for i in range(3):
                    exact_lo[i] = min(exact_lo[i], p[i] + center[i])
                    exact_hi[i] = max(exact_hi[i], p[i] + center[i])
            idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    glb = write_glb_bytes(name, pos, nrm, idx, cols_out)
    meta = {
        "piece_count": count,
        "center": center,
        "world_bounds": [exact_lo, exact_hi] if count > 0 else [obj_at, obj_at],
        "has_vertex_colours": cols_out is not None,
    }
    return glb, meta


# ---------------------------------------------------------------------------
# Flat-tone table extraction
# ---------------------------------------------------------------------------

def extract_flat_tones(
    scene: dict[str, Any],
    resolved_looks: Mapping[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extracts per-look flat tone steps (bands or 3-step default) and outline settings."""
    key_vals = next(
        (resolved_looks[n] for n, l in scene["looks"].items() if l["kind"] == "light.key"),
        LOOK_DEFAULTS["light.key"],
    )
    rim_vals = next(
        (resolved_looks[n] for n, l in scene["looks"].items() if l["kind"] == "light.rim"),
        LOOK_DEFAULTS["light.rim"],
    )
    outline = {
        "line_dark": 0.35,
        "depth_factor": 6.0,
        "normal_dot": 0.8,
        "key_shape": float(key_vals.get("shape", 0.0)),
        "key_edges": float(key_vals.get("edges", 0.0)),
        "key_edge_wide": float(key_vals.get("edge_wide", 0.03)),
        "rim_draw": float(rim_vals.get("draw", 0.0)),
        "rim_draw_wide": float(rim_vals.get("draw_wide", 0.30)),
    }

    rows: list[dict[str, Any]] = []
    for name, look in scene.get("looks", {}).items():
        kind = look["kind"]
        if not kind.startswith("material."):
            continue
        vals = resolved_looks.get(name, {})
        shines = 1.0 if kind in ("material.pane", "material.screen") else 0.0
        glow = vals.get("glow", [0.0, 0.0, 0.0])
        if isinstance(glow, list) and max(glow) > 0.0:
            shines = 1.0
        elif isinstance(glow, (int, float)) and kind == "material.pane" and glow > 0.0:
            shines = 1.0
        rough = float(vals.get("roughness", 0.6))
        metal = float(vals.get("metal", 0.0))

        raw_bands = look.get("values", {}).get("bands")
        steps: list[dict[str, Any]] = []
        if isinstance(raw_bands, list) and len(raw_bands) > 0:
            # Handle either list of [r,g,b,edge] or flat 4*N-float list
            if isinstance(raw_bands[0], list):
                for idx, entry in enumerate(raw_bands[:MOST_BANDS]):
                    edge = float(entry[3]) if len(entry) > 3 else (idx / max(len(raw_bands), 1))
                    if idx == 0 or edge <= 1.0:
                        steps.append({"step": idx, "edge": 0.0 if idx == 0 else edge, "colour": [float(entry[0]), float(entry[1]), float(entry[2])]})
            elif len(raw_bands) >= 4:
                for idx in range(min(MOST_BANDS, len(raw_bands) // 4)):
                    edge = float(raw_bands[4 * idx + 3])
                    if idx == 0 or edge <= 1.0:
                        steps.append({
                            "step": idx,
                            "edge": 0.0 if idx == 0 else edge,
                            "colour": [float(raw_bands[4 * idx]), float(raw_bands[4 * idx + 1]), float(raw_bands[4 * idx + 2])],
                        })
            steps.sort(key=lambda s: s["edge"])

        if not steps:
            # Base flat colour (matches clay.slang:40 three-step default when look names no bands)
            if "colour" in vals and isinstance(vals["colour"], list):
                base = vals["colour"][:3]
            elif "colour_light" in vals and isinstance(vals["colour_light"], list):
                base = vals["colour_light"][:3]
            elif "tint" in vals and isinstance(vals["tint"], list):
                base = vals["tint"][:3]
            else:
                # Deterministic mid-tone for material.film without bands
                h = int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16)
                t = 0.25 + 0.35 * ((h & 0xFF) / 255.0)
                base = [round(t, 4), round(t, 4), round(t, 4)]
            if shines > 0.0:
                steps = [{"step": 0, "edge": 0.0, "colour": list(base)}]
            else:
                steps = [
                    {"step": 0, "edge": 0.0, "colour": v_scale(base, 0.3)},
                    {"step": 1, "edge": 0.15, "colour": v_scale(base, 0.6)},
                    {"step": 2, "edge": 0.6, "colour": list(base)},
                ]

        for st in steps:
            st.setdefault("share", round(1.0 / max(len(steps), 1), 5))
        note = (
            "assumed placeholder (material.film shader; run measure_tones.py on finished render)"
            if kind == "material.film" and not raw_bands
            else ("assumed from explicit bands" if raw_bands else "assumed from scene look")
        )
        rows.append({
            "look": name,
            "kind": kind,
            "source": "assumed",
            "surface_mode": "flat_tones",
            "pattern_carrier": "none",
            "pattern_texture": None,
            "has_explicit_bands": bool(raw_bands),
            "surface_shader": look.get("surface"),
            "shines": shines,
            "roughness": rough,
            "metal": metal,
            "base_colour": steps[-1]["colour"],
            "outline_colour": [0.0, 0.0, 0.0],
            "outline_dark": outline["line_dark"],
            "outline_width_px": 1.0,
            "note": note,
            "steps": steps,
        })
    outline.setdefault("source", "assumed")
    outline.setdefault("colour", [0.0, 0.0, 0.0])
    outline.setdefault("width_px", 1.0)
    return rows, outline


def write_tones_tsv(path: Path, tone_rows: list[dict[str, Any]], outline: dict[str, Any]) -> None:
    o_col = outline.get("colour", [0.0, 0.0, 0.0])
    o_w = float(outline.get("width_px", 1.0))
    o_src = outline.get("source", "assumed")
    lines = [
        (
            f"# RENDOM flat-tone table (linear RGB). Outline ({o_src}): "
            f"colour=({o_col[0]:.4f},{o_col[1]:.4f},{o_col[2]:.4f}) width_px={o_w:.2f} "
            f"line_dark={outline['line_dark']} depth_factor={outline['depth_factor']} "
            f"normal_dot={outline['normal_dot']} key_shape={outline['key_shape']} "
            f"rim_draw={outline['rim_draw']} key_edges={outline['key_edges']}"
        ),
        (
            "look\tkind\tsource\tsurface_mode\tpattern_carrier\tstep\tedge\tshare\t"
            "r\tg\tb\tshines\troughness\tmetal\toutline_r\toutline_g\toutline_b\t"
            "outline_dark\toutline_width_px\tnote"
        ),
    ]
    for mat in tone_rows:
        src = mat.get("source", "assumed")
        smode = mat.get("surface_mode", "flat_tones")
        pcar = mat.get("pattern_carrier", "none")
        mc = mat.get("outline_colour", o_col)
        md = float(mat.get("outline_dark", outline["line_dark"]))
        mw = float(mat.get("outline_width_px", o_w))
        note = str(mat.get("note", "")).replace("\t", " ").replace("\n", " ")
        for st in mat["steps"]:
            r, g, b = st["colour"]
            sh = float(st.get("share", 1.0 / max(len(mat["steps"]), 1)))
            lines.append(
                f"{mat['look']}\t{mat['kind']}\t{src}\t{smode}\t{pcar}\t{st['step']}\t"
                f"{st['edge']:.6f}\t{sh:.5f}\t{r:.6f}\t{g:.6f}\t{b:.6f}\t"
                f"{mat['shines']:.1f}\t{mat['roughness']:.4f}\t{mat['metal']:.4f}\t"
                f"{mc[0]:.6f}\t{mc[1]:.6f}\t{mc[2]:.6f}\t{md:.4f}\t{mw:.2f}\t{note}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Unreal folder generation (step-by-step guide + TSVs + build_unreal.py)
# ---------------------------------------------------------------------------

def write_unreal_folder(
    out_dir: Path,
    export_data: dict[str, Any],
    verify_points: list[dict[str, Any]],
) -> None:
    ue_dir = out_dir / "unreal"
    ue_dir.mkdir(parents=True, exist_ok=True)

    # 1. actors.tsv (world positions in UE cm, rotations in deg, scales in UE axes)
    actor_lines = ["name\tkind\tmesh_glb\tlook\tsurface_mode\tpattern_carrier\tpattern_texture\tx_cm\ty_cm\tz_cm\tyaw_deg\tsx_ue\tsy_ue\tsz_ue\tcasts\tinstance_file"]
    for obj in export_data["objects"]:
        ue_pos = rendom_to_unreal_cm(obj["world_origin"])
        # RENDOM +yaw is CCW around +Z (RH); in UE LH (+X fwd, +Y right, +Z up), +Yaw is CW around +Z -> negate!
        ue_yaw = -float(obj.get("yaw", 0.0))
        sc = obj["scale"]
        actor_lines.append(
            f"{obj['name']}\t{obj['kind']}\t{obj.get('mesh_glb') or ''}\t{obj['look']}\t"
            f"{obj.get('surface_mode', 'assumed')}\t{obj.get('pattern_carrier', 'none')}\t{obj.get('pattern_texture') or ''}\t"
            f"{ue_pos[0]:.4f}\t{ue_pos[1]:.4f}\t{ue_pos[2]:.4f}\t{ue_yaw:.4f}\t"
            f"{sc[1]:.6f}\t{sc[0]:.6f}\t{sc[2]:.6f}\t{int(obj.get('casts', True))}\t{obj.get('instance_tsv') or ''}"
        )
    (ue_dir / "actors.tsv").write_text("\n".join(actor_lines) + "\n", encoding="utf-8")

    # 2. camera.tsv
    cam_lines = ["frame\ttick\ttime_s\tx_cm\ty_cm\tz_cm\tpitch_deg\tyaw_deg\troll_deg\tvfov_deg\twidth\theight\tshift_x\tshift_y"]
    w, h = export_data["frame"]
    for fr in export_data["frames"]:
        c = fr["camera"]
        ue_p = rendom_to_unreal_cm(c["pos"])
        rot = unreal_rotator_from_forward(rendom_dir_to_unreal(c["axes"]["forward"]))
        cam_lines.append(
            f"{fr['frame']}\t{fr['tick']}\t{fr['time_s']:.6f}\t"
            f"{ue_p[0]:.4f}\t{ue_p[1]:.4f}\t{ue_p[2]:.4f}\t"
            f"{rot['pitch']:.4f}\t{rot['yaw']:.4f}\t{rot['roll']:.4f}\t"
            f"{c['vfov']:.4f}\t{w}\t{h}\t{c['shift'][0]:.6f}\t{c['shift'][1]:.6f}"
        )
    (ue_dir / "camera.tsv").write_text("\n".join(cam_lines) + "\n", encoding="utf-8")

    # 3. lights.tsv (first exported frame)
    light_lines = ["name\tkind\tx_cm\ty_cm\tz_cm\tpitch_deg\tyaw_deg\tr\tg\tb\tintensity\tunit\tradius_cm\touter_deg\tinner_deg"]
    for l in export_data["frames"][0]["lights"]:
        ue = l["unreal"]
        p = ue["location_cm"]
        rot = ue["rotation_deg"]
        col = ue["color"]
        light_lines.append(
            f"{l['name']}\t{l['kind']}\t{p[0]:.4f}\t{p[1]:.4f}\t{p[2]:.4f}\t"
            f"{rot['pitch']:.4f}\t{rot['yaw']:.4f}\t{col[0]:.5f}\t{col[1]:.5f}\t{col[2]:.5f}\t"
            f"{ue['intensity']:.5f}\t{ue['unit']}\t{ue['source_radius_cm']:.3f}\t"
            f"{ue['outer_cone_deg']:.3f}\t{ue['inner_cone_deg']:.3f}"
        )
    (ue_dir / "lights.tsv").write_text("\n".join(light_lines) + "\n", encoding="utf-8")

    # 4. Copy tones.tsv & write verify_points.tsv
    shutil.copy2(out_dir / "tones.tsv", ue_dir / "tones.tsv")
    vp_lines = ["id\tkind\tlabel\trendom_x\trendom_y\trendom_z\tue_x_cm\tue_y_cm\tue_z_cm\tsx\tsy\tdepth_m"]
    for pt in verify_points:
        r = pt["rendom_world"]
        u = pt["unreal_cm"]
        sc = pt.get("rendom_screen") or {"sx": float("nan"), "sy": float("nan"), "depth": float("nan")}
        vp_lines.append(
            f"{pt['id']}\t{pt['kind']}\t{pt['label']}\t{r[0]:.5f}\t{r[1]:.5f}\t{r[2]:.5f}\t"
            f"{u[0]:.4f}\t{u[1]:.4f}\t{u[2]:.4f}\t{sc['sx']:.6f}\t{sc['sy']:.6f}\t{sc['depth']:.5f}"
        )
    (ue_dir / "verify_points.tsv").write_text("\n".join(vp_lines) + "\n", encoding="utf-8")

    # 5. Step-by-step README.md
    scene_name = export_data["scene_name"]
    readme = f"""# Building `{scene_name}` in Unreal Engine 5

This folder is self-contained with relative paths back to `../meshes/` and `../instances/`.
No Unreal Engine files or plugins are bundled; everything below uses built-in Unreal Engine 5.4/5.5+ features.

## 1. Coordinate & unit contract

- **RENDOM:** right-handed, Z-up, `+X` right, `+Y` forward, `+Z` up, **metres**.
- **Unreal Engine:** left-handed, Z-up, `+X` forward, `+Y` right, `+Z` up, **centimetres**.
- **Exact conversion:** `(x_ue, y_ue, z_cm) = (y_rendom * 100, x_rendom * 100, z_rendom * 100)`, `Yaw_ue = -yaw_rendom`.
- Every actor in `actors.tsv`, camera in `camera.tsv`, light in `lights.tsv`, and reference point in `verify_points.tsv` is already converted to Unreal centimetres and degrees.

## 2. Create a clean level (Lumen off for flat-tone parity, manual exposure)

1. Create a **Blank** project (no Starter Content) and an **Empty Level** (`File -> New Level -> Empty Level`).
2. Add a **PostProcessVolume** with `Infinite Extent (Unbound) = True`:
   - `Exposure -> Metering Mode = Manual`, `Exposure Compensation = 0.0`, `Apply Physical Camera Exposure = False` (or `Min/Max EV100 = 0.0`).
   - `Global Illumination -> Method = None` (matching RENDOM `bounces = 0` flat-tone mode; enable `Lumen` only for bounced PBR scenes).
   - `Reflections -> Method = None` for flat-tone mode.
   - `Bloom -> Intensity = 0.0` (unless matching `picture.finish.bloom`), `Vignette Intensity = 0.0`.
3. Set project anti-aliasing to **TSR** or **MSAA** as measured, and render resolution to **`{w}x{h}`** (Movie Render Queue / Console `r.SetRes {w}x{h}w`).

## 3. Import meshes (`../meshes/*.glb`)

1. Enable built-in **glTF Importer** (`Interchange` glTF is enabled by default in UE 5.4+).
2. Import all `.glb` files listed in `actors.tsv` into `/Game/Compare/{scene_name}/Meshes/` with:
   - `Import Uniform Scale = 1.0` (UE's glTF importer converts metres to cm automatically).
   - `Combine Meshes = True`, `Import Vertex Colors = Replace` (keeps `COLOR_0` from baked meshes/pieces).
   - For moving forms (`kind = mesh_sequence`), import each `*_fNNNNN.glb` and swap visibility per frame in Sequencer.
3. Place each actor from `actors.tsv` at `(x_cm, y_cm, z_cm)` with rotation `(0, 0, yaw_deg)` and scale `(sx, sy, sz)`. Set `Cast Shadow` from `casts`.
4. For `kind = copies` rows, create one **InstancedStaticMeshComponent (ISM / HISM)** per model body and add every transform from `../instances/<object>.tsv` (already in world coordinates; convert each row with `(y*100, x*100, z*100)`).

## 4. Camera (`camera.tsv`)

1. Spawn a **CineCameraActor** (`RendomCamera`).
2. Set `Filmback -> Sensor Height = 24.0 mm`, `Sensor Width = {24.0 * w / h:.4f} mm` (exact `{w}:{h}` aspect).
3. Set `Current Focal Length = 24.0 / (2 * tan(radians(vfov_deg) / 2))` mm (`{24.0 / (2.0 * math.tan(math.radians(export_data['frames'][0]['camera']['vfov']) * 0.5)):.4f} mm` on frame `{export_data['frames'][0]['frame']}`).
4. Set location `(x_cm, y_cm, z_cm)` and rotation `(Roll=0, Pitch=pitch_deg, Yaw=yaw_deg)` from `camera.tsv`. Keyframe per row when multiple frames are present.

## 5. Lights, Sky & Fog (`lights.tsv`)

1. For `light.key` / `light.rim`: add a **DirectionalLight** (`Mobility = Movable`), set `Rotation = (0, pitch_deg, yaw_deg)`, `Light Color = (r, g, b)`, `Intensity = intensity` Lux, `Source Angle = outer_deg` (half-angle), `Cast Shadows = True` (use Virtual Shadow Maps or Ray Traced Shadows).
2. For `light.small`: add a **PointLight**, set `Location = (x_cm, y_cm, z_cm)`, `Intensity Units = Candelas`, `Intensity = intensity`, `Source Radius = radius_cm`.
3. For `light.spot`: add a **SpotLight**, set `Location`, `Rotation`, `Intensity Units = Candelas`, `Outer Cone Angle = outer_deg`, `Inner Cone Angle = inner_deg`, `Source Radius = radius_cm`.
4. For `light.sky` / `air.fog`: add a **SkyLight** (if `fill > 0`) and **ExponentialHeightFog** (`Fog Density = haze`, `Fog Inscattering Color = colour`) from `../scene_export.json`.

## 6. Flat tones & outlines (`tones.tsv`)

1. Assign each actor a **Material Instance** with pure-white diffuse `BaseColor = (1, 1, 1)`, `Roughness = 1.0`, `Specular = 0.0`, and a unique **CustomDepth Stencil Value** (`1..N` matching the row index of `look` in `tones.tsv`; enable `Project Settings -> Rendering -> Custom Depth-Stencil Pass = Enabled with Stencil`).
2. Create one **Post-Process Material** (`Material Domain = Post Process`, `Blendable Location = Before Tonemapping`) and attach it to the unbound `PostProcessVolume`:
   - Read direct lighting irradiance `L = Luminance(SceneTexture:PostProcessInput0)` (since `BaseColor = 1` and GI is off, `PostProcessInput0` holds exact shadowed direct light).
   - Read `Stencil = SceneTexture:CustomStencil` to select the look's row in `tones.tsv` (encode the `N x 8` step colours & edges as a small nearest-filtered lookup texture or `Switch` per look).
   - Step `L` against the look's `edge` thresholds (`L >= edge_k`) to pick the exact linear RGB band colour.
   - Compute 1 px outlines matching RENDOM (`clay.slang`): sample 4-connected `SceneDepth`, `WorldNormal`, and `CustomStencil`; darken by `1 - outline_dark` (`{export_data['outline']['line_dark']}`) on stencil change, depth jump (`> 6 * pixel_step`), or normal dot `< {export_data['outline']['normal_dot']}`.

## 7. Automated build (once Unreal is installed)

Run inside Unreal Editor's Python console (Tools -> Execute Python Script):

```
unreal/build_unreal.py
```

Then check the 20 world & projected positions against `verify_points.tsv`.
"""
    (ue_dir / "README.md").write_text(readme, encoding="utf-8")

    # 6. Ready-to-run Unreal Editor Python builder (only imports `unreal` when run inside UE!)
    ue_script = '''"""Unreal Editor Python builder for a RENDOM compare export folder.

Run inside Unreal Editor (UE 5.4/5.5+ with Python Editor Script Plugin enabled):
    py "<export_dir>/unreal/build_unreal.py"
"""

from __future__ import annotations

import json
import math
from pathlib import Path


def build_level() -> None:
    import unreal  # type: ignore[import-not-found]

    ue_dir = Path(__file__).resolve().parent
    export_dir = ue_dir.parent
    data = json.loads((export_dir / "scene_export.json").read_text(encoding="utf-8"))
    scene_name = data["scene_name"]
    dest_root = f"/Game/Compare/{scene_name}"

    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    editor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)

    def import_glb(rel_path: str, sub: str) -> unreal.StaticMesh | None:
        src = str((export_dir / rel_path).resolve())
        dest_path = f"{dest_root}/{sub}"
        task = unreal.AssetImportTask()
        task.filename = src
        task.destination_path = dest_path
        task.automated = True
        task.replace_existing = True
        task.save = False
        asset_tools.import_asset_tasks([task])
        for obj_path in task.imported_object_paths:
            asset = unreal.EditorAssetLibrary.load_asset(obj_path)
            if isinstance(asset, unreal.StaticMesh):
                return asset
        return None

    stencil_by_look = {row["look"]: i + 1 for i, row in enumerate(data.get("tones", []))}
    imported: dict[str, unreal.StaticMesh | None] = {}
    for obj in data["objects"]:
        glb = obj.get("mesh_glb")
        if glb and glb not in imported:
            imported[glb] = import_glb(glb, "Meshes")
        if obj["kind"] in ("mesh", "mesh_sequence", "solid", "plane", "pieces", "field_proxy"):
            sm = imported.get(glb)
            if sm is None:
                continue
            r = obj["world_origin"]
            loc = unreal.Vector(r[1] * 100.0, r[0] * 100.0, r[2] * 100.0)
            rot = unreal.Rotator(0.0, 0.0, -float(obj.get("yaw", 0.0)))
            actor = editor_sub.spawn_actor_from_class(unreal.StaticMeshActor, loc, rot)
            actor.set_actor_label(obj["name"])
            comp = actor.static_mesh_component
            comp.set_static_mesh(sm)
            sc = obj["scale"]
            actor.set_actor_scale3d(unreal.Vector(sc[1], sc[0], sc[2]))
            comp.set_cast_shadow(bool(obj.get("casts", True)))
            stencil = stencil_by_look.get(obj.get("look", ""), 0)
            if stencil > 0:
                comp.set_render_custom_depth(True)
                comp.set_custom_depth_stencil_value(stencil)
        elif obj["kind"] == "copies" and obj.get("instance_json"):
            inst_data = json.loads((export_dir / obj["instance_json"]).read_text(encoding="utf-8"))
            models = data.get("models", {})
            of_list = inst_data.get("of", [])
            rows = inst_data.get("instances", [])
            for m_idx, m_name in enumerate(of_list):
                bodies = models.get(m_name, [])
                for b in bodies:
                    bglb = b.get("mesh_glb")
                    if bglb and bglb not in imported:
                        imported[bglb] = import_glb(bglb, "Models")
                    sm = imported.get(bglb)
                    if sm is None:
                        continue
                    holder = editor_sub.spawn_actor_from_class(
                        unreal.Actor, unreal.Vector(0.0, 0.0, 0.0), unreal.Rotator(0.0, 0.0, 0.0)
                    )
                    holder.set_actor_label(f"{obj['name']}_{m_name}_{b['name']}")
                    ism = unreal.InstancedStaticMeshComponent(holder)
                    ism.set_static_mesh(sm)
                    ism.set_cast_shadow(bool(b.get("casts", True)))
                    stencil = stencil_by_look.get(b.get("look", obj.get("look", "")), 0)
                    if stencil > 0:
                        ism.set_render_custom_depth(True)
                        ism.set_custom_depth_stencil_value(stencil)
                    for row in rows:
                        if row["variant"] % max(len(of_list), 1) != m_idx:
                            continue
                        p = row["pos"]
                        sc = float(row["scale"])
                        bsc = b["scale"]
                        t = unreal.Transform(
                            unreal.Vector(p[1] * 100.0, p[0] * 100.0, p[2] * 100.0),
                            unreal.Rotator(0.0, 0.0, 0.0),
                            unreal.Vector(bsc[1] * sc, bsc[0] * sc, bsc[2] * sc),
                        )
                        ism.add_instance_world_space(t)

    # Camera (first frame)
    fr0 = data["frames"][0]
    cam = fr0["camera"]
    w, h = data["frame"]
    cp = cam["pos"]
    cf = cam["axes"]["forward"]
    cam_loc = unreal.Vector(cp[1] * 100.0, cp[0] * 100.0, cp[2] * 100.0)
    yaw = math.degrees(math.atan2(cf[0], cf[1]))
    pitch = math.degrees(math.atan2(cf[2], math.hypot(cf[0], cf[1])))
    cam_actor = editor_sub.spawn_actor_from_class(unreal.CineCameraActor, cam_loc, unreal.Rotator(0.0, pitch, yaw))
    cam_actor.set_actor_label("RendomCamera")
    cc = cam_actor.get_cine_camera_component()
    cc.filmback.sensor_height = 24.0
    cc.filmback.sensor_width = 24.0 * w / h
    cc.current_focal_length = 24.0 / (2.0 * math.tan(math.radians(cam["vfov"]) * 0.5))

    # Lights (first frame)
    for l in fr0["lights"]:
        ue = l["unreal"]
        loc = unreal.Vector(*ue["location_cm"])
        rot = unreal.Rotator(0.0, ue["rotation_deg"]["pitch"], ue["rotation_deg"]["yaw"])
        col = unreal.LinearColor(ue["color"][0], ue["color"][1], ue["color"][2], 1.0)
        if l["kind"] in ("light.key", "light.rim"):
            a = editor_sub.spawn_actor_from_class(unreal.DirectionalLight, loc, rot)
            a.set_actor_label(l["name"])
            lc = a.light_component
            lc.set_intensity(ue["intensity"])
            lc.set_light_color(col)
            lc.set_light_source_angle(ue["outer_cone_deg"])
        elif l["kind"] == "light.small":
            a = editor_sub.spawn_actor_from_class(unreal.PointLight, loc, rot)
            a.set_actor_label(l["name"])
            lc = a.light_component
            lc.set_intensity_units(unreal.LightUnits.CANDELAS)
            lc.set_intensity(ue["intensity"])
            lc.set_light_color(col)
            lc.set_source_radius(ue["source_radius_cm"])
        elif l["kind"] == "light.spot":
            a = editor_sub.spawn_actor_from_class(unreal.SpotLight, loc, rot)
            a.set_actor_label(l["name"])
            lc = a.light_component
            lc.set_intensity_units(unreal.LightUnits.CANDELAS)
            lc.set_intensity(ue["intensity"])
            lc.set_light_color(col)
            lc.set_outer_cone_angle(ue["outer_cone_deg"])
            lc.set_inner_cone_angle(ue["inner_cone_deg"])
            lc.set_source_radius(ue["source_radius_cm"])

    unreal.log(f"Built RENDOM compare scene {scene_name!r} from {export_dir}")


if __name__ == "__main__":
    build_level()
'''
    (ue_dir / "build_unreal.py").write_text(ue_script, encoding="utf-8")


# ---------------------------------------------------------------------------
# Light conversion helper (RENDOM -> Blender & Unreal)
# ---------------------------------------------------------------------------

def convert_light(name: str, kind: str, vals: dict[str, Any]) -> dict[str, Any]:
    raw_col = [float(x) for x in vals.get("colour", [1.0, 1.0, 1.0])[:3]]
    strength = float(vals.get("strength", 1.0))
    peak = max(raw_col[0], raw_col[1], raw_col[2], 1.0)
    norm_col = [c / peak for c in raw_col]
    eff_strength = strength * peak

    if kind in ("light.key", "light.rim"):
        to_light = v_norm([float(x) for x in vals.get("direction", [0.0, 0.0, 1.0])])
        ray_dir = v_scale(to_light, -1.0)
        size_deg = float(vals.get("size", 2.5))
        return {
            "name": name,
            "kind": kind,
            "strength": strength,
            "colour": raw_col,
            "direction_to_light": to_light,
            "ray_direction": ray_dir,
            "size_deg": size_deg,
            "shape": float(vals.get("shape", 0.0)),
            "draw": float(vals.get("draw", 0.0)),
            "edges": float(vals.get("edges", 0.0)),
            "blender": {
                "type": "SUN",
                "location": [0.0, 0.0, 10.0],
                "ray_direction": ray_dir,
                "color": norm_col,
                "energy": math.pi * eff_strength,
                "angle_rad": math.radians(size_deg),
            },
            "unreal": {
                "location_cm": [0.0, 0.0, 1000.0],
                "rotation_deg": unreal_rotator_from_forward(rendom_dir_to_unreal(ray_dir)),
                "color": norm_col,
                "intensity": math.pi * eff_strength,
                "unit": "lux",
                "source_radius_cm": 0.0,
                "outer_cone_deg": 0.5 * size_deg,
                "inner_cone_deg": 0.0,
            },
        }

    if kind == "light.small":
        place = [float(x) for x in vals.get("place", [0.0, 0.0, 1.0])]
        radius = float(vals.get("size", 0.05))
        return {
            "name": name,
            "kind": kind,
            "strength": strength,
            "colour": raw_col,
            "place": place,
            "size_m": radius,
            "blender": {
                "type": "POINT",
                "location": place,
                "ray_direction": [0.0, 0.0, -1.0],
                "color": norm_col,
                "energy": 4.0 * math.pi * math.pi * eff_strength,
                "shadow_soft_size": radius,
            },
            "unreal": {
                "location_cm": rendom_to_unreal_cm(place),
                "rotation_deg": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
                "color": norm_col,
                "intensity": math.pi * eff_strength,
                "unit": "candelas",
                "source_radius_cm": radius * 100.0,
                "outer_cone_deg": 0.0,
                "inner_cone_deg": 0.0,
            },
        }

    # light.spot
    place = [float(x) for x in vals.get("place", [0.0, -6.0, 8.0])]
    target = [float(x) for x in vals.get("target", [0.0, 0.0, 0.0])]
    axis = v_norm(v_sub(target, place))
    dist = max(v_len(v_sub(target, place)), 1e-3)
    angle_deg = float(vals.get("angle", 24.0))
    edge = float(vals.get("edge", 0.35))
    radius = float(vals.get("size", 0.10))
    return {
        "name": name,
        "kind": kind,
        "strength": strength,
        "colour": raw_col,
        "place": place,
        "target": target,
        "ray_direction": axis,
        "angle_deg": angle_deg,
        "edge": edge,
        "size_m": radius,
        "blender": {
            "type": "SPOT",
            "location": place,
            "ray_direction": axis,
            "color": norm_col,
            "energy": 4.0 * math.pi * math.pi * eff_strength * dist * dist,
            "spot_size_rad": math.radians(angle_deg),
            "spot_blend": edge,
            "shadow_soft_size": radius,
        },
        "unreal": {
            "location_cm": rendom_to_unreal_cm(place),
            "rotation_deg": unreal_rotator_from_forward(rendom_dir_to_unreal(axis)),
            "color": norm_col,
            "intensity": math.pi * eff_strength * dist * dist,
            "unit": "candelas",
            "source_radius_cm": radius * 100.0,
            "outer_cone_deg": 0.5 * angle_deg,
            "inner_cone_deg": 0.5 * angle_deg * (1.0 - edge),
        },
    }


# ---------------------------------------------------------------------------
# 20-point verification table builder
# ---------------------------------------------------------------------------

def build_verify_points(
    export_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Builds exactly 20 concrete reference points covering camera, lamps, objects & instances."""
    fr0 = export_data["frames"][0]
    cam = fr0["camera"]
    w, h = export_data["frame"]
    aspect = w / float(h)

    points: list[dict[str, Any]] = []

    def add_point(kind: str, label: str, world: list[float], extra: dict[str, Any] | None = None) -> None:
        pt: dict[str, Any] = {
            "id": len(points),
            "kind": kind,
            "label": label,
            "rendom_world": [float(x) for x in world],
            "unreal_cm": rendom_to_unreal_cm(world),
            "rendom_screen": camera_screen(cam["pos"], cam["target"], cam["vfov"], cam["shift"], aspect, world),
        }
        if extra:
            pt.update(extra)
        points.append(pt)

    # 1-2. Camera pos & target
    add_point("camera_pos", "camera.pos", cam["pos"])
    add_point("camera_target", "camera.target", cam["target"])

    # 3+. Lamps (up to 4)
    for l in fr0["lights"][:4]:
        if l["kind"] in ("light.small", "light.spot"):
            add_point("light_place", f"light.{l['name']}", l["place"], {"light_name": l["name"]})
        else:
            # Point 10 m along ray direction from origin for directional light check
            add_point(
                "light_dir",
                f"light.{l['name']}.dir",
                l["ray_direction"],
                {"light_name": l["name"]},
            )

    # 7+. Exported mesh/solid/plane/pieces objects (centers and corners)
    for obj in export_data["objects"]:
        if len(points) >= 16:
            break
        if obj["kind"] in ("mesh", "mesh_sequence", "solid", "plane", "pieces"):
            add_point("object_center", f"obj.{obj['name']}.center", obj["world_center"], {"object_name": obj["name"]})
            if len(points) < 16 and obj.get("world_bounds"):
                b0, b1 = obj["world_bounds"]
                add_point("object_corner", f"obj.{obj['name']}.max", b1, {"object_name": obj["name"]})

    # Instances from copies if present
    for obj in export_data["objects"]:
        if len(points) >= 18:
            break
        if obj["kind"] == "copies" and obj.get("sample_points"):
            for idx, sp in enumerate(obj["sample_points"][:2]):
                if len(points) >= 18:
                    break
                add_point("copy_instance", f"copy.{obj['name']}[{idx}]", sp, {"object_name": obj["name"]})

    # Fill up to 20 with camera frustum ray samples (guaranteed in front of camera for exact projection check)
    right, fwd, up = camera_axes(cam["pos"], cam["target"])
    half_h = math.tan(math.radians(cam["vfov"]) * 0.5)
    grid = [
        (0.25, 0.25, 5.0),
        (0.75, 0.25, 8.0),
        (0.25, 0.75, 12.0),
        (0.75, 0.75, 16.0),
        (0.50, 0.35, 10.0),
        (0.35, 0.65, 6.0),
        (0.65, 0.50, 14.0),
        (0.20, 0.80, 9.0),
        (0.80, 0.20, 11.0),
        (0.50, 0.50, 20.0),
        (0.40, 0.40, 4.0),
        (0.60, 0.60, 7.0),
        (0.30, 0.50, 15.0),
        (0.70, 0.50, 18.0),
        (0.50, 0.20, 13.0),
        (0.50, 0.80, 17.0),
    ]
    g_i = 0
    while len(points) < 20 and g_i < len(grid):
        sx, sy, depth = grid[g_i]
        g_i += 1
        rx = (2.0 * sx - 1.0) * half_h * aspect + 2.0 * half_h * cam["shift"][0]
        ry = (1.0 - 2.0 * sy) * half_h + 2.0 * half_h * cam["shift"][1]
        p = v_add(cam["pos"], v_scale(v_add(fwd, v_add(v_scale(right, rx), v_scale(up, ry))), depth))
        add_point("frustum_probe", f"frustum.{g_i}", p)

    return points[:20]


# ---------------------------------------------------------------------------
# Main export driver
# ---------------------------------------------------------------------------

def parse_frame_list(
    scene: dict[str, Any],
    time_info: dict[str, Any],
    at_arg: str | None,
    frames_arg: str | None,
) -> list[int]:
    rate = time_info["rate"]
    strikes = time_info["strikes"]
    if frames_arg:
        a_s, b_s = frames_arg.split("..", 1)
        a = int(a_s.strip().rstrip("f"))
        b = int(b_s.strip().rstrip("f"))
        return list(range(a, b + 1))
    if at_arg:
        out: list[int] = []
        for tok in at_arg.split(","):
            t = resolve_when(tok.strip(), strikes, rate)
            out.append(tick_to_frame(t, rate))
        return out
    # Default: first frame of the first shot
    t0 = resolve_when(scene["shots"][0]["from"], strikes, rate)
    return [tick_to_frame(t0, rate)]


def export_scene(
    scene_path: Path,
    out_dir: Path,
    *,
    time_path: Path | None = None,
    at_arg: str | None = None,
    frames_arg: str | None = None,
    include_field_proxies: bool = True,
) -> dict[str, Any]:
    scene_path = scene_path.resolve()
    scene_folder = scene_path.parent
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    time_info = load_time_file(scene_path, time_path, scene)
    rate = time_info["rate"]
    strikes = time_info["strikes"]

    frames_idx = parse_frame_list(scene, time_info, at_arg, frames_arg)
    ticks = [frame_to_tick(f, rate) for f in frames_idx]

    out_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir = out_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    instances_dir = out_dir / "instances"

    wrote_unit_box = False
    wrote_unit_plane = False

    def ensure_unit_box() -> str:
        nonlocal wrote_unit_box
        rel = "meshes/_unit_box.glb"
        if not wrote_unit_box:
            (out_dir / rel).write_bytes(unit_box_glb())
            wrote_unit_box = True
        return rel

    def ensure_unit_plane() -> str:
        nonlocal wrote_unit_plane
        rel = "meshes/_unit_plane.glb"
        if not wrote_unit_plane:
            (out_dir / rel).write_bytes(unit_plane_glb())
            wrote_unit_plane = True
        return rel

    copied_meshes: dict[str, tuple[str, dict[str, Any]]] = {}

    def export_glb_asset(rel_src: str, dest_name: str) -> tuple[str, dict[str, Any]]:
        if rel_src in copied_meshes:
            return copied_meshes[rel_src]
        src = scene_folder / rel_src
        info = inspect_glb_bounds_and_moments(src)
        dest_rel = f"meshes/{dest_name}"
        dest_abs = out_dir / dest_rel
        dest_abs.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest_abs)
        copied_meshes[rel_src] = (dest_rel, info)
        return dest_rel, info

    # 1. Export models (for Build::Copies)
    exported_models: dict[str, list[dict[str, Any]]] = {}
    for model_name, bodies in scene.get("models", {}).items():
        body_entries: list[dict[str, Any]] = []
        for body in bodies:
            bname = body["name"]
            build = body.get("build", {"kind": "solid"})
            bkind = build.get("kind", "solid")
            at = [float(x) for x in body["at"]]
            sz = [float(x) for x in body["size"]]
            yaw = float(body.get("yaw", 0.0))
            if bkind == "mesh":
                rel_glb, info = export_glb_asset(build["file"], f"models/{model_name}_{bname}.glb")
                mesh_scale = [sz[i] / info["size"][i] for i in range(3)]
                bq = quat_from_yaw_deg(yaw)
                b_origin = v_sub(at, quat_rotate(bq, v_mul(info["center"], mesh_scale)))
                body_entries.append({
                    "name": bname,
                    "kind": "mesh",
                    "look": body.get("look", "mesh_colours"),
                    "mesh_glb": rel_glb,
                    "at": at,
                    "yaw": yaw,
                    "size": sz,
                    "mesh_center": info["center"],
                    "scale": mesh_scale,
                    "world_origin": b_origin,
                    "casts": bool(body.get("casts", True)),
                })
            elif bkind == "plane":
                rel_glb = ensure_unit_plane()
                top_b = [at[0], at[1], at[2] + 0.5 * sz[2]]
                body_entries.append({
                    "name": bname,
                    "kind": "plane",
                    "look": body.get("look", "mesh_colours"),
                    "mesh_glb": rel_glb,
                    "at": top_b,
                    "yaw": yaw,
                    "size": sz,
                    "mesh_center": [0.0, 0.0, 0.0],
                    "scale": [sz[0], sz[1], 1.0],
                    "world_origin": top_b,
                    "casts": bool(body.get("casts", True)),
                })
            else:
                rel_glb = ensure_unit_box()
                body_entries.append({
                    "name": bname,
                    "kind": "solid",
                    "look": body.get("look", "mesh_colours"),
                    "mesh_glb": rel_glb,
                    "at": at,
                    "yaw": yaw,
                    "size": sz,
                    "mesh_center": [0.0, 0.0, 0.0],
                    "scale": sz,
                    "world_origin": at,
                    "casts": bool(body.get("casts", True)),
                })
        exported_models[model_name] = body_entries

    # 2. Export scene objects
    exported_objects: list[dict[str, Any]] = []
    unbaked_fields: list[dict[str, Any]] = []

    for obj in scene.get("objects", []):
        name = obj["name"]
        build = obj.get("build", {"kind": "solid"})
        kind = build.get("kind", "solid")
        at = [float(x) for x in obj["at"]]
        sz = [float(x) for x in obj["size"]]
        yaw = float(obj.get("yaw", 0.0))
        look = obj.get("look", "mesh_colours")
        casts = bool(obj.get("casts", True))
        seen = obj.get("seen", "both")

        q = quat_from_yaw_deg(yaw)
        corners = [
            v_add(at, quat_rotate(q, [(((c >> i) & 1) - 0.5) * sz[i] for i in range(3)]))
            for c in range(8)
        ]
        wb_lo = [min(p[i] for p in corners) for i in range(3)]
        wb_hi = [max(p[i] for p in corners) for i in range(3)]

        if kind == "mesh":
            src_rel = build["file"]
            src_path = scene_folder / src_rel
            info = inspect_glb_bounds_and_moments(src_path)
            mesh_scale = [sz[i] / info["size"][i] for i in range(3)]
            # World origin of un-centered glTF local origin (0,0,0):
            # world(v) = at + rot(yaw) * ((v - mesh_center) * mesh_scale)
            #          = (at - rot(yaw) * (mesh_center * mesh_scale)) + rot(yaw) * (v * mesh_scale)
            world_origin = v_sub(at, quat_rotate(q, v_mul(info["center"], mesh_scale)))
            moment_ticks = [int(t) for t in build.get("ticks", info["ticks"])]
            if moment_ticks and len(info["mesh_nodes"]) == len(moment_ticks):
                frame_glbs: dict[str, str] = {}
                for f_idx, tick in zip(frames_idx, ticks):
                    # Active moment: last tick <= current tick (matches Meshes::at)
                    m_i = 0
                    for idx_m, mt in enumerate(moment_ticks):
                        if mt <= tick:
                            m_i = idx_m
                    rel_f = f"meshes/{name}_f{f_idx:05d}.glb"
                    (out_dir / rel_f).write_bytes(extract_single_node_glb(src_path, info["mesh_nodes"][m_i]))
                    frame_glbs[str(f_idx)] = rel_f
                # Compute frame-0 actual world AABB from the extracted frame-0 moment mesh
                f0_info = inspect_glb_bounds_and_moments(out_dir / frame_glbs[str(frames_idx[0])])
                f0_lo, f0_hi = f0_info["bounds"]
                f0_corners = [
                    v_add(
                        world_origin,
                        quat_rotate(
                            q,
                            v_mul(
                                [f0_hi[i] if (c >> i) & 1 else f0_lo[i] for i in range(3)],
                                mesh_scale,
                            ),
                        ),
                    )
                    for c in range(8)
                ]
                f0_wb_lo = [min(p[i] for p in f0_corners) for i in range(3)]
                f0_wb_hi = [max(p[i] for p in f0_corners) for i in range(3)]
                f0_center = [0.5 * (f0_wb_lo[i] + f0_wb_hi[i]) for i in range(3)]
                exported_objects.append({
                    "name": name,
                    "kind": "mesh_sequence",
                    "look": look,
                    "mesh_glb": frame_glbs[str(frames_idx[0])],
                    "frame_glbs": frame_glbs,
                    "at": at,
                    "yaw": yaw,
                    "size": sz,
                    "mesh_center": info["center"],
                    "scale": mesh_scale,
                    "world_origin": world_origin,
                    "world_center": f0_center,
                    "world_bounds": [f0_wb_lo, f0_wb_hi],
                    "casts": casts,
                    "seen": seen,
                })
            else:
                rel_glb, _ = export_glb_asset(src_rel, f"{name}.glb")
                exported_objects.append({
                    "name": name,
                    "kind": "mesh",
                    "look": look,
                    "mesh_glb": rel_glb,
                    "at": at,
                    "yaw": yaw,
                    "size": sz,
                    "mesh_center": info["center"],
                    "scale": mesh_scale,
                    "world_origin": world_origin,
                    "world_center": at,
                    "world_bounds": [wb_lo, wb_hi],
                    "casts": casts,
                    "seen": seen,
                })

        elif kind == "solid":
            rel_glb = ensure_unit_box()
            exported_objects.append({
                "name": name,
                "kind": "solid",
                "look": look,
                "mesh_glb": rel_glb,
                "at": at,
                "yaw": yaw,
                "size": sz,
                "mesh_center": [0.0, 0.0, 0.0],
                "scale": sz,
                "world_origin": at,
                "world_center": at,
                "world_bounds": [wb_lo, wb_hi],
                "casts": casts,
                "seen": seen,
            })

        elif kind == "plane":
            rel_glb = ensure_unit_plane()
            top = [at[0], at[1], at[2] + 0.5 * sz[2]]
            exported_objects.append({
                "name": name,
                "kind": "plane",
                "look": look,
                "mesh_glb": rel_glb,
                "at": top,
                "yaw": yaw,
                "size": sz,
                "mesh_center": [0.0, 0.0, 0.0],
                "scale": [sz[0], sz[1], 1.0],
                "world_origin": top,
                "world_center": top,
                "world_bounds": [[wb_lo[0], wb_lo[1], top[2]], [wb_hi[0], wb_hi[1], top[2]]],
                "casts": casts,
                "seen": seen,
            })

        elif kind == "pieces":
            cols, _shapes = load_table(build["table"], scene_folder)
            glb_bytes, meta = build_pieces_glb(name, obj, cols)
            rel_glb = f"meshes/{name}.glb"
            (out_dir / rel_glb).write_bytes(glb_bytes)
            exported_objects.append({
                "name": name,
                "kind": "pieces",
                "look": look,
                "mesh_glb": rel_glb,
                "piece_count": meta["piece_count"],
                "has_vertex_colours": meta["has_vertex_colours"],
                "at": meta["center"],
                "yaw": 0.0,
                "size": sz,
                "mesh_center": [0.0, 0.0, 0.0],
                "scale": [1.0, 1.0, 1.0],
            "world_origin": meta["center"],
            "world_center": [0.5 * (meta["world_bounds"][0][i] + meta["world_bounds"][1][i]) for i in range(3)],
            "world_bounds": meta["world_bounds"],
                "casts": casts,
                "seen": seen,
            })

        elif kind == "copies":
            instances_dir.mkdir(parents=True, exist_ok=True)
            cols, _ = load_table(build["table"], scene_folder)
            places = cols.get("rest_place", ("vec3", []))[1]
            turns = cols.get("rest_turn", ("turn", []))[1]
            variants = cols.get("variant", ("u32", []))[1]
            scales = cols.get("scale", ("f32", []))[1]
            leans = cols.get("lean", ("vec3", []))[1]
            colours_c = cols.get("colour", ("vec3", []))[1]
            of_models = list(build.get("of", []))
            has_yaw = yaw != 0.0

            inst_rows: list[dict[str, Any]] = []
            tsv_lines = ["variant\tx\ty\tz\tqx\tqy\tqz\tqw\tscale\tlean_x\tlean_y\tr\tg\tb"]
            sample_points: list[list[float]] = []
            for r in range(len(places)):
                rp = [float(x) for x in places[r]]
                wp = v_add(at, quat_rotate(q, rp) if has_yaw else rp)
                rt = [float(x) for x in turns[r]] if r < len(turns) else [0.0, 0.0, 0.0, 1.0]
                wt = quat_mul(q, rt) if has_yaw else rt
                var = int(variants[r]) if r < len(variants) else 0
                sc = float(scales[r]) if r < len(scales) else 1.0
                if r < len(leans):
                    rl = [float(leans[r][0]), float(leans[r][1]), 0.0]
                    wl = quat_rotate(q, rl) if has_yaw else rl
                    ln = [wl[0], wl[1]]
                else:
                    ln = [0.0, 0.0]
                col = [float(x) for x in colours_c[r]] if r < len(colours_c) else [1.0, 1.0, 1.0]
                inst_rows.append({
                    "variant": var,
                    "pos": wp,
                    "turn": wt,
                    "scale": sc,
                    "lean": ln,
                    "colour": col,
                })
                tsv_lines.append(
                    f"{var}\t{wp[0]:.5f}\t{wp[1]:.5f}\t{wp[2]:.5f}\t"
                    f"{wt[0]:.6f}\t{wt[1]:.6f}\t{wt[2]:.6f}\t{wt[3]:.6f}\t"
                    f"{sc:.5f}\t{ln[0]:.5f}\t{ln[1]:.5f}\t{col[0]:.4f}\t{col[1]:.4f}\t{col[2]:.4f}"
                )
                if len(sample_points) < 4:
                    sample_points.append(wp)

            inst_json_rel = f"instances/{name}.json"
            inst_tsv_rel = f"instances/{name}.tsv"
            (out_dir / inst_json_rel).write_text(json.dumps({"of": of_models, "instances": inst_rows}), encoding="utf-8")
            (out_dir / inst_tsv_rel).write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
            exported_objects.append({
                "name": name,
                "kind": "copies",
                "look": look,
                "of": of_models,
                "instance_count": len(inst_rows),
                "instance_json": inst_json_rel,
                "instance_tsv": inst_tsv_rel,
                "sample_points": sample_points,
                "at": at,
                "yaw": yaw,
                "size": sz,
                "scale": [1.0, 1.0, 1.0],
                "world_origin": at,
                "world_center": at,
                "world_bounds": [wb_lo, wb_hi],
                "casts": casts,
                "seen": seen,
            })

        elif kind == "field":
            entry = {
                "name": name,
                "shape": build.get("shape"),
                "look": look,
                "at": at,
                "yaw": yaw,
                "size": sz,
                "world_bounds": [wb_lo, wb_hi],
            }
            unbaked_fields.append(entry)
            if include_field_proxies:
                rel_glb = ensure_unit_box()
                exported_objects.append({
                    "name": name,
                    "kind": "field_proxy",
                    "look": look,
                    "mesh_glb": rel_glb,
                    "at": at,
                    "yaw": yaw,
                    "size": sz,
                    "mesh_center": [0.0, 0.0, 0.0],
                    "scale": sz,
                    "world_origin": at,
                    "world_center": at,
                    "world_bounds": [wb_lo, wb_hi],
                    "casts": False,
                    "seen": seen,
                })

    # 3. Export per-frame camera, lights, sky, fog
    exported_frames: list[dict[str, Any]] = []
    first_resolved_looks: dict[str, dict[str, Any]] = {}
    for f_idx, tick in zip(frames_idx, ticks):
        shot_name, cam = camera_at_tick(scene, strikes, rate, tick)
        right, fwd, up = camera_axes(cam["pos"], cam["target"])
        cam_full = {
            **cam,
            "axes": {"right": right, "forward": fwd, "up": up},
        }
        resolved: dict[str, dict[str, Any]] = {}
        lights: list[dict[str, Any]] = []
        sky: dict[str, Any] | None = None
        fog: dict[str, Any] | None = None
        finish: dict[str, Any] = {}
        for lname, look in scene.get("looks", {}).items():
            vals = resolve_look_values(scene, lname, look, shot_name, strikes, rate, tick)
            resolved[lname] = vals
            lkind = look["kind"]
            if lkind in ("light.key", "light.rim", "light.small", "light.spot"):
                lights.append(convert_light(lname, lkind, vals))
            elif lkind == "light.sky":
                sky = {"name": lname, **vals}
            elif lkind == "air.fog":
                fog = {"name": lname, **vals}
            elif lkind == "picture.finish":
                finish = vals
        if not first_resolved_looks:
            first_resolved_looks = resolved
        exported_frames.append({
            "frame": f_idx,
            "tick": tick,
            "time_s": tick / float(TICKS_PER_SECOND),
            "shot": shot_name,
            "camera": cam_full,
            "lights": lights,
            "sky": sky,
            "fog": fog,
            "finish": finish,
        })

    # Keep lights that are active (strength > 0) on at least one exported frame so fade-ins keyframe cleanly
    active_lights = {
        l["name"]
        for fr in exported_frames
        for l in fr["lights"]
        if float(l.get("strength", 0.0)) > 0.0
    }
    for fr in exported_frames:
        fr["lights"] = [l for l in fr["lights"] if l["name"] in active_lights]

    # 4. Flat tones table
    tone_rows, outline = extract_flat_tones(scene, first_resolved_looks)
    write_tones_tsv(out_dir / "tones.tsv", tone_rows, outline)

    export_data: dict[str, Any] = {
        "schema": "rendom.compare_export/1",
        "scene_name": scene.get("name", scene_path.stem),
        "source_scene": str(scene_path),
        "frame": [int(scene["frame"][0]), int(scene["frame"][1])],
        "rate": rate,
        "frames": exported_frames,
        "models": exported_models,
        "objects": exported_objects,
        "unbaked_fields": unbaked_fields,
        "tones": tone_rows,
        "outline": outline,
        "unreal_status": "not_installed_awaiting_owner_approval",
    }

    verify_points = build_verify_points(export_data)
    export_data["verify_points"] = verify_points

    (out_dir / "scene_export.json").write_text(json.dumps(export_data, indent=2), encoding="utf-8")
    (out_dir / "verify_points.json").write_text(json.dumps(verify_points, indent=2), encoding="utf-8")
    write_unreal_folder(out_dir, export_data, verify_points)
    return export_data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a RENDOM scene to one portable folder for Blender and Unreal.")
    parser.add_argument("--scene", required=True, help="Path to RENDOM scene.json")
    parser.add_argument("--time", default=None, help="Optional clock.json / time.json path")
    parser.add_argument("--out", required=True, help="Output export folder")
    parser.add_argument("--at", default=None, help="Comma-separated moments (e.g. 0f,12f,24f or 12.0)")
    parser.add_argument("--frames", default=None, help="Inclusive frame range A..B (e.g. 0..23)")
    parser.add_argument("--no-proxies", action="store_true", help="Do not emit proxy boxes for unbaked Build::Field objects")
    parser.add_argument("--from-render", default=None, help="Optional finished RENDOM multi-part .exr (color/ids/depth) to measure real tones and bake mesh patterns")
    args = parser.parse_args(argv)

    data = export_scene(
        Path(args.scene),
        Path(args.out),
        time_path=Path(args.time) if args.time else None,
        at_arg=args.at,
        frames_arg=args.frames,
        include_field_proxies=not args.no_proxies,
    )
    measured = None
    if args.from_render:
        import measure_tones  # local sibling module

        measured = measure_tones.measure_export_tones(Path(args.out), render_path=Path(args.from_render))
    print(json.dumps({
        "ok": True,
        "scene_name": data["scene_name"],
        "out": str(Path(args.out).resolve()),
        "frames": len(data["frames"]),
        "objects": len(data["objects"]),
        "models": len(data["models"]),
        "unbaked_fields": len(data["unbaked_fields"]),
        "tones": len(data["tones"]),
        "verify_points": len(data["verify_points"]),
        "measured_looks": None if measured is None else measured["measured_looks"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
