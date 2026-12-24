#!/usr/bin/env python3
"""Generate the RENDOM tower scene, external table files, time file, and distance field shader.

Reads every layout value from the accepted plain-data tables in films/tower/:
  - stones.csv, panes.csv, core.csv, camera.csv, strikes.csv, rock.csv
Writes:
  - tower.scene.json         (< 150 lines; no stones inlined, references tables/<name>.<digest8>.json)
  - tables/<obj>.<hash8>.json (rendom.table/1, object-local coordinates, maker provenance + digest)
  - time.json                (24 fps, 5 s, tower.hit + all six strikes as dotted Names)
  - shaders/field.slang      (rising tower core SDF + rock profile SDF with ledges and cracks)

Boundary: pure Python 3.12 standard library only. Deterministic: running twice produces
byte-identical outputs.
Foreign code: none (100% original implementation for RENDOM).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

TICKS_PER_SECOND = 48_000
SCENE_SCHEMA = "rendom.scene/1"
TABLE_SCHEMA = "rendom.table/1"
ARRIVAL_POWER = 2.2
CAMERA_TOLERANCE_M = 0.0002  # 0.20 mm (< 0.25 mm contract tolerance)


def fnv1a_object_id(name: str) -> int:
    """Matches rendom_core::Name::object_id() (32-bit FNV-1a, clamped to >= 1)."""
    h = 0x811C9DC5
    for b in name.encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return max(1, h)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def quat_rotate(q: Tuple[float, float, float, float], v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Rotate vector v by unit quaternion q = [x, y, z, w]."""
    qx, qy, qz, qw = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def obb_bounds(
    items: Sequence[Tuple[Tuple[float, float, float], Tuple[float, float, float, float], Tuple[float, float, float]]]
) -> Tuple[List[float], List[float]]:
    """Compute world AABB middle (`at`) and full `size` over (center, quat, full_size) OBBs."""
    lo = [math.inf, math.inf, math.inf]
    hi = [-math.inf, -math.inf, -math.inf]
    for center, quat, size in items:
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    rx, ry, rz = quat_rotate(quat, (sx * hx, sy * hy, sz * hz))
                    wx, wy, wz = center[0] + rx, center[1] + ry, center[2] + rz
                    if wx < lo[0]:
                        lo[0] = wx
                    if wy < lo[1]:
                        lo[1] = wy
                    if wz < lo[2]:
                        lo[2] = wz
                    if wx > hi[0]:
                        hi[0] = wx
                    if wy > hi[1]:
                        hi[1] = wy
                    if wz > hi[2]:
                        hi[2] = wz
    at = [round(0.5 * (lo[i] + hi[i]), 6) for i in range(3)]
    size = [round(max(1e-4, hi[i] - lo[i]), 6) for i in range(3)]
    return at, size


def kelvin_to_linear_rgb(temp_k: float) -> List[float]:
    """Warm blackbody approximation in linear Rec.709 for window emission tints (2200..2600 K)."""
    if temp_k <= 0.0:
        return [0.008, 0.010, 0.014]
    t = max(1500.0, min(6500.0, temp_k)) / 100.0
    r = 1.0
    g = max(0.0, min(1.0, (99.4708025861 * math.log(t) - 161.1195681661) / 255.0))
    if t <= 19.0:
        b = 0.0
    else:
        b = max(0.0, min(1.0, (138.5177312231 * math.log(t - 10.0) - 305.0447927307) / 255.0))

    def srgb_to_lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return [round(srgb_to_lin(r), 5), round(srgb_to_lin(g), 5), round(srgb_to_lin(b), 5)]


def to_dotted_strike_name(raw: str) -> str:
    """Turn a CSV strike name into a valid lower-case dotted Name (`tower.<name>`)."""
    cleaned = "".join(c if (c.isascii() and (c.isalnum() or c in "_.")) else "_" for c in raw.strip().lower())
    parts = [p for p in cleaned.split(".") if p]
    valid_parts = []
    for p in parts:
        if not p[0].isalpha():
            p = "s_" + p
        valid_parts.append(p)
    joined = ".".join(valid_parts)
    if not joined.startswith("tower."):
        joined = f"tower.{joined}"
    return joined


def material_to_object_name(material: str) -> str:
    mapping = {
        "slate_plinth": "tower_plinth",
        "slate_wall": "tower_wall",
        "slate_roof": "tower_roof",
    }
    if material in mapping:
        return mapping[material]
    return f"tower_{material.replace('.', '_')}"


def pchip_eval(kt: Sequence[float], ky: Sequence[float], t: float) -> float:
    """Matches rendom_scene::state PCHIP monotone cubic Hermite evaluator."""
    n = len(kt)
    if t <= kt[0]:
        return ky[0]
    if t >= kt[-1]:
        return ky[-1]
    i = 0
    while i + 1 < n and kt[i + 1] <= t:
        i += 1
    if kt[i] == t:
        return ky[i]
    h = [kt[k + 1] - kt[k] for k in range(n - 1)]
    d = [(ky[k + 1] - ky[k]) / h[k] for k in range(n - 1)]

    def clamp_end(m: float, d0: float) -> float:
        if m * d0 <= 0.0:
            return 0.0
        if abs(m) > 3.0 * abs(d0):
            return 3.0 * d0
        return m

    def slope(k: int) -> float:
        if n == 2:
            return d[0]
        if k == 0:
            return clamp_end(((2.0 * h[0] + h[1]) * d[0] - h[0] * d[1]) / (h[0] + h[1]), d[0])
        if k == n - 1:
            return clamp_end(((2.0 * h[-1] + h[-2]) * d[-1] - h[-1] * d[-2]) / (h[-1] + h[-2]), d[-1])
        if d[k - 1] * d[k] <= 0.0:
            return 0.0
        w1 = 2.0 * h[k] + h[k - 1]
        w2 = h[k] + 2.0 * h[k - 1]
        return (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])

    u = (t - kt[i]) / h[i]
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    y = h00 * ky[i] + h10 * h[i] * slope(i) + h01 * ky[i + 1] + h11 * h[i] * slope(i + 1)
    return max(min(ky[i], ky[i + 1]), min(max(ky[i], ky[i + 1]), y))


def select_camera_keys(cam_rows: List[Dict[str, str]], fps: int) -> List[Dict[str, Any]]:
    """Select the sparsest PCHIP key subset that matches every camera.csv frame within 0.20 mm,
    plus one extrapolated tail key at film end so velocity stays smooth through the last shutter."""
    n = len(cam_rows)
    ts = [int(r["frame"]) / float(fps) for r in cam_rows]
    chans = [
        [float(r[c]) for r in cam_rows]
        for c in ("pos_x", "pos_y", "pos_z", "target_x", "target_y", "target_z", "vfov_deg")
    ]

    # Extrapolate one tail key at frame N (= film end) using 3-point quadratic extrapolation so
    # both velocity and curvature continue smoothly through the final frame's shutter.
    if n >= 3:
        ext_vals = [
            3.0 * chans[c][-1] - 3.0 * chans[c][-2] + chans[c][-3] for c in range(7)
        ]
    elif n == 2:
        ext_vals = [2.0 * chans[c][-1] - chans[c][-2] for c in range(7)]
    else:
        ext_vals = [chans[c][-1] for c in range(7)]
    t_end = round(n / float(fps), 9)

    chosen_idxs = list(range(n))
    for step in (12, 10, 8, 6, 5, 4, 3, 2, 1):
        idxs = sorted(set(list(range(0, n, step)) + [n - 1]))
        kt = [ts[k] for k in idxs] + [t_end]
        kchans = [[chans[c][k] for k in idxs] + [ext_vals[c]] for c in range(7)]
        max_pos_err = 0.0
        max_tgt_err = 0.0
        max_vfov_err = 0.0
        for f in range(n):
            t = ts[f]
            pe = math.sqrt(sum((pchip_eval(kt, kchans[c], t) - chans[c][f]) ** 2 for c in range(3)))
            te = math.sqrt(sum((pchip_eval(kt, kchans[c], t) - chans[c][f]) ** 2 for c in range(3, 6)))
            ve = abs(pchip_eval(kt, kchans[6], t) - chans[6][f])
            if pe > max_pos_err:
                max_pos_err = pe
            if te > max_tgt_err:
                max_tgt_err = te
            if ve > max_vfov_err:
                max_vfov_err = ve
        if max_pos_err < CAMERA_TOLERANCE_M and max_tgt_err < CAMERA_TOLERANCE_M and max_vfov_err < 1e-4:
            chosen_idxs = idxs
            break

    keys: List[Dict[str, Any]] = []
    for idx in chosen_idxs:
        r = cam_rows[idx]
        frame = int(r["frame"])
        pos = [round(float(r["pos_x"]), 6), round(float(r["pos_y"]), 6), round(float(r["pos_z"]), 6)]
        tgt = [round(float(r["target_x"]), 6), round(float(r["target_y"]), 6), round(float(r["target_z"]), 6)]
        vfov = round(float(r["vfov_deg"]), 6)
        focus = round(math.dist(pos, tgt), 4)
        at_s = round(frame / float(fps), 9)
        keys.append(
            {
                "at": at_s,
                "ease": "spline",
                "pos": pos,
                "target": tgt,
                "vfov": vfov,
                "focus": focus,
            }
        )

    if n >= 2:
        pos_ext = [round(ext_vals[c], 6) for c in range(3)]
        tgt_ext = [round(ext_vals[c], 6) for c in range(3, 6)]
        vfov_ext = round(ext_vals[6], 6)
        focus_ext = round(math.dist(pos_ext, tgt_ext), 4)
        keys.append(
            {
                "at": t_end,
                "ease": "spline",
                "pos": pos_ext,
                "target": tgt_ext,
                "vfov": vfov_ext,
                "focus": focus_ext,
            }
        )
    return keys


def compute_core_steps(
    stones: List[Dict[str, str]],
    core_rows: List[Dict[str, str]],
    last_arrive_tick: int,
) -> List[Tuple[int, float]]:
    """Compute a strictly conservative rising core clip height step table (tick, z_top_m).

    At every integer tick t:
      - Every stone with bottom Z < z_top(t) has ALREADY landed (arrive_tick <= t).
      - z_top(t) never exceeds the highest settled stone top nor core_z_max.
      - Before any stone settles, z_top(t) == core_z_min (hidden).
      - At/after last_arrive_tick, z_top(t) == core_z_max (full height, below spire tip).
    """
    core_z_min = min(float(r["z_bottom"]) for r in core_rows)
    core_z_max = max(float(r["z_top"]) for r in core_rows)

    # (arrive_tick, bottom_z, top_z) sorted by arrive_tick ascending
    stone_spans = sorted(
        (
            round(float(s["arrive_s"]) * TICKS_PER_SECOND),
            float(s["rest_z"]) - 0.5 * float(s["size_z"]),
            float(s["rest_z"]) + 0.5 * float(s["size_z"]),
        )
        for s in stones
    )
    n = len(stone_spans)
    # Suffix minimum of bottom_z for all stones at index >= k (unsettled when tick < stone_spans[k].tick)
    suffix_min_bot = [core_z_max] * (n + 1)
    for k in range(n - 1, -1, -1):
        suffix_min_bot[k] = min(stone_spans[k][1], suffix_min_bot[k + 1])

    steps: List[Tuple[int, float]] = [(0, round(core_z_min, 4))]
    max_settled_top = core_z_min
    last_emitted_z = core_z_min

    idx = 0
    while idx < n:
        tick = stone_spans[idx][0]
        while idx < n and stone_spans[idx][0] == tick:
            if stone_spans[idx][2] > max_settled_top:
                max_settled_top = stone_spans[idx][2]
            idx += 1
        if idx == n or tick >= last_arrive_tick:
            safe_z = core_z_max
        else:
            unsettled_bot = suffix_min_bot[idx]
            # Keep a small safety margin below the lowest unsettled stone so the core never peeks out
            candidate = min(core_z_max, min(unsettled_bot, max_settled_top) - 0.05)
            safe_z = max(core_z_min, candidate)
        safe_z = max(last_emitted_z, safe_z)
        if safe_z - last_emitted_z >= 0.05 or idx == n:
            z_rounded = round(min(safe_z, core_z_max), 4)
            # Round down slightly (never up!) before final arrival so rounding cannot exceed safe_z
            if idx < n and z_rounded > safe_z:
                z_rounded = math.floor(safe_z * 10000.0) / 10000.0
            if steps[-1][0] == tick:
                steps[-1] = (tick, z_rounded)
            else:
                steps.append((tick, z_rounded))
            last_emitted_z = z_rounded

    return steps


def write_table_file(
    tables_dir: Path,
    object_name: str,
    columns: Dict[str, Any],
    script_digest: str,
    parameters: Dict[str, Any],
) -> Dict[str, str]:
    """Write a deterministic rendom.table/1 JSON file named `<obj>.<digest8>.json` and return
    the scene reference `{"file": "tables/<obj>.<digest8>.json", "digest": "<sha256>"}`."""
    maker_payload = json.dumps(
        {"script": "make_tower.py", "script_digest": script_digest, "parameters": parameters},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    maker_digest = sha256_hex(maker_payload)

    table_doc = {
        "schema": TABLE_SCHEMA,
        "maker": {
            "script": "make_tower.py",
            "parameters": parameters,
            "digest": maker_digest,
        },
        "columns": columns,
    }
    text = json.dumps(table_doc, sort_keys=True, separators=(",", ":")) + "\n"
    raw = text.encode("utf-8")
    file_digest = sha256_hex(raw)
    short = file_digest[:8]
    filename = f"{object_name}.{short}.json"
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / filename).write_bytes(raw)
    return {"file": f"tables/{filename}", "digest": file_digest}


def generate_field_slang(
    core_rows: List[Dict[str, str]],
    core_steps: List[Tuple[int, float]],
    rock_rows: List[Dict[str, str]],
    core_object_id: int,
    rock_object_id: int,
) -> str:
    """Generate films/tower/shaders/field.slang from core.csv, stones.csv steps, and rock.csv."""
    core_cx = float(core_rows[0]["center_x"])
    core_cy = float(core_rows[0]["center_y"])
    core_z_min = min(float(r["z_bottom"]) for r in core_rows)

    # Sort rock profile top-to-bottom (descending z)
    rock_sorted = sorted(
        [(float(r["z_m"]), float(r["radius_m"])) for r in rock_rows],
        key=lambda item: item[0],
        reverse=True,
    )
    rock_z_top = rock_sorted[0][0]

    core_seg_lines = []
    for r in core_rows:
        core_seg_lines.append(
            f"    {{ {float(r['z_bottom']):.6f}, {float(r['z_top']):.6f}, "
            f"{float(r['r_bottom']):.6f}, {float(r['r_top']):.6f} }},"
        )

    step_lines = []
    for tick, z_val in core_steps:
        step_lines.append(f"    {{ {tick}, {z_val:.4f} }},")

    rock_seg_lines = []
    for i in range(len(rock_sorted) - 1):
        z_top, r_top = rock_sorted[i]
        z_bot, r_bot = rock_sorted[i + 1]
        rock_seg_lines.append(
            f"    {{ {z_bot:.6f}, {z_top:.6f}, {r_bot:.6f}, {r_top:.6f} }},"
        )

    return "\n".join(
        [
            "// Generated by films/tower/make_tower.py from core.csv, stones.csv and rock.csv.",
            "// Distance field for the proof tower: rising dark masonry core + rugged cliff rock.",
            "// Both SDFs are provably conservative (d <= true Euclidean distance everywhere).",
            "import film;",
            "",
            f"static const uint TOWER_CORE = 0x{core_object_id:08x}u;",
            f"static const uint ROCK = 0x{rock_object_id:08x}u;",
            "",
            f"static const float2 TOWER_AXIS = float2({core_cx:.6f}, {core_cy:.6f});",
            f"static const float CORE_Z_MIN = {core_z_min:.6f};",
            f"static const float ROCK_Z_TOP = {rock_z_top:.6f};",
            "",
            "struct FrustumSeg",
            "{",
            "    float z_bot;",
            "    float z_top;",
            "    float r_bot;",
            "    float r_top;",
            "};",
            "",
            "struct CoreStep",
            "{",
            "    int tick;",
            "    float z_clip;",
            "};",
            "",
            f"static const int CORE_SEG_COUNT = {len(core_seg_lines)};",
            "static const FrustumSeg CORE_SEGS[CORE_SEG_COUNT] = {",
            *core_seg_lines,
            "};",
            "",
            f"static const int CORE_STEP_COUNT = {len(step_lines)};",
            "static const CoreStep CORE_STEPS[CORE_STEP_COUNT] = {",
            *step_lines,
            "};",
            "",
            f"static const int ROCK_SEG_COUNT = {len(rock_seg_lines)};",
            "static const FrustumSeg ROCK_SEGS[ROCK_SEG_COUNT] = {",
            *rock_seg_lines,
            "};",
            "",
            "// Exact 2D distance from point p to segment a..b.",
            "float sd_seg2(float2 p, float2 a, float2 b)",
            "{",
            "    float2 pa = p - a;",
            "    float2 ba = b - a;",
            "    float t = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-12), 0.0, 1.0);",
            "    return length(pa - ba * t);",
            "}",
            "",
            "// Rising core top Z at tick: piecewise constant, never exceeds built wall.",
            "float core_top_at(int tick)",
            "{",
            "    float z_clip = CORE_STEPS[0].z_clip;",
            "    for (int i = 0; i < CORE_STEP_COUNT; ++i)",
            "    {",
            "        if (CORE_STEPS[i].tick <= tick)",
            "            z_clip = CORE_STEPS[i].z_clip;",
            "        else",
            "            break;",
            "    }",
            "    return z_clip;",
            "}",
            "",
            "// Exact signed distance to the rising multi-segment core profile (no internal seams).",
            "float sd_core(float3 p, int tick)",
            "{",
            "    float z_clip = core_top_at(tick);",
            "    if (z_clip <= CORE_Z_MIN + 0.01)",
            "        return 1e6;",
            "    float rho = length(p.xy - TOWER_AXIS);",
            "    float2 q = float2(rho, p.z);",
            "    float d = 1e6;",
            "    float z_low = CORE_SEGS[0].z_bot;",
            "    float r_low = CORE_SEGS[0].r_bot;",
            "    float z_high = z_low;",
            "    float r_high = r_low;",
            "    bool inside = false;",
            "    for (int i = 0; i < CORE_SEG_COUNT; ++i)",
            "    {",
            "        FrustumSeg s = CORE_SEGS[i];",
            "        if (s.z_bot >= z_clip)",
            "            continue;",
            "        float z1 = min(s.z_top, z_clip);",
            "        float u1 = (z1 - s.z_bot) / max(s.z_top - s.z_bot, 1e-6);",
            "        float r1 = s.r_bot + (s.r_top - s.r_bot) * u1;",
            "        d = min(d, sd_seg2(q, float2(s.r_bot, s.z_bot), float2(r1, z1)));",
            "        if (p.z >= s.z_bot && p.z <= z1)",
            "        {",
            "            float u = (p.z - s.z_bot) / max(z1 - s.z_bot, 1e-6);",
            "            float r_here = s.r_bot + (r1 - s.r_bot) * u;",
            "            if (rho <= r_here)",
            "                inside = true;",
            "        }",
            "        z_high = z1;",
            "        r_high = r1;",
            "    }",
            "    d = min(d, length(float2(max(rho - r_low, 0.0), p.z - z_low)));",
            "    d = min(d, length(float2(max(rho - r_high, 0.0), p.z - z_high)));",
            "    return inside ? -d : d;",
            "}",
            "",
            "// Cliff rock SDF from rock.csv with strata ledges and incised cracks (<= 0.41 m, Lipschitz <= 1).",
            "float sd_rock(float3 p)",
            "{",
            "    float rho = length(p.xy - TOWER_AXIS);",
            "    float2 q2 = float2(rho, p.z);",
            "    float d_base = 1e6;",
            "    bool inside = false;",
            "    for (int i = 0; i < ROCK_SEG_COUNT; ++i)",
            "    {",
            "        FrustumSeg s = ROCK_SEGS[i];",
            "        d_base = min(d_base, sd_seg2(q2, float2(s.r_bot, s.z_bot), float2(s.r_top, s.z_top)));",
            "        if (p.z >= s.z_bot && p.z <= s.z_top)",
            "        {",
            "            float u = (p.z - s.z_bot) / max(s.z_top - s.z_bot, 1e-6);",
            "            float r_here = s.r_bot + (s.r_top - s.r_bot) * u;",
            "            if (rho <= r_here)",
            "                inside = true;",
            "        }",
            "    }",
            "    FrustumSeg top_s = ROCK_SEGS[0];",
            "    FrustumSeg bot_s = ROCK_SEGS[ROCK_SEG_COUNT - 1];",
            "    d_base = min(d_base, length(float2(max(rho - top_s.r_top, 0.0), p.z - top_s.z_top)));",
            "    d_base = min(d_base, length(float2(max(rho - bot_s.r_bot, 0.0), p.z - bot_s.z_bot)));",
            "    d_base = inside ? -d_base : d_base;",
            "    float3 q = float3(p.x - TOWER_AXIS.x, p.y - TOWER_AXIS.y, p.z - ROCK_Z_TOP);",
            "    // Flat top plateau at z = ROCK_Z_TOP; crags fade in below.",
            "    float mt = clamp(-q.z / 1.6, 0.0, 1.0);",
            "    float mask = mt * mt * (3.0 - 2.0 * mt);",
            "    float s1 = sin(2.6 * q.z + 0.45 * sin(0.22 * q.x + 0.17 * q.y));",
            "    float s2 = sin(5.4 * q.z + 0.35 * cos(0.31 * q.y - 0.27 * q.x));",
            "    float ledges = 0.14 * s1 + 0.06 * s2;",
            "    float c1 = sin(0.42 * q.x + 0.35 * q.y + 0.12 * q.z);",
            "    float c2 = sin(0.58 * q.x - 0.49 * q.y + 0.18 * q.z);",
            "    float cracks = 0.12 * exp(-12.0 * c1 * c1) + 0.09 * exp(-14.0 * c2 * c2);",
            "    // Analytical Lipschitz bound: |grad(d_base + mask*(ledges+cracks))| <= 1 + 1.53 < 2.6.",
            "    return (d_base + mask * (ledges + cracks)) / 2.6;",
            "}",
            "",
            "FieldPoint film_distance(float3 place, FilmMoment moment)",
            "{",
            "    float d_core = sd_core(place, moment.tick);",
            "    float d_rock = sd_rock(place);",
            "    if (d_core < d_rock)",
            "    {",
            "        return { d_core, TOWER_CORE, place - float3(TOWER_AXIS.x, TOWER_AXIS.y, CORE_Z_MIN) };",
            "    }",
            "    return { d_rock, ROCK, place - float3(TOWER_AXIS.x, TOWER_AXIS.y, ROCK_Z_TOP) };",
            "}",
            "",
        ]
    )


def format_scene_json(scene: Dict[str, Any]) -> str:
    """Format scene.json cleanly (one object, group, look, track, or camera key per line)
    so the whole file stays compact and readable (< 150 lines)."""
    def compact(val: Any) -> str:
        return json.dumps(val, separators=(", ", ": "))

    lines = [
        "{",
        f'  "schema": {compact(scene["schema"])}, "name": {compact(scene["name"])}, '
        f'"frame": {compact(scene["frame"])}, "seed": {compact(scene["seed"])},',
        f'  "film": {compact(scene["film"])},',
        '  "objects": [',
    ]
    objs = scene["objects"]
    for i, obj in enumerate(objs):
        comma = "," if i + 1 < len(objs) else ""
        lines.append(f"    {compact(obj)}{comma}")
    lines.append("  ],")
    lines.append('  "groups": [')
    grps = scene["groups"]
    for i, grp in enumerate(grps):
        comma = "," if i + 1 < len(grps) else ""
        lines.append(f"    {compact(grp)}{comma}")
    lines.append("  ],")
    lines.append('  "looks": {')
    look_items = list(scene["looks"].items())
    for i, (k, v) in enumerate(look_items):
        comma = "," if i + 1 < len(look_items) else ""
        lines.append(f'    {compact(k)}: {compact(v)}{comma}')
    lines.append("  },")
    lines.append('  "tracks": {')
    track_items = list(scene["tracks"].items())
    for i, (k, v) in enumerate(track_items):
        comma = "," if i + 1 < len(track_items) else ""
        lines.append(f'    {compact(k)}: {compact(v)}{comma}')
    lines.append("  },")
    lines.append('  "shots": [')
    for si, shot in enumerate(scene["shots"]):
        scomma = "," if si + 1 < len(scene["shots"]) else ""
        lines.append(
            f'    {{"name": {compact(shot["name"])}, "from": {compact(shot["from"])}, '
            f'"to": {compact(shot["to"])}, "shutter": {compact(shot["shutter"])}, "camera": ['
        )
        cams = shot["camera"]
        for ci, ck in enumerate(cams):
            ccomma = "," if ci + 1 < len(cams) else ""
            lines.append(f"      {compact(ck)}{ccomma}")
        lines.append(f"    ]}}{scomma}")
    lines.append("  ]")
    lines.append("}")
    return "\n".join(lines) + "\n"


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_tower_scene(in_dir: Path, out_dir: Path) -> Dict[str, str]:
    stones_path = in_dir / "stones.csv"
    panes_path = in_dir / "panes.csv"
    core_path = in_dir / "core.csv"
    camera_path = in_dir / "camera.csv"
    strikes_path = in_dir / "strikes.csv"
    rock_path = in_dir / "rock.csv"

    stones = read_csv_rows(stones_path)
    panes = read_csv_rows(panes_path)
    core_rows = read_csv_rows(core_path)
    cam_rows = read_csv_rows(camera_path)
    strike_rows = read_csv_rows(strikes_path) if strikes_path.exists() else []
    rock_rows = read_csv_rows(rock_path) if rock_path.exists() else []

    script_digest = sha256_hex(Path(__file__).read_bytes())
    stones_csv_digest = sha256_hex(stones_path.read_bytes())
    panes_csv_digest = sha256_hex(panes_path.read_bytes())

    # Frame rate, frame count, picture size from camera.csv
    num_frames = len(cam_rows)
    assert num_frames >= 2, "camera.csv needs at least 2 frames"
    dt = float(cam_rows[1]["time_s"]) - float(cam_rows[0]["time_s"])
    fps = int(round(1.0 / dt))
    ticks_per_frame = TICKS_PER_SECOND // fps
    end_tick = num_frames * ticks_per_frame
    width_px = int(cam_rows[0]["width_px"])
    height_px = int(cam_rows[0]["height_px"])

    # Flight duration and last arrival strike from stones.csv
    flights = [float(s["arrive_s"]) - float(s["depart_s"]) for s in stones]
    flight_s = round(sum(flights) / len(flights), 6)
    last_arrive_s = max(float(s["arrive_s"]) for s in stones)
    tower_hit_tick = round(last_arrive_s * TICKS_PER_SECOND)

    # Strikes table: tower.hit + every strike in strikes.csv as a valid dotted Name
    strikes_map: Dict[str, int] = {"tower.hit": tower_hit_tick}
    for row in strike_rows:
        s_name = to_dotted_strike_name(row["name"])
        s_tick = int(row["frame"]) * ticks_per_frame
        strikes_map[s_name] = s_tick
    strikes_map = dict(sorted(strikes_map.items()))

    # Tower axis & core bounds from core.csv
    tower_cx = float(core_rows[0]["center_x"])
    tower_cy = float(core_rows[0]["center_y"])
    core_z_min = min(float(r["z_bottom"]) for r in core_rows)
    core_z_max = max(float(r["z_top"]) for r in core_rows)
    core_r_max = max(max(float(r["r_bottom"]), float(r["r_top"])) for r in core_rows)

    # Rock profile and lake elevation derived from rock.csv + stones.csv (zero hardcoded numbers)
    max_start_z = max(float(s["start_z"]) for s in stones)
    if not rock_rows:
        # Fallback if rock.csv were ever absent: derive from plinth footprint
        plinth_r = max(
            math.hypot(float(s["rest_x"]) - tower_cx, float(s["rest_y"]) - tower_cy)
            for s in stones
        )
        lake_z = round(max_start_z + 2.0, 2)
        rock_rows = [
            {"z_m": f"{core_z_min:.2f}", "radius_m": f"{plinth_r * 1.4:.2f}"},
            {"z_m": f"{lake_z:.2f}", "radius_m": f"{plinth_r * 2.0:.2f}"},
            {"z_m": f"{lake_z - 9.0:.2f}", "radius_m": f"{plinth_r * 3.0:.2f}"},
        ]
    else:
        above_starts = [float(r["z_m"]) for r in rock_rows if float(r["z_m"]) > max_start_z + 1.5]
        lake_z = min(above_starts) if above_starts else min(float(r["z_m"]) for r in rock_rows)

    rock_z_top = max(float(r["z_m"]) for r in rock_rows)
    rock_z_bot = min(float(r["z_m"]) for r in rock_rows)
    rock_r_max = max(float(r["radius_m"]) for r in rock_rows) + 0.45

    tables_dir = out_dir / "tables"
    shaders_dir = out_dir / "shaders"
    shaders_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build lake, rock, and core objects
    objects: List[Dict[str, Any]] = [
        {
            "name": "lake",
            "class": "water",
            "size": [1400.0, 1400.0, 0.2],
            "at": [round(tower_cx, 6), round(tower_cy, 6), round(lake_z - 0.1, 6)],
            "look": "black_water",
            "build": {"kind": "plane"},
        },
        {
            "name": "rock",
            "class": "rock",
            "size": [
                round(2.0 * rock_r_max, 6),
                round(2.0 * rock_r_max, 6),
                round(rock_z_top - rock_z_bot, 6),
            ],
            "at": [
                round(tower_cx, 6),
                round(tower_cy, 6),
                round(0.5 * (rock_z_top + rock_z_bot), 6),
            ],
            "look": "wet_rock",
            "build": {"kind": "field"},
        },
        {
            "name": "tower_core",
            "class": "tower",
            "size": [
                round(2.0 * core_r_max, 6),
                round(2.0 * core_r_max, 6),
                round(core_z_max - core_z_min, 6),
            ],
            "at": [
                round(tower_cx, 6),
                round(tower_cy, 6),
                round(0.5 * (core_z_min + core_z_max), 6),
            ],
            "look": "core_dark_mortar",
            "build": {"kind": "field"},
        },
    ]

    # 2. Build one pieces object per stone material (sorted by arrival, object-local places)
    materials_order = ["slate_plinth", "slate_wall", "slate_roof"]
    extra_mats = sorted(set(s["material"] for s in stones) - set(materials_order))
    stone_object_names: List[str] = []

    for mat in [m for m in materials_order if any(s["material"] == m for s in stones)] + extra_mats:
        obj_name = material_to_object_name(mat)
        stone_object_names.append(obj_name)
        rows = [s for s in stones if s["material"] == mat]
        rows.sort(key=lambda s: (round(float(s["arrive_s"]) * TICKS_PER_SECOND) - tower_hit_tick, int(s["id"])))

        obbs = [
            (
                (float(s["rest_x"]), float(s["rest_y"]), float(s["rest_z"])),
                (float(s["rot_x"]), float(s["rot_y"]), float(s["rot_z"]), float(s["rot_w"])),
                (float(s["size_x"]), float(s["size_y"]), float(s["size_z"])),
            )
            for s in rows
        ]
        obj_at, obj_size = obb_bounds(obbs)
        ax, ay, az = obj_at

        columns = {
            "id": {"u32": [int(s["id"]) for s in rows]},
            "seed": {"u32": [int(s["seed"]) for s in rows]},
            "rest_place": {
                "vec3": [
                    [
                        round(float(s["rest_x"]) - ax, 6),
                        round(float(s["rest_y"]) - ay, 6),
                        round(float(s["rest_z"]) - az, 6),
                    ]
                    for s in rows
                ]
            },
            "rest_turn": {
                "turn": [
                    [
                        round(float(s["rot_x"]), 6),
                        round(float(s["rot_y"]), 6),
                        round(float(s["rot_z"]), 6),
                        round(float(s["rot_w"]), 6),
                    ]
                    for s in rows
                ]
            },
            "full_size": {
                "vec3": [
                    [round(float(s["size_x"]), 6), round(float(s["size_y"]), 6), round(float(s["size_z"]), 6)]
                    for s in rows
                ]
            },
            "anchor_place": {
                "vec3": [
                    [round(float(s["anchor_x"]), 6), round(float(s["anchor_y"]), 6), round(float(s["anchor_z"]), 6)]
                    for s in rows
                ]
            },
            "pattern_offset": {
                "vec3": [
                    [
                        round(float(s["pattern_offset_x"]), 6),
                        round(float(s["pattern_offset_y"]), 6),
                        round(float(s["pattern_offset_z"]), 6),
                    ]
                    for s in rows
                ]
            },
            "start_place": {
                "vec3": [
                    [
                        round(float(s["start_x"]) - ax, 6),
                        round(float(s["start_y"]) - ay, 6),
                        round(float(s["start_z"]) - az, 6),
                    ]
                    for s in rows
                ]
            },
            "spin": {
                "vec3": [
                    [round(float(s["spin_x"]), 6), round(float(s["spin_y"]), 6), round(float(s["spin_z"]), 6)]
                    for s in rows
                ]
            },
            "lift": {"f32": [round(float(s["arc_lift_m"]), 6) for s in rows]},
            "arrive": {
                "i32": [round(float(s["arrive_s"]) * TICKS_PER_SECOND) - tower_hit_tick for s in rows]
            },
        }
        table_ref = write_table_file(
            tables_dir=tables_dir,
            object_name=obj_name,
            columns=columns,
            script_digest=script_digest,
            parameters={
                "material": mat,
                "object": obj_name,
                "rows": len(rows),
                "source": "stones.csv",
                "source_digest": stones_csv_digest,
            },
        )
        objects.append(
            {
                "name": obj_name,
                "class": "tower",
                "size": obj_size,
                "at": obj_at,
                "look": mat,
                "build": {
                    "kind": "pieces",
                    "table": table_ref,
                    "operators": [
                        {
                            "name": "fly",
                            "operator": "arrival",
                            "set": {"land": "tower.hit", "flight": flight_s, "power": ARRIVAL_POWER},
                        }
                    ],
                },
            }
        )

    # 3. Build window pane objects (lit and dark), sorted by birth tick so panes appear only once
    #    their surrounding masonry courses have landed
    stone_z_and_ticks = [
        (float(s["rest_z"]), round(float(s["arrive_s"]) * TICKS_PER_SECOND)) for s in stones
    ]

    def pane_birth_tick(p: Dict[str, str]) -> int:
        cz = float(p["center_z"])
        hz = 0.5 * float(p["size_z"])
        band = [t for z, t in stone_z_and_ticks if cz - hz - 0.3 <= z <= cz + hz + 0.7]
        return max(band) if band else tower_hit_tick

    pane_groups = [
        ("window_lit", "tower_windows_lit", "tower_pane"),
        ("window_dark", "tower_windows_dark", "window_dark"),
    ]
    pane_object_names: List[str] = []
    for pmat, obj_name, look_name in pane_groups:
        prows = [p for p in panes if p["material"] == pmat]
        if not prows:
            continue
        pane_object_names.append(obj_name)
        prows_with_birth = sorted(
            ((pane_birth_tick(p), int(p["id"]), p) for p in prows),
            key=lambda item: (item[0], item[1]),
        )
        obbs = [
            (
                (float(p["center_x"]), float(p["center_y"]), float(p["center_z"])),
                (float(p["rot_x"]), float(p["rot_y"]), float(p["rot_z"]), float(p["rot_w"])),
                (float(p["size_x"]), float(p["size_y"]), float(p["size_z"])),
            )
            for _, _, p in prows_with_birth
        ]
        obj_at, obj_size = obb_bounds(obbs)
        ax, ay, az = obj_at
        columns = {
            "id": {"u32": [int(p["id"]) for _, _, p in prows_with_birth]},
            "seed": {"u32": [int(p["seed"]) for _, _, p in prows_with_birth]},
            "rest_place": {
                "vec3": [
                    [
                        round(float(p["center_x"]) - ax, 6),
                        round(float(p["center_y"]) - ay, 6),
                        round(float(p["center_z"]) - az, 6),
                    ]
                    for _, _, p in prows_with_birth
                ]
            },
            "rest_turn": {
                "turn": [
                    [
                        round(float(p["rot_x"]), 6),
                        round(float(p["rot_y"]), 6),
                        round(float(p["rot_z"]), 6),
                        round(float(p["rot_w"]), 6),
                    ]
                    for _, _, p in prows_with_birth
                ]
            },
            "full_size": {
                "vec3": [
                    [round(float(p["size_x"]), 6), round(float(p["size_y"]), 6), round(float(p["size_z"]), 6)]
                    for _, _, p in prows_with_birth
                ]
            },
            "anchor_place": {"vec3": [[0.0, 0.0, 0.0] for _ in prows_with_birth]},
            "birth": {"i32": [bt for bt, _, _ in prows_with_birth]},
            "colour": {
                "vec3": [
                    kelvin_to_linear_rgb(float(p["color_temp_k"])) for _, _, p in prows_with_birth
                ]
            },
            "is_lit": {"u32": [int(p["is_lit"]) for _, _, p in prows_with_birth]},
            "color_temp_k": {"f32": [round(float(p["color_temp_k"]), 2) for _, _, p in prows_with_birth]},
        }
        table_ref = write_table_file(
            tables_dir=tables_dir,
            object_name=obj_name,
            columns=columns,
            script_digest=script_digest,
            parameters={
                "material": pmat,
                "object": obj_name,
                "rows": len(prows_with_birth),
                "source": "panes.csv",
                "source_digest": panes_csv_digest,
            },
        )
        objects.append(
            {
                "name": obj_name,
                "class": "window",
                "size": obj_size,
                "at": obj_at,
                "look": look_name,
                "build": {"kind": "pieces", "table": table_ref, "operators": []},
            }
        )

    # 4. Groups: tower holds all stone materials (plus windows and core)
    groups = [
        {"name": "tower_stones", "members": stone_object_names},
        {"name": "tower_windows", "members": pane_object_names},
        {"name": "tower", "members": stone_object_names + pane_object_names + ["tower_core"]},
    ]

    # 5. First-value looks from LOOK.md (linear Rec.709; direction points TO the light)
    looks = {
        "slate_plinth": {
            "kind": "material.slate",
            "values": {"colour": [0.016, 0.023, 0.036], "roughness": [0.72], "wet_up": [0.35]},
        },
        "slate_wall": {
            "kind": "material.slate",
            "values": {"colour": [0.024, 0.036, 0.058], "roughness": [0.78], "wet_up": [0.25]},
        },
        "slate_roof": {
            "kind": "material.slate",
            "values": {"colour": [0.018, 0.028, 0.048], "roughness": [0.70], "wet_up": [0.40]},
        },
        "core_dark_mortar": {
            "kind": "material.plain",
            "values": {"colour": [0.004, 0.005, 0.006], "roughness": [0.95]},
        },
        "tower_pane": {
            "kind": "material.pane",
            "values": {
                "colour": [0.008, 0.009, 0.012],
                "roughness": [0.18],
                "glow": [0.0],
            },
        },
        "window_dark": {
            "kind": "material.plain",
            "values": {"colour": [0.006, 0.008, 0.011], "roughness": [0.22]},
        },
        "wet_rock": {
            "kind": "material.rock",
            "values": {"colour": [0.012, 0.014, 0.018], "roughness": [0.75], "wet_up": [0.45]},
        },
        "black_water": {
            "kind": "material.water",
            "values": {
                "colour": [0.002, 0.003, 0.005],
                "roughness": [0.04],
                "ripple_scale": [0.35],
                "ripple_height": [0.015],
            },
        },
        "key_light": {
            "kind": "light.key",
            "values": {"direction": [-0.665, 0.665, 0.342], "colour": [1.6, 2.0, 2.8]},
        },
        "rim_light": {
            "kind": "light.rim",
            "values": {"direction": [0.720, 0.600, 0.350], "colour": [0.35, 0.42, 0.55]},
        },
        "fill_light": {
            "kind": "light.fill",
            "values": {"colour": [0.015, 0.022, 0.035]},
        },
        "lake_fog": {
            "kind": "air.fog",
            "values": {
                "base_z": [round(lake_z, 4)],
                "layer_height": [8.0],
                "density": [0.0045],
                "band_density": [0.0012],
                "colour": [0.020, 0.030, 0.048],
            },
        },
    }

    # 6. Tracks: tower_pane.glow rises at tower.hit (frame 96)
    tracks = {
        "tower_pane.glow": [
            {"at": 0, "value": 0.0, "ease": "hold"},
            {"at": "tower.hit", "value": 12.0},
        ]
    }

    # 7. Shot & PCHIP camera keys
    cam_keys = select_camera_keys(cam_rows, fps)
    shots = [
        {
            "name": "main",
            "from": 0,
            "to": round(num_frames / float(fps), 9),
            "shutter": 0.5,
            "camera": cam_keys,
        }
    ]

    scene = {
        "schema": SCENE_SCHEMA,
        "name": "tower",
        "frame": [width_px, height_px],
        "seed": 42,
        "film": {"distance": "shaders/field.slang"},
        "objects": objects,
        "groups": groups,
        "looks": looks,
        "tracks": tracks,
        "shots": shots,
    }

    # 8. Write tower.scene.json, time.json, and shaders/field.slang
    scene_text = format_scene_json(scene)
    scene_path = out_dir / "tower.scene.json"
    scene_path.write_bytes(scene_text.encode("utf-8"))

    time_doc = {
        "rate": [fps, 1],
        "end": end_tick,
        "strikes": strikes_map,
    }
    time_text = json.dumps(time_doc, indent=2) + "\n"
    time_path = out_dir / "time.json"
    time_path.write_bytes(time_text.encode("utf-8"))

    core_steps = compute_core_steps(stones, core_rows, tower_hit_tick)
    field_text = generate_field_slang(
        core_rows=core_rows,
        core_steps=core_steps,
        rock_rows=rock_rows,
        core_object_id=fnv1a_object_id("tower_core"),
        rock_object_id=fnv1a_object_id("rock"),
    )
    field_path = shaders_dir / "field.slang"
    field_path.write_bytes(field_text.encode("utf-8"))

    written = {
        "tower.scene.json": sha256_hex(scene_path.read_bytes()),
        "time.json": sha256_hex(time_path.read_bytes()),
        "shaders/field.slang": sha256_hex(field_path.read_bytes()),
    }
    for obj in objects:
        b = obj.get("build", {})
        if isinstance(b, dict) and isinstance(b.get("table"), dict) and "file" in b["table"]:
            rel = b["table"]["file"]
            written[rel] = b["table"]["digest"]
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the RENDOM tower scene from layout tables.")
    default_dir = Path(__file__).resolve().parent
    parser.add_argument("--in-dir", type=Path, default=default_dir, help="Directory with layout CSVs")
    parser.add_argument("--out-dir", type=Path, default=default_dir, help="Directory for generated files")
    args = parser.parse_args()

    written = build_tower_scene(args.in_dir, args.out_dir)
    scene_lines = len((args.out_dir / "tower.scene.json").read_text(encoding="utf-8").splitlines())
    print(f"tower.scene.json: {scene_lines} lines")
    for rel, digest in sorted(written.items()):
        print(f"  {rel}: {digest}")


if __name__ == "__main__":
    main()
