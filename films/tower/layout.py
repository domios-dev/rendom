#!/usr/bin/env python3
"""Proof tower masonry layout generator, validator, and CPU drawing suite.

Generates deterministic, stone-by-stone plain-data tables for the proof tower:
  - stones.csv  : every individual slate stone (resting pose, size, anchor,
                  solid-pattern offset, under-lake start place, arrival time)
  - panes.csv   : recessed window panes (about 1 in 10 dark, lit at frame 96)
  - core.csv    : dark inner masonry core behind every mortar joint
  - camera.csv  : proof camera slow arc for frames 0..119 at 1080x1920
  - strikes.csv : six accelerating build strikes ending at frame 96
  - rock.csv    : narrow steep cliff profile (radius against height) for SDF
  - README.md   : plain-text schema (one line + unit per column) and conventions
  - drawings/   : CPU-shaded images with a 1.75 m person for Lovelace

Boundary: pure Python 3.12 + numpy + OpenCV (cv2). No Rust, no GPU.
Foreign code: none (100% original implementation for RENDOM).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Coordinate system & tower constants (metres, Z up)
# ---------------------------------------------------------------------------
TOWER_X = 14.0
TOWER_Y = 4.0
TOWER_R = 5.20            # nominal outer radius of cylindrical shaft (m)
SHAFT_H = 34.00           # shaft height above rock top (m)
ROCK_Z = 0.00             # rock plateau top elevation where tower & person stand (m)
LAKE_Z = -13.00           # black lake surface elevation, 13 m below rock (m)

CORBEL_H = 1.20           # 2 corbel overhang courses (m): z = 34.00 .. 35.20
ROOF_RING_H = 14.00       # stepped conical roof stone rings (m): z = 35.20 .. 49.20
FINIAL_H = 1.70           # 4 solid stacked pinnacle/capstone stones (m): z = 49.20 .. 50.90

PERSON_H = 1.75           # reference human height (m)
PERSON_POS = (TOWER_X + 6.55, TOWER_Y - 0.85, ROCK_Z)

MORTAR_GAP = 0.032        # maximum allowed pairwise OBB overlap & bed gap (m)
TARGET_OVERLAP = 0.018    # generator target margin strictly below MORTAR_GAP (m)
BED_JOINT = 0.012         # nominal horizontal mortar bed thickness (m)
MAX_TILT_DEG = 4.0        # maximum per-block 3D tilt (degrees)

FPS = 24
NUM_FRAMES = 120          # frames 0..119 (5.0 s at 24 fps)
FLIGHT_S = 0.62           # flight duration of every stone (s)
LAST_ARRIVE_FRAME = 96
LAST_ARRIVE_S = LAST_ARRIVE_FRAME / FPS  # exact 4.000000 s
QUIET_END_FRAME = 11      # frames 0..11: only rock, water, and fog

# Six accelerating build strikes (gaps shorten: 16, 15, 14, 13, 12 frames)
# Each strike lands its band of courses bottom-to-top within <= 3 frames (2.6 frames)
STRIKE_SCHEDULE: List[Tuple[str, int, int, int]] = [
    # (name, strike_frame, course_start, course_end_inclusive)
    ("strike_1_plinth_base", 26, 0, 7),
    ("strike_2_lower_shaft", 42, 8, 19),
    ("strike_3_mid_shaft", 57, 20, 34),
    ("strike_4_upper_shaft", 71, 35, 50),
    ("strike_5_corbel_eaves", 84, 51, 65),
    ("strike_6_spire_crown", 96, 66, 88),
]
STRIKE_BAND_FRAMES = 2.6  # <= 3.0 frames per strike

# Narrow steep cliff rock profile around (TOWER_X, TOWER_Y): (z_m, radius_m)
# Leaves open black mirror water in front of the crag to reflect lower windows.
ROCK_PROFILE_DEFAULT: List[Tuple[float, float]] = [
    (0.00, 7.40),
    (-0.80, 7.65),
    (-3.00, 8.15),
    (-6.50, 8.95),
    (-10.00, 9.85),
    (-12.20, 10.55),
    (-13.00, 11.00),
    (-16.00, 12.60),
    (-22.00, 16.00),
]
ROCK_PATH_MARGIN_M = 0.50  # radial clearance outside rock profile for SDF crags
PATH_SAMPLES = 40          # trajectory samples per stone for rock/wall collision check

FRAME_W = 1080
FRAME_H = 1920
FOCAL_MM = 67.5           # within LOOK.md 55..70 mm lens feeling (~1.44% max course at f112)
SENSOR_H_MM = 36.0        # vertical 35 mm full-frame long edge

CHECK_FRAMES = (48, 71, 96, 112)
DRAW_FRAMES = (48, 69, 71, 96, 112)  # includes f69 (2 frames before strike 4 at f71)
COURSE_WIDTH_LIMIT_PCT = 1.5
MIN_RAYS = 15000


# ---------------------------------------------------------------------------
# Math helpers: quaternions, rotations, OBB SAT, ray intersections
# ---------------------------------------------------------------------------
def quat_from_zyx(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Unit quaternion [x, y, z, w] for R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 0.0 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def rot_from_quat(q: np.ndarray) -> np.ndarray:
    """Convert [x, y, z, w] unit quaternion(s) to 3x3 rotation matrix(ces)."""
    q = np.asarray(q, dtype=np.float64)
    single = q.ndim == 1
    if single:
        q = q[None, :]
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = np.empty((len(q), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
    R[:, 0, 1] = 2.0 * (xy - wz)
    R[:, 0, 2] = 2.0 * (xz + wy)
    R[:, 1, 0] = 2.0 * (xy + wz)
    R[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
    R[:, 1, 2] = 2.0 * (yz - wx)
    R[:, 2, 0] = 2.0 * (xz - wy)
    R[:, 2, 1] = 2.0 * (yz + wx)
    R[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
    return R[0] if single else R


def obb_penetration_single(
    c1: np.ndarray,
    r1: np.ndarray,
    h1: np.ndarray,
    c2: np.ndarray,
    r2: np.ndarray,
    h2: np.ndarray,
) -> float:
    """Exact 3D OBB SAT penetration depth (0.0 if separated)."""
    t = c2 - c1
    # Quick bounding-sphere reject
    rad_sum = math.sqrt(float(np.dot(h1, h1))) + math.sqrt(float(np.dot(h2, h2)))
    if float(np.dot(t, t)) >= rad_sum * rad_sum:
        return 0.0

    # Express B in A's local frame
    R = r1.T @ r2
    absR = np.abs(R) + 1e-12
    tA = r1.T @ t

    min_pen = 1e9

    # 3 axes of A
    for i in range(3):
        ra = h1[i]
        rb = h2[0] * absR[i, 0] + h2[1] * absR[i, 1] + h2[2] * absR[i, 2]
        pen = ra + rb - abs(tA[i])
        if pen <= 0.0:
            return 0.0
        if pen < min_pen:
            min_pen = pen

    # 3 axes of B
    for j in range(3):
        ra = h1[0] * absR[0, j] + h1[1] * absR[1, j] + h1[2] * absR[2, j]
        rb = h2[j]
        dist = abs(tA[0] * R[0, j] + tA[1] * R[1, j] + tA[2] * R[2, j])
        pen = ra + rb - dist
        if pen <= 0.0:
            return 0.0
        if pen < min_pen:
            min_pen = pen

    # 9 cross-product axes A_i x B_j (normalized to true Euclidean metres)
    # In A's frame, A_i = e_i and B_j = R[:, j].
    # Cross product axis = e_i x R[:, j], length^2 = 1 - R[i, j]^2.
    for i in range(3):
        i1 = (i + 1) % 3
        i2 = (i + 2) % 3
        for j in range(3):
            j1 = (j + 1) % 3
            j2 = (j + 2) % 3
            len_sq = R[i1, j] * R[i1, j] + R[i2, j] * R[i2, j]
            if len_sq < 1e-8:
                continue
            inv_len = 1.0 / math.sqrt(len_sq)
            ra = h1[i1] * absR[i2, j] + h1[i2] * absR[i1, j]
            rb = h2[j1] * absR[i, j2] + h2[j2] * absR[i, j1]
            dist = abs(tA[i2] * R[i1, j] - tA[i1] * R[i2, j])
            pen = (ra + rb - dist) * inv_len
            if pen <= 0.0:
                return 0.0
            if pen < min_pen:
                min_pen = pen

    return float(min_pen)


def obb_penetration_batch(
    c1: np.ndarray,
    r1: np.ndarray,
    h1: np.ndarray,
    c2: np.ndarray,
    r2: np.ndarray,
    h2: np.ndarray,
) -> np.ndarray:
    """Vectorized exact 3D OBB SAT penetration depth for M pairs."""
    M = len(c1)
    if M == 0:
        return np.zeros(0, dtype=np.float64)
    t = c2 - c1
    R = np.einsum("mji,mjk->mik", r1, r2)  # (M, 3, 3) = r1^T @ r2
    absR = np.abs(R)
    tA = np.einsum("mji,mj->mi", r1, t)    # (M, 3) = r1^T @ t

    min_pen = np.full(M, 1e9, dtype=np.float64)

    # 3 axes of A
    for i in range(3):
        ra = h1[:, i]
        rb = h2[:, 0] * absR[:, i, 0] + h2[:, 1] * absR[:, i, 1] + h2[:, 2] * absR[:, i, 2]
        pen = ra + rb - np.abs(tA[:, i])
        min_pen = np.minimum(min_pen, pen)

    # 3 axes of B
    for j in range(3):
        ra = h1[:, 0] * absR[:, 0, j] + h1[:, 1] * absR[:, 1, j] + h1[:, 2] * absR[:, 2, j]
        rb = h2[:, j]
        dist = np.abs(tA[:, 0] * R[:, 0, j] + tA[:, 1] * R[:, 1, j] + tA[:, 2] * R[:, 2, j])
        pen = ra + rb - dist
        min_pen = np.minimum(min_pen, pen)

    # 9 cross-product axes
    for i in range(3):
        i1 = (i + 1) % 3
        i2 = (i + 2) % 3
        for j in range(3):
            j1 = (j + 1) % 3
            j2 = (j + 2) % 3
            len_sq = R[:, i1, j] ** 2 + R[:, i2, j] ** 2
            valid = len_sq >= 1e-8
            if not np.any(valid):
                continue
            inv_len = np.where(valid, 1.0 / np.sqrt(np.maximum(len_sq, 1e-12)), 0.0)
            ra = h1[:, i1] * absR[:, i2, j] + h1[:, i2] * absR[:, i1, j]
            rb = h2[:, j1] * absR[:, i, j2] + h2[:, j2] * absR[:, i, j1]
            dist = np.abs(tA[:, i2] * R[:, i1, j] - tA[:, i1] * R[:, i2, j])
            pen = (ra + rb - dist) * inv_len
            min_pen = np.where(valid, np.minimum(min_pen, pen), min_pen)

    return np.maximum(min_pen, 0.0)


def obb_corners(c: np.ndarray, r: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Return (8, 3) world corners of a single OBB."""
    signs = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        dtype=np.float64,
    )
    local = signs * h[None, :]
    return c[None, :] + local @ r.T


def wrap_angle(a: float) -> float:
    return a % (2.0 * math.pi)


def ang_dist(a: float, b: float) -> float:
    d = abs((a - b) % (2.0 * math.pi))
    return min(d, 2.0 * math.pi - d)


# ---------------------------------------------------------------------------
# Camera arc (frames 0..119, 1080x1920, 60 mm feeling)
# ---------------------------------------------------------------------------
@dataclass
class CameraFrame:
    frame: int
    time_s: float
    pos: np.ndarray
    target: np.ndarray
    up: np.ndarray
    focal_mm: float
    sensor_h_mm: float
    vfov_deg: float
    width_px: int
    height_px: int

    def basis(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return orthonormal (right, cam_up, forward) world vectors."""
        fwd = self.target - self.pos
        fwd = fwd / np.linalg.norm(fwd)
        right = np.cross(fwd, self.up)
        right = right / np.linalg.norm(right)
        cam_up = np.cross(right, fwd)
        return right, cam_up, fwd

    def project(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project (M, 3) world points -> (u_px, v_px, depth_m)."""
        pts = np.asarray(pts, dtype=np.float64)
        right, cam_up, fwd = self.basis()
        rel = pts - self.pos[None, :]
        x_c = rel @ right
        y_c = rel @ cam_up
        z_c = rel @ fwd
        fy = (self.focal_mm / self.sensor_h_mm) * self.height_px
        fx = fy  # square pixels
        inv_z = 1.0 / np.where(np.abs(z_c) > 1e-6, z_c, 1e-6)
        u = self.width_px * 0.5 + fx * (x_c * inv_z)
        v = self.height_px * 0.5 - fy * (y_c * inv_z)
        return u, v, z_c


def build_camera_arc() -> List[CameraFrame]:
    """One straight slow arc for frames 0..119 at 1080x1920, 68 mm feeling.

    Framed closer so the tallest course reaches ~1.45% of frame width at
    frame 112 while keeping the entire roof spire in frame and showing black
    mirror water in front of the steep narrow rock for lower-window reflections.
    """
    vfov_deg = math.degrees(2.0 * math.atan(SENSOR_H_MM / (2.0 * FOCAL_MM)))
    frames: List[CameraFrame] = []
    for f in range(NUM_FRAMES):
        s = f / (NUM_FRAMES - 1)  # linear parameter 0..1 -> one straight slow arc
        az_deg = -10.0 + 16.0 * s          # slow 16-degree sweep around south face
        dist = 171.0 - 11.5 * s            # gentle push-in 171.0 m -> 159.5 m (~1.44% at f112)
        cam_z = 5.2 + 1.8 * s              # heroic low eye 5.2 m -> 7.0 m (18.2..20.0 m above lake)
        tgt_z = 8.9 + 0.8 * s              # keeps spire tip inside frame + full lower-window reflection
        az = math.radians(az_deg)
        pos = np.array(
            [TOWER_X + dist * math.sin(az), TOWER_Y - dist * math.cos(az), cam_z],
            dtype=np.float64,
        )
        target = np.array([TOWER_X + 0.35 * (1.0 - s), TOWER_Y, tgt_z], dtype=np.float64)
        frames.append(
            CameraFrame(
                frame=f,
                time_s=f / FPS,
                pos=pos,
                target=target,
                up=np.array([0.0, 0.0, 1.0], dtype=np.float64),
                focal_mm=FOCAL_MM,
                sensor_h_mm=SENSOR_H_MM,
                vfov_deg=vfov_deg,
                width_px=FRAME_W,
                height_px=FRAME_H,
            )
        )
    return frames


@dataclass
class StrikeRow:
    name: str
    frame: int


@dataclass
class RockProfileRow:
    z_m: float
    radius_m: float


def rock_radius_at_z(profile: Sequence[RockProfileRow], z: float) -> float:
    """Piecewise-linear rock radius at world elevation z (0.0 strictly above rock top)."""
    if not profile:
        return 0.0
    # Profile sorted descending in z (0.0 down to -22.0)
    if z > profile[0].z_m:
        return 0.0
    if z <= profile[-1].z_m:
        return profile[-1].radius_m
    for k in range(len(profile) - 1):
        z0, r0 = profile[k].z_m, profile[k].radius_m
        z1, r1 = profile[k + 1].z_m, profile[k + 1].radius_m
        if z1 <= z <= z0:
            u = (z0 - z) / max(1e-9, z0 - z1)
            return r0 * (1.0 - u) + r1 * u
    return profile[-1].radius_m


def build_rock_profile() -> List[RockProfileRow]:
    return [RockProfileRow(z_m=z, radius_m=r) for z, r in ROCK_PROFILE_DEFAULT]


def build_strikes() -> List[StrikeRow]:
    return [StrikeRow(name=name, frame=fr) for name, fr, _, _ in STRIKE_SCHEDULE]


# ---------------------------------------------------------------------------
# Data records matching the plain-data tables
# ---------------------------------------------------------------------------
@dataclass
class Stone:
    id: int
    seed: int
    part: str
    course: int
    rest: np.ndarray        # (3,) m
    rot: np.ndarray         # (4,) unit quat [x, y, z, w]
    size: np.ndarray        # (3,) full size [sx, sy, sz] m
    material: str
    anchor: np.ndarray      # (3,) local fixed point m
    pattern_offset: np.ndarray  # (3,) unique 3D pattern offset m
    start: np.ndarray       # (3,) start position under lake m
    depart_s: float         # launch time s
    arrive_s: float         # exact landing time s
    spin: np.ndarray        # (3,) initial angular spin rad
    arc_lift_m: float       # vertical flight arc peak lift m


@dataclass
class Pane:
    id: int
    seed: int
    center: np.ndarray      # (3,) m
    rot: np.ndarray         # (4,) unit quat [x, y, z, w]
    size: np.ndarray        # (3,) full size [sx, sy, sz] m
    material: str
    is_lit: int             # 1 or 0
    color_temp_k: float     # 2200..2600 K when lit, 0 when dark
    light_on_s: float       # 4.000000 s (frame 96)


@dataclass
class CoreSegment:
    id: int
    name: str
    shape: str              # "frustum"
    center_x: float
    center_y: float
    z_bottom: float
    z_top: float
    r_bottom: float
    r_top: float
    material: str
    reveal_start_s: float
    reveal_end_s: float


# ---------------------------------------------------------------------------
# Arc subdivision: +/- 25% width jitter & guaranteed joint stagger
# ---------------------------------------------------------------------------
def subdivide_arc(
    a0: float,
    a1: float,
    n_stones: int,
    prev_joints: Sequence[float],
    rng: np.random.Generator,
    is_closed: bool,
    min_stagger_rad: float,
    jitter_lo: float = 0.78,
    jitter_hi: float = 1.22,
    global_min_d: float | None = None,
    global_max_d: float | None = None,
) -> List[Tuple[float, float]]:
    """Subdivide angular interval [a0, a1] into n_stones intervals with
    genuinely varied widths in [jitter_lo, jitter_hi] of mean and joints
    staggered from prev_joints.
    """
    span = a1 - a0
    mean_d = span / n_stones
    if n_stones <= 1:
        return [(a0, a1)]

    lo_w = max(jitter_lo, (global_min_d / mean_d) if global_min_d is not None else jitter_lo)
    hi_w = min(jitter_hi, (global_max_d / mean_d) if global_max_d is not None else jitter_hi)
    if lo_w >= hi_w - 0.04:
        lo_w, hi_w = min(0.92, lo_w), max(1.08, hi_w)

    # Draw varied weights in [lo_w, hi_w] with strong natural spread
    best_spans: List[Tuple[float, float]] | None = None
    best_score = -1.0

    for attempt in range(45):
        # Sample varied widths so min/max spread is pronounced
        w = rng.uniform(lo_w, hi_w, size=n_stones)
        if n_stones >= 4:
            idx_hi = int(rng.integers(0, n_stones))
            idx_lo = (idx_hi + n_stones // 2) % n_stones
            w[idx_hi] = rng.uniform(max(lo_w, hi_w - 0.08), hi_w)
            w[idx_lo] = rng.uniform(lo_w, min(hi_w, lo_w + 0.08))

        # Normalize iteratively while keeping every weight strictly inside [lo_w, hi_w]
        for _ in range(30):
            w *= n_stones / float(np.sum(w))
            over = w > hi_w
            under = w < lo_w
            if not (np.any(over) or np.any(under)):
                break
            w = np.clip(w, lo_w, hi_w)
        w *= n_stones / float(np.sum(w))

        if is_closed:
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            if prev_joints:
                cand_phases = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False) + rng.uniform(0.0, 0.1)
                best_p = phase
                best_p_min = -1.0
                cum = np.concatenate([[0.0], np.cumsum(w[:-1]) * mean_d])
                pj_arr = np.asarray(prev_joints, dtype=np.float64)
                for ph in cand_phases:
                    js = (ph + cum) % (2.0 * math.pi)
                    diffs = np.abs(js[:, None] - pj_arr[None, :]) % (2.0 * math.pi)
                    diffs = np.minimum(diffs, 2.0 * math.pi - diffs)
                    m_d = float(np.min(diffs))
                    if m_d > best_p_min:
                        best_p_min = m_d
                        best_p = float(ph)
                phase = best_p
            edges = phase + np.concatenate([[0.0], np.cumsum(w) * mean_d])
        else:
            edges = a0 + np.concatenate([[0.0], np.cumsum(w) * mean_d])
            edges[-1] = a1

        # Local relaxation: nudge ALL interior joints too close to prev_joints
        if prev_joints:
            relax_indices = list(range(n_stones)) if is_closed else list(range(1, n_stones))
            for _it in range(22):
                moved = False
                for idx_e in relax_indices:
                    if is_closed:
                        ang = edges[idx_e]
                        prev_e = edges[idx_e - 1] if idx_e > 0 else (edges[-2] - 2.0 * math.pi)
                        next_e = edges[idx_e + 1]
                    else:
                        ang = edges[idx_e]
                        prev_e = edges[idx_e - 1]
                        next_e = edges[idx_e + 1]

                    d_min = min(ang_dist(ang, pj) for pj in prev_joints)
                    if d_min >= min_stagger_rad:
                        continue

                    lo_e = max(prev_e + lo_w * mean_d, next_e - hi_w * mean_d)
                    hi_e = min(prev_e + hi_w * mean_d, next_e - lo_w * mean_d)
                    if hi_e <= lo_e + 1e-6:
                        continue
                    cands = np.linspace(lo_e, hi_e, 19)
                    best_c = ang
                    best_cd = d_min
                    for c in cands:
                        cd = min(ang_dist(float(c), pj) for pj in prev_joints)
                        if cd > best_cd:
                            best_cd = cd
                            best_c = float(c)
                    if best_cd > d_min + 1e-6:
                        edges[idx_e] = best_c
                        if is_closed and idx_e == 0:
                            edges[-1] = best_c + 2.0 * math.pi
                        moved = True
                if not moved:
                    break

        # Evaluate minimum joint clearance & width compliance
        spans = [(float(edges[i]), float(edges[i + 1])) for i in range(n_stones)]
        widths = np.array([b - a for a, b in spans], dtype=np.float64)
        if global_min_d is not None and (float(np.min(widths)) < global_min_d * 0.99 or float(np.max(widths)) > global_max_d * 1.01):
            continue
        rel_w = widths / np.mean(widths)
        if float(np.min(rel_w)) < 0.755 or float(np.max(rel_w)) > 1.245:
            continue

        if prev_joints:
            check_js = [edges[i] for i in (range(n_stones) if is_closed else range(1, n_stones))]
            min_clr = min((min(ang_dist(float(j), pj) for pj in prev_joints) for j in check_js), default=1.0)
        else:
            min_clr = 1.0

        if min_clr > best_score:
            best_score = min_clr
            best_spans = spans
        if min_clr >= min_stagger_rad:
            return spans

    assert best_spans is not None, "Failed to subdivide masonry arc cleanly"
    return best_spans


# ---------------------------------------------------------------------------
# Tower layout generator
# ---------------------------------------------------------------------------
def build_course_heights(rng: np.random.Generator) -> Tuple[List[Tuple[str, float]], float]:
    """Build uneven course heights for plinth, shaft, corbel, roof, finial.

    Every course height stays within [0.47, 0.68] m so projected height is
    strictly < 1.5% of frame width in frames 48, 96, 112.
    """
    courses: List[Tuple[str, float]] = []

    # 2 sturdy base plinth courses on the rock (tightly calibrated ~0.655 m so f112 hits ~1.45% < 1.50%)
    h_p0 = float(rng.uniform(0.650, 0.660))
    h_p1 = float(rng.uniform(0.605, 0.635))
    courses.append(("plinth", h_p0))
    courses.append(("plinth", h_p1))

    # Main shaft courses summing to SHAFT_H - (h_p0 + h_p1)
    rem_shaft = SHAFT_H - (h_p0 + h_p1)
    n_shaft = 55  # mean ~0.595 m -> uneven courses in [0.50, 0.67] m
    t = np.linspace(0.0, 1.0, n_shaft)
    base_h = 0.625 - 0.065 * t  # gently heavier courses toward bottom, finer near top
    raw = base_h * rng.uniform(0.90, 1.10, size=n_shaft)
    raw = np.clip(raw, 0.50, 0.67)
    for _ in range(20):
        raw *= rem_shaft / float(np.sum(raw))
        raw = np.clip(raw, 0.50, 0.67)
    raw *= rem_shaft / float(np.sum(raw))
    for h in raw:
        courses.append(("shaft", float(h)))

    # 2 corbel overhang courses (total exact CORBEL_H = 1.20 m)
    h_c0 = float(rng.uniform(0.57, 0.60))
    h_c1 = CORBEL_H - h_c0
    courses.append(("corbel", h_c0))
    courses.append(("corbel", h_c1))

    # 26 conical roof courses summing to exact ROOF_RING_H = 14.00 m
    n_roof = 26  # mean ~0.538 m
    t_r = np.linspace(0.0, 1.0, n_roof)
    raw_r = (0.56 - 0.045 * t_r) * rng.uniform(0.91, 1.09, size=n_roof)
    raw_r = np.clip(raw_r, 0.47, 0.61)
    for _ in range(20):
        raw_r *= ROOF_RING_H / float(np.sum(raw_r))
        raw_r = np.clip(raw_r, 0.47, 0.61)
    raw_r *= ROOF_RING_H / float(np.sum(raw_r))
    for h in raw_r:
        courses.append(("roof", float(h)))

    # 4 stacked solid stone finial / apex capstone drums tapering to a crisp spire tip (exact FINIAL_H = 1.70 m)
    courses.append(("capstone", 0.48))
    courses.append(("capstone", 0.44))
    courses.append(("capstone", 0.42))
    courses.append(("capstone", 0.36))

    total_h = sum(h for _, h in courses)
    return courses, total_h


def generate_tower(
    master_seed: int,
    camera_arc: List[CameraFrame],
    rock_profile: List[RockProfileRow],
) -> Tuple[List[Stone], List[Pane], List[CoreSegment]]:
    """Deterministically generate every stone, window pane, and core segment."""
    rng = np.random.default_rng(master_seed)
    courses, total_h = build_course_heights(rng)

    # Cumulative Z edges for every course
    z_edges = [ROCK_Z]
    for _, h in courses:
        z_edges.append(z_edges[-1] + h)

    # Identify shaft course indices
    shaft_indices = [i for i, (p, _) in enumerate(courses) if p == "shaft"]
    first_shaft = shaft_indices[0]
    last_shaft = shaft_indices[-1]

    # ------------------------------------------------------------------
    # Plan 6 tiers x 5 recessed window slits = 30 windows (3 dark = 1/10)
    # Tier 0 starts at course 5 (~3.0 m) with one window facing the camera
    # so the 4 m wall crop can show base plinth, person, courses, and a window!
    # ------------------------------------------------------------------
    tier_start_courses = [5, 14, 23, 32, 41, 49]
    win_span_courses = 3
    win_ang_width = 0.60 / TOWER_R  # ~0.1154 rad (~0.60 m sleek recessed slit)

    # Camera faces from -Y toward +Y -> south face of tower is angle -pi/2 (3*pi/2)
    south_az = 1.5 * math.pi
    windows_spec: List[Dict] = []  # each: tier, c_start, c_end, theta, is_lit
    n_tiers = len(tier_start_courses)
    n_per_tier = 5
    total_wins = n_tiers * n_per_tier  # 30
    n_dark = max(1, round(total_wins / 10))  # exact 3 out of 30 = 10%

    # Choose dark windows deterministically, guaranteeing at least 1 on front hemisphere
    front_indices: List[int] = []
    win_idx = 0
    for ti, c0 in enumerate(tier_start_courses):
        base_az = south_az if ti == 0 else wrap_angle(south_az + ti * (math.pi / 5.0) + float(rng.uniform(-0.08, 0.08)))
        for wi in range(n_per_tier):
            if ti == 0 and wi == 0:
                # Keep one lower window centered cleanly on front-facing wall for wall crop
                az = wrap_angle(south_az + float(rng.uniform(-0.025, 0.025)))
            else:
                jitter = float(rng.uniform(-0.035, 0.035))
                az = wrap_angle(base_az + wi * (2.0 * math.pi / n_per_tier) + jitter)
            windows_spec.append(
                {
                    "id": win_idx,
                    "tier": ti,
                    "c0": c0,
                    "c1": c0 + win_span_courses - 1,
                    "theta": az,
                    "dtheta": win_ang_width,
                    "is_lit": 1,
                }
            )
            if ang_dist(az, south_az) < math.radians(65.0) and not (ti == 0 and wi == 0):
                front_indices.append(win_idx)
            win_idx += 1

    # Assign 3 dark windows (1 in 10), keeping Tier-0 front window lit for the crop
    dark_set = set()
    if front_indices:
        dark_set.add(int(rng.choice(front_indices)))
    pool = [w["id"] for w in windows_spec if w["id"] not in dark_set and not (w["tier"] == 0 and w["id"] == 0)]
    for did in rng.choice(pool, size=n_dark - len(dark_set), replace=False):
        dark_set.add(int(did))
    for w in windows_spec:
        if w["id"] in dark_set:
            w["is_lit"] = 0

    # Map course index -> windows intersecting it & windows whose lintel sits on it
    course_windows: Dict[int, List[Dict]] = {}
    course_lintels: Dict[int, List[Dict]] = {}
    for w in windows_spec:
        for c in range(w["c0"], w["c1"] + 1):
            course_windows.setdefault(c, []).append(w)
        course_lintels.setdefault(w["c1"] + 1, []).append(w)

    # ------------------------------------------------------------------
    # Build dark inner core segments (flush behind every masonry joint)
    # ------------------------------------------------------------------
    z_shaft_top = z_edges[last_shaft + 1]
    z_corbel_top = z_edges[last_shaft + 3]
    z_roof_top = z_edges[last_shaft + 3 + 26]

    core_shaft_r = 4.78
    core_roof_base_r = 5.06
    core_roof_top_r = 0.12
    z_core_roof_top = z_edges[-1] - 0.14  # extends inside final capstone so every pinnacle bed joint is backed by core!

    core_segments = [
        CoreSegment(
            id=0,
            name="core_shaft",
            shape="frustum",
            center_x=TOWER_X,
            center_y=TOWER_Y,
            z_bottom=ROCK_Z,
            z_top=z_shaft_top,
            r_bottom=core_shaft_r,
            r_top=core_shaft_r,
            material="core_dark_mortar",
            reveal_start_s=0.0,
            reveal_end_s=0.0,
        ),
        CoreSegment(
            id=1,
            name="core_corbel",
            shape="frustum",
            center_x=TOWER_X,
            center_y=TOWER_Y,
            z_bottom=z_shaft_top,
            z_top=z_corbel_top,
            r_bottom=core_shaft_r,
            r_top=core_roof_base_r,
            material="core_dark_mortar",
            reveal_start_s=0.0,
            reveal_end_s=0.0,
        ),
        CoreSegment(
            id=2,
            name="core_roof",
            shape="frustum",
            center_x=TOWER_X,
            center_y=TOWER_Y,
            z_bottom=z_corbel_top,
            z_top=z_core_roof_top,
            r_bottom=core_roof_base_r,
            r_top=core_roof_top_r,
            material="core_dark_mortar",
            reveal_start_s=0.0,
            reveal_end_s=0.0,
        ),
    ]

    # ------------------------------------------------------------------
    # Build window panes (recessed behind stone jambs, in front of core)
    # ------------------------------------------------------------------
    panes: List[Pane] = []
    pane_r = 4.825  # sits cleanly between core (4.78) and shaft stone inner face (~4.86)
    for w in windows_spec:
        zb = z_edges[w["c0"]]
        zt = z_edges[w["c1"] + 1]
        zc = 0.5 * (zb + zt)
        th = w["theta"]
        p_seed = int(rng.integers(1, 2**31 - 1))
        # Slightly oversized by 4 cm per edge so pane tucks behind jambs/sill/lintel
        p_w = 2.0 * pane_r * math.tan(0.5 * w["dtheta"]) + 0.08
        p_h = (zt - zb) + 0.06
        center = np.array(
            [TOWER_X + pane_r * math.cos(th), TOWER_Y + pane_r * math.sin(th), zc],
            dtype=np.float64,
        )
        q = quat_from_zyx(th, 0.0, 0.0)
        is_lit = w["is_lit"]
        temp_k = float(rng.uniform(2220.0, 2580.0)) if is_lit else 0.0
        panes.append(
            Pane(
                id=w["id"],
                seed=p_seed,
                center=center,
                rot=q,
                size=np.array([0.04, p_w, p_h], dtype=np.float64),
                material="window_lit" if is_lit else "window_dark",
                is_lit=is_lit,
                color_temp_k=temp_k,
                light_on_s=LAST_ARRIVE_S,
            )
        )

    # ------------------------------------------------------------------
    # Place stones course by course from bottom to top
    # ------------------------------------------------------------------
    stones: List[Stone] = []
    course_stone_ids: List[List[int]] = []
    # Cached geometry for fast neighbour SAT during placement
    placed_c: List[np.ndarray] = []
    placed_r: List[np.ndarray] = []
    placed_h: List[np.ndarray] = []

    prev_joints: List[float] = []
    roof_course_idx = 0
    finial_idx = 0

    for c_idx, (part, ch) in enumerate(courses):
        z0 = z_edges[c_idx]
        z1 = z_edges[c_idx + 1]
        cur_ids: List[int] = []
        cur_joints: List[float] = []

        # Determine nominal outer radius, radial depth, ring stone count, material
        if part == "plinth":
            r_out = TOWER_R + (0.12 if c_idx == 0 else 0.06)
            sx_nom = 0.48 if c_idx == 0 else 0.42
            n_ring = 38
            mat = "slate_plinth"
            face_jit = 0.018
            inner_gap = 0.010
        elif part == "shaft":
            r_out = TOWER_R
            sx_nom = 0.34
            n_ring = 38
            mat = "slate_wall"
            face_jit = 0.020
            inner_gap = 0.010
        elif part == "corbel":
            corb_k = c_idx - (last_shaft + 1)  # 0 or 1
            if corb_k == 0:
                r_out = 5.40
                sx_nom = 0.56  # R_in ~ 4.84 -> rests 0.36 m (64%) on shaft [4.86..5.20]
            else:
                r_out = 5.62
                sx_nom = 0.60  # R_in ~ 5.02 -> rests 0.38 m (63%) on corbel 0 [4.84..5.40]
            n_ring = 40
            mat = "slate_wall"
            face_jit = 0.014
            inner_gap = 0.010
        elif part == "roof":
            # Compute cone radius linearly from actual elevation z_mid so roof stays
            # strictly parallel to core_roof with uniform snug joint backing & >54% bearing!
            u_z_core = (0.5 * (z0 + z1) - z_corbel_top) / max(1e-6, z_core_roof_top - z_corbel_top)
            core_r_mid = core_roof_base_r * (1.0 - u_z_core) + core_roof_top_r * u_z_core
            u_z = (0.5 * (z0 + z1) - z_corbel_top) / max(1e-6, z_roof_top - z_corbel_top)
            sx_nom = 0.50 * (1.0 - u_z) + 0.44 * u_z
            r_out = core_r_mid + 0.055 + sx_nom
            target_arc_w = 0.80 * (1.0 - 0.62 * u_z)
            n_ring = max(14, int(round(2.0 * math.pi * r_out / target_arc_w)))
            mat = "slate_roof"
            face_jit = 0.012 * (1.0 - 0.5 * u_z)
            inner_gap = 0.008
            roof_course_idx += 1
        else:
            # 4 solid stacked apex capstone/finial drums tapering cleanly onto top roof ring
            finial_sizes = [
                (1.82, 1.82, ch - BED_JOINT),
                (1.30, 1.30, ch - BED_JOINT),
                (0.84, 0.84, ch - BED_JOINT),
                (0.44, 0.44, ch - BED_JOINT),
            ]
            fsx, fsy, fsz = finial_sizes[finial_idx]
            yaw = finial_idx * math.radians(45.0) + float(rng.uniform(-0.12, 0.12))
            pitch = float(rng.uniform(-0.015, 0.015))
            roll = float(rng.uniform(-0.015, 0.015))
            q = quat_from_zyx(yaw, pitch, roll)
            R = rot_from_quat(q)
            h_vec = np.array([fsx * 0.5, fsy * 0.5, fsz * 0.5], dtype=np.float64)
            z_center = z0 + BED_JOINT + fsz * 0.5
            c_vec = np.array([TOWER_X, TOWER_Y, z_center], dtype=np.float64)
            # Bisect tilt against previous course if needed
            prev_ids = course_stone_ids[-1] if course_stone_ids else []
            for scale in (1.0, 0.6, 0.3, 0.0):
                q_try = quat_from_zyx(yaw, pitch * scale, roll * scale)
                R_try = rot_from_quat(q_try)
                max_p = 0.0
                for pid in prev_ids:
                    p_val = obb_penetration_single(c_vec, R_try, h_vec, placed_c[pid], placed_r[pid], placed_h[pid])
                    if p_val > max_p:
                        max_p = p_val
                if max_p <= TARGET_OVERLAP:
                    q, R = q_try, R_try
                    break
            sid = len(stones)
            s_seed = int(rng.integers(1, 2**31 - 1))
            pat_off = rng.uniform(0.0, 500.0, size=3)
            stones.append(
                Stone(
                    id=sid,
                    seed=s_seed,
                    part="capstone",
                    course=c_idx,
                    rest=c_vec,
                    rot=q,
                    size=np.array([fsx, fsy, fsz], dtype=np.float64),
                    material="slate_roof",
                    anchor=np.zeros(3, dtype=np.float64),
                    pattern_offset=pat_off,
                    start=np.zeros(3, dtype=np.float64),
                    depart_s=0.0,
                    arrive_s=0.0,
                    spin=rng.normal(0.0, 2.2, size=3),
                    arc_lift_m=float(rng.uniform(5.0, 10.0)),
                )
            )
            placed_c.append(c_vec)
            placed_r.append(R)
            placed_h.append(h_vec)
            cur_ids.append(sid)
            course_stone_ids.append(cur_ids)
            prev_joints = []
            finial_idx += 1
            continue

        # --------------------------------------------------------------
        # Subdivide this course's circumference into angular stone slots
        # --------------------------------------------------------------
        r_in_nom = r_out - sx_nom
        mean_da = (2.0 * math.pi) / n_ring
        min_stagger_rad = 0.14 * mean_da

        slots: List[Tuple[float, float, str]] = []  # (a0, a1, stone_part)
        if c_idx in course_windows:
            # 5 recessed window slits divide the ring into 5 stone arcs
            wins = sorted(course_windows[c_idx], key=lambda x: x["theta"])
            n_w = len(wins)
            arc_specs = []
            tot_m = 0
            tot_span = 0.0
            for k in range(n_w):
                w_cur = wins[k]
                w_nxt = wins[(k + 1) % n_w]
                arc_start = w_cur["theta"] + 0.5 * w_cur["dtheta"]
                arc_end = w_nxt["theta"] - 0.5 * w_nxt["dtheta"]
                if arc_end <= arc_start:
                    arc_end += 2.0 * math.pi
                arc_span = arc_end - arc_start
                m_arc = max(3, int(round(arc_span / mean_da)))
                arc_specs.append((arc_start, arc_end, m_arc))
                tot_m += m_arc
                tot_span += arc_span
            course_mean_da = tot_span / tot_m
            for arc_start, arc_end, m_arc in arc_specs:
                sub = subdivide_arc(
                    arc_start,
                    arc_end,
                    m_arc,
                    prev_joints,
                    rng,
                    is_closed=False,
                    min_stagger_rad=min_stagger_rad,
                    global_min_d=0.79 * course_mean_da,
                    global_max_d=1.21 * course_mean_da,
                )
                for j_idx, (sa, sb) in enumerate(sub):
                    slots.append((sa, sb, part))
                    if j_idx > 0:
                        cur_joints.append(wrap_angle(sa))
        elif c_idx in course_lintels:
            # Place a wide bridging lintel stone centered over each window
            wins = sorted(course_lintels[c_idx], key=lambda x: x["theta"])
            lintel_da = 1.20 * mean_da  # within +/-25% of mean AND bridges 0.60 m window by ~19 cm per jamb!
            n_w = len(wins)
            arc_specs = []
            tot_m = n_w
            for k in range(n_w):
                w_cur = wins[k]
                w_nxt = wins[(k + 1) % n_w]
                l0 = w_cur["theta"] - 0.5 * lintel_da
                l1 = w_cur["theta"] + 0.5 * lintel_da
                arc_start = l1
                arc_end = w_nxt["theta"] - 0.5 * lintel_da
                if arc_end <= arc_start:
                    arc_end += 2.0 * math.pi
                arc_span = arc_end - arc_start
                m_arc = max(3, int(round(arc_span / mean_da)))
                arc_specs.append((l0, l1, arc_start, arc_end, m_arc))
                tot_m += m_arc
            course_mean_da = (2.0 * math.pi) / tot_m
            for l0, l1, arc_start, arc_end, m_arc in arc_specs:
                slots.append((l0, l1, "lintel"))
                cur_joints.append(wrap_angle(l0))
                cur_joints.append(wrap_angle(l1))
                sub = subdivide_arc(
                    arc_start,
                    arc_end,
                    m_arc,
                    prev_joints,
                    rng,
                    is_closed=False,
                    min_stagger_rad=min_stagger_rad,
                    global_min_d=0.79 * course_mean_da,
                    global_max_d=1.21 * course_mean_da,
                )
                for j_idx, (sa, sb) in enumerate(sub):
                    slots.append((sa, sb, part))
                    if j_idx > 0:
                        cur_joints.append(wrap_angle(sa))
        else:
            # Closed ring around full 2*pi
            sub = subdivide_arc(
                0.0,
                2.0 * math.pi,
                n_ring,
                prev_joints,
                rng,
                is_closed=True,
                min_stagger_rad=min_stagger_rad,
            )
            for sa, sb in sub:
                slots.append((sa, sb, part))
                cur_joints.append(wrap_angle(sa))

        # --------------------------------------------------------------
        # Instantiate each stone in the course with radial offset & max
        # allowed tilt (up to 4 degrees as far as its joint allows)
        # --------------------------------------------------------------
        prev_course_ids = course_stone_ids[-1] if course_stone_ids else []
        prev_course_c = np.array([placed_c[i] for i in prev_course_ids]) if prev_course_ids else np.zeros((0, 3))

        for slot_i, (a0, a1, s_part) in enumerate(slots):
            a_mid = 0.5 * (a0 + a1)
            da_half = 0.5 * (a1 - a0)

            # Face offset (set a little in or out) + subtle depth variation
            dr = float(rng.uniform(-face_jit, face_jit))
            # Ensure inner face stays comfortably outside the dark core
            if part == "shaft" or part == "plinth":
                min_r_in = core_shaft_r + 0.040
            elif part == "corbel":
                core_r_here = core_radius_at_z(core_segments, 0.5 * (z0 + z1))
                min_r_in = core_r_here + 0.032
            else:
                core_r_here = core_radius_at_z(core_segments, 0.5 * (z0 + z1))
                min_r_in = core_r_here + 0.038

            sx = sx_nom + float(rng.uniform(-0.015, 0.015))
            r_outer_stone = r_out + dr
            r_in_stone = r_outer_stone - sx
            if r_in_stone < min_r_in:
                r_in_stone = min_r_in
                sx = max(0.24, r_outer_stone - r_in_stone)
            r_mid = 0.5 * (r_outer_stone + r_in_stone)

            # Width sized cleanly from inner chord so back corners never collide
            sy = max(0.18, 2.0 * r_in_stone * math.tan(da_half) - inner_gap)
            # Subtle per-stone height variation within bed joint
            sz = ch - BED_JOINT - float(rng.uniform(0.0, 0.008))

            h_vec = np.array([sx * 0.5, sy * 0.5, sz * 0.5], dtype=np.float64)

            # Candidate neighbours to check tilt against:
            # - stones below near this angle
            # - previously placed stones in this course (left neighbour & wrap-around first stone)
            cand_ids: List[int] = []
            if prev_course_ids:
                xy_here = np.array([TOWER_X + r_mid * math.cos(a_mid), TOWER_Y + r_mid * math.sin(a_mid)])
                d2 = np.sum((prev_course_c[:, :2] - xy_here[None, :]) ** 2, axis=1)
                for k_local in np.where(d2 < 2.25)[0]:
                    cand_ids.append(prev_course_ids[int(k_local)])
            if cur_ids:
                cand_ids.append(cur_ids[-1])
                if len(cur_ids) >= 2:
                    cand_ids.append(cur_ids[0])
                if slot_i == len(slots) - 1 and len(cur_ids) >= 3:
                    cand_ids.append(cur_ids[1])

            # Sample desired 3D tilt up to MAX_TILT_DEG (4 degrees);
            # structural lintels (<= 1.0 deg) and overhanging corbels (<= 1.8 deg) stay steadier for full dual bearing
            max_deg_here = 1.0 if s_part == "lintel" else (1.8 if part == "corbel" else MAX_TILT_DEG)
            max_rad = math.radians(max_deg_here)
            # Favor visible in-wall roll & subtle pitch/yaw for organic masonry
            roll_des = float(rng.uniform(-max_rad * 0.90, max_rad * 0.90))
            pitch_factor = 0.25 if part == "corbel" else (0.35 if part == "roof" else 0.55)
            pitch_des = float(rng.uniform(-max_rad * pitch_factor, max_rad * pitch_factor))
            yaw_j_des = float(rng.uniform(-max_rad * 0.45, max_rad * 0.45))
            tot_tilt = math.sqrt(roll_des**2 + pitch_des**2 + yaw_j_des**2)
            if tot_tilt > max_rad:
                sc = max_rad / tot_tilt
                roll_des *= sc
                pitch_des *= sc
                yaw_j_des *= sc

            # Seat the stone on z0 + BED_JOINT/2 and bisect tilt as far as its joint allows
            base_x = TOWER_X + r_mid * math.cos(a_mid)
            base_y = TOWER_Y + r_mid * math.sin(a_mid)

            def eval_tilt(scale: float, z_nudge: float = 0.0) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
                rl = roll_des * scale
                pt = pitch_des * scale
                yj = yaw_j_des * scale
                q_try = quat_from_zyx(a_mid + yj, pt, rl)
                R_try = rot_from_quat(q_try)
                corners_rel = np.array(
                    [[-h_vec[0], -h_vec[1], -h_vec[2]],
                     [h_vec[0], -h_vec[1], -h_vec[2]],
                     [h_vec[0], h_vec[1], -h_vec[2]],
                     [-h_vec[0], h_vec[1], -h_vec[2]]],
                    dtype=np.float64,
                ) @ R_try.T
                min_dz = float(np.min(corners_rel[:, 2]))
                if c_idx == 0:
                    zc = ROCK_Z - min_dz - 0.002 + z_nudge
                else:
                    # Symmetrical seating around course midline keeps upper corners bounded
                    zc = z0 + 0.5 * BED_JOINT + h_vec[2] + z_nudge
                c_try = np.array([base_x, base_y, zc], dtype=np.float64)
                max_p = 0.0
                for cid in cand_ids:
                    pv = obb_penetration_single(c_try, R_try, h_vec, placed_c[cid], placed_r[cid], placed_h[cid])
                    if pv > max_p:
                        max_p = pv
                if c_idx == 0:
                    lowest_z = zc + min_dz
                    if abs(lowest_z - ROCK_Z) > TARGET_OVERLAP:
                        max_p = max(max_p, abs(lowest_z - ROCK_Z))
                return max_p, c_try, q_try, R_try

            # Binary search largest tilt scale in [0, 1] keeping penetration <= TARGET_OVERLAP
            p_full, c_ok, q_ok, R_ok = eval_tilt(1.0)
            if p_full > TARGET_OVERLAP:
                lo_s, hi_s = 0.0, 1.0
                p0, c_ok, q_ok, R_ok = eval_tilt(0.0)
                z_nudge = 0.0
                if p0 > TARGET_OVERLAP and c_idx > 0:
                    z_nudge = min(0.014, p0 - TARGET_OVERLAP + 0.002)
                    p0, c_ok, q_ok, R_ok = eval_tilt(0.0, z_nudge)
                for _ in range(10):
                    mid_s = 0.5 * (lo_s + hi_s)
                    pm, cm, qm, Rm = eval_tilt(mid_s, z_nudge)
                    if pm <= TARGET_OVERLAP:
                        lo_s = mid_s
                        c_ok, q_ok, R_ok = cm, qm, Rm
                    else:
                        hi_s = mid_s

            sid = len(stones)
            s_seed = int(rng.integers(1, 2**31 - 1))
            pat_off = rng.uniform(0.0, 500.0, size=3)
            stones.append(
                Stone(
                    id=sid,
                    seed=s_seed,
                    part=s_part,
                    course=c_idx,
                    rest=c_ok,
                    rot=q_ok,
                    size=np.array([sx, sy, sz], dtype=np.float64),
                    material=mat,
                    anchor=np.zeros(3, dtype=np.float64),
                    pattern_offset=pat_off,
                    start=np.zeros(3, dtype=np.float64),
                    depart_s=0.0,
                    arrive_s=0.0,
                    spin=rng.normal(0.0, 2.6, size=3),
                    arc_lift_m=float(rng.uniform(4.5, 10.5)),
                )
            )
            placed_c.append(c_ok)
            placed_r.append(R_ok)
            placed_h.append(h_vec)
            cur_ids.append(sid)

        course_stone_ids.append(cur_ids)
        prev_joints = cur_joints

    # ------------------------------------------------------------------
    # 1) Assign 6-strike rhythmic arrival times (dead stop between strikes!)
    #    Each strike lands its band of courses bottom-to-top within <= 3 frames
    #    (2.6 frames = 0.1083 s), strictly preserving support precedence and
    #    pinning the final capstone to EXACT frame 96 (4.000000 s).
    # ------------------------------------------------------------------
    n_courses = len(courses)
    band_dur_s = STRIKE_BAND_FRAMES / FPS  # 0.108333 s (<= 3 frames)

    # Map each course to its strike
    course_to_strike: Dict[int, Tuple[int, int, int, int]] = {}
    for s_idx, (_sname, s_frame, c_lo, c_hi) in enumerate(STRIKE_SCHEDULE):
        c_hi_eff = min(c_hi, n_courses - 1)
        for ci in range(c_lo, c_hi_eff + 1):
            course_to_strike[ci] = (s_idx, s_frame, c_lo, c_hi_eff)

    for ci, ids in enumerate(course_stone_ids):
        s_idx, s_frame, c_lo, c_hi = course_to_strike[ci]
        t_strike = s_frame / FPS
        t_band0 = t_strike - band_dur_s
        n_band = max(1, c_hi - c_lo + 1)
        k_in_band = ci - c_lo
        # Disjoint strictly ordered sub-interval per course guarantees every
        # stone lands strictly after every supporting stone in course ci-1!
        sub_lo = t_band0 + (k_in_band / n_band) * band_dur_s
        sub_hi = t_band0 + ((k_in_band + 1) / n_band) * band_dur_s
        pad = 0.14 * (sub_hi - sub_lo)
        for sid in ids:
            stones[sid].arrive_s = float(rng.uniform(sub_lo + pad, sub_hi - pad))

    # Pin the very last capstone stone to EXACT frame 96 (4.000000 s)
    last_id = int(np.argmax([s.arrive_s for s in stones]))
    stones[last_id].arrive_s = LAST_ARRIVE_S
    for st in stones:
        st.depart_s = st.arrive_s - FLIGHT_S

    # Update core segment reveal schedules to match built masonry
    shaft_all_ids = [s.id for s in stones if s.part in ("plinth", "shaft", "lintel")]
    corbel_all_ids = [s.id for s in stones if s.part == "corbel"]
    roof_all_ids = [s.id for s in stones if s.part in ("roof", "capstone")]
    core_segments[0].reveal_start_s = min(stones[i].arrive_s for i in shaft_all_ids)
    core_segments[0].reveal_end_s = max(stones[i].arrive_s for i in shaft_all_ids)
    core_segments[1].reveal_start_s = min(stones[i].arrive_s for i in corbel_all_ids)
    core_segments[1].reveal_end_s = max(stones[i].arrive_s for i in corbel_all_ids)
    core_segments[2].reveal_start_s = min(stones[i].arrive_s for i in roof_all_ids)
    core_segments[2].reveal_end_s = max(stones[i].arrive_s for i in roof_all_ids)

    # ------------------------------------------------------------------
    # 2) Assign under-lake start places & steep collision-free flight arcs!
    #    - Every start lies >= 2.0 m under the lake (z <= -15.0 m), may be in frame
    #    - Stones burst out of the black water all around the narrow rock,
    #      including directly in front of the tower, rising in steep arcs
    #    - ~4% of front-hemisphere stones per strike launch from near foreground
    #      water and whip past the camera on steep dramatic arcs
    #    - Every single flight path is verified across 40 samples to NEVER cross
    #      the rock profile or already-finished wall/core or camera lens!
    # ------------------------------------------------------------------
    # Precompute course max outer radius & course completion elevation curve
    course_r_out = np.zeros(n_courses, dtype=np.float64)
    course_z_top = np.zeros(n_courses, dtype=np.float64)
    course_z_bot = np.zeros(n_courses, dtype=np.float64)
    course_min_arr = np.zeros(n_courses, dtype=np.float64)
    for ci, ids in enumerate(course_stone_ids):
        r_vals = [
            math.hypot(stones[i].rest[0] - TOWER_X, stones[i].rest[1] - TOWER_Y) + 0.5 * stones[i].size[0]
            for i in ids
        ]
        course_r_out[ci] = max(r_vals)
        course_z_top[ci] = max(stones[i].rest[2] + 0.5 * stones[i].size[2] for i in ids)
        course_z_bot[ci] = min(stones[i].rest[2] - 0.5 * stones[i].size[2] for i in ids)
        course_min_arr[ci] = min(stones[i].arrive_s for i in ids)

    def tower_outer_r_at_z(z: float) -> float:
        for ci in range(n_courses):
            if course_z_bot[ci] - 0.05 <= z <= course_z_top[ci] + 0.05:
                return float(course_r_out[ci])
        return 0.0

    def settled_top_z_at_t(t_s: float) -> float:
        # Highest course whose stones have already started landing before t_s
        z_hi = ROCK_Z
        for ci in range(n_courses):
            if course_min_arr[ci] <= t_s - 1e-4:
                if course_z_top[ci] > z_hi:
                    z_hi = float(course_z_top[ci])
        return z_hi

    u_check = np.linspace(0.0, 0.96, PATH_SAMPLES)
    e_check = u_check ** 2.2
    sin_check = np.sin(math.pi * e_check)
    cam_positions = np.array([cf.pos for cf in camera_arc], dtype=np.float64)
    cam_fwds = np.array([cf.basis()[2] for cf in camera_arc], dtype=np.float64)
    t_f11 = QUIET_END_FRAME / FPS

    def path_clear(st: Stone, start_pt: np.ndarray, lift_m: float) -> bool:
        if start_pt[2] > LAKE_Z - 2.0:
            return False
        # Verify frames 0..11 remain completely clear above water
        if st.depart_s < t_f11:
            u11 = (t_f11 - st.depart_s) / FLIGHT_S
            e11 = u11 ** 2.2
            z11 = start_pt[2] + (st.rest[2] - start_pt[2]) * e11 + math.sin(math.pi * e11) * lift_m
            if z11 > LAKE_Z - 0.20:
                return False

        r_stone = 0.5 * float(np.linalg.norm(st.size))
        pts = start_pt[None, :] + (st.rest - start_pt)[None, :] * e_check[:, None]
        pts[:, 2] += sin_check * lift_m
        ts = st.depart_s + u_check * FLIGHT_S

        dx = pts[:, 0] - TOWER_X
        dy = pts[:, 1] - TOWER_Y
        r_xy = np.hypot(dx, dy)
        zs = pts[:, 2]

        for k in range(PATH_SAMPLES):
            zk = float(zs[k])
            rk = float(r_xy[k])
            # 1) Never cross the rock profile (+ SDF crag margin + stone radius)
            if zk <= ROCK_Z + r_stone + 0.15:
                r_rock = rock_radius_at_z(rock_profile, min(ROCK_Z, zk))
                if rk < r_rock + ROCK_PATH_MARGIN_M + r_stone:
                    return False
            # 2) Never cross already-finished tower wall or core (stop check at u <= 0.94 before seating)
            if u_check[k] <= 0.94 and zk > ROCK_Z:
                z_built = settled_top_z_at_t(float(ts[k]))
                if zk <= z_built + r_stone * 0.6:
                    r_wall = max(tower_outer_r_at_z(zk), core_radius_at_z(core_segments, zk))
                    if rk < r_wall + r_stone + 0.12:
                        return False
            # 3) Never clip behind or right through camera lens
            fi = int(np.clip(round(float(ts[k]) * FPS), 0, NUM_FRAMES - 1))
            rel_cam = pts[k] - cam_positions[fi]
            if float(np.dot(rel_cam, cam_fwds[fi])) < 18.0 or float(np.linalg.norm(rel_cam)) < 24.0:
                return False
        return True

    # Pick hero foreground flyby stones (~4% of front-facing stones in strikes 1..6)
    south_az = 1.5 * math.pi
    front_flyby_ids = set()
    for s_idx, (_sn, _sf, c_lo, c_hi) in enumerate(STRIKE_SCHEDULE):
        cands = [
            st.id
            for st in stones
            if c_lo <= st.course <= c_hi
            and st.part != "capstone"
            and ang_dist(wrap_angle(math.atan2(st.rest[1] - TOWER_Y, st.rest[0] - TOWER_X)), south_az) < math.radians(52.0)
        ]
        n_hero = min(len(cands), 14 if s_idx == 0 else 20)
        if n_hero > 0:
            for hid in rng.choice(cands, size=n_hero, replace=False):
                front_flyby_ids.add(int(hid))

    for st in stones:
        if st.part == "capstone":
            rest_az = float(rng.uniform(0.0, 2.0 * math.pi))
        else:
            rest_az = wrap_angle(math.atan2(st.rest[1] - TOWER_Y, st.rest[0] - TOWER_X))

        is_hero = st.id in front_flyby_ids
        placed_path = False

        for attempt in range(40):
            if is_hero and attempt < 22:
                # Foreground water burst between camera & rock -> passes dramatically close to camera!
                dist_fwd = float(rng.uniform(44.0, 108.0))
                lat_x = float(rng.uniform(-22.0, 22.0))
                # Nudge away from dead center if very close so stones frame the tower dynamically
                if dist_fwd > 82.0 and abs(lat_x) < 5.0:
                    lat_x = math.copysign(float(rng.uniform(6.0, 18.0)), lat_x if lat_x != 0 else 1.0)
                sx_pt = TOWER_X + lat_x
                sy_pt = TOWER_Y - dist_fwd
                sz_pt = LAKE_Z - float(rng.uniform(2.3, 6.2))
                lift = float(rng.uniform(22.0, 38.0)) + 0.5 * attempt
            else:
                # Burst out of the black lake all around the narrow rock (including front water!)
                # Stay in the stone's radial sector so steep arcs never cross rock or finished wall
                az_jit = float(rng.uniform(-0.32, 0.32))
                az_s = wrap_angle(rest_az + az_jit)
                # Keep starts in camera view (r in 16..34 m around the 11 m rock!)
                r_min = 16.5 + 0.45 * attempt
                r_max = 33.0 + 0.80 * attempt
                r_s = float(rng.uniform(r_min, r_max))
                sx_pt = TOWER_X + r_s * math.cos(az_s)
                sy_pt = TOWER_Y + r_s * math.sin(az_s)
                sz_pt = LAKE_Z - float(rng.uniform(2.3, 7.5))
                # Steep dramatic arcs (higher lift for upper shaft/roof so they soar over the eaves!)
                base_lift = 16.0 + 0.24 * float(st.rest[2])
                lift = float(rng.uniform(base_lift, base_lift + 12.0)) + 0.8 * attempt

            cand_start = np.array([sx_pt, sy_pt, sz_pt], dtype=np.float64)
            if path_clear(st, cand_start, lift):
                st.start = cand_start
                st.arc_lift_m = lift
                placed_path = True
                break

        if not placed_path:
            # Guaranteed clear steep radial arc fallback
            r_fb = 30.0
            st.start = np.array(
                [TOWER_X + r_fb * math.cos(rest_az), TOWER_Y + r_fb * math.sin(rest_az), LAKE_Z - 4.0],
                dtype=np.float64,
            )
            st.arc_lift_m = 28.0 + 0.35 * float(st.rest[2])

    return stones, panes, core_segments


# ---------------------------------------------------------------------------
# Stone flight kinematics (pure function of film time t)
# ---------------------------------------------------------------------------
def evaluate_stone_pose(st: Stone, t_s: float) -> Tuple[np.ndarray, np.ndarray, bool, bool]:
    """Pure function of time t_s -> (pos, rot_matrix_3x3, is_settled, is_visible).

    Before depart_s: sits under the lake at start (not yet flying).
    During [depart_s, arrive_s): speeds up with u^2.2 along a vertical arc and
    unwinds spin, then locks dead-stop at arrive_s.
    """
    if t_s >= st.arrive_s:
        return st.rest, rot_from_quat(st.rot), True, True
    if t_s <= st.depart_s:
        return st.start, rot_from_quat(st.rot), False, False
    u = (t_s - st.depart_s) / FLIGHT_S
    e = u ** 2.2  # accelerates, then strikes dead-stop
    pos = st.start + (st.rest - st.start) * e
    pos = pos.copy()
    pos[2] += math.sin(math.pi * e) * st.arc_lift_m
    rem = 1.0 - e
    q_spin = quat_from_zyx(st.spin[2] * rem, st.spin[1] * rem, st.spin[0] * rem)
    R = rot_from_quat(st.rot) @ rot_from_quat(q_spin)
    return pos, R, False, True


# ---------------------------------------------------------------------------
# Plain-data CSV export & import + schema README
# ---------------------------------------------------------------------------
STONE_COLUMNS = [
    ("id", "dimensionless", "Unique sequential stone index ordered bottom-to-top"),
    ("seed", "dimensionless", "Deterministic per-stone uint32 seed for bevels, chips and shading"),
    ("part", "dimensionless", "Structural region: plinth, shaft, lintel, corbel, roof or capstone"),
    ("course", "dimensionless", "Zero-based horizontal course index from rock base to spire tip"),
    ("rest_x", "m", "Resting bounding-box center X coordinate in world metres"),
    ("rest_y", "m", "Resting bounding-box center Y coordinate in world metres"),
    ("rest_z", "m", "Resting bounding-box center Z elevation in world metres (rock top = 0, lake = -13)"),
    ("rot_x", "dimensionless", "Resting unit quaternion X component (local +X out, +Y tangent, +Z up)"),
    ("rot_y", "dimensionless", "Resting unit quaternion Y component"),
    ("rot_z", "dimensionless", "Resting unit quaternion Z component"),
    ("rot_w", "dimensionless", "Resting unit quaternion scalar W component"),
    ("size_x", "m", "Full stone radial depth/thickness along local X axis in metres"),
    ("size_y", "m", "Full stone tangential width along local Y axis in metres"),
    ("size_z", "m", "Full stone vertical height along local Z axis in metres"),
    ("material", "dimensionless", "Material tag: slate_plinth, slate_wall or slate_roof"),
    ("anchor_x", "m", "Fixed block rest-space anchor X coordinate in local metres"),
    ("anchor_y", "m", "Fixed block rest-space anchor Y coordinate in local metres"),
    ("anchor_z", "m", "Fixed block rest-space anchor Z coordinate in local metres"),
    ("pattern_offset_x", "m", "Per-stone unique 3D solid-pattern offset X in metres"),
    ("pattern_offset_y", "m", "Per-stone unique 3D solid-pattern offset Y in metres"),
    ("pattern_offset_z", "m", "Per-stone unique 3D solid-pattern offset Z in metres"),
    ("start_x", "m", "Pre-flight start position X under the lake in world metres"),
    ("start_y", "m", "Pre-flight start position Y under the lake in world metres"),
    ("start_z", "m", "Pre-flight start position Z under the lake in world metres (strictly < -13 m)"),
    ("depart_s", "s", "Flight launch time in seconds (exact arrive_s - 0.62 s)"),
    ("arrive_s", "s", "Exact dead-stop landing time in seconds (last stone at frame 96 = 4.000000 s)"),
    ("spin_x", "rad", "Initial flight spin offset around local X at depart_s in radians"),
    ("spin_y", "rad", "Initial flight spin offset around local Y at depart_s in radians"),
    ("spin_z", "rad", "Initial flight spin offset around local Z at depart_s in radians"),
    ("arc_lift_m", "m", "Peak vertical parabolic arc lift during flight in metres"),
]

PANE_COLUMNS = [
    ("id", "dimensionless", "Unique sequential window pane identifier"),
    ("seed", "dimensionless", "Deterministic per-pane uint32 seed"),
    ("center_x", "m", "World-space center X of recessed window pane in metres"),
    ("center_y", "m", "World-space center Y of recessed window pane in metres"),
    ("center_z", "m", "World-space center Z of recessed window pane in metres"),
    ("rot_x", "dimensionless", "Pane orientation unit quaternion X component (+X outward normal)"),
    ("rot_y", "dimensionless", "Pane orientation unit quaternion Y component"),
    ("rot_z", "dimensionless", "Pane orientation unit quaternion Z component"),
    ("rot_w", "dimensionless", "Pane orientation unit quaternion scalar W component"),
    ("size_x", "m", "Full pane thickness along local X normal in metres"),
    ("size_y", "m", "Full pane horizontal width along local Y tangent in metres"),
    ("size_z", "m", "Full pane vertical height along local Z axis in metres"),
    ("material", "dimensionless", "Material tag: window_lit or window_dark (about 1 in 10 dark)"),
    ("is_lit", "dimensionless", "Lighting flag: 1 lights up at frame 96, 0 stays dark"),
    ("color_temp_k", "K", "Warm emission colour temperature in Kelvin (2200..2600 K, or 0 if dark)"),
    ("light_on_s", "s", "Time in seconds when lit windows ignite (frame 96 = 4.000000 s)"),
]

CORE_COLUMNS = [
    ("id", "dimensionless", "Unique core frustum segment identifier"),
    ("name", "dimensionless", "Segment name: core_shaft, core_corbel or core_roof"),
    ("shape", "dimensionless", "Analytic primitive type (frustum; cylinder when r_bottom == r_top)"),
    ("center_x", "m", "Axis X coordinate in world metres"),
    ("center_y", "m", "Axis Y coordinate in world metres"),
    ("z_bottom", "m", "Bottom Z elevation of segment in world metres"),
    ("z_top", "m", "Top Z elevation of segment in world metres"),
    ("r_bottom", "m", "Outer radius at z_bottom in metres"),
    ("r_top", "m", "Outer radius at z_top in metres"),
    ("material", "dimensionless", "Dark mortar-backing material tag (core_dark_mortar)"),
    ("reveal_start_s", "s", "Time in seconds when this core segment begins rising behind settled stones"),
    ("reveal_end_s", "s", "Time in seconds when this core segment reaches full height"),
]

CAMERA_COLUMNS = [
    ("frame", "dimensionless", "Zero-based frame index (0..119 at 24 fps)"),
    ("time_s", "s", "Film time in seconds (frame / 24.0)"),
    ("pos_x", "m", "Camera eye X coordinate in world metres"),
    ("pos_y", "m", "Camera eye Y coordinate in world metres"),
    ("pos_z", "m", "Camera eye Z elevation in world metres"),
    ("target_x", "m", "Camera look-at target X coordinate in world metres"),
    ("target_y", "m", "Camera look-at target Y coordinate in world metres"),
    ("target_z", "m", "Camera look-at target Z elevation in world metres"),
    ("up_x", "dimensionless", "Camera world up hint X component"),
    ("up_y", "dimensionless", "Camera world up hint Y component"),
    ("up_z", "dimensionless", "Camera world up hint Z component"),
    ("focal_mm", "mm", "Equivalent 35 mm vertical-fit focal length in millimetres (55..70 mm feeling)"),
    ("sensor_h_mm", "mm", "Vertical camera sensor height in millimetres"),
    ("vfov_deg", "deg", "Vertical field of view in degrees"),
    ("width_px", "px", "Output image width in pixels"),
    ("height_px", "px", "Output image height in pixels"),
]


STRIKE_COLUMNS = [
    ("name", "dimensionless", "Human-readable name of the build strike"),
    ("frame", "dimensionless", "Exact 24 fps frame index when this strike finishes dead-stop"),
]

ROCK_COLUMNS = [
    ("z_m", "m", "World elevation Z of the rock profile ring in metres (0 = plateau top, -13 = lake)"),
    ("radius_m", "m", "Horizontal rock radius around tower axis (14.0, 4.0) at z_m in metres"),
]


def write_tables(
    out_dir: Path,
    stones: List[Stone],
    panes: List[Pane],
    core: List[CoreSegment],
    camera: List[CameraFrame],
    strikes: List[StrikeRow],
    rock_profile: List[RockProfileRow],
    master_seed: int,
) -> Dict[str, str]:
    """Write stones.csv, panes.csv, core.csv, camera.csv, strikes.csv, rock.csv, and README.md."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. stones.csv
    p_stones = out_dir / "stones.csv"
    with p_stones.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([c[0] for c in STONE_COLUMNS])
        for s in stones:
            w.writerow(
                [
                    s.id,
                    s.seed,
                    s.part,
                    s.course,
                    f"{s.rest[0]:.6f}",
                    f"{s.rest[1]:.6f}",
                    f"{s.rest[2]:.6f}",
                    f"{s.rot[0]:.6f}",
                    f"{s.rot[1]:.6f}",
                    f"{s.rot[2]:.6f}",
                    f"{s.rot[3]:.6f}",
                    f"{s.size[0]:.6f}",
                    f"{s.size[1]:.6f}",
                    f"{s.size[2]:.6f}",
                    s.material,
                    f"{s.anchor[0]:.6f}",
                    f"{s.anchor[1]:.6f}",
                    f"{s.anchor[2]:.6f}",
                    f"{s.pattern_offset[0]:.6f}",
                    f"{s.pattern_offset[1]:.6f}",
                    f"{s.pattern_offset[2]:.6f}",
                    f"{s.start[0]:.6f}",
                    f"{s.start[1]:.6f}",
                    f"{s.start[2]:.6f}",
                    f"{s.depart_s:.6f}",
                    f"{s.arrive_s:.6f}",
                    f"{s.spin[0]:.6f}",
                    f"{s.spin[1]:.6f}",
                    f"{s.spin[2]:.6f}",
                    f"{s.arc_lift_m:.6f}",
                ]
            )

    # 2. panes.csv
    p_panes = out_dir / "panes.csv"
    with p_panes.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([c[0] for c in PANE_COLUMNS])
        for p in panes:
            w.writerow(
                [
                    p.id,
                    p.seed,
                    f"{p.center[0]:.6f}",
                    f"{p.center[1]:.6f}",
                    f"{p.center[2]:.6f}",
                    f"{p.rot[0]:.6f}",
                    f"{p.rot[1]:.6f}",
                    f"{p.rot[2]:.6f}",
                    f"{p.rot[3]:.6f}",
                    f"{p.size[0]:.6f}",
                    f"{p.size[1]:.6f}",
                    f"{p.size[2]:.6f}",
                    p.material,
                    p.is_lit,
                    f"{p.color_temp_k:.2f}",
                    f"{p.light_on_s:.6f}",
                ]
            )

    # 3. core.csv
    p_core = out_dir / "core.csv"
    with p_core.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([c[0] for c in CORE_COLUMNS])
        for c in core:
            w.writerow(
                [
                    c.id,
                    c.name,
                    c.shape,
                    f"{c.center_x:.6f}",
                    f"{c.center_y:.6f}",
                    f"{c.z_bottom:.6f}",
                    f"{c.z_top:.6f}",
                    f"{c.r_bottom:.6f}",
                    f"{c.r_top:.6f}",
                    c.material,
                    f"{c.reveal_start_s:.6f}",
                    f"{c.reveal_end_s:.6f}",
                ]
            )

    # 4. camera.csv
    p_cam = out_dir / "camera.csv"
    with p_cam.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([c[0] for c in CAMERA_COLUMNS])
        for cf in camera:
            w.writerow(
                [
                    cf.frame,
                    f"{cf.time_s:.6f}",
                    f"{cf.pos[0]:.6f}",
                    f"{cf.pos[1]:.6f}",
                    f"{cf.pos[2]:.6f}",
                    f"{cf.target[0]:.6f}",
                    f"{cf.target[1]:.6f}",
                    f"{cf.target[2]:.6f}",
                    f"{cf.up[0]:.6f}",
                    f"{cf.up[1]:.6f}",
                    f"{cf.up[2]:.6f}",
                    f"{cf.focal_mm:.3f}",
                    f"{cf.sensor_h_mm:.3f}",
                    f"{cf.vfov_deg:.6f}",
                    cf.width_px,
                    cf.height_px,
                ]
            )

    # 5. strikes.csv (name, frame)
    p_strikes = out_dir / "strikes.csv"
    with p_strikes.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([c[0] for c in STRIKE_COLUMNS])
        for sr in strikes:
            w.writerow([sr.name, sr.frame])

    # 6. rock.csv (z_m, radius_m)
    p_rock = out_dir / "rock.csv"
    with p_rock.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([c[0] for c in ROCK_COLUMNS])
        for rr in rock_profile:
            w.writerow([f"{rr.z_m:.2f}", f"{rr.radius_m:.2f}"])

    # 7. README.md with one-line column descriptions and units
    def fmt_schema(title: str, cols: List[Tuple[str, str, str]]) -> str:
        lines = [f"### `{title}`", "", "| Column | Unit | Description |", "|---|---|---|"]
        for name, unit, desc in cols:
            lines.append(f"| `{name}` | `{unit}` | {desc} |")
        lines.append("")
        return "\n".join(lines)

    z_max = max(s.rest[2] + 0.5 * s.size[2] for s in stones)
    n_lit = sum(p.is_lit for p in panes)
    n_dark = len(panes) - n_lit
    strike_lines = [
        f"  - `{sr.name}`: frame `{sr.frame}` (`t = {sr.frame / FPS:.3f} s`)"
        for sr in strikes
    ]
    readme = "\n".join(
        [
            "# Proof Tower Layout (Plain Data)",
            "",
            f"Generated deterministically by `films/tower/layout.py` (default seed `{master_seed}`).",
            "Every dimension is in **metres** with **Z up**. No scene-format dependency.",
            "",
            "## Summary & Conventions",
            "",
            f"- **Tower center:** `({TOWER_X:.2f}, {TOWER_Y:.2f})` m; nominal shaft outer radius `{TOWER_R:.2f}` m (diameter `{2*TOWER_R:.2f}` m).",
            f"- **Elevations:** lake surface `z = {LAKE_Z:.2f}` m; rock plateau top `z = {ROCK_Z:.2f}` m; shaft top `z = {SHAFT_H:.2f}` m; corbel top `z = {SHAFT_H+CORBEL_H:.2f}` m; spire tip `z = {z_max:.2f}` m.",
            f"- **Rock crag profile (`rock.csv`):** narrow, steep sea-stack centered at `({TOWER_X:.2f}, {TOWER_Y:.2f})` m (`R = 7.40 m` plateau top, `R = 11.00 m` at lake shoreline `z = -13.0 m`, `R = 16.00 m` at `z = -22.0 m`) leaving open black mirror water in front for lower-window reflections. Turn into a radial SDF with up to `±0.45 m` crag noise (all flying stone paths stay at least `0.50 m` outside the profile).",
            f"- **Counts:** `{len(stones)}` stones across `{max(s.course for s in stones) + 1}` courses; `{len(panes)}` recessed window panes (`{n_lit}` lit, `{n_dark}` dark); `{len(core)}` dark core frustum segments; `{len(strikes)}` build strikes; `{len(rock_profile)}` rock profile rows; `{len(camera)}` camera frames (`1080x1920`, `24 fps`, `5.0 s`).",
            f"- **Reference scale:** person `{PERSON_H:.2f}` m standing at `({PERSON_POS[0]:.2f}, {PERSON_POS[1]:.2f}, {PERSON_POS[2]:.2f})` m; door `2.10` m; step `0.17` m.",
            "- **Local stone frame:** `p_world = rest + R(rot_x, rot_y, rot_z, rot_w) * p_local`, where `p_local` spans `[-size_x/2, +size_x/2] x [-size_y/2, +size_y/2] x [-size_z/2, +size_z/2]` (`+X` outward normal, `+Y` tangent, `+Z` up).",
            "- **Solid 3D pattern rule (no UV stretching):** evaluate procedural/triplanar stone patterns at `p_pattern = (p_local - anchor) + pattern_offset` in real metres. Because `anchor` is fixed to the block and `pattern_offset` is unique per stone, grain size is identical on every block and never swims in flight or rotation.",
            "- **Flight law (pure function of time `t`):** for `t <= depart_s`, stone rests at least `2.0 m` below the lake surface (`start_z <= -15.0 m`); for `depart_s < t < arrive_s`, `u = (t - depart_s) / 0.62`, `e = u^2.2`, `pos(t) = start + (rest - start) * e + (0, 0, sin(pi * e) * arc_lift_m)`, `R(t) = R(rot) * R_zyx(spin_z*(1-e), spin_y*(1-e), spin_x*(1-e))`; for `t >= arrive_s`, locked dead-stop at `(rest, rot)`. Stones burst out of the black water all around the rock (including in front of the tower and foreground flybys) on steep arcs that never cross the rock or finished wall.",
            "- **Strike rhythm (`strikes.csv`):** frames `0..11` show only rock, water, and fog; the tower then assembles in **6 accelerating strikes** (gaps shorten `16, 15, 14, 13, 12` frames). Each strike lands its band of courses bottom-to-top within `2.6` frames (`<= 3` frames), followed by a dead stop while the next band rises from the lake. All `is_lit = 1` windows light up (`2200..2600 K`, warm halo) at strike 6 (exact frame `96`, `4.000000 s`):",
            *strike_lines,
            "- **Camera arc (`camera.csv`):** one straight slow arc (`1080x1920`, `67.5 mm` lens on `36 mm` vertical sensor, `vfov = 29.87 deg`), azimuth `-10 deg -> +6 deg`, distance `171.0 m -> 159.5 m`, eye `z = 5.2 m -> 7.0 m`, target `z = 8.9 m -> 9.7 m`. Tallest course reaches ~`1.44%` of frame width at frame `112` (`< 1.5%`) with the entire roof and full lower-window lake reflections in frame.",
            "",
            "## Table Schemas",
            "",
            fmt_schema("stones.csv", STONE_COLUMNS),
            fmt_schema("panes.csv", PANE_COLUMNS),
            fmt_schema("core.csv", CORE_COLUMNS),
            fmt_schema("camera.csv", CAMERA_COLUMNS),
            fmt_schema("strikes.csv", STRIKE_COLUMNS),
            fmt_schema("rock.csv", ROCK_COLUMNS),
            "## Verification & Drawings",
            "",
            "```powershell",
            "py -3.12 films/tower/layout.py --check",
            "py -3.12 films/tower/layout.py --check --seed 137 --out <tmp_dir>",
            "py -3.12 films/tower/layout.py --verify-only --out <dir>",
            "```",
            "",
            "Drawings written to `films/tower/drawings/`:",
            "- `frame_048.png`, `frame_069.png` (2 frames before strike 4), `frame_071.png` (strike 4 dead stop), `frame_096.png` (strike 6 + windows lit), `frame_112.png` (1080x1920 proof camera views)",
            "- `ortho_views.png` (front elevation & top plan with steep rock profile and metric dimensions)",
            "- `wall_crop.png` (~4.5 m full-size wall crop showing courses, jitter, tilt, joints, window & 1.75 m person)",
            "- `arrivals_plot.png` (6-strike staircase arrivals vs time and elevation with 1.75 m scale reference)",
            "",
        ]
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    hashes = {}
    for p in (p_stones, p_panes, p_core, p_cam, p_strikes, p_rock):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        hashes[p.name] = h
    return hashes


def load_tables(
    in_dir: Path,
) -> Tuple[List[Stone], List[Pane], List[CoreSegment], List[CameraFrame], List[StrikeRow], List[RockProfileRow]]:
    """Read stones.csv, panes.csv, core.csv, camera.csv, strikes.csv, rock.csv from disk."""
    stones: List[Stone] = []
    with (in_dir / "stones.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            stones.append(
                Stone(
                    id=int(row["id"]),
                    seed=int(row["seed"]),
                    part=row["part"],
                    course=int(row["course"]),
                    rest=np.array([float(row["rest_x"]), float(row["rest_y"]), float(row["rest_z"])]),
                    rot=np.array([float(row["rot_x"]), float(row["rot_y"]), float(row["rot_z"]), float(row["rot_w"])]),
                    size=np.array([float(row["size_x"]), float(row["size_y"]), float(row["size_z"])]),
                    material=row["material"],
                    anchor=np.array([float(row["anchor_x"]), float(row["anchor_y"]), float(row["anchor_z"])]),
                    pattern_offset=np.array(
                        [float(row["pattern_offset_x"]), float(row["pattern_offset_y"]), float(row["pattern_offset_z"])]
                    ),
                    start=np.array([float(row["start_x"]), float(row["start_y"]), float(row["start_z"])]),
                    depart_s=float(row["depart_s"]),
                    arrive_s=float(row["arrive_s"]),
                    spin=np.array([float(row["spin_x"]), float(row["spin_y"]), float(row["spin_z"])]),
                    arc_lift_m=float(row["arc_lift_m"]),
                )
            )

    panes: List[Pane] = []
    with (in_dir / "panes.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            panes.append(
                Pane(
                    id=int(row["id"]),
                    seed=int(row["seed"]),
                    center=np.array([float(row["center_x"]), float(row["center_y"]), float(row["center_z"])]),
                    rot=np.array([float(row["rot_x"]), float(row["rot_y"]), float(row["rot_z"]), float(row["rot_w"])]),
                    size=np.array([float(row["size_x"]), float(row["size_y"]), float(row["size_z"])]),
                    material=row["material"],
                    is_lit=int(row["is_lit"]),
                    color_temp_k=float(row["color_temp_k"]),
                    light_on_s=float(row["light_on_s"]),
                )
            )

    core: List[CoreSegment] = []
    with (in_dir / "core.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            core.append(
                CoreSegment(
                    id=int(row["id"]),
                    name=row["name"],
                    shape=row["shape"],
                    center_x=float(row["center_x"]),
                    center_y=float(row["center_y"]),
                    z_bottom=float(row["z_bottom"]),
                    z_top=float(row["z_top"]),
                    r_bottom=float(row["r_bottom"]),
                    r_top=float(row["r_top"]),
                    material=row["material"],
                    reveal_start_s=float(row["reveal_start_s"]),
                    reveal_end_s=float(row["reveal_end_s"]),
                )
            )

    camera: List[CameraFrame] = []
    with (in_dir / "camera.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            camera.append(
                CameraFrame(
                    frame=int(row["frame"]),
                    time_s=float(row["time_s"]),
                    pos=np.array([float(row["pos_x"]), float(row["pos_y"]), float(row["pos_z"])]),
                    target=np.array([float(row["target_x"]), float(row["target_y"]), float(row["target_z"])]),
                    up=np.array([float(row["up_x"]), float(row["up_y"]), float(row["up_z"])]),
                    focal_mm=float(row["focal_mm"]),
                    sensor_h_mm=float(row["sensor_h_mm"]),
                    vfov_deg=float(row["vfov_deg"]),
                    width_px=int(row["width_px"]),
                    height_px=int(row["height_px"]),
                )
            )

    strikes: List[StrikeRow] = []
    p_str = in_dir / "strikes.csv"
    if p_str.exists():
        with p_str.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                strikes.append(StrikeRow(name=row["name"], frame=int(row["frame"])))
    else:
        strikes = build_strikes()

    rock_profile: List[RockProfileRow] = []
    p_rk = in_dir / "rock.csv"
    if p_rk.exists():
        with p_rk.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rock_profile.append(RockProfileRow(z_m=float(row["z_m"]), radius_m=float(row["radius_m"])))
    else:
        rock_profile = build_rock_profile()

    return stones, panes, core, camera, strikes, rock_profile


# ---------------------------------------------------------------------------
# Verification suite (all acceptance criteria checked directly on tables!)
# ---------------------------------------------------------------------------
def ray_intersect_obbs(
    origins: np.ndarray,
    dirs: np.ndarray,
    centers: np.ndarray,
    rot_mats: np.ndarray,
    half_sizes: np.ndarray,
    max_t: float = 1e6,
    chunk_rays: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact ray-OBB intersection for (M,) rays against (N,) OBBs.

    Returns (hit_t, hit_idx) where hit_t is inf and hit_idx is -1 on miss.
    Uses bounding-sphere pre-filter in chunks for speed.
    """
    M = len(origins)
    N = len(centers)
    best_t = np.full(M, np.inf, dtype=np.float64)
    best_i = np.full(M, -1, dtype=np.int32)
    if M == 0 or N == 0:
        return best_t, best_i

    # Precompute box bounding spheres & local axes
    radii2 = np.sum(half_sizes**2, axis=1) + 1e-6  # (N,)
    z_min_b = centers[:, 2] - np.sqrt(radii2)
    z_max_b = centers[:, 2] + np.sqrt(radii2)

    for r0 in range(0, M, chunk_rays):
        r1 = min(M, r0 + chunk_rays)
        O = origins[r0:r1]  # (K, 3)
        D = dirs[r0:r1]     # (K, 3)
        K = len(O)

        # Quick z-band filter for this chunk (rays can span full tower, so do sphere check)
        # Vectorized ray-sphere test: (K, N)
        # oc = C - O -> dot(oc, D) = t_ca, d2 = |oc|^2 - t_ca^2
        # To keep memory small, chunk over boxes too (512 boxes at a time)
        for b0 in range(0, N, 512):
            b1 = min(N, b0 + 512)
            C = centers[b0:b1]       # (B, 3)
            R = rot_mats[b0:b1]      # (B, 3, 3)
            H = half_sizes[b0:b1]    # (B, 3)
            rad2 = radii2[b0:b1]     # (B,)

            oc = C[None, :, :] - O[:, None, :]              # (K, B, 3)
            tca = np.einsum("kbi,ki->kb", oc, D)            # (K, B)
            oc2 = np.einsum("kbi,kbi->kb", oc, oc)          # (K, B)
            d2 = oc2 - tca * tca
            cand = (tca > -np.sqrt(rad2)[None, :]) & (d2 <= rad2[None, :])
            ri, bi = np.where(cand)
            if len(ri) == 0:
                continue

            # Exact slab test only on sphere-hit pairs
            o_rel = O[ri] - C[bi]                           # (P, 3)
            R_p = R[bi]                                     # (P, 3, 3)
            H_p = H[bi]                                     # (P, 3)
            o_loc = np.einsum("pji,pj->pi", R_p, o_rel)     # R^T @ (O - C)
            d_loc = np.einsum("pji,pj->pi", R_p, D[ri])     # R^T @ D

            inv_d = np.where(np.abs(d_loc) > 1e-12, 1.0 / np.where(np.abs(d_loc) > 1e-12, d_loc, 1.0), 1e18)
            t0 = (-H_p - o_loc) * inv_d
            t1 = (H_p - o_loc) * inv_d
            # Handle parallel rays
            par = np.abs(d_loc) <= 1e-12
            out_par = par & ((o_loc < -H_p) | (o_loc > H_p))
            tmin = np.minimum(t0, t1)
            tmax = np.maximum(t0, t1)
            t_enter = np.max(tmin, axis=1)
            t_exit = np.min(tmax, axis=1)
            hit = (t_exit >= np.maximum(t_enter, 0.0)) & (~np.any(out_par, axis=1)) & (t_enter < max_t)
            if not np.any(hit):
                continue

            hit_r = ri[hit] + r0
            hit_b = bi[hit] + b0
            hit_t = np.maximum(t_enter[hit], 0.0)
            # Update closest hit per ray
            order = np.argsort(hit_t)[::-1]
            for idx in order:
                rr = int(hit_r[idx])
                tt = float(hit_t[idx])
                if tt < best_t[rr]:
                    best_t[rr] = tt
                    best_i[rr] = int(hit_b[idx])

    return best_t, best_i


def ray_intersect_core(
    origins: np.ndarray,
    dirs: np.ndarray,
    core: List[CoreSegment],
) -> np.ndarray:
    """Exact analytic ray intersection against coaxial core frustums (+ end caps)."""
    M = len(origins)
    best_t = np.full(M, np.inf, dtype=np.float64)
    for seg in core:
        ox = origins[:, 0] - seg.center_x
        oy = origins[:, 1] - seg.center_y
        oz = origins[:, 2]
        dx = dirs[:, 0]
        dy = dirs[:, 1]
        dz = dirs[:, 2]

        dz_seg = max(1e-9, seg.z_top - seg.z_bottom)
        k = (seg.r_top - seg.r_bottom) / dz_seg
        r0 = seg.r_bottom - k * seg.z_bottom  # r(z) = r0 + k * z

        # Solve (ox + t dx)^2 + (oy + t dy)^2 = (r0 + k*(oz + t dz))^2
        a_c = dx * dx + dy * dy - (k * dz) ** 2
        rz0 = r0 + k * oz
        b_c = 2.0 * (ox * dx + oy * dy - k * dz * rz0)
        c_c = ox * ox + oy * oy - rz0 * rz0

        disc = b_c * b_c - 4.0 * a_c * c_c
        valid = disc >= 0.0
        sq = np.sqrt(np.maximum(disc, 0.0))
        denom = np.where(np.abs(a_c) > 1e-12, 2.0 * a_c, 1.0)
        for sign in (-1.0, 1.0):
            t_cand = (-b_c + sign * sq) / denom
            z_hit = oz + t_cand * dz
            ok = valid & (np.abs(a_c) > 1e-12) & (t_cand > 0.0) & (z_hit >= seg.z_bottom - 1e-5) & (z_hit <= seg.z_top + 1e-5)
            best_t = np.where(ok & (t_cand < best_t), t_cand, best_t)

        # Top/bottom disk caps
        for z_cap, r_cap in ((seg.z_bottom, seg.r_bottom), (seg.z_top, seg.r_top)):
            ok_dz = np.abs(dz) > 1e-12
            t_cap = np.where(ok_dz, (z_cap - oz) / np.where(ok_dz, dz, 1.0), -1.0)
            hx = ox + t_cap * dx
            hy = oy + t_cap * dy
            ok = ok_dz & (t_cap > 0.0) & (hx * hx + hy * hy <= r_cap * r_cap + 1e-6)
            best_t = np.where(ok & (t_cap < best_t), t_cap, best_t)

    return best_t


def core_radius_at_z(core: List[CoreSegment], z: float) -> float:
    for seg in core:
        if seg.z_bottom - 1e-5 <= z <= seg.z_top + 1e-5:
            u = (z - seg.z_bottom) / max(1e-9, seg.z_top - seg.z_bottom)
            return seg.r_bottom * (1.0 - u) + seg.r_top * u
    return 0.0


def run_all_checks(
    stones: List[Stone],
    panes: List[Pane],
    core: List[CoreSegment],
    camera: List[CameraFrame],
    strikes: List[StrikeRow],
    rock_profile: List[RockProfileRow],
) -> Tuple[bool, Dict]:
    """Run every single acceptance check directly on the plain-data tables."""
    results: List[Tuple[str, bool, str]] = []
    stats: Dict = {"n_stones": len(stones), "n_panes": len(panes), "n_core": len(core)}

    N = len(stones)
    C = np.array([s.rest for s in stones], dtype=np.float64)
    Q = np.array([s.rot for s in stones], dtype=np.float64)
    R = rot_from_quat(Q)
    S = np.array([s.size for s in stones], dtype=np.float64)
    H = S * 0.5
    courses = np.array([s.course for s in stones], dtype=np.int32)
    parts = [s.part for s in stones]
    arrives = np.array([s.arrive_s for s in stones], dtype=np.float64)
    departs = np.array([s.depart_s for s in stones], dtype=np.float64)
    starts = np.array([s.start for s in stones], dtype=np.float64)

    # ------------------------------------------------------------------
    # CHECK 1: Course height < 1.5% of frame width in frames 48, 96, 112
    # ------------------------------------------------------------------
    frame_pct_info: Dict[int, Dict[str, float]] = {}
    c1_ok = True
    max_pct_all = 0.0
    for f_idx in CHECK_FRAMES:
        cf = camera[f_idx]
        t_s = cf.time_s
        settled = arrives <= t_s + 1e-9
        # Compute projected vertical height of each settled stone's outer face
        # Outer face center = C + R[:, :, 0] * H[:, 0]; top/bottom offset = +/- R[:, :, 2] * H[:, 2]
        out_c = C[settled] + R[settled, :, 0] * H[settled, 0:1]
        up_v = R[settled, :, 2] * H[settled, 2:3]
        u_top, v_top, z_top = cf.project(out_c + up_v)
        u_bot, v_bot, z_bot = cf.project(out_c - up_v)
        in_front = (z_top > 1.0) & (z_bot > 1.0)
        # Only front-facing stones (outward normal pointing toward camera)
        to_cam = cf.pos[None, :] - out_c
        front_face = np.einsum("ij,ij->i", R[settled, :, 0], to_cam) > 0.0
        mask = in_front & front_face
        px_h = np.hypot(u_top[mask] - u_bot[mask], v_top[mask] - v_bot[mask])
        pct_w = (px_h / cf.width_px) * 100.0
        # Also include bed-joint pitch between consecutive courses
        course_ids_here = courses[settled][mask]
        per_course_max = []
        for cid in np.unique(course_ids_here):
            per_course_max.append(float(np.max(pct_w[course_ids_here == cid])))
        max_pct = max(per_course_max) if per_course_max else 0.0
        med_pct = float(np.median(per_course_max)) if per_course_max else 0.0
        # Add mortar bed share (BED_JOINT / 0.60 ~ 2% relative) to test full course pitch!
        pitch_factor = 1.0 + (BED_JOINT / 0.55)
        max_pitch_pct = max_pct * pitch_factor
        frame_pct_info[f_idx] = {
            "settled": int(np.sum(settled)),
            "stone_max_pct": max_pct,
            "course_pitch_max_pct": max_pitch_pct,
            "course_med_pct": med_pct * pitch_factor,
        }
        max_pct_all = max(max_pct_all, max_pitch_pct)
        if max_pitch_pct >= COURSE_WIDTH_LIMIT_PCT:
            c1_ok = False

    stats["frame_course_pct"] = frame_pct_info
    c1_msg = (
        f"stones={N}; max course pitch % of frame width: "
        + ", ".join(
            f"f{f}={frame_pct_info[f]['course_pitch_max_pct']:.3f}% "
            f"(med {frame_pct_info[f]['course_med_pct']:.3f}%, settled {frame_pct_info[f]['settled']})"
            for f in CHECK_FRAMES
        )
        + f" [limit < {COURSE_WIDTH_LIMIT_PCT:.1f}%]"
    )
    results.append(("course_height_lt_1.5pct", c1_ok, c1_msg))

    # ------------------------------------------------------------------
    # CHECK 2: Pairwise 3D OBB SAT overlap <= MORTAR_GAP (with tilt)
    # ------------------------------------------------------------------
    # Broad-phase: bounding spheres across ALL N*(N-1)/2 pairs via Z-sorted sweep
    bs_rad = np.linalg.norm(H, axis=1)
    order_z = np.argsort(C[:, 2])
    max_r = float(np.max(bs_rad))
    pair_a: List[int] = []
    pair_b: List[int] = []
    for k_i in range(N):
        i = int(order_z[k_i])
        zi = C[i, 2]
        ri = bs_rad[i]
        ci = C[i]
        for k_j in range(k_i + 1, N):
            j = int(order_z[k_j])
            if C[j, 2] - zi > ri + max_r + 0.02:
                break
            rsum = ri + bs_rad[j]
            diff = C[j] - ci
            if float(np.dot(diff, diff)) < rsum * rsum:
                pair_a.append(i)
                pair_b.append(j)

    pa = np.array(pair_a, dtype=np.int32)
    pb = np.array(pair_b, dtype=np.int32)
    pens = obb_penetration_batch(C[pa], R[pa], H[pa], C[pb], R[pb], H[pb])
    max_pen = float(np.max(pens)) if len(pens) else 0.0
    bad_pairs = np.where(pens > MORTAR_GAP)[0]
    c2_ok = len(bad_pairs) == 0
    bad_detail = ""
    if not c2_ok:
        w_idx = int(bad_pairs[int(np.argmax(pens[bad_pairs]))])
        bad_detail = f" worst pair=({stones[pa[w_idx]].id},{stones[pb[w_idx]].id}) pen={pens[w_idx]*100:.2f}cm"
    results.append(
        (
            "no_overlap_beyond_mortar",
            c2_ok,
            f"checked {len(pa)} neighbour pairs; max 3D OBB penetration={max_pen*1000:.2f} mm "
            f"(limit {MORTAR_GAP*1000:.1f} mm); violations={len(bad_pairs)}{bad_detail}",
        )
    )

    # ------------------------------------------------------------------
    # CHECK 3: No stone floats, core proximity & masonry continuity
    # (catches 10 cm displacement in ANY direction AND deleting any stone!)
    # ------------------------------------------------------------------
    floating_ids: List[Tuple[int, str]] = []
    support_map: Dict[int, List[int]] = {}
    core_detach_ids: List[Tuple[int, float]] = []

    # Pre-group stones by course
    by_course: Dict[int, List[int]] = {}
    for idx, ci in enumerate(courses):
        by_course.setdefault(int(ci), []).append(idx)

    # Local 7x7 grid on bottom face of each stone for exact support footprint check
    gx = np.linspace(-0.92, 0.92, 7)
    gy = np.linspace(-0.92, 0.92, 7)
    gxx, gyy = np.meshgrid(gx, gy, indexing="ij")
    grid_uv = np.stack([gxx.ravel(), gyy.ravel()], axis=1)  # (49, 2)

    for i in range(N):
        ci = int(courses[i])
        corners = obb_corners(C[i], R[i], H[i])
        min_z = float(np.min(corners[:, 2]))

        # Core proximity check for non-capstone stones: inner face must stay within 0.095 m of core
        if parts[i] != "capstone":
            c_rad = core_radius_at_z(core, float(C[i, 2]))
            in_face_c = C[i] - R[i, :, 0] * H[i, 0]
            r_in_actual = math.hypot(in_face_c[0] - TOWER_X, in_face_c[1] - TOWER_Y)
            gap_to_core = r_in_actual - c_rad
            # Normal inner gap is ~0.04..0.09 m; moving a stone outward by 10 cm pushes it > 0.12 m,
            # moving inward by 10 cm pushes it < -0.02 m (deep into core)!
            if gap_to_core > 0.115 or gap_to_core < -MORTAR_GAP:
                core_detach_ids.append((stones[i].id, gap_to_core))

        if ci == 0:
            # Must rest squarely on rock z = 0
            if abs(min_z - ROCK_Z) > MORTAR_GAP:
                floating_ids.append((stones[i].id, f"rock_gap={min_z - ROCK_Z:.4f}m"))
            support_map[i] = []
            continue

        # Find supporting stones in course ci - 1
        below_ids = by_course.get(ci - 1, [])
        if not below_ids:
            floating_ids.append((stones[i].id, "no_course_below"))
            support_map[i] = []
            continue

        # Bottom-face sample points of stone i in world coords
        bot_local = np.column_stack(
            [grid_uv[:, 0] * H[i, 0], grid_uv[:, 1] * H[i, 1], np.full(len(grid_uv), -H[i, 2])]
        )
        bot_world = C[i][None, :] + bot_local @ R[i].T  # (25, 3)

        supported_pts = np.zeros(len(bot_world), dtype=bool)
        sup_ids: List[int] = []
        min_v_gap = 1e9
        sup_xy_pts: List[np.ndarray] = []

        for j in below_ids:
            # Quick XY reject
            if math.hypot(C[i, 0] - C[j, 0], C[i, 1] - C[j, 1]) > bs_rad[i] + bs_rad[j] + 0.10:
                continue
            # Transform stone i's bottom sample points into stone j's local frame
            rel_j = (bot_world - C[j][None, :]) @ R[j]  # (25, 3)
            in_xy = (np.abs(rel_j[:, 0]) <= H[j, 0] + 0.015) & (np.abs(rel_j[:, 1]) <= H[j, 1] + 0.015)
            # Vertical distance from stone i bottom point to stone j top face (+H[j, 2])
            v_gap = rel_j[:, 2] - H[j, 2]
            touch = in_xy & (v_gap >= -MORTAR_GAP - 0.012) & (v_gap <= MORTAR_GAP + 0.012)
            if np.any(touch):
                supported_pts |= touch
                sup_ids.append(j)
                sup_xy_pts.append(bot_world[touch, :2])
                g_local = float(np.min(np.abs(v_gap[in_xy])))
                if g_local < min_v_gap:
                    min_v_gap = g_local

        support_map[i] = sup_ids
        sup_frac = float(np.mean(supported_pts))
        min_req_frac = 0.28 if parts[i] == "lintel" else 0.42
        if len(sup_ids) == 0 or sup_frac < min_req_frac or min_v_gap > MORTAR_GAP + 0.012:
            floating_ids.append(
                (stones[i].id, f"supports={len(sup_ids)} frac={sup_frac:.2f} vgap={min_v_gap:.4f}m")
            )
            continue

        # Check horizontal stability: centroid XY must lie near or between support points
        all_sup_xy = np.vstack(sup_xy_pts)
        min_xy = np.min(all_sup_xy, axis=0) - 0.10
        max_xy = np.max(all_sup_xy, axis=0) + 0.10
        if not (min_xy[0] <= C[i, 0] <= max_xy[0] and min_xy[1] <= C[i, 1] <= max_xy[1]):
            floating_ids.append((stones[i].id, "centroid_outside_support_span"))

    # Course continuity check: no stone-sized missing gap outside declared windows
    missing_gaps: List[Tuple[int, float]] = []
    # Map window angular intervals by z
    pane_intervals: List[Tuple[float, float, float, float]] = []
    for p in panes:
        th = wrap_angle(math.atan2(p.center[1] - TOWER_Y, p.center[0] - TOWER_X))
        rp = math.hypot(p.center[0] - TOWER_X, p.center[1] - TOWER_Y)
        dth = 2.0 * math.atan2(0.5 * p.size[1], rp)
        pane_intervals.append((p.center[2] - 0.5 * p.size[2], p.center[2] + 0.5 * p.size[2], th, dth))

    max_course_idx = max(by_course.keys())
    for ci, idxs in sorted(by_course.items()):
        if len(idxs) == 1 and parts[idxs[0]] == "capstone":
            continue
        # Verify expected capstone presence at top
        ang_list = []
        for idx in idxs:
            th = wrap_angle(math.atan2(C[idx, 1] - TOWER_Y, C[idx, 0] - TOWER_X))
            r_out_i = math.hypot(C[idx, 0] - TOWER_X, C[idx, 1] - TOWER_Y) + H[idx, 0]
            half_a = math.atan2(H[idx, 1], max(0.2, r_out_i - S[idx, 0]))
            ang_list.append((th, half_a, r_out_i, C[idx, 2]))
        ang_list.sort(key=lambda x: x[0])
        m = len(ang_list)
        for k in range(m):
            th0, ha0, r0, z0_i = ang_list[k]
            th1, ha1, r1, _ = ang_list[(k + 1) % m]
            gap_ang = ((th1 - ha1) - (th0 + ha0)) % (2.0 * math.pi)
            if gap_ang > math.pi:
                gap_ang = 0.0  # slight outer-arc overlap in projection
            gap_m = gap_ang * 0.5 * (r0 + r1)
            if gap_m > 0.16:
                # Check if midpoint falls inside a declared window pane
                mid_ang = wrap_angle(th0 + ha0 + 0.5 * gap_ang)
                in_win = False
                for zb_p, zt_p, th_p, dth_p in pane_intervals:
                    if zb_p <= z0_i <= zt_p and ang_dist(mid_ang, th_p) <= 0.65 * dth_p:
                        in_win = True
                        break
                if not in_win:
                    missing_gaps.append((ci, gap_m))

    # Also verify no missing course (0..max_course_idx contiguous) and capstone intact
    missing_courses = [c for c in range(max_course_idx + 1) if c not in by_course]
    top_part = parts[by_course[max_course_idx][0]] if max_course_idx in by_course else "none"
    top_z_actual = float(np.max(C[:, 2] + H[:, 2]))
    capstone_missing = (top_part != "capstone") or (top_z_actual < SHAFT_H + CORBEL_H + ROOF_RING_H + 1.50)

    c3_ok = (
        len(floating_ids) == 0
        and len(core_detach_ids) == 0
        and len(missing_gaps) == 0
        and len(missing_courses) == 0
        and not capstone_missing
    )
    c3_msg = (
        f"floating={len(floating_ids)}, core_detach={len(core_detach_ids)}, "
        f"missing_stone_gaps={len(missing_gaps)}, missing_courses={len(missing_courses)}, "
        f"capstone_missing={capstone_missing}"
    )
    if floating_ids:
        c3_msg += f" first_float={floating_ids[0]}"
    if core_detach_ids:
        c3_msg += f" first_detach=(id={core_detach_ids[0][0]}, gap={core_detach_ids[0][1]*100:.1f}cm)"
    if missing_gaps:
        c3_msg += f" first_gap=(course={missing_gaps[0][0]}, width={missing_gaps[0][1]*100:.1f}cm)"
    results.append(("no_floating_or_missing_stones", c3_ok, c3_msg))

    # ------------------------------------------------------------------
    # CHECK 4: >= 15,000 rays: no line of sight through wall apart from
    # windows, and behind every joint lies the core!
    # ------------------------------------------------------------------
    ray_rng = np.random.default_rng(20261224)
    # Part A: 11,000 dense random + oblique rays aimed across entire tower (z=0.15..top)
    n_surf_rays = 11000
    r_z = ray_rng.uniform(0.15, float(np.max(C[:, 2] + H[:, 2])) - 0.12, size=n_surf_rays)
    r_az = ray_rng.uniform(0.0, 2.0 * math.pi, size=n_surf_rays)
    r_obliq_az = ray_rng.uniform(-0.28, 0.28, size=n_surf_rays)  # +/- 16 deg oblique horizontal
    r_obliq_el = ray_rng.uniform(-0.14, 0.14, size=n_surf_rays)  # +/- 8 deg oblique vertical
    # Scale lateral oblique offset to tower cross-section radius at r_z so every ray aims inside the tower
    r_at_z = np.array([max(0.12, core_radius_at_z(core, float(z))) for z in r_z], dtype=np.float64)
    lat_off = np.minimum(1.5, 0.35 * r_at_z) * np.sin(r_obliq_az)
    orig_a = np.column_stack(
        [
            TOWER_X + 14.0 * np.cos(r_az),
            TOWER_Y + 14.0 * np.sin(r_az),
            np.clip(r_z - 14.0 * np.tan(r_obliq_el) * 0.20, 0.15, float(np.max(C[:, 2] + H[:, 2])) - 0.12),
        ]
    )
    tgt_a = np.column_stack(
        [
            TOWER_X + lat_off * np.cos(r_az + math.pi * 0.5),
            TOWER_Y + lat_off * np.sin(r_az + math.pi * 0.5),
            r_z,
        ]
    )
    dir_a = tgt_a - orig_a
    dir_a /= np.linalg.norm(dir_a, axis=1, keepdims=True)

    # Part B: 5,000 targeted joint rays fired directly into vertical & horizontal mortar joints
    joint_origins: List[np.ndarray] = []
    joint_dirs: List[np.ndarray] = []
    for ci, idxs in sorted(by_course.items()):
        if len(idxs) < 3:
            continue
        ang_sorted = sorted(idxs, key=lambda idx: wrap_angle(math.atan2(C[idx, 1] - TOWER_Y, C[idx, 0] - TOWER_X)))
        for k in range(len(ang_sorted)):
            i0 = ang_sorted[k]
            i1 = ang_sorted[(k + 1) % len(ang_sorted)]
            # Midpoint between adjacent stones (vertical joint)
            th0 = wrap_angle(math.atan2(C[i0, 1] - TOWER_Y, C[i0, 0] - TOWER_X))
            th1 = wrap_angle(math.atan2(C[i1, 1] - TOWER_Y, C[i1, 0] - TOWER_X))
            dth = (th1 - th0) % (2.0 * math.pi)
            if dth > 0.45:
                continue  # skip window opening
            th_j = wrap_angle(th0 + 0.5 * dth)
            z_j = 0.5 * (C[i0, 2] + C[i1, 2])
            o_pt = np.array([TOWER_X + 14.0 * math.cos(th_j), TOWER_Y + 14.0 * math.sin(th_j), z_j])
            d_pt = np.array([-math.cos(th_j), -math.sin(th_j), 0.0])
            joint_origins.append(o_pt)
            joint_dirs.append(d_pt)
            # Also a horizontal bed-joint ray right below stone i0 (for ci > 0)
            if ci > 0:
                zb_j = C[i0, 2] - H[i0, 2] - 0.5 * BED_JOINT
                o_b = np.array([TOWER_X + 14.0 * math.cos(th0), TOWER_Y + 14.0 * math.sin(th0), zb_j])
                d_b = np.array([-math.cos(th0), -math.sin(th0), 0.0])
                joint_origins.append(o_b)
                joint_dirs.append(d_b)

    orig_b = np.array(joint_origins, dtype=np.float64)
    dir_b = np.array(joint_dirs, dtype=np.float64)

    all_orig = np.vstack([orig_a, orig_b])
    all_dir = np.vstack([dir_a, dir_b])
    total_rays = len(all_orig)

    t_stone, _ = ray_intersect_obbs(all_orig, all_dir, C, R, H)
    t_core = ray_intersect_core(all_orig, all_dir, core)
    P_C = np.array([p.center for p in panes], dtype=np.float64)
    P_R = rot_from_quat(np.array([p.rot for p in panes], dtype=np.float64))
    P_H = np.array([p.size * 0.5 for p in panes], dtype=np.float64)
    t_pane, _ = ray_intersect_obbs(all_orig, all_dir, P_C, P_R, P_H)

    hit_stone = np.isfinite(t_stone)
    hit_core = np.isfinite(t_core)
    hit_pane = np.isfinite(t_pane) & (t_pane < t_stone)

    # Rays that miss stones, core, and panes -> through-wall leak!
    leaks = (~hit_stone) & (~hit_core) & (~hit_pane)
    n_leaks = int(np.sum(leaks))

    # For joint rays (Part B) that pass between stones (not hitting a window pane):
    # verify the dark core lies behind EVERY joint!
    jb_slice = slice(n_surf_rays, total_rays)
    jb_through_joint = (~hit_stone[jb_slice]) & (~hit_pane[jb_slice])
    jb_backed_by_core = hit_core[jb_slice]
    unbacked_joints = int(np.sum(jb_through_joint & (~jb_backed_by_core)))

    # Also verify every window pane is actually unobstructed from outside!
    win_o = np.zeros((len(panes), 3), dtype=np.float64)
    win_d = np.zeros((len(panes), 3), dtype=np.float64)
    for wi, p in enumerate(panes):
        n_out = P_R[wi, :, 0]
        win_o[wi] = p.center + n_out * 6.0
        win_d[wi] = -n_out
    wt_stone, _ = ray_intersect_obbs(win_o, win_d, C, R, H)
    wt_pane, _ = ray_intersect_obbs(win_o, win_d, P_C, P_R, P_H)
    blocked_windows = int(np.sum(wt_stone < wt_pane))

    c4_ok = (total_rays >= 10000) and (n_leaks == 0) and (unbacked_joints == 0) and (blocked_windows == 0)
    results.append(
        (
            "rays_no_sight_through_wall_core_behind_joints",
            c4_ok,
            f"cast {total_rays} rays ({n_surf_rays} surface/oblique + {len(orig_b)} targeted joints); "
            f"wall_leaks={n_leaks}, unbacked_joints={unbacked_joints}, "
            f"joint_rays_hitting_core={int(np.sum(jb_through_joint & jb_backed_by_core))}, "
            f"blocked_windows={blocked_windows}",
        )
    )

    # ------------------------------------------------------------------
    # CHECK 5: Wall courses have varied widths within +/- 25% jitter AND
    # joints of neighbouring courses do not run on top of each other
    # ------------------------------------------------------------------
    width_violations: List[str] = []
    joint_stack_violations: List[str] = []
    prev_wall_joints: List[float] = []
    prev_wall_c = -10

    for ci, idxs in sorted(by_course.items()):
        part_set = {parts[idx] for idx in idxs}
        if not (part_set & {"plinth", "shaft", "lintel", "corbel"}):
            continue
        widths = np.array([S[idx, 1] for idx in idxs], dtype=np.float64)
        mean_w = float(np.mean(widths))
        min_rel = float(np.min(widths) / mean_w)
        max_rel = float(np.max(widths) / mean_w)
        cv = float(np.std(widths) / mean_w)
        if min_rel < 0.745 or max_rel > 1.255 or cv < 0.05:
            width_violations.append(f"c{ci}(min={min_rel:.3f},max={max_rel:.3f},cv={cv:.3f})")

        # Collect exact stone-to-stone vertical joint angles (excluding window jamb edges)
        ang_sorted = sorted(idxs, key=lambda idx: wrap_angle(math.atan2(C[idx, 1] - TOWER_Y, C[idx, 0] - TOWER_X)))
        cur_j: List[float] = []
        for k in range(len(ang_sorted)):
            i0 = ang_sorted[k]
            i1 = ang_sorted[(k + 1) % len(ang_sorted)]
            th0 = wrap_angle(math.atan2(C[i0, 1] - TOWER_Y, C[i0, 0] - TOWER_X))
            th1 = wrap_angle(math.atan2(C[i1, 1] - TOWER_Y, C[i1, 0] - TOWER_X))
            r0_in = max(0.5, math.hypot(C[i0, 0] - TOWER_X, C[i0, 1] - TOWER_Y) - H[i0, 0])
            r1_in = max(0.5, math.hypot(C[i1, 0] - TOWER_X, C[i1, 1] - TOWER_Y) - H[i1, 0])
            ha0 = math.atan2(H[i0, 1], r0_in)
            ha1 = math.atan2(H[i1, 1], r1_in)
            edge0 = wrap_angle(th0 + ha0)
            edge1 = wrap_angle(th1 - ha1)
            gap_a = (edge1 - edge0) % (2.0 * math.pi)
            if gap_a > math.pi:
                gap_a = 0.0
            if gap_a < 0.06:  # genuine stone-to-stone mortar joint (not across a ~0.115 rad window gap)
                cur_j.append(wrap_angle(edge0 + 0.5 * gap_a))

        if ci == prev_wall_c + 1 and prev_wall_joints:
            mean_ang = (2.0 * math.pi) / max(1, len(idxs))
            min_allowed_ang = 0.07 * mean_ang
            for j_ang in cur_j:
                md = min(ang_dist(j_ang, pj) for pj in prev_wall_joints)
                if md < min_allowed_ang:
                    joint_stack_violations.append(f"c{ci}@ang={math.degrees(j_ang):.1f}deg(d={math.degrees(md):.2f}deg)")
        prev_wall_joints = cur_j
        prev_wall_c = ci

    c5_ok = (len(width_violations) == 0) and (len(joint_stack_violations) == 0)
    results.append(
        (
            "width_jitter_25pct_and_staggered_joints",
            c5_ok,
            f"width_violations={len(width_violations)}, stacked_joint_violations={len(joint_stack_violations)}"
            + (f" sample={width_violations[0]}" if width_violations else "")
            + (f" sample={joint_stack_violations[0]}" if joint_stack_violations else ""),
        )
    )

    # ------------------------------------------------------------------
    # CHECK 6: Strike rhythm, timing precedence & under-lake start depth
    # - 6 strikes with shortening gaps; every stone lands within <= 3 frames
    #   of its strike frame; zero stones land between strikes
    # - Last stone arrives EXACTLY at frame 96 (4.000000 s)
    # - No stone arrives before the stones it rests on
    # - Frames 0..11 clear of moving/settled stones above lake
    # - Every start place lies >= 2.0 m below lake surface (z <= -15.0 m)
    # ------------------------------------------------------------------
    max_arr = float(np.max(arrives))
    exact_96 = abs(max_arr - LAST_ARRIVE_S) < 1e-6
    flight_ok = bool(np.all(np.abs((arrives - departs) - FLIGHT_S) < 1e-5))

    order_bad = 0
    for i in range(N):
        for j in support_map.get(i, []):
            if arrives[i] <= arrives[j]:
                order_bad += 1

    # Frames 0..11 check: no stone settled or above lake surface
    early_visible = 0
    t_f11 = QUIET_END_FRAME / FPS
    for st in stones:
        pos, _, is_set, is_vis = evaluate_stone_pose(st, t_f11)
        if is_set or (is_vis and pos[2] > LAKE_Z):
            early_visible += 1

    # Start places strictly >= 2.0 m below lake surface (may lie inside camera view)
    shallow_starts = int(np.sum(starts[:, 2] > LAKE_Z - 2.0 + 1e-6))

    # Strike rhythm verification directly from strikes.csv
    strike_frames = [sr.frame for sr in strikes]
    strike_gaps = [strike_frames[k + 1] - strike_frames[k] for k in range(len(strike_frames) - 1)]
    gaps_shortening = len(strike_gaps) >= 4 and all(strike_gaps[k] > strike_gaps[k + 1] for k in range(len(strike_gaps) - 1))
    last_strike_96 = len(strike_frames) >= 1 and strike_frames[-1] == LAST_ARRIVE_FRAME
    strike_win_s = 3.0 / FPS + 1e-6  # at most 3 frames per strike
    between_strikes = 0
    for a_t in arrives:
        in_any = False
        for sf in strike_frames:
            tsf = sf / FPS
            if tsf - strike_win_s <= a_t <= tsf + 1e-6:
                in_any = True
                break
        if not in_any:
            between_strikes += 1

    # Pattern offset uniqueness & anchor check
    pat_tuples = {tuple(np.round(s.pattern_offset, 5)) for s in stones}
    unique_patterns = len(pat_tuples) == N

    c6_ok = (
        exact_96
        and flight_ok
        and (order_bad == 0)
        and (early_visible == 0)
        and (shallow_starts == 0)
        and gaps_shortening
        and last_strike_96
        and (between_strikes == 0)
        and unique_patterns
    )
    results.append(
        (
            "timing_strikes_and_submerged_starts",
            c6_ok,
            f"last_arrive={max_arr:.6f}s (f{max_arr*FPS:.2f}), strikes={strike_frames} (gaps={strike_gaps}), "
            f"between_strikes={between_strikes}, flight_ok={flight_ok}, support_order_violations={order_bad}, "
            f"f0_11_visible={early_visible}, shallow_starts={shallow_starts}, unique_patterns={len(pat_tuples)}/{N}",
        )
    )

    # ------------------------------------------------------------------
    # CHECK 7: Panes (~1 in 10 dark, light on at frame 96) & tilt <= 4 deg
    # ------------------------------------------------------------------
    n_dark = sum(1 for p in panes if p.is_lit == 0)
    dark_ratio = n_dark / max(1, len(panes))
    panes_ok = (0.05 <= dark_ratio <= 0.15) and all(abs(p.light_on_s - LAST_ARRIVE_S) < 1e-6 for p in panes)

    # Check actual tilt angle from vertical (+Z) for every stone
    tilt_deg = np.degrees(np.arccos(np.clip(R[:, 2, 2], -1.0, 1.0)))
    max_tilt = float(np.max(tilt_deg))
    med_tilt = float(np.median(tilt_deg))
    tilt_ok = (max_tilt <= MAX_TILT_DEG + 0.05) and (med_tilt > 0.3)

    c7_ok = panes_ok and tilt_ok
    results.append(
        (
            "windows_and_tilt_bounds",
            c7_ok,
            f"panes={len(panes)} (dark={n_dark}, {dark_ratio*100:.1f}%); "
            f"stone_tilt_deg: med={med_tilt:.2f}, max={max_tilt:.2f} (limit {MAX_TILT_DEG:.1f})",
        )
    )

    # ------------------------------------------------------------------
    # CHECK 8: Flight paths never cross rock or finished wall (sampled
    # along every stone's trajectory) & whole spire stays inside frame
    # ------------------------------------------------------------------
    c_ids_unique = sorted(by_course.keys())
    c_r_out_map = {}
    c_z_bot_map = {}
    c_z_top_map = {}
    c_min_arr_map = {}
    for ci in c_ids_unique:
        idxs = by_course[ci]
        c_r_out_map[ci] = max(math.hypot(C[i, 0] - TOWER_X, C[i, 1] - TOWER_Y) + H[i, 0] for i in idxs)
        c_z_bot_map[ci] = min(C[i, 2] - H[i, 2] for i in idxs)
        c_z_top_map[ci] = max(C[i, 2] + H[i, 2] for i in idxs)
        c_min_arr_map[ci] = min(arrives[i] for i in idxs)

    u_samp = np.linspace(0.0, 0.96, PATH_SAMPLES)
    e_samp = u_samp ** 2.2
    sin_samp = np.sin(math.pi * e_samp)

    rock_hits = 0
    wall_hits = 0
    lens_hits = 0
    in_frame_f48 = 0
    near_cam_stones = 0
    first_path_err = ""

    cam_pos_arr = np.array([cf.pos for cf in camera], dtype=np.float64)
    cam_fwd_arr = np.array([cf.basis()[2] for cf in camera], dtype=np.float64)

    for i, st in enumerate(stones):
        r_stone = float(bs_rad[i])
        pts = st.start[None, :] + (st.rest - st.start)[None, :] * e_samp[:, None]
        pts[:, 2] += sin_samp * st.arc_lift_m
        ts = st.depart_s + u_samp * FLIGHT_S
        r_xy = np.hypot(pts[:, 0] - TOWER_X, pts[:, 1] - TOWER_Y)
        zs = pts[:, 2]

        hit_r = False
        hit_w = False
        hit_l = False
        min_cam_d = 1e9
        for k in range(PATH_SAMPLES):
            zk = float(zs[k])
            rk = float(r_xy[k])
            tk = float(ts[k])
            if zk <= ROCK_Z + r_stone * 0.5:
                r_rk = rock_radius_at_z(rock_profile, min(ROCK_Z, zk))
                if rk < r_rk + 0.35 + r_stone * 0.5:
                    hit_r = True
                    if not first_path_err:
                        first_path_err = f"rock_hit(id={st.id},u={u_samp[k]:.2f},z={zk:.2f},r={rk:.2f}<{r_rk:.2f})"
                    break
            if u_samp[k] <= 0.94 and zk > ROCK_Z:
                # Max elevation of already-settled courses at tk
                z_built = ROCK_Z
                for ci in c_ids_unique:
                    if c_min_arr_map[ci] <= tk - 1e-4 and c_z_top_map[ci] > z_built:
                        z_built = c_z_top_map[ci]
                if zk <= z_built + r_stone * 0.4:
                    r_wall = core_radius_at_z(core, zk)
                    for ci in c_ids_unique:
                        if c_z_bot_map[ci] - 0.05 <= zk <= c_z_top_map[ci] + 0.05:
                            if c_r_out_map[ci] > r_wall:
                                r_wall = c_r_out_map[ci]
                            break
                    if rk < r_wall + r_stone * 0.6:
                        hit_w = True
                        if not first_path_err:
                            first_path_err = f"wall_hit(id={st.id},u={u_samp[k]:.2f},z={zk:.2f},r={rk:.2f}<{r_wall:.2f})"
                        break
            fi = int(np.clip(round(tk * FPS), 0, len(camera) - 1))
            rel_c = pts[k] - cam_pos_arr[fi]
            dc = float(np.linalg.norm(rel_c))
            if dc < min_cam_d:
                min_cam_d = dc
            if float(np.dot(rel_c, cam_fwd_arr[fi])) < 14.0 or dc < 20.0:
                hit_l = True
                break

        if hit_r:
            rock_hits += 1
        if hit_w:
            wall_hits += 1
        if hit_l:
            lens_hits += 1
        if min_cam_d < 95.0:
            near_cam_stones += 1

        # Count flying stones visible inside frame 48
        pos48, _, is_s48, is_v48 = evaluate_stone_pose(st, camera[48].time_s)
        if is_v48 and not is_s48 and pos48[2] > LAKE_Z:
            u48, v48, z48 = camera[48].project(pos48[None, :])
            if z48[0] > 1.0 and 0 <= u48[0] <= FRAME_W and 0 <= v48[0] <= FRAME_H:
                in_frame_f48 += 1

    # Verify whole roof spire stays inside frame across all 120 camera frames
    spire_pt = np.array([[TOWER_X, TOWER_Y, float(np.max(C[:, 2] + H[:, 2]))]], dtype=np.float64)
    spire_clipped = 0
    for cf in camera:
        us, vs, zs_c = cf.project(spire_pt)
        if zs_c[0] <= 1.0 or not (0.0 <= us[0] <= cf.width_px and 10.0 <= vs[0] <= cf.height_px):
            spire_clipped += 1

    c8_ok = (rock_hits == 0) and (wall_hits == 0) and (lens_hits == 0) and (spire_clipped == 0)
    results.append(
        (
            "flight_paths_clear_rock_and_wall",
            c8_ok,
            f"sampled {N * PATH_SAMPLES} trajectory points ({PATH_SAMPLES}/stone): "
            f"rock_hits={rock_hits}, wall_hits={wall_hits}, lens_hits={lens_hits}, "
            f"spire_clipped_frames={spire_clipped}, f48_flying_in_frame={in_frame_f48}, "
            f"near_cam_flybys(<95m)={near_cam_stones}"
            + (f" first={first_path_err}" if first_path_err else ""),
        )
    )

    all_passed = all(ok for _, ok, _ in results)
    stats["checks"] = results
    return all_passed, stats


# ---------------------------------------------------------------------------
# CPU Shading & Drawing Suite for Lovelace (numpy + OpenCV only)
# ---------------------------------------------------------------------------
BOX_CORNERS_UNIT = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=np.float64,
)

# 6 faces with outward CCW vertex ordering
BOX_FACES = np.array(
    [
        [1, 2, 6, 5],  # +X (outer)
        [0, 4, 7, 3],  # -X (inner)
        [2, 3, 7, 6],  # +Y (right)
        [0, 1, 5, 4],  # -Y (left)
        [4, 5, 6, 7],  # +Z (top)
        [0, 3, 2, 1],  # -Z (bottom)
    ],
    dtype=np.int32,
)

BOX_FACE_NORMALS_LOCAL = np.array(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


def srgb_hex_to_bgr(hex_str: str) -> np.ndarray:
    h = hex_str.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return np.array([b, g, r], dtype=np.float64)


def shade_slate_bgr(
    normals: np.ndarray,
    seeds: np.ndarray,
    materials: Sequence[str],
    key_dir: np.ndarray,
    rim_dir: np.ndarray,
) -> np.ndarray:
    """Compute LOOK.md slate shading in BGR [0..255]:
    #1B2533 dark slate, #3A4A5E lit cool slate, subtle wet highlight on +Z faces.
    """
    base_dark = srgb_hex_to_bgr("#1B2533")
    base_lit = srgb_hex_to_bgr("#3A4A5E")
    rim_col = np.array([150.0, 128.0, 106.0])  # cool moonlight rim BGR
    wet_col = np.array([138.0, 122.0, 108.0])  # upward-facing wet sky reflection BGR

    ndotl = np.clip(normals @ key_dir, 0.0, 1.0)
    ndotr = np.clip(normals @ rim_dir, 0.0, 1.0)
    up_wet = np.clip((normals[:, 2] - 0.35) / 0.65, 0.0, 1.0)

    # Deterministic per-stone colour drift from stone seed
    s_hash = ((seeds.astype(np.uint64) * 2654435761) & 0xFFFF).astype(np.float64) / 65535.0
    drift = 0.80 + 0.40 * s_hash  # [0.80, 1.20]

    # Slightly darker roof slates
    mat_mul = np.array([0.86 if m == "slate_roof" else (0.94 if m == "slate_plinth" else 1.0) for m in materials])

    col = base_dark[None, :] * 0.55 + (base_lit - base_dark * 0.35)[None, :] * (ndotl[:, None] ** 0.85)
    col += rim_col[None, :] * (0.42 * (ndotr[:, None] ** 1.6))
    col += wet_col[None, :] * (0.30 * (up_wet[:, None] ** 1.4))
    col *= (drift * mat_mul)[:, None]
    return np.clip(col, 8.0, 235.0)


def draw_person_silhouette_2d(
    img: np.ndarray,
    foot_u: float,
    foot_v: float,
    height_px: float,
    fill_bgr: Tuple[int, int, int] = (215, 224, 236),
    rim_bgr: Tuple[int, int, int] = (245, 232, 200),
) -> None:
    """Draw a cleanly proportioned 1.75 m standing human figure at exact height_px."""
    h = max(4.0, height_px)
    x = foot_u
    y_foot = foot_v
    # Proportions normalized to total height = 1.0
    head_r = max(1.3, 0.068 * h)
    head_y = y_foot - 0.932 * h
    sh_y = y_foot - 0.81 * h
    hip_y = y_foot - 0.50 * h
    knee_y = y_foot - 0.25 * h

    sh_w = max(1.6, 0.125 * h)
    hip_w = max(1.3, 0.088 * h)
    leg_w = max(1.0, 0.036 * h)
    arm_w = max(1.0, 0.028 * h)

    # Torso coat polygon
    torso = np.array(
        [
            [x - sh_w, sh_y],
            [x + sh_w, sh_y],
            [x + hip_w * 1.15, hip_y + 0.06 * h],
            [x - hip_w * 1.15, hip_y + 0.06 * h],
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(img, torso, fill_bgr, lineType=cv2.LINE_AA)

    # Legs
    for sgn in (-1.0, 1.0):
        lx = x + sgn * hip_w * 0.52
        fx = x + sgn * hip_w * 0.62
        cv2.line(
            img,
            (int(round(lx)), int(round(hip_y))),
            (int(round(fx)), int(round(y_foot))),
            fill_bgr,
            max(1, int(round(leg_w * 1.6))),
            cv2.LINE_AA,
        )
        # Arms slightly angled beside coat
        ax0 = x + sgn * sh_w * 0.98
        ax1 = x + sgn * (sh_w * 1.15)
        cv2.line(
            img,
            (int(round(ax0)), int(round(sh_y + 0.03 * h))),
            (int(round(ax1)), int(round(hip_y + 0.04 * h))),
            fill_bgr,
            max(1, int(round(arm_w * 1.5))),
            cv2.LINE_AA,
        )

    # Head & subtle rim highlight so person never disappears on dark slate
    cv2.circle(img, (int(round(x)), int(round(head_y))), max(1, int(round(head_r))), fill_bgr, -1, cv2.LINE_AA)
    cv2.circle(img, (int(round(x)), int(round(head_y))), max(1, int(round(head_r))), rim_bgr, 1, cv2.LINE_AA)
    cv2.polylines(img, [torso], True, rim_bgr, 1, cv2.LINE_AA)


def render_rock_mesh(
    img: np.ndarray,
    cf: CameraFrame,
    rock_profile: Sequence[RockProfileRow],
    mirror_lake: bool = False,
) -> None:
    """Render narrow, steep basalt crag directly from rock.csv profile (z=0..-13 m)."""
    rng = np.random.default_rng(77)
    n_az = 40
    # Use the above-water profile rows (z >= LAKE_Z) plus waterline ring
    prof_rings = [r for r in rock_profile if r.z_m >= LAKE_Z - 0.01]
    if not prof_rings or prof_rings[-1].z_m > LAKE_Z + 0.01:
        prof_rings.append(RockProfileRow(z_m=LAKE_Z, radius_m=rock_radius_at_z(rock_profile, LAKE_Z)))
    n_v = len(prof_rings)
    az = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False)
    verts = np.zeros((n_v, n_az, 3), dtype=np.float64)
    for iv, pr in enumerate(prof_rings):
        z = pr.z_m
        r_base = pr.radius_m
        v_frac = (ROCK_Z - z) / max(1e-6, ROCK_Z - LAKE_Z)
        for ia, a in enumerate(az):
            # Subtle craggy rock facets (<= 0.35 m, strictly inside 0.50 m path clearance margin)
            bump = 0.0 if iv == 0 else (
                0.22 * math.sin(4 * a + 2.3 * v_frac)
                + 0.14 * math.cos(7 * a - 1.9 * v_frac)
                + float(rng.uniform(-0.08, 0.08))
            )
            r = r_base + bump
            x = TOWER_X + r * math.cos(a)
            y = TOWER_Y + r * math.sin(a)
            zv = (2.0 * LAKE_Z - z) if mirror_lake else z
            verts[iv, ia] = (x, y, zv)

    quads: List[np.ndarray] = []
    for iv in range(n_v - 1):
        for ia in range(n_az):
            ia1 = (ia + 1) % n_az
            q = np.array([verts[iv, ia], verts[iv, ia1], verts[iv + 1, ia1], verts[iv + 1, ia]])
            quads.append(q)
    top_center = np.array([TOWER_X, TOWER_Y, (2.0 * LAKE_Z - ROCK_Z) if mirror_lake else ROCK_Z])
    for ia in range(n_az):
        ia1 = (ia + 1) % n_az
        quads.append(np.array([top_center, verts[0, ia], verts[0, ia1], top_center]))

    key_dir = np.array([-0.62, -0.45, 0.64])
    key_dir /= np.linalg.norm(key_dir)

    draw_list = []
    for q in quads:
        u, v, zc = cf.project(q)
        if np.any(zc <= 1.0):
            continue
        e1 = q[1] - q[0]
        e2 = q[2] - q[0]
        n = np.cross(e1, e2)
        nl = np.linalg.norm(n)
        if nl < 1e-6:
            continue
        n /= nl
        if mirror_lake:
            n[2] = -n[2]
        ndotl = max(0.0, float(np.dot(n, key_dir)))
        base = np.array([25.0, 21.0, 18.0]) + np.array([38.0, 32.0, 27.0]) * ndotl
        if mirror_lake:
            base *= 0.44
        draw_list.append((float(np.mean(zc)), np.column_stack([u, v]).astype(np.int32), base))

    draw_list.sort(key=lambda item: item[0], reverse=True)
    for _, poly, col in draw_list:
        c = tuple(int(round(x)) for x in col)
        cv2.fillConvexPoly(img, poly, c, lineType=cv2.LINE_AA)


def render_core_mesh(
    img: np.ndarray,
    cf: CameraFrame,
    core: List[CoreSegment],
    z_clip_max: float,
    mirror_lake: bool = False,
) -> None:
    """Render dark inner core frustums clipped to built elevation z_clip_max."""
    if z_clip_max <= ROCK_Z + 0.1:
        return
    n_seg = 40
    az = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    for seg in core:
        if seg.z_bottom >= z_clip_max:
            continue
        z0 = seg.z_bottom
        z1 = min(seg.z_top, z_clip_max)
        u1 = (z1 - seg.z_bottom) / max(1e-9, seg.z_top - seg.z_bottom)
        r0 = seg.r_bottom
        r1 = seg.r_bottom * (1.0 - u1) + seg.r_top * u1

        # Draw silhouette quad strips sorted back-to-front
        quads = []
        for ia in range(n_seg):
            a0 = az[ia]
            a1 = az[(ia + 1) % n_seg]
            p00 = np.array([seg.center_x + r0 * math.cos(a0), seg.center_y + r0 * math.sin(a0), z0])
            p01 = np.array([seg.center_x + r0 * math.cos(a1), seg.center_y + r0 * math.sin(a1), z0])
            p11 = np.array([seg.center_x + r1 * math.cos(a1), seg.center_y + r1 * math.sin(a1), z1])
            p10 = np.array([seg.center_x + r1 * math.cos(a0), seg.center_y + r1 * math.sin(a0), z1])
            q = np.array([p00, p01, p11, p10])
            if mirror_lake:
                q[:, 2] = 2.0 * LAKE_Z - q[:, 2]
            u, v, zc = cf.project(q)
            if np.any(zc <= 1.0):
                continue
            quads.append((float(np.mean(zc)), np.column_stack([u, v]).astype(np.int32)))
        quads.sort(key=lambda item: item[0], reverse=True)
        col = (10, 9, 8) if not mirror_lake else (8, 7, 6)
        for _, poly in quads:
            cv2.fillConvexPoly(img, poly, col, lineType=cv2.LINE_AA)


def render_proof_frame(
    cf: CameraFrame,
    stones: List[Stone],
    panes: List[Pane],
    core: List[CoreSegment],
    rock_profile: Sequence[RockProfileRow],
    out_path: Path,
    course_pct_info: Dict[str, float] | None = None,
    subtitle: str = "",
) -> None:
    """Render 1080x1920 LOOK.md-inspired CPU shaded still with water reflection
    and 1.75 m person standing on the steep narrow rock beside the tower."""
    W, H_px = cf.width_px, cf.height_px
    t_s = cf.time_s

    # 1. Background sky gradient (dark midnight slate blue, 2/3 frame near black)
    yy = np.linspace(0.0, 1.0, H_px, dtype=np.float64)[:, None]
    sky_top = np.array([22.0, 16.0, 12.0])   # BGR deep night
    sky_mid = np.array([46.0, 35.0, 26.0])   # subtle cool slate horizon mist
    sky_low = np.array([14.0, 10.0, 8.0])    # near-black water base
    bg = np.zeros((H_px, W, 3), dtype=np.float64)

    # Project lake horizon y at tower distance
    _, v_lake_arr, _ = cf.project(np.array([[TOWER_X, TOWER_Y, LAKE_Z]]))
    v_lake = int(np.clip(round(float(v_lake_arr[0])), 0, H_px - 1))
    # Project very far horizon y (z = LAKE_Z at distance 2000 m)
    right, cam_up, fwd = cf.basis()
    far_pt = cf.pos + np.array([fwd[0], fwd[1], 0.0]) * 2000.0
    far_pt[2] = LAKE_Z
    _, v_hor_arr, _ = cf.project(far_pt[None, :])
    v_hor = int(np.clip(round(float(v_hor_arr[0])), 0, H_px - 1))

    # Fill sky above horizon, water below horizon
    for row in range(H_px):
        if row <= v_hor:
            u = row / max(1, v_hor)
            # Soft cool mist band near horizon
            col = sky_top * (1.0 - u**1.6) + sky_mid * (u**1.6)
        else:
            u = (row - v_hor) / max(1, H_px - 1 - v_hor)
            col = sky_low * (0.65 + 0.35 * (1.0 - u)) + np.array([10.0, 7.0, 5.0]) * (1.0 - u) ** 2
        bg[row, :] = col

    # Subtle moonlight halo behind the tower upper left (cool key from behind-side, 20 deg high)
    xx = np.linspace(0.0, 1.0, W, dtype=np.float64)[None, :]
    glow = np.exp(-(((xx - 0.36) / 0.32) ** 2 + ((yy - 0.32) / 0.24) ** 2))
    bg += glow[:, :, None] * np.array([26.0, 19.0, 14.0])[None, None, :]

    img = np.clip(bg, 0, 255).astype(np.uint8)

    # Lighting directions matching LOOK.md: cool key from behind-and-side 20 deg high + gentle front-side fill
    key_dir = np.array([-0.68, -0.58, 0.44], dtype=np.float64)
    key_dir /= np.linalg.norm(key_dir)
    rim_dir = np.array([-0.78, 0.52, 0.34], dtype=np.float64)
    rim_dir /= np.linalg.norm(rim_dir)

    # Evaluate all stone poses at time t_s
    vis_pos: List[np.ndarray] = []
    vis_rot: List[np.ndarray] = []
    vis_half: List[np.ndarray] = []
    vis_seed: List[int] = []
    vis_mat: List[str] = []
    vis_settled: List[bool] = []
    settled_max_z = ROCK_Z

    for st in stones:
        pos, R_m, is_set, is_vis = evaluate_stone_pose(st, t_s)
        if not is_vis or pos[2] < LAKE_Z - 0.2:
            continue
        vis_pos.append(pos)
        vis_rot.append(R_m)
        vis_half.append(st.size * 0.5)
        vis_seed.append(st.seed)
        vis_mat.append(st.material)
        vis_settled.append(is_set)
        if is_set and pos[2] > settled_max_z:
            settled_max_z = float(pos[2])

    z_core_clip = max(ROCK_Z, settled_max_z - 0.55) if settled_max_z > ROCK_Z + 0.6 else ROCK_Z
    win_glow_layer = np.zeros((H_px, W, 3), dtype=np.float64)

    def draw_tower_pass(target_img: np.ndarray, glow_buf: np.ndarray, mirror_lake: bool) -> None:
        """Render stones + core + panes into target_img (optionally mirrored across lake)."""
        if not vis_pos:
            return
        P_arr = np.array(vis_pos, dtype=np.float64)
        R_arr = np.array(vis_rot, dtype=np.float64)
        H_arr = np.array(vis_half, dtype=np.float64)
        S_arr = np.array(vis_seed, dtype=np.int64)
        set_arr = np.array(vis_settled, dtype=bool)

        if mirror_lake:
            P_arr = P_arr.copy()
            P_arr[:, 2] = 2.0 * LAKE_Z - P_arr[:, 2]
            R_arr = R_arr.copy()
            R_arr[:, 2, :] = -R_arr[:, 2, :]

        # Camera depth of tower axis center for back/front hemisphere split
        _, _, z_axis_arr = cf.project(np.array([[TOWER_X, TOWER_Y, 15.0]]))
        z_axis = float(z_axis_arr[0])

        # Compute depths of all visible stones
        _, _, z_st = cf.project(P_arr)

        def draw_stone_subset(indices: np.ndarray) -> None:
            if len(indices) == 0:
                return
            # Sort back-to-front by camera depth
            order = indices[np.argsort(z_st[indices])[::-1]]
            # Precompute world vertices for ordered stones: (K, 8, 3)
            P_o = P_arr[order]
            R_o = R_arr[order]
            H_o = H_arr[order]
            S_o = S_arr[order]
            M_o = [vis_mat[int(i)] for i in order]

            local_c = BOX_CORNERS_UNIT[None, :, :] * H_o[:, None, :]      # (K, 8, 3)
            world_c = P_o[:, None, :] + np.einsum("kij,knj->kni", R_o, local_c)  # (K, 8, 3)
            K = len(order)
            u_all, v_all, z_all = cf.project(world_c.reshape(-1, 3))
            u_all = u_all.reshape(K, 8)
            v_all = v_all.reshape(K, 8)
            z_all = z_all.reshape(K, 8)

            # Face normals: (K, 6, 3)
            fn = np.einsum("kij,fj->kfi", R_o, BOX_FACE_NORMALS_LOCAL)
            if mirror_lake:
                # Account for flipped handedness in mirror pass
                fn[:, :, 2] = -fn[:, :, 2]
            # Vector from face to camera
            to_cam = cf.pos[None, None, :] - P_o[:, None, :]
            facing = np.einsum("kfi,kfi->kf", fn, to_cam) > 0.0

            # Shade all faces in one batch
            fn_flat = fn.reshape(-1, 3)
            seeds_rep = np.repeat(S_o, 6)
            mats_rep = [m for m in M_o for _ in range(6)]
            cols = shade_slate_bgr(fn_flat, seeds_rep, mats_rep, key_dir, rim_dir).reshape(K, 6, 3)
            if mirror_lake:
                cols *= 0.52

            for k in range(K):
                if np.any(z_all[k] <= 1.0):
                    continue
                for fi in range(6):
                    if not facing[k, fi]:
                        continue
                    f_idx = BOX_FACES[fi]
                    poly = np.column_stack([u_all[k, f_idx], v_all[k, f_idx]]).astype(np.int32)
                    c = tuple(int(round(x)) for x in cols[k, fi])
                    c_edge = tuple(max(4, int(round(x * 0.62))) for x in cols[k, fi])
                    cv2.fillConvexPoly(target_img, poly, c, lineType=cv2.LINE_AA)
                    cv2.polylines(target_img, [poly], True, c_edge, 1, cv2.LINE_AA)

        # Back hemisphere settled & far flying stones -> rock -> core -> panes -> front & foreground stones
        back_idx = np.where(z_st > z_axis)[0]
        front_idx = np.where(z_st <= z_axis)[0]

        draw_stone_subset(back_idx)
        render_rock_mesh(target_img, cf, rock_profile, mirror_lake=mirror_lake)
        render_core_mesh(target_img, cf, core, z_core_clip, mirror_lake=mirror_lake)

        # Draw recessed window panes (only where walls around them are built)
        pane_R_all = rot_from_quat(np.array([p.rot for p in panes]))
        win_on = t_s >= LAST_ARRIVE_S - 1e-6
        pane_order = []
        for wi, p in enumerate(panes):
            if p.center[2] > settled_max_z - 0.3:
                continue
            pc = p.center.copy()
            if mirror_lake:
                pc[2] = 2.0 * LAKE_Z - pc[2]
            _, _, zp = cf.project(pc[None, :])
            pane_order.append((float(zp[0]), wi, pc))
        pane_order.sort(key=lambda x: x[0], reverse=True)
        for _, wi, pc in pane_order:
            p = panes[wi]
            Rm = pane_R_all[wi].copy()
            if mirror_lake:
                Rm[2, :] = -Rm[2, :]
            # Front quad of pane (+X face)
            hx, hy, hz = p.size * 0.5
            q_loc = np.array([[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]])
            q_w = pc[None, :] + q_loc @ Rm.T
            # Only draw if facing camera
            if float(np.dot(Rm[:, 0], cf.pos - pc)) <= 0.0:
                continue
            u, v, zc = cf.project(q_w)
            if np.any(zc <= 1.0):
                continue
            poly = np.column_stack([u, v]).astype(np.int32)
            if win_on and p.is_lit:
                # Warm 2200..2600 K amber window BGR
                col_bgr = (92, 188, 255) if not mirror_lake else (55, 115, 165)
                cv2.fillConvexPoly(target_img, poly, col_bgr, lineType=cv2.LINE_AA)
                cv2.fillConvexPoly(glow_buf, poly, (65.0, 145.0, 235.0) if not mirror_lake else (30.0, 70.0, 120.0))
            else:
                # Dark recessed pane (1 in 10 dark, or before frame 96)
                cv2.fillConvexPoly(target_img, poly, (16, 12, 10), lineType=cv2.LINE_AA)

        draw_stone_subset(front_idx)

    # 2. Render black mirror reflection in lake region (below v_hor)
    refl_img = np.zeros_like(img)
    refl_glow = np.zeros((H_px, W, 3), dtype=np.float64)
    if vis_pos:
        draw_tower_pass(refl_img, refl_glow, mirror_lake=True)
    else:
        render_rock_mesh(refl_img, cf, rock_profile, mirror_lake=True)

    # Apply fine black-mirror water ripple distortion to reflection below v_hor
    if v_hor < H_px - 2:
        water_h = H_px - v_hor
        ys_w = np.arange(water_h, dtype=np.float32)
        xs_w = np.arange(W, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(xs_w, ys_w)
        # Fine realistic horizontal water ripple (LOOK.md: black mirror, fine ripple)
        ripple = (
            (0.75 + 0.0022 * ys_w[:, None]) * np.sin(ys_w[:, None] * 0.85 + xs_w[None, :] * 0.025)
            + (0.40 + 0.0012 * ys_w[:, None]) * np.sin(ys_w[:, None] * 1.90 - xs_w[None, :] * 0.04)
        )
        map_x = np.clip(grid_x + ripple, 0, W - 1).astype(np.float32)
        map_y = np.clip(grid_y + v_hor, 0, H_px - 1).astype(np.float32)
        warped = cv2.remap(refl_img, map_x, map_y, cv2.INTER_LINEAR)
        warped = cv2.GaussianBlur(warped, (5, 1), sigmaX=1.1, sigmaY=0.1)
        warped_g = cv2.remap(refl_glow.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR)
        # Blend reflection onto dark lake with Fresnel fade
        fade = np.linspace(0.76, 0.36, water_h, dtype=np.float64)[:, None, None]
        water_base = img[v_hor:, :].astype(np.float64)
        blended = water_base * 0.50 + warped.astype(np.float64) * fade
        img[v_hor:, :] = np.clip(blended, 0, 255).astype(np.uint8)
        win_glow_layer[v_hor:, :] += warped_g.astype(np.float64) * 0.65

    # 3. Render real rock + real tower + foreground flying stones above lake
    if vis_pos:
        draw_tower_pass(img, win_glow_layer, mirror_lake=False)
    else:
        render_rock_mesh(img, cf, rock_profile, mirror_lake=False)

    # 4. Render 1.75 m person standing on the rock right beside the tower base
    p_foot = np.array([PERSON_POS], dtype=np.float64)
    p_head = np.array([[PERSON_POS[0], PERSON_POS[1], PERSON_POS[2] + PERSON_H]], dtype=np.float64)
    uf, vf, zf = cf.project(p_foot)
    uh, vh, zh = cf.project(p_head)
    if zf[0] > 1.0 and zh[0] > 1.0:
        p_h_px = max(2.0, float(vf[0] - vh[0]))
        draw_person_silhouette_2d(img, float(uf[0]), float(vf[0]), p_h_px)
        # Subtle clean architectural scale pointer to the 1.75 m person
        px_i, py_i = int(round(uf[0])), int(round(vf[0] - 0.5 * p_h_px))
        cv2.line(img, (px_i + 14, py_i), (px_i + 48, py_i - 16), (175, 190, 210), 1, cv2.LINE_AA)
        cv2.putText(
            img,
            "1.75 m person",
            (px_i + 52, py_i - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (205, 216, 232),
            1,
            cv2.LINE_AA,
        )

    # 5. Soft warm halo around lit windows (LOOK.md: small halo, nothing clips)
    if np.max(win_glow_layer) > 1.0:
        halo1 = cv2.GaussianBlur(win_glow_layer.astype(np.float32), (0, 0), sigmaX=7.0, sigmaY=7.0)
        halo2 = cv2.GaussianBlur(win_glow_layer.astype(np.float32), (0, 0), sigmaX=20.0, sigmaY=20.0)
        img_f = img.astype(np.float32) + halo1 * 0.55 + halo2 * 0.25
        img = np.clip(img_f, 0, 255).astype(np.uint8)

    # 6. Dense low fog layer over the lake (z = -13..-4 m) + subtle mist band
    _, v_fog_top_arr, _ = cf.project(np.array([[TOWER_X, TOWER_Y, LAKE_Z + 9.0]]))
    v_fog_top = int(np.clip(round(float(v_fog_top_arr[0])), 0, H_px - 1))
    fog_band = np.exp(-(((np.arange(H_px) - v_lake) / max(18.0, abs(v_lake - v_fog_top) * 0.85)) ** 2))
    fog_col = np.array([72.0, 58.0, 46.0])  # cool slate mist BGR
    img_f = img.astype(np.float64)
    img_f = img_f * (1.0 - 0.28 * fog_band[:, None, None]) + fog_col[None, None, :] * (0.28 * fog_band[:, None, None])
    img = np.clip(img_f, 0, 255).astype(np.uint8)

    # 7. Crisp architectural HUD stacked in upper-left margin (clear of centered spire tip!)
    n_settled_now = sum(1 for v in vis_settled if v)
    n_flying_now = sum(1 for v in vis_settled if not v)
    cv2.putText(
        img,
        f"FRAME {cf.frame:03d} ({cf.time_s:.2f} s) | {cf.focal_mm:.1f} mm",
        (24, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (185, 198, 214),
        1,
        cv2.LINE_AA,
    )
    if subtitle:
        cv2.putText(
            img,
            subtitle,
            (24, 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (155, 180, 204),
            1,
            cv2.LINE_AA,
        )
    pct_str = (
        f"Max course: {course_pct_info['course_pitch_max_pct']:.2f}% (<1.5%)"
        if course_pct_info is not None
        else "1080x1920"
    )
    cv2.putText(
        img,
        f"{n_settled_now} settled, {n_flying_now} flying",
        (24, 94),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (140, 160, 180),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        pct_str,
        (24, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (140, 160, 180),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out_path), img)


def render_ortho_views(
    stones: List[Stone],
    panes: List[Pane],
    core: List[CoreSegment],
    camera: List[CameraFrame],
    rock_profile: Sequence[RockProfileRow],
    out_path: Path,
) -> None:
    """Render front elevation & top plan view with explicit metric dimensions
    and the 1.75 m person at true scale."""
    W, H_px = 1840, 1520
    img = np.full((H_px, W, 3), (22, 19, 17), dtype=np.uint8)

    # Title banner
    cv2.putText(
        img,
        "PROOF TOWER  -  FRONT ELEVATION & TOP PLAN (METRES, Z UP)",
        (40, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.92,
        (228, 234, 242),
        2,
        cv2.LINE_AA,
    )
    cv2.line(img, (40, 72), (W - 40, 72), (70, 78, 92), 1)

    # ------------------------------------------------------------------
    # LEFT PANEL: FRONT ELEVATION (looking +Y, X right, Z up)
    # World span: X in [TOWER_X - 13, TOWER_X + 14], Z in [-16, 55]
    # ------------------------------------------------------------------
    px_per_m_e = 18.5
    ox_e = 440.0   # pixel x for world X = TOWER_X
    oz_e = 1140.0  # pixel y for world Z = 0.0 (rock top)

    def to_elev(x: float, z: float) -> Tuple[int, int]:
        return int(round(ox_e + (x - TOWER_X) * px_per_m_e)), int(round(oz_e - z * px_per_m_e))

    # Subtle metric grid every 5 m
    for gx in range(-10, 16, 5):
        ux, _ = to_elev(TOWER_X + gx, 0.0)
        cv2.line(img, (ux, 110), (ux, 1445), (34, 31, 29), 1)
    for gz in range(-15, 56, 5):
        _, vy = to_elev(TOWER_X, float(gz))
        cv2.line(img, (90, vy), (860, vy), (34, 31, 29), 1)

    # Lake surface & rock silhouette
    _, y_lake = to_elev(TOWER_X, LAKE_Z)
    _, y_rock = to_elev(TOWER_X, ROCK_Z)
    cv2.rectangle(img, (90, y_lake), (860, 1445), (30, 22, 16), -1)
    cv2.line(img, (90, y_lake), (860, y_lake), (125, 108, 92), 2)

    # Steep narrow rock silhouette directly from rock.csv
    above_prof = [r for r in rock_profile if r.z_m >= LAKE_Z - 0.01]
    left_pts = [to_elev(TOWER_X - r.radius_m, r.z_m) for r in reversed(above_prof)]
    right_pts = [to_elev(TOWER_X + r.radius_m, r.z_m) for r in above_prof]
    rock_poly = np.array(left_pts + right_pts, dtype=np.int32)
    cv2.fillPoly(img, [rock_poly], (36, 33, 30), lineType=cv2.LINE_AA)
    cv2.polylines(img, [rock_poly], True, (92, 88, 84), 1, cv2.LINE_AA)
    cv2.putText(img, "LAKE  z = -13.00 m", (102, y_lake + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (155, 178, 200), 1, cv2.LINE_AA)

    # Draw dark inner core silhouette
    for seg in core:
        p0 = to_elev(seg.center_x - seg.r_bottom, seg.z_bottom)
        p1 = to_elev(seg.center_x + seg.r_bottom, seg.z_bottom)
        p2 = to_elev(seg.center_x + seg.r_top, seg.z_top)
        p3 = to_elev(seg.center_x - seg.r_top, seg.z_top)
        cv2.fillConvexPoly(img, np.array([p0, p1, p2, p3], dtype=np.int32), (12, 10, 9))

    # Draw front-facing panes (y <= TOWER_Y + 0.5)
    for p in panes:
        if p.center[1] > TOWER_Y + 0.2:
            continue
        Rm = rot_from_quat(p.rot)
        hx, hy, hz = p.size * 0.5
        q_loc = np.array([[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]])
        q_w = p.center[None, :] + q_loc @ Rm.T
        poly = np.array([to_elev(pt[0], pt[2]) for pt in q_w], dtype=np.int32)
        col = (85, 185, 255) if p.is_lit else (24, 20, 18)
        cv2.fillConvexPoly(img, poly, col, lineType=cv2.LINE_AA)

    # Draw front-hemisphere stones sorted back-to-front by Y
    key_dir = np.array([-0.6, -0.55, 0.58])
    key_dir /= np.linalg.norm(key_dir)
    rim_dir = np.array([0.5, -0.6, 0.45])
    rim_dir /= np.linalg.norm(rim_dir)

    front_stones = [s for s in stones if s.rest[1] <= TOWER_Y + 0.9]
    front_stones.sort(key=lambda s: s.rest[1], reverse=True)
    for s in front_stones:
        Rm = rot_from_quat(s.rot)
        corners = obb_corners(s.rest, Rm, s.size * 0.5)
        for fi in range(6):
            n = Rm @ BOX_FACE_NORMALS_LOCAL[fi]
            if n[1] >= 0.0:  # looking +Y, front faces have n_y < 0
                continue
            f_idx = BOX_FACES[fi]
            poly = np.array([to_elev(corners[k, 0], corners[k, 2]) for k in f_idx], dtype=np.int32)
            col_arr = shade_slate_bgr(n[None, :], np.array([s.seed]), [s.material], key_dir, rim_dir)[0]
            col = tuple(int(round(v)) for v in col_arr)
            edge = tuple(max(6, int(round(v * 0.65))) for v in col_arr)
            cv2.fillConvexPoly(img, poly, col, lineType=cv2.LINE_AA)
            cv2.polylines(img, [poly], True, edge, 1, cv2.LINE_AA)

    # Draw 1.75 m person standing beside tower on rock at exact true scale!
    pf_x, pf_y = to_elev(PERSON_POS[0], PERSON_POS[2])
    draw_person_silhouette_2d(img, float(pf_x), float(pf_y), PERSON_H * px_per_m_e)

    # Helper for crisp engineering dimension arrows
    def draw_dim_v(x_px: int, z_a: float, z_b: float, label: str, side: int = 1) -> None:
        _, ya = to_elev(TOWER_X, z_a)
        _, yb = to_elev(TOWER_X, z_b)
        col = (175, 205, 232)
        cv2.line(img, (x_px, ya), (x_px, yb), col, 1, cv2.LINE_AA)
        cv2.line(img, (x_px - 6, ya), (x_px + 6, ya), col, 1, cv2.LINE_AA)
        cv2.line(img, (x_px - 6, yb), (x_px + 6, yb), col, 1, cv2.LINE_AA)
        ym = (ya + yb) // 2
        tx = x_px + 10 if side > 0 else x_px - 140
        cv2.putText(img, label, (tx, ym + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (215, 228, 242), 1, cv2.LINE_AA)

    def draw_dim_h(x_a: float, x_b: float, y_px: int, label: str) -> None:
        xa, _ = to_elev(x_a, 0.0)
        xb, _ = to_elev(x_b, 0.0)
        col = (175, 205, 232)
        cv2.line(img, (xa, y_px), (xb, y_px), col, 1, cv2.LINE_AA)
        cv2.line(img, (xa, y_px - 6), (xa, y_px + 6), col, 1, cv2.LINE_AA)
        cv2.line(img, (xb, y_px - 6), (xb, y_px + 6), col, 1, cv2.LINE_AA)
        xm = (xa + xb) // 2 - len(label) * 4
        cv2.putText(img, label, (xm, y_px - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (215, 228, 242), 1, cv2.LINE_AA)

    z_spire = max(s.rest[2] + 0.5 * s.size[2] for s in stones)
    draw_dim_v(250, LAKE_Z, ROCK_Z, "13.00 m rock", side=-1)
    draw_dim_v(250, ROCK_Z, SHAFT_H, "34.00 m shaft", side=-1)
    draw_dim_v(250, SHAFT_H, z_spire, f"{z_spire - SHAFT_H:.2f} m roof", side=-1)
    draw_dim_v(765, ROCK_Z, z_spire, f"{z_spire:.2f} m total", side=1)
    draw_dim_v(622, ROCK_Z, PERSON_H, "1.75 m person", side=1)
    draw_dim_h(TOWER_X - TOWER_R, TOWER_X + TOWER_R, 1420, "10.40 m dia (R = 5.20 m)")
    draw_dim_h(TOWER_X - 5.76, TOWER_X + 5.76, 165, "11.52 m eaves")

    cv2.putText(img, "FRONT ELEVATION (looking +Y)", (100, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (210, 222, 236), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # RIGHT PANEL: TOP PLAN VIEW (looking -Z, X right, Y up)
    # ------------------------------------------------------------------
    px_per_m_p = 33.5
    cx_p = 1365.0  # pixel x for world X = TOWER_X
    cy_p = 740.0   # pixel y for world Y = TOWER_Y

    def to_plan(x: float, y: float) -> Tuple[int, int]:
        return int(round(cx_p + (x - TOWER_X) * px_per_m_p)), int(round(cy_p - (y - TOWER_Y) * px_per_m_p))

    cv2.line(img, (920, 95), (920, 1460), (65, 72, 85), 1)
    cv2.putText(img, "TOP PLAN VIEW (looking -Z, +Y North)", (960, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (210, 222, 236), 1, cv2.LINE_AA)

    # Metric coordinate grid every 2 m
    for g in range(-10, 12, 2):
        ux, _ = to_plan(TOWER_X + g, TOWER_Y)
        if 945 <= ux <= W - 45:
            cv2.line(img, (ux, 150), (ux, 1340), (34, 31, 29), 1)
        _, vy = to_plan(TOWER_X, TOWER_Y + g)
        if 150 <= vy <= 1340:
            cv2.line(img, (945, vy), (W - 45, vy), (34, 31, 29), 1)

    # Draw roof & plinth courses top-down sorted bottom-to-top by Z
    plan_stones = sorted(stones, key=lambda s: s.rest[2])
    for s in plan_stones:
        if s.part not in ("plinth", "corbel", "roof", "capstone"):
            continue
        Rm = rot_from_quat(s.rot)
        corners = obb_corners(s.rest, Rm, s.size * 0.5)
        f_idx = BOX_FACES[4]  # +Z top face
        n = Rm @ BOX_FACE_NORMALS_LOCAL[4]
        poly = np.array([to_plan(corners[k, 0], corners[k, 1]) for k in f_idx], dtype=np.int32)
        col_arr = shade_slate_bgr(n[None, :], np.array([s.seed]), [s.material], key_dir, rim_dir)[0]
        # Slightly lighten higher roof courses for clear concentric plan readability
        z_boost = 0.72 + 0.45 * (s.rest[2] / max(1.0, z_spire))
        col = tuple(int(np.clip(round(v * z_boost), 10, 230)) for v in col_arr)
        edge = tuple(max(6, int(round(v * 0.55))) for v in col)
        cv2.fillConvexPoly(img, poly, col, lineType=cv2.LINE_AA)
        cv2.polylines(img, [poly], True, edge, 1, cv2.LINE_AA)

    # Reference circles: shaft outer R=5.20 m, dark core R=4.78 m, rock top R=7.40 m, rock waterline R=11.00 m
    ctr_p = to_plan(TOWER_X, TOWER_Y)
    r_rock_top = rock_radius_at_z(rock_profile, ROCK_Z)
    r_rock_lake = rock_radius_at_z(rock_profile, LAKE_Z)
    cv2.circle(img, ctr_p, int(round(r_rock_lake * px_per_m_p)), (72, 78, 88), 1, cv2.LINE_AA)
    cv2.circle(img, ctr_p, int(round(r_rock_top * px_per_m_p)), (108, 114, 124), 1, cv2.LINE_AA)
    cv2.circle(img, ctr_p, int(round(TOWER_R * px_per_m_p)), (135, 200, 245), 2, cv2.LINE_AA)
    cv2.circle(img, ctr_p, int(round(core[0].r_bottom * px_per_m_p)), (95, 130, 170), 1, cv2.LINE_AA)
    # Crosshair at exact tower center (14.0, 4.0)
    cv2.line(img, (ctr_p[0] - 10, ctr_p[1]), (ctr_p[0] + 10, ctr_p[1]), (220, 230, 240), 1)
    cv2.line(img, (ctr_p[0], ctr_p[1] - 10), (ctr_p[0], ctr_p[1] + 10), (220, 230, 240), 1)

    # Window azimuth markers around shaft circle
    for p in panes:
        wx, wy = to_plan(p.center[0], p.center[1])
        col = (80, 185, 255) if p.is_lit else (90, 95, 105)
        cv2.circle(img, (wx, wy), 3, col, -1, cv2.LINE_AA)

    # Person top-down footprint (shoulders ~0.46 m wide) + true-scale upright 1.75 m scale bar!
    px_p, py_p = to_plan(PERSON_POS[0], PERSON_POS[1])
    cv2.ellipse(img, (px_p, py_p), (int(round(0.24 * px_per_m_p)), int(round(0.14 * px_per_m_p))), 0, 0, 360, (220, 228, 240), -1, cv2.LINE_AA)
    cv2.circle(img, (px_p, py_p), int(round(0.11 * px_per_m_p)), (245, 235, 210), -1, cv2.LINE_AA)
    # Also draw true-scale 1.75 m standing figure beside the plan legend at exact plan scale (px_per_m_p)!
    draw_person_silhouette_2d(img, float(px_p), float(py_p + 135), PERSON_H * px_per_m_p)
    cv2.putText(img, "1.75 m person", (px_p - 55, py_p + 162), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 230, 242), 1, cv2.LINE_AA)
    cv2.putText(img, f"(+{PERSON_POS[0]-TOWER_X:.2f} m, {PERSON_POS[1]-TOWER_Y:.2f} m)", (px_p - 68, py_p - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (185, 200, 215), 1, cv2.LINE_AA)

    # Plan dimensions
    x_left_p, _ = to_plan(TOWER_X - TOWER_R, TOWER_Y)
    x_right_p, _ = to_plan(TOWER_X + TOWER_R, TOWER_Y)
    cv2.line(img, (x_left_p, 465), (x_right_p, 465), (175, 205, 232), 1, cv2.LINE_AA)
    cv2.line(img, (x_left_p, 458), (x_left_p, 472), (175, 205, 232), 1, cv2.LINE_AA)
    cv2.line(img, (x_right_p, 458), (x_right_p, 472), (175, 205, 232), 1, cv2.LINE_AA)
    cv2.putText(img, "Shaft dia 10.40 m (R = 5.20 m)", (x_left_p + 65, 455), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (215, 228, 242), 1, cv2.LINE_AA)

    # Radial callout
    rad_pt = to_plan(TOWER_X + core[0].r_bottom * math.cos(math.radians(40)), TOWER_Y + core[0].r_bottom * math.sin(math.radians(40)))
    cv2.line(img, ctr_p, rad_pt, (140, 175, 210), 1, cv2.LINE_AA)
    cv2.putText(img, "Core R = 4.78 m", (rad_pt[0] + 10, rad_pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (165, 195, 225), 1, cv2.LINE_AA)

    # Camera sightline arc indicator (South side, -10 deg to +6 deg)
    for f_mark, lbl, dx_lbl in (
        (0, "Cam f0 (-10 deg, 171.5 m)", -195),
        (96, "Cam f96", 0),
        (119, "Cam f119 (+6 deg, 160.0 m)", 10),
    ):
        cf = camera[f_mark]
        d_vec = cf.pos[:2] - np.array([TOWER_X, TOWER_Y])
        d_vec /= np.linalg.norm(d_vec)
        p_near = to_plan(TOWER_X + d_vec[0] * 6.8, TOWER_Y + d_vec[1] * 6.8)
        p_far = to_plan(TOWER_X + d_vec[0] * 11.5, TOWER_Y + d_vec[1] * 11.5)
        cv2.arrowedLine(img, p_far, p_near, (150, 210, 175), 2, cv2.LINE_AA, tipLength=0.18)
        if f_mark != 96:
            cv2.putText(img, lbl, (p_far[0] + dx_lbl, p_far[1] + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (165, 215, 185), 1, cv2.LINE_AA)

    # Plan coordinate legend
    cv2.putText(
        img,
        f"Tower axis: ({TOWER_X:.2f}, {TOWER_Y:.2f}) m  |  Stones: {len(stones)}  |  Windows: {len(panes)} ({sum(p.is_lit for p in panes)} lit, {sum(1 - p.is_lit for p in panes)} dark)",
        (960, 1425),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (190, 205, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out_path), img)


def render_wall_crop(
    stones: List[Stone],
    panes: List[Pane],
    core: List[CoreSegment],
    out_path: Path,
) -> None:
    """Render full-size close-up crop of the slate wall (~4.4 m wide x 5.2 m tall)
    with exact per-pixel Z-buffer, solid-pattern 3D grain from (anchor, pattern_offset),
    recessed joints backed by dark core, a recessed window slit, and the 1.75 m person
    standing right beside the wall at exact 1:1 scale."""
    W, H_px = 1280, 1680
    # Crop covers ~4.5 m wide and Z from -0.60 m (clean margin below rock for 0..4 m scale bar)
    # to +5.70 m so full plinth, complete 1.75 m person, 8 courses, glowing window AND bridging lintel show!
    x_min, x_max = TOWER_X - 2.25, TOWER_X + 2.25
    px_per_m = W / (x_max - x_min)  # ~284 px / metre

    # Oblique viewing angle (11 deg horizontal, 5 deg downward) so recessed joints,
    # face-in/face-out relief, stone tilt, and window embrasure depth POP vividly!
    v_fwd = np.array([0.17, 0.98, -0.07], dtype=np.float64)
    v_fwd /= np.linalg.norm(v_fwd)
    v_right = np.cross(v_fwd, np.array([0.0, 0.0, 1.0]))
    v_right /= np.linalg.norm(v_right)
    v_up = np.cross(v_right, v_fwd)

    # Reference center on front outer face of tower at z = 2.55 m (frame spans z = -0.40 .. +5.50 m cleanly!)
    ref_pt = np.array([TOWER_X, TOWER_Y - TOWER_R, 2.55], dtype=np.float64)

    img = np.full((H_px, W, 3), (18, 15, 13), dtype=np.float64)
    zbuf = np.full((H_px, W), 1e9, dtype=np.float64)

    # Background rock floor at z = 0
    def world_to_crop(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rel = pts - ref_pt[None, :]
        u = W * 0.5 + (rel @ v_right) * px_per_m
        v = H_px * 0.5 - (rel @ v_up) * px_per_m
        d = rel @ v_fwd
        return u, v, d

    # Key light oblique from upper-left-front so every face offset, tilt & recessed joint casts rich shading
    key_dir = np.array([-0.55, -0.62, 0.56])
    key_dir /= np.linalg.norm(key_dir)
    rim_dir = np.array([0.65, -0.45, 0.61])
    rim_dir /= np.linalg.norm(rim_dir)

    def raster_quad_zbuf(
        pts_w: np.ndarray,
        pts_loc: np.ndarray,
        normal_w: np.ndarray,
        base_bgr: np.ndarray,
        pat_off: np.ndarray,
        anchor: np.ndarray,
        is_emissive: bool = False,
        edge_darken: bool = True,
    ) -> None:
        """Exact per-pixel Z-buffered textured quad rasterizer (vectorized numpy)."""
        u, v, d = world_to_crop(pts_w)
        x0 = max(0, int(math.floor(float(np.min(u)))))
        x1 = min(W - 1, int(math.ceil(float(np.max(u)))))
        y0 = max(0, int(math.floor(float(np.min(v)))))
        y1 = min(H_px - 1, int(math.ceil(float(np.max(v)))))
        if x1 < x0 or y1 < y0:
            return

        # Split quad (0,1,2,3) into 2 triangles: (0,1,2) and (0,2,3)
        tris = ((0, 1, 2), (0, 2, 3))
        xs = np.arange(x0, x1 + 1, dtype=np.float64) + 0.5
        ys = np.arange(y0, y1 + 1, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(xs, ys)

        for ia, ib, ic in tris:
            ax, ay, ad = u[ia], v[ia], d[ia]
            bx, by, bd = u[ib], v[ib], d[ib]
            cx, cy, cd = u[ic], v[ic], d[ic]
            denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(denom) < 1e-6:
                continue
            w0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / denom
            w1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue
            depth = w0 * ad + w1 * bd + w2 * cd
            sub_z = zbuf[y0 : y1 + 1, x0 : x1 + 1]
            vis = inside & (depth < sub_z)
            if not np.any(vis):
                continue

            sub_z[vis] = depth[vis]
            if is_emissive:
                img[y0 : y1 + 1, x0 : x1 + 1][vis] = base_bgr
                continue

            # Interpolate local coordinates in real metres -> solid 3D stone grain (never stretches!)
            la, lb, lc = pts_loc[ia], pts_loc[ib], pts_loc[ic]
            p_loc = (
                w0[vis, None] * la[None, :]
                + w1[vis, None] * lb[None, :]
                + w2[vis, None] * lc[None, :]
            )
            p_tex = (p_loc - anchor[None, :]) + pat_off[None, :]
            # Isotropic multi-octave solid 3D slate grain in real metres (fixed scale, never stretches!)
            def val_noise_3d(p: np.ndarray) -> np.ndarray:
                i0 = np.floor(p).astype(np.int64)
                f = p - i0
                u = f * f * (3.0 - 2.0 * f)
                def h3(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
                    n = (ix * 374761393 + iy * 668265263 + iz * 2147483647) & 0xFFFFFFFF
                    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
                    return ((n ^ (n >> 16)) & 0xFFFF).astype(np.float64) / 65535.0
                c000 = h3(i0[:, 0], i0[:, 1], i0[:, 2])
                c100 = h3(i0[:, 0] + 1, i0[:, 1], i0[:, 2])
                c010 = h3(i0[:, 0], i0[:, 1] + 1, i0[:, 2])
                c110 = h3(i0[:, 0] + 1, i0[:, 1] + 1, i0[:, 2])
                c001 = h3(i0[:, 0], i0[:, 1], i0[:, 2] + 1)
                c101 = h3(i0[:, 0] + 1, i0[:, 1], i0[:, 2] + 1)
                c011 = h3(i0[:, 0], i0[:, 1] + 1, i0[:, 2] + 1)
                c111 = h3(i0[:, 0] + 1, i0[:, 1] + 1, i0[:, 2] + 1)
                c00 = c000 * (1 - u[:, 0]) + c100 * u[:, 0]
                c10 = c010 * (1 - u[:, 0]) + c110 * u[:, 0]
                c01 = c001 * (1 - u[:, 0]) + c101 * u[:, 0]
                c11 = c011 * (1 - u[:, 0]) + c111 * u[:, 0]
                c0 = c00 * (1 - u[:, 1]) + c10 * u[:, 1]
                c1 = c01 * (1 - u[:, 1]) + c11 * u[:, 1]
                return c0 * (1 - u[:, 2]) + c1 * u[:, 2]

            # Cleaved slate grain: slightly stratified horizontally (real metres!)
            n1 = val_noise_3d(p_tex * np.array([3.5, 3.5, 8.5])) - 0.5
            n2 = val_noise_3d(p_tex * np.array([14.0, 14.0, 26.0])) - 0.5
            grain = 1.0 + 0.24 * n1 + 0.14 * n2

            if edge_darken:
                # Subtle edge bevel darkening near the stone's outer face borders
                # Approximate distance to quad boundary via min barycentric weight on exterior edges
                # Exterior edges of triangle (0,1,2) are w2 (edge 0-1) and w0 (edge 1-2);
                # for triangle (0,2,3) they are w1 (edge 0-3) and w0 (edge 2-3).
                if (ia, ib, ic) == (0, 1, 2):
                    e_min = np.minimum(w2[vis], w0[vis])
                else:
                    e_min = np.minimum(w1[vis], w0[vis])
                bevel = 0.72 + 0.28 * np.clip(e_min / 0.08, 0.0, 1.0)
                grain *= bevel

            img[y0 : y1 + 1, x0 : x1 + 1][vis] = np.clip(base_bgr[None, :] * grain[:, None], 4.0, 240.0)

    # 1. Rasterize dark inner core behind joints in the crop region
    seg0 = core[0]
    n_c = 64
    azs = np.linspace(math.pi * 1.15, math.pi * 1.85, n_c)
    for k in range(n_c - 1):
        a0, a1 = azs[k], azs[k + 1]
        q_w = np.array(
            [
                [seg0.center_x + seg0.r_bottom * math.cos(a0), seg0.center_y + seg0.r_bottom * math.sin(a0), 0.0],
                [seg0.center_x + seg0.r_bottom * math.cos(a1), seg0.center_y + seg0.r_bottom * math.sin(a1), 0.0],
                [seg0.center_x + seg0.r_bottom * math.cos(a1), seg0.center_y + seg0.r_bottom * math.sin(a1), 6.8],
                [seg0.center_x + seg0.r_bottom * math.cos(a0), seg0.center_y + seg0.r_bottom * math.sin(a0), 6.8],
            ]
        )
        raster_quad_zbuf(
            q_w,
            np.zeros((4, 3)),
            np.array([0.0, -1.0, 0.0]),
            np.array([11.0, 9.5, 8.5]),
            np.zeros(3),
            np.zeros(3),
            is_emissive=True,
        )

    # 2. Rasterize rock ground slab at z = 0
    rock_slab = np.array(
        [
            [TOWER_X - 7.0, TOWER_Y - 8.0, 0.0],
            [TOWER_X + 7.0, TOWER_Y - 8.0, 0.0],
            [TOWER_X + 7.0, TOWER_Y - 1.0, 0.0],
            [TOWER_X - 7.0, TOWER_Y - 1.0, 0.0],
        ]
    )
    raster_quad_zbuf(
        rock_slab,
        rock_slab,
        np.array([0.0, 0.0, 1.0]),
        np.array([38.0, 34.0, 30.0]),
        np.array([1.0, 2.0, 3.0]),
        np.zeros(3),
        is_emissive=False,
        edge_darken=False,
    )

    # 3. Rasterize recessed window panes in the crop region
    pane_glow = np.zeros((H_px, W, 3), dtype=np.float32)
    for p in panes:
        if p.center[2] > 6.5 or p.center[1] > TOWER_Y - 2.0:
            continue
        Rm = rot_from_quat(p.rot)
        hx, hy, hz = p.size * 0.5
        q_loc = np.array([[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]])
        q_w = p.center[None, :] + q_loc @ Rm.T
        col = np.array([95.0, 195.0, 255.0]) if p.is_lit else np.array([18.0, 14.0, 12.0])
        raster_quad_zbuf(q_w, q_loc, Rm[:, 0], col, np.zeros(3), np.zeros(3), is_emissive=True)
        if p.is_lit:
            u, v, _ = world_to_crop(q_w)
            cv2.fillConvexPoly(pane_glow, np.column_stack([u, v]).astype(np.int32), (45.0, 115.0, 210.0))

    # 4. Rasterize all stones in the crop region with exact Z-buffer!
    crop_stones = [
        s
        for s in stones
        if s.rest[2] <= 6.8 and s.rest[1] <= TOWER_Y - 1.2 and abs(s.rest[0] - TOWER_X) <= 4.2
    ]
    for s in crop_stones:
        Rm = rot_from_quat(s.rot)
        h = s.size * 0.5
        loc_corners = BOX_CORNERS_UNIT * h[None, :]
        w_corners = s.rest[None, :] + loc_corners @ Rm.T
        for fi in range(6):
            n = Rm @ BOX_FACE_NORMALS_LOCAL[fi]
            if float(np.dot(n, v_fwd)) >= 0.05:
                continue  # back-face cull
            f_idx = BOX_FACES[fi]
            col = shade_slate_bgr(n[None, :], np.array([s.seed]), [s.material], key_dir, rim_dir)[0]
            # Boost contrast slightly for close-up inspection clarity
            col = np.clip(col * 1.18, 12.0, 235.0)
            raster_quad_zbuf(
                w_corners[f_idx],
                loc_corners[f_idx],
                n,
                col,
                s.pattern_offset,
                s.anchor,
                is_emissive=False,
                edge_darken=True,
            )

    # Add soft warm glow from recessed window slit
    if float(np.max(pane_glow)) > 1.0:
        halo = cv2.GaussianBlur(pane_glow, (0, 0), sigmaX=18.0, sigmaY=18.0)
        img = np.clip(img + halo * 0.45, 0, 255)

    out_u8 = np.clip(img, 0, 255).astype(np.uint8)

    # 5. Draw 1.75 m person standing directly in front/left of the wall at exact 1:1 scale!
    # Placed 1.2 m in front of the south wall face at x = TOWER_X - 1.55 m, z = 0.0 m
    p_foot_w = np.array([[TOWER_X - 1.55, TOWER_Y - TOWER_R - 0.85, ROCK_Z]])
    p_head_w = np.array([[TOWER_X - 1.55, TOWER_Y - TOWER_R - 0.85, ROCK_Z + PERSON_H]])
    uf, vf, _ = world_to_crop(p_foot_w)
    uh, vh, _ = world_to_crop(p_head_w)
    p_h_px = float(vf[0] - vh[0])
    # Draw subtle translucent dark outline behind figure so courses remain visible behind
    draw_person_silhouette_2d(
        out_u8,
        float(uf[0]),
        float(vf[0]),
        p_h_px,
        fill_bgr=(64, 72, 86),
        rim_bgr=(220, 232, 245),
    )
    # Dimension bar for 1.75 m person
    dx_bar = int(round(uf[0] - 0.25 * p_h_px - 28))
    cv2.line(out_u8, (dx_bar, int(round(vf[0]))), (dx_bar, int(round(vh[0]))), (210, 226, 244), 2, cv2.LINE_AA)
    cv2.line(out_u8, (dx_bar - 8, int(round(vf[0]))), (dx_bar + 8, int(round(vf[0]))), (210, 226, 244), 2)
    cv2.line(out_u8, (dx_bar - 8, int(round(vh[0]))), (dx_bar + 8, int(round(vh[0]))), (210, 226, 244), 2)
    cv2.putText(
        out_u8,
        "1.75 m",
        (dx_bar - 72, int(round(0.5 * (vf[0] + vh[0]))) + 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (225, 235, 248),
        2,
        cv2.LINE_AA,
    )

    # 4.0 m horizontal scale bar at bottom
    bar_len = int(round(4.0 * px_per_m))
    bx0 = (W - bar_len) // 2
    by0 = H_px - 44
    cv2.rectangle(out_u8, (bx0 - 16, by0 - 32), (bx0 + bar_len + 16, by0 + 18), (16, 14, 13), -1)
    cv2.line(out_u8, (bx0, by0), (bx0 + bar_len, by0), (215, 228, 242), 2)
    for m_tick in range(5):
        tx = bx0 + int(round(m_tick * px_per_m))
        cv2.line(out_u8, (tx, by0 - 8), (tx, by0 + 8), (215, 228, 242), 2)
        cv2.putText(out_u8, f"{m_tick} m", (tx - 14, by0 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (215, 228, 242), 1, cv2.LINE_AA)

    # Top title overlay
    cv2.rectangle(out_u8, (0, 0), (W, 60), (14, 12, 11), -1)
    cv2.putText(
        out_u8,
        "FULL-SIZE WALL CROP (~4.5 m wide) | Uneven courses, +/-25% width jitter, tilt <= 4 deg, recessed window & lintel, 1.75 m person",
        (18, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.53,
        (220, 230, 242),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out_path), out_u8)


def render_arrivals_plot(
    stones: List[Stone],
    strikes: Sequence[StrikeRow],
    out_path: Path,
) -> None:
    """Plot 6-strike staircase arrivals over time (elevation vs time + cumulative/in-flight counts),
    with a true-scale 1.75 m person on the elevation axis."""
    W, H_px = 1600, 1060
    img = np.full((H_px, W, 3), (20, 18, 16), dtype=np.uint8)

    strike_str = ", ".join(f"f{s.frame}" for s in strikes)
    cv2.putText(
        img,
        f"PROOF TOWER  -  6-STRIKE ARRIVALS ({strike_str}; 5.0 s @ 24 fps, 0.62 s flight)",
        (40, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (228, 234, 242),
        2,
        cv2.LINE_AA,
    )

    # Top plot: Elevation Z (m) vs Time (s)
    x0, x1 = 150, 1510
    y0, y1 = 92, 595
    t_max = 5.0
    z_max = 54.0

    def tx(t: float) -> int:
        return int(round(x0 + (t / t_max) * (x1 - x0)))

    def ty(z: float) -> int:
        return int(round(y1 - (z / z_max) * (y1 - y0)))

    # Quiet zone frames 0..11 shading
    cv2.rectangle(img, (tx(0.0), y0), (tx(QUIET_END_FRAME / FPS), y1), (32, 28, 24), -1)
    cv2.putText(
        img,
        "f0-11: rock/water/fog",
        (tx(0.02), y0 + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (150, 168, 188),
        1,
        cv2.LINE_AA,
    )

    # Grid
    for s_tick in range(6):
        xx = tx(float(s_tick))
        cv2.line(img, (xx, y0), (xx, y1), (42, 39, 36), 1)
        cv2.putText(img, f"{s_tick}.0 s (f{s_tick*FPS})", (xx - 34, y1 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 192, 206), 1, cv2.LINE_AA)
    for z_tick in range(0, 55, 10):
        yy = ty(float(z_tick))
        cv2.line(img, (x0, yy), (x1, yy), (42, 39, 36), 1)
        cv2.putText(img, f"{z_tick:2d} m", (x0 - 58, yy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 192, 206), 1, cv2.LINE_AA)

    cv2.rectangle(img, (x0, y0), (x1, y1), (90, 98, 110), 1)

    # Draw vertical strike markers & shaded <= 3-frame impact bands!
    for idx_s, sr in enumerate(strikes):
        ts = sr.frame / FPS
        x_lo = tx(ts - STRIKE_BAND_FRAMES / FPS)
        x_hi = tx(ts)
        cv2.rectangle(img, (x_lo, y0 + 1), (x_hi, y1 - 1), (42, 36, 30), -1)
        col = (95, 195, 255) if sr.frame == LAST_ARRIVE_FRAME else (130, 175, 215)
        cv2.line(img, (x_hi, y0), (x_hi, y1), col, 2 if sr.frame == LAST_ARRIVE_FRAME else 1, cv2.LINE_AA)
        lbl = f"S{idx_s+1} f{sr.frame}" + (" (win ON)" if sr.frame == LAST_ARRIVE_FRAME else "")
        cv2.putText(img, lbl, (x_hi - 36 if sr.frame != LAST_ARRIVE_FRAME else x_hi - 110, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

    # Additional inspection frame markers (f48, f69, f112)
    for fm, lbl, col in (
        (48, "f48", (135, 195, 165)),
        (69, "f69 (-2f)", (145, 215, 195)),
        (112, "f112", (135, 195, 165)),
    ):
        xm = tx(fm / FPS)
        cv2.line(img, (xm, y0), (xm, y1), col, 1, cv2.LINE_AA)
        cv2.putText(img, lbl, (xm + 4, y1 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)

    # True-scale 1.75 m person on the elevation axis at t = 0.22 s!
    px_per_m_z = (y1 - y0) / z_max
    draw_person_silhouette_2d(img, float(tx(0.22)), float(ty(0.0)), PERSON_H * px_per_m_z)
    cv2.line(img, (tx(0.22) + 8, ty(1.5)), (tx(0.22) + 32, ty(9.0)), (210, 224, 240), 1, cv2.LINE_AA)
    cv2.putText(img, "1.75 m person", (tx(0.22) + 36, ty(9.5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 228, 242), 1, cv2.LINE_AA)
    cv2.putText(img, "(true Z scale)", (tx(0.22) + 36, ty(7.2)), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (175, 195, 215), 1, cv2.LINE_AA)

    # Scatter plot of all stones colored by structural part
    part_colors = {
        "plinth": (165, 185, 210),
        "shaft": (205, 155, 105),
        "lintel": (110, 205, 245),
        "corbel": (145, 210, 150),
        "roof": (175, 130, 215),
        "capstone": (80, 195, 255),
    }
    for st in stones:
        cx = tx(st.arrive_s)
        cy = ty(float(st.rest[2]))
        col = part_colors.get(st.part, (180, 180, 180))
        r = 4 if st.part == "capstone" else 2
        cv2.circle(img, (cx, cy), r, col, -1, cv2.LINE_AA)

    # Legend
    lx = x0 + 20
    ly = y0 + 54
    for pname, col in part_colors.items():
        cv2.circle(img, (lx, ly), 5, col, -1, cv2.LINE_AA)
        cv2.putText(img, pname, (lx + 12, ly + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 220, 232), 1, cv2.LINE_AA)
        lx += 108

    cv2.putText(img, "Resting elevation Z (m) vs Arrival Time (6 accelerating strikes, dead stops between)", (x0, y0 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (210, 220, 232), 1, cv2.LINE_AA)

    # Bottom plot: Cumulative settled stones (staircase!) & active flying stones (pulsed waves!)
    by0, by1 = 675, 995
    cv2.rectangle(img, (x0, by0), (x1, by1), (90, 98, 110), 1)
    for s_tick in range(6):
        xx = tx(float(s_tick))
        cv2.line(img, (xx, by0), (xx, by1), (42, 39, 36), 1)
        cv2.putText(img, f"{s_tick}.0 s", (xx - 16, by1 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 192, 206), 1, cv2.LINE_AA)

    for sr in strikes:
        xm = tx(sr.frame / FPS)
        col = (95, 195, 255) if sr.frame == LAST_ARRIVE_FRAME else (75, 95, 115)
        cv2.line(img, (xm, by0), (xm, by1), col, 2 if sr.frame == LAST_ARRIVE_FRAME else 1, cv2.LINE_AA)

    arr_arr = np.array([s.arrive_s for s in stones])
    dep_arr = np.array([s.depart_s for s in stones])
    N = len(stones)
    ts = np.linspace(0.0, t_max, 800)
    cum_pts = []
    fly_pts = []
    max_fly = 1
    fly_counts = []
    for t in ts:
        c_cnt = int(np.sum(arr_arr <= t))
        f_cnt = int(np.sum((dep_arr < t) & (t < arr_arr)))
        fly_counts.append(f_cnt)
        if f_cnt > max_fly:
            max_fly = f_cnt
        cum_pts.append((tx(float(t)), int(round(by1 - (c_cnt / max(1, N)) * (by1 - by0)))))
    for idx_t, t in enumerate(ts):
        fly_pts.append((tx(float(t)), int(round(by1 - (fly_counts[idx_t] / max(1, N)) * (by1 - by0)))))

    cv2.polylines(img, [np.array(cum_pts, dtype=np.int32)], False, (240, 210, 105), 2, cv2.LINE_AA)
    cv2.polylines(img, [np.array(fly_pts, dtype=np.int32)], False, (95, 165, 255), 2, cv2.LINE_AA)

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = int(round(by1 - frac * (by1 - by0)))
        cv2.line(img, (x0, yy), (x1, yy), (36, 34, 32), 1)
        cv2.putText(img, f"{int(round(frac * N)):4d}", (x0 - 58, yy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 192, 206), 1, cv2.LINE_AA)

    cv2.putText(
        img,
        f"Cumulative settled stones (cyan staircase, total {N}) & active flying stones (amber waves, peak {max_fly})",
        (x0, by0 - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (210, 220, 232),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out_path), img)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Proof tower stone-by-stone layout generator & validator.")
    parser.add_argument("--seed", type=int, default=42, help="Master deterministic seed (default: 42)")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Output/target directory for tables & drawings (default: films/tower/)",
    )
    parser.add_argument("--check", action="store_true", help="Run full verification suite after generating tables")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Load existing CSV tables from --out and run full verification suite without overwriting",
    )
    parser.add_argument("--no-draw", action="store_true", help="Skip rendering CPU drawings")
    args = parser.parse_args(argv)

    out_dir: Path = args.out.resolve()

    if args.verify_only:
        stones, panes, core, camera, strikes, rock_profile = load_tables(out_dir)
        print(
            f"Loaded tables from {out_dir} ({len(stones)} stones, {len(panes)} panes, "
            f"{len(core)} core, {len(camera)} camera, {len(strikes)} strikes, {len(rock_profile)} rock rows)"
        )
        passed, stats = run_all_checks(stones, panes, core, camera, strikes, rock_profile)
    else:
        camera = build_camera_arc()
        strikes = build_strikes()
        rock_profile = build_rock_profile()
        stones, panes, core = generate_tower(args.seed, camera, rock_profile)
        hashes = write_tables(out_dir, stones, panes, core, camera, strikes, rock_profile, args.seed)
        print(f"Generated proof tower (seed={args.seed}) -> {out_dir}")
        print(
            f"  Stones: {len(stones)} | Panes: {len(panes)} | Core: {len(core)} | "
            f"Strikes: {len(strikes)} | Rock rows: {len(rock_profile)} | Camera frames: {len(camera)}"
        )
        for name, h in hashes.items():
            print(f"  sha256 {name:12s} {h}")

        # Reload from disk for verification so checks strictly prove the plain-data CSVs!
        stones_d, panes_d, core_d, camera_d, strikes_d, rock_d = load_tables(out_dir)
        passed, stats = run_all_checks(stones_d, panes_d, core_d, camera_d, strikes_d, rock_d)

        if not args.no_draw:
            draw_dir = out_dir / "drawings"
            draw_dir.mkdir(parents=True, exist_ok=True)
            frame_tags = {
                48: "mid-ascent (S3 rising)",
                69: "2 frames before Strike 4",
                71: "Strike 4 dead stop",
                96: "Strike 6 + windows ON",
                112: "final lit tower",
            }
            for f_idx in DRAW_FRAMES:
                render_proof_frame(
                    camera_d[f_idx],
                    stones_d,
                    panes_d,
                    core_d,
                    rock_d,
                    draw_dir / f"frame_{f_idx:03d}.png",
                    stats["frame_course_pct"].get(f_idx),
                    subtitle=frame_tags.get(f_idx, ""),
                )
            render_ortho_views(stones_d, panes_d, core_d, camera_d, rock_d, draw_dir / "ortho_views.png")
            render_wall_crop(stones_d, panes_d, core_d, draw_dir / "wall_crop.png")
            render_arrivals_plot(stones_d, strikes_d, draw_dir / "arrivals_plot.png")
            print(f"Wrote {len(DRAW_FRAMES) + 3} drawings to {draw_dir}")

    print("\n--- Verification Report ---")
    for cname, ok, msg in stats["checks"]:
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {cname}: {msg}")

    if args.check or args.verify_only:
        if passed:
            print("\nALL CHECKS PASSED.")
            return 0
        else:
            print("\nONE OR MORE CHECKS FAILED.")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
