"""Extract measured flat tones, light steps, outlines, and baked mesh patterns from a RENDOM render.

Reads a RENDOM multi-part OpenEXR (`color`, `ids`, `depth`) — or separate layer files —
together with an export folder produced by `export_scene.py`, and updates:
  - `tones.tsv` and `unreal/tones.tsv` (marking each look `measured` vs `assumed`, with step
    colours, pixel shares, light-step edges, outline colour/width, and surface mode)
  - `scene_export.json` (updated `tones`, `outline`, per-object `surface_mode`, `pattern_carrier`,
    `pattern_texture`, and `cannot_carry_over` notes)
  - `meshes/<object>.glb` and `textures/<object>_pattern.png` for pattern-painted meshes
    (baked into `COLOR_0` vertex colours for dense meshes or `TEXCOORD_0` + embedded/external PNG
    for coarse meshes, so RENDOM, Blender, and Unreal share identical geometry and paint).

Runs strictly on CPU (NumPy + PIL + stdlib). Never touches the GPU.

Usage:
    python -B tools/compare/measure_tones.py --export <export_dir> --render <frame.exr>
"""

from __future__ import annotations

import argparse
import io
import json
import math
import shutil
import struct
import sys
import zlib
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_scene  # noqa: E402


# ---------------------------------------------------------------------------
# RENDOM ObjectId hash (exact match to crates/rendom-core/src/name.rs:70-76)
# ---------------------------------------------------------------------------

def rendom_object_id(name: str) -> int:
    """32-bit FNV-1a hash of object name, clamped to >= 1 (0 = sky/miss)."""
    h = 0x811C9DC5
    for byte in name.encode("utf-8"):
        h = ((h ^ byte) * 0x01000193) & 0xFFFFFFFF
    return h if h >= 1 else 1


# ---------------------------------------------------------------------------
# Pure-Python + NumPy multi-part OpenEXR reader & writer (scanline)
# Supports compression: NONE(0), RLE(1), ZIPS/ZIP1(2), ZIP/ZIP16(3)
# Supports pixel types: UINT(0), HALF(1), FLOAT(2)
# ---------------------------------------------------------------------------

EXR_MAGIC = b"\x76\x2f\x31\x01"
EXR_PT_UINT = 0
EXR_PT_HALF = 1
EXR_PT_FLOAT = 2

_EXR_DTYPE = {
    EXR_PT_UINT: np.dtype("<u4"),
    EXR_PT_HALF: np.dtype("<f2"),
    EXR_PT_FLOAT: np.dtype("<f4"),
}
_EXR_ITEMSIZE = {EXR_PT_UINT: 4, EXR_PT_HALF: 2, EXR_PT_FLOAT: 4}
_EXR_LINES_PER_BLOCK = {0: 1, 1: 1, 2: 1, 3: 16}


def _exr_undo_predictor_and_interleave(raw: bytes) -> bytes:
    if not raw:
        return b""
    arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int32)
    if arr.size > 1:
        arr[1:] -= 128
    pred = (np.cumsum(arr) & 0xFF).astype(np.uint8)
    half = (pred.size + 1) // 2
    out = np.empty_like(pred)
    out[0::2] = pred[:half]
    out[1::2] = pred[half:]
    return out.tobytes()


def _exr_apply_interleave_and_predictor(raw: bytes) -> bytes:
    if not raw:
        return b""
    arr = np.frombuffer(raw, dtype=np.uint8)
    inter = np.concatenate((arr[0::2], arr[1::2])).astype(np.int32)
    out = np.empty_like(inter)
    out[0] = inter[0]
    if inter.size > 1:
        out[1:] = (inter[1:] - inter[:-1] + 128) & 0xFF
    return out.astype(np.uint8).tobytes()


def _exr_rle_decompress(data: bytes, expected_len: int) -> bytes:
    out = bytearray()
    i = 0
    n = len(data)
    while i < n and len(out) < expected_len:
        c = struct.unpack_from("<b", data, i)[0]
        i += 1
        if c < 0:
            count = -c
            out.extend(data[i : i + count])
            i += count
        else:
            count = c + 1
            if i >= n:
                break
            out.extend(bytes([data[i]]) * count)
            i += 1
    return _exr_undo_predictor_and_interleave(bytes(out[:expected_len]))


def read_exr_layers(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Reads single-part or multi-part scanline OpenEXR -> {part_name: {channel_name: HxW array}}."""
    blob = path.read_bytes()
    if len(blob) < 8 or blob[:4] != EXR_MAGIC:
        raise ValueError(f"{path} is not a valid OpenEXR file")
    ver = struct.unpack_from("<I", blob, 4)[0]
    multipart = bool(ver & 0x1000)
    pos = 8

    parts_meta: list[dict[str, Any]] = []
    while pos < len(blob):
        if blob[pos] == 0:
            pos += 1
            break
        attrs: dict[str, tuple[str, bytes]] = {}
        while blob[pos] != 0:
            end = blob.index(0, pos)
            aname = blob[pos:end].decode("utf-8", errors="replace")
            pos = end + 1
            end = blob.index(0, pos)
            atype = blob[pos:end].decode("utf-8", errors="replace")
            pos = end + 1
            asz = struct.unpack_from("<I", blob, pos)[0]
            pos += 4
            aval = blob[pos : pos + asz]
            pos += asz
            attrs[aname] = (atype, aval)
        pos += 1  # end of this part header

        ch_bytes = attrs["channels"][1]
        cp = 0
        channels: list[tuple[str, int]] = []
        while cp < len(ch_bytes) and ch_bytes[cp] != 0:
            ce = ch_bytes.index(0, cp)
            cname = ch_bytes[cp:ce].decode("utf-8", errors="replace")
            cp = ce + 1
            ptype = struct.unpack_from("<i", ch_bytes, cp)[0]
            cp += 16
            channels.append((cname, ptype))

        xmin, ymin, xmax, ymax = struct.unpack("<4i", attrs["dataWindow"][1])
        width = xmax - xmin + 1
        height = ymax - ymin + 1
        comp = attrs["compression"][1][0]
        if comp not in _EXR_LINES_PER_BLOCK:
            raise ValueError(f"unsupported OpenEXR compression {comp} in {path}")
        lpb = _EXR_LINES_PER_BLOCK[comp]
        chunk_count = (
            struct.unpack("<i", attrs["chunkCount"][1])[0]
            if "chunkCount" in attrs
            else (height + lpb - 1) // lpb
        )
        part_name = attrs["name"][1].decode("utf-8", errors="replace") if "name" in attrs else f"part{len(parts_meta)}"
        parts_meta.append({
            "name": part_name,
            "channels": channels,
            "xmin": xmin,
            "ymin": ymin,
            "width": width,
            "height": height,
            "compression": comp,
            "lpb": lpb,
            "chunk_count": chunk_count,
        })
        if not multipart:
            break

    # Read offset tables for all parts
    part_offsets: list[list[int]] = []
    for meta in parts_meta:
        cc = meta["chunk_count"]
        offs = list(struct.unpack_from(f"<{cc}Q", blob, pos))
        pos += 8 * cc
        part_offsets.append(offs)

    # Decode each part
    layers: dict[str, dict[str, np.ndarray]] = {}
    for p_idx, meta in enumerate(parts_meta):
        w = meta["width"]
        h = meta["height"]
        ymin = meta["ymin"]
        comp = meta["compression"]
        lpb = meta["lpb"]
        channels = meta["channels"]
        ch_arrays = {cname: np.empty((h, w), dtype=_EXR_DTYPE[ptype]) for cname, ptype in channels}
        bytes_per_line = sum(w * _EXR_ITEMSIZE[ptype] for _, ptype in channels)

        for off in part_offsets[p_idx]:
            cpos = off
            if multipart:
                _part_no = struct.unpack_from("<I", blob, cpos)[0]
                cpos += 4
            y_start, packed_sz = struct.unpack_from("<ii", blob, cpos)
            cpos += 8
            packed = blob[cpos : cpos + packed_sz]
            row0 = y_start - ymin
            n_lines = min(lpb, h - row0)
            expected = n_lines * bytes_per_line

            if comp == 0 or packed_sz == expected:
                raw = packed
            elif comp in (2, 3):
                raw = _exr_undo_predictor_and_interleave(zlib.decompress(packed))
            elif comp == 1:
                raw = _exr_rle_decompress(packed, expected)
            else:
                raise ValueError(f"unsupported OpenEXR compression {comp}")

            rpos = 0
            for dy in range(n_lines):
                y = row0 + dy
                for cname, ptype in channels:
                    nbytes = w * _EXR_ITEMSIZE[ptype]
                    ch_arrays[cname][y] = np.frombuffer(raw, dtype=_EXR_DTYPE[ptype], count=w, offset=rpos)
                    rpos += nbytes

        layers[meta["name"]] = ch_arrays
    return layers


def write_multipart_exr(
    path: Path,
    color_rgb: np.ndarray,
    ids_u32: np.ndarray,
    depth_f32: np.ndarray,
    *,
    sub_ids_u32: np.ndarray | None = None,
    compression: int = 3,
) -> None:
    """Writes a RENDOM-compatible 3-part scanline OpenEXR (`color`, `ids`, `depth`)."""
    h, w = ids_u32.shape
    if sub_ids_u32 is None:
        sub_ids_u32 = np.zeros_like(ids_u32, dtype=np.uint32)
    color_f16 = np.asarray(color_rgb, dtype=np.float16)
    ids_u = np.asarray(ids_u32, dtype=np.uint32)
    sub_u = np.asarray(sub_ids_u32, dtype=np.uint32)
    depth_f = np.asarray(depth_f32, dtype=np.float32)

    parts_spec: list[tuple[str, str, list[tuple[str, int, np.ndarray]]]] = [
        ("color", "color", [
            ("B", EXR_PT_HALF, color_f16[:, :, 2]),
            ("G", EXR_PT_HALF, color_f16[:, :, 1]),
            ("R", EXR_PT_HALF, color_f16[:, :, 0]),
        ]),
        ("ids", "ids", [
            ("ID", EXR_PT_UINT, ids_u),
            ("SUB_ID", EXR_PT_UINT, sub_u),
        ]),
        ("depth", "depth", [
            ("Z", EXR_PT_FLOAT, depth_f),
        ]),
    ]

    lpb = _EXR_LINES_PER_BLOCK[compression]
    chunk_count = (h + lpb - 1) // lpb

    def attr(name: str, typ: str, val: bytes) -> bytes:
        return name.encode("utf-8") + b"\x00" + typ.encode("utf-8") + b"\x00" + struct.pack("<I", len(val)) + val

    out = bytearray()
    out.extend(EXR_MAGIC)
    out.extend(struct.pack("<I", 0x1002))  # version 2, multi-part

    for pname, kind, chs in parts_spec:
        ch_buf = bytearray()
        for cname, ptype, _ in chs:
            ch_buf.extend(cname.encode("utf-8") + b"\x00")
            ch_buf.extend(struct.pack("<iB3xii", ptype, 0, 1, 1))
        ch_buf.append(0)
        box = struct.pack("<4i", 0, 0, w - 1, h - 1)
        out.extend(attr("channels", "chlist", bytes(ch_buf)))
        out.extend(attr("chunkCount", "int", struct.pack("<i", chunk_count)))
        out.extend(attr("compression", "compression", bytes([compression])))
        out.extend(attr("dataWindow", "box2i", box))
        out.extend(attr("displayWindow", "box2i", box))
        out.extend(attr("lineOrder", "lineOrder", b"\x00"))
        out.extend(attr("name", "string", pname.encode("utf-8")))
        out.extend(attr("pixelAspectRatio", "float", struct.pack("<f", 1.0)))
        out.extend(attr("rendom.layer_kind", "string", kind.encode("utf-8")))
        out.extend(attr("screenWindowCenter", "v2f", struct.pack("<2f", 0.0, 0.0)))
        out.extend(attr("screenWindowWidth", "float", struct.pack("<f", 1.0)))
        out.extend(attr("type", "string", b"scanlineimage"))
        out.append(0)
    out.append(0)  # end of all headers

    # Reserve offset tables
    offset_table_positions: list[int] = []
    for _ in parts_spec:
        offset_table_positions.append(len(out))
        out.extend(b"\x00" * (8 * chunk_count))

    # Write chunks and record offsets
    for p_idx, (_, _, chs) in enumerate(parts_spec):
        offsets: list[int] = []
        for y0 in range(0, h, lpb):
            y1 = min(h, y0 + lpb)
            raw_parts: list[bytes] = []
            for y in range(y0, y1):
                for _, _, arr in chs:
                    raw_parts.append(np.ascontiguousarray(arr[y]).tobytes())
            raw = b"".join(raw_parts)
            if compression in (2, 3):
                packed = zlib.compress(_exr_apply_interleave_and_predictor(raw), level=6)
                if len(packed) >= len(raw):
                    packed = raw
            else:
                packed = raw
            offsets.append(len(out))
            out.extend(struct.pack("<Iii", p_idx, y0, len(packed)))
            out.extend(packed)
        struct.pack_into(f"<{chunk_count}Q", out, offset_table_positions[p_idx], *offsets)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))


def load_render_layers(
    render_path: Path | None = None,
    *,
    color_path: Path | None = None,
    ids_path: Path | None = None,
    depth_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads (color_rgb float32 HxWx3 linear, ids uint32 HxW, depth float32 HxW)."""
    color: np.ndarray | None = None
    ids: np.ndarray | None = None
    depth: np.ndarray | None = None

    if render_path is not None:
        layers = read_exr_layers(render_path)
        # Find color part
        col_part = layers.get("color") or next((v for v in layers.values() if "R" in v and "G" in v and "B" in v), None)
        if col_part is not None:
            color = np.stack([
                col_part["R"].astype(np.float32),
                col_part["G"].astype(np.float32),
                col_part["B"].astype(np.float32),
            ], axis=-1)
        id_part = layers.get("ids") or next((v for v in layers.values() if "ID" in v), None)
        if id_part is not None:
            ids = id_part["ID"].astype(np.uint32)
        dep_part = layers.get("depth") or next((v for v in layers.values() if "Z" in v), None)
        if dep_part is not None:
            depth = dep_part["Z"].astype(np.float32)

    if color_path is not None:
        if color_path.suffix.lower() == ".exr":
            ls = read_exr_layers(color_path)
            cp = ls.get("color") or next(iter(ls.values()))
            color = np.stack([cp["R"].astype(np.float32), cp["G"].astype(np.float32), cp["B"].astype(np.float32)], axis=-1)
        elif color_path.suffix.lower() == ".npy":
            color = np.load(color_path).astype(np.float32)
        else:
            img = np.asarray(Image.open(color_path).convert("RGB"), dtype=np.float32) / 255.0
            # Convert sRGB PNG to linear RGB
            color = np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4).astype(np.float32)

    if ids_path is not None:
        if ids_path.suffix.lower() == ".exr":
            ls = read_exr_layers(ids_path)
            ip = ls.get("ids") or next(iter(ls.values()))
            ids = ip.get("ID", next(iter(ip.values()))).astype(np.uint32)
        else:
            ids = np.load(ids_path).astype(np.uint32)

    if depth_path is not None:
        if depth_path.suffix.lower() == ".exr":
            ls = read_exr_layers(depth_path)
            dp = ls.get("depth") or next(iter(ls.values()))
            depth = dp.get("Z", next(iter(dp.values()))).astype(np.float32)
        else:
            depth = np.load(depth_path).astype(np.float32)

    if color is None or ids is None or depth is None:
        missing = [n for n, v in (("color", color), ("ids", ids), ("depth", depth)) if v is None]
        raise ValueError(f"missing required render layers: {', '.join(missing)}")
    if color.shape[:2] != ids.shape or ids.shape != depth.shape:
        raise ValueError(f"layer size mismatch: color={color.shape}, ids={ids.shape}, depth={depth.shape}")
    return np.nan_to_num(color, nan=0.0, posinf=0.0, neginf=0.0), ids, np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# Depth -> 3D world position, surface normals, and direct light (NdotL)
# ---------------------------------------------------------------------------

def _luminance(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def compute_geometry_and_light_fields(
    ids: np.ndarray,
    depth: np.ndarray,
    frame_data: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstructs world position, smooth surface normals, valid-normal mask, and direct-light NdotL."""
    h, w = depth.shape
    cam = frame_data["camera"]
    pos = np.asarray(cam["pos"], dtype=np.float32)
    right = np.asarray(cam["axes"]["right"], dtype=np.float32)
    fwd = np.asarray(cam["axes"]["forward"], dtype=np.float32)
    up = np.asarray(cam["axes"]["up"], dtype=np.float32)
    half_h = float(math.tan(math.radians(float(cam["vfov"])) * 0.5))
    aspect = float(w) / float(h)
    shift_x = float(cam["shift"][0])
    shift_y = float(cam["shift"][1])

    u = (np.arange(w, dtype=np.float32) + 0.5) / float(w)
    v = (np.arange(h, dtype=np.float32) + 0.5) / float(h)
    rx = (2.0 * u - 1.0) * (half_h * aspect) + 2.0 * half_h * shift_x
    ry = (1.0 - 2.0 * v) * half_h + 2.0 * half_h * shift_y

    # Ray per unit forward depth: fwd + rx * right + ry * up
    ray = (
        fwd[None, None, :]
        + rx[None, :, None] * right[None, None, :]
        + ry[:, None, None] * up[None, None, :]
    )
    world_pos = pos[None, None, :] + depth[:, :, None] * ray

    # Central-difference normals on interior pixels where 4-neighbors share ID and smooth depth
    normals = np.zeros((h, w, 3), dtype=np.float32)
    valid_n = np.zeros((h, w), dtype=bool)
    if h >= 3 and w >= 3:
        c_id = ids[1:-1, 1:-1]
        same_id = (
            (c_id > 0)
            & (ids[1:-1, :-2] == c_id)
            & (ids[1:-1, 2:] == c_id)
            & (ids[:-2, 1:-1] == c_id)
            & (ids[2:, 1:-1] == c_id)
        )
        dc = depth[1:-1, 1:-1]
        dl = depth[1:-1, :-2]
        dr = depth[1:-1, 2:]
        du = depth[:-2, 1:-1]
        dd = depth[2:, 1:-1]
        d_tol = np.maximum(0.02, 0.04 * dc)
        smooth_d = (
            (dc > 0.0)
            & (np.abs(dl + dr - 2.0 * dc) <= d_tol)
            & (np.abs(du + dd - 2.0 * dc) <= d_tol)
            & (np.abs(dr - dl) <= 0.25 * dc + 0.5)
            & (np.abs(dd - du) <= 0.25 * dc + 0.5)
        )
        dpdx = world_pos[1:-1, 2:] - world_pos[1:-1, :-2]
        dpdy = world_pos[:-2, 1:-1] - world_pos[2:, 1:-1]  # +up direction
        n_raw = np.cross(dpdx, dpdy)
        n_len = np.linalg.norm(n_raw, axis=-1, keepdims=True)
        ok = same_id & smooth_d & (n_len[..., 0] > 1e-8)
        n_unit = np.where(n_len > 1e-8, n_raw / np.maximum(n_len, 1e-8), 0.0)
        # Ensure normal faces the camera (dot(n, -ray) >= 0)
        flip = np.sum(n_unit * ray[1:-1, 1:-1], axis=-1, keepdims=True) > 0.0
        n_unit = np.where(flip, -n_unit, n_unit)
        normals[1:-1, 1:-1] = np.where(ok[:, :, None], n_unit, 0.0)
        valid_n[1:-1, 1:-1] = ok

    # Direct illumination proxy (NdotL) from active lights
    lights = frame_data.get("lights", [])
    ndotl = np.zeros((h, w), dtype=np.float32)
    total_weight = 0.0
    for l in lights:
        strength = float(l.get("strength", 0.0))
        if strength <= 0.0:
            continue
        c = l.get("colour", [1.0, 1.0, 1.0])
        w_l = strength * (0.2126 * float(c[0]) + 0.7152 * float(c[1]) + 0.0722 * float(c[2]))
        if w_l <= 0.0:
            continue
        kind = l["kind"]
        if kind in ("light.key", "light.rim"):
            to_l = np.asarray(l["direction_to_light"], dtype=np.float32)
            nrm_l = float(np.linalg.norm(to_l))
            if nrm_l > 1e-8:
                to_l = to_l / nrm_l
                dot = np.clip(np.sum(normals * to_l[None, None, :], axis=-1), 0.0, 1.0)
                ndotl += w_l * dot
                total_weight += w_l
        elif kind in ("light.small", "light.spot"):
            lpos = np.asarray(l["place"], dtype=np.float32)
            diff = lpos[None, None, :] - world_pos
            dist2 = np.maximum(np.sum(diff * diff, axis=-1), 0.04)
            dist = np.sqrt(dist2)
            to_l = diff / dist[:, :, None]
            dot = np.clip(np.sum(normals * to_l, axis=-1), 0.0, 1.0)
            ndotl += (w_l / dist2) * dot
            total_weight += w_l

    if total_weight > 0.0:
        ndotl = np.clip(ndotl / total_weight, 0.0, 1.0)
    return world_pos, normals, valid_n, ndotl


# ---------------------------------------------------------------------------
# Boundary distance transform & outline measurement
# ---------------------------------------------------------------------------

def compute_boundary_distance(ids: np.ndarray, depth: np.ndarray, max_dist: int = 5) -> np.ndarray:
    """Returns integer pixel distance (0..max_dist) inward from object-ID or depth-jump boundaries."""
    h, w = ids.shape
    boundary = np.zeros((h, w), dtype=bool)
    valid = ids > 0

    # 4-connected ID boundaries
    if w > 1:
        diff_x = ids[:, 1:] != ids[:, :-1]
        boundary[:, 1:] |= diff_x & valid[:, 1:]
        boundary[:, :-1] |= diff_x & valid[:, :-1]
    if h > 1:
        diff_y = ids[1:, :] != ids[:-1, :]
        boundary[1:, :] |= diff_y & valid[1:, :]
        boundary[:-1, :] |= diff_y & valid[:-1, :]

    # Internal depth-jump boundaries (same object overlapping itself, matching clay.slang line_to)
    if w > 2:
        step_x = np.abs(depth[:, 2:] - depth[:, :-2]) * 0.5
        jump_l = np.abs(depth[:, 1:-1] - depth[:, :-2])
        jump_r = np.abs(depth[:, 1:-1] - depth[:, 2:])
        thr_x = np.maximum(0.08, np.maximum(6.0 * np.minimum(jump_l, jump_r), 0.03 * depth[:, 1:-1]))
        same_x = (ids[:, 1:-1] > 0) & (ids[:, 1:-1] == ids[:, :-2]) & (ids[:, 1:-1] == ids[:, 2:])
        boundary[:, 1:-1] |= same_x & (np.maximum(jump_l, jump_r) > thr_x) & (step_x > 0.02)
    if h > 2:
        step_y = np.abs(depth[2:, :] - depth[:-2, :]) * 0.5
        jump_u = np.abs(depth[1:-1, :] - depth[:-2, :])
        jump_d = np.abs(depth[1:-1, :] - depth[2:, :])
        thr_y = np.maximum(0.08, np.maximum(6.0 * np.minimum(jump_u, jump_d), 0.03 * depth[1:-1, :]))
        same_y = (ids[1:-1, :] > 0) & (ids[1:-1, :] == ids[:-2, :]) & (ids[1:-1, :] == ids[2:, :])
        boundary[1:-1, :] |= same_y & (np.maximum(jump_u, jump_d) > thr_y) & (step_y > 0.02)

    dist = np.full((h, w), max_dist, dtype=np.int16)
    dist[boundary] = 0
    dist[~valid] = -1

    # Iterative 4-connected BFS propagation up to max_dist
    for d in range(1, max_dist):
        prev = dist == (d - 1)
        nbr = np.zeros((h, w), dtype=bool)
        if w > 1:
            nbr[:, 1:] |= prev[:, :-1] & (ids[:, 1:] == ids[:, :-1])
            nbr[:, :-1] |= prev[:, 1:] & (ids[:, :-1] == ids[:, 1:])
        if h > 1:
            nbr[1:, :] |= prev[:-1, :] & (ids[1:, :] == ids[:-1, :])
            nbr[:-1, :] |= prev[1:, :] & (ids[:-1, :] == ids[1:, :])
        dist[valid & (dist == max_dist) & nbr] = d
    return dist


# ---------------------------------------------------------------------------
# Deterministic flat-tone clustering (K = 1..8)
# ---------------------------------------------------------------------------

def _kmeans_rgb(
    pixels: np.ndarray,
    k: int,
    *,
    iters: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic RGB k-means using luminance quantiles + farthest-point chroma seeding."""
    n = pixels.shape[0]
    if k <= 1 or n <= 1:
        c = np.median(pixels, axis=0, keepdims=True).astype(np.float32)
        labels = np.zeros(n, dtype=np.int32)
        dists = np.linalg.norm(pixels - c[0], axis=-1)
        return c, labels, dists

    # Seed first centroid at lowest luminance, then greedily pick farthest RGB point
    lum = _luminance(pixels)
    first_idx = int(np.argmin(lum))
    centers = [pixels[first_idx].copy()]
    min_d2 = np.sum((pixels - centers[0]) ** 2, axis=-1)
    for _ in range(1, k):
        nxt = int(np.argmax(min_d2))
        centers.append(pixels[nxt].copy())
        d2 = np.sum((pixels - centers[-1]) ** 2, axis=-1)
        min_d2 = np.minimum(min_d2, d2)
    centroids = np.stack(centers, axis=0).astype(np.float32)

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        d2 = np.sum((pixels[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
        new_labels = np.argmin(d2, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for ci in range(k):
            m = labels == ci
            if np.any(m):
                centroids[ci] = np.mean(pixels[m], axis=0)

    # Final median polish so flat tones aren't pulled by anti-aliased transition fringes
    for ci in range(k):
        m = labels == ci
        if np.any(m):
            centroids[ci] = np.median(pixels[m], axis=0)

    d2 = np.sum((pixels[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
    labels = np.argmin(d2, axis=1).astype(np.int32)
    dists = np.sqrt(d2[np.arange(n), labels])
    return centroids, labels, dists


def cluster_flat_tones(
    pixels: np.ndarray,
    *,
    max_k: int = 8,
    merge_dist: float = 0.025,
    min_share: float = 0.008,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Finds minimal K <= max_k tones fitting pixels; returns (centroids, shares, p90_err, med_err)."""
    n = pixels.shape[0]
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros(0, dtype=np.float32), 0.0, 0.0

    # Subsample deterministically for speed on huge objects
    if n > 30000:
        stride = max(1, n // 30000)
        sample = pixels[::stride]
    else:
        sample = pixels

    best_c = np.median(sample, axis=0, keepdims=True).astype(np.float32)
    best_p90 = 999.0
    best_med = 999.0

    for k in range(1, max_k + 1):
        c, labels, dists = _kmeans_rgb(sample, k)
        p90 = float(np.percentile(dists, 90))
        med = float(np.median(dists))
        best_c, best_p90, best_med = c, p90, med
        if p90 <= 0.035 and med <= 0.015:
            break

    # Merge nearby centroids and drop tiny < min_share speckles
    d2 = np.sum((sample[:, None, :] - best_c[None, :, :]) ** 2, axis=-1)
    labels = np.argmin(d2, axis=1)
    kept: list[tuple[np.ndarray, int]] = []
    for ci in range(best_c.shape[0]):
        cnt = int(np.sum(labels == ci))
        if cnt > 0:
            kept.append((best_c[ci], cnt))
    kept.sort(key=lambda item: -item[1])

    merged: list[np.ndarray] = []
    for cen, cnt in kept:
        if cnt / float(sample.shape[0]) < min_share and merged:
            continue
        if any(float(np.linalg.norm(cen - prev)) < merge_dist for prev in merged):
            continue
        merged.append(cen)
    if not merged:
        merged = [np.median(sample, axis=0).astype(np.float32)]

    centroids = np.stack(merged, axis=0).astype(np.float32)
    # Sort by luminance ascending
    order = np.argsort(_luminance(centroids))
    centroids = centroids[order]

    # Compute exact shares and residuals over all pixels
    d2_all = np.sum((pixels[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
    lbl_all = np.argmin(d2_all, axis=1)
    dists_all = np.sqrt(d2_all[np.arange(n), lbl_all])
    shares = np.array([float(np.sum(lbl_all == i)) / float(n) for i in range(centroids.shape[0])], dtype=np.float32)
    return centroids, shares, float(np.percentile(dists_all, 90)), float(np.median(dists_all))


def measure_object_outline(
    color: np.ndarray,
    obj_mask: np.ndarray,
    bdist: np.ndarray,
    *,
    max_dist: int = 5,
) -> dict[str, Any]:
    """Measures outline width (in pixels) and RGB colour inside an object mask."""
    interior_mask = obj_mask & (bdist >= 4)
    if int(np.sum(interior_mask)) < 16:
        interior_mask = obj_mask & (bdist >= 2)
    if int(np.sum(interior_mask)) < 8:
        return {"detected": False, "width_px": 0.0, "colour": None, "dark": 0.0}

    int_px = color[interior_mask]
    int_c, _, _, _ = cluster_flat_tones(int_px, max_k=8)
    int_lum = float(np.median(_luminance(int_px)))

    # Distance from any pixel to nearest interior tone
    def dist_to_int(px: np.ndarray) -> np.ndarray:
        return np.min(np.linalg.norm(px[:, None, :] - int_c[None, :, :], axis=-1), axis=1)

    ring0_mask = obj_mask & (bdist == 0)
    if int(np.sum(ring0_mask)) < 4:
        return {"detected": False, "width_px": 0.0, "colour": None, "dark": 0.0}

    r0_px = color[ring0_mask]
    r0_d = dist_to_int(r0_px)
    r0_out = r0_d > 0.05
    if float(np.mean(r0_out)) < 0.35:
        return {"detected": False, "width_px": 0.0, "colour": None, "dark": 0.0}

    outline_col = np.median(r0_px[r0_out], axis=0).astype(np.float32)
    outline_pixels = [r0_px[r0_out]]
    width_px = 1.0

    for d in range(1, max_dist):
        rm = obj_mask & (bdist == d)
        if int(np.sum(rm)) < 4:
            break
        rpx = color[rm]
        d_int = dist_to_int(rpx)
        d_out = np.linalg.norm(rpx - outline_col[None, :], axis=-1)
        is_out = (d_int > 0.05) & (d_out < d_int)
        frac = float(np.mean(is_out))
        if frac >= 0.40:
            width_px += 1.0
            outline_pixels.append(rpx[is_out])
        elif frac >= 0.15:
            width_px += round(frac, 2)
            break
        else:
            break

    all_out = np.concatenate(outline_pixels, axis=0)
    med_out = np.median(all_out, axis=0).astype(np.float32)
    out_lum = float(_luminance(med_out))
    dark = max(0.0, min(1.0, 1.0 - out_lum / max(int_lum, 1e-4))) if out_lum < int_lum else 0.0
    return {
        "detected": True,
        "width_px": round(float(width_px), 2),
        "colour": [round(float(x), 6) for x in med_out],
        "dark": round(float(dark), 4),
    }


def _find_light_step_edges(
    centroids: np.ndarray,
    px_rgb: np.ndarray,
    px_light: np.ndarray,
) -> tuple[list[float], float, np.ndarray]:
    """Finds optimal monotonic NdotL step edges separating tone clusters and returns (edges, accuracy, order)."""
    k = centroids.shape[0]
    d2 = np.sum((px_rgb[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
    lbl = np.argmin(d2, axis=1)

    if k <= 1:
        return [0.0], 1.0, np.array([0], dtype=np.int32)

    # Order clusters by median light value (tie-break by luminance)
    med_l = np.array([
        float(np.median(px_light[lbl == i])) if np.any(lbl == i) else float(i) / float(k)
        for i in range(k)
    ])
    order = np.argsort(med_l)
    centroids_ord = centroids[order]
    inv_order = np.empty(k, dtype=np.int32)
    inv_order[order] = np.arange(k, dtype=np.int32)
    lbl_ord = inv_order[lbl]

    edges = [0.0]
    for i in range(1, k):
        l_lo = px_light[lbl_ord == (i - 1)]
        l_hi = px_light[lbl_ord == i]
        if l_lo.size == 0 or l_hi.size == 0:
            edges.append(round(float(i) / float(k), 4))
            continue
        lo_val = float(np.percentile(l_lo, 20))
        hi_val = float(np.percentile(l_hi, 80))
        if hi_val <= lo_val:
            lo_val = min(float(np.min(l_lo)), float(np.min(l_hi)))
            hi_val = max(float(np.max(l_lo)), float(np.max(l_hi)))
        grid = np.linspace(lo_val, hi_val, 65)
        best_e = float(0.5 * (np.median(l_lo) + np.median(l_hi)))
        best_score = -1.0
        for cand in grid:
            acc_lo = float(np.mean(l_lo < cand))
            acc_hi = float(np.mean(l_hi >= cand))
            score = 0.5 * (acc_lo + acc_hi)
            if score > best_score:
                best_score = score
                best_e = float(cand)
        best_e = max(edges[-1] + 1e-3, min(0.999, best_e))
        edges.append(round(best_e, 4))

    # Predict tone index from px_light using edges
    pred = np.zeros_like(lbl_ord)
    for i in range(1, k):
        pred[px_light >= edges[i]] = i
    accuracy = float(np.mean(pred == lbl_ord))
    return edges, accuracy, order


def analyze_object_surface(
    obj: dict[str, Any],
    obj_id: int,
    color: np.ndarray,
    ids: np.ndarray,
    bdist: np.ndarray,
    normals: np.ndarray,
    valid_n: np.ndarray,
    ndotl: np.ndarray,
    has_active_lights: bool,
) -> dict[str, Any]:
    """Measures flat tones, light steps, outline, and flat_tones vs pattern classification for one object."""
    obj_mask = ids == obj_id
    total_px = int(np.sum(obj_mask))
    if total_px < 16:
        return {
            "object": obj["name"],
            "look": obj.get("look", ""),
            "object_id": obj_id,
            "visible_pixels": total_px,
            "measured": False,
            "surface_mode": "assumed",
            "note": "not visible in reference frame" if total_px == 0 else f"too few pixels ({total_px}) in reference frame",
        }

    outline = measure_object_outline(color, obj_mask, bdist)
    excl_rings = int(math.ceil(outline["width_px"])) if outline["detected"] else 0
    int_mask = obj_mask & (bdist >= excl_rings)
    if int(np.sum(int_mask)) < 16:
        int_mask = obj_mask

    int_px = color[int_mask]
    centroids, shares, p90_err, med_err = cluster_flat_tones(int_px, max_k=8)
    k = centroids.shape[0]

    # Compute smooth-normal pixels & light proxy
    smooth_mask = int_mask & valid_n
    n_smooth = int(np.sum(smooth_mask))
    normal_std = 0.0
    light_acc = 1.0
    edges = [0.0] + [round(float(i) / float(max(k, 1)), 4) for i in range(1, k)]
    order = np.arange(k, dtype=np.int32)

    if n_smooth >= 16:
        sm_n = normals[smooth_mask]
        normal_std = float(np.sqrt(np.sum(np.var(sm_n, axis=0))))
        sm_rgb = color[smooth_mask]
        if has_active_lights:
            sm_l = ndotl[smooth_mask]
        else:
            # Fit directional light vector from normal -> luminance when scene lights have strength 0
            lum_s = _luminance(sm_rgb)
            a_mat = np.concatenate([sm_n, np.ones((sm_n.shape[0], 1), dtype=np.float32)], axis=1)
            coef, _, _, _ = np.linalg.lstsq(a_mat, lum_s, rcond=None)
            ldir = coef[:3]
            ln = float(np.linalg.norm(ldir))
            if ln > 1e-5:
                ldir = ldir / ln
                sm_l = np.clip(sm_n @ ldir, 0.0, 1.0)
            else:
                sm_l = np.zeros(sm_n.shape[0], dtype=np.float32)

        if k >= 2 and normal_std >= 0.03:
            edges, light_acc, order = _find_light_step_edges(centroids, sm_rgb, sm_l)
            centroids = centroids[order]
            shares = shares[order]

    # Classify flat_tones vs pattern
    surface_mode = "flat_tones"
    reason = ""
    if k == 1 and p90_err <= 0.04:
        surface_mode = "flat_tones"
        edges = [0.0]
        reason = "single flat colour"
    elif p90_err > 0.045:
        surface_mode = "pattern"
        reason = f"continuous/textured paint (p90 RGB residual {p90_err:.3f} after {k} bands)"
    elif k >= 2:
        if normal_std < 0.03:
            # Flat plane: distinguish cast shadow (2 tones, same hue, low boundary density) vs spatial pattern
            d2_map = np.sum((color[int_mask][:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
            lbl_int = np.argmin(d2_map, axis=1)
            # Check hue similarity between tones
            c0, c1 = centroids[0], centroids[-1]
            n0, n1 = float(np.linalg.norm(c0)), float(np.linalg.norm(c1))
            cos_hue = float(np.dot(c0, c1) / max(n0 * n1, 1e-6)) if (n0 > 0.02 and n1 > 0.02) else 1.0
            # Spatial transition density inside the object
            lbl_img = np.full(ids.shape, -1, dtype=np.int16)
            lbl_img[int_mask] = lbl_int.astype(np.int16)
            trans_x = (lbl_img[:, 1:] >= 0) & (lbl_img[:, :-1] >= 0) & (lbl_img[:, 1:] != lbl_img[:, :-1])
            trans_y = (lbl_img[1:, :] >= 0) & (lbl_img[:-1, :] >= 0) & (lbl_img[1:, :] != lbl_img[:-1, :])
            trans_rate = float(np.sum(trans_x) + np.sum(trans_y)) / max(float(int_px.shape[0]), 1.0)
            if k == 2 and cos_hue >= 0.96 and trans_rate < 0.025:
                surface_mode = "flat_tones"
                edges = [0.0, 0.15]
                reason = "flat plane lit/shadow split"
            else:
                surface_mode = "pattern"
                reason = f"spatial pattern on flat surface ({k} tones, cos_hue={cos_hue:.2f}, transitions={trans_rate:.3f})"
        elif light_acc < 0.80:
            surface_mode = "pattern"
            reason = f"tones do not follow light step (NdotL match {light_acc:.2f} < 0.80)"
        else:
            surface_mode = "flat_tones"
            reason = f"light-stepped flat tones (NdotL match {light_acc:.2f})"

    steps = [
        {
            "step": i,
            "edge": float(edges[i]),
            "share": round(float(shares[i]), 5),
            "colour": [round(float(c), 6) for c in centroids[i]],
        }
        for i in range(k)
    ]
    return {
        "object": obj["name"],
        "look": obj.get("look", ""),
        "object_id": obj_id,
        "visible_pixels": total_px,
        "interior_pixels": int(int_px.shape[0]),
        "measured": True,
        "surface_mode": surface_mode,
        "p90_rgb_err": round(p90_err, 5),
        "med_rgb_err": round(med_err, 5),
        "normal_std": round(normal_std, 5),
        "light_acc": round(light_acc, 4),
        "outline": outline,
        "steps": steps,
        "note": reason,
    }


# ---------------------------------------------------------------------------
# Pattern baking onto mesh (COLOR_0 vertex colours OR TEXCOORD_0 + PNG texture)
# ---------------------------------------------------------------------------

def _read_glb_geometry(glb_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reads all primitives of a .glb into RENDOM Z-up (positions Nx3, normals Nx3, indices Mx3)."""
    doc, bin_data = export_scene.parse_glb(glb_path.read_bytes())
    accessors = doc.get("accessors", [])
    views = doc.get("bufferViews", [])
    meshes = doc.get("meshes", [])
    nodes = doc.get("nodes", [])

    def read_acc(acc_idx: int) -> np.ndarray:
        acc = accessors[acc_idx]
        bv = views[acc["bufferView"]]
        off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        cnt = int(acc["count"])
        ctype = int(acc["componentType"])
        atype = acc["type"]
        comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[atype]
        dt = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[ctype]
        item_b = np.dtype(dt).itemsize * comps
        stride = int(bv.get("byteStride", item_b))
        if stride == item_b:
            arr = np.frombuffer(bin_data, dtype=dt, count=cnt * comps, offset=off).reshape(cnt, comps)
        else:
            rows = [np.frombuffer(bin_data, dtype=dt, count=comps, offset=off + i * stride) for i in range(cnt)]
            arr = np.stack(rows, axis=0)
        return arr.copy()

    ident = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    scene_idx = doc.get("scene", 0)
    roots = doc["scenes"][scene_idx].get("nodes", []) if doc.get("scenes") else list(range(len(nodes)))

    all_pos: list[np.ndarray] = []
    all_nrm: list[np.ndarray] = []
    all_idx: list[np.ndarray] = []
    v_offset = 0

    def walk(ni: int, parent_m: list[list[float]]) -> None:
        nonlocal v_offset
        node = nodes[ni]
        world = export_scene._mat4_mul(parent_m, export_scene._mat4_from_node(node))
        if "mesh" in node:
            for prim in meshes[node["mesh"]].get("primitives", []):
                p_gltf = read_acc(prim["attributes"]["POSITION"]).astype(np.float32)
                if "NORMAL" in prim["attributes"]:
                    n_gltf = read_acc(prim["attributes"]["NORMAL"]).astype(np.float32)
                else:
                    n_gltf = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (p_gltf.shape[0], 1))
                # Apply node world matrix in glTF space (world is 4x4 row-major)
                m = np.asarray(world, dtype=np.float32)
                p_h = np.concatenate([p_gltf, np.ones((p_gltf.shape[0], 1), dtype=np.float32)], axis=1)
                p_w = (p_h @ m.T)[:, :3]
                n_w = n_gltf @ m[:3, :3].T
                n_len = np.linalg.norm(n_w, axis=-1, keepdims=True)
                n_w = np.where(n_len > 1e-8, n_w / np.maximum(n_len, 1e-8), n_w)
                # glTF Y-up (x, y, z) -> RENDOM Z-up (x, -z, y)
                p_r = np.stack([p_w[:, 0], -p_w[:, 2], p_w[:, 1]], axis=-1)
                n_r = np.stack([n_w[:, 0], -n_w[:, 2], n_w[:, 1]], axis=-1)

                if "indices" in prim:
                    idx = read_acc(prim["indices"]).reshape(-1).astype(np.uint32)
                else:
                    idx = np.arange(p_r.shape[0], dtype=np.uint32)
                idx = idx[: (idx.size // 3) * 3].reshape(-1, 3) + v_offset
                all_pos.append(p_r)
                all_nrm.append(n_r)
                all_idx.append(idx)
                v_offset += p_r.shape[0]
        for ch in node.get("children", []):
            walk(ch, world)

    for r in roots:
        walk(r, ident)

    if not all_pos:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
    return np.concatenate(all_pos, axis=0), np.concatenate(all_nrm, axis=0), np.concatenate(all_idx, axis=0)


def _subdivide_coarse_mesh(
    pos: np.ndarray,
    nrm: np.ndarray,
    tris: np.ndarray,
    subdivs: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subdivides each triangle of a coarse mesh (e.g. 2-tri plane) into subdivs^2 sub-triangles."""
    new_pos: list[np.ndarray] = []
    new_nrm: list[np.ndarray] = []
    new_tris: list[np.ndarray] = []
    base = 0
    s = max(1, int(subdivs))
    for t in tris:
        p0, p1, p2 = pos[t[0]], pos[t[1]], pos[t[2]]
        n0, n1, n2 = nrm[t[0]], nrm[t[1]], nrm[t[2]]
        grid_idx: dict[tuple[int, int], int] = {}
        local_p: list[np.ndarray] = []
        local_n: list[np.ndarray] = []
        for i in range(s + 1):
            for j in range(s + 1 - i):
                u = i / float(s)
                v = j / float(s)
                w = 1.0 - u - v
                p = w * p0 + u * p1 + v * p2
                n = w * n0 + u * n1 + v * n2
                nl = float(np.linalg.norm(n))
                if nl > 1e-8:
                    n = n / nl
                grid_idx[(i, j)] = base + len(local_p)
                local_p.append(p)
                local_n.append(n)
        local_t: list[list[int]] = []
        for i in range(s):
            for j in range(s - i):
                a = grid_idx[(i, j)]
                b = grid_idx[(i + 1, j)]
                c = grid_idx[(i, j + 1)]
                local_t.append([a, b, c])
                if j + 1 < s - i:
                    d = grid_idx[(i + 1, j + 1)]
                    local_t.append([b, d, c])
        new_pos.append(np.asarray(local_p, dtype=np.float32))
        new_nrm.append(np.asarray(local_n, dtype=np.float32))
        new_tris.append(np.asarray(local_t, dtype=np.uint32))
        base += len(local_p)
    return np.concatenate(new_pos, axis=0), np.concatenate(new_nrm, axis=0), np.concatenate(new_tris, axis=0)


def _write_textured_glb_bytes(
    name: str,
    pos_r: np.ndarray,
    nrm_r: np.ndarray,
    uv: np.ndarray,
    tris: np.ndarray,
    png_bytes: bytes,
) -> bytes:
    """Writes a self-contained glTF 2.0 binary with POSITION, NORMAL, TEXCOORD_0, and embedded PNG texture."""
    # RENDOM Z-up (x, y, z) -> glTF Y-up (x, z, -y)
    pos_g = np.stack([pos_r[:, 0], pos_r[:, 2], -pos_r[:, 1]], axis=-1).astype(np.float32)
    nrm_g = np.stack([nrm_r[:, 0], nrm_r[:, 2], -nrm_r[:, 1]], axis=-1).astype(np.float32)
    uv_g = np.asarray(uv, dtype=np.float32)
    idx_flat = np.ascontiguousarray(tris.reshape(-1), dtype=np.uint32)

    buf = bytearray()
    views: list[dict[str, Any]] = []

    def add_view(raw: bytes, target: int | None) -> int:
        while len(buf) % 4 != 0:
            buf.append(0)
        off = len(buf)
        buf.extend(raw)
        vi = len(views)
        entry: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            entry["target"] = target
        views.append(entry)
        return vi

    p_vi = add_view(np.ascontiguousarray(pos_g).tobytes(), 34962)
    n_vi = add_view(np.ascontiguousarray(nrm_g).tobytes(), 34962)
    u_vi = add_view(np.ascontiguousarray(uv_g).tobytes(), 34962)
    i_vi = add_view(idx_flat.tobytes(), 34963)
    img_vi = add_view(png_bytes, None)
    while len(buf) % 4 != 0:
        buf.append(0)

    p_lo = [float(x) for x in np.min(pos_g, axis=0)]
    p_hi = [float(x) for x in np.max(pos_g, axis=0)]

    doc = {
        "asset": {"version": "2.0", "generator": "rendom-compare-measure_tones"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": img_vi, "mimeType": "image/png", "name": f"{name}_pattern"}],
        "textures": [{"sampler": 0, "source": 0}],
        "materials": [{
            "name": name,
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
        }],
        "meshes": [{
            "name": name,
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                "indices": 3,
                "material": 0,
            }],
        }],
        "buffers": [{"byteLength": len(buf)}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": p_vi, "componentType": 5126, "count": int(pos_g.shape[0]), "type": "VEC3", "min": p_lo, "max": p_hi},
            {"bufferView": n_vi, "componentType": 5126, "count": int(nrm_g.shape[0]), "type": "VEC3"},
            {"bufferView": u_vi, "componentType": 5126, "count": int(uv_g.shape[0]), "type": "VEC2"},
            {"bufferView": i_vi, "componentType": 5125, "count": int(idx_flat.size), "type": "SCALAR"},
        ],
    }
    jb = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    jb += b" " * ((-len(jb)) % 4)
    total = 12 + 8 + len(jb) + 8 + len(buf)
    return b"glTF" + struct.pack("<III", 2, total, len(jb)) + b"JSON" + jb + struct.pack("<I", len(buf)) + b"BIN\x00" + bytes(buf)


def _linear_to_srgb_u8(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-8), 1.0 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def _project_vertices(
    verts_world: np.ndarray,
    frame_data: dict[str, Any],
    w: int,
    h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized projection matching Camera::screen -> (sx, sy, depth)."""
    cam = frame_data["camera"]
    pos = np.asarray(cam["pos"], dtype=np.float32)
    right = np.asarray(cam["axes"]["right"], dtype=np.float32)
    fwd = np.asarray(cam["axes"]["forward"], dtype=np.float32)
    up = np.asarray(cam["axes"]["up"], dtype=np.float32)
    half_h = float(math.tan(math.radians(float(cam["vfov"])) * 0.5))
    aspect = float(w) / float(h)
    shift = cam["shift"]

    way = verts_world - pos[None, :]
    depth = way @ fwd
    safe_d = np.where(depth > 1e-4, depth, 1.0)
    half = half_h * safe_d
    sx = 0.5 + 0.5 * (way @ right) / (half * aspect) - float(shift[0]) / aspect
    sy = 0.5 - 0.5 * (way @ up) / half + float(shift[1])
    return sx, sy, depth


def bake_pattern_onto_mesh(
    out_dir: Path,
    obj: dict[str, Any],
    obj_id: int,
    color: np.ndarray,
    ids: np.ndarray,
    depth: np.ndarray,
    bdist: np.ndarray,
    frame_data: dict[str, Any],
    excl_rings: int,
) -> dict[str, Any]:
    """Bakes a pattern-painted surface into COLOR_0 (dense mesh) or TEXCOORD_0 + PNG (coarse mesh)."""
    kind = obj["kind"]
    if kind in ("field_proxy", "copies") or not obj.get("mesh_glb"):
        return {
            "carrier": "none",
            "texture": None,
            "mesh_glb": obj.get("mesh_glb"),
            "visible_vertex_fraction": 0.0,
            "cannot_carry_over": (
                "unbaked Build::Field proxy (no real mesh yet; bake form in AE-89 first)"
                if kind == "field_proxy"
                else f"object kind '{kind}' has no single baked mesh to carry a screen pattern"
            ),
        }

    src_glb = out_dir / obj["mesh_glb"]
    if not src_glb.is_file():
        return {
            "carrier": "none",
            "texture": None,
            "mesh_glb": obj.get("mesh_glb"),
            "visible_vertex_fraction": 0.0,
            "cannot_carry_over": f"mesh file missing: {obj['mesh_glb']}",
        }

    pos_l, nrm_l, tris = _read_glb_geometry(src_glb)
    if pos_l.shape[0] == 0 or tris.shape[0] == 0:
        return {
            "carrier": "none",
            "texture": None,
            "mesh_glb": obj.get("mesh_glb"),
            "visible_vertex_fraction": 0.0,
            "cannot_carry_over": "empty mesh geometry",
        }

    # Transform vertices to world space matching RENDOM placement
    yaw_rad = math.radians(float(obj.get("yaw", 0.0)))
    c_y, s_y = math.cos(yaw_rad), math.sin(yaw_rad)
    sc = np.asarray(obj["scale"], dtype=np.float32)
    origin = np.asarray(obj["world_origin"], dtype=np.float32)

    def to_world(p_local: np.ndarray) -> np.ndarray:
        ps = p_local * sc[None, :]
        rx = c_y * ps[:, 0] - s_y * ps[:, 1]
        ry = s_y * ps[:, 0] + c_y * ps[:, 1]
        return np.stack([rx, ry, ps[:, 2]], axis=-1) + origin[None, :]

    h, w = ids.shape
    pos_w = to_world(pos_l)
    sx, sy, vdepth = _project_vertices(pos_w, frame_data, w, h)
    px = np.floor(sx * w).astype(np.int32)
    py = np.floor(sy * h).astype(np.int32)
    in_bounds = (vdepth > 0.0) & (px >= 0) & (px < w) & (py >= 0) & (py < h)

    # Visibility test: matching object ID and depth agreement
    vis = np.zeros(pos_l.shape[0], dtype=bool)
    ib_idx = np.nonzero(in_bounds)[0]
    if ib_idx.size > 0:
        hit_id = ids[py[ib_idx], px[ib_idx]]
        hit_d = depth[py[ib_idx], px[ib_idx]]
        d_tol = np.maximum(0.08, 0.04 * vdepth[ib_idx])
        vis[ib_idx] = (hit_id == obj_id) & (np.abs(hit_d - vdepth[ib_idx]) <= d_tol)

    n_vis = int(np.sum(vis))
    vis_frac = float(n_vis) / float(pos_l.shape[0])

    # Measure median projected triangle edge length in pixels to choose COLOR_0 vs texture_png
    edge_lens: list[float] = []
    vis_tris = vis[tris[:, 0]] & vis[tris[:, 1]] & vis[tris[:, 2]]
    if np.any(vis_tris):
        vt = tris[vis_tris]
        pts2d = np.stack([sx * w, sy * h], axis=-1)
        e0 = np.linalg.norm(pts2d[vt[:, 1]] - pts2d[vt[:, 0]], axis=-1)
        e1 = np.linalg.norm(pts2d[vt[:, 2]] - pts2d[vt[:, 1]], axis=-1)
        e2 = np.linalg.norm(pts2d[vt[:, 0]] - pts2d[vt[:, 2]], axis=-1)
        med_edge_px = float(np.median(np.concatenate([e0, e1, e2])))
    else:
        med_edge_px = 999.0

    # Prepare clean interior colour image for sampling (inpaint outline pixels inside object mask)
    obj_mask = ids == obj_id
    int_mask = obj_mask & (bdist >= excl_rings)
    if int(np.sum(int_mask)) < 8:
        int_mask = obj_mask
    med_obj_col = np.median(color[int_mask], axis=0).astype(np.float32) if np.any(int_mask) else np.array([0.5, 0.5, 0.5], dtype=np.float32)

    # Choose carrier: dense mesh with small screen triangles -> COLOR_0; coarse mesh -> TEXCOORD_0 + PNG
    use_vertex_colours = (n_vis >= 64) and (med_edge_px <= 6.0) and (kind != "plane")
    dest_glb_rel = f"meshes/{obj['name']}.glb"
    dest_glb_abs = out_dir / dest_glb_rel

    if use_vertex_colours:
        # Fill outline/missing samples cleanly from nearest interior pixel in 3x3 window
        filled_col = color.copy()
        filled_ok = int_mask.copy()
        for _ in range(max(2, excl_rings + 1)):
            need = obj_mask & (~filled_ok)
            if not np.any(need):
                break
            acc = np.zeros_like(filled_col)
            cnt = np.zeros((h, w), dtype=np.float32)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                src_y0, src_y1 = max(0, -dy), h - max(0, dy)
                dst_y0, dst_y1 = max(0, dy), h - max(0, -dy)
                src_x0, src_x1 = max(0, -dx), w - max(0, dx)
                dst_x0, dst_x1 = max(0, dx), w - max(0, -dx)
                m = filled_ok[src_y0:src_y1, src_x0:src_x1]
                acc[dst_y0:dst_y1, dst_x0:dst_x1] += np.where(m[:, :, None], filled_col[src_y0:src_y1, src_x0:src_x1], 0.0)
                cnt[dst_y0:dst_y1, dst_x0:dst_x1] += m.astype(np.float32)
            upd = need & (cnt > 0)
            filled_col[upd] = acc[upd] / cnt[upd, None]
            filled_ok[upd] = True

        v_cols = np.tile(med_obj_col[None, :], (pos_l.shape[0], 1)).astype(np.float32)
        vis_idx = np.nonzero(vis)[0]
        v_cols[vis_idx] = filled_col[py[vis_idx], px[vis_idx]]

        # Propagate colours to occluded/back vertices via mesh-edge BFS
        if n_vis < pos_l.shape[0]:
            adj: list[list[int]] = [[] for _ in range(pos_l.shape[0])]
            for a, b, c in tris:
                ai, bi, ci = int(a), int(b), int(c)
                adj[ai].extend((bi, ci))
                adj[bi].extend((ai, ci))
                adj[ci].extend((ai, bi))
            seen_v = vis.copy()
            q: deque[int] = deque(int(i) for i in vis_idx)
            while q:
                u = q.popleft()
                for nb in adj[u]:
                    if not seen_v[nb]:
                        seen_v[nb] = True
                        v_cols[nb] = v_cols[u]
                        q.append(nb)

        glb_bytes = export_scene.write_glb_bytes(
            obj["name"],
            pos_l.tolist(),
            nrm_l.tolist(),
            tris.reshape(-1).tolist(),
            v_cols.tolist(),
        )
        dest_glb_abs.write_bytes(glb_bytes)
        cannot = (
            ""
            if vis_frac >= 0.98
            else f"{(1.0 - vis_frac) * 100.0:.1f}% of vertices occluded/off-screen in reference frame (filled from nearest visible edge)"
        )
        return {
            "carrier": "vertex_colours",
            "texture": None,
            "mesh_glb": dest_glb_rel,
            "visible_vertex_fraction": round(vis_frac, 4),
            "median_edge_px": round(med_edge_px, 2),
            "cannot_carry_over": cannot,
        }

    # Coarse mesh -> subdivide if very coarse (prevents perspective UV bowing on quads/boxes), bake cropped PNG texture
    ys, xs = np.nonzero(obj_mask)
    if ys.size == 0:
        return {
            "carrier": "none",
            "texture": None,
            "mesh_glb": obj.get("mesh_glb"),
            "visible_vertex_fraction": 0.0,
            "cannot_carry_over": "0 visible pixels in reference frame",
        }
    pad = 4
    y0 = max(0, int(np.min(ys)) - pad)
    y1 = min(h - 1, int(np.max(ys)) + pad)
    x0 = max(0, int(np.min(xs)) - pad)
    x1 = min(w - 1, int(np.max(xs)) + pad)
    crop_h = y1 - y0 + 1
    crop_w = x1 - x0 + 1

    crop_col = color[y0 : y1 + 1, x0 : x1 + 1].copy()
    crop_ok = int_mask[y0 : y1 + 1, x0 : x1 + 1].copy()
    crop_col[~crop_ok] = med_obj_col

    # Dilate valid interior pixels outward by 8 px to prevent background/outline bleed on bilinear sampling
    for _ in range(max(8, excl_rings + 2)):
        need = ~crop_ok
        if not np.any(need):
            break
        acc = np.zeros_like(crop_col)
        cnt = np.zeros((crop_h, crop_w), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sy0, sy1 = max(0, -dy), crop_h - max(0, dy)
            dy0, dy1 = max(0, dy), crop_h - max(0, -dy)
            sx0, sx1 = max(0, -dx), crop_w - max(0, dx)
            dx0, dx1 = max(0, dx), crop_w - max(0, -dx)
            m = crop_ok[sy0:sy1, sx0:sx1]
            acc[dy0:dy1, dx0:dx1] += np.where(m[:, :, None], crop_col[sy0:sy1, sx0:sx1], 0.0)
            cnt[dy0:dy1, dx0:dx1] += m.astype(np.float32)
        upd = need & (cnt > 0)
        if not np.any(upd):
            break
        crop_col[upd] = acc[upd] / cnt[upd, None]
        crop_ok[upd] = True

    tex_rel = f"textures/{obj['name']}_pattern.png"
    tex_abs = out_dir / tex_rel
    tex_abs.parent.mkdir(parents=True, exist_ok=True)
    png_img = Image.fromarray(_linear_to_srgb_u8(crop_col), mode="RGB")
    png_buf = io.BytesIO()
    png_img.save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()
    tex_abs.write_bytes(png_bytes)

    # Subdivide coarse meshes (< 256 tris) so screen-projected UVs stay perspective-accurate on planes/boxes
    if tris.shape[0] <= 32:
        sub_pos, sub_nrm, sub_tris = _subdivide_coarse_mesh(pos_l, nrm_l, tris, subdivs=16)
    elif tris.shape[0] <= 256:
        sub_pos, sub_nrm, sub_tris = _subdivide_coarse_mesh(pos_l, nrm_l, tris, subdivs=4)
    else:
        sub_pos, sub_nrm, sub_tris = pos_l, nrm_l, tris

    sub_w = to_world(sub_pos)
    sub_sx, sub_sy, sub_d = _project_vertices(sub_w, frame_data, w, h)
    # Map screen coordinates to cropped texture UVs [0, 1] (glTF TEXCOORD_0 origin is top-left, matching PNG!)
    u = (sub_sx * float(w) - float(x0)) / float(max(crop_w, 1))
    v = (sub_sy * float(h) - float(y0)) / float(max(crop_h, 1))
    uv = np.stack([np.clip(u, 0.0, 1.0), np.clip(v, 0.0, 1.0)], axis=-1).astype(np.float32)

    # Check how many subdivided vertices fall inside the visible mask
    spx = np.clip(np.floor(sub_sx * w).astype(np.int32), 0, w - 1)
    spy = np.clip(np.floor(sub_sy * h).astype(np.int32), 0, h - 1)
    s_in = (sub_d > 0.0) & (sub_sx >= 0.0) & (sub_sx <= 1.0) & (sub_sy >= 0.0) & (sub_sy <= 1.0)
    s_vis = s_in & (ids[spy, spx] == obj_id)
    sub_vis_frac = float(np.mean(s_vis)) if s_vis.size > 0 else 0.0

    glb_bytes = _write_textured_glb_bytes(obj["name"], sub_pos, sub_nrm, uv, sub_tris, png_bytes)
    dest_glb_abs.write_bytes(glb_bytes)

    cannot = (
        ""
        if sub_vis_frac >= 0.95
        else f"camera-projected texture covers {sub_vis_frac * 100.0:.1f}% of surface directly; off-screen/occluded regions clamped to edge colour"
    )
    return {
        "carrier": "texture_png",
        "texture": tex_rel,
        "mesh_glb": dest_glb_rel,
        "visible_vertex_fraction": round(sub_vis_frac, 4),
        "median_edge_px": round(med_edge_px, 2),
        "cannot_carry_over": cannot,
    }


# ---------------------------------------------------------------------------
# Main driver: measure tones & update tones.tsv, scene_export.json, unreal/
# ---------------------------------------------------------------------------

def measure_export_tones(
    export_dir: Path,
    *,
    render_path: Path | None = None,
    color_path: Path | None = None,
    ids_path: Path | None = None,
    depth_path: Path | None = None,
    frame_index: int = 0,
) -> dict[str, Any]:
    export_dir = export_dir.resolve()
    scene_json_path = export_dir / "scene_export.json"
    data = json.loads(scene_json_path.read_text(encoding="utf-8"))
    frames = data["frames"]
    frame_data = next((f for f in frames if int(f["frame"]) == frame_index), frames[0])

    color, ids, depth = load_render_layers(
        render_path,
        color_path=color_path,
        ids_path=ids_path,
        depth_path=depth_path,
    )
    _, normals, valid_n, ndotl = compute_geometry_and_light_fields(ids, depth, frame_data)
    bdist = compute_boundary_distance(ids, depth, max_dist=5)
    has_active_lights = len(frame_data.get("lights", [])) > 0

    obj_reports: list[dict[str, Any]] = []
    by_look: dict[str, list[dict[str, Any]]] = {}
    cannot_carry_over: list[dict[str, str]] = []

    for obj in data.get("objects", []):
        oid = rendom_object_id(obj["name"])
        rep = analyze_object_surface(obj, oid, color, ids, bdist, normals, valid_n, ndotl, has_active_lights)
        rep["pattern_carrier"] = "none"
        rep["pattern_texture"] = None

        if rep["measured"] and rep["surface_mode"] == "pattern":
            excl = int(math.ceil(rep["outline"]["width_px"])) if rep["outline"]["detected"] else 0
            bake_res = bake_pattern_onto_mesh(export_dir, obj, oid, color, ids, depth, bdist, frame_data, excl)
            rep["pattern_carrier"] = bake_res["carrier"]
            rep["pattern_texture"] = bake_res["texture"]
            rep["visible_vertex_fraction"] = bake_res["visible_vertex_fraction"]
            if bake_res["mesh_glb"]:
                obj["mesh_glb"] = bake_res["mesh_glb"]
            obj["pattern_carrier"] = bake_res["carrier"]
            obj["pattern_texture"] = bake_res["texture"]
            obj["surface_mode"] = "pattern"
            if bake_res["cannot_carry_over"]:
                rep["cannot_carry_over"] = bake_res["cannot_carry_over"]
                cannot_carry_over.append({"object": obj["name"], "reason": bake_res["cannot_carry_over"]})
        elif rep["measured"]:
            obj["surface_mode"] = "flat_tones"
            obj["pattern_carrier"] = "none"
            obj["pattern_texture"] = None
        else:
            obj["surface_mode"] = "assumed"
            cannot_carry_over.append({"object": obj["name"], "reason": rep["note"]})

        obj_reports.append(rep)
        by_look.setdefault(obj.get("look", ""), []).append(rep)

    # Aggregate scene-wide outline summary from all objects where an outline was detected
    out_widths = [r["outline"]["width_px"] for r in obj_reports if r.get("measured") and r["outline"]["detected"]]
    out_cols = [r["outline"]["colour"] for r in obj_reports if r.get("measured") and r["outline"]["detected"] and r["outline"]["colour"]]
    out_darks = [r["outline"]["dark"] for r in obj_reports if r.get("measured") and r["outline"]["detected"]]
    outline = dict(data.get("outline", {}))
    if out_widths:
        med_w = round(float(np.median(out_widths)), 2)
        med_c = [round(float(x), 6) for x in np.median(np.asarray(out_cols, dtype=np.float32), axis=0)]
        med_d = round(float(np.median(out_darks)), 4)
        outline["measured"] = True
        outline["source"] = "measured"
        outline["width_px"] = med_w
        outline["colour"] = med_c
        outline["line_dark"] = med_d
    else:
        outline["measured"] = False
        outline["source"] = "assumed"
        outline.setdefault("width_px", 1.0)
        outline.setdefault("colour", [0.0, 0.0, 0.0])

    # Update look rows in data["tones"]
    for mat in data.get("tones", []):
        lname = mat["look"]
        reps = [r for r in by_look.get(lname, []) if r.get("measured")]
        if not reps:
            mat["source"] = "assumed"
            mat["surface_mode"] = "flat_tones"
            mat["pattern_carrier"] = "none"
            mat["pattern_texture"] = None
            mat["outline_width_px"] = float(outline.get("width_px", 1.0))
            mat["outline_colour"] = list(outline.get("colour", [0.0, 0.0, 0.0]))
            mat["outline_dark"] = float(outline.get("line_dark", 0.35))
            mat["note"] = "assumed (not visible in reference frame)"
            for st in mat.get("steps", []):
                st.setdefault("share", round(1.0 / max(len(mat["steps"]), 1), 5))
            continue

        # Pick dominant visible object for this look (largest pixel count)
        dom = max(reps, key=lambda r: r["visible_pixels"])
        mat["source"] = "measured"
        mat["surface_mode"] = dom["surface_mode"]
        mat["pattern_carrier"] = dom["pattern_carrier"]
        mat["pattern_texture"] = dom["pattern_texture"]
        mat["steps"] = dom["steps"]
        mat["base_colour"] = dom["steps"][-1]["colour"]
        mat["outline_width_px"] = float(dom["outline"]["width_px"]) if dom["outline"]["detected"] else 0.0
        mat["outline_colour"] = (
            list(dom["outline"]["colour"])
            if dom["outline"]["detected"] and dom["outline"]["colour"]
            else list(outline.get("colour", [0.0, 0.0, 0.0]))
        )
        mat["outline_dark"] = float(dom["outline"]["dark"]) if dom["outline"]["detected"] else 0.0
        note_parts = [dom["note"]]
        if dom.get("cannot_carry_over"):
            note_parts.append(dom["cannot_carry_over"])
        mat["note"] = "; ".join(p for p in note_parts if p)

    data["outline"] = outline
    data["measured_summary"] = {
        "source_render": str(render_path or color_path),
        "frame": int(frame_data["frame"]),
        "measured_looks": sum(1 for m in data.get("tones", []) if m.get("source") == "measured"),
        "assumed_looks": sum(1 for m in data.get("tones", []) if m.get("source") != "measured"),
        "pattern_objects": sum(1 for r in obj_reports if r.get("surface_mode") == "pattern"),
        "baked_vertex_colour_objects": sum(1 for r in obj_reports if r.get("pattern_carrier") == "vertex_colours"),
        "baked_texture_objects": sum(1 for r in obj_reports if r.get("pattern_carrier") == "texture_png"),
        "cannot_carry_over": cannot_carry_over,
        "objects": obj_reports,
    }

    # Write updated tones.tsv, scene_export.json, and unreal/ copies
    export_scene.write_tones_tsv(export_dir / "tones.tsv", data["tones"], outline)
    scene_json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    if (export_dir / "unreal").is_dir():
        export_scene.write_unreal_folder(export_dir, data, data["verify_points"])

    return data["measured_summary"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Measure flat tones, outlines, and bake patterns from a finished RENDOM frame.")
    p.add_argument("--export", required=True, help="Export folder created by export_scene.py")
    p.add_argument("--render", default=None, help="Multi-part RENDOM .exr containing color, ids, depth")
    p.add_argument("--color", default=None, help="Optional separate colour layer (.exr/.png/.npy)")
    p.add_argument("--ids", default=None, help="Optional separate ids layer (.exr/.npy)")
    p.add_argument("--depth", default=None, help="Optional separate depth layer (.exr/.npy)")
    p.add_argument("--frame", type=int, default=0, help="Frame index in scene_export.json (default: 0)")
    p.add_argument("--report-out", default=None, help="Optional JSON summary output path")
    args = p.parse_args(argv)

    summary = measure_export_tones(
        Path(args.export),
        render_path=Path(args.render) if args.render else None,
        color_path=Path(args.color) if args.color else None,
        ids_path=Path(args.ids) if args.ids else None,
        depth_path=Path(args.depth) if args.depth else None,
        frame_index=args.frame,
    )
    if args.report_out:
        rp = Path(args.report_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "measured_looks": summary["measured_looks"],
        "assumed_looks": summary["assumed_looks"],
        "pattern_objects": summary["pattern_objects"],
        "baked_vertex_colour_objects": summary["baked_vertex_colour_objects"],
        "baked_texture_objects": summary["baked_texture_objects"],
        "cannot_carry_over_count": len(summary["cannot_carry_over"]),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
