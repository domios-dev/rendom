"""Procedural glTF 2.0 (.glb), PNG texture, and .rtab generators for tools/limits.

Generates valid binary .glb meshes (static, multi-layer alpha cutout, textured, and
animated skinned rigs) with deterministic geometry and exact triangle counts.
Uses numpy + PIL when available (fast path for multi-million triangle meshes),
writing all files in glTF Y-up (+Z front) coordinates that RENDOM converts to Z-up (-Y front).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import struct
import sys
import zlib
from typing import Any

import numpy as np

try:
    from PIL import Image
except ImportError:
    Image = None

# Add repo tools/ to path so we can reuse tools/rendom_table.py
_REPO_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_TOOLS not in sys.path:
    sys.path.insert(0, _REPO_TOOLS)
import rendom_table  # noqa: E402


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) & 3
    return data if rem == 0 else data + pad_byte * (4 - rem)


def _pack_glb(gltf: dict[str, Any], bin_chunks: list[bytes], out_path: str) -> str:
    """Assemble and atomically write a binary glTF 2.0 (.glb) file, returning SHA-256."""
    bin_blob = _pad4(b"".join(bin_chunks), b"\x00")
    gltf["buffers"] = [{"byteLength": len(bin_blob)}]
    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    bin_hdr = struct.pack("<II", len(bin_blob), 0x004E4942)
    glb = header + json_hdr + json_bytes + bin_hdr + bin_blob

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = f"{out_path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(glb)
    os.replace(tmp, out_path)
    return hashlib.sha256(glb).hexdigest()


def _append_chunk(chunks: list[bytes], raw: bytes) -> tuple[int, int]:
    """Append 4-byte-aligned raw bytes, returning (offset, length)."""
    cur = sum(len(c) for c in chunks)
    pad = (4 - (cur & 3)) & 3
    if pad:
        chunks.append(b"\x00" * pad)
        cur += pad
    chunks.append(raw)
    return cur, len(raw)


def _encode_png_rgba(arr: np.ndarray) -> bytes:
    """Encode HxWx4 uint8 RGBA numpy array to PNG bytes."""
    h, w, c = arr.shape
    assert c == 4 and arr.dtype == np.uint8
    if Image is not None:
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGBA").save(buf, format="PNG", compress_level=1)
        return buf.getvalue()
    # Stdlib fallback
    raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))
    comp = zlib.compress(raw_rows, level=1)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", comp) + chunk(b"IEND", b"")


def make_texture_png(width: int, height: int, pattern: str = "checker", seed: int = 1) -> bytes:
    """Create procedural RGBA PNG texture bytes for texture / material tests."""
    ys = np.linspace(0.0, 1.0, height, endpoint=False, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, width, endpoint=False, dtype=np.float32)[None, :]
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[..., 3] = 255

    if pattern == "checker":
        tile = max(4, min(width, height) // 16)
        cx = (np.arange(width)[None, :] // tile) & 1
        cy = (np.arange(height)[:, None] // tile) & 1
        m = cx ^ cy
        r0 = 80 + ((seed * 53) % 140)
        g0 = 80 + ((seed * 97) % 140)
        b0 = 80 + ((seed * 131) % 140)
        rgba[..., 0] = np.where(m, r0, 220)
        rgba[..., 1] = np.where(m, g0, 220)
        rgba[..., 2] = np.where(m, b0, 220)
    elif pattern == "noise":
        rng = np.random.default_rng(seed)
        rgba[..., :3] = rng.integers(30, 230, size=(height, width, 3), dtype=np.uint8)
    elif pattern == "alpha_leaf":
        # Leaf / lattice cutout mask with ~45% open holes for multi-layer alpha stress
        u = xs * 6.0
        v = ys * 6.0
        fx = np.abs((u % 1.0) - 0.5)
        fy = np.abs((v % 1.0) - 0.5)
        rad = np.sqrt(fx * fx + fy * fy)
        inside = rad < 0.34
        rgba[..., 0] = np.where(inside, 55, 20)
        rgba[..., 1] = np.where(inside, 130, 40)
        rgba[..., 2] = np.where(inside, 45, 18)
        rgba[..., 3] = np.where(inside, 255, 0)
    elif pattern == "alpha_glass_grid":
        # Semi-transparent tint (alpha=140) with solid frame border (alpha=255)
        border = (xs < 0.04) | (xs > 0.96) | (ys < 0.04) | (ys > 0.96)
        hole = ((np.sin(xs * 24.0) * np.sin(ys * 24.0)) > 0.25) & (~border)
        rgba[..., 0] = np.where(border, 60, 175)
        rgba[..., 1] = np.where(border, 65, 215)
        rgba[..., 2] = np.where(border, 70, 230)
        rgba[..., 3] = np.where(border, 255, np.where(hole, 0, 145))
    elif pattern == "brushed_normal":
        # Fine horizontal brushed micro-grooves in tangent-space normal map
        rng = np.random.default_rng(seed)
        row_noise = rng.normal(0.0, 0.22, size=(height, 1)).astype(np.float32)
        fine = np.sin(ys * height * 0.9 + seed) * 0.14 + row_noise
        ny = np.clip(fine, -0.5, 0.5)
        nx = np.sin(xs * 12.0) * 0.03
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.01, 1.0))
        rgba[..., 0] = np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        rgba[..., 1] = np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        rgba[..., 2] = np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    elif pattern == "skin":
        # Subtle warm skin tone with pores & blush variation
        rng = np.random.default_rng(seed)
        pores = rng.normal(0.0, 6.0, size=(height, width)).astype(np.float32)
        blush = np.exp(-((xs - 0.5) ** 2 + (ys - 0.55) ** 2) * 14.0) * 24.0
        rgba[..., 0] = np.clip(208 + blush + pores, 0, 255).astype(np.uint8)
        rgba[..., 1] = np.clip(154 - blush * 0.3 + pores * 0.8, 0, 255).astype(np.uint8)
        rgba[..., 2] = np.clip(126 - blush * 0.4 + pores * 0.7, 0, 255).astype(np.uint8)
    elif pattern == "skin_normal":
        rng = np.random.default_rng(seed)
        nx = rng.normal(0.0, 0.08, size=(height, width)).astype(np.float32)
        ny = rng.normal(0.0, 0.08, size=(height, width)).astype(np.float32)
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.01, 1.0))
        rgba[..., 0] = np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        rgba[..., 1] = np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        rgba[..., 2] = np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    elif pattern == "fine_stripes":
        # High-frequency alternating lines for flicker-in-motion test
        stripe = ((np.arange(width)[None, :] // 2) & 1)
        rgba[..., 0] = np.where(stripe, 235, 25)
        rgba[..., 1] = np.where(stripe, 235, 25)
        rgba[..., 2] = np.where(stripe, 235, 25)
    elif pattern == "hair_cards":
        # Thin vertical hair strands with alpha cutout
        rng = np.random.default_rng(seed)
        strands = np.zeros((height, width), dtype=np.float32)
        for i in range(48):
            x0 = rng.uniform(0.05, 0.95)
            phase = rng.uniform(0.0, 6.28)
            amp = rng.uniform(0.01, 0.03)
            cx = x0 + amp * np.sin(ys * 8.0 + phase)
            dist = np.abs(xs - cx)
            w_strand = 0.006 * (1.0 - 0.5 * ys)
            strands = np.maximum(strands, (dist < w_strand).astype(np.float32))
        alpha = (strands > 0.5) & (ys > 0.03) & (ys < 0.98)
        shade = (0.55 + 0.45 * np.sin(xs * 90.0)).astype(np.float32)
        rgba[..., 0] = np.clip(95 * shade, 0, 255).astype(np.uint8)
        rgba[..., 1] = np.clip(62 * shade, 0, 255).astype(np.uint8)
        rgba[..., 2] = np.clip(38 * shade, 0, 255).astype(np.uint8)
        rgba[..., 3] = np.where(alpha, 255, 0)
    else:
        rgba[..., :3] = 180

    return _encode_png_rgba(rgba)


def write_grid_glb(
    out_path: str,
    nx: int,
    ny: int,
    *,
    width: float = 2.0,
    height: float = 2.0,
    depth: float = 0.08,
    wavy: bool = True,
    layers: int = 1,
    layer_spacing: float = 0.06,
    base_color: tuple[float, float, float, float] = (0.72, 0.72, 0.74, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.55,
    alpha_mode: str | None = None,
    alpha_cutoff: float = 0.5,
    double_sided: bool = True,
    base_png: bytes | None = None,
    normal_png: bytes | None = None,
    seed: int = 0,
) -> tuple[str, int]:
    """Write a triangulated grid (or stacked layers) .glb facing -Y in RENDOM (+Z in glTF).

    Returns (sha256, triangle_count).
    """
    gx = np.linspace(-0.5 * width, 0.5 * width, nx + 1, dtype=np.float32)
    gy = np.linspace(-0.5 * height, 0.5 * height, ny + 1, dtype=np.float32)
    xx, yy = np.meshgrid(gx, gy)  # shape (ny+1, nx+1)
    uu = np.linspace(0.0, 1.0, nx + 1, dtype=np.float32)
    vv = np.linspace(0.0, 1.0, ny + 1, dtype=np.float32)
    ugrid, vgrid = np.meshgrid(uu, vv)

    v_per_layer = (nx + 1) * (ny + 1)
    t_per_layer = nx * ny * 2
    all_pos = []
    all_nrm = []
    all_uv = []
    all_idx = []

    # Base index pattern for one layer
    iy = np.arange(ny, dtype=np.uint32)[:, None]
    ix = np.arange(nx, dtype=np.uint32)[None, :]
    stride = nx + 1
    i00 = iy * stride + ix
    i10 = i00 + 1
    i01 = i00 + stride
    i11 = i01 + 1
    tri1 = np.stack([i00, i10, i11], axis=-1).reshape(-1, 3)
    tri2 = np.stack([i00, i11, i01], axis=-1).reshape(-1, 3)
    base_tris = np.concatenate([tri1, tri2], axis=0).reshape(-1)

    for layer in range(layers):
        z_off = (layer - 0.5 * (layers - 1)) * layer_spacing
        if wavy and depth > 0.0:
            freq = 3.0 + (seed % 5) * 0.4
            phase = layer * 0.7 + seed * 1.13
            zz = z_off + depth * 0.5 * (
                np.sin(xx * freq + phase) * np.cos(yy * freq - phase * 0.5)
            ).astype(np.float32)
            dzdx = (depth * 0.5 * freq * np.cos(xx * freq + phase) * np.cos(yy * freq - phase * 0.5)).astype(np.float32)
            dzdy = (-depth * 0.5 * freq * np.sin(xx * freq + phase) * np.sin(yy * freq - phase * 0.5)).astype(np.float32)
            inv_len = 1.0 / np.sqrt(dzdx * dzdx + dzdy * dzdy + 1.0)
            nrm = np.stack([-dzdx * inv_len, -dzdy * inv_len, inv_len], axis=-1).reshape(-1, 3)
        else:
            zz = np.full_like(xx, z_off, dtype=np.float32)
            nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (v_per_layer, 1))

        # glTF Y-up (+Z front): maps to RENDOM (x, -z, y) -> grid stands upright facing -Y!
        pos = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
        uv = np.stack([ugrid, 1.0 - vgrid], axis=-1).reshape(-1, 2)
        all_pos.append(pos)
        all_nrm.append(nrm)
        all_uv.append(uv)
        all_idx.append(base_tris + np.uint32(layer * v_per_layer))

    pos_arr = np.ascontiguousarray(np.concatenate(all_pos, axis=0), dtype="<f4")
    nrm_arr = np.ascontiguousarray(np.concatenate(all_nrm, axis=0), dtype="<f4")
    uv_arr = np.ascontiguousarray(np.concatenate(all_uv, axis=0), dtype="<f4")
    idx_arr = np.ascontiguousarray(np.concatenate(all_idx, axis=0), dtype="<u4")

    pmin = pos_arr.min(axis=0).tolist()
    pmax = pos_arr.max(axis=0).tolist()

    chunks: list[bytes] = []
    views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def add_accessor(arr: np.ndarray, comp_type: int, acc_type: str, target: int | None, minmax: bool = False) -> int:
        off, length = _append_chunk(chunks, arr.tobytes())
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": length}
        if target is not None:
            bv["target"] = target
        bv_idx = len(views)
        views.append(bv)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if minmax:
            acc["min"] = [float(x) for x in pmin]
            acc["max"] = [float(x) for x in pmax]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    pos_acc = add_accessor(pos_arr, 5126, "VEC3", 34962, minmax=True)
    nrm_acc = add_accessor(nrm_arr, 5126, "VEC3", 34962)
    uv_acc = add_accessor(uv_arr, 5126, "VEC2", 34962)
    idx_acc = add_accessor(idx_arr, 5125, "SCALAR", 34963)

    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []
    samplers: list[dict[str, Any]] = []

    def add_png(png_data: bytes) -> int:
        off, length = _append_chunk(chunks, png_data)
        bv_idx = len(views)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": length})
        img_idx = len(images)
        images.append({"bufferView": bv_idx, "mimeType": "image/png"})
        if not samplers:
            samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
        tex_idx = len(textures)
        textures.append({"sampler": 0, "source": img_idx})
        return tex_idx

    pbr: dict[str, Any] = {
        "baseColorFactor": list(base_color),
        "metallicFactor": float(metallic),
        "roughnessFactor": float(roughness),
    }
    if base_png is not None:
        pbr["baseColorTexture"] = {"index": add_png(base_png)}

    mat: dict[str, Any] = {
        "name": "mat",
        "pbrMetallicRoughness": pbr,
        "doubleSided": double_sided,
    }
    if normal_png is not None:
        mat["normalTexture"] = {"index": add_png(normal_png), "scale": 1.0}
    if alpha_mode is not None:
        mat["alphaMode"] = alpha_mode
        if alpha_mode == "MASK":
            mat["alphaCutoff"] = float(alpha_cutoff)

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "rendom-limits"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "grid"}],
        "meshes": [{
            "name": "grid",
            "primitives": [{
                "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc},
                "indices": idx_acc,
                "material": 0,
            }],
        }],
        "materials": [mat],
        "accessors": accessors,
        "bufferViews": views,
    }
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
        gltf["samplers"] = samplers

    digest = _pack_glb(gltf, chunks, out_path)
    return digest, t_per_layer * layers


def write_sphere_glb(
    out_path: str,
    segs: int,
    rings: int,
    *,
    radius: float = 0.5,
    base_color: tuple[float, float, float, float] = (0.75, 0.75, 0.78, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.45,
    base_png: bytes | None = None,
    normal_png: bytes | None = None,
    seed: int = 0,
    bump_amp: float = 0.0,
) -> tuple[str, int]:
    """Write a smooth UV-sphere .glb with exact 2 * segs * rings triangles. Returns (sha256, tri_count)."""
    theta = np.linspace(0.0, 2.0 * math.pi, segs + 1, dtype=np.float32)
    phi = np.linspace(0.02, math.pi - 0.02, rings + 1, dtype=np.float32)
    tt, pp = np.meshgrid(theta, phi)  # (rings+1, segs+1)

    r = np.full_like(tt, radius, dtype=np.float32)
    if bump_amp > 0.0:
        r = r + bump_amp * np.sin(tt * (5 + (seed % 7)) + seed) * np.sin(pp * (4 + (seed % 5)))

    sx = r * np.sin(pp) * np.cos(tt)
    sy = r * np.cos(pp)
    sz = r * np.sin(pp) * np.sin(tt)
    pos = np.stack([sx, sy, sz], axis=-1).reshape(-1, 3)
    inv = 1.0 / np.maximum(np.linalg.norm(pos, axis=-1, keepdims=True), 1e-6)
    nrm = (pos * inv).astype(np.float32)
    uv = np.stack([tt / (2.0 * math.pi), pp / math.pi], axis=-1).reshape(-1, 2)

    iy = np.arange(rings, dtype=np.uint32)[:, None]
    ix = np.arange(segs, dtype=np.uint32)[None, :]
    stride = segs + 1
    i00 = iy * stride + ix
    i10 = i00 + 1
    i01 = i00 + stride
    i11 = i01 + 1
    tri1 = np.stack([i00, i01, i11], axis=-1).reshape(-1, 3)
    tri2 = np.stack([i00, i11, i10], axis=-1).reshape(-1, 3)
    idx = np.concatenate([tri1, tri2], axis=0).reshape(-1)

    pos_arr = np.ascontiguousarray(pos, dtype="<f4")
    nrm_arr = np.ascontiguousarray(nrm, dtype="<f4")
    uv_arr = np.ascontiguousarray(uv, dtype="<f4")
    idx_arr = np.ascontiguousarray(idx, dtype="<u4")

    chunks: list[bytes] = []
    views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    pmin = pos_arr.min(axis=0).tolist()
    pmax = pos_arr.max(axis=0).tolist()

    def add_acc(arr: np.ndarray, ct: int, at: str, tgt: int, mm: bool = False) -> int:
        off, length = _append_chunk(chunks, arr.tobytes())
        bv_idx = len(views)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": length, "target": tgt})
        acc: dict[str, Any] = {"bufferView": bv_idx, "componentType": ct, "count": int(arr.shape[0]), "type": at}
        if mm:
            acc["min"] = [float(x) for x in pmin]
            acc["max"] = [float(x) for x in pmax]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    pos_acc = add_acc(pos_arr, 5126, "VEC3", 34962, mm=True)
    nrm_acc = add_acc(nrm_arr, 5126, "VEC3", 34962)
    uv_acc = add_acc(uv_arr, 5126, "VEC2", 34962)
    idx_acc = add_acc(idx_arr, 5125, "SCALAR", 34963)

    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []
    samplers: list[dict[str, Any]] = []

    def add_png(png_data: bytes) -> int:
        off, length = _append_chunk(chunks, png_data)
        bv_idx = len(views)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": length})
        img_idx = len(images)
        images.append({"bufferView": bv_idx, "mimeType": "image/png"})
        if not samplers:
            samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
        tex_idx = len(textures)
        textures.append({"sampler": 0, "source": img_idx})
        return tex_idx

    pbr: dict[str, Any] = {
        "baseColorFactor": list(base_color),
        "metallicFactor": float(metallic),
        "roughnessFactor": float(roughness),
    }
    if base_png is not None:
        pbr["baseColorTexture"] = {"index": add_png(base_png)}
    mat: dict[str, Any] = {"name": "sphere_mat", "pbrMetallicRoughness": pbr}
    if normal_png is not None:
        mat["normalTexture"] = {"index": add_png(normal_png), "scale": 1.0}

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "rendom-limits"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "sphere"}],
        "meshes": [{
            "name": "sphere",
            "primitives": [{
                "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc},
                "indices": idx_acc,
                "material": 0,
            }],
        }],
        "materials": [mat],
        "accessors": accessors,
        "bufferViews": views,
    }
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
        gltf["samplers"] = samplers

    digest = _pack_glb(gltf, chunks, out_path)
    return digest, int(segs * rings * 2)


def write_skinned_glb(
    out_path: str,
    n_bones: int = 44,
    target_tris: int = 50_000,
    height: float = 1.75,
    base_color: tuple[float, float, float, float] = (0.35, 0.38, 0.45, 1.0),
) -> tuple[str, int]:
    """Write a genuine animated skinned .glb character with n_bones joints and ~target_tris triangles.

    Creates a vertical articulated pillar/figure along glTF +Y (RENDOM +Z) with `n_bones` chained
    joints, smooth two-bone blend weights, inverse bind matrices, and a 2-second looping clip
    rotating joints smoothly so GPU skinning + dynamic BLAS rebuild execute every frame.
    """
    n_bones = max(2, int(n_bones))
    # Choose radial segments and vertical rings to hit target_tris closely
    segs = max(16, int(round(math.sqrt(target_tris / 4.0))))
    rings = max(n_bones, int(round(target_tris / (2.0 * segs))))
    tri_count = 2 * segs * rings

    theta = np.linspace(0.0, 2.0 * math.pi, segs + 1, dtype=np.float32)
    ys = np.linspace(0.0, height, rings + 1, dtype=np.float32)
    tt, yy = np.meshgrid(theta, ys)

    # Humanoid-ish silhouette radius profile (feet -> torso -> shoulders -> head)
    u = yy / height
    rad = (
        0.16
        + 0.08 * np.sin(u * math.pi)
        + 0.05 * np.exp(-((u - 0.72) / 0.09) ** 2)
        - 0.06 * np.exp(-((u - 0.84) / 0.04) ** 2)
        + 0.03 * np.exp(-((u - 0.92) / 0.06) ** 2)
    ).astype(np.float32)
    xx = rad * np.cos(tt)
    zz = rad * 0.75 * np.sin(tt)

    pos = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    nrm = np.stack([np.cos(tt), np.zeros_like(tt), np.sin(tt)], axis=-1).reshape(-1, 3)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    uv = np.stack([tt / (2.0 * math.pi), u], axis=-1).reshape(-1, 2)

    # Smooth bone weights along height
    bf = (u.reshape(-1) * (n_bones - 1)).clip(0.0, n_bones - 1.0001)
    b0 = np.floor(bf).astype(np.uint16)
    b1 = np.minimum(b0 + 1, n_bones - 1).astype(np.uint16)
    w1 = (bf - b0).astype(np.float32)
    w0 = 1.0 - w1
    joints = np.zeros((pos.shape[0], 4), dtype="<u2")
    joints[:, 0] = b0
    joints[:, 1] = b1
    weights = np.zeros((pos.shape[0], 4), dtype="<f4")
    weights[:, 0] = w0
    weights[:, 1] = w1

    iy = np.arange(rings, dtype=np.uint32)[:, None]
    ix = np.arange(segs, dtype=np.uint32)[None, :]
    stride = segs + 1
    i00 = iy * stride + ix
    i10 = i00 + 1
    i01 = i00 + stride
    i11 = i01 + 1
    tri1 = np.stack([i00, i10, i11], axis=-1).reshape(-1, 3)
    tri2 = np.stack([i00, i11, i01], axis=-1).reshape(-1, 3)
    idx = np.concatenate([tri1, tri2], axis=0).reshape(-1)

    pos_arr = np.ascontiguousarray(pos, dtype="<f4")
    nrm_arr = np.ascontiguousarray(nrm, dtype="<f4")
    uv_arr = np.ascontiguousarray(uv, dtype="<f4")
    idx_arr = np.ascontiguousarray(idx, dtype="<u4")

    # Joint chain: node 0 is mesh, nodes 1..=n_bones are bones
    bone_step = height / (n_bones - 1)
    ibm = np.zeros((n_bones, 16), dtype="<f4")
    for j in range(n_bones):
        # Column-major 4x4 inverse bind matrix translating by -y_j
        m = np.eye(4, dtype=np.float32)
        m[3, 1] = -j * bone_step  # column-major: index 13 is ty
        ibm[j] = m.reshape(16)

    # Animation keyframes: 5 keyframes over 2.0 seconds (gentle swaying motion)
    times = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype="<f4")
    # Small Z-axis oscillation per joint
    amp = min(0.06, 0.45 / n_bones)
    rots_all = []
    for j in range(n_bones):
        phase = j * 0.35
        quats = []
        for t in times:
            ang = amp * math.sin(2.0 * math.pi * (t / 2.0) + phase)
            quats.append([0.0, 0.0, math.sin(0.5 * ang), math.cos(0.5 * ang)])
        rots_all.append(np.array(quats, dtype="<f4"))

    chunks: list[bytes] = []
    views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    pmin = pos_arr.min(axis=0).tolist()
    pmax = pos_arr.max(axis=0).tolist()

    def add_acc(arr: np.ndarray, ct: int, at: str, tgt: int | None = None, mm: tuple[list[float], list[float]] | None = None) -> int:
        off, length = _append_chunk(chunks, arr.tobytes())
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": length}
        if tgt is not None:
            bv["target"] = tgt
        bv_idx = len(views)
        views.append(bv)
        acc: dict[str, Any] = {"bufferView": bv_idx, "componentType": ct, "count": int(arr.shape[0]), "type": at}
        if mm is not None:
            acc["min"] = mm[0]
            acc["max"] = mm[1]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    pos_acc = add_acc(pos_arr, 5126, "VEC3", 34962, ([float(x) for x in pmin], [float(x) for x in pmax]))
    nrm_acc = add_acc(nrm_arr, 5126, "VEC3", 34962)
    uv_acc = add_acc(uv_arr, 5126, "VEC2", 34962)
    jnt_acc = add_acc(joints, 5123, "VEC4", 34962)
    wgt_acc = add_acc(weights, 5126, "VEC4", 34962)
    idx_acc = add_acc(idx_arr, 5125, "SCALAR", 34963)
    ibm_acc = add_acc(ibm, 5126, "MAT4", None)
    time_acc = add_acc(times, 5126, "SCALAR", None, ([0.0], [2.0]))

    nodes: list[dict[str, Any]] = [{"name": "actor_mesh", "mesh": 0, "skin": 0}]
    joint_node_indices = list(range(1, n_bones + 1))
    for j in range(n_bones):
        node: dict[str, Any] = {
            "name": f"bone_{j:03d}",
            "translation": [0.0, 0.0 if j == 0 else float(bone_step), 0.0],
        }
        if j + 1 < n_bones:
            node["children"] = [j + 2]
        nodes.append(node)

    anim_samplers = []
    anim_channels = []
    for j in range(n_bones):
        r_acc = add_acc(rots_all[j], 5126, "VEC4", None)
        s_idx = len(anim_samplers)
        anim_samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": r_acc})
        anim_channels.append({"sampler": s_idx, "target": {"node": j + 1, "path": "rotation"}})

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "rendom-limits"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": nodes,
        "meshes": [{
            "name": "actor_mesh",
            "primitives": [{
                "attributes": {
                    "POSITION": pos_acc,
                    "NORMAL": nrm_acc,
                    "TEXCOORD_0": uv_acc,
                    "JOINTS_0": jnt_acc,
                    "WEIGHTS_0": wgt_acc,
                },
                "indices": idx_acc,
                "material": 0,
            }],
        }],
        "materials": [{
            "name": "actor_mat",
            "pbrMetallicRoughness": {
                "baseColorFactor": list(base_color),
                "metallicFactor": 0.0,
                "roughnessFactor": 0.65,
            },
        }],
        "skins": [{
            "name": "rig",
            "inverseBindMatrices": ibm_acc,
            "joints": joint_node_indices,
            "skeleton": 1,
        }],
        "animations": [{
            "name": "walk_loop",
            "channels": anim_channels,
            "samplers": anim_samplers,
        }],
        "accessors": accessors,
        "bufferViews": views,
    }

    digest = _pack_glb(gltf, chunks, out_path)
    return digest, tri_count


def write_copies_rtab(out_dir: str, name: str, count: int, spacing: float = 0.85, seed: int = 7) -> dict[str, str]:
    """Write a binary .rtab table of N copy placements laid out in front of the camera."""
    cols_x = max(1, int(math.ceil(math.sqrt(count))))
    rows_y = max(1, int(math.ceil(count / cols_x)))
    idx = np.arange(count, dtype=np.uint32)
    gx = (idx % cols_x).astype(np.float32) - 0.5 * (cols_x - 1)
    gy = (idx // cols_x).astype(np.float32) - 0.5 * (rows_y - 1)
    rng = np.random.default_rng(seed)
    jitter = rng.uniform(-0.12 * spacing, 0.12 * spacing, size=(count, 2)).astype(np.float32)
    places = np.stack([gx * spacing + jitter[:, 0], gy * spacing + jitter[:, 1], np.zeros(count, dtype=np.float32)], axis=-1)
    scales = rng.uniform(0.85, 1.15, size=(count,)).astype(np.float32)
    seeds = (idx * np.uint32(2654435761) + np.uint32(seed)).astype(np.uint32)
    return rendom_table.write_table(
        out_dir,
        name,
        {
            "id": ("u32", idx + np.uint32(1)),
            "seed": ("u32", seeds),
            "rest_place": ("vec3", places),
            "scale": ("f32", scales),
        },
        parameters={"count": count, "spacing": spacing},
        script="tools/limits/assets.py",
    )


def write_points_rtab(out_dir: str, name: str, count: int, box: tuple[float, float, float] = (14.0, 14.0, 8.0), radius: float = 0.025, seed: int = 13) -> dict[str, str]:
    """Write a binary .rtab table of N dust/particle points."""
    rng = np.random.default_rng(seed)
    idx = np.arange(count, dtype=np.uint32)
    places = np.empty((count, 3), dtype=np.float32)
    places[:, 0] = rng.uniform(-0.5 * box[0], 0.5 * box[0], size=count)
    places[:, 1] = rng.uniform(-0.5 * box[1], 0.5 * box[1], size=count)
    places[:, 2] = rng.uniform(-0.5 * box[2], 0.5 * box[2], size=count)
    radii = rng.uniform(0.5 * radius, 1.3 * radius, size=count).astype(np.float32)
    seeds = (idx * np.uint32(2246822519) + np.uint32(seed)).astype(np.uint32)
    return rendom_table.write_table(
        out_dir,
        name,
        {
            "id": ("u32", idx + np.uint32(1)),
            "seed": ("u32", seeds),
            "rest_place": ("vec3", places),
            "rest_radius": ("f32", radii),
        },
        parameters={"count": count, "box": list(box)},
        script="tools/limits/assets.py",
    )


def write_rigid_pieces_rtab(out_dir: str, name: str, count: int, seed: int = 19) -> dict[str, str]:
    """Write a binary .rtab table of N stacked stones ready for rigid-body simulation."""
    cols = max(2, int(round(count ** (1.0 / 3.0))))
    idx = np.arange(count, dtype=np.uint32)
    ix = (idx % cols).astype(np.float32) - 0.5 * (cols - 1)
    iy = ((idx // cols) % cols).astype(np.float32) - 0.5 * (cols - 1)
    iz = (idx // (cols * cols)).astype(np.float32)
    w, d, h = 0.42, 0.42, 0.32
    places = np.stack([ix * (w + 0.02), iy * (d + 0.02), (iz + 0.5) * h], axis=-1).astype(np.float32)
    # Center vertically around 0 for object space
    z_mid = float(places[:, 2].mean())
    places[:, 2] -= z_mid
    sizes = np.tile(np.array([[w, d, h]], dtype=np.float32), (count, 1))
    seeds = (idx * np.uint32(3266489917) + np.uint32(seed)).astype(np.uint32)
    return rendom_table.write_table(
        out_dir,
        name,
        {
            "id": ("u32", idx + np.uint32(1)),
            "seed": ("u32", seeds),
            "rest_place": ("vec3", places),
            "full_size": ("vec3", sizes),
        },
        parameters={"count": count},
        script="tools/limits/assets.py",
    )
