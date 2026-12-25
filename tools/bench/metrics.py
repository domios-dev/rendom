"""Pure image loading, error metrics, worst-patch detection, and 200% crop rendering.

Never writes bytecode into read-only directories. Uses OpenCV (16-bit PNG + float EXR)
and Pillow for sharp nearest-neighbor 200% inspection crops.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import cv2
import numpy as np
from PIL import Image, ImageDraw


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_srgb_image(path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    """Load an 8-bit or 16-bit sRGB PNG in RGB channel order.

    Returns:
        arr_f64: float64 array of shape (H, W, 3) normalized to [0.0, 1.0].
        raw_rgb: contiguous uint8 or uint16 array of shape (H, W, 3) in RGB order.
        pixel_sha256: SHA-256 of raw_rgb.tobytes() (endian-normalized little-endian).
    """
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise ValueError(f"Failed to read PNG image: {path}")
    if bgr.ndim == 2:
        rgb = np.stack([bgr, bgr, bgr], axis=-1)
    elif bgr.shape[2] == 3:
        rgb = np.ascontiguousarray(bgr[..., ::-1])
    elif bgr.shape[2] == 4:
        rgb = np.ascontiguousarray(bgr[..., [2, 1, 0]])
    else:
        raise ValueError(f"Unsupported PNG channel count {bgr.shape} in {path}")

    if rgb.dtype == np.uint16:
        arr_f64 = rgb.astype(np.float64) / 65535.0
        le_bytes = rgb.astype("<u2", copy=False).tobytes()
    elif rgb.dtype == np.uint8:
        arr_f64 = rgb.astype(np.float64) / 255.0
        le_bytes = rgb.tobytes()
    else:
        raise ValueError(f"Unsupported PNG dtype {rgb.dtype} in {path}")

    return arr_f64, rgb, hashlib.sha256(le_bytes).hexdigest()


def load_linear_exr(path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    """Load linear-light EXR color layer (Part 0) in RGB float64/float32 order.

    Returns:
        arr_f64: float64 array of shape (H, W, 3) in linear light.
        raw_rgb: contiguous float32 array of shape (H, W, 3) in RGB order.
        pixel_sha256: SHA-256 of raw_rgb little-endian bytes.
    """
    bgr = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if bgr is None:
        raise ValueError(f"Failed to read EXR image: {path}")
    if bgr.ndim == 2:
        rgb = np.stack([bgr, bgr, bgr], axis=-1).astype(np.float32)
    elif bgr.shape[2] >= 3:
        rgb = np.ascontiguousarray(bgr[..., [2, 1, 0]], dtype=np.float32)
    else:
        raise ValueError(f"Unsupported EXR shape {bgr.shape} in {path}")

    if not np.all(np.isfinite(rgb)):
        bad = int(np.size(rgb) - np.sum(np.isfinite(rgb)))
        raise ValueError(f"EXR contains {bad} non-finite (NaN/Inf) channel values: {path}")

    le_bytes = rgb.astype("<f4", copy=False).tobytes()
    return rgb.astype(np.float64), rgb, hashlib.sha256(le_bytes).hexdigest()


def find_worst_patch(diff: np.ndarray, patch_size: int = 200) -> dict[str, Any]:
    """Find the (patch_size x patch_size) window with maximum RMS error.

    Uses an O(H*W) 2D integral image over per-pixel mean squared RGB error.
    """
    h, w, _ = diff.shape
    ps = min(patch_size, h, w)
    mse_map = np.mean(diff * diff, axis=2)  # (H, W)

    # 2D prefix sum with 1-pixel zero padding on top and left.
    integral = np.zeros((h + 1, w + 1), dtype=np.float64)
    np.cumsum(np.cumsum(mse_map, axis=0), axis=1, out=integral[1:, 1:])

    box_sum = (
        integral[ps : h + 1, ps : w + 1]
        - integral[0 : h - ps + 1, ps : w + 1]
        - integral[ps : h + 1, 0 : w - ps + 1]
        + integral[0 : h - ps + 1, 0 : w - ps + 1]
    )
    box_mse = box_sum / float(ps * ps)
    flat_idx = int(np.argmax(box_mse))
    y0, x0 = divmod(flat_idx, box_mse.shape[1])
    patch_rms = float(np.sqrt(max(0.0, float(box_mse[y0, x0]))))

    patch_diff = diff[y0 : y0 + ps, x0 : x0 + ps, :]
    patch_max = float(np.max(np.abs(patch_diff)))
    cx_pct = (x0 + ps * 0.5) * 100.0 / float(w)
    cy_pct = (y0 + ps * 0.5) * 100.0 / float(h)

    return {
        "x0": int(x0),
        "y0": int(y0),
        "size": int(ps),
        "center_x_pct": round(cx_pct, 1),
        "center_y_pct": round(cy_pct, 1),
        "patch_rms": patch_rms,
        "patch_max_abs": patch_max,
    }


def compare_arrays(
    cand: np.ndarray,
    ref: np.ndarray,
    patch_size: int = 200,
) -> dict[str, Any]:
    """Compute exact RMS, MAE, max, p99, and worst-patch metrics between two (H,W,3) arrays."""
    if cand.shape != ref.shape:
        raise ValueError(f"Image shape mismatch: candidate {cand.shape} vs reference {ref.shape}")
    if not np.all(np.isfinite(cand)):
        raise ValueError("Candidate image contains NaN or Inf pixels")
    if not np.all(np.isfinite(ref)):
        raise ValueError("Reference image contains NaN or Inf pixels")

    diff = cand - ref
    abs_diff = np.abs(diff)
    rms = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(abs_diff))
    max_abs = float(np.max(abs_diff))
    p99_abs = float(np.percentile(abs_diff, 99.0))
    mean_cand = float(np.mean(cand))
    mean_ref = float(np.mean(ref))
    worst = find_worst_patch(diff, patch_size=patch_size)

    return {
        "rms": rms,
        "mae": mae,
        "max_abs": max_abs,
        "p99_abs": p99_abs,
        "mean_cand": mean_cand,
        "mean_ref": mean_ref,
        "mean_bias": mean_cand - mean_ref,
        "worst_patch": worst,
    }


def compare_raw_bit_identical(raw_a: np.ndarray, raw_b: np.ndarray) -> dict[str, Any]:
    """Check whether two decoded pixel arrays are identical to the bit."""
    if raw_a.shape != raw_b.shape or raw_a.dtype != raw_b.dtype:
        return {
            "identical": False,
            "reason": f"shape/dtype mismatch: {raw_a.shape}/{raw_a.dtype} vs {raw_b.shape}/{raw_b.dtype}",
            "differing_pixels": -1,
            "max_channel_delta": None,
        }
    eq = raw_a == raw_b
    if bool(np.all(eq)):
        return {
            "identical": True,
            "differing_pixels": 0,
            "max_channel_delta": 0.0,
        }
    pixel_diff = np.any(~eq, axis=-1)
    diff_pixels = int(np.sum(pixel_diff))
    max_delta = float(np.max(np.abs(raw_a.astype(np.float64) - raw_b.astype(np.float64))))
    return {
        "identical": False,
        "differing_pixels": diff_pixels,
        "max_channel_delta": max_delta,
    }


def compare_temporal_neighbors(
    cand_a: np.ndarray,
    cand_b: np.ndarray,
    ref_a: np.ndarray | None = None,
    ref_b: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure frame-to-frame change between neighbouring frames and temporal error vs reference."""
    cand_delta = cand_b - cand_a
    neighbor_rms = float(np.sqrt(np.mean(cand_delta * cand_delta)))
    neighbor_max = float(np.max(np.abs(cand_delta)))
    out: dict[str, Any] = {
        "neighbor_rms": neighbor_rms,
        "neighbor_max_abs": neighbor_max,
    }
    if ref_a is not None and ref_b is not None:
        ref_delta = ref_b - ref_a
        ref_neighbor_rms = float(np.sqrt(np.mean(ref_delta * ref_delta)))
        temporal_diff = cand_delta - ref_delta
        temporal_err_rms = float(np.sqrt(np.mean(temporal_diff * temporal_diff)))
        out["ref_neighbor_rms"] = ref_neighbor_rms
        out["temporal_err_rms"] = temporal_err_rms
    return out


def _to_u8_rgb(arr_f64: np.ndarray) -> np.ndarray:
    return np.clip(np.round(arr_f64 * 255.0), 0.0, 255.0).astype(np.uint8)


def save_worst_crop_sheet(
    ref_srgb: np.ndarray,
    cand_srgb: np.ndarray,
    worst_patch: dict[str, Any],
    out_path: Path,
    title: str = "",
    zoom: int = 2,
    diff_gain: float = 10.0,
    left_label: str = "REF",
    mid_label: str = "CAND",
) -> Path:
    """Save a 200%-zoomed nearest-neighbor side-by-side inspection sheet of the worst patch.

    Layout: [left_label (zoomed) | mid_label (zoomed) | diff_gain x |diff| (zoomed)]
    """
    x0 = int(worst_patch["x0"])
    y0 = int(worst_patch["y0"])
    ps = int(worst_patch["size"])

    ref_crop = ref_srgb[y0 : y0 + ps, x0 : x0 + ps, :]
    cand_crop = cand_srgb[y0 : y0 + ps, x0 : x0 + ps, :]
    diff_vis = np.clip(np.abs(cand_crop - ref_crop) * diff_gain, 0.0, 1.0)

    tile_w = ps * zoom
    tile_h = ps * zoom
    pad = 8
    header_h = 44

    def zoom_tile(arr: np.ndarray) -> Image.Image:
        im = Image.fromarray(_to_u8_rgb(arr), mode="RGB")
        return im.resize((tile_w, tile_h), resample=Image.Resampling.NEAREST)

    t_ref = zoom_tile(ref_crop)
    t_cand = zoom_tile(cand_crop)
    t_diff = zoom_tile(diff_vis)

    canvas_w = tile_w * 3 + pad * 4
    canvas_h = header_h + tile_h + pad * 2
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)

    header = (
        f"{title} | worst {ps}x{ps} @ ({worst_patch['center_x_pct']}%, {worst_patch['center_y_pct']}%) "
        f"[{x0},{y0}] | patch_rms={worst_patch['patch_rms']:.6f} max={worst_patch['patch_max_abs']:.5f} | {zoom * 100}%"
    )
    draw.text((pad, 6), header, fill=(235, 235, 240))
    draw.text((pad, 24), left_label, fill=(170, 220, 255))
    draw.text((pad * 2 + tile_w, 24), mid_label, fill=(255, 220, 170))
    draw.text((pad * 3 + tile_w * 2, 24), f"{diff_gain:g}x |DIFF|", fill=(255, 160, 160))

    y_img = header_h
    canvas.paste(t_ref, (pad, y_img))
    canvas.paste(t_cand, (pad * 2 + tile_w, y_img))
    canvas.paste(t_diff, (pad * 3 + tile_w * 2, y_img))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path
