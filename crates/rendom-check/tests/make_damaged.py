"""Independent damaged-sample generator for rendom-check tests.

Uses only Python third-party imaging libraries (NumPy, OpenCV, Pillow) and zero
rendom Rust code so every check is tested honestly against externally produced
clean, damaged, and threshold-boundary frames.

Usage:
    py -3.12 crates/rendom-check/tests/make_damaged.py <output_folder>
"""

import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import cv2
import numpy as np
from PIL import Image

WIDTH = 360
HEIGHT = 640
PREVIEW_WIDTH = WIDTH // 2   # 180
PREVIEW_HEIGHT = HEIGHT // 2  # 320
CLEAN_FRAMES = 24
FPS_NUM = 24
FPS_DEN = 1
TICKS_PER_FRAME = 48_000 * FPS_DEN // FPS_NUM  # 2000


def make_clean_frame(frame_idx: int) -> np.ndarray:
    """Deterministic RGB uint8 frame (H, W, 3) with rich fine detail and smooth brightness."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    t = frame_idx / float(CLEAN_FRAMES)

    # Smooth background gradient with gentle per-frame drift well inside brightness jump limit
    drift = 0.04 * np.sin(2.0 * np.pi * t)
    bg_r = 0.14 + 0.18 * (yy / HEIGHT) + drift
    bg_g = 0.16 + 0.15 * (xx / WIDTH) + drift
    bg_b = 0.20 + 0.14 * (1.0 - yy / HEIGHT) + drift

    # Moving luminous orb
    cx = WIDTH * (0.35 + 0.30 * t)
    cy = HEIGHT * (0.45 + 0.10 * np.sin(2.0 * np.pi * t))
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    glow = np.clip(1.0 - dist / 140.0, 0.0, 1.0) ** 2.0

    # High-frequency fine architectural/stone detail (checker + thin lines + rings)
    fine_grid = (((xx.astype(np.int32) // 2 + yy.astype(np.int32) // 2) % 2) * 2 - 1) * 0.07
    thin_lines = ((xx.astype(np.int32) % 9 == 0) | (yy.astype(np.int32) % 9 == 0)).astype(np.float32) * 0.10
    rings = (np.sin(dist * 0.6) > 0.5).astype(np.float32) * 0.06

    r = np.clip(bg_r + 0.45 * glow + fine_grid + thin_lines + rings, 0.04, 0.90)
    g = np.clip(bg_g + 0.38 * glow + fine_grid + thin_lines, 0.04, 0.90)
    b = np.clip(bg_b + 0.24 * glow - fine_grid * 0.5 + rings, 0.04, 0.90)

    rgb = np.stack([r, g, b], axis=-1)
    return np.round(rgb * 255.0).astype(np.uint8)


def save_rgb_png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG")


def shift_rgb(rgb: np.ndarray, delta: int) -> np.ndarray:
    return np.clip(rgb.astype(np.int16) + delta, 0, 255).astype(np.uint8)


def generate(out_dir: Path) -> dict:
    clean_dir = out_dir / "clean_seq"
    damaged_dir = out_dir / "damaged"
    jump_dir = damaged_dir / "jump_seq"
    boundaries_dir = out_dir / "boundaries"
    jump_below_dir = boundaries_dir / "jump_below_seq"
    jump_above_dir = boundaries_dir / "jump_above_seq"

    for d in (clean_dir, damaged_dir, jump_dir, boundaries_dir, jump_below_dir, jump_above_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Clean 24-frame sequence
    clean_frames = []
    for f in range(CLEAN_FRAMES):
        rgb = make_clean_frame(f)
        clean_frames.append(rgb)
        save_rgb_png(clean_dir / f"f_{f:05d}.png", rgb)

    # 2. Reference and matching exact-area preview (half resolution)
    ref_rgb = clean_frames[0]
    ref_path = out_dir / "reference.png"
    save_rgb_png(ref_path, ref_rgb)

    preview_clean = cv2.resize(
        ref_rgb, (PREVIEW_WIDTH, PREVIEW_HEIGHT), interpolation=cv2.INTER_AREA
    )
    preview_clean_path = out_dir / "preview_clean.png"
    save_rgb_png(preview_clean_path, preview_clean)

    # 3. Damaged samples — one or more per check kind
    missing_path = damaged_dir / "missing.png"
    if missing_path.exists():
        missing_path.unlink()

    empty_path = damaged_dir / "empty.png"
    empty_path.write_bytes(b"")

    ref_bytes = ref_path.read_bytes()
    trunc_png_path = damaged_dir / "unreadable_truncated.png"
    trunc_png_path.write_bytes(ref_bytes[:64])

    garbage_png_path = damaged_dir / "unreadable_garbage.png"
    garbage_png_path.write_bytes(b"NOT_A_PNG_FILE_AT_ALL_1234567890" * 4)

    corrupt_exr_path = damaged_dir / "unreadable_corrupt.exr"
    corrupt_exr_path.write_bytes(b"\x76\x2f\x31\x01\x02\x00\x00\x00corrupted_exr_payload")

    wrong_size_rgb = cv2.resize(ref_rgb, (320, 600), interpolation=cv2.INTER_AREA)
    wrong_size_path = damaged_dir / "wrong_size.png"
    save_rgb_png(wrong_size_path, wrong_size_rgb)

    single_black_path = damaged_dir / "single_color_black.png"
    save_rgb_png(single_black_path, np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))

    single_grey_path = damaged_dir / "single_color_grey.png"
    save_rgb_png(single_grey_path, np.full((HEIGHT, WIDTH, 3), 96, dtype=np.uint8))

    # EXR with NaN and Inf pixels written by OpenCV (independent of rendom-output)
    nan_bgr = (ref_rgb[:, :, ::-1].astype(np.float32) / 255.0).copy()
    nan_bgr[10:14, 20:23, 0] = np.nan  # 12 NaN samples
    nan_bgr[30:32, 40:42, 2] = np.inf  # 4 Inf samples
    nan_exr_path = damaged_dir / "nan_frame.exr"
    ok = cv2.imwrite(str(nan_exr_path), nan_bgr)
    if not ok:
        raise RuntimeError("OpenCV failed to write nan_frame.exr")

    # Lost fine detail: heavily Gaussian-blurred copy of reference
    blurred = cv2.GaussianBlur(ref_rgb, (15, 15), 4.0)
    detail_loss_path = damaged_dir / "blur_detail_loss.png"
    save_rgb_png(detail_loss_path, blurred)

    # Brightness jump sequence: frame 10 (tick = 20_000) has a bright strike flash (+90/255)
    strike_frame = 10
    strike_tick = strike_frame * TICKS_PER_FRAME
    for f, rgb in enumerate(clean_frames):
        frame_rgb = shift_rgb(rgb, 90) if f == strike_frame else rgb
        save_rgb_png(jump_dir / f"f_{f:05d}.png", frame_rgb)

    # Reference diff damaged sample: colour shift + bright cyan stamp
    ref_shifted = shift_rgb(ref_rgb, 25)
    ref_shifted[100:220, 80:200] = [40, 240, 240]
    ref_diff_path = damaged_dir / "ref_shifted.png"
    save_rgb_png(ref_diff_path, ref_shifted)

    # Preview vs final damaged (mean > 2/255, max block < 8/255): global +5/255 shift
    preview_bad_mean = shift_rgb(preview_clean, 5)
    preview_bad_mean_path = damaged_dir / "preview_bad_mean.png"
    save_rgb_png(preview_bad_mean_path, preview_bad_mean)

    # Preview vs final damaged (single block > 8/255, mean < 2/255):
    # preview is 180x320 -> 1/60 width = 3 px per block; stamp block (10, 10) = x[30:33], y[30:33]
    preview_bad_block = preview_clean.copy()
    preview_bad_block[30:33, 30:33] = shift_rgb(preview_bad_block[30:33, 30:33], 30)
    preview_bad_block_path = damaged_dir / "preview_bad_block.png"
    save_rgb_png(preview_bad_block_path, preview_bad_block)

    # Frame stats damaged: burnt out (40% white) and mostly black (96% black, non-uniform)
    burnt = ref_rgb.copy()
    burnt[: int(HEIGHT * 0.40), :] = 255
    burnt_path = damaged_dir / "burnt_out.png"
    save_rgb_png(burnt_path, burnt)

    mostly_black = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    mostly_black[0:40, 0:40] = 180
    mostly_black_path = damaged_dir / "mostly_black.png"
    save_rgb_png(mostly_black_path, mostly_black)

    # 4. Boundary pairs (just below and just above each threshold)
    # 4a. Single-colour min_stddev = 2.0 / 255.0
    # Alternating half pixels at v0 and v1 gives exact stddev = |v1 - v0| / 2.
    # diff=2 -> stddev = 1.0/255 (FAIL); diff=6 -> stddev = 3.0/255 (PASS)
    half_h = HEIGHT // 2
    stddev_below = np.full((HEIGHT, WIDTH, 3), 100, dtype=np.uint8)
    stddev_below[half_h:, :] = 102
    save_rgb_png(boundaries_dir / "stddev_below.png", stddev_below)

    stddev_above = np.full((HEIGHT, WIDTH, 3), 100, dtype=np.uint8)
    stddev_above[half_h:, :] = 106
    save_rgb_png(boundaries_dir / "stddev_above.png", stddev_above)

    # 4b. Fine detail min_detail_ratio = 0.75
    # Linearly blend sharp ref and heavily blurred ref: alpha=0.68 -> ~0.70 (FAIL), alpha=0.84 -> ~0.85 (PASS)
    detail_below = np.round(0.68 * ref_rgb.astype(np.float32) + 0.32 * blurred.astype(np.float32)).astype(np.uint8)
    detail_above = np.round(0.84 * ref_rgb.astype(np.float32) + 0.16 * blurred.astype(np.float32)).astype(np.uint8)
    save_rgb_png(boundaries_dir / "detail_below.png", detail_below)
    save_rgb_png(boundaries_dir / "detail_above.png", detail_above)

    # 4c. Reference diff max_mean_abs_diff = 0.02 (~5.1/255)
    # +4/255 = 0.0157 (PASS) vs +7/255 = 0.0275 (FAIL)
    save_rgb_png(boundaries_dir / "ref_diff_pass.png", shift_rgb(ref_rgb, 4))
    save_rgb_png(boundaries_dir / "ref_diff_fail.png", shift_rgb(ref_rgb, 7))

    # 4d. Preview vs final max_mean_diff = 2/255
    # +1/255 (PASS) vs +3/255 (FAIL)
    save_rgb_png(boundaries_dir / "preview_mean_pass.png", shift_rgb(preview_clean, 1))
    save_rgb_png(boundaries_dir / "preview_mean_fail.png", shift_rgb(preview_clean, 3))

    # 4e. Preview vs final max_block_diff = 8/255
    # Exact grid block (cols=60 -> width 3px; rows=round(60*640/360)=107 -> ~2.99px):
    # Stamp a 3x3 block completely aligned with block (20, 20) -> y=60..63, x=60..63
    # +7/255 (PASS) vs +10/255 (FAIL)
    pb_pass = preview_clean.copy()
    pb_pass[60:63, 60:63] = shift_rgb(pb_pass[60:63, 60:63], 7)
    save_rgb_png(boundaries_dir / "preview_block_pass.png", pb_pass)

    pb_fail = preview_clean.copy()
    pb_fail[60:63, 60:63] = shift_rgb(pb_fail[60:63, 60:63], 10)
    save_rgb_png(boundaries_dir / "preview_block_fail.png", pb_fail)

    # 4f. Brightness jump max_step_delta = 0.08 (~20.4/255)
    # Two-frame sequence: base frame -> +15/255 (~0.059, PASS) vs +26/255 (~0.102, FAIL)
    base_frame = clean_frames[0]
    save_rgb_png(jump_below_dir / "f_00000.png", base_frame)
    save_rgb_png(jump_below_dir / "f_00001.png", shift_rgb(base_frame, 15))
    save_rgb_png(jump_above_dir / "f_00000.png", base_frame)
    save_rgb_png(jump_above_dir / "f_00001.png", shift_rgb(base_frame, 26))

    # 4g. Frame stats limits: burnt_out_share limit 0.10 (8% PASS vs 12% FAIL)
    burnt_pass = ref_rgb.copy()
    burnt_pass[: int(HEIGHT * 0.08), :] = 255
    save_rgb_png(boundaries_dir / "burnt_pass.png", burnt_pass)

    burnt_fail = ref_rgb.copy()
    burnt_fail[: int(HEIGHT * 0.12), :] = 255
    save_rgb_png(boundaries_dir / "burnt_fail.png", burnt_fail)

    # 4h. Frame stats limits: black_share limit 0.50 (45% PASS vs 55% FAIL)
    black_pass = ref_rgb.copy()
    black_pass[: int(HEIGHT * 0.45), :] = 0
    save_rgb_png(boundaries_dir / "black_pass.png", black_pass)

    black_fail = ref_rgb.copy()
    black_fail[: int(HEIGHT * 0.55), :] = 0
    save_rgb_png(boundaries_dir / "black_fail.png", black_fail)

    manifest = {
        "width": WIDTH,
        "height": HEIGHT,
        "preview_width": PREVIEW_WIDTH,
        "preview_height": PREVIEW_HEIGHT,
        "clean_frames": CLEAN_FRAMES,
        "fps": [FPS_NUM, FPS_DEN],
        "ticks_per_frame": TICKS_PER_FRAME,
        "strike_frame": strike_frame,
        "strike_tick": strike_tick,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <output_folder>", file=sys.stderr)
        sys.exit(2)
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = generate(out_dir)
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
