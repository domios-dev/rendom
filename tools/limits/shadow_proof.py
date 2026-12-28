"""Before/after visual proofs, world-size cleanliness ladder, and ABBA quiet-card timings
for the scale-aware shadow offset and smooth-normal shadow-terminator fixes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import assets, runner

WORK_DIR = Path("B:/rendom-lane-results/limits/shadow_work")
CARD_PY = "C:/Developer/art-engine-refs/card.py"


def _font(size: int = 18) -> ImageFont.ImageFont:
    for path in (
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _run_frame(
    exe: str,
    scene: str,
    out_png: str,
    quality: str = "fast",
    at: str = "0f",
    view: str = "film",
    use_card: bool = True,
    env_extra: dict[str, str] | None = None,
) -> dict[str, Any]:
    cmd = [
        exe,
        "frame",
        "--scene",
        scene,
        "--at",
        at,
        "--quality",
        quality,
        "--view",
        view,
        "--out",
        out_png,
    ]
    if use_card:
        cmd = ["py", CARD_PY, "use", "--"] + cmd
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"frame failed ({p.returncode}): {p.stderr[-400:]}\n{p.stdout[-400:]}")
    return runner.parse_json_tail(p.stdout)


def _diff_metrics(before_path: str, after_path: str) -> dict[str, Any]:
    a = np.asarray(Image.open(before_path).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(after_path).convert("RGB"), dtype=np.int16)
    d = np.abs(a - b)
    px_max = d.max(axis=2)
    return {
        "max_diff": int(d.max()),
        "mae": round(float(d.mean()), 4),
        "changed_px": int((px_max > 0).sum()),
        "changed_gt4_px": int((px_max > 4).sum()),
        "total_px": int(px_max.size),
    }


def make_side_by_side(
    rows: list[tuple[str, str, str, tuple[float, float, float, float] | None]],
    out_path: str,
    tile_w: int = 720,
) -> None:
    """Build a vertical stack of (label, before_png, after_png, optional_crop_frac_box) pairs."""
    f_hdr = _font(20)
    f_sub = _font(15)
    rendered_rows: list[Image.Image] = []
    for label, p_before, p_after, crop in rows:
        im_a = Image.open(p_before).convert("RGB")
        im_b = Image.open(p_after).convert("RGB")
        if crop is not None:
            w, h = im_a.size
            box = (int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h))
            im_a = im_a.crop(box)
            im_b = im_b.crop(box)
        m = _diff_metrics(p_before, p_after)
        scale = tile_w / float(im_a.width)
        th = max(64, int(round(im_a.height * scale)))
        im_a = im_a.resize((tile_w, th), Image.Resampling.LANCZOS)
        im_b = im_b.resize((tile_w, th), Image.Resampling.LANCZOS)
        hdr_h = 44
        gap = 8
        row_im = Image.new("RGB", (tile_w * 2 + gap, th + hdr_h), (24, 26, 30))
        row_im.paste(im_a, (0, hdr_h))
        row_im.paste(im_b, (tile_w + gap, hdr_h))
        draw = ImageDraw.Draw(row_im)
        draw.text((10, 6), f"{label} — BEFORE", fill=(235, 220, 175), font=f_hdr)
        draw.text(
            (tile_w + gap + 10, 6),
            f"{label} — AFTER  (max={m['max_diff']}, mae={m['mae']}, >4px={m['changed_gt4_px']})",
            fill=(170, 235, 185),
            font=f_sub,
        )
        rendered_rows.append(row_im)

    total_w = max(r.width for r in rendered_rows)
    total_h = sum(r.height for r in rendered_rows) + 6 * max(0, len(rendered_rows) - 1)
    sheet = Image.new("RGB", (total_w, total_h), (16, 18, 22))
    y = 0
    for r in rendered_rows:
        sheet.paste(r, (0, y))
        y += r.height + 6
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sheet.save(out_path)


def generate_world_size_scene(base_dir: Path, span_m: float, nx: int = 128) -> Path:
    """Generate a smooth wavy terrain scene at `span_m` metres across with grazing low sun."""
    sdir = base_dir / f"world_{int(span_m)}m"
    mdir = sdir / "meshes"
    mdir.mkdir(parents=True, exist_ok=True)
    glb_path = mdir / "terrain.glb"

    ny = nx
    u = np.linspace(-0.5, 0.5, nx + 1, dtype=np.float32)
    v = np.linspace(-0.5, 0.5, ny + 1, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    x = uu * span_m
    z = vv * span_m
    wl1 = span_m / 6.25
    wl2 = span_m / 4.35
    kx = float(2.0 * math.pi / wl1)
    kz = float(2.0 * math.pi / wl2)
    a1 = 0.009 * span_m
    a2 = 0.0038 * span_m
    y = a1 * np.sin(kx * x) * np.cos(0.6 * kz * z) + a2 * np.sin(1.7 * kx * x + kz * z)
    dhdx = a1 * kx * np.cos(kx * x) * np.cos(0.6 * kz * z) + a2 * 1.7 * kx * np.cos(1.7 * kx * x + kz * z)
    dhdz = -a1 * 0.6 * kz * np.sin(kx * x) * np.sin(0.6 * kz * z) + a2 * kz * np.cos(1.7 * kx * x + kz * z)
    inv = 1.0 / np.sqrt(dhdx * dhdx + 1.0 + dhdz * dhdz)
    pos = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    nrm = np.stack([-dhdx * inv, inv, -dhdz * inv], axis=-1).reshape(-1, 3).astype(np.float32)
    uv = np.stack([uu + 0.5, vv + 0.5], axis=-1).reshape(-1, 2).astype(np.float32)

    stride = nx + 1
    jj, ii = np.meshgrid(np.arange(ny, dtype=np.uint32), np.arange(nx, dtype=np.uint32), indexing="ij")
    a = jj * stride + ii
    b = a + 1
    c = a + stride
    d = c + 1
    idx = np.stack([a, d, b, a, c, d], axis=-1).reshape(-1).astype(np.uint32)
    chunks: list[bytes] = []
    p_off, p_len = assets._append_chunk(chunks, pos.tobytes())
    n_off, n_len = assets._append_chunk(chunks, nrm.tobytes())
    u_off, u_len = assets._append_chunk(chunks, uv.tobytes())
    i_off, i_len = assets._append_chunk(chunks, idx.tobytes())
    gltf = {
        "asset": {"version": "2.0"},
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3}]}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": p_off, "byteLength": p_len},
            {"buffer": 0, "byteOffset": n_off, "byteLength": n_len},
            {"buffer": 0, "byteOffset": u_off, "byteLength": u_len},
            {"buffer": 0, "byteOffset": i_off, "byteLength": i_len},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
             "min": [float(v) for v in pos.min(axis=0)], "max": [float(v) for v in pos.max(axis=0)]},
            {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(uv), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": len(idx), "type": "SCALAR"},
        ],
    }
    digest = assets._pack_glb(gltf, chunks, str(glb_path))

    min_y = float(y.min())
    max_y = float(y.max())
    h_span = max(max_y - min_y, 0.5)

    scene = {
        "schema": "rendom.scene/1",
        "name": f"world_{int(span_m)}m",
        "frame": [1920, 1080],
        "seed": 11,
        "looks": {
            "clay": {"kind": "material.plain", "values": {"colour": [0.35, 0.35, 0.36], "roughness": 0.85}},
            "sun": {
                "kind": "light.key",
                "values": {"direction": [-0.94, -0.18, 0.14], "colour": [1.0, 0.94, 0.85], "strength": 3.2, "size": 1.5},
            },
            "sky": {
                "kind": "light.sky",
                "values": {"low": [0.16, 0.19, 0.24], "high": [0.05, 0.08, 0.14], "fill": [0.07, 0.09, 0.12]},
            },
            "finish": {"kind": "picture.finish", "values": {"bounces": 1, "bloom": 0.0, "grain": 0.0}},
        },
        "objects": [
            {
                "name": "terrain",
                "class": "free",
                "size_reason": f"{int(span_m)} m wavy landscape scale test",
                "size": [float(span_m), float(span_m), float(h_span)],
                "at": [0.0, 0.30 * float(span_m), 0.5 * (min_y + max_y)],
                "look": "clay",
                "build": {"kind": "mesh", "file": "meshes/terrain.glb", "digest": digest},
            }
        ],
        "shots": [
            {
                "name": "wide",
                "from": 0,
                "to": 1,
                "shutter": 0,
                "camera": [
                    {
                        "at": 0,
                        "pos": [-0.045 * span_m, -0.175 * span_m, 0.017 * span_m],
                        "target": [0.01 * span_m, 0.225 * span_m, 0.003 * span_m],
                        "vfov": 34.0,
                        "focus": max(5.0, 0.15 * span_m),
                    }
                ],
            }
        ],
    }
    scene_path = sdir / "scene.json"
    scene_path.write_text(json.dumps(scene, indent=2), encoding="utf-8")
    (sdir / "time.json").write_text('{"rate":[24,1],"end":48000,"strikes":{}}', encoding="utf-8")
    return scene_path


def measure_hatch_rate(img_path: str) -> dict[str, Any]:
    """Count dark 5x5 local dip pixels (hatching/blotches) on shadowed terrain."""
    arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32).mean(axis=2)
    h, w = arr.shape
    roi = arr[h // 3 : h - 4, 4 : w - 4]
    pad = np.pad(roi, 2, mode="edge")
    loc = sum(pad[dy : dy + roi.shape[0], dx : dx + roi.shape[1]] for dy in range(5) for dx in range(5)) / 25.0
    shaded = (roi > 15.0) & (roi < 95.0) & (loc < 100.0)
    dips = shaded & ((loc - roi) > 6.0)
    n_sh = int(shaded.sum())
    n_dip = int(dips.sum())
    return {
        "shaded_px": n_sh,
        "dip_px": n_dip,
        "dip_pct": round(100.0 * n_dip / max(n_sh, 1), 4),
    }


def run_world_size_ladder(old_exe: str, new_exe: str, out_dir: Path) -> list[dict[str, Any]]:
    spans = [100.0, 1000.0, 4000.0, 20000.0, 40000.0]
    rows: list[dict[str, Any]] = []
    for span in spans:
        sc_path = generate_world_size_scene(out_dir / "world_scenes", span)
        for tag, exe in (("before", old_exe), ("after", new_exe)):
            for qual in ("fast", "final"):
                png = str(out_dir / "world_renders" / f"world_{int(span)}m_{tag}_{qual}.png")
                os.makedirs(os.path.dirname(png), exist_ok=True)
                res = _run_frame(exe, str(sc_path), png, quality=qual, view="light")
                hr = measure_hatch_rate(png)
                row = {
                    "span_m": int(span),
                    "build": tag,
                    "quality": qual,
                    "gpu_ms": round(float(res.get("data", {}).get("gpu_ms", 0.0)), 3),
                    **hr,
                    "png": png,
                }
                rows.append(row)
                print(
                    f"[world {int(span):5d}m] {tag:6s} {qual:5s}: gpu={row['gpu_ms']:6.2f} ms, "
                    f"dips={row['dip_px']:5d}/{row['shaded_px']} ({row['dip_pct']:.3f}%)"
                )
    (out_dir / "world_size_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def run_abba_timings(
    old_exe: str,
    new_exe: str,
    scenes: list[tuple[str, str, str]],
    turns: int = 6,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Measure old vs new in alternating ABBA order via `rendom speed` alone on the card."""
    # Pattern: A, B, B, A repeated
    results: dict[str, Any] = {}
    for label, sc_path, shot_args in scenes:
        old_gpu: list[float] = []
        new_gpu: list[float] = []
        old_wall: list[float] = []
        new_wall: list[float] = []
        order = [("old" if (i % 4 in (0, 3)) else "new") for i in range(turns * 2)]
        for idx, which in enumerate(order):
            exe = old_exe if which == "old" else new_exe
            cmd = [exe, "speed", "--scene", sc_path, "--quality", "fast"] + shot_args.split()
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError(f"speed failed on {label} ({which}): {p.stderr[-300:]}\n{p.stdout[-300:]}")
            env = runner.parse_json_tail(p.stdout)
            data = env.get("data", {})
            gpu = float(data.get("steady_gpu_ms_per_frame") or data.get("gpu_ms_per_frame") or 0.0)
            wall = float(data.get("steady_loop_ms_per_frame") or data.get("loop_ms_per_frame") or 0.0)
            if which == "old":
                old_gpu.append(gpu)
                old_wall.append(wall)
            else:
                new_gpu.append(gpu)
                new_wall.append(wall)
            print(f"  [{label}] turn {idx+1:2d}/{len(order)} {which:3s}: gpu={gpu:.3f} ms, wall={wall:.3f} ms")
        results[label] = {
            "turns_each": len(old_gpu),
            "old_gpu_med": round(statistics.median(old_gpu), 3),
            "new_gpu_med": round(statistics.median(new_gpu), 3),
            "delta_gpu_ms": round(statistics.median(new_gpu) - statistics.median(old_gpu), 3),
            "old_wall_med": round(statistics.median(old_wall), 3),
            "new_wall_med": round(statistics.median(new_wall), 3),
            "old_gpu_samples": [round(x, 3) for x in old_gpu],
            "new_gpu_samples": [round(x, 3) for x in new_gpu],
        }
    if out_json is not None:
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-exe", required=True)
    ap.add_argument("--new-exe", required=True)
    ap.add_argument("--mode", choices=["visuals", "world", "abba"], required=True)
    ap.add_argument("--turns", type=int, default=6)
    args = ap.parse_args()

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "visuals":
        after = WORK_DIR / "after"
        before = WORK_DIR / "before"
        after.mkdir(parents=True, exist_ok=True)
        jobs = [
            ("dunes_lod", str(WORK_DIR / "dunes" / "clay.scene.json"), "fast", "0f", "light", None),
            ("dunes_nolod", str(WORK_DIR / "dunes" / "clay.scene.json"), "fast", "0f", "light", {"RENDOM_FAST_LOD": "0"}),
            ("rock1_final", "B:/rendom-lane-results/model/way/edge/05_rock/sheet_work/near_1.scene.json", "final", "0f", "film", None),
            ("rock1_fast", "B:/rendom-lane-results/model/way/edge/05_rock/sheet_work/near_1.scene.json", "fast", "0f", "film", None),
            ("rock2_final", "B:/rendom-lane-results/model/way/edge/05_rock/sheet_work/near_2.scene.json", "final", "0f", "film", None),
            ("rock2_fast", "B:/rendom-lane-results/model/way/edge/05_rock/sheet_work/near_2.scene.json", "fast", "0f", "film", None),
            ("head1_final", "B:/rendom-lane-results/model/way/edge/08_head/sheet_work/near_1.scene.json", "final", "0f", "film", None),
            ("head1_fast", "B:/rendom-lane-results/model/way/edge/08_head/sheet_work/near_1.scene.json", "fast", "0f", "film", None),
            ("one4_fast", "B:/rendom-lane-results/fast-bounce/scenes/scene4k/one4.baked.noplate.scene.json", "fast", "366f", "film", None),
        ]
        metrics = {}
        for name, sc, qual, at, view, env_x in jobs:
            out_png = str(after / f"{name}.png")
            _run_frame(args.new_exe, sc, out_png, quality=qual, at=at, view=view, env_extra=env_x)
            b_png = str(before / f"{name}.png")
            if os.path.exists(b_png):
                metrics[name] = _diff_metrics(b_png, out_png)
                print(f"[diff] {name:12s}: {metrics[name]}")
        (WORK_DIR / "visual_diffs.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        make_side_by_side(
            [
                ("Dunes 8 km (LOD ON, fast light)", str(before / "dunes_lod.png"), str(after / "dunes_lod.png"), (0.04, 0.30, 0.96, 0.96)),
                ("Dunes 8 km (LOD OFF, fast light)", str(before / "dunes_nolod.png"), str(after / "dunes_nolod.png"), (0.04, 0.30, 0.96, 0.96)),
            ],
            str(WORK_DIR / "compare_dunes.png"),
            tile_w=860,
        )
        make_side_by_side(
            [
                ("Rock #1 (final)", str(before / "rock1_final.png"), str(after / "rock1_final.png"), (0.12, 0.12, 0.92, 0.92)),
                ("Rock #1 (fast)", str(before / "rock1_fast.png"), str(after / "rock1_fast.png"), (0.12, 0.12, 0.92, 0.92)),
                ("Rock #2 (final)", str(before / "rock2_final.png"), str(after / "rock2_final.png"), (0.10, 0.10, 0.94, 0.94)),
                ("Rock #2 (fast)", str(before / "rock2_fast.png"), str(after / "rock2_fast.png"), (0.10, 0.10, 0.94, 0.94)),
            ],
            str(WORK_DIR / "compare_rocks.png"),
            tile_w=640,
        )
        make_side_by_side(
            [
                ("Head #1 (final)", str(before / "head1_final.png"), str(after / "head1_final.png"), (0.24, 0.10, 0.78, 0.86)),
                ("Head #1 (fast)", str(before / "head1_fast.png"), str(after / "head1_fast.png"), (0.24, 0.10, 0.78, 0.86)),
                ("one4 f366 (4K fast)", str(before / "one4_fast.png"), str(after / "one4_fast.png"), None),
            ],
            str(WORK_DIR / "compare_head_one4.png"),
            tile_w=720,
        )
        print("Wrote compare_dunes.png, compare_rocks.png, compare_head_one4.png")

    elif args.mode == "world":
        run_world_size_ladder(args.old_exe, args.new_exe, WORK_DIR)

    elif args.mode == "abba":
        # Must be invoked under card.py alone!
        scenes = [
            ("one4_4k_fast", "B:/rendom-lane-results/fast-bounce/scenes/scene4k/one4.baked.noplate.scene.json", "--from 360f --frames 8"),
            ("copies_100k_fast", "B:/rendom-lane-results/limits/scenes/copies/100000/scene.json", "--from 0f --frames 12"),
        ]
        res = run_abba_timings(args.old_exe, args.new_exe, scenes, turns=args.turns, out_json=WORK_DIR / "abba_timings.json")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
