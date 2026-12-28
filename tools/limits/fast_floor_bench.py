"""4K `fast` floor benchmark & visual parity harness (ABBA quiet-card comparison).

Measures per-pass GPU timings (excluding and including PNG readback) on:
  1. `floor_min_4k`: minimal 4K scene (ground + 1 stone + sun + sky)
  2. `floor_world_4k`: realistic 2-surface-family 4K scene (64k-tri terrain mesh + plain stones + sun + soft area lamp + indirect bounce)

Compares old vs new binaries in alternating ABBA turns via `card.py alone` (when RENDOM_CARD_PY is set)
and computes exact pixel-diff metrics (PSNR, mean abs diff, max channel diff) on the rendered PNGs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from typing import Any

import numpy as np
from PIL import Image

from . import assets, runner, scenes


def _make_terrain_glb(path: str, grid: int = 180, span: float = 400.0) -> str:
    if os.path.exists(path):
        return assets.sha256_file(path)
    xs = np.linspace(-0.5 * span, 0.5 * span, grid, dtype=np.float32)
    zs = np.linspace(-0.5 * span, 0.5 * span, grid, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs)
    gy = (
        6.0 * np.sin(gx * 0.025) * np.cos(gz * 0.022)
        + 2.5 * np.sin(gx * 0.08 + gz * 0.06)
        + 0.00018 * (gx * gx + gz * gz)
    ).astype(np.float32)
    pos = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    # Analytic gradient normals
    dydx = 6.0 * 0.025 * np.cos(gx * 0.025) * np.cos(gz * 0.022) + 2.5 * 0.08 * np.cos(gx * 0.08 + gz * 0.06) + 0.00036 * gx
    dydz = -6.0 * 0.022 * np.sin(gx * 0.025) * np.sin(gz * 0.022) + 2.5 * 0.06 * np.cos(gx * 0.08 + gz * 0.06) + 0.00036 * gz
    nrm = np.stack([-dydx, np.ones_like(dydx), -dydz], axis=-1).reshape(-1, 3)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
    uv = np.stack([(gx / span) + 0.5, (gz / span) + 0.5], axis=-1).reshape(-1, 2).astype(np.float32)

    ii, jj = np.meshgrid(np.arange(grid - 1, dtype=np.uint32), np.arange(grid - 1, dtype=np.uint32))
    v00 = (jj * grid + ii).reshape(-1)
    v10 = v00 + 1
    v01 = v00 + grid
    v11 = v01 + 1
    # CCW upward (+Y) in glTF Y-up
    idx = np.stack([v00, v01, v11, v00, v11, v10], axis=1).reshape(-1).astype(np.uint32)

    chunks: list[bytes] = []
    p_off, p_len = assets._append_chunk(chunks, pos.tobytes())
    n_off, n_len = assets._append_chunk(chunks, nrm.astype(np.float32).tobytes())
    u_off, u_len = assets._append_chunk(chunks, uv.tobytes())
    i_off, i_len = assets._append_chunk(chunks, idx.tobytes())
    png = assets.make_texture_png(512, 512, pattern="noise", seed=77)
    t_off, t_len = assets._append_chunk(chunks, png)

    gltf = {
        "asset": {"version": "2.0"},
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "baseColorFactor": [0.48, 0.52, 0.42, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.85,
            }
        }],
        "images": [{"bufferView": 4, "mimeType": "image/png"}],
        "textures": [{"source": 0}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": p_off, "byteLength": p_len},
            {"buffer": 0, "byteOffset": n_off, "byteLength": n_len},
            {"buffer": 0, "byteOffset": u_off, "byteLength": u_len},
            {"buffer": 0, "byteOffset": i_off, "byteLength": i_len},
            {"buffer": 0, "byteOffset": t_off, "byteLength": t_len},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
             "min": [float(v) for v in pos.min(axis=0)], "max": [float(v) for v in pos.max(axis=0)]},
            {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(uv), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": len(idx), "type": "SCALAR"},
        ],
    }
    return assets._pack_glb(gltf, chunks, path)


def prepare_scenes(out_root: str) -> dict[str, dict[str, str]]:
    base = os.path.join(out_root, "fast_floor")
    out: dict[str, dict[str, str]] = {}

    # 1. Minimal 4K floor scene
    d1 = os.path.join(base, "floor_min_4k")
    os.makedirs(d1, exist_ok=True)
    sc1 = scenes._base_scene("floor_min_4k", [3840, 2160], [0.0, -14.0, 4.5], [0.0, 0.0, 1.2], seconds=1.5)
    sc1["objects"].append({
        "name": "stone_box", "class": "free", "size_reason": "single reference solid",
        "size": [2.2, 2.2, 2.2], "at": [0.0, 0.0, 1.1], "look": "obj_mat",
    })
    scenes._write_json(os.path.join(d1, "scene.json"), sc1)
    scenes._write_json(os.path.join(d1, "time.json"), scenes._base_time(seconds=1.5))
    out["floor_min_4k"] = {"scene": os.path.join(d1, "scene.json"), "time": os.path.join(d1, "time.json"), "dir": d1}

    # 2. Realistic 2-family world 4K floor scene (terrain mesh + plain/stone props + soft area lamp + sun + bounce)
    d2 = os.path.join(base, "floor_world_4k")
    os.makedirs(d2, exist_ok=True)
    glb_rel = "meshes/terrain_64k.glb"
    dig = _make_terrain_glb(os.path.join(d2, glb_rel), grid=180, span=400.0)
    sc2 = scenes._base_scene("floor_world_4k", [3840, 2160], [0.0, -95.0, 28.0], [0.0, 15.0, 6.0], seconds=1.5)
    sc2["looks"]["sun"]["values"]["direction"] = [-0.60, -0.35, 0.72]
    sc2["looks"]["sun"]["values"]["size"] = 2.0
    sc2["looks"]["finish"] = {"kind": "picture.finish", "values": {"bounces": 1}}
    sc2["looks"]["lamp_warm"] = {
        "kind": "light.small",
        "values": {"place": [-10.0, -20.0, 12.0], "colour": [1.0, 0.85, 0.65], "strength": 180.0, "size": 1.2},
    }
    sc2["looks"]["slate_mat"] = {"preset": "wet_slate", "values": {"soaked": 0.25}}
    sc2["objects"].append({
        "name": "valley_terrain", "class": "free", "size_reason": "64k-tri textured terrain",
        "size": [400.0, 400.0, 36.0], "at": [0.0, 20.0, 18.0],
        "build": {"kind": "mesh", "file": glb_rel, "digest": dig},
    })
    for i in range(12):
        ang = i * (2.0 * math.pi / 12.0)
        sc2["objects"].append({
            "name": f"pillar_{i:02d}", "class": "free", "size_reason": "foreground stone pillar",
            "size": [2.4, 2.4, 7.0], "at": [float(22.0 * math.cos(ang)), float(-15.0 + 18.0 * math.sin(ang)), 3.5],
            "into": ["valley_terrain"],
            "look": "slate_mat" if (i % 2 == 0) else "obj_mat",
        })
    scenes._write_json(os.path.join(d2, "scene.json"), sc2)
    scenes._write_json(os.path.join(d2, "time.json"), scenes._base_time(seconds=1.5))
    out["floor_world_4k"] = {"scene": os.path.join(d2, "scene.json"), "time": os.path.join(d2, "time.json"), "dir": d2}

    # 3. Forest of instanced mesh copies in 4K (10,000 real Build::Copies pine trees)
    from . import forest_limits
    info_f = forest_limits.prepare_case("trees_10k_4ktri", "4k", out_root)
    out["floor_forest_4k"] = {"scene": info_f["scene"], "time": info_f["time"], "dir": info_f["sdir"]}
    return out


def measure_passes(exe: str, scene_json: str, time_json: str, work_dir: str, frames: int = 8) -> dict[str, Any]:
    m = runner.measure_render_step(exe, scene_json, time_json, "fast", work_dir, frames=frames, timeout_s=90.0)
    readback = sum(p["ms_per_frame"] for p in m["top_passes"] if p["name"] == "read back")
    gpu = float(m["steady_gpu_ms"] or 0.0)
    return {
        "ok": m["ok"],
        "gpu_total_ms": gpu,
        "gpu_no_readback_ms": round(gpu - readback, 3),
        "readback_ms": round(readback, 3),
        "wall_ms": m["steady_wall_ms"],
        "vram_delta_mib": m["vram_delta_mib"],
        "passes": {p["name"]: p["ms_per_frame"] for p in m["top_passes"]},
    }


def render_still_diff(exe_old: str, exe_new: str, scene_json: str, time_json: str, out_dir: str, tag: str) -> dict[str, Any]:
    p_old = os.path.join(out_dir, f"{tag}_old.png")
    p_new = os.path.join(out_dir, f"{tag}_new.png")
    for exe, dst in ((exe_old, p_old), (exe_new, p_new)):
        subprocess.run(
            [exe, "frame", "--scene", scene_json, "--time", time_json, "--quality", "fast", "--at", "0f", "--out", dst],
            check=True, stdout=subprocess.DEVNULL,
        )
    a = np.asarray(Image.open(p_old).convert("RGB"), dtype=np.float32)
    b = np.asarray(Image.open(p_new).convert("RGB"), dtype=np.float32)
    diff = np.abs(a - b)
    mse = float(np.mean(diff * diff))
    psnr = 99.99 if mse == 0.0 else float(10.0 * math.log10((255.0 * 255.0) / mse))
    return {
        "old_png": p_old,
        "new_png": p_new,
        "max_abs_diff": float(np.max(diff)),
        "mean_abs_diff": float(np.mean(diff)),
        "pct_changed_gt1": round(100.0 * float(np.mean(np.max(diff, axis=2) > 1.0)), 4),
        "psnr_db": round(psnr, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="ABBA 4K fast floor benchmark")
    ap.add_argument("--old", required=True, help="Baseline rendom.exe")
    ap.add_argument("--new", help="New rendom.exe (omit to benchmark --old alone)")
    ap.add_argument("--out", default=runner.DEFAULT_OUT)
    ap.add_argument("--turns", type=int, default=4, help="ABBA turns per scene (default 4: A B B A)")
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--tag", default="step")
    args = ap.parse_args()

    sc_map = prepare_scenes(args.out)
    if not args.direct:
        base_cmd = [sys.executable, "-m", "tools.limits.fast_floor_bench", "--direct", "--old", args.old, "--out", args.out, "--turns", str(args.turns), "--tag", args.tag]
        if args.new:
            base_cmd += ["--new", args.new]
        cmd = (["py", runner.CARD_PY, "alone", "--wait", runner.CARD_WAIT_S, "--"] + base_cmd) if runner.CARD_PY else base_cmd
        subprocess.run(cmd, cwd=runner.REPO_ROOT, check=True)
        return

    summary: dict[str, Any] = {"tag": args.tag, "old": args.old, "new": args.new, "scenes": {}}
    order = ["old", "new", "new", "old"] if args.new else ["old", "old"]
    if args.turns > len(order) and args.new:
        order = (["old", "new", "new", "old"] * ((args.turns + 3) // 4))[: args.turns]

    for name, info in sc_map.items():
        by_who: dict[str, list[dict[str, Any]]] = {"old": [], "new": []}
        for who in order:
            exe = args.old if who == "old" else args.new
            r = measure_passes(exe, info["scene"], info["time"], info["dir"])
            by_who[who].append(r)
            print(f"  [{name:14s}] {who:3s} | no_rb={r['gpu_no_readback_ms']:6.3f} ms (tot={r['gpu_total_ms']:6.3f}, rb={r['readback_ms']:4.2f}) | {r['passes']}", flush=True)
        sc_res: dict[str, Any] = {}
        for who in ("old", "new"):
            if not by_who[who]:
                continue
            sc_res[who] = {
                "med_no_rb_ms": round(statistics.median(x["gpu_no_readback_ms"] for x in by_who[who]), 3),
                "med_total_ms": round(statistics.median(x["gpu_total_ms"] for x in by_who[who]), 3),
                "passes": by_who[who][-1]["passes"],
            }
        if args.new:
            sc_res["delta_no_rb_ms"] = round(sc_res["new"]["med_no_rb_ms"] - sc_res["old"]["med_no_rb_ms"], 3)
            sc_res["parity"] = render_still_diff(args.old, args.new, info["scene"], info["time"], info["dir"], args.tag)
            print(f"  => {name}: {sc_res['old']['med_no_rb_ms']:.3f} -> {sc_res['new']['med_no_rb_ms']:.3f} ms ({sc_res['delta_no_rb_ms']:+.3f} ms) | PSNR={sc_res['parity']['psnr_db']} dB, max_diff={sc_res['parity']['max_abs_diff']}", flush=True)
        summary["scenes"][name] = sc_res

    out_json = os.path.join(args.out, "fast_floor", f"bench_{args.tag}.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
