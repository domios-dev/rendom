"""Part D: Head-to-head RENDOM vs Blender 4.5.9 LTS (EEVEE Next Vulkan & Cycles OptiX GPU)
on the five axes that matter most:
  1. Triangles (1M and 16M tris static mesh)
  2. Copies (1,024 copies x 10k tris = 10.24M virtual tris)
  3. Lights (64 shadowed point lights)
  4. Rigged people (8 moving 44-bone 50k-tri skinned characters = 400k dynamic tris)
  5. Foliage (dense 9x10 alpha-cutout leaf canopy)

Reuses tools/compare/export_scene.py and tools/compare/build_blender.py so geometry,
camera, and lights match on the same machine at 1920x1080. Measures alone via card.py.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import statistics
import subprocess
import sys
import time
from typing import Any

from . import runner, scenes

REPO_ROOT = runner.REPO_ROOT
DEFAULT_BLENDER = os.environ.get("RENDOM_BLENDER", "blender")
EXPORT_PY = os.path.join(REPO_ROOT, "tools", "compare", "export_scene.py")
BUILD_BLENDER_PY = os.path.join(REPO_ROOT, "tools", "compare", "build_blender.py")

PART_D_CASES = [
    ("d1_tris_1m", "part_a", "tri_one", 1_000_000),
    ("d1_tris_16m", "part_a", "tri_one", 16_000_000),
    ("d2_copies_1k", "part_a", "mesh_copies", 1_024),
    ("d3_lights_64", "part_a", "lights", 64),
    ("d4_rigged_8p", "part_a", "rigged", "8:44:50000"),
    ("d5_foliage", "part_b", "07_dense_foliage", None),
]

BLENDER_TIME_SCRIPT = r"""
import bpy, json, os, statistics, sys, time

argv = sys.argv[sys.argv.index("--") + 1:]
engine = argv[0]
samples = int(argv[1])
n_warmup = int(argv[2])
n_meas = int(argv[3])
out_png = argv[4]

scene = bpy.context.scene
if engine == "cycles":
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.max_bounces = 2
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.denoising_use_gpu = True
    scene.render.use_persistent_data = True
else:
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = samples
    scene.eevee.use_shadows = True

scene.render.filepath = out_png
t0 = time.perf_counter()
scene.frame_set(0)
bpy.ops.render.render(write_still=True)
cold_ms = (time.perf_counter() - t0) * 1000.0

for i in range(1, n_warmup + 1):
    scene.frame_set(i % 24)
    bpy.ops.render.render(write_still=False)

render_ms = []
for i in range(n_meas):
    scene.frame_set((n_warmup + 1 + i) % 24)
    ts = time.perf_counter()
    bpy.ops.render.render(write_still=False)
    render_ms.append((time.perf_counter() - ts) * 1000.0)

png_ms = []
for i in range(min(3, n_meas)):
    scene.frame_set((n_warmup + 1 + i) % 24)
    ts = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    png_ms.append((time.perf_counter() - ts) * 1000.0)

print("BLENDER_BENCH_JSON:" + json.dumps({
    "engine": engine,
    "samples": samples,
    "cold_first_png_ms": round(cold_ms, 1),
    "render_only_med_ms": round(statistics.median(render_ms), 2),
    "render_only_p95_ms": round(max(render_ms), 2),
    "with_png_med_ms": round(statistics.median(png_ms), 2),
    "n_meas": n_meas,
}))
"""


def prepare_case_cpu(case_id: str, kind: str, axis_or_slug: str, val: Any, out_root: str, blender_exe: str) -> dict[str, str]:
    """Generate RENDOM scene, export via export_scene.py, and build EEVEE + Cycles .blend files on CPU."""
    cdir = os.path.join(out_root, "blender_race", case_id)
    sdir = os.path.join(cdir, "rendom_scene")
    edir = os.path.join(cdir, "export")
    os.makedirs(cdir, exist_ok=True)

    if kind == "part_a":
        meta = scenes.build_part_a_scene(axis_or_slug, val, sdir, [1920, 1080])
    else:
        meta = scenes.build_part_b_scene(axis_or_slug, sdir, [1920, 1080])

    eevee_blend = os.path.join(cdir, "scene_eevee.blend")
    cycles_blend = os.path.join(cdir, "scene_cycles.blend")

    if not os.path.exists(os.path.join(edir, "scene_export.json")):
        subprocess.run(
            [sys.executable, "-B", EXPORT_PY, "--scene", meta["scene"], "--out", edir, "--at", "0f"],
            cwd=REPO_ROOT,
            check=True,
        )

    for eng, bpath in (("eevee", eevee_blend), ("cycles", cycles_blend)):
        if not os.path.exists(bpath):
            subprocess.run(
                [
                    blender_exe, "--background", "--factory-startup",
                    "--python", BUILD_BLENDER_PY, "--",
                    "--export", edir, "--out", bpath,
                    "--engine", eng, "--mode", "pbr",
                ],
                cwd=REPO_ROOT,
                check=True,
                stdout=subprocess.DEVNULL,
            )

    return {
        "case_id": case_id,
        "cdir": cdir,
        "scene": meta["scene"],
        "time": meta["time"],
        "eevee_blend": eevee_blend,
        "cycles_blend": cycles_blend,
    }


def run_blender_bench(blender_exe: str, blend_path: str, engine: str, samples: int, cdir: str, script_path: str) -> dict[str, Any]:
    out_png = os.path.join(cdir, f"out_{engine}.png")
    cmd = [blender_exe, "--background", "--factory-startup"]
    if engine == "eevee":
        cmd += ["--gpu-backend", "vulkan"]
    cmd += [blend_path, "--python", script_path, "--", engine, str(samples), "2", "5", out_png]
    res = runner.run_guarded_cmd(cmd, timeout_s=150.0)
    # Parse BLENDER_BENCH_JSON line from stdout? Wait: run_guarded_cmd only returned json tail!
    # Re-extract cleanly by running a small wrapper or checking stderr/stdout via file.
    return res


def run_blender_bench_with_file(blender_exe: str, blend_path: str, engine: str, samples: int, cdir: str, script_path: str) -> dict[str, Any]:
    out_png = os.path.join(cdir, f"out_{engine}.png")
    out_json = os.path.join(cdir, f"bench_{engine}.json")
    if os.path.exists(out_json):
        os.remove(out_json)
    cmd = [blender_exe, "--background", "--factory-startup"]
    if engine == "eevee":
        cmd += ["--gpu-backend", "vulkan"]
    cmd += [blend_path, "--python", script_path, "--", engine, str(samples), "2", "5", out_png, out_json]
    res = runner.run_guarded_cmd(cmd, timeout_s=150.0)
    bdata = {}
    if os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as fh:
            bdata = json.load(fh)
    return {
        "ok": res["ok"] and bool(bdata),
        "abort_reason": res["abort_reason"],
        "returncode": res["returncode"],
        "wall_s": res["wall_s"],
        "vram_before_mib": res["gpu_before"]["mem_used_mib"],
        "vram_peak_mib": res["vram_peak_mib"],
        "vram_delta_mib": res["vram_delta_mib"],
        "vram_after_mib": res["gpu_after"]["mem_used_mib"],
        **bdata,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Part D head-to-head RENDOM vs Blender 4.5.9 LTS")
    ap.add_argument("--exe", default=runner.DEFAULT_EXE)
    ap.add_argument("--blender", default=DEFAULT_BLENDER)
    ap.add_argument("--out", default=runner.DEFAULT_OUT)
    ap.add_argument("--cases", nargs="+", help="Subset of case_ids")
    ap.add_argument("--prepare-only", action="store_true", help="CPU-only export and .blend build")
    ap.add_argument("--direct", action="store_true", help="Run directly (inside card.py alone)")
    args = ap.parse_args()

    selected = [c for c in PART_D_CASES if not args.cases or c[0] in args.cases]
    prepared = []
    for cid, kind, ax, val in selected:
        print(f"[prepare CPU] {cid} ...", flush=True)
        prepared.append(prepare_case_cpu(cid, kind, ax, val, args.out, args.blender))
    if args.prepare_only:
        print("All Part D .blend files prepared.", flush=True)
        return

    if not args.direct:
        for item in prepared:
            base_cmd = [
                sys.executable, "-m", "tools.limits.blender_race",
                "--direct", "--cases", item["case_id"],
                "--exe", args.exe, "--blender", args.blender, "--out", args.out,
            ]
            cmd = (["py", runner.CARD_PY, "alone", "--wait", runner.CARD_WAIT_S, "--"] + base_cmd) if runner.CARD_PY else base_cmd
            print(f"\n>>> card.py alone Part D case: {item['case_id']}", flush=True)
            subprocess.run(cmd, cwd=REPO_ROOT, check=False)
        return

    # Write helper script that saves bench JSON directly to argv[5]
    script_path = os.path.join(args.out, "blender_race", "time_blender.py")
    script_src = BLENDER_TIME_SCRIPT.replace(
        'out_png = argv[4]\n',
        'out_png = argv[4]\nout_json = argv[5]\n',
    ).replace(
        'print("BLENDER_BENCH_JSON:" + json.dumps({',
        'with open(out_json, "w", encoding="utf-8") as _fh: json.dump({',
    ).replace(
        '    "n_meas": n_meas,\n}))',
        '    "n_meas": n_meas,\n}, _fh)',
    )
    with open(script_path, "w", encoding="utf-8") as fh:
        fh.write(script_src)

    build_info = runner.get_build_info(args.exe)
    jsonl_path = os.path.join(args.out, "blender_race.jsonl")

    for item in prepared:
        cid = item["case_id"]
        cdir = item["cdir"]
        # Alternate: RENDOM fast -> RENDOM final (32 spp) -> EEVEE Next (32 spp) -> Cycles OptiX (32 spp)
        r_fast = runner.measure_render_step(args.exe, item["scene"], item["time"], "fast", cdir, frames=12, timeout_s=90.0)
        r_final = runner.measure_render_step(args.exe, item["scene"], item["time"], "final", cdir, frames=5, timeout_s=120.0)
        b_eevee = run_blender_bench_with_file(args.blender, item["eevee_blend"], "eevee", 32, cdir, script_path)
        b_cycles = run_blender_bench_with_file(args.blender, item["cycles_blend"], "cycles", 32, cdir, script_path)

        rec = {
            "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            **build_info,
            "blender": args.blender,
            "case_id": cid,
            "res": "1080p",
            "rendom_fast": r_fast,
            "rendom_final_32spp": r_final,
            "blender_eevee_32spp": b_eevee,
            "blender_cycles_optix_32spp": b_cycles,
        }
        runner.append_jsonl(jsonl_path, rec)
        print(
            f"[Part D] {cid:14s} | R_fast={r_fast['steady_gpu_ms']}ms | R_final={r_final['steady_gpu_ms']}ms | "
            f"EEVEE={b_eevee.get('render_only_med_ms')}ms (png {b_eevee.get('with_png_med_ms')}ms) | "
            f"Cycles={b_cycles.get('render_only_med_ms')}ms (png {b_cycles.get('with_png_med_ms')}ms)",
            flush=True,
        )


if __name__ == "__main__":
    main()
