"""Safe, rerunnable engine limits runner (JSON lines output).

Measures one axis at a time, doubling until it crosses budgets (16 ms, 33 ms, 1 s, 10 s)
or hits VRAM/RAM/error ceilings, across `fast`, `look`, and `final` at 1080p and 4K.

Safety guardrails (checked before and every 0.25 s during every run):
  - Stops at 85% GPU VRAM (e.g. 20,879 MiB on a 24,564 MiB RTX 4090)
  - Keeps >= 8 GB host RAM free
  - Keeps >= 35 GB free on C:
  - Enforces <= 175 s per `card.py alone` lock slice so other jobs get their turn
  - Writes all scratch scenes and JSONL outputs to --out (default: out/limits)
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

from . import scenes

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_EXE = os.environ.get("RENDOM_EXE", os.path.join(REPO_ROOT, "target", "release", "rendom.exe"))
CARD_PY = os.environ.get("RENDOM_CARD_PY", "")
DEFAULT_OUT = "out/limits"
CARD_WAIT_S = "3600"

VRAM_LIMIT_FRAC = 0.85
MIN_FREE_RAM_GB = 8.0
MIN_FREE_C_GB = 35.0
BUDGET_STOP_MS = 10_000.0
SLICE_LIMIT_S = 165.0  # Stay safely under 180 s (3 min) per card.py alone lock


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def host_ram_gb() -> tuple[float, float]:
    """Return (free_gb, total_gb) of host physical RAM."""
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.ullAvailPhys / (1024 ** 3), st.ullTotalPhys / (1024 ** 3)


def disk_free_gb(drive: str = "C:/") -> float:
    return shutil.disk_usage(drive).free / (1024 ** 3)


def query_gpu() -> dict[str, Any]:
    p = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,clocks.gr,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
    used = int(float(parts[1]))
    total = int(float(parts[2]))
    return {
        "name": parts[0],
        "mem_used_mib": used,
        "mem_total_mib": total,
        "mem_frac": round(used / max(total, 1), 4),
        "util_pct": int(float(parts[3])),
        "clock_mhz": int(float(parts[4])),
        "temp_c": int(float(parts[5])),
        "power_w": float(parts[6]),
    }


def get_build_info(exe: str) -> dict[str, str]:
    sha = "unknown"
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        pass
    engine = "unknown"
    try:
        out = subprocess.check_output([exe, "doctor"], text=True, stderr=subprocess.DEVNULL)
        env = parse_json_tail(out)
        engine = env.get("data", {}).get("engine", "unknown")
    except Exception:
        pass
    return {"git_sha": sha, "engine_digest": engine, "exe": exe}


def parse_json_tail(text: str) -> dict[str, Any]:
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                continue
    return {}


def check_preflight() -> tuple[bool, str, dict[str, Any]]:
    gpu = query_gpu()
    free_ram, total_ram = host_ram_gb()
    free_c = disk_free_gb("C:/")
    info = {
        "gpu": gpu,
        "free_ram_gb": round(free_ram, 2),
        "total_ram_gb": round(total_ram, 2),
        "free_c_gb": round(free_c, 2),
    }
    if gpu["mem_frac"] >= VRAM_LIMIT_FRAC:
        return False, f"vram_guard:{gpu['mem_used_mib']}/{gpu['mem_total_mib']}MiB", info
    if free_ram < MIN_FREE_RAM_GB:
        return False, f"ram_guard:{free_ram:.2f}GB_free", info
    if free_c < MIN_FREE_C_GB:
        return False, f"disk_c_guard:{free_c:.2f}GB_free", info
    return True, "ok", info


def run_guarded_cmd(cmd: list[str], timeout_s: float = 120.0, env_extra: dict[str, str] | None = None) -> dict[str, Any]:
    """Run a subprocess while polling GPU VRAM and host RAM every 0.25 s; terminate immediately if safety cap trips."""
    ok, reason, pre = check_preflight()
    if not ok:
        return {
            "ok": False,
            "abort_reason": reason,
            "gpu_before": pre["gpu"],
            "gpu_after": pre["gpu"],
            "vram_peak_mib": pre["gpu"]["mem_used_mib"],
            "vram_delta_mib": 0,
            "min_free_ram_gb": pre["free_ram_gb"],
            "wall_s": 0.0,
            "returncode": -1,
            "json": {},
            "stderr_tail": "",
        }

    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)

    before = pre["gpu"]
    peak_vram = before["mem_used_mib"]
    vram_cap = int(before["mem_total_mib"] * VRAM_LIMIT_FRAC)
    min_ram = pre["free_ram_gb"]
    abort_reason = ""
    stop_evt = threading.Event()

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)

    def watchdog() -> None:
        nonlocal peak_vram, min_ram, abort_reason
        while not stop_evt.is_set():
            try:
                g = query_gpu()
                if g["mem_used_mib"] > peak_vram:
                    peak_vram = g["mem_used_mib"]
                if g["mem_used_mib"] >= vram_cap:
                    abort_reason = f"vram_cap_85pct:{g['mem_used_mib']}/{g['mem_total_mib']}MiB"
                    proc.kill()
                    return
                fr, _ = host_ram_gb()
                if fr < min_ram:
                    min_ram = fr
                if fr < MIN_FREE_RAM_GB:
                    abort_reason = f"ram_cap_8gb:{fr:.2f}GB_free"
                    proc.kill()
                    return
                if time.perf_counter() - t0 > timeout_s:
                    abort_reason = f"timeout:{timeout_s:.0f}s"
                    proc.kill()
                    return
            except Exception:
                pass
            time.sleep(0.25)

    wt = threading.Thread(target=watchdog, daemon=True)
    wt.start()
    stdout, stderr = proc.communicate()
    wall_s = time.perf_counter() - t0
    stop_evt.set()
    wt.join(timeout=2.0)
    after = query_gpu()

    payload = parse_json_tail(stdout)
    err_code = ""
    err_msg = ""
    if payload and not payload.get("ok", True):
        err = payload.get("error", {})
        err_code = err.get("code", "")
        err_msg = err.get("message", "")

    return {
        "ok": proc.returncode == 0 and not abort_reason and payload.get("ok", True),
        "abort_reason": abort_reason,
        "returncode": proc.returncode,
        "error_code": err_code,
        "error_message": err_msg,
        "wall_s": round(wall_s, 4),
        "gpu_before": before,
        "gpu_after": after,
        "vram_peak_mib": peak_vram,
        "vram_delta_mib": max(0, peak_vram - before["mem_used_mib"]),
        "min_free_ram_gb": round(min_ram, 2),
        "json": payload,
        "stderr_tail": (stderr or "")[-600:],
    }


def classify_budget(ms: float | None) -> str:
    if ms is None:
        return "fail"
    if ms <= 16.67:
        return "green_16ms"
    if ms <= 33.33:
        return "green_33ms"
    if ms <= 1000.0:
        return "yellow_1s"
    if ms <= 10000.0:
        return "orange_10s"
    return "red_over10s"


def append_jsonl(path: str, rec: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, separators=(",", ":")) + "\n")


# Default Part A ladder definitions: (axis_name, values, qualities, resolutions)
# Designed so the entire suite finishes in < 15 minutes while finding exact breaking edges.
LADDERS: dict[str, dict[str, Any]] = {
    "tri_one": {
        "group": "cheap",
        "values": [4_000, 16_000, 64_000, 256_000, 1_000_000, 4_000_000, 16_000_000, 32_000_000],
        "qualities": ["fast", "final", "look"],
        "res": ["1080p", "4k"],
    },
    "diff_models": {
        "group": "cheap",
        "values": [1, 8, 32, 128, 512, 1024, 2048],
        "qualities": ["fast", "final", "look"],
        "res": ["1080p"],
    },
    "copies": {
        "group": "cheap",
        "values": [100, 1_000, 4_000, 16_000, 64_000, 256_000, 1_000_000],
        "qualities": ["fast", "final", "look"],
        "res": ["1080p"],
    },
    "mesh_copies": {
        "group": "cheap",
        "values": [1, 16, 64, 256, 1_024, 4_096],
        "qualities": ["fast", "final"],
        "res": ["1080p"],
    },
    "vis_vs_total": {
        "group": "cheap",
        "values": [0, 1_000_000, 4_000_000, 16_000_000, 32_000_000],
        "qualities": ["fast", "final"],
        "res": ["1080p"],
    },
    "tiny_tris": {
        "group": "cheap",
        "values": [10_000, 100_000, 500_000, 2_000_000, 8_000_000, 16_000_000],
        "qualities": ["fast", "final", "look"],
        "res": ["1080p", "4k"],
    },
    "lights": {
        "group": "cheap",
        "values": [1, 4, 16, 64, 256, 1024, 2048],
        "qualities": ["fast", "final", "look"],
        "res": ["1080p"],
    },
    "tex_size": {
        "group": "cheap",
        "values": [512, 1024, 2048, 4096, 8192, 16384],
        "qualities": ["fast", "final"],
        "res": ["1080p"],
    },
    "tex_count": {
        "group": "cheap",
        "values": [1, 4, 16, 64, 256, 512],
        "qualities": ["fast", "final"],
        "res": ["1080p"],
    },
    "rigged": {
        "group": "heavy",
        "values": ["1:44:50000", "4:44:50000", "8:44:50000", "16:44:50000", "32:44:50000", "64:44:50000", "4:256:50000", "4:44:250000"],
        "qualities": ["fast", "final", "look"],
        "res": ["1080p"],
    },
    "seethrough": {
        "group": "heavy",
        "values": [1, 2, 4, 8, 16, 32, 64, 128],
        "qualities": ["fast", "final", "look"],
        "res": ["1080p"],
    },
    "fog_dust": {
        "group": "heavy",
        "values": ["none:0", "plain:0", "shafts:0", "shafts:100000", "shafts:500000", "shafts:2000000", "shafts:8000000", "shafts:16000000"],
        "qualities": ["fast", "final", "look"],
        "res": ["1080p", "4k"],
    },
    "cloth": {
        "group": "heavy",
        "values": [512, 2_048, 8_192, 32_768],
        "qualities": ["fast", "final"],
        "res": ["1080p"],
    },
    "rigid": {
        "group": "heavy",
        "values": [125, 512, 2_000, 8_000],
        "qualities": ["fast", "final"],
        "res": ["1080p"],
    },
    "sdf_forms": {
        "group": "heavy",
        "values": ["1:4", "4:4", "16:4", "64:4", "256:4", "1:16"],
        "qualities": ["fast", "final", "look"],
        "res": ["1080p"],
    },
    "film_length": {
        "group": "heavy",
        "values": [1, 60, 600, 3600, 36000, 44739, 45000],
        "qualities": ["final"],
        "res": ["1080p"],
    },
}

RES_MAP = {"1080p": [1920, 1080], "4k": [3840, 2160]}


def measure_render_step(
    exe: str,
    scene_path: str,
    time_path: str,
    quality: str,
    out_dir: str,
    *,
    frames: int,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Run `rendom render <quality> --range 0f..Nf --video tmp.mp4` and parse GPU/wall/pass metrics."""
    vid = os.path.join(out_dir, f"tmp_{quality}.mp4")
    if os.path.exists(vid):
        os.remove(vid)
    cmd = [
        exe,
        "render",
        quality,
        "--scene",
        scene_path,
        "--time",
        time_path,
        "--range",
        f"0f..{frames}f",
        "--video",
        vid,
        "--memory",
        "off",
    ]
    res = run_guarded_cmd(cmd, timeout_s=timeout_s)
    if os.path.exists(vid):
        try:
            os.remove(vid)
        except OSError:
            pass

    d = res["json"].get("data", {}) if res["json"] else {}
    pipe = d.get("pipeline", {})
    n = max(1, int(d.get("frame_count", frames)))
    steady_gpu = pipe.get("steady_gpu_ms_per_frame")
    if steady_gpu is None and "gpu_ms" in d:
        steady_gpu = float(d["gpu_ms"]) / n
    steady_wall = pipe.get("steady_wall_ms_per_frame")
    if steady_wall is None and "loop_wall_ms" in d:
        steady_wall = float(d["loop_wall_ms"]) / n
    startup_ms = None
    if "wall_ms" in d and "loop_wall_ms" in d:
        startup_ms = max(0.0, float(d["wall_ms"]) - float(d["loop_wall_ms"]) - float(d.get("write_drain_ms", 0.0)))

    top_passes = sorted(
        [{"name": p["name"], "ms_per_frame": round(float(p["ms"]) / n, 3)} for p in d.get("passes", [])],
        key=lambda x: -x["ms_per_frame"],
    )[:6]

    return {
        "ok": res["ok"],
        "abort_reason": res["abort_reason"],
        "error_code": res["error_code"],
        "error_message": res["error_message"],
        "returncode": res["returncode"],
        "frames": n,
        "steady_gpu_ms": round(float(steady_gpu), 3) if steady_gpu is not None else None,
        "steady_wall_ms": round(float(steady_wall), 3) if steady_wall is not None else None,
        "startup_ms": round(float(startup_ms), 1) if startup_ms is not None else None,
        "total_wall_s": res["wall_s"],
        "vram_before_mib": res["gpu_before"]["mem_used_mib"],
        "vram_peak_mib": res["vram_peak_mib"],
        "vram_delta_mib": res["vram_delta_mib"],
        "vram_after_mib": res["gpu_after"]["mem_used_mib"],
        "min_free_ram_gb": res["min_free_ram_gb"],
        "clock_mhz_after": res["gpu_after"]["clock_mhz"],
        "top_passes": top_passes,
        "budget": classify_budget(steady_gpu),
        "stderr_tail": res["stderr_tail"] if not res["ok"] else "",
    }


def measure_load_and_edit(exe: str, out_root: str, jsonl_path: str, build_info: dict[str, str], run_id: str) -> None:
    """Measure cold `rendom frame` and warm `rendom serve` edit-to-picture turnaround across scene sizes."""
    cases = [
        ("tiny_10k", 10_000),
        ("medium_1m", 1_000_000),
        ("heavy_16m", 16_000_000),
    ]
    for label, tris in cases:
        sdir = os.path.join(out_root, "scenes", "load_edit", label)
        meta = scenes.build_part_a_scene("tri_one", tris, sdir, [1920, 1080])
        out_png = os.path.join(sdir, "still.png")

        # 1. Cold `rendom frame` in fast and final
        for q in ("fast", "final"):
            if os.path.exists(out_png):
                os.remove(out_png)
            res = run_guarded_cmd([exe, "frame", "--scene", meta["scene"], "--time", meta["time"], "--quality", q, "--at", "0f", "--out", out_png], timeout_s=90.0)
            d = res["json"].get("data", {})
            rec = {
                "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "run_id": run_id,
                **build_info,
                "axis": "load_edit",
                "value": f"{label}:cold_{q}",
                "quality": q,
                "res": "1080p",
                "ok": res["ok"],
                "cold_wall_ms": round(res["wall_s"] * 1000.0, 1),
                "steady_gpu_ms": round(float(d.get("gpu_ms", 0.0)), 3) if res["ok"] else None,
                "vram_peak_mib": res["vram_peak_mib"],
                "vram_delta_mib": res["vram_delta_mib"],
                "error_code": res["error_code"],
            }
            append_jsonl(jsonl_path, rec)
            print(f"  [load_edit] {label} cold {q}: wall={rec['cold_wall_ms']} ms gpu={rec['steady_gpu_ms']} ms ok={rec['ok']}", flush=True)

        # 2. Warm `rendom serve` JSON camera/colour edit turnaround (fast & final)
        for q in ("fast", "final"):
            t_start = time.perf_counter()
            proc = subprocess.Popen(
                [exe, "serve", "--scene", meta["scene"], "--time", meta["time"], "--quality", q],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                ready_line = proc.stdout.readline()
                ready_ms = (time.perf_counter() - t_start) * 1000.0
                ready_env = json.loads(ready_line) if ready_line.strip().startswith("{") else {}
                if not ready_env.get("ok"):
                    raise RuntimeError(f"serve init failed: {ready_line[:200]}")

                # Warm-up 3 stills, then measure 5 edits (changing colour + camera x in scene.json)
                for w in range(3):
                    proc.stdin.write(json.dumps({"at": f"{w}f", "out": out_png}) + "\n")
                    proc.stdin.flush()
                    _ = proc.stdout.readline()

                edit_walls = []
                edit_gpus = []
                with open(meta["scene"], "r", encoding="utf-8") as fh:
                    base_sc = json.load(fh)
                for e in range(5):
                    base_sc["looks"]["obj_mat"]["values"]["colour"] = [0.4 + 0.1 * e, 0.55, 0.50]
                    base_sc["shots"][0]["camera"][0]["pos"][0] = round(-0.4 + 0.2 * e, 3)
                    with open(meta["scene"], "w", encoding="utf-8") as fh:
                        json.dump(base_sc, fh, separators=(",", ":"))
                    te0 = time.perf_counter()
                    proc.stdin.write(json.dumps({"scene": meta["scene"], "at": "0f", "out": out_png}) + "\n")
                    proc.stdin.flush()
                    rline = proc.stdout.readline()
                    dt_ms = (time.perf_counter() - te0) * 1000.0
                    renv = json.loads(rline)
                    if not renv.get("ok"):
                        raise RuntimeError(f"serve edit failed: {rline[:200]}")
                    edit_walls.append(dt_ms)
                    edit_gpus.append(float(renv["data"].get("gpu_ms", 0.0)))

                proc.stdin.write('{"quit":true}\n')
                proc.stdin.flush()
                proc.communicate(timeout=15)
                rec = {
                    "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "run_id": run_id,
                    **build_info,
                    "axis": "load_edit",
                    "value": f"{label}:warm_serve_{q}",
                    "quality": q,
                    "res": "1080p",
                    "ok": True,
                    "serve_ready_ms": round(ready_ms, 1),
                    "edit_wall_med_ms": round(statistics.median(edit_walls), 1),
                    "edit_wall_p95_ms": round(max(edit_walls), 1),
                    "steady_gpu_ms": round(statistics.median(edit_gpus), 3),
                }
                append_jsonl(jsonl_path, rec)
                print(
                    f"  [load_edit] {label} warm serve {q}: ready={rec['serve_ready_ms']} ms edit_med={rec['edit_wall_med_ms']} ms gpu={rec['steady_gpu_ms']} ms",
                    flush=True,
                )
            except Exception as exc:
                proc.kill()
                proc.communicate()
                append_jsonl(jsonl_path, {
                    "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "run_id": run_id,
                    **build_info,
                    "axis": "load_edit",
                    "value": f"{label}:warm_serve_{q}",
                    "quality": q,
                    "res": "1080p",
                    "ok": False,
                    "error_message": str(exc),
                })


def _existing_keys(jsonl_path: str, run_id: str) -> set[tuple[str, str, str, str]]:
    keys: set[tuple[str, str, str, str]] = set()
    if not os.path.exists(jsonl_path):
        return keys
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                r = json.loads(s)
            except json.JSONDecodeError:
                continue
            if r.get("run_id") == run_id:
                keys.add((str(r.get("axis")), str(r.get("value")), str(r.get("quality")), str(r.get("res"))))
    return keys


def prepare_axis_cpu(axis: str, out_root: str, res_override: list[str] | None = None) -> None:
    """Pre-generate all scenes/meshes/.rtab for an axis on CPU so GPU locks spend 0 s generating assets."""
    if axis == "load_edit":
        for label, tris in (("tiny_10k", 10_000), ("medium_1m", 1_000_000), ("heavy_16m", 16_000_000)):
            sdir = os.path.join(out_root, "scenes", "load_edit", label)
            if not os.path.exists(os.path.join(sdir, "scene.json")):
                scenes.build_part_a_scene("tri_one", tris, sdir, [1920, 1080])
        return
    cfg = LADDERS[axis]
    resolutions = res_override or cfg["res"]
    values = cfg["values"]
    for res_name in resolutions:
        frame = RES_MAP[res_name]
        step_vals = values if res_name == "1080p" else [v for i, v in enumerate(values) if i % 2 == 0 or i == len(values) - 1]
        for val in step_vals:
            tag = str(val).replace(":", "_")
            sdir = os.path.join(out_root, "scenes", axis, f"{res_name}_{tag}")
            if not os.path.exists(os.path.join(sdir, "scene.json")):
                scenes.build_part_a_scene(axis, val, sdir, frame)


def run_axis_direct(
    axis: str,
    exe: str,
    out_root: str,
    jsonl_path: str,
    build_info: dict[str, str],
    run_id: str,
    *,
    qualities_override: list[str] | None = None,
    res_override: list[str] | None = None,
    quick: bool = False,
    slice_deadline: float | None = None,
) -> bool:
    """Execute one Part A axis ladder directly. Returns True if axis finished, False if paused at slice deadline."""
    done_keys = _existing_keys(jsonl_path, run_id)
    if axis == "load_edit":
        measure_load_and_edit(exe, out_root, jsonl_path, build_info, run_id)
        return True

    cfg = LADDERS[axis]
    qualities = qualities_override or cfg["qualities"]
    resolutions = res_override or cfg["res"]
    values = cfg["values"]

    # Special CPU-only / dry-run axis: film_length
    if axis == "film_length":
        for val in values:
            if (axis, str(val), "final", "1080p") in done_keys:
                continue
            sdir = os.path.join(out_root, "scenes", axis, f"s_{val}")
            meta = scenes.build_part_a_scene(axis, val, sdir, [1920, 1080])
            res = run_guarded_cmd(
                [exe, "render", "final", "--scene", meta["scene"], "--time", meta["time"], "--dry-run"],
                timeout_s=60.0,
            )
            rec = {
                "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "run_id": run_id,
                **build_info,
                "axis": axis,
                "value": val,
                "quality": "final",
                "res": "1080p",
                "meta": {k: v for k, v in meta.items() if k not in ("scene", "time")},
                "ok": res["ok"],
                "dry_run_wall_ms": round(res["wall_s"] * 1000.0, 1),
                "error_code": res["error_code"],
                "error_message": res["error_message"],
            }
            append_jsonl(jsonl_path, rec)
            print(f"  [film_length] {val}s ({meta['frames_at_24fps']}f): ok={rec['ok']} wall={rec['dry_run_wall_ms']}ms err={rec['error_code']}", flush=True)
        return True

    for res_name in resolutions:
        frame = RES_MAP[res_name]
        step_vals = values if res_name == "1080p" else [v for i, v in enumerate(values) if i % 2 == 0 or i == len(values) - 1]

        stopped_qualities: set[str] = set()
        for val in step_vals:
            if len(stopped_qualities) >= len(qualities):
                break
            tag = str(val).replace(":", "_")
            sdir = os.path.join(out_root, "scenes", axis, f"{res_name}_{tag}")
            scene_path = os.path.join(sdir, "scene.json")
            time_path = os.path.join(sdir, "time.json")
            if os.path.exists(scene_path) and os.path.exists(time_path):
                meta = {"axis": axis, "value": val, "frame": frame, "scene": scene_path, "time": time_path}
                gen_s = 0.0
            else:
                t_gen = time.perf_counter()
                meta = scenes.build_part_a_scene(axis, val, sdir, frame)
                gen_s = round(time.perf_counter() - t_gen, 2)

            # For rigid bodies, run `rendom bake` first and measure bake time + cache size
            bake_ms = None
            bake_bytes = None
            if axis == "rigid":
                baked_dir = os.path.join(sdir, "baked")
                if not os.path.isdir(baked_dir):
                    bres = run_guarded_cmd([exe, "bake", "--scene", meta["scene"], "--time", meta["time"]], timeout_s=120.0)
                    bake_ms = round(bres["wall_s"] * 1000.0, 1)
                    if not bres["ok"]:
                        append_jsonl(jsonl_path, {
                            "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            "run_id": run_id,
                            **build_info,
                            "axis": axis,
                            "value": val,
                            "quality": "bake",
                            "res": res_name,
                            "meta": {k: v for k, v in meta.items() if k not in ("scene", "time")},
                            "ok": False,
                            "bake_ms": bake_ms,
                            "abort_reason": bres["abort_reason"],
                            "error_code": bres["error_code"],
                            "error_message": bres["error_message"],
                        })
                        print(f"  [{axis}] {val} BAKE FAILED: {bres['abort_reason'] or bres['error_code']}", flush=True)
                        break
                if os.path.isdir(baked_dir):
                    bake_bytes = sum(
                        os.path.getsize(os.path.join(dp, fn))
                        for dp, _, fns in os.walk(baked_dir)
                        for fn in fns
                    )

            for q in qualities:
                if q in stopped_qualities:
                    continue
                if (axis, str(val), q, res_name) in done_keys:
                    continue
                if slice_deadline is not None and time.perf_counter() >= slice_deadline:
                    print(f"  [{axis}] paused at 3-min slice budget; resuming in next card.py alone slice", flush=True)
                    return False
                if q == "fast":
                    n_frames = 10 if quick else 24
                elif q == "final":
                    n_frames = 4 if quick else 6
                else:  # look (64 spp)
                    n_frames = 2 if quick else 4

                rem_t = max(25.0, (slice_deadline - time.perf_counter()) if slice_deadline is not None else 95.0)
                m = measure_render_step(exe, meta["scene"], meta["time"], q, sdir, frames=n_frames, timeout_s=min(85.0, rem_t))
                rec = {
                    "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "run_id": run_id,
                    **build_info,
                    "axis": axis,
                    "value": val,
                    "quality": q,
                    "res": res_name,
                    "gen_s": gen_s,
                    "bake_ms": bake_ms,
                    "bake_bytes": bake_bytes,
                    "meta": {k: v for k, v in meta.items() if k not in ("scene", "time")},
                    **m,
                }
                append_jsonl(jsonl_path, rec)
                done_keys.add((axis, str(val), q, res_name))
                print(
                    f"  [{axis:12s}] val={str(val):14s} {res_name:5s} {q:5s} | "
                    f"gpu={str(m['steady_gpu_ms']):>8s} ms | wall={str(m['steady_wall_ms']):>8s} ms | "
                    f"start={str(m['startup_ms']):>7s} ms | vram={m['vram_peak_mib']} (+{m['vram_delta_mib']}) MiB | "
                    f"{m['budget']} {m['abort_reason'] or m['error_code']}",
                    flush=True,
                )
                if not m["ok"] or (m["steady_gpu_ms"] is not None and m["steady_gpu_ms"] > BUDGET_STOP_MS):
                    stopped_qualities.add(q)
    return True


def run_part_b_direct(exe: str, out_root: str, jsonl_path: str, build_info: dict[str, str], run_id: str, slugs: list[str] | None = None) -> None:
    """Render all 15 Part B test scenes in 1080p `final` and `fast` side by side (plus flicker clip)."""
    targets = [s for s, _ in scenes.PART_B_SCENES] if not slugs else slugs
    for slug in targets:
        sdir = os.path.join(out_root, "part_b", slug)
        info = scenes.build_part_b_scene(slug, sdir, [1920, 1080])
        for cli_args in info.get("extra_cli", []):
            cmd = [exe] + cli_args + ["--scene", info["scene"]]
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:
                print(f"  [part_b:{slug}] extra CLI failed: {p.stderr[:300]}", flush=True)

        at_time = "12f" if slug == "14_mblur_dof_thin" else "0f"
        for q in ("final", "fast"):
            out_png = os.path.join(sdir, f"{q}.png")
            res = run_guarded_cmd(
                [exe, "frame", "--scene", info["scene"], "--time", info["time"], "--quality", q, "--at", at_time, "--out", out_png],
                timeout_s=95.0,
            )
            d = res["json"].get("data", {})
            rec = {
                "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "run_id": run_id,
                **build_info,
                "axis": "part_b",
                "value": slug,
                "quality": q,
                "res": "1080p",
                "ok": res["ok"],
                "out_png": out_png if res["ok"] else "",
                "steady_gpu_ms": round(float(d.get("gpu_ms", 0.0)), 3) if res["ok"] else None,
                "wall_s": res["wall_s"],
                "vram_peak_mib": res["vram_peak_mib"],
                "error_code": res["error_code"],
                "error_message": res["error_message"],
            }
            append_jsonl(jsonl_path, rec)
            print(f"  [part_b] {slug:26s} {q:5s}: ok={rec['ok']} gpu={rec['steady_gpu_ms']} ms wall={rec['wall_s']}s {rec['error_code']}", flush=True)

        # Render short 24-frame motion clip for 15_fine_lines_flicker in both fast and final
        if slug == "15_fine_lines_flicker":
            for q in ("fast", "final"):
                vid = os.path.join(sdir, f"flicker_{q}.mp4")
                res = run_guarded_cmd(
                    [exe, "render", q, "--scene", info["scene"], "--time", info["time"], "--range", "0f..24f", "--video", vid, "--memory", "off"],
                    timeout_s=120.0,
                )
                print(f"  [part_b] {slug} clip {q}: ok={res['ok']} wall={res['wall_s']}s -> {vid}", flush=True)


def run_via_card_slices(args: argparse.Namespace) -> None:
    """Orchestrate axes one slice at a time through `card.py alone --wait 1800` (<= 3 min each)."""
    if args.part_b:
        slugs = [s for s, _ in scenes.PART_B_SCENES] if not args.axes else args.axes
        card_mode = args.card_mode
        # Batch 5 Part B scenes per card slice (~60-90 s each)
        for i in range(0, len(slugs), 5):
            batch = slugs[i : i + 5]
            base_cmd = [
                sys.executable, "-m", "tools.limits.runner",
                "--direct", "--part-b",
                "--axes", *batch,
                "--exe", args.exe,
                "--out", args.out,
                "--run-id", args.run_id,
            ]
            cmd = (["py", CARD_PY, card_mode, "--wait", CARD_WAIT_S, "--"] + base_cmd) if CARD_PY else base_cmd
            print(f"\n>>> card.py {card_mode} slice: part_b {batch}", flush=True)
            subprocess.run(cmd, cwd=REPO_ROOT, check=False)
        return

    axes_list = resolve_axes(args)
    r_over = args.res.split(",") if args.res else None
    # Pre-generate all scenes on CPU BEFORE taking any GPU lock!
    for axis in axes_list:
        print(f"[prepare CPU] axis={axis}", flush=True)
        prepare_axis_cpu(axis, args.out, res_override=r_over)
    if args.prepare_only:
        print("All scenes prepared on CPU.", flush=True)
        return

    for rep in range(1, args.repeat + 1):
        rid = f"{args.run_id}_r{rep}" if args.repeat > 1 else args.run_id
        for axis in axes_list:
            if axis == "film_length":
                build_info = get_build_info(args.exe)
                run_axis_direct(axis, args.exe, args.out, os.path.join(args.out, "results.jsonl"), build_info, rid, quick=args.quick)
                continue
            for slice_idx in range(1, 6):
                base_cmd = [
                    sys.executable, "-m", "tools.limits.runner",
                    "--direct",
                    "--axes", axis,
                    "--exe", args.exe,
                    "--out", args.out,
                    "--run-id", rid,
                    "--slice-sec", str(int(SLICE_LIMIT_S)),
                ]
                if args.qualities:
                    base_cmd += ["--qualities", args.qualities]
                if args.res:
                    base_cmd += ["--res", args.res]
                if args.quick:
                    base_cmd += ["--quick"]
                cmd = (["py", CARD_PY, "alone", "--wait", CARD_WAIT_S, "--"] + base_cmd) if CARD_PY else base_cmd
                print(f"\n>>> card.py alone slice #{slice_idx}: axis={axis} (run={rid})", flush=True)
                p = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
                if p.returncode != 42:  # 42 = paused cleanly at 3-min slice cap, needs another slice
                    break


def resolve_axes(args: argparse.Namespace) -> list[str]:
    if args.axes:
        return args.axes
    if args.group == "cheap":
        return [k for k, v in LADDERS.items() if v["group"] == "cheap"] + ["load_edit"]
    if args.group == "heavy":
        return [k for k, v in LADDERS.items() if v["group"] == "heavy"]
    return list(LADDERS.keys()) + ["load_edit"]


def main() -> None:
    ap = argparse.ArgumentParser(description="RENDOM engine limits ladder runner")
    ap.add_argument("--exe", default=DEFAULT_EXE, help="Path to rendom.exe release binary")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Output root for scenes and results.jsonl")
    ap.add_argument("--group", choices=["cheap", "heavy", "all"], default="all")
    ap.add_argument("--axes", nargs="+", help="Specific axis names (or Part B slugs with --part-b)")
    ap.add_argument("--qualities", help="Comma-separated qualities override (e.g. fast,final,look)")
    ap.add_argument("--res", help="Comma-separated resolutions override (e.g. 1080p,4k)")
    ap.add_argument("--quick", action="store_true", help="Fewer frames per step for < 15 min full ladder")
    ap.add_argument("--repeat", type=int, default=1, help="Number of full repeats for agreement check")
    ap.add_argument("--part-b", action="store_true", help="Render Part B visual probes instead of Part A ladders")
    ap.add_argument("--card-mode", choices=["alone", "use"], default="alone", help="card.py mode for Part B renders")
    ap.add_argument("--direct", action="store_true", help="Run directly without invoking card.py wrapper")
    ap.add_argument("--prepare-only", action="store_true", help="Pre-generate scenes on CPU without using the GPU")
    ap.add_argument("--slice-sec", type=float, default=0.0, help="Max seconds before pausing cleanly (exit 42)")
    ap.add_argument("--run-id", default=datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if not args.direct:
        run_via_card_slices(args)
        return

    jsonl_path = os.path.join(args.out, "results.jsonl")
    build_info = get_build_info(args.exe)
    if args.part_b:
        run_part_b_direct(args.exe, args.out, jsonl_path, build_info, args.run_id, args.axes)
        return

    q_over = args.qualities.split(",") if args.qualities else None
    r_over = args.res.split(",") if args.res else None
    deadline = (time.perf_counter() + args.slice_sec) if args.slice_sec > 0 else None
    for axis in resolve_axes(args):
        finished = run_axis_direct(
            axis, args.exe, args.out, jsonl_path, build_info, args.run_id,
            qualities_override=q_over, res_override=r_over, quick=args.quick, slice_deadline=deadline,
        )
        if not finished:
            sys.exit(42)


if __name__ == "__main__":
    main()
