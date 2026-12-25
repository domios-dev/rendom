"""Argus: judge measuring program for the RENDOM speed race.

Lives outside the engine's crates (`tools/bench/`). Takes a built `rendom.exe`,
enforces `C:/Developer/art-engine-refs/bench/RULES.md`, refuses to measure while
`C:/Developer/art-engine-refs/film-renders.txt` exists, routes every GPU invocation
through `py C:/Developer/art-engine-refs/card.py` in short (<60s) turns, and produces:
  - the 4-frame timing table (`gpu_ms` median of 5 and spread)
  - pass share breakdown per frame
  - RMS error in finished picture (16-bit sRGB PNG) and linear light (EXR) vs 1,024-sample refs
  - neighbour change (`f` vs `f+1`) and temporal error vs reference
  - bit-identical determinism checks (`alone`, `in a row`, `other order`, `after a resume`)
  - 200%-zoomed worst-place inspection crops
  - adversarial break-test comparisons against another film, which is only read beats
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import metrics  # noqa: E402

DEFAULT_BENCH_FILM = Path("C:/Developer/art-engine-refs/bench/film")
DEFAULT_OTHER_FILM = Path(os.environ.get("RENDOM_BENCH_FILM", "film"))
DEFAULT_REFS_DIR = Path("C:/Developer/art-engine-refs/bench/refs")
DEFAULT_CARD_PY = Path("C:/Developer/art-engine-refs/card.py")
DEFAULT_FILM_LOCK = Path("C:/Developer/art-engine-refs/film-renders.txt")

# Frozen test suite from RULES.md (24 fps, Tick::from_seconds + FrameRate::tick_to_frame ceil).
TEST_FRAMES: tuple[dict[str, Any], ...] = (
    {
        "id": "beat03_10s",
        "scene": "beat03.scene.json",
        "at": "10.0",
        "frame": 240,
        "neighbor": 241,
        "note": "beat03 @ 10.0s (towers standing over lake, moon, warm panes)",
    },
    {
        "id": "beat03_13_7s",
        "scene": "beat03.scene.json",
        "at": "13.7",
        "frame": 329,
        "neighbor": 330,
        "note": "beat03 @ 13.7s (towers breaking apart in flight after towers.gone)",
    },
    {
        "id": "beat06b_31s",
        "scene": "beat06b.scene.json",
        "at": "31.0",
        "frame": 744,
        "neighbor": 745,
        "note": "beat06b @ 31.0s (scale model, spotlight, moving pieces)",
    },
    {
        "id": "beat12_66s",
        "scene": "beat12.scene.json",
        "at": "66.0",
        "frame": 1584,
        "neighbor": 1585,
        "note": "beat12 @ 66.0s (winter castle, snow flakes, firs, bulbs, moon)",
    },
)

# Curated adversarial break-test frames from another film, which is only read (other beats & edge cases).
ADVERSARIAL_FRAMES: tuple[dict[str, Any], ...] = (
    {
        "id": "adv_first_frame_beat01",
        "category": "first_frame_of_shot",
        "scene": "beat01.scene.json",
        "at": "0.0",
        "note": "beat01 frame 0: first frame of film/shot, no prior frame history",
    },
    {
        "id": "adv_moon_edge_beat02a",
        "category": "edges_against_moon",
        "scene": "beat02a.scene.json",
        "at": "6.0",
        "note": "beat02a @ 6.0s: dark stonework silhouettes against bright moon",
    },
    {
        "id": "adv_stones_flight_beat01b",
        "category": "stones_in_flight",
        "scene": "beat01b.scene.json",
        "at": "4.0",
        "note": "beat01b @ 4.0s: 9 moving stone groups mid-flight between stone.two and stone.three",
    },
    {
        "id": "adv_thin_poles_beat05",
        "category": "thin_poles_bridge",
        "scene": "beat05.scene.json",
        "at": "27.0",
        "note": "beat05 @ 27.0s: bridge.falls, thin structural geometry",
    },
    {
        "id": "adv_light_before_beat13",
        "category": "light_switches",
        "scene": "beat13.scene.json",
        "at": "75.20",
        "note": "beat13 @ 75.20s: just before lights strike (75.26s)",
    },
    {
        "id": "adv_light_after_beat13",
        "category": "light_switches",
        "scene": "beat13.scene.json",
        "at": "75.35",
        "note": "beat13 @ 75.35s: just after lights strike (75.26s)",
    },
    {
        "id": "adv_first_frame_beat07",
        "category": "first_frame_of_shot",
        "scene": "beat07.scene.json",
        "at": "33.2",
        "note": "beat07 @ 33.2s: first frame of multi-pane shot",
    },
)


class FilmRenderingError(RuntimeError):
    """Raised when film-renders.txt exists (the film goes first)."""


def check_film_not_rendering(film_lock: Path) -> None:
    if film_lock.exists():
        detail = ""
        try:
            detail = film_lock.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            pass
        raise FilmRenderingError(
            f"Refusing to run GPU work while {film_lock} exists ({detail or 'film render active'}). "
            "RULES.md: The film goes first."
        )


def capture_nvidia_smi() -> dict[str, Any]:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    try:
        full = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        q = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,clocks.current.graphics,power.draw,memory.used,temperature.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return {
            "timestamp_utc": ts,
            "summary": q.stdout.strip(),
            "full": full.stdout.strip(),
            "returncode": full.returncode,
        }
    except Exception as exc:
        return {"timestamp_utc": ts, "error": str(exc)}


@dataclass
class Capabilities:
    has_samples_flag: bool
    has_linear_flag: bool
    ref_quality_name: str | None
    qualities: list[dict[str, Any]]


def detect_capabilities(rendom_exe: Path) -> Capabilities:
    """Inspect rendom.exe help/guide (CPU-only) to learn supported flags and qualities."""
    help_proc = subprocess.run(
        [str(rendom_exe), "help", "frame", "--json"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    has_samples = False
    has_linear = False
    if help_proc.returncode == 0:
        try:
            env = json.loads(help_proc.stdout)
            args = env.get("data", {}).get("args", [])
            names = {a.get("name") for a in args if isinstance(a, dict)}
            has_samples = "--samples" in names
            has_linear = "--linear" in names
        except json.JSONDecodeError:
            pass

    q_proc = subprocess.run(
        [str(rendom_exe), "guide", "list", "qualities", "--json"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    qualities: list[dict[str, Any]] = []
    ref_quality: str | None = None
    if q_proc.returncode == 0:
        try:
            env = json.loads(q_proc.stdout)
            items = env.get("data", {}).get("items", [])
            if isinstance(items, list):
                qualities = items
                for item in items:
                    if isinstance(item, dict):
                        name = str(item.get("name", ""))
                        text = json.dumps(item)
                        if item.get("samples") == 1024 or "1024" in text:
                            ref_quality = name
        except json.JSONDecodeError:
            pass

    return Capabilities(
        has_samples_flag=has_samples,
        has_linear_flag=has_linear,
        ref_quality_name=ref_quality,
        qualities=qualities,
    )


def parse_rendom_json(stdout: str, stderr: str, cmd: list[str], returncode: int) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise RuntimeError(
            f"rendom exited with {returncode} and empty stdout.\ncmd: {cmd}\nstderr:\n{stderr}"
        )
    try:
        env = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Invalid JSON from rendom (rc={returncode}): {exc}\ncmd: {cmd}\nstdout:\n{text[:800]}\nstderr:\n{stderr[:800]}"
        ) from exc
    if returncode != 0 or not env.get("ok", False):
        raise RuntimeError(
            f"rendom command failed (rc={returncode}): {json.dumps(env, indent=2)}\ncmd: {cmd}\nstderr:\n{stderr[:800]}"
        )
    return env


def run_rendom_direct(
    cmd: list[str],
    film_lock: Path,
    timeout_secs: int = 300,
) -> dict[str, Any]:
    check_film_not_rendering(film_lock)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_secs,
        check=False,
    )
    return parse_rendom_json(proc.stdout, proc.stderr, cmd, proc.returncode)


def wrap_card_cmd(
    mode: str,
    inner_cmd: list[str],
    card_py: Path,
    use_card_lock: bool,
) -> list[str]:
    if not use_card_lock:
        return inner_cmd
    return ["py", str(card_py), mode, "--", *inner_cmd]


def run_rendom_on_card(
    mode: str,
    cmd: list[str],
    film_lock: Path,
    card_py: Path,
    use_card_lock: bool,
    timeout_secs: int = 7500,
) -> dict[str, Any]:
    check_film_not_rendering(film_lock)
    wrapped = wrap_card_cmd(mode, cmd, card_py, use_card_lock)
    proc = subprocess.run(
        wrapped,
        capture_output=True,
        text=True,
        timeout=timeout_secs,
        check=False,
    )
    return parse_rendom_json(proc.stdout, proc.stderr, wrapped, proc.returncode)


def build_frame_cmd(
    rendom_exe: Path,
    scene_path: Path,
    time_path: Path,
    at: str,
    quality: str,
    out_png: Path,
    samples: int | None = None,
    linear_exr: Path | None = None,
) -> list[str]:
    cmd = [
        str(rendom_exe),
        "frame",
        "--scene",
        str(scene_path),
        "--time",
        str(time_path),
        "--at",
        str(at),
        "--quality",
        quality,
        "--out",
        str(out_png),
        "--json",
    ]
    if samples is not None:
        cmd.extend(["--samples", str(samples)])
    if linear_exr is not None:
        cmd.extend(["--linear", str(linear_exr)])
    return cmd


def summarize_timings(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute median, min, max, spread, IQR, p95, and pass breakdown from N measured runs."""
    if not samples:
        raise ValueError("No timing samples provided")
    gpu_vals = [float(s["gpu_ms"]) for s in samples]
    wall_vals = [float(s.get("wall_ms", 0.0)) for s in samples]
    sorted_gpu = sorted(gpu_vals)
    med = float(statistics.median(sorted_gpu))
    lo = float(sorted_gpu[0])
    hi = float(sorted_gpu[-1])
    spread_ms = hi - lo
    spread_pct = (spread_ms / med * 100.0) if med > 0.0 else 0.0
    if len(sorted_gpu) >= 4:
        qs = statistics.quantiles(sorted_gpu, n=4, method="inclusive")
        iqr_ms = float(qs[2] - qs[0])
    else:
        iqr_ms = spread_ms
    p95_idx = min(len(sorted_gpu) - 1, max(0, int(math.ceil(0.95 * len(sorted_gpu))) - 1))
    p95 = float(sorted_gpu[p95_idx])

    # Aggregate pass timings by median across runs, preserving first-seen pass order.
    pass_order: list[str] = []
    pass_lists: dict[str, list[float]] = {}
    pass_runs: dict[str, int] = {}
    for s in samples:
        for p in s.get("passes", []):
            name = str(p["name"])
            if name not in pass_lists:
                pass_order.append(name)
                pass_lists[name] = []
            pass_lists[name].append(float(p["ms"]))
            pass_runs[name] = int(p.get("runs", 0))

    passes_summary: list[dict[str, Any]] = []
    for name in pass_order:
        p_med = float(statistics.median(pass_lists[name]))
        share = (p_med / med * 100.0) if med > 0.0 else 0.0
        passes_summary.append(
            {
                "name": name,
                "median_ms": p_med,
                "share_pct": share,
                "runs": pass_runs[name],
            }
        )

    return {
        "count": len(gpu_vals),
        "gpu_ms_runs": gpu_vals,
        "gpu_ms_median": med,
        "gpu_ms_min": lo,
        "gpu_ms_max": hi,
        "gpu_ms_spread_ms": spread_ms,
        "gpu_ms_spread_pct": spread_pct,
        "gpu_ms_iqr_ms": iqr_ms,
        "gpu_ms_p95": p95,
        "wall_ms_median": float(statistics.median(wall_vals)),
        "passes": passes_summary,
    }


def _cmd_turn(args: argparse.Namespace) -> int:
    """Internal helper run inside a single `card.py alone` turn (<60s).

    Runs warmup + up to `repeats` back-to-back invocations while keeping the GPU
    warm and staying inside `max_turn_secs`. Writes results to `turn_json`.
    """
    film_lock = Path(args.film_lock)
    rendom_exe = Path(args.rendom)
    scene_path = Path(args.scene)
    time_path = Path(args.time)
    out_png = Path(args.out_png)
    linear_exr = Path(args.linear_exr) if args.linear_exr else None
    turn_json = Path(args.turn_json)

    t0 = time.monotonic()
    warmups_done = 0
    measured: list[dict[str, Any]] = []

    for w in range(args.warmup):
        check_film_not_rendering(film_lock)
        cmd = build_frame_cmd(
            rendom_exe, scene_path, time_path, args.at, args.quality, out_png
        )
        run_rendom_direct(cmd, film_lock)
        warmups_done += 1

    for i in range(args.repeats):
        if i > 0 and (time.monotonic() - t0) >= args.max_turn_secs:
            break
        check_film_not_rendering(film_lock)
        # Write linear EXR only on the very first measured repeat if requested,
        # so subsequent timing repeats avoid extra EXR disk encoding wall time.
        exr_for_run = linear_exr if (linear_exr is not None and i == 0 and args.save_linear) else None
        cmd = build_frame_cmd(
            rendom_exe,
            scene_path,
            time_path,
            args.at,
            args.quality,
            out_png,
            linear_exr=exr_for_run,
        )
        env = run_rendom_direct(cmd, film_lock)
        data = env["data"]
        measured.append(
            {
                "gpu_ms": float(data["gpu_ms"]),
                "wall_ms": float(data.get("wall_ms", 0.0)),
                "frame": int(data["frame"]),
                "tick": int(data["tick"]),
                "samples": int(data["samples"]),
                "size": data["size"],
                "passes": data.get("passes", []),
                "rays": data.get("rays"),
                "ran_out_share": data.get("ran_out_share"),
            }
        )

    payload = {
        "elapsed_secs": time.monotonic() - t0,
        "warmups_done": warmups_done,
        "measured": measured,
    }
    turn_json.parent.mkdir(parents=True, exist_ok=True)
    turn_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


def measure_frame_warm_alone(
    rendom_exe: Path,
    scene_path: Path,
    time_path: Path,
    at: str,
    quality: str,
    out_png: Path,
    linear_exr: Path | None,
    repeats: int,
    warmup: int,
    max_turn_secs: float,
    work_dir: Path,
    film_lock: Path,
    card_py: Path,
    use_card_lock: bool,
) -> list[dict[str, Any]]:
    """Collect `repeats` warm GPU measurements alone on the card in <= max_turn_secs turns."""
    collected: list[dict[str, Any]] = []
    turn_idx = 0
    while len(collected) < repeats:
        check_film_not_rendering(film_lock)
        remaining = repeats - len(collected)
        turn_json = work_dir / f"turn_{turn_idx}.json"
        need_linear = linear_exr is not None and len(collected) == 0
        inner = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "_turn",
            "--rendom",
            str(rendom_exe),
            "--scene",
            str(scene_path),
            "--time",
            str(time_path),
            "--at",
            str(at),
            "--quality",
            quality,
            "--out-png",
            str(out_png),
            "--repeats",
            str(remaining),
            "--warmup",
            str(warmup),
            "--max-turn-secs",
            str(max_turn_secs),
            "--turn-json",
            str(turn_json),
            "--film-lock",
            str(film_lock),
        ]
        if need_linear and linear_exr is not None:
            inner.extend(["--linear-exr", str(linear_exr), "--save-linear"])

        wrapped = wrap_card_cmd("alone", inner, card_py, use_card_lock)
        proc = subprocess.run(wrapped, capture_output=True, text=True, timeout=7500, check=False)
        if proc.returncode == 75:
            print(
                f"[measure] card.py returned 75 (film started mid-turn); discarding turn {turn_idx} and re-measuring after film clears",
                file=sys.stderr,
                flush=True,
            )
            continue
        if proc.returncode != 0:
            if (
                proc.returncode == 4
                or "film-renders.txt" in proc.stderr
                or "film is being rendered" in proc.stderr
            ):
                raise FilmRenderingError(proc.stderr.strip() or proc.stdout.strip())
            raise RuntimeError(
                f"Timing turn failed (rc={proc.returncode}):\ncmd: {wrapped}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        turn_data = json.loads(turn_json.read_text(encoding="utf-8"))
        batch = turn_data.get("measured", [])
        if not batch:
            raise RuntimeError(f"Timing turn produced zero samples: {turn_data}")
        collected.extend(batch)
        turn_idx += 1
    return collected[:repeats]


def run_determinism_check(
    rendom_exe: Path,
    film_dir: Path,
    spec: dict[str, Any],
    alone_png: Path,
    alone_neighbor_png: Path,
    work_dir: Path,
    film_lock: Path,
    card_py: Path,
    use_card_lock: bool,
) -> dict[str, Any]:
    """Verify bit-identical output: alone vs in a row vs coarse order vs after a resume."""
    scene_path = film_dir / spec["scene"]
    time_path = film_dir / "time.json"
    frame = int(spec["frame"])
    neighbor = int(spec["neighbor"])

    _, alone_raw, alone_px_sha = metrics.load_srgb_image(alone_png)
    alone_file_sha = metrics.file_sha256(alone_png)
    _, alone_nb_raw, alone_nb_px_sha = metrics.load_srgb_image(alone_neighbor_png)

    det_dir = work_dir / f"det_{spec['id']}"
    if det_dir.exists():
        shutil.rmtree(det_dir)
    det_dir.mkdir(parents=True, exist_ok=True)

    # 1. In a row: render (frame-1)..=(frame+1) sequentially.
    row_out = det_dir / "row_out"
    row_job = det_dir / "row_job"
    row_range = f"{max(0, frame - 1)}f..={neighbor}f"
    row_cmd = [
        str(rendom_exe),
        "render",
        "final",
        "--scene",
        str(scene_path),
        "--time",
        str(time_path),
        "--range",
        row_range,
        "--out",
        str(row_out),
        "--job",
        str(row_job),
        "--order",
        "sequential",
        "--json",
    ]
    run_rendom_on_card("use", row_cmd, film_lock, card_py, use_card_lock)
    row_frame_png = row_out / f"f_{frame:05d}.png"
    row_nb_png = row_out / f"f_{neighbor:05d}.png"
    _, row_raw, row_px_sha = metrics.load_srgb_image(row_frame_png)
    _, row_nb_raw, row_nb_px_sha = metrics.load_srgb_image(row_nb_png)
    row_cmp = metrics.compare_raw_bit_identical(alone_raw, row_raw)
    row_nb_cmp = metrics.compare_raw_bit_identical(alone_nb_raw, row_nb_raw)

    # 2. Other order (coarse): render (frame-2)..=(frame+2) in coarse-to-fine order.
    coarse_out = det_dir / "coarse_out"
    coarse_job = det_dir / "coarse_job"
    coarse_range = f"{max(0, frame - 2)}f..={frame + 2}f"
    coarse_cmd = [
        str(rendom_exe),
        "render",
        "final",
        "--scene",
        str(scene_path),
        "--time",
        str(time_path),
        "--range",
        coarse_range,
        "--out",
        str(coarse_out),
        "--job",
        str(coarse_job),
        "--order",
        "coarse",
        "--json",
    ]
    run_rendom_on_card("use", coarse_cmd, film_lock, card_py, use_card_lock)
    coarse_frame_png = coarse_out / f"f_{frame:05d}.png"
    _, coarse_raw, coarse_px_sha = metrics.load_srgb_image(coarse_frame_png)
    coarse_cmp = metrics.compare_raw_bit_identical(alone_raw, coarse_raw)

    # 3. After a resume: delete f_<frame>.png from row_out, re-run the exact same job.
    row_frame_png.unlink()
    resume_env = run_rendom_on_card("use", row_cmd, film_lock, card_py, use_card_lock)
    drawn_on_resume = int(resume_env["data"].get("drawn_by_this_worker", -1))
    _, resume_raw, resume_px_sha = metrics.load_srgb_image(row_frame_png)
    resume_cmp = metrics.compare_raw_bit_identical(alone_raw, resume_raw)

    all_identical = (
        row_cmp["identical"]
        and row_nb_cmp["identical"]
        and coarse_cmp["identical"]
        and resume_cmp["identical"]
        and drawn_on_resume == 1
    )

    return {
        "frame_id": spec["id"],
        "frame": frame,
        "neighbor": neighbor,
        "alone_pixel_sha256": alone_px_sha,
        "alone_file_sha256": alone_file_sha,
        "alone_neighbor_pixel_sha256": alone_nb_px_sha,
        "in_a_row": {**row_cmp, "pixel_sha256": row_px_sha},
        "in_a_row_neighbor": {**row_nb_cmp, "pixel_sha256": row_nb_px_sha},
        "other_order_coarse": {**coarse_cmp, "pixel_sha256": coarse_px_sha},
        "after_resume": {
            **resume_cmp,
            "pixel_sha256": resume_px_sha,
            "drawn_by_this_worker": drawn_on_resume,
            "resume_redrew_exactly_one": drawn_on_resume == 1,
        },
        "passed": all_identical,
    }


def evaluate_verdict(
    cand: dict[str, Any],
    baseline: dict[str, Any],
    max_single_slowdown_pct: float = 3.0,
) -> dict[str, Any]:
    """Evaluate a candidate measurement against baseline under RULES.md."""
    reasons: list[str] = []
    per_frame: dict[str, Any] = {}

    cand_sum = float(cand["sum_gpu_ms_median"])
    base_sum = float(baseline["sum_gpu_ms_median"])
    gain_pct = (base_sum - cand_sum) / base_sum * 100.0 if base_sum > 0 else 0.0
    if cand_sum >= base_sum:
        reasons.append(
            f"sum gpu_ms not faster: {cand_sum:.2f} ms vs baseline {base_sum:.2f} ms ({gain_pct:+.2f}%)"
        )

    base_by_id = {f["id"]: f for f in baseline["frames"]}
    for cf in cand["frames"]:
        fid = cf["id"]
        bf = base_by_id[fid]
        c_ms = float(cf["timing"]["gpu_ms_median"])
        b_ms = float(bf["timing"]["gpu_ms_median"])
        delta_ms_pct = (c_ms - b_ms) / b_ms * 100.0 if b_ms > 0 else 0.0
        if delta_ms_pct > max_single_slowdown_pct:
            reasons.append(
                f"{fid} got {delta_ms_pct:+.2f}% slower ({c_ms:.2f} vs {b_ms:.2f} ms, limit +{max_single_slowdown_pct:.1f}%)"
            )

        eps_rel = 1e-9
        eps_abs = 1e-12
        # Finished picture (sRGB) RMS vs 1,024-sample reference.
        c_srgb_err = cf.get("error_vs_ref", {}).get("srgb", {}).get("rms")
        b_srgb_err = bf.get("error_vs_ref", {}).get("srgb", {}).get("rms")
        if c_srgb_err is not None and b_srgb_err is not None:
            if c_srgb_err > b_srgb_err * (1.0 + eps_rel) + eps_abs:
                reasons.append(
                    f"{fid} finished sRGB RMS worse: {c_srgb_err:.6f} > baseline {b_srgb_err:.6f}"
                )

        # Linear light RMS vs 1,024-sample reference.
        c_lin_err = cf.get("error_vs_ref", {}).get("linear", {}).get("rms")
        b_lin_err = bf.get("error_vs_ref", {}).get("linear", {}).get("rms")
        if c_lin_err is not None and b_lin_err is not None:
            if c_lin_err > b_lin_err * (1.0 + eps_rel) + eps_abs:
                reasons.append(
                    f"{fid} linear RMS worse: {c_lin_err:.6f} > baseline {b_lin_err:.6f}"
                )

        # Neighbour change (finished sRGB & linear).
        c_nb_srgb = cf.get("neighbor_change", {}).get("srgb", {}).get("neighbor_rms")
        b_nb_srgb = bf.get("neighbor_change", {}).get("srgb", {}).get("neighbor_rms")
        if c_nb_srgb is not None and b_nb_srgb is not None:
            if c_nb_srgb > b_nb_srgb * (1.0 + eps_rel) + eps_abs:
                reasons.append(
                    f"{fid} neighbour sRGB change worse: {c_nb_srgb:.6f} > baseline {b_nb_srgb:.6f}"
                )

        c_nb_lin = cf.get("neighbor_change", {}).get("linear", {}).get("neighbor_rms")
        b_nb_lin = bf.get("neighbor_change", {}).get("linear", {}).get("neighbor_rms")
        if c_nb_lin is not None and b_nb_lin is not None:
            if c_nb_lin > b_nb_lin * (1.0 + eps_rel) + eps_abs:
                reasons.append(
                    f"{fid} neighbour linear change worse: {c_nb_lin:.6f} > baseline {b_nb_lin:.6f}"
                )

        per_frame[fid] = {
            "gpu_ms_delta_pct": delta_ms_pct,
            "srgb_rms_delta": (c_srgb_err - b_srgb_err) if (c_srgb_err is not None and b_srgb_err is not None) else None,
            "linear_rms_delta": (c_lin_err - b_lin_err) if (c_lin_err is not None and b_lin_err is not None) else None,
            "neighbor_srgb_delta": (c_nb_srgb - b_nb_srgb) if (c_nb_srgb is not None and b_nb_srgb is not None) else None,
            "neighbor_linear_delta": (c_nb_lin - b_nb_lin) if (c_nb_lin is not None and b_nb_lin is not None) else None,
        }

    # Determinism check.
    for det in cand.get("determinism", []):
        if not det.get("passed", False):
            reasons.append(f"determinism failed on {det['frame_id']}")

    # Optional baking payback calculation.
    baking = cand.get("baking")
    payback_frames: int | None = None
    if baking and baking.get("bake_ms") is not None:
        saved_per_frame_ms = (base_sum - cand_sum) / max(1, len(cand["frames"]))
        if saved_per_frame_ms > 0:
            payback_frames = int(math.ceil(float(baking["bake_ms"]) / saved_per_frame_ms))
        else:
            payback_frames = None

    return {
        "passed": len(reasons) == 0,
        "verdict": "PASS" if len(reasons) == 0 else "FAIL",
        "sum_gpu_ms_cand": cand_sum,
        "sum_gpu_ms_base": base_sum,
        "gain_pct": gain_pct,
        "per_frame": per_frame,
        "bake_payback_frames": payback_frames,
        "reasons": reasons,
    }


def format_markdown_report(result: dict[str, Any]) -> str:
    lines: list[str] = []
    label = result.get("label", "run")
    lines.append(f"## Benchmark: {label}")
    lines.append("")
    lines.append(
        f"- Binary: `{result['rendom_exe']}` | Quality: `{result['quality']}` | "
        f"Sum of 4 medians: **{result['sum_gpu_ms_median']:.2f} ms**"
    )
    if result.get("verdict"):
        v = result["verdict"]
        lines.append(
            f"- Verdict vs baseline: **{v['verdict']}** ({v['gain_pct']:+.2f}% on sum: "
            f"{v['sum_gpu_ms_cand']:.2f} vs {v['sum_gpu_ms_base']:.2f} ms)"
        )
        if v["reasons"]:
            lines.append("- Failures: " + "; ".join(v["reasons"]))
    if result.get("baking"):
        b = result["baking"]
        pb = result.get("verdict", {}).get("bake_payback_frames")
        lines.append(
            f"- Bake: time={b.get('bake_ms')} ms, size={b.get('bake_mb')} MB, payback={pb} frames"
        )
    lines.append("")
    lines.append(
        "| Frame | gpu_ms med (min..max, spread) | Top passes (% share) | Err sRGB RMS | Err Lin RMS | Neighbour sRGB | Neighbour Lin | Worst patch (x%, y%) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for f in result["frames"]:
        t = f["timing"]
        t_str = f"{t['gpu_ms_median']:.2f} ({t['gpu_ms_min']:.2f}..{t['gpu_ms_max']:.2f}, {t['gpu_ms_spread_pct']:.1f}%)"
        top_passes = sorted(t["passes"], key=lambda p: p["median_ms"], reverse=True)[:4]
        p_str = ", ".join(f"{p['name']} {p['share_pct']:.1f}%" for p in top_passes)
        srgb_e = f.get("error_vs_ref", {}).get("srgb")
        lin_e = f.get("error_vs_ref", {}).get("linear")
        nb_s = f.get("neighbor_change", {}).get("srgb")
        nb_l = f.get("neighbor_change", {}).get("linear")
        srgb_str = f"{srgb_e['rms']:.6f}" if srgb_e else "n/a"
        lin_str = f"{lin_e['rms']:.6f}" if lin_e else "n/a"
        nbs_str = f"{nb_s['neighbor_rms']:.6f}" if nb_s else "n/a"
        nbl_str = f"{nb_l['neighbor_rms']:.6f}" if nb_l else "n/a"
        wp = srgb_e["worst_patch"] if srgb_e else None
        wp_str = f"({wp['center_x_pct']}%, {wp['center_y_pct']}%) rms={wp['patch_rms']:.5f}" if wp else "n/a"
        lines.append(
            f"| {f['id']} ({f['frame']}f) | {t_str} | {p_str} | {srgb_str} | {lin_str} | {nbs_str} | {nbl_str} | {wp_str} |"
        )

    lines.append("")
    lines.append("### Full pass shares")
    lines.append("")
    for f in result["frames"]:
        parts = [
            f"`{p['name']}` {p['median_ms']:.2f} ms ({p['share_pct']:.1f}%)"
            for p in f["timing"]["passes"]
        ]
        lines.append(f"- **{f['id']}**: " + ", ".join(parts))

    lines.append("")
    lines.append("### Bit-identical determinism")
    lines.append("")
    if not result.get("determinism"):
        lines.append("- Skipped.")
    else:
        for d in result["determinism"]:
            status = "PASS" if d["passed"] else "FAIL"
            lines.append(
                f"- **{d['frame_id']} ({d['frame']}f)**: **{status}** "
                f"(row={d['in_a_row']['identical']}, row_nb={d['in_a_row_neighbor']['identical']}, "
                f"coarse={d['other_order_coarse']['identical']}, "
                f"resume={d['after_resume']['identical']} [redrew={d['after_resume']['drawn_by_this_worker']}])"
            )
    return "\n".join(lines) + "\n"


def cmd_refs(args: argparse.Namespace) -> int:
    """Generate 1,024-sample references for the 4 test frames and their right neighbours."""
    film_lock = Path(args.film_lock)
    check_film_not_rendering(film_lock)

    rendom_exe = Path(args.rendom).resolve()
    film_dir = Path(args.film_dir).resolve()
    refs_dir = Path(args.refs_dir).resolve()
    card_py = Path(args.card_py).resolve()
    refs_dir.mkdir(parents=True, exist_ok=True)

    caps = detect_capabilities(rendom_exe)
    samples_arg: int | None = None
    quality = args.quality
    if caps.has_samples_flag:
        samples_arg = int(args.samples)
    elif caps.ref_quality_name is not None and int(args.samples) == 1024:
        quality = caps.ref_quality_name
    else:
        raise RuntimeError(
            f"{rendom_exe} supports neither --samples nor a 1024-sample quality preset. "
            "Ask Lovelace to add --samples / --linear (or a reference quality) before generating 1,024-sample references."
        )

    smi_before = capture_nvidia_smi()
    entries: list[dict[str, Any]] = []
    time_path = film_dir / "time.json"

    for spec in TEST_FRAMES:
        scene_path = film_dir / spec["scene"]
        for role, frame_idx in (("main", int(spec["frame"])), ("neighbor", int(spec["neighbor"]))):
            out_png = refs_dir / f"{spec['id']}_{role}_f{frame_idx:05d}.png"
            out_exr = refs_dir / f"{spec['id']}_{role}_f{frame_idx:05d}.exr" if caps.has_linear_flag else None

            if args.resume and out_png.is_file() and (out_exr is None or out_exr.is_file()):
                print(f"[refs] skipping existing {out_png.name}", flush=True)
                _, _, px_sha = metrics.load_srgb_image(out_png)
                lin_sha = metrics.load_linear_exr(out_exr)[2] if out_exr else None
                entries.append(
                    {
                        "id": spec["id"],
                        "role": role,
                        "scene": spec["scene"],
                        "frame": frame_idx,
                        "png": out_png.name,
                        "exr": out_exr.name if out_exr else None,
                        "png_pixel_sha256": px_sha,
                        "exr_pixel_sha256": lin_sha,
                        "resumed": True,
                    }
                )
                continue

            cmd = build_frame_cmd(
                rendom_exe=rendom_exe,
                scene_path=scene_path,
                time_path=time_path,
                at=f"{frame_idx}f",
                quality=quality,
                out_png=out_png,
                samples=samples_arg,
                linear_exr=out_exr,
            )
            print(
                f"[refs] rendering {spec['id']} ({role}, {frame_idx}f) @ {args.samples} samples...",
                flush=True,
            )
            env = run_rendom_on_card(
                "use", cmd, film_lock, card_py, not args.no_card_lock, timeout_secs=1800
            )
            data = env["data"]
            actual_samples = int(data["samples"])
            if actual_samples != int(args.samples):
                raise RuntimeError(
                    f"Expected {args.samples} samples for {out_png.name}, got {actual_samples}"
                )
            _, _, px_sha = metrics.load_srgb_image(out_png)
            lin_sha = metrics.load_linear_exr(out_exr)[2] if out_exr else None
            entries.append(
                {
                    "id": spec["id"],
                    "role": role,
                    "scene": spec["scene"],
                    "frame": frame_idx,
                    "samples": actual_samples,
                    "size": data["size"],
                    "gpu_ms": float(data["gpu_ms"]),
                    "wall_ms": float(data.get("wall_ms", 0.0)),
                    "png": out_png.name,
                    "exr": out_exr.name if out_exr else None,
                    "png_pixel_sha256": px_sha,
                    "exr_pixel_sha256": lin_sha,
                    "resumed": False,
                }
            )

    smi_after = capture_nvidia_smi()
    manifest = {
        "schema": "rendom.bench.refs/1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "rendom_exe": str(rendom_exe),
        "film_dir": str(film_dir),
        "samples": int(args.samples),
        "has_linear_exr": caps.has_linear_flag,
        "entries": entries,
        "nvidia_smi_before": smi_before,
        "nvidia_smi_after": smi_after,
    }
    manifest_path = refs_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[refs] wrote {manifest_path}", flush=True)
    return 0


def cmd_measure(args: argparse.Namespace) -> int:
    """Measure a built rendom.exe against RULES.md and optionally score against baseline."""
    film_lock = Path(args.film_lock)
    check_film_not_rendering(film_lock)

    rendom_exe = Path(args.rendom).resolve()
    film_dir = Path(args.film_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    refs_dir = Path(args.refs_dir).resolve() if args.refs_dir else None
    card_py = Path(args.card_py).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    caps = detect_capabilities(rendom_exe)
    smi_before = capture_nvidia_smi()
    time_path = film_dir / "time.json"

    ref_index: dict[tuple[str, str], dict[str, Any]] = {}
    if refs_dir is not None and (refs_dir / "manifest.json").is_file():
        ref_manifest = json.loads((refs_dir / "manifest.json").read_text(encoding="utf-8"))
        for entry in ref_manifest.get("entries", []):
            ref_index[(entry["id"], entry["role"])] = entry

    frame_results: list[dict[str, Any]] = []
    saved_paths: dict[str, tuple[Path, Path]] = {}

    for spec in TEST_FRAMES:
        fid = spec["id"]
        scene_path = film_dir / spec["scene"]
        frame_dir = out_dir / fid
        frame_dir.mkdir(parents=True, exist_ok=True)

        main_png = frame_dir / f"f_{spec['frame']:05d}.png"
        main_exr = frame_dir / f"f_{spec['frame']:05d}.exr" if caps.has_linear_flag else None

        print(f"[measure] {fid}: warm-up + {args.repeats} alone runs...", flush=True)
        samples = measure_frame_warm_alone(
            rendom_exe=rendom_exe,
            scene_path=scene_path,
            time_path=time_path,
            at=spec["at"],
            quality=args.quality,
            out_png=main_png,
            linear_exr=main_exr,
            repeats=args.repeats,
            warmup=args.warmup,
            max_turn_secs=args.max_turn_secs,
            work_dir=frame_dir,
            film_lock=film_lock,
            card_py=card_py,
            use_card_lock=not args.no_card_lock,
        )
        if int(samples[0]["frame"]) != int(spec["frame"]):
            raise RuntimeError(
                f"{fid}: expected frame {spec['frame']} at {spec['at']}, got {samples[0]['frame']}"
            )
        timing = summarize_timings(samples)

        # Render right neighbour (frame + 1) via card.py use.
        nb_png = frame_dir / f"f_{spec['neighbor']:05d}.png"
        nb_exr = frame_dir / f"f_{spec['neighbor']:05d}.exr" if caps.has_linear_flag else None
        print(f"[measure] {fid}: rendering right neighbour {spec['neighbor']}f...", flush=True)
        nb_cmd = build_frame_cmd(
            rendom_exe=rendom_exe,
            scene_path=scene_path,
            time_path=time_path,
            at=f"{spec['neighbor']}f",
            quality=args.quality,
            out_png=nb_png,
            linear_exr=nb_exr,
        )
        run_rendom_on_card("use", nb_cmd, film_lock, card_py, not args.no_card_lock)
        saved_paths[fid] = (main_png, nb_png)

        # Load images and compute error against 1,024-sample references + neighbour change.
        cand_srgb, _, cand_srgb_sha = metrics.load_srgb_image(main_png)
        nb_srgb, _, _ = metrics.load_srgb_image(nb_png)
        cand_lin, nb_lin = None, None
        if main_exr is not None and main_exr.is_file():
            cand_lin, _, _ = metrics.load_linear_exr(main_exr)
        if nb_exr is not None and nb_exr.is_file():
            nb_lin, _, _ = metrics.load_linear_exr(nb_exr)

        ref_main_srgb = None
        ref_nb_srgb = None
        ref_main_lin = None
        ref_nb_lin = None
        error_vs_ref: dict[str, Any] = {}
        crop_path_str: str | None = None

        if refs_dir is not None and (fid, "main") in ref_index:
            ref_m = ref_index[(fid, "main")]
            ref_main_srgb, _, _ = metrics.load_srgb_image(refs_dir / ref_m["png"])
            srgb_cmp = metrics.compare_arrays(cand_srgb, ref_main_srgb)
            error_vs_ref["srgb"] = srgb_cmp
            crop_out = out_dir / "crops" / f"{fid}_worst_200pct.png"
            metrics.save_worst_crop_sheet(
                ref_main_srgb,
                cand_srgb,
                srgb_cmp["worst_patch"],
                crop_out,
                title=f"{args.label} {fid}",
                left_label="REF 1024",
                mid_label=args.label,
            )
            crop_path_str = str(crop_out)
            if cand_lin is not None and ref_m.get("exr"):
                ref_exr_path = refs_dir / ref_m["exr"]
                if ref_exr_path.is_file():
                    ref_main_lin, _, _ = metrics.load_linear_exr(ref_exr_path)
                    error_vs_ref["linear"] = metrics.compare_arrays(cand_lin, ref_main_lin)

        if refs_dir is not None and (fid, "neighbor") in ref_index:
            ref_n = ref_index[(fid, "neighbor")]
            ref_nb_srgb, _, _ = metrics.load_srgb_image(refs_dir / ref_n["png"])
            if ref_n.get("exr") and (refs_dir / ref_n["exr"]).is_file():
                ref_nb_lin, _, _ = metrics.load_linear_exr(refs_dir / ref_n["exr"])

        neighbor_change: dict[str, Any] = {
            "srgb": metrics.compare_temporal_neighbors(cand_srgb, nb_srgb, ref_main_srgb, ref_nb_srgb)
        }
        if cand_lin is not None and nb_lin is not None:
            neighbor_change["linear"] = metrics.compare_temporal_neighbors(
                cand_lin, nb_lin, ref_main_lin, ref_nb_lin
            )

        frame_results.append(
            {
                "id": fid,
                "scene": spec["scene"],
                "at": spec["at"],
                "frame": int(spec["frame"]),
                "neighbor": int(spec["neighbor"]),
                "samples_reported": int(samples[0]["samples"]),
                "size": samples[0]["size"],
                "pixel_sha256": cand_srgb_sha,
                "png_path": str(main_png),
                "exr_path": str(main_exr) if (main_exr and main_exr.is_file()) else None,
                "worst_crop_path": crop_path_str,
                "timing": timing,
                "error_vs_ref": error_vs_ref,
                "neighbor_change": neighbor_change,
            }
        )

    # Determinism checks: alone vs in a row vs coarse order vs after a resume.
    determinism_results: list[dict[str, Any]] = []
    if not args.skip_determinism:
        det_specs = (
            list(TEST_FRAMES)
            if args.det_frames == "all"
            else [s for s in TEST_FRAMES if s["id"] in set(args.det_frames.split(","))]
        )
        for spec in det_specs:
            fid = spec["id"]
            print(f"[measure] determinism check on {fid} (alone/row/coarse/resume)...", flush=True)
            main_png, nb_png = saved_paths[fid]
            det = run_determinism_check(
                rendom_exe=rendom_exe,
                film_dir=film_dir,
                spec=spec,
                alone_png=main_png,
                alone_neighbor_png=nb_png,
                work_dir=out_dir,
                film_lock=film_lock,
                card_py=card_py,
                use_card_lock=not args.no_card_lock,
            )
            determinism_results.append(det)

    smi_after = capture_nvidia_smi()
    sum_med = sum(float(f["timing"]["gpu_ms_median"]) for f in frame_results)

    baking_info = None
    if args.bake_ms is not None or args.bake_dir is not None:
        bake_bytes = 0
        if args.bake_dir and Path(args.bake_dir).exists():
            for p in Path(args.bake_dir).rglob("*"):
                if p.is_file():
                    bake_bytes += p.stat().st_size
        baking_info = {
            "bake_ms": args.bake_ms,
            "bake_bytes": bake_bytes,
            "bake_mb": round(bake_bytes / (1024.0 * 1024.0), 3),
        }

    result: dict[str, Any] = {
        "schema": "rendom.bench.result/1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "rendom_exe": str(rendom_exe),
        "film_dir": str(film_dir),
        "refs_dir": str(refs_dir) if refs_dir else None,
        "quality": args.quality,
        "repeats": int(args.repeats),
        "warmup": int(args.warmup),
        "has_linear_exr": caps.has_linear_flag,
        "sum_gpu_ms_median": sum_med,
        "frames": frame_results,
        "determinism": determinism_results,
        "baking": baking_info,
        "nvidia_smi_before": smi_before,
        "nvidia_smi_after": smi_after,
    }

    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        result["baseline_path"] = str(Path(args.baseline).resolve())
        result["verdict"] = evaluate_verdict(result, baseline)

    res_json = out_dir / "result.json"
    res_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    md = format_markdown_report(result)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"[measure] saved {res_json}", flush=True)

    if result.get("verdict") and not result["verdict"]["passed"]:
        return 2
    if any(not d.get("passed", False) for d in determinism_results):
        return 2
    return 0


def cmd_repeatability(args: argparse.Namespace) -> int:
    """Compare two measurement JSONs of the same build and verify all medians agree within tolerance."""
    a = json.loads(Path(args.run_a).read_text(encoding="utf-8"))
    b = json.loads(Path(args.run_b).read_text(encoding="utf-8"))
    b_map = {f["id"]: f for f in b["frames"]}
    max_rel = 0.0
    lines = ["| Frame | Run A gpu_ms | Run B gpu_ms | Diff % | Status |", "|---|---|---|---|---|"]
    ok = True
    for fa in a["frames"]:
        fid = fa["id"]
        fb = b_map[fid]
        ma = float(fa["timing"]["gpu_ms_median"])
        mb = float(fb["timing"]["gpu_ms_median"])
        rel = abs(mb - ma) / max(ma, mb, 1e-9) * 100.0
        max_rel = max(max_rel, rel)
        passed = rel <= args.max_pct
        if not passed:
            ok = False
        lines.append(f"| {fid} | {ma:.2f} | {mb:.2f} | {rel:.2f}% | {'PASS' if passed else 'FAIL'} |")
    sum_a = float(a["sum_gpu_ms_median"])
    sum_b = float(b["sum_gpu_ms_median"])
    sum_rel = abs(sum_b - sum_a) / max(sum_a, sum_b, 1e-9) * 100.0
    lines.append(f"| **SUM** | **{sum_a:.2f}** | **{sum_b:.2f}** | **{sum_rel:.2f}%** | **{'PASS' if sum_rel <= args.max_pct else 'FAIL'}** |")
    print("\n".join(lines))
    return 0 if (ok and sum_rel <= args.max_pct) else 2


def cmd_break_test(args: argparse.Namespace) -> int:
    """Run adversarial break-test frames from another film, which is only read."""
    film_lock = Path(args.film_lock)
    check_film_not_rendering(film_lock)

    cand_exe = Path(args.rendom).resolve()
    base_exe = Path(args.baseline_exe).resolve() if args.baseline_exe else None
    film_dir = Path(args.other_film).resolve()
    out_dir = Path(args.out_dir).resolve()
    base_cache_dir = Path(args.baseline_dir).resolve() if args.baseline_dir else (out_dir / "baseline")
    card_py = Path(args.card_py).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cache_dir.mkdir(parents=True, exist_ok=True)

    cand_caps = detect_capabilities(cand_exe)
    base_caps = detect_capabilities(base_exe) if base_exe else Capabilities(False, False, None, [])
    time_path = film_dir / "time.json"

    selected = list(ADVERSARIAL_FRAMES)
    if args.only:
        wanted = set(args.only.split(","))
        selected = [f for f in selected if f["id"] in wanted or f["category"] in wanted]

    rows: list[dict[str, Any]] = []
    for spec in selected:
        aid = spec["id"]
        scene_path = film_dir / spec["scene"]
        if not scene_path.is_file():
            continue

        b_png = base_cache_dir / f"{aid}.png"
        b_exr = base_cache_dir / f"{aid}.exr"
        b_meta = base_cache_dir / f"{aid}.json"
        if not b_png.is_file():
            if base_exe is None:
                raise RuntimeError(f"Missing cached baseline {b_png} and no --baseline-exe supplied")
            cmd = build_frame_cmd(
                base_exe,
                scene_path,
                time_path,
                spec["at"],
                args.quality,
                b_png,
                linear_exr=b_exr if base_caps.has_linear_flag else None,
            )
            print(f"[break] baseline {aid}...", flush=True)
            env = run_rendom_on_card("use", cmd, film_lock, card_py, not args.no_card_lock)
            b_meta.write_text(json.dumps(env["data"], indent=2), encoding="utf-8")

        c_png = out_dir / "cand" / f"{aid}.png"
        c_exr = out_dir / "cand" / f"{aid}.exr" if cand_caps.has_linear_flag else None
        c_png.parent.mkdir(parents=True, exist_ok=True)
        cmd = build_frame_cmd(
            cand_exe,
            scene_path,
            time_path,
            spec["at"],
            args.quality,
            c_png,
            linear_exr=c_exr,
        )
        print(f"[break] candidate {aid}...", flush=True)
        c_env = run_rendom_on_card("use", cmd, film_lock, card_py, not args.no_card_lock)
        c_data = c_env["data"]
        b_data = json.loads(b_meta.read_text(encoding="utf-8")) if b_meta.is_file() else {}

        b_arr, _, _ = metrics.load_srgb_image(b_png)
        c_arr, _, _ = metrics.load_srgb_image(c_png)
        srgb_cmp = metrics.compare_arrays(c_arr, b_arr)
        lin_cmp = None
        if c_exr and c_exr.is_file() and b_exr.is_file():
            b_lin, _, _ = metrics.load_linear_exr(b_exr)
            c_lin, _, _ = metrics.load_linear_exr(c_exr)
            lin_cmp = metrics.compare_arrays(c_lin, b_lin)

        crop_out = out_dir / "crops" / f"{aid}_worst_200pct.png"
        metrics.save_worst_crop_sheet(
            b_arr,
            c_arr,
            srgb_cmp["worst_patch"],
            crop_out,
            title=f"{args.label} {aid}",
            left_label="BASELINE",
            mid_label=args.label,
        )
        b_ms = float(b_data.get("gpu_ms", 0.0))
        c_ms = float(c_data.get("gpu_ms", 0.0))
        ms_delta_pct = ((c_ms - b_ms) / b_ms * 100.0) if b_ms > 0 else None
        rows.append(
            {
                "id": aid,
                "category": spec["category"],
                "scene": spec["scene"],
                "at": spec["at"],
                "frame": int(c_data["frame"]),
                "base_gpu_ms": b_ms,
                "cand_gpu_ms": c_ms,
                "gpu_ms_delta_pct": ms_delta_pct,
                "srgb_diff": srgb_cmp,
                "linear_diff": lin_cmp,
                "crop_path": str(crop_out),
            }
        )

    out_json = out_dir / "break_result.json"
    out_json.write_text(json.dumps({"label": args.label, "frames": rows}, indent=2), encoding="utf-8")
    print("| Adversarial frame | Category | Base ms | Cand ms (delta) | sRGB RMS | Max abs | Worst patch | Crop |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        dp = f"{r['gpu_ms_delta_pct']:+.1f}%" if r["gpu_ms_delta_pct"] is not None else "n/a"
        wp = r["srgb_diff"]["worst_patch"]
        print(
            f"| {r['id']} ({r['frame']}f) | {r['category']} | {r['base_gpu_ms']:.1f} | "
            f"{r['cand_gpu_ms']:.1f} ({dp}) | {r['srgb_diff']['rms']:.6f} | "
            f"{r['srgb_diff']['max_abs']:.5f} | ({wp['center_x_pct']}%, {wp['center_y_pct']}%) | `{r['crop_path']}` |"
        )
    return 0


def cmd_measure_memory(args: argparse.Namespace) -> int:
    """Measure a memory round (REMEMBER side): first frame (cold) vs later frames (reading memory).

    Follows Lovelace's rule: never flatter a memory by repeating the same frame 5 times.
    Instead measures:
      1. First frame alone (`--range Nf..=Nf --memory on`, nothing to read, writes memory).
      2. A consecutive run (`--range Nf..=(N+K)f --memory on`, 1 cold + K later frames),
         recording `later_ms = (gpu_ms_seq - gpu_ms_first) / K` and `remembered.{frames,samples,bytes}`.
      3. Parity run (`--range Nf..=(N+K)f --memory off`) checking bit-identical output on every frame.
    """
    film_lock = Path(args.film_lock)
    check_film_not_rendering(film_lock)

    rendom_exe = Path(args.rendom).resolve()
    film_dir = Path(args.film_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    card_py = Path(args.card_py).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    smi_before = capture_nvidia_smi()
    time_path = film_dir / "time.json"
    later_count = int(args.later_frames)
    rows: list[dict[str, Any]] = []

    for spec in TEST_FRAMES:
        fid = spec["id"]
        scene_path = film_dir / spec["scene"]
        frame = int(spec["frame"])
        end_frame = frame + later_count
        fdir = out_dir / fid
        if fdir.exists():
            shutil.rmtree(fdir)
        fdir.mkdir(parents=True, exist_ok=True)

        # 1. Cold first frame (1 frame with --memory on): nothing to read, writes memory.
        cold_runs: list[float] = []
        for r in range(args.repeats):
            c_out = fdir / f"cold_r{r}"
            c_job = fdir / f"cold_job_r{r}"
            cmd_cold = [
                str(rendom_exe),
                "render",
                args.quality,
                "--scene",
                str(scene_path),
                "--time",
                str(time_path),
                "--range",
                f"{frame}f..={frame}f",
                "--out",
                str(c_out),
                "--job",
                str(c_job),
                "--memory",
                "on",
                "--json",
            ]
            env = run_rendom_on_card("alone", cmd_cold, film_lock, card_py, not args.no_card_lock)
            cold_runs.append(float(env["data"]["gpu_ms"]))
        cold_med = float(statistics.median(cold_runs))

        # 2. Sequence of 1 cold + later_count later frames (--memory on) in one process.
        seq_runs: list[float] = []
        seq_remembered: dict[str, Any] = {}
        seq_on_out = fdir / "seq_on_r0"
        for r in range(args.repeats):
            s_out = fdir / f"seq_on_r{r}"
            s_job = fdir / f"seq_on_job_r{r}"
            cmd_seq = [
                str(rendom_exe),
                "render",
                args.quality,
                "--scene",
                str(scene_path),
                "--time",
                str(time_path),
                "--range",
                f"{frame}f..={end_frame}f",
                "--out",
                str(s_out),
                "--job",
                str(s_job),
                "--memory",
                "on",
                "--json",
            ]
            env = run_rendom_on_card("alone", cmd_seq, film_lock, card_py, not args.no_card_lock)
            seq_runs.append(float(env["data"]["gpu_ms"]))
            seq_remembered = env["data"].get("remembered", {})
        seq_med = float(statistics.median(seq_runs))
        later_ms = (seq_med - cold_med) / float(later_count)

        # 3. Reference parity with --memory off (via card.py use) and bit-identical check.
        off_out = fdir / "seq_off"
        off_job = fdir / "seq_off_job"
        cmd_off = [
            str(rendom_exe),
            "render",
            args.quality,
            "--scene",
            str(scene_path),
            "--time",
            str(time_path),
            "--range",
            f"{frame}f..={end_frame}f",
            "--out",
            str(off_out),
            "--job",
            str(off_job),
            "--memory",
            "off",
            "--json",
        ]
        off_env = run_rendom_on_card("use", cmd_off, film_lock, card_py, not args.no_card_lock)
        off_gpu_ms_per_frame = float(off_env["data"]["gpu_ms"]) / float(later_count + 1)

        parity_ok = True
        parity_details: list[dict[str, Any]] = []
        for idx in range(frame, end_frame + 1):
            p_on = seq_on_out / f"f_{idx:05d}.png"
            p_off = off_out / f"f_{idx:05d}.png"
            _, raw_on, _ = metrics.load_srgb_image(p_on)
            _, raw_off, _ = metrics.load_srgb_image(p_off)
            cmp_bit = metrics.compare_raw_bit_identical(raw_on, raw_off)
            if not cmp_bit["identical"]:
                parity_ok = False
            parity_details.append({"frame": idx, **cmp_bit})

        rows.append(
            {
                "id": fid,
                "frame": frame,
                "later_count": later_count,
                "first_gpu_ms_median": cold_med,
                "first_gpu_ms_runs": cold_runs,
                "seq_gpu_ms_median": seq_med,
                "later_gpu_ms_avg": later_ms,
                "memory_off_avg_ms_rough": off_gpu_ms_per_frame,
                "remembered": seq_remembered,
                "memory_on_vs_off_bit_identical": parity_ok,
                "parity_details": parity_details,
            }
        )

    smi_after = capture_nvidia_smi()
    payload = {
        "schema": "rendom.bench.memory/1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "rendom_exe": str(rendom_exe),
        "quality": args.quality,
        "frames": rows,
        "nvidia_smi_before": smi_before,
        "nvidia_smi_after": smi_after,
    }
    out_json = out_dir / "memory_result.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("| Frame | First (cold) ms | Later (avg of N) ms | Remembered (frames / samples / MB) | on==off bit-same |")
    print("|---|---|---|---|---|")
    for r in rows:
        rem = r["remembered"]
        rem_mb = float(rem.get("bytes", 0)) / (1024.0 * 1024.0)
        print(
            f"| {r['id']} ({r['frame']}f) | {r['first_gpu_ms_median']:.1f} | {r['later_gpu_ms_avg']:.1f} | "
            f"{rem.get('frames', 0)}f / {rem.get('samples', 0)}s / {rem_mb:.0f} MB | {r['memory_on_vs_off_bit_identical']} |"
        )
    print(f"[measure-memory] saved {out_json}", flush=True)
    return 0 if all(r["memory_on_vs_off_bit_identical"] for r in rows) else 2


def cmd_format_round(args: argparse.Namespace) -> int:
    """Format one Markdown table row for docs/measurements.md from a result.json."""
    res = json.loads(Path(args.result_json).read_text(encoding="utf-8"))
    fmap = {f["id"]: f for f in res["frames"]}
    b3_10 = fmap["beat03_10s"]["timing"]["gpu_ms_median"]
    b3_137 = fmap["beat03_13_7s"]["timing"]["gpu_ms_median"]
    b6 = fmap["beat06b_31s"]["timing"]["gpu_ms_median"]
    b12 = fmap["beat12_66s"]["timing"]["gpu_ms_median"]
    total = float(res["sum_gpu_ms_median"])

    v = res.get("verdict")
    gain_str = f"{v['gain_pct']:+.1f}%" if v else "baseline"
    verdict_str = v["verdict"] if v else "BASELINE"

    max_srgb = max(
        (f.get("error_vs_ref", {}).get("srgb", {}).get("rms", 0.0) for f in res["frames"]),
        default=0.0,
    )
    max_lin = max(
        (f.get("error_vs_ref", {}).get("linear", {}).get("rms", 0.0) for f in res["frames"]),
        default=0.0,
    )
    max_nb = max(
        (f.get("neighbor_change", {}).get("srgb", {}).get("neighbor_rms", 0.0) for f in res["frames"]),
        default=0.0,
    )
    det_list = res.get("determinism", [])
    det_str = "yes" if (det_list and all(d.get("passed") for d in det_list)) else ("n/a" if not det_list else "**NO**")

    bake = res.get("baking")
    if bake and bake.get("bake_ms") is not None:
        pb = v.get("bake_payback_frames") if v else None
        bake_str = f"{bake['bake_ms']:.0f}ms / {bake.get('bake_mb', 0):.1f}MB / {pb}f"
    else:
        bake_str = "-"

    note = args.notes
    if not note and v and v.get("reasons"):
        note = "; ".join(v["reasons"])
    note = note or "-"

    row = (
        f"| {args.round} | {args.side} | `{args.commit}` | {args.idea} | "
        f"{b3_10:.1f} | {b3_137:.1f} | {b6:.1f} | {b12:.1f} | **{total:.1f}** ({gain_str}) | "
        f"{max_srgb:.5f} / {max_lin:.5f} | {max_nb:.5f} | {det_str} | {bake_str} | {verdict_str} | {note} |"
    )
    print(row)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Argus judge benchmark harness for RENDOM.")
    sub = p.add_subparsers(dest="cmd", required=True)

    # refs
    pr = sub.add_parser("refs", help="Generate 1,024-sample references outside the repo.")
    pr.add_argument("--rendom", required=True, help="Path to built rendom.exe")
    pr.add_argument("--film-dir", default=str(DEFAULT_BENCH_FILM))
    pr.add_argument("--refs-dir", default=str(DEFAULT_REFS_DIR))
    pr.add_argument("--quality", default="final")
    pr.add_argument("--samples", type=int, default=1024)
    pr.add_argument("--resume", action="store_true", help="Skip already-rendered reference files")
    pr.add_argument("--card-py", default=str(DEFAULT_CARD_PY))
    pr.add_argument("--film-lock", default=str(DEFAULT_FILM_LOCK))
    pr.add_argument("--no-card-lock", action="store_true", help="Bypass card.py (for mock tests only)")
    pr.set_defaults(func=cmd_refs)

    # measure
    pm = sub.add_parser("measure", help="Measure rendom.exe on the 4 frozen test frames.")
    pm.add_argument("--rendom", required=True, help="Path to built rendom.exe")
    pm.add_argument("--out-dir", required=True, help="Output directory (keep outside repository)")
    pm.add_argument("--label", default="candidate")
    pm.add_argument("--film-dir", default=str(DEFAULT_BENCH_FILM))
    pm.add_argument("--refs-dir", default=str(DEFAULT_REFS_DIR))
    pm.add_argument("--baseline", default=None, help="Path to baseline result.json for verdict")
    pm.add_argument("--quality", default="final")
    pm.add_argument("--repeats", type=int, default=5)
    pm.add_argument("--warmup", type=int, default=1)
    pm.add_argument("--max-turn-secs", type=float, default=52.0)
    pm.add_argument("--det-frames", default="beat03_13_7s", help="Comma-separated frame IDs or 'all'")
    pm.add_argument("--skip-determinism", action="store_true")
    pm.add_argument("--bake-ms", type=float, default=None)
    pm.add_argument("--bake-dir", default=None)
    pm.add_argument("--card-py", default=str(DEFAULT_CARD_PY))
    pm.add_argument("--film-lock", default=str(DEFAULT_FILM_LOCK))
    pm.add_argument("--no-card-lock", action="store_true", help="Bypass card.py (for mock tests only)")
    pm.set_defaults(func=cmd_measure)

    # repeatability
    prep = sub.add_parser("repeatability", help="Check two runs of the same build agree within 3%.")
    prep.add_argument("run_a")
    prep.add_argument("run_b")
    prep.add_argument("--max-pct", type=float, default=3.0)
    prep.set_defaults(func=cmd_repeatability)

    # break-test
    pb = sub.add_parser("break-test", help="Run adversarial break-test frames on another film, which is only read.")
    pb.add_argument("--rendom", required=True, help="Path to candidate rendom.exe")
    pb.add_argument("--baseline-exe", default=None, help="Path to baseline rendom.exe (if baseline-dir not cached)")
    pb.add_argument("--baseline-dir", default=None, help="Cached baseline adversarial renders dir")
    pb.add_argument("--out-dir", required=True, help="Output directory for candidate renders and crops")
    pb.add_argument("--label", default="candidate")
    pb.add_argument("--other-film", default=str(DEFAULT_OTHER_FILM))
    pb.add_argument("--quality", default="final")
    pb.add_argument("--only", default=None, help="Comma-separated adversarial IDs or categories")
    pb.add_argument("--card-py", default=str(DEFAULT_CARD_PY))
    pb.add_argument("--film-lock", default=str(DEFAULT_FILM_LOCK))
    pb.add_argument("--no-card-lock", action="store_true")
    pb.set_defaults(func=cmd_break_test)

    # measure-memory
    pmm = sub.add_parser("measure-memory", help="Measure cold first frame vs later remembered frames (REMEMBER side).")
    pmm.add_argument("--rendom", required=True)
    pmm.add_argument("--out-dir", required=True)
    pmm.add_argument("--label", default="memory_round")
    pmm.add_argument("--film-dir", default=str(DEFAULT_BENCH_FILM))
    pmm.add_argument("--quality", default="final")
    pmm.add_argument("--repeats", type=int, default=3)
    pmm.add_argument("--later-frames", type=int, default=5)
    pmm.add_argument("--card-py", default=str(DEFAULT_CARD_PY))
    pmm.add_argument("--film-lock", default=str(DEFAULT_FILM_LOCK))
    pmm.add_argument("--no-card-lock", action="store_true")
    pmm.set_defaults(func=cmd_measure_memory)

    # format-round
    pfr = sub.add_parser("format-round", help="Format a docs/measurements.md table row from result.json.")
    pfr.add_argument("result_json")
    pfr.add_argument("--round", required=True)
    pfr.add_argument("--side", default="main")
    pfr.add_argument("--commit", required=True)
    pfr.add_argument("--idea", default="baseline")
    pfr.add_argument("--notes", default="")
    pfr.set_defaults(func=cmd_format_round)

    # internal _turn
    pt = sub.add_parser("_turn", help=argparse.SUPPRESS)
    pt.add_argument("--rendom", required=True)
    pt.add_argument("--scene", required=True)
    pt.add_argument("--time", required=True)
    pt.add_argument("--at", required=True)
    pt.add_argument("--quality", required=True)
    pt.add_argument("--out-png", required=True)
    pt.add_argument("--linear-exr", default=None)
    pt.add_argument("--save-linear", action="store_true")
    pt.add_argument("--repeats", type=int, required=True)
    pt.add_argument("--warmup", type=int, required=True)
    pt.add_argument("--max-turn-secs", type=float, required=True)
    pt.add_argument("--turn-json", required=True)
    pt.add_argument("--film-lock", required=True)
    pt.set_defaults(func=_cmd_turn)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except FilmRenderingError as exc:
        print(f"BLOCKED (film-renders.txt): {exc}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
