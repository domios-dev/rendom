"""Realtime opening benchmark: section-1 breakdown, alternating old-vs-new timing,
per-form formula-vs-model timing, and frozen-picture digest verification.

Lives outside engine crates (`tools/bench/`). Never writes into input scene folders.
Routes timed GPU work through `card.py alone` when `--card-py` is supplied and
records `nvidia-smi` before and after every series.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import metrics  # noqa: E402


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


def parse_rendom_json(stdout: str, stderr: str, cmd: list[str], rc: int) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise RuntimeError(f"rendom exited rc={rc} with empty stdout.\ncmd: {cmd}\nstderr:\n{stderr}")
    try:
        env = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Invalid JSON from rendom (rc={rc}): {exc}\ncmd: {cmd}\nstdout:\n{text[:800]}\nstderr:\n{stderr[:800]}"
        ) from exc
    if rc != 0 or not env.get("ok", False):
        raise RuntimeError(
            f"rendom failed (rc={rc}): {json.dumps(env, indent=2)}\ncmd: {cmd}\nstderr:\n{stderr[:800]}"
        )
    return env


def wrap_card(mode: str, cmd: list[str], card_py: Path | None) -> list[str]:
    if card_py is None:
        return cmd
    return ["py", str(card_py), mode, "--", *cmd]


def run_card_inner(
    mode: str,
    inner_cmd: list[str],
    card_py: Path | None,
    timeout_secs: int = 7500,
) -> subprocess.CompletedProcess[str]:
    wrapped = wrap_card(mode, inner_cmd, card_py)
    while True:
        proc = subprocess.run(
            wrapped,
            capture_output=True,
            text=True,
            timeout=timeout_secs,
            check=False,
        )
        if proc.returncode == 75:
            print(
                "[realtime_bench] card.py returned 75 (film started mid-turn); retrying after clear",
                file=sys.stderr,
                flush=True,
            )
            continue
        return proc


def build_frame_cmd(
    rendom_exe: Path,
    scene: Path,
    time_file: Path,
    at: str,
    quality: str,
    out_png: Path,
    samples: int | None = None,
) -> list[str]:
    cmd = [
        str(rendom_exe),
        "frame",
        "--scene",
        str(scene),
        "--time",
        str(time_file),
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
    return cmd


def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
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
    p95_idx = min(len(sorted_gpu) - 1, max(0, int(math.ceil(0.95 * len(sorted_gpu))) - 1))
    p95 = float(sorted_gpu[p95_idx])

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
        "gpu_ms_p95": p95,
        "wall_ms_runs": wall_vals,
        "wall_ms_median": float(statistics.median(wall_vals)),
        "passes": passes_summary,
    }


def make_empty_fields_scene(scene_doc: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of scene_doc with all field objects and film.distance removed."""
    doc = copy.deepcopy(scene_doc)
    doc["objects"] = [
        o for o in doc.get("objects", []) if o.get("build", {}).get("kind") != "field"
    ]
    if "film" in doc and isinstance(doc["film"], dict):
        doc["film"].pop("distance", None)
        if not doc["film"]:
            doc.pop("film", None)
    return doc


def make_no_shadows_scene(scene_doc: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of scene_doc with all lights and fog shafts zeroed so shadow rays are skipped."""
    doc = copy.deepcopy(scene_doc)
    light_names: set[str] = set()
    for name, look in doc.get("looks", {}).items():
        kind = str(look.get("kind", ""))
        if kind.startswith("light.") and kind != "light.sky":
            light_names.add(name)
            vals = look.setdefault("values", {})
            vals["strength"] = 0.0
        elif kind == "air.fog":
            vals = look.setdefault("values", {})
            vals["shafts"] = 0.0
    tracks = doc.get("tracks", {})
    for name in list(tracks.keys()):
        if any(name == f"{ln}.strength" for ln in light_names) or name.endswith(".shafts"):
            tracks.pop(name, None)
    return doc


def make_no_haze_scene(scene_doc: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of scene_doc with air.fog removed so the air pass is skipped."""
    doc = copy.deepcopy(scene_doc)
    looks = doc.get("looks", {})
    fog_names = [k for k, v in looks.items() if str(v.get("kind", "")) == "air.fog"]
    for k in fog_names:
        looks.pop(k, None)
    tracks = doc.get("tracks", {})
    for tk in list(tracks.keys()):
        if any(tk.startswith(f"{fn}.") for fn in fog_names):
            tracks.pop(tk, None)
    return doc


def stage_variant_dir(src_scene: Path, variant_dir: Path) -> None:
    """Copy sibling shaders/tables/meshes read-only into variant_dir so src_scene's folder is untouched."""
    variant_dir.mkdir(parents=True, exist_ok=True)
    src_dir = src_scene.parent
    for sub in ("shaders", "tables", "meshes"):
        s = src_dir / sub
        d = variant_dir / sub
        if s.is_dir() and not d.exists():
            shutil.copytree(s, d)


def write_variant_scene(
    src_scene: Path,
    variant_dir: Path,
    filename: str,
    doc: dict[str, Any],
) -> Path:
    stage_variant_dir(src_scene, variant_dir)
    out = variant_dir / filename
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return out


def parse_moments(spec: str) -> list[str]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("Empty --moments list")
    return parts


def parse_frame_range(spec: str) -> list[int]:
    """Parse 'A..B' (half-open) or 'A..=B' (inclusive) into frame numbers."""
    s = spec.strip()
    if "..=" in s:
        a, b = s.split("..=", 1)
        lo = int(a.strip().rstrip("f"))
        hi = int(b.strip().rstrip("f"))
        return list(range(lo, hi + 1))
    if ".." in s:
        a, b = s.split("..", 1)
        lo = int(a.strip().rstrip("f"))
        hi = int(b.strip().rstrip("f"))
        return list(range(lo, hi))
    raise ValueError(f"Expected range A..B or A..=B, got: {spec}")


def extract_frame_record(env: dict[str, Any]) -> dict[str, Any]:
    data = env["data"]
    return {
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


def _cmd_interleaved_turn(args: argparse.Namespace) -> int:
    """Internal helper executed inside a single `card.py alone` turn.

    Runs warmup + interleaved pairs/list of scenes for one moment and sample count,
    stopping cleanly before max_turn_secs after at least one full round.
    """
    rendom_exe = Path(args.rendom)
    time_file = Path(args.time)
    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    turn_json = Path(args.turn_json)
    specs: list[dict[str, str]] = json.loads(args.specs_json)

    t0 = time.monotonic()
    warmups_done = 0
    while warmups_done < args.warmup or (time.monotonic() - t0) < args.warmup_secs:
        for spec in specs:
            out_png = out_dir / f"warm_{spec['label']}.png"
            cmd = build_frame_cmd(
                rendom_exe,
                Path(spec["scene"]),
                time_file,
                args.at,
                args.quality,
                out_png,
                samples=args.samples,
            )
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
            parse_rendom_json(proc.stdout, proc.stderr, cmd, proc.returncode)
        warmups_done += 1
        if (time.monotonic() - t0) >= args.max_turn_secs * 0.5:
            break

    meas_t0 = time.monotonic()
    results: dict[str, list[dict[str, Any]]] = {spec["label"]: [] for spec in specs}
    for r in range(args.rounds):
        if r > 0 and (time.monotonic() - t0) >= args.max_turn_secs:
            break
        order = specs if (r % 2 == 0) else list(reversed(specs))
        for spec in order:
            out_png = out_dir / f"meas_{spec['label']}.png"
            cmd = build_frame_cmd(
                rendom_exe,
                Path(spec["scene"]),
                time_file,
                args.at,
                args.quality,
                out_png,
                samples=args.samples,
            )
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
            env = parse_rendom_json(proc.stdout, proc.stderr, cmd, proc.returncode)
            results[spec["label"]].append(extract_frame_record(env))

    payload = {
        "elapsed_secs": time.monotonic() - t0,
        "warmups_done": warmups_done,
        "results": results,
    }
    turn_json.parent.mkdir(parents=True, exist_ok=True)
    turn_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


def measure_interleaved(
    rendom_exe: Path,
    specs: list[dict[str, str]],
    time_file: Path,
    at: str,
    quality: str,
    samples: int,
    repeats: int,
    warmup: int,
    warmup_secs: float,
    max_turn_secs: float,
    work_dir: Path,
    card_py: Path | None,
) -> dict[str, dict[str, Any]]:
    """Measure one or more scenes interleaved on one moment, collecting `repeats` warm samples each."""
    collected: dict[str, list[dict[str, Any]]] = {s["label"]: [] for s in specs}
    turn_idx = 0
    while min(len(v) for v in collected.values()) < repeats:
        remaining = repeats - min(len(v) for v in collected.values())
        turn_json = work_dir / f"turn_{at}_{samples}s_{turn_idx}.json"
        inner = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "_interleaved_turn",
            "--rendom",
            str(rendom_exe),
            "--time",
            str(time_file),
            "--at",
            str(at),
            "--quality",
            quality,
            "--samples",
            str(samples),
            "--rounds",
            str(remaining),
            "--warmup",
            str(warmup),
            "--warmup-secs",
            str(warmup_secs),
            "--max-turn-secs",
            str(max_turn_secs),
            "--work-dir",
            str(work_dir / "tmp_png"),
            "--turn-json",
            str(turn_json),
            "--specs-json",
            json.dumps(specs),
        ]
        proc = run_card_inner("alone", inner, card_py)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Interleaved turn failed (rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        td = json.loads(turn_json.read_text(encoding="utf-8"))
        for label, items in td["results"].items():
            collected[label].extend(items)
        turn_idx += 1

    # Clean up temporary PNGs immediately to preserve disk headroom.
    tmp_png = work_dir / "tmp_png"
    if tmp_png.exists():
        shutil.rmtree(tmp_png, ignore_errors=True)

    return {label: summarize_samples(items[:repeats]) for label, items in collected.items()}


def _cmd_crowding_turn(args: argparse.Namespace) -> int:
    """Internal helper executed inside `card.py alone`: runs N concurrent `rendom frame` processes."""
    rendom_exe = Path(args.rendom)
    scene = Path(args.scene)
    time_file = Path(args.time)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    turn_json = Path(args.turn_json)
    n_procs = int(args.concurrency)

    # Single warmup before launching N parallel workers.
    warm_png = work_dir / "crowd_warm.png"
    wcmd = build_frame_cmd(rendom_exe, scene, time_file, args.at, args.quality, warm_png, samples=args.samples)
    wproc = subprocess.run(wcmd, capture_output=True, text=True, timeout=300, check=False)
    parse_rendom_json(wproc.stdout, wproc.stderr, wcmd, wproc.returncode)

    rounds_out: list[dict[str, Any]] = []
    for r in range(args.rounds):
        cmds = [
            build_frame_cmd(
                rendom_exe,
                scene,
                time_file,
                args.at,
                args.quality,
                work_dir / f"crowd_n{n_procs}_r{r}_p{i}.png",
                samples=args.samples,
            )
            for i in range(n_procs)
        ]
        t0 = time.monotonic()
        procs = [
            subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for c in cmds
        ]
        per_proc: list[dict[str, Any]] = []
        for c, p in zip(cmds, procs):
            stdout, stderr = p.communicate(timeout=300)
            env = parse_rendom_json(stdout, stderr, c, p.returncode)
            per_proc.append(extract_frame_record(env))
        makespan_ms = (time.monotonic() - t0) * 1000.0
        rounds_out.append(
            {
                "round": r,
                "concurrency": n_procs,
                "makespan_ms": makespan_ms,
                "throughput_fps": (n_procs / (makespan_ms / 1000.0)) if makespan_ms > 0 else 0.0,
                "gpu_ms_list": [x["gpu_ms"] for x in per_proc],
                "wall_ms_list": [x["wall_ms"] for x in per_proc],
                "gpu_ms_median": float(statistics.median([x["gpu_ms"] for x in per_proc])),
                "wall_ms_median": float(statistics.median([x["wall_ms"] for x in per_proc])),
            }
        )

    shutil.rmtree(work_dir, ignore_errors=True)
    turn_json.parent.mkdir(parents=True, exist_ok=True)
    turn_json.write_text(json.dumps({"concurrency": n_procs, "rounds": rounds_out}, indent=2), encoding="utf-8")
    return 0


def measure_crowding(
    rendom_exe: Path,
    scene: Path,
    time_file: Path,
    at: str,
    quality: str,
    samples: int,
    concurrencies: list[int],
    rounds: int,
    work_dir: Path,
    card_py: Path | None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in concurrencies:
        turn_json = work_dir / f"crowd_n{n}.json"
        inner = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "_crowding_turn",
            "--rendom",
            str(rendom_exe),
            "--scene",
            str(scene),
            "--time",
            str(time_file),
            "--at",
            str(at),
            "--quality",
            quality,
            "--samples",
            str(samples),
            "--concurrency",
            str(n),
            "--rounds",
            str(rounds),
            "--work-dir",
            str(work_dir / f"tmp_crowd_n{n}"),
            "--turn-json",
            str(turn_json),
        ]
        proc = run_card_inner("alone", inner, card_py)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Crowding turn n={n} failed (rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        data = json.loads(turn_json.read_text(encoding="utf-8"))
        rs = data["rounds"]
        out.append(
            {
                "concurrency": n,
                "rounds": rs,
                "gpu_ms_median": float(statistics.median([r["gpu_ms_median"] for r in rs])),
                "wall_ms_median": float(statistics.median([r["wall_ms_median"] for r in rs])),
                "makespan_ms_median": float(statistics.median([r["makespan_ms"] for r in rs])),
                "throughput_fps_median": float(statistics.median([r["throughput_fps"] for r in rs])),
            }
        )
    return out


def measure_sequence_io(
    rendom_exe: Path,
    scene: Path,
    time_file: Path,
    start_frame: int,
    count_large: int,
    samples: int,
    work_dir: Path,
    card_py: Path | None,
) -> dict[str, Any]:
    """Measure 1 vs N pictures in one `rendom render final` process, separating GPU, loop, startup, and file write."""
    results: dict[str, Any] = {}
    for label, count in (("one", 1), (f"many_{count_large}", count_large)):
        out_dir = work_dir / f"seq_{label}_out"
        job_dir = work_dir / f"seq_{label}_job"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        if job_dir.exists():
            shutil.rmtree(job_dir)
        rng = f"{start_frame}f..{start_frame + count}f"
        cmd = [
            str(rendom_exe),
            "render",
            "final",
            "--scene",
            str(scene),
            "--time",
            str(time_file),
            "--range",
            rng,
            "--samples",
            str(samples),
            "--memory",
            "off",
            "--order",
            "sequential",
            "--out",
            str(out_dir),
            "--job",
            str(job_dir),
            "--json",
        ]
        t0 = time.monotonic()
        proc = run_card_inner("alone", cmd, card_py)
        ext_wall_ms = (time.monotonic() - t0) * 1000.0
        env = parse_rendom_json(proc.stdout, proc.stderr, cmd, proc.returncode)
        d = env["data"]
        pngs = sorted(out_dir.glob("*.png"))
        total_bytes = sum(p.stat().st_size for p in pngs)
        avg_mb = (total_bytes / len(pngs) / (1024 * 1024)) if pngs else 0.0

        # Measure pure CPU PNG16 encode+write cost on one rendered image (no GPU) before deleting scratch PNGs.
        png_bench: dict[str, Any] | None = None
        if label == "one" and pngs:
            _, raw_rgb, _ = metrics.load_srgb_image(pngs[0])
            import cv2

            bgr = raw_rgb[..., ::-1]
            # 1-thread encode-only (no disk) vs encode+write (disk) for 10 frames.
            n_enc = 8
            t_mem0 = time.monotonic()
            for _ in range(n_enc):
                ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                if not ok:
                    raise RuntimeError("cv2.imencode failed")
            enc_1t_ms = (time.monotonic() - t_mem0) * 1000.0 / n_enc

            tmp_write = work_dir / "png_write_bench"
            tmp_write.mkdir(parents=True, exist_ok=True)
            t_disk0 = time.monotonic()
            for i in range(n_enc):
                cv2.imwrite(str(tmp_write / f"w_{i}.png"), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            disk_1t_ms = (time.monotonic() - t_disk0) * 1000.0 / n_enc

            # 4-thread parallel encode+write (matching rendom's 4 writer_workers for Png16Small).
            def _write_one(idx: int) -> None:
                cv2.imwrite(str(tmp_write / f"p_{idx}.png"), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])

            t_par0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                list(ex.map(_write_one, range(16)))
            disk_4t_ms = (time.monotonic() - t_par0) * 1000.0 / 16.0
            shutil.rmtree(tmp_write, ignore_errors=True)
            png_bench = {
                "png_bytes": int(pngs[0].stat().st_size),
                "png_mb": round(pngs[0].stat().st_size / (1024 * 1024), 3),
                "cv2_encode_1t_ms_per_frame": round(enc_1t_ms, 2),
                "cv2_write_1t_ms_per_frame": round(disk_1t_ms, 2),
                "cv2_write_4t_ms_per_frame": round(disk_4t_ms, 2),
            }

        gpu_ms = float(d["gpu_ms"])
        loop_wall_ms = float(d["loop_wall_ms"])
        wall_ms = float(d["wall_ms"])
        gpu_idle_ms = float(d["gpu_idle_ms"])
        results[label] = {
            "count": count,
            "range": rng,
            "samples": samples,
            "gpu_ms_total": gpu_ms,
            "gpu_ms_per_frame": gpu_ms / count,
            "loop_wall_ms_total": loop_wall_ms,
            "loop_wall_ms_per_frame": loop_wall_ms / count,
            "wall_ms_total": wall_ms,
            "wall_ms_per_frame": wall_ms / count,
            "ext_wall_ms_total": ext_wall_ms,
            "startup_plus_flush_ms": wall_ms - loop_wall_ms,
            "gpu_idle_ms": gpu_idle_ms,
            "gpu_idle_share": float(d["gpu_idle_share"]),
            "avg_file_mb": round(avg_mb, 3),
            "total_file_mb": round(total_bytes / (1024 * 1024), 2),
            "passes": d.get("passes", []),
            "stderr_tail": proc.stderr.strip().splitlines()[-8:],
        }
        if png_bench is not None:
            results["png16_probe"] = png_bench

        # Delete large temporary sequence PNGs immediately to preserve C: headroom.
        shutil.rmtree(out_dir, ignore_errors=True)
        shutil.rmtree(job_dir, ignore_errors=True)

    # Estimate startup cost from 1 vs N pictures: wall(N) = startup + N * steady_per_frame.
    one = results["one"]
    many = results[f"many_{count_large}"]
    if count_large > 1:
        steady_wall = (many["wall_ms_total"] - one["wall_ms_total"]) / (count_large - 1)
        est_startup = one["wall_ms_total"] - steady_wall
        results["derived"] = {
            "steady_wall_ms_per_frame": steady_wall,
            "estimated_startup_ms": est_startup,
            "gpu_ms_per_frame_many": many["gpu_ms_per_frame"],
            "loop_wall_ms_per_frame_many": many["loop_wall_ms_per_frame"],
            "io_overhead_ms_per_frame_in_48": steady_wall - many["gpu_ms_per_frame"],
        }
    return results


def sha256_scene_bundle(scene_path: Path) -> dict[str, str]:
    """Compute SHA-256 of scene JSON and any lock/referenced shaders/tables/meshes."""
    digests: dict[str, str] = {scene_path.name: metrics.file_sha256(scene_path)}
    lock_candidates = [
        scene_path.with_name(scene_path.name.replace(".scene.json", ".lock.json")),
    ]
    for lc in lock_candidates:
        if lc.is_file():
            digests[lc.name] = metrics.file_sha256(lc)
    return digests


def cmd_freeze(args: argparse.Namespace) -> int:
    rendom_exe = Path(args.rendom)
    scene = Path(args.scene)
    time_file = Path(args.time)
    out_dir = Path(args.out_dir)
    card_py = Path(args.card_py) if args.card_py else None
    moments = parse_moments(args.moments)
    samples_list = [int(x.strip()) for x in args.samples_list.split(",") if x.strip()]

    out_dir.mkdir(parents=True, exist_ok=True)
    pics_dir = out_dir / "pictures"
    pics_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "schema": "rendom.realtime_freeze/1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "scene": str(scene.resolve()),
        "scene_sha256": metrics.file_sha256(scene),
        "bundle_sha256": sha256_scene_bundle(scene),
        "time": str(time_file.resolve()),
        "time_sha256": metrics.file_sha256(time_file),
        "quality": args.quality,
        "moments": moments,
        "samples_list": samples_list,
        "stills": [],
        "motion": None,
    }

    for sp in samples_list:
        for at in moments:
            safe_at = at.replace(".", "_")
            rel = f"pictures/still_{safe_at}_{sp}s.png"
            out_png = out_dir / rel
            cmd = build_frame_cmd(rendom_exe, scene, time_file, at, args.quality, out_png, samples=sp)
            proc = run_card_inner("use", cmd, card_py)
            env = parse_rendom_json(proc.stdout, proc.stderr, cmd, proc.returncode)
            _, _, px_sha = metrics.load_srgb_image(out_png)
            rec = extract_frame_record(env)
            manifest["stills"].append(
                {
                    "at": at,
                    "frame": rec["frame"],
                    "tick": rec["tick"],
                    "samples": sp,
                    "file": rel,
                    "file_sha256": metrics.file_sha256(out_png),
                    "pixel_sha256": px_sha,
                    "size": rec["size"],
                    "bytes": out_png.stat().st_size,
                }
            )
            print(f"[freeze] {rel} frame={rec['frame']} gpu={rec['gpu_ms']:.1f}ms sha={px_sha[:12]}", flush=True)

    if args.motion_range:
        motion_samples = int(args.motion_samples)
        frames = parse_frame_range(args.motion_range)
        motion_dir = out_dir / f"motion_{motion_samples}s"
        job_dir = out_dir / f"_job_motion_{motion_samples}s"
        if job_dir.exists():
            shutil.rmtree(job_dir)
        rng_arg = f"{frames[0]}f..{frames[-1] + 1}f"
        cmd = [
            str(rendom_exe),
            "render",
            args.quality,
            "--scene",
            str(scene),
            "--time",
            str(time_file),
            "--range",
            rng_arg,
            "--samples",
            str(motion_samples),
            "--memory",
            "off",
            "--order",
            "sequential",
            "--out",
            str(motion_dir),
            "--job",
            str(job_dir),
            "--json",
        ]
        proc = run_card_inner("use", cmd, card_py)
        parse_rendom_json(proc.stdout, proc.stderr, cmd, proc.returncode)
        shutil.rmtree(job_dir, ignore_errors=True)
        motion_entries = []
        for f in frames:
            fp = motion_dir / f"f_{f:05d}.png"
            _, _, px_sha = metrics.load_srgb_image(fp)
            motion_entries.append(
                {
                    "frame": f,
                    "file": f"motion_{motion_samples}s/f_{f:05d}.png",
                    "file_sha256": metrics.file_sha256(fp),
                    "pixel_sha256": px_sha,
                    "bytes": fp.stat().st_size,
                }
            )
        manifest["motion"] = {
            "range": args.motion_range,
            "samples": motion_samples,
            "count": len(motion_entries),
            "frames": motion_entries,
        }
        print(f"[freeze] motion {args.motion_range} ({len(motion_entries)} frames @ {motion_samples}s) done", flush=True)

    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[freeze] wrote {man_path}", flush=True)
    return 0


def cmd_section1(args: argparse.Namespace) -> int:
    rendom_exe = Path(args.rendom)
    scene = Path(args.scene)
    time_file = Path(args.time)
    out_dir = Path(args.out_dir)
    card_py = Path(args.card_py) if args.card_py else None
    moments = parse_moments(args.moments)
    samples_sweep = [int(x.strip()) for x in args.samples_sweep.split(",") if x.strip()]
    ablation_samples = [int(x.strip()) for x in args.ablation_samples.split(",") if x.strip()]
    concurrencies = [int(x.strip()) for x in args.crowding.split(",") if x.strip()]

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    var_dir = work_dir / "variants"

    src_doc = json.loads(scene.read_text(encoding="utf-8"))
    empty_scene = write_variant_scene(scene, var_dir, "empty_fields.scene.json", make_empty_fields_scene(src_doc))
    no_shadows_scene = write_variant_scene(scene, var_dir, "no_shadows.scene.json", make_no_shadows_scene(src_doc))
    no_haze_scene = write_variant_scene(scene, var_dir, "no_haze.scene.json", make_no_haze_scene(src_doc))

    smi_before = capture_nvidia_smi()
    report: dict[str, Any] = {
        "schema": "rendom.realtime_section1/1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "rendom": str(rendom_exe),
        "scene": str(scene.resolve()),
        "scene_sha256": metrics.file_sha256(scene),
        "time": str(time_file.resolve()),
        "quality": args.quality,
        "moments": moments,
        "repeats": args.repeats,
        "nvidia_smi_before": smi_before,
        "samples_sweep": {},
        "repeatability": {},
        "ablations": {},
        "sequence_io": {},
        "crowding": {},
    }

    # 1. Samples sweep: 1, 4, 8, 16, 32 across all 3 moments (median of 5, quiet card).
    for sp in samples_sweep:
        report["samples_sweep"][str(sp)] = {}
        for at in moments:
            print(f"[section1] sweep samples={sp} at={at} ...", flush=True)
            res = measure_interleaved(
                rendom_exe,
                [{"label": "baseline", "scene": str(scene)}],
                time_file,
                at,
                args.quality,
                sp,
                args.repeats,
                args.warmup,
                args.warmup_secs,
                args.max_turn_secs,
                work_dir / f"sweep_{sp}_{at}",
                card_py,
            )
            report["samples_sweep"][str(sp)][at] = res["baseline"]
            print(
                f"  -> med={res['baseline']['gpu_ms_median']:.2f}ms "
                f"(spread {res['baseline']['gpu_ms_spread_pct']:.2f}%)",
                flush=True,
            )

    # 2. Repeatability check on primary sample counts (second independent run, must agree <= 3%).
    for sp in ablation_samples:
        rep_sp: dict[str, Any] = {"moments": {}, "max_diff_pct": 0.0, "passed": True}
        for at in moments:
            print(f"[section1] repeatability run2 samples={sp} at={at} ...", flush=True)
            res = measure_interleaved(
                rendom_exe,
                [{"label": "baseline_r2", "scene": str(scene)}],
                time_file,
                at,
                args.quality,
                sp,
                args.repeats,
                args.warmup,
                args.warmup_secs,
                args.max_turn_secs,
                work_dir / f"rep_{sp}_{at}",
                card_py,
            )
            m1 = report["samples_sweep"][str(sp)][at]["gpu_ms_median"]
            m2 = res["baseline_r2"]["gpu_ms_median"]
            diff_pct = abs(m2 - m1) / m1 * 100.0 if m1 > 0 else 0.0
            rep_sp["moments"][at] = {
                "run1_median_ms": m1,
                "run2_median_ms": m2,
                "diff_pct": diff_pct,
                "run2": res["baseline_r2"],
            }
            rep_sp["max_diff_pct"] = max(rep_sp["max_diff_pct"], diff_pct)
            if diff_pct > 3.0:
                rep_sp["passed"] = False
            print(f"  -> r1={m1:.2f}ms r2={m2:.2f}ms diff={diff_pct:.2f}%", flush=True)
        report["repeatability"][str(sp)] = rep_sp

    # 3. Interleaved ablations: baseline vs empty_fields, no_shadows, no_haze at ablation_samples.
    for sp in ablation_samples:
        report["ablations"][str(sp)] = {}
        for var_name, var_path in (
            ("empty_fields", empty_scene),
            ("no_shadows", no_shadows_scene),
            ("no_haze", no_haze_scene),
        ):
            report["ablations"][str(sp)][var_name] = {}
            for at in moments:
                print(f"[section1] ablation {var_name} samples={sp} at={at} ...", flush=True)
                res = measure_interleaved(
                    rendom_exe,
                    [
                        {"label": "baseline", "scene": str(scene)},
                        {"label": var_name, "scene": str(var_path)},
                    ],
                    time_file,
                    at,
                    args.quality,
                    sp,
                    args.repeats,
                    args.warmup,
                    args.warmup_secs,
                    args.max_turn_secs,
                    work_dir / f"abl_{var_name}_{sp}_{at}",
                    card_py,
                )
                b_ms = res["baseline"]["gpu_ms_median"]
                v_ms = res[var_name]["gpu_ms_median"]
                delta = b_ms - v_ms
                share = (delta / b_ms * 100.0) if b_ms > 0 else 0.0
                report["ablations"][str(sp)][var_name][at] = {
                    "baseline": res["baseline"],
                    "variant": res[var_name],
                    "delta_ms": delta,
                    "delta_share_pct": share,
                }
                print(f"  -> base={b_ms:.2f}ms {var_name}={v_ms:.2f}ms saved={delta:.2f}ms ({share:.1f}%)", flush=True)

    # 4. 1 vs 48 pictures in one process (start, packing, writing, with/without files breakdown).
    if not args.skip_io:
        seq_samples = int(args.io_samples)
        print(f"[section1] sequence I/O: 1 vs {args.io_count} frames @ {seq_samples}s ...", flush=True)
        report["sequence_io"] = measure_sequence_io(
            rendom_exe,
            scene,
            time_file,
            int(args.io_start_frame),
            int(args.io_count),
            seq_samples,
            work_dir / "seq_io",
            card_py,
        )

    # 5. Crowding: 1, 2, 5 programs at once.
    if not args.skip_crowding:
        crowd_at = args.crowding_at or moments[len(moments) // 2]
        crowd_samples = int(args.crowding_samples)
        print(f"[section1] crowding {concurrencies} @ {crowd_at}, {crowd_samples}s ...", flush=True)
        report["crowding"] = {
            "at": crowd_at,
            "samples": crowd_samples,
            "series": measure_crowding(
                rendom_exe,
                scene,
                time_file,
                crowd_at,
                args.quality,
                crowd_samples,
                concurrencies,
                args.crowding_rounds,
                work_dir / "crowding",
                card_py,
            ),
        }

    report["nvidia_smi_after"] = capture_nvidia_smi()

    # Clean up temporary variant copies to save disk space.
    shutil.rmtree(work_dir, ignore_errors=True)

    res_path = out_dir / "section1_result.json"
    res_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path = out_dir / "section1_report.md"
    md_path.write_text(format_section1_md(report), encoding="utf-8")
    print(f"[section1] wrote {res_path} and {md_path}", flush=True)
    return 0


def format_section1_md(r: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Section 1 Baseline Measurements")
    lines.append("")
    lines.append(f"- Quality: `{r['quality']}` | Moments: `{', '.join(r['moments'])}` | Repeats: `{r['repeats']}`")
    lines.append(f"- nvidia-smi before: `{r.get('nvidia_smi_before', {}).get('summary', '')}`")
    lines.append(f"- nvidia-smi after:  `{r.get('nvidia_smi_after', {}).get('summary', '')}`")
    lines.append("")

    # Samples sweep table
    lines.append("## Samples sweep (median GPU ms, min..max, spread %)")
    lines.append("")
    hdr = "| Samples | " + " | ".join(r["moments"]) + " | Mean of 3 |"
    sep = "|---:|" + "|".join(["---:"] * (len(r["moments"]) + 1)) + "|"
    lines.append(hdr)
    lines.append(sep)
    for sp, by_m in r["samples_sweep"].items():
        cells = []
        vals = []
        for m in r["moments"]:
            d = by_m[m]
            vals.append(d["gpu_ms_median"])
            cells.append(f"{d['gpu_ms_median']:.1f} ({d['gpu_ms_min']:.1f}..{d['gpu_ms_max']:.1f}, {d['gpu_ms_spread_pct']:.1f}%)")
        lines.append(f"| {sp} | " + " | ".join(cells) + f" | {statistics.mean(vals):.1f} |")
    lines.append("")

    # Repeatability
    if r.get("repeatability"):
        lines.append("## Repeatability (two runs on baseline, target <= 3%)")
        lines.append("")
        lines.append("| Samples | Moment | Run 1 (ms) | Run 2 (ms) | Diff % | Pass |")
        lines.append("|---:|---|---:|---:|---:|---|")
        for sp, rep in r["repeatability"].items():
            for m, md in rep["moments"].items():
                ok = "PASS" if md["diff_pct"] <= 3.0 else "FAIL"
                lines.append(f"| {sp} | {m} | {md['run1_median_ms']:.2f} | {md['run2_median_ms']:.2f} | {md['diff_pct']:.2f}% | {ok} |")
        lines.append("")

    # Pass breakdown & ablations
    for sp, abls in r.get("ablations", {}).items():
        lines.append(f"## Pass breakdown & ablations ({sp} samples)")
        lines.append("")
        lines.append("| Variant | " + " | ".join(r["moments"]) + " | Mean saved (ms / %) |")
        lines.append("|---|" + "|".join(["---:"] * (len(r["moments"]) + 1)) + "|")
        for vname, by_m in abls.items():
            cells = []
            saved_ms = []
            saved_pct = []
            for m in r["moments"]:
                e = by_m[m]
                saved_ms.append(e["delta_ms"])
                saved_pct.append(e["delta_share_pct"])
                cells.append(f"{e['variant']['gpu_ms_median']:.1f} vs {e['baseline']['gpu_ms_median']:.1f} (-{e['delta_share_pct']:.1f}%)")
            lines.append(
                f"| {vname} | " + " | ".join(cells) + f" | -{statistics.mean(saved_ms):.1f} ms (-{statistics.mean(saved_pct):.1f}%) |"
            )
        lines.append("")

    # Sequence I/O
    if r.get("sequence_io"):
        sio = r["sequence_io"]
        lines.append("## Start, packing and writing (1 vs N pictures)")
        lines.append("")
        lines.append("| Run | Frames | GPU ms/f | Loop wall ms/f | Total wall ms/f | Startup+flush ms | GPU idle % | Avg MB/f |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for k, v in sio.items():
            if not isinstance(v, dict) or "count" not in v:
                continue
            lines.append(
                f"| {k} | {v['count']} | {v['gpu_ms_per_frame']:.1f} | {v['loop_wall_ms_per_frame']:.1f} | "
                f"{v['wall_ms_per_frame']:.1f} | {v['startup_plus_flush_ms']:.1f} | "
                f"{v['gpu_idle_share']*100:.1f}% | {v['avg_file_mb']:.2f} |"
            )
        if "derived" in sio:
            d = sio["derived"]
            lines.append("")
            lines.append(
                f"- Estimated startup: **{d['estimated_startup_ms']:.1f} ms** | "
                f"Steady wall/frame: **{d['steady_wall_ms_per_frame']:.1f} ms** | "
                f"Steady I/O+CPU overhead/frame: **{d['io_overhead_ms_per_frame_in_48']:.1f} ms**"
            )
        if "png16_probe" in sio:
            p = sio["png16_probe"]
            lines.append(
                f"- PNG16 probe ({p['png_mb']:.2f} MB): encode 1t={p['cv2_encode_1t_ms_per_frame']:.1f} ms, "
                f"write 1t={p['cv2_write_1t_ms_per_frame']:.1f} ms, write 4t={p['cv2_write_4t_ms_per_frame']:.1f} ms/frame"
            )
        lines.append("")

    # Crowding
    if r.get("crowding") and r["crowding"].get("series"):
        cr = r["crowding"]
        lines.append(f"## Crowding ({cr['at']}, {cr['samples']} samples)")
        lines.append("")
        lines.append("| Concurrent programs | GPU ms/proc (med) | Wall ms/proc (med) | Makespan (ms) | Throughput (fps) |")
        lines.append("|---:|---:|---:|---:|---:|")
        for row in cr["series"]:
            lines.append(
                f"| {row['concurrency']} | {row['gpu_ms_median']:.1f} | {row['wall_ms_median']:.1f} | "
                f"{row['makespan_ms_median']:.1f} | {row['throughput_fps_median']:.2f} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def save_full_side_by_side(
    left_path: Path,
    right_path: Path,
    out_path: Path,
    left_label: str = "FORMULA (BEFORE)",
    right_label: str = "MODEL (AFTER)",
    diff_gain: float = 10.0,
) -> dict[str, Any]:
    """Create a full-size side-by-side comparison PNG [BEFORE | AFTER | 10x |DIFF|] plus metrics."""
    from PIL import Image, ImageDraw

    left_f, left_raw, left_sha = metrics.load_srgb_image(left_path)
    right_f, right_raw, right_sha = metrics.load_srgb_image(right_path)
    cmp = metrics.compare_arrays(right_f, left_f, patch_size=200)
    bit = metrics.compare_raw_bit_identical(left_raw, right_raw)

    h, w, _ = left_f.shape
    diff_vis = (
        (abs(right_f - left_f) * diff_gain).clip(0.0, 1.0) * 255.0
    ).round().astype("uint8")
    left_u8 = (left_f * 255.0).round().clip(0, 255).astype("uint8")
    right_u8 = (right_f * 255.0).round().clip(0, 255).astype("uint8")

    pad = 8
    header_h = 44
    canvas = Image.new("RGB", (w * 3 + pad * 4, h + header_h + pad * 2), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    hdr = (
        f"RMS={cmp['rms']:.6f} ({cmp['rms']*255:.2f}/255) | "
        f"MAE={cmp['mae']*255:.3f}/255 | p99={cmp['p99_abs']*255:.2f}/255 | "
        f"max={cmp['max_abs']*255:.1f}/255 | worst@({cmp['worst_patch']['center_x_pct']}%,{cmp['worst_patch']['center_y_pct']}%)"
    )
    draw.text((pad, 6), hdr, fill=(235, 235, 240))
    draw.text((pad, 24), left_label, fill=(170, 220, 255))
    draw.text((pad * 2 + w, 24), right_label, fill=(255, 220, 170))
    draw.text((pad * 3 + w * 2, 24), f"{diff_gain:g}x |DIFF|", fill=(255, 160, 160))

    canvas.paste(Image.fromarray(left_u8, "RGB"), (pad, header_h))
    canvas.paste(Image.fromarray(right_u8, "RGB"), (pad * 2 + w, header_h))
    canvas.paste(Image.fromarray(diff_vis, "RGB"), (pad * 3 + w * 2, header_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return {
        "left_pixel_sha256": left_sha,
        "right_pixel_sha256": right_sha,
        "bit_identical": bit,
        "metrics": cmp,
        "sheet": str(out_path),
    }


def cmd_compare(args: argparse.Namespace) -> int:
    """Alternating OLD vs NEW timing (median of 5, 3 moments) + full-size side-by-side comparison."""
    rendom_exe = Path(args.rendom)
    old_scene = Path(args.old_scene)
    new_scene = Path(args.new_scene)
    time_file = Path(args.time)
    out_dir = Path(args.out_dir)
    card_py = Path(args.card_py) if args.card_py else None
    moments = parse_moments(args.moments)
    samples_list = [int(x.strip()) for x in args.samples_list.split(",") if x.strip()]

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    smi_before = capture_nvidia_smi()
    result: dict[str, Any] = {
        "schema": "rendom.realtime_compare/1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "old_scene": str(old_scene.resolve()),
        "old_scene_sha256": metrics.file_sha256(old_scene),
        "new_scene": str(new_scene.resolve()),
        "new_scene_sha256": metrics.file_sha256(new_scene),
        "quality": args.quality,
        "moments": moments,
        "samples_list": samples_list,
        "repeats": args.repeats,
        "nvidia_smi_before": smi_before,
        "timings": {},
        "visuals": [],
    }

    for sp in samples_list:
        result["timings"][str(sp)] = {}
        for at in moments:
            print(f"[compare] alternating old vs new @ {at}, {sp}s ...", flush=True)
            res = measure_interleaved(
                rendom_exe,
                [
                    {"label": "old", "scene": str(old_scene)},
                    {"label": "new", "scene": str(new_scene)},
                ],
                time_file,
                at,
                args.quality,
                sp,
                args.repeats,
                args.warmup,
                args.warmup_secs,
                args.max_turn_secs,
                work_dir / f"cmp_{sp}_{at}",
                card_py,
            )
            o_ms = res["old"]["gpu_ms_median"]
            n_ms = res["new"]["gpu_ms_median"]
            speedup = (o_ms / n_ms) if n_ms > 0 else 0.0
            result["timings"][str(sp)][at] = {
                "old": res["old"],
                "new": res["new"],
                "saved_ms": o_ms - n_ms,
                "speedup": speedup,
            }
            print(f"  -> old={o_ms:.2f}ms new={n_ms:.2f}ms speedup={speedup:.2f}x", flush=True)

    result["nvidia_smi_after"] = capture_nvidia_smi()

    # Draw full-size comparison pairs at primary sample count (first in samples_list).
    vis_sp = int(args.visual_samples or samples_list[0])
    vis_dir = out_dir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    for at in moments:
        safe = at.replace(".", "_")
        old_png = vis_dir / f"old_{safe}_{vis_sp}s.png"
        new_png = vis_dir / f"new_{safe}_{vis_sp}s.png"
        for sc, dst in ((old_scene, old_png), (new_scene, new_png)):
            cmd = build_frame_cmd(rendom_exe, sc, time_file, at, args.quality, dst, samples=vis_sp)
            proc = run_card_inner("use", cmd, card_py)
            parse_rendom_json(proc.stdout, proc.stderr, cmd, proc.returncode)
        sheet_png = vis_dir / f"side_by_side_{safe}_{vis_sp}s.png"
        crop_png = vis_dir / f"worst_crop_{safe}_{vis_sp}s.png"
        v = save_full_side_by_side(old_png, new_png, sheet_png)
        old_f, _, _ = metrics.load_srgb_image(old_png)
        new_f, _, _ = metrics.load_srgb_image(new_png)
        metrics.save_worst_crop_sheet(
            old_f,
            new_f,
            v["metrics"]["worst_patch"],
            crop_png,
            title=f"{at} ({vis_sp}s)",
            left_label="FORMULA",
            mid_label="MODEL",
        )
        v["at"] = at
        v["samples"] = vis_sp
        v["old_png"] = str(old_png)
        v["new_png"] = str(new_png)
        v["worst_crop"] = str(crop_png)
        result["visuals"].append(v)
        print(
            f"[compare] visual {at}: RMS={v['metrics']['rms']*255:.2f}/255 "
            f"p99={v['metrics']['p99_abs']*255:.2f}/255 max={v['metrics']['max_abs']*255:.1f}/255",
            flush=True,
        )

    shutil.rmtree(work_dir, ignore_errors=True)
    res_path = out_dir / "compare_result.json"
    res_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[compare] wrote {res_path}", flush=True)
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """One command to verify frozen digests, redraw candidate (or frozen) scene, and compare against frozen pictures."""
    manifest_path = Path(args.manifest)
    base_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rendom_exe = Path(args.rendom)
    card_py = Path(args.card_py) if args.card_py else None
    cand_scene = Path(args.scene) if args.scene else Path(manifest["scene"])
    time_file = Path(args.time) if args.time else Path(manifest["time"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify frozen scene and frozen picture digests.
    digest_errors: list[str] = []
    frozen_scene = Path(manifest["scene"])
    if not frozen_scene.is_file():
        digest_errors.append(f"Missing frozen scene: {frozen_scene}")
    else:
        got = metrics.file_sha256(frozen_scene)
        if got != manifest["scene_sha256"]:
            digest_errors.append(f"Frozen scene SHA mismatch: got {got}, want {manifest['scene_sha256']}")

    for st in manifest.get("stills", []):
        fp = base_dir / st["file"]
        if not fp.is_file():
            digest_errors.append(f"Missing frozen picture: {fp}")
            continue
        fsha = metrics.file_sha256(fp)
        if fsha != st["file_sha256"]:
            digest_errors.append(f"Frozen picture file SHA mismatch for {st['file']}")
        _, _, psha = metrics.load_srgb_image(fp)
        if psha != st["pixel_sha256"]:
            digest_errors.append(f"Frozen picture pixel SHA mismatch for {st['file']}")

    if digest_errors:
        print("FROZEN DIGEST VERIFICATION FAILED:", file=sys.stderr)
        for e in digest_errors:
            print(f"  - {e}", file=sys.stderr)
        return 2

    print(f"[verify] all {len(manifest.get('stills', []))} frozen picture digests + scene digest OK", flush=True)

    # 2. Redraw candidate scene for every frozen still (filtered by --samples if specified) and compare.
    want_samples = int(args.samples) if args.samples else None
    comparisons = []
    for st in manifest.get("stills", []):
        if want_samples is not None and int(st["samples"]) != want_samples:
            continue
        ref_png = base_dir / st["file"]
        safe = str(st["at"]).replace(".", "_")
        cand_png = out_dir / f"cand_{safe}_{st['samples']}s.png"
        cmd = build_frame_cmd(
            rendom_exe,
            cand_scene,
            time_file,
            str(st["at"]),
            manifest["quality"],
            cand_png,
            samples=int(st["samples"]),
        )
        proc = run_card_inner("use", cmd, card_py)
        env = parse_rendom_json(proc.stdout, proc.stderr, cmd, proc.returncode)
        rec = extract_frame_record(env)
        sheet_png = out_dir / f"compare_{safe}_{st['samples']}s.png"
        crop_png = out_dir / f"worst_{safe}_{st['samples']}s.png"
        v = save_full_side_by_side(ref_png, cand_png, sheet_png, left_label="FROZEN", right_label="CANDIDATE")
        ref_f, _, _ = metrics.load_srgb_image(ref_png)
        cand_f, _, _ = metrics.load_srgb_image(cand_png)
        metrics.save_worst_crop_sheet(
            ref_f,
            cand_f,
            v["metrics"]["worst_patch"],
            crop_png,
            title=f"verify {st['at']} ({st['samples']}s)",
            left_label="FROZEN",
            mid_label="CANDIDATE",
        )
        v["at"] = st["at"]
        v["samples"] = st["samples"]
        v["gpu_ms"] = rec["gpu_ms"]
        v["worst_crop"] = str(crop_png)
        comparisons.append(v)
        print(
            f"[verify] {st['at']} ({st['samples']}s): gpu={rec['gpu_ms']:.1f}ms "
            f"bit_identical={v['bit_identical']['identical']} "
            f"RMS={v['metrics']['rms']*255:.3f}/255 max={v['metrics']['max_abs']*255:.1f}/255",
            flush=True,
        )

    out_json = out_dir / "verify_result.json"
    out_json.write_text(
        json.dumps(
            {
                "manifest": str(manifest_path.resolve()),
                "candidate_scene": str(cand_scene.resolve()),
                "candidate_sha256": metrics.file_sha256(cand_scene),
                "digests_ok": True,
                "comparisons": comparisons,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[verify] wrote {out_json}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Realtime opening benchmark & verification harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    # freeze
    pf = sub.add_parser("freeze", help="Draw and freeze baseline comparison pictures with SHA-256 digests")
    pf.add_argument("--rendom", required=True)
    pf.add_argument("--scene", required=True)
    pf.add_argument("--time", required=True)
    pf.add_argument("--out-dir", required=True)
    pf.add_argument("--moments", required=True, help="Comma-separated moments (e.g. 288f,308f,330f)")
    pf.add_argument("--quality", default="final")
    pf.add_argument("--samples-list", default="16,32")
    pf.add_argument("--motion-range", default="", help="Optional 1s motion range (e.g. 306f..330f)")
    pf.add_argument("--motion-samples", type=int, default=16)
    pf.add_argument("--card-py", default=None)
    pf.set_defaults(func=cmd_freeze)

    # section1
    ps = sub.add_parser("section1", help="Run full Section 1 baseline breakdown on quiet card")
    ps.add_argument("--rendom", required=True)
    ps.add_argument("--scene", required=True)
    ps.add_argument("--time", required=True)
    ps.add_argument("--out-dir", required=True)
    ps.add_argument("--moments", required=True)
    ps.add_argument("--quality", default="final")
    ps.add_argument("--samples-sweep", default="1,4,8,16,32")
    ps.add_argument("--ablation-samples", default="16,32")
    ps.add_argument("--repeats", type=int, default=5)
    ps.add_argument("--warmup", type=int, default=1)
    ps.add_argument("--warmup-secs", type=float, default=3.0)
    ps.add_argument("--max-turn-secs", type=float, default=50.0)
    ps.add_argument("--io-start-frame", type=int, default=288)
    ps.add_argument("--io-count", type=int, default=48)
    ps.add_argument("--io-samples", type=int, default=16)
    ps.add_argument("--skip-io", action="store_true")
    ps.add_argument("--crowding", default="1,2,5")
    ps.add_argument("--crowding-at", default="")
    ps.add_argument("--crowding-samples", type=int, default=16)
    ps.add_argument("--crowding-rounds", type=int, default=2)
    ps.add_argument("--skip-crowding", action="store_true")
    ps.add_argument("--card-py", default=None)
    ps.set_defaults(func=cmd_section1)

    # compare
    pc = sub.add_parser("compare", help="Alternating OLD vs NEW timing and full-size visual comparison")
    pc.add_argument("--rendom", required=True)
    pc.add_argument("--old-scene", required=True)
    pc.add_argument("--new-scene", required=True)
    pc.add_argument("--time", required=True)
    pc.add_argument("--out-dir", required=True)
    pc.add_argument("--moments", required=True)
    pc.add_argument("--quality", default="final")
    pc.add_argument("--samples-list", default="16,32")
    pc.add_argument("--visual-samples", type=int, default=16)
    pc.add_argument("--repeats", type=int, default=5)
    pc.add_argument("--warmup", type=int, default=1)
    pc.add_argument("--warmup-secs", type=float, default=3.0)
    pc.add_argument("--max-turn-secs", type=float, default=50.0)
    pc.add_argument("--card-py", default=None)
    pc.set_defaults(func=cmd_compare)

    # verify
    pv = sub.add_parser("verify", help="Verify frozen digests, redraw and compare in one command")
    pv.add_argument("--manifest", required=True)
    pv.add_argument("--rendom", required=True)
    pv.add_argument("--out-dir", required=True)
    pv.add_argument("--scene", default=None, help="Candidate scene (defaults to frozen scene)")
    pv.add_argument("--time", default=None)
    pv.add_argument("--samples", type=int, default=None)
    pv.add_argument("--card-py", default=None)
    pv.set_defaults(func=cmd_verify)

    # internal _interleaved_turn
    pt = sub.add_parser("_interleaved_turn", help=argparse.SUPPRESS)
    pt.add_argument("--rendom", required=True)
    pt.add_argument("--time", required=True)
    pt.add_argument("--at", required=True)
    pt.add_argument("--quality", required=True)
    pt.add_argument("--samples", type=int, required=True)
    pt.add_argument("--rounds", type=int, required=True)
    pt.add_argument("--warmup", type=int, required=True)
    pt.add_argument("--warmup-secs", type=float, default=3.0)
    pt.add_argument("--max-turn-secs", type=float, required=True)
    pt.add_argument("--work-dir", required=True)
    pt.add_argument("--turn-json", required=True)
    pt.add_argument("--specs-json", required=True)
    pt.set_defaults(func=_cmd_interleaved_turn)

    # internal _crowding_turn
    pcr = sub.add_parser("_crowding_turn", help=argparse.SUPPRESS)
    pcr.add_argument("--rendom", required=True)
    pcr.add_argument("--scene", required=True)
    pcr.add_argument("--time", required=True)
    pcr.add_argument("--at", required=True)
    pcr.add_argument("--quality", required=True)
    pcr.add_argument("--samples", type=int, required=True)
    pcr.add_argument("--concurrency", type=int, required=True)
    pcr.add_argument("--rounds", type=int, required=True)
    pcr.add_argument("--work-dir", required=True)
    pcr.add_argument("--turn-json", required=True)
    pcr.set_defaults(func=_cmd_crowding_turn)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
