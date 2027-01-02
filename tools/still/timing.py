"""Run 4K ABBA timing turns for the retained line and wet treatments."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from .capture import card_command, capture_command, job_path, layout, output_path, path_options, write_json
from .round2 import make_variant

TRIALS = {"twigs": "sample-weight", "wet": "mean-normal"}
WARM = 2
SAMPLES = 10
VIEW_PACE = 0.25
TURN_LIMIT_MS = 55_000


def nvidia_smi():
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return "nvidia-smi is unavailable.\n"
    return subprocess.check_output([smi], text=True, timeout=10)


def describe(rows):
    measures = {}
    for key in ("gpu_ms", "frame_wall_ms"):
        samples = [row[key] for row in rows]
        measures[key] = {"median": float(np.median(samples)), "p95": float(np.percentile(samples, 95))}
    return measures


def time_view(args, root, view):
    variants = ["fast", TRIALS[view]]
    result = {"view": view, "width": 3840, "height": 2160, "pace": VIEW_PACE,
              "warmup_per_turn": WARM, "card_runner": args.card is not None, "order": [], "rows": []}
    inputs = json.loads((root / "inputs.json").read_text(encoding="utf-8"))
    started = time.perf_counter()
    before = nvidia_smi()
    for turn, variant in enumerate([variants[0], variants[1], variants[1], variants[0]]):
        scene, shader = inputs[variant]
        out = root / f"turn_{turn}"
        out.mkdir(exist_ok=True)
        data, command_wall_ms = capture_command(args, Path(scene), range(WARM + SAMPLES), out,
                                               Path(shader) if shader else None)
        frames = data["frames"]
        if len(frames) != WARM + SAMPLES or any(frame["size"] != [3840, 2160] for frame in frames):
            raise RuntimeError(f"Bad 4K timing batch for {view}, {variant}")
        result["order"].append({"variant": variant, "command_wall_ms": command_wall_ms})
        for i, frame in enumerate(frames):
            result["rows"].append({"variant": variant, "warmup": i < WARM, "frame": frame["frame"],
                                   "gpu_ms": frame["gpu_ms"], "frame_wall_ms": frame["wall_ms"],
                                   "passes": frame["passes"]})
        for png in out.glob("f_*.png"):
            png.unlink()
        if (time.perf_counter() - started) * 1000 > TURN_LIMIT_MS:
            raise RuntimeError(f"The {view} turn exceeded its {TURN_LIMIT_MS / 1000:g} second budget")
    after = nvidia_smi()
    (root / "nvidia-before.txt").write_text(before, encoding="utf-8")
    (root / "nvidia-after.txt").write_text(after, encoding="utf-8")
    result["summary"] = {
        variant: describe([row for row in result["rows"] if row["variant"] == variant and not row["warmup"]])
        for variant in variants
    }
    write_json(root / "turn.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    path_options(parser)
    parser.add_argument("--view", choices=tuple(TRIALS), nargs="+", default=tuple(TRIALS))
    parser.add_argument("--prepare-only", action="store_true", help="Build the timing inputs without acquiring the card")
    parser.add_argument("--turn", choices=tuple(TRIALS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.exe, args.out = args.exe.resolve(strict=True), output_path(args)
    timing = args.out / "timing"
    if args.turn:
        if args.card is not None and os.environ.get("RENDOM_CARD_TURN") != "1":
            parser.error("The guarded timing turn must run under the selected card runner")
        time_view(args, timing / args.turn, args.turn)
        return
    for view in args.view:
        root = timing / view
        inputs = root / "inputs"
        case = job_path(inputs, view, 3840, VIEW_PACE)
        base, _, _, _ = layout(case, 3840, WARM + SAMPLES, view, VIEW_PACE)
        trial = TRIALS[view]
        scene, shader, _ = make_variant(inputs, inputs, view, 3840, VIEW_PACE, trial)
        write_json(root / "inputs.json", {"fast": [str(base), None], trial: [str(scene), str(shader) if shader else None]})
    if args.prepare_only:
        return
    all_views = {}
    for view in args.view:
        cmd = [sys.executable, "-B", "-m", "tools.still.timing", "--exe", str(args.exe),
               "--out", str(args.out), "--turn", view]
        if args.card is not None:
            cmd.extend(["--card", str(args.card.resolve(strict=True))])
        cmd = card_command(args.card, cmd, mode="alone")
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        receipt = {"exit": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
        write_json(timing / view / "card-receipt.json", receipt)
        if proc.returncode or "card.py:" in proc.stderr:
            raise RuntimeError(f"Discarding the {view} timing turn: {receipt}")
        data = json.loads((timing / view / "turn.json").read_text(encoding="utf-8"))
        all_views[view] = {"card_runner": data["card_runner"], "summary": data["summary"]}
        write_json(timing / "summary.json", all_views)
        print(view, json.dumps(all_views[view]), flush=True)


if __name__ == "__main__":
    main()
