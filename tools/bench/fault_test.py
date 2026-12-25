"""Verify that tools/bench/bench.py catches real deliberate faults in compiled rendom.exe builds.

Builds three faulty rendom.exe binaries in a temporary detached worktree (never modifying
the caller's checkout), runs `bench.py measure --baseline ...` on each, and requires every
single fault to be caught (exit code 2):
  1. one_sample_less: `final` quality uses 31 samples instead of 32 (higher RMS vs 1,024 ref).
  2. shadow_left_out: key/rim shadow rays forced lit in `light.slang` (large RMS error).
  3. noise_from_prev_frame: Renderer carries `last_frame` state so sequential/coarse frames
     differ from alone frames (bit-identical determinism fails).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench  # noqa: E402
import build_round  # noqa: E402

DEFAULT_FAULT_WT = Path("C:/Developer/art-engine-refs/bench/wt-fault")
DEFAULT_FAULT_TARGET = Path("C:/Developer/art-engine-refs/bench/wt-fault-target")


def replace_exact(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise RuntimeError(f"Expected snippet not found in {path}:\n{old}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def apply_fault_one_sample_less(wt: Path) -> None:
    replace_exact(
        wt / "crates/rendom-render/src/quality.rs",
        '"final" => ([1080, 1920], 32, FileFormat::Png16Small),',
        '"final" => ([1080, 1920], 31, FileFormat::Png16Small),',
    )


def apply_fault_shadow_left_out(wt: Path) -> None:
    replace_exact(
        wt / "crates/rendom-look/slang/light.slang",
        "float lit = a.farthest > 0.0 ? float(free[first + far_places[i]]) : 0.0;",
        "float lit = a.farthest > 0.0 ? 1.0 : 0.0;",
    )


def apply_fault_noise_from_prev_frame(wt: Path) -> None:
    frame_rs = wt / "crates/rendom-render/src/frame.rs"
    replace_exact(
        frame_rs,
        "    shaders: Vec<(String, Digest)>,\n}",
        "    shaders: Vec<(String, Digest)>,\n    last_frame: Option<u32>,\n}",
    )
    replace_exact(
        frame_rs,
        "            shaders: shaders.files(),\n        })",
        "            shaders: shaders.files(),\n            last_frame: None,\n        })",
    )
    replace_exact(
        frame_rs,
        "        for sample in 0..self.quality.samples {\n"
        "            let tick = sample_tick(open, length, sample);\n"
        "            let state = state_at(scene, &time.strikes, tick)?;\n"
        "            let moment = Moment {\n"
        "                film: self.film,\n"
        "                state: &state,\n"
        "                tick: card_tick(tick)?,\n"
        "                frame,\n"
        "                sample,\n"
        "                size: self.quality.size,\n"
        "            };",
        "        let noisy_frame = match self.last_frame {\n"
        "            Some(prev) => frame ^ prev.wrapping_mul(17).wrapping_add(1),\n"
        "            None => frame,\n"
        "        };\n"
        "        self.last_frame = Some(frame);\n"
        "        for sample in 0..self.quality.samples {\n"
        "            let tick = sample_tick(open, length, sample);\n"
        "            let state = state_at(scene, &time.strikes, tick)?;\n"
        "            let moment = Moment {\n"
        "                film: self.film,\n"
        "                state: &state,\n"
        "                tick: card_tick(tick)?,\n"
        "                frame: noisy_frame,\n"
        "                sample,\n"
        "                size: self.quality.size,\n"
        "            };",
    )


FAULTS = (
    ("one_sample_less", apply_fault_one_sample_less, "RMS worse"),
    ("shadow_left_out", apply_fault_shadow_left_out, "RMS worse"),
    ("noise_from_prev_frame", apply_fault_noise_from_prev_frame, "determinism failed"),
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run real deliberate-fault checks against tools/bench/bench.py.")
    p.add_argument("--baseline", required=True, help="Baseline result.json from clean main")
    p.add_argument("--refs-dir", default=str(bench.DEFAULT_REFS_DIR))
    p.add_argument("--out-dir", required=True, help="Output dir outside repo for fault runs")
    p.add_argument("--commit", default="HEAD", help="Clean base commit to inject faults onto")
    p.add_argument("--repo", default=".")
    p.add_argument("--worktree", default=str(DEFAULT_FAULT_WT))
    p.add_argument("--target-dir", default=str(DEFAULT_FAULT_TARGET))
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--film-lock", default=str(bench.DEFAULT_FILM_LOCK))
    p.add_argument("--keep-worktree", action="store_true")
    args = p.parse_args(argv)

    film_lock = Path(args.film_lock)
    bench.check_film_not_rendering(film_lock)

    repo = Path(args.repo).resolve()
    wt = Path(args.worktree).resolve()
    target_dir = Path(args.target_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: list[dict[str, Any]] = []
    all_caught = True
    try:
        for name, apply_fn, expected_substr in FAULTS:
            bench.check_film_not_rendering(film_lock)
            print(f"\n=== Deliberate fault: {name} ===", flush=True)
            build_round.prepare_worktree(repo, wt, args.commit, merge_main=False)
            apply_fn(wt)
            exe = build_round.build_rendom(wt, target_dir)

            f_out = out_dir / name
            rc = bench.main(
                [
                    "measure",
                    "--rendom",
                    str(exe),
                    "--out-dir",
                    str(f_out),
                    "--label",
                    f"fault_{name}",
                    "--refs-dir",
                    str(args.refs_dir),
                    "--baseline",
                    str(args.baseline),
                    "--repeats",
                    str(args.repeats),
                    "--warmup",
                    str(args.warmup),
                    "--film-lock",
                    str(film_lock),
                ]
            )
            res = json.loads((f_out / "result.json").read_text(encoding="utf-8"))
            reasons = res.get("verdict", {}).get("reasons", [])
            caught = rc == 2 and any(expected_substr in r for r in reasons)
            if not caught:
                all_caught = False
            summary.append(
                {
                    "fault": name,
                    "exit_code": rc,
                    "caught": caught,
                    "expected_reason": expected_substr,
                    "reasons": reasons,
                    "result_json": str(f_out / "result.json"),
                }
            )
    finally:
        if not args.keep_worktree and wt.exists():
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(wt)],
                cwd=str(repo),
                check=False,
            )

    report_path = out_dir / "fault_report.json"
    report_path.write_text(
        json.dumps({"all_caught": all_caught, "faults": summary}, indent=2),
        encoding="utf-8",
    )
    print("\n=== Deliberate fault summary ===")
    for item in summary:
        print(f"- {item['fault']}: caught={item['caught']} (rc={item['exit_code']}) reasons={item['reasons']}")
    return 0 if all_caught else 2


if __name__ == "__main__":
    raise SystemExit(main())
