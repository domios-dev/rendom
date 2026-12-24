"""CPU-only unit tests for tools/bench/bench.py and tools/bench/metrics.py.

Verifies:
  1. Film-render guard (refuses to run when film-renders.txt exists).
  2. Exact 16-bit PNG & float32 EXR loading (BGR->RGB) and RMS / worst-patch math.
  3. 200% zoomed worst-place crop sheet generation.
  4. Median-of-5, spread, and pass-share aggregation.
  5. Verdict logic catches every RULES.md violation and deliberate fault:
     - one sample less (higher RMS error)
     - a shadow left out (localized high error)
     - noise from the frame before (determinism + neighbour change failure)
     - single-frame >3% slowdown even when 4-frame sum improves
"""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import bench  # noqa: E402
import metrics  # noqa: E402


def _write_png16(path: Path, rgb_u16: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), rgb_u16[..., ::-1])
    assert ok, f"failed to write {path}"


def _write_exr32(path: Path, rgb_f32: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), rgb_f32[..., ::-1])
    assert ok, f"failed to write {path}"


class TestMetrics(unittest.TestCase):
    def test_png16_and_exr_rms_and_worst_patch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            h, w = 240, 240
            ref_u16 = np.full((h, w, 3), 20000, dtype=np.uint16)
            cand_u16 = ref_u16.copy()
            # Deliberate localized fault (e.g. shadow left out) in bottom-right 40x40 block.
            cand_u16[180:220, 160:200, :] = 40000

            p_ref = d / "ref.png"
            p_cand = d / "cand.png"
            _write_png16(p_ref, ref_u16)
            _write_png16(p_cand, cand_u16)

            a_ref, raw_ref, sha_ref = metrics.load_srgb_image(p_ref)
            a_cand, raw_cand, sha_cand = metrics.load_srgb_image(p_cand)
            self.assertNotEqual(sha_ref, sha_cand)

            cmp_res = metrics.compare_arrays(a_cand, a_ref, patch_size=60)
            self.assertGreater(cmp_res["rms"], 0.01)
            wp = cmp_res["worst_patch"]
            # Worst patch must cover the bright fault around (180, 200).
            self.assertLessEqual(wp["x0"], 160)
            self.assertGreaterEqual(wp["x0"] + wp["size"], 200)
            self.assertLessEqual(wp["y0"], 180)
            self.assertGreaterEqual(wp["y0"] + wp["size"], 220)

            crop = d / "crop.png"
            metrics.save_worst_crop_sheet(a_ref, a_cand, wp, crop, title="fault", zoom=2)
            self.assertTrue(crop.is_file())

            # EXR roundtrip with HDR values > 1.0
            ref_lin = np.full((32, 32, 3), [0.2, 1.5, 4.0], dtype=np.float32)
            cand_lin = ref_lin.copy()
            cand_lin[:, :, 0] += 0.1
            _write_exr32(d / "ref.exr", ref_lin)
            _write_exr32(d / "cand.exr", cand_lin)
            l_ref, _, _ = metrics.load_linear_exr(d / "ref.exr")
            l_cand, _, _ = metrics.load_linear_exr(d / "cand.exr")
            l_cmp = metrics.compare_arrays(l_cand, l_ref, patch_size=16)
            expected_rms = float(np.sqrt((0.1**2) / 3.0))
            self.assertAlmostEqual(l_cmp["rms"], expected_rms, places=5)

    def test_bit_identical_detection(self) -> None:
        a = np.zeros((16, 16, 3), dtype=np.uint16)
        b = a.copy()
        self.assertTrue(metrics.compare_raw_bit_identical(a, b)["identical"])
        b[3, 4, 1] = 1
        res = metrics.compare_raw_bit_identical(a, b)
        self.assertFalse(res["identical"])
        self.assertEqual(res["differing_pixels"], 1)
        self.assertEqual(res["max_channel_delta"], 1.0)


class TestBenchRules(unittest.TestCase):
    def test_film_renders_lock_blocks_measurement(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock = Path(td) / "film-renders.txt"
            lock.write_text("film rendering now", encoding="utf-8")
            with self.assertRaises(bench.FilmRenderingError):
                bench.check_film_not_rendering(lock)
            rc = bench.main(
                [
                    "measure",
                    "--rendom",
                    "nonexistent.exe",
                    "--out-dir",
                    str(Path(td) / "out"),
                    "--film-lock",
                    str(lock),
                ]
            )
            self.assertEqual(rc, 4)

    def test_summarize_timings_and_pass_shares(self) -> None:
        samples = [
            {"gpu_ms": 100.0, "wall_ms": 120.0, "passes": [{"name": "trace", "ms": 70.0, "runs": 32}, {"name": "air", "ms": 30.0, "runs": 32}]},
            {"gpu_ms": 102.0, "wall_ms": 122.0, "passes": [{"name": "trace", "ms": 71.0, "runs": 32}, {"name": "air", "ms": 31.0, "runs": 32}]},
            {"gpu_ms": 98.0, "wall_ms": 118.0, "passes": [{"name": "trace", "ms": 68.0, "runs": 32}, {"name": "air", "ms": 30.0, "runs": 32}]},
            {"gpu_ms": 101.0, "wall_ms": 121.0, "passes": [{"name": "trace", "ms": 70.5, "runs": 32}, {"name": "air", "ms": 30.5, "runs": 32}]},
            {"gpu_ms": 99.0, "wall_ms": 119.0, "passes": [{"name": "trace", "ms": 69.5, "runs": 32}, {"name": "air", "ms": 29.5, "runs": 32}]},
        ]
        s = bench.summarize_timings(samples)
        self.assertAlmostEqual(s["gpu_ms_median"], 100.0)
        self.assertAlmostEqual(s["gpu_ms_spread_ms"], 4.0)
        self.assertAlmostEqual(s["gpu_ms_spread_pct"], 4.0)
        self.assertAlmostEqual(s["passes"][0]["share_pct"], 70.0)
        self.assertAlmostEqual(s["passes"][1]["share_pct"], 30.0)

    def _make_result(
        self,
        ms_list: list[float],
        srgb_rms: float = 0.010,
        lin_rms: float = 0.020,
        nb_srgb: float = 0.050,
        nb_lin: float = 0.080,
        det_ok: bool = True,
    ) -> dict:
        frames = []
        for spec, ms in zip(bench.TEST_FRAMES, ms_list):
            frames.append(
                {
                    "id": spec["id"],
                    "frame": spec["frame"],
                    "timing": {"gpu_ms_median": ms, "gpu_ms_min": ms, "gpu_ms_max": ms, "gpu_ms_spread_pct": 0.0, "passes": []},
                    "error_vs_ref": {
                        "srgb": {"rms": srgb_rms, "worst_patch": {"center_x_pct": 50.0, "center_y_pct": 50.0, "patch_rms": srgb_rms}},
                        "linear": {"rms": lin_rms},
                    },
                    "neighbor_change": {
                        "srgb": {"neighbor_rms": nb_srgb},
                        "linear": {"neighbor_rms": nb_lin},
                    },
                }
            )
        return {
            "label": "test",
            "rendom_exe": "rendom.exe",
            "quality": "final",
            "sum_gpu_ms_median": sum(ms_list),
            "frames": frames,
            "determinism": [{"frame_id": "beat03_13_7s", "frame": 329, "passed": det_ok}],
        }

    def test_verdict_catches_all_rule_violations(self) -> None:
        base = self._make_result([100.0, 100.0, 100.0, 100.0])

        # Legitimate win: faster sum, no frame slower, equal error, bit-identical.
        good = self._make_result([90.0, 95.0, 92.0, 98.0])
        v_good = bench.evaluate_verdict(good, base)
        self.assertTrue(v_good["passed"], v_good)

        # Single frame >3% slower even though sum is faster -> FAIL.
        slow_one = self._make_result([60.0, 104.0, 60.0, 60.0])
        v_slow = bench.evaluate_verdict(slow_one, base)
        self.assertFalse(v_slow["passed"])
        self.assertTrue(any("slower" in r for r in v_slow["reasons"]))

        # Deliberate fault 1: one sample less -> higher RMS vs 1024-ref -> FAIL.
        less_sample = self._make_result([95.0, 95.0, 95.0, 95.0], srgb_rms=0.0102)
        v_sample = bench.evaluate_verdict(less_sample, base)
        self.assertFalse(v_sample["passed"])
        self.assertTrue(any("sRGB RMS worse" in r for r in v_sample["reasons"]))

        # Deliberate fault 2: shadow left out -> linear & sRGB RMS worse -> FAIL.
        no_shadow = self._make_result([80.0, 80.0, 80.0, 80.0], lin_rms=0.050)
        v_shadow = bench.evaluate_verdict(no_shadow, base)
        self.assertFalse(v_shadow["passed"])
        self.assertTrue(any("linear RMS worse" in r for r in v_shadow["reasons"]))

        # Deliberate fault 3: noise from frame before -> determinism fails & neighbour change rises -> FAIL.
        prev_noise = self._make_result([90.0, 90.0, 90.0, 90.0], nb_srgb=0.055, det_ok=False)
        v_noise = bench.evaluate_verdict(prev_noise, base)
        self.assertFalse(v_noise["passed"])
        self.assertTrue(any("determinism" in r for r in v_noise["reasons"]))
        self.assertTrue(any("neighbour sRGB" in r for r in v_noise["reasons"]))


MOCK_RENDOM_SCRIPT = r'''
import json, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
import numpy as np

args = sys.argv[1:]
mode = os.environ.get("MOCK_FAULT", "clean")

if args[:2] == ["help", "frame"]:
    print(json.dumps({
        "ok": True,
        "command": "help frame",
        "data": {
            "args": [
                {"name": "--scene"}, {"name": "--at"}, {"name": "--quality"},
                {"name": "--samples"}, {"name": "--out"}, {"name": "--linear"},
            ]
        },
        "next": [],
    }))
    raise SystemExit(0)

if args[:3] == ["guide", "list", "qualities"]:
    print(json.dumps({
        "ok": True,
        "command": "guide list qualities",
        "data": {"items": [{"name": "final", "samples": 32, "size": [64, 64], "file": "png16_small"}]},
        "next": [],
    }))
    raise SystemExit(0)

def parse_flags(rest):
    out = {}
    i = 0
    while i < len(rest):
        if rest[i] == "--json":
            i += 1
        elif rest[i].startswith("--"):
            out[rest[i]] = rest[i + 1]
            i += 2
        else:
            i += 1
    return out

def resolve_frame(at_str):
    if at_str.endswith("f"):
        return int(at_str[:-1])
    sec = float(at_str)
    return {"10.0": 240, "13.7": 329, "31.0": 744, "66.0": 1584}.get(at_str, int(round(sec * 24)))

def render_pixels(frame_idx, samples, prev_frame_drawn):
    h, w = 64, 64
    rng_base = np.random.default_rng(1000 + frame_idx)
    # True 1024-ref signal: smooth gradient + frame-dependent shift.
    y = np.linspace(0.1, 0.7, h, dtype=np.float64)[:, None]
    x = np.linspace(0.1, 0.7, w, dtype=np.float64)[None, :]
    shift = (frame_idx % 10) * 0.01
    ch_r, ch_g, ch_b = np.broadcast_arrays(x + shift, y, 0.5 * (x + y))
    true_lin = np.stack([ch_r, ch_g, ch_b], axis=-1)
    # Monte Carlo noise scales as 1/sqrt(samples).
    if samples < 1024:
        noise = rng_base.normal(0.0, 0.16 / np.sqrt(samples), size=(h, w, 3))
        lin = np.clip(true_lin + noise, 0.0, 4.0)
    else:
        lin = true_lin.copy()

    if mode == "shadow_left_out" and samples < 1024:
        lin[20:44, 20:44, :] += 0.35
    if mode == "noise_from_prev_frame" and prev_frame_drawn is not None and samples < 1024:
        rng_prev = np.random.default_rng(9999 + prev_frame_drawn)
        lin = np.clip(lin + rng_prev.normal(0.0, 0.05, size=(h, w, 3)), 0.0, 4.0)

    srgb = np.clip(np.power(np.clip(lin, 0.0, 1.0), 1.0 / 2.2), 0.0, 1.0)
    u16 = np.round(srgb * 65535.0).astype(np.uint16)
    f32 = lin.astype(np.float32)
    return u16, f32

def write_out(u16, f32, out_png, linear_exr):
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), u16[..., ::-1])
    if linear_exr is not None:
        linear_exr.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(linear_exr), f32[..., ::-1])

if args[0] == "frame":
    fl = parse_flags(args[1:])
    frame_idx = resolve_frame(fl["--at"])
    samples = int(fl.get("--samples", "32"))
    if mode == "one_sample_less" and "--samples" not in fl:
        samples = 31
    u16, f32 = render_pixels(frame_idx, samples, None)
    write_out(u16, f32, Path(fl["--out"]), Path(fl["--linear"]) if "--linear" in fl else None)
    base_ms = {240: 100.0, 329: 150.0, 744: 120.0, 1584: 200.0}.get(frame_idx, 110.0)
    if mode != "clean":
        base_ms *= 0.85
    print(json.dumps({
        "ok": True,
        "command": "frame",
        "data": {
            "file": fl["--out"],
            "frame": frame_idx,
            "tick": frame_idx * 2000,
            "samples": samples,
            "size": [64, 64],
            "gpu_ms": base_ms,
            "wall_ms": base_ms + 5.0,
            "passes": [
                {"name": "trace", "ms": base_ms * 0.6, "runs": samples},
                {"name": "air", "ms": base_ms * 0.25, "runs": samples},
                {"name": "light", "ms": base_ms * 0.15, "runs": samples},
            ],
        },
        "next": [],
    }))
    raise SystemExit(0)

if args[0] == "render":
    fl = parse_flags(args[2:])
    a_s, b_s = fl["--range"].split("..=")
    a, b = resolve_frame(a_s), resolve_frame(b_s)
    out_dir = Path(fl["--out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    order = fl.get("--order", "sequential")
    frames = list(range(a, b + 1))
    if order == "coarse" and len(frames) >= 3:
        frames = [frames[0], frames[-1], frames[len(frames)//2]] + [f for f in frames if f not in (frames[0], frames[-1], frames[len(frames)//2])]
    samples = 31 if mode == "one_sample_less" else 32
    drawn = 0
    prev = None
    for f in frames:
        p = out_dir / f"f_{f:05d}.png"
        if p.is_file():
            continue
        u16, f32 = render_pixels(f, samples, prev)
        write_out(u16, f32, p, None)
        prev = f
        drawn += 1
    print(json.dumps({
        "ok": True,
        "command": "render final",
        "data": {"drawn_by_this_worker": drawn, "gpu_ms": drawn * 100.0},
        "next": [],
    }))
    raise SystemExit(0)

raise SystemExit(2)
'''


class TestEndToEndMockPipeline(unittest.TestCase):
    def test_full_pipeline_refs_measure_repeatability_and_three_deliberate_faults(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mock_py = root / "mock_rendom.py"
            mock_py.write_text(MOCK_RENDOM_SCRIPT, encoding="utf-8")
            shim = root / "mock_rendom.cmd"
            shim.write_text(f'@echo off\r\n"{sys.executable}" -B "{mock_py}" %*\r\n', encoding="utf-8")

            film_dir = root / "film"
            film_dir.mkdir()
            for name in ("beat03.scene.json", "beat06b.scene.json", "beat12.scene.json", "time.json"):
                (film_dir / name).write_text("{}", encoding="utf-8")

            refs_dir = root / "refs"
            lock_path = root / "no-film-renders.txt"

            old_fault = os.environ.get("MOCK_FAULT")
            try:
                os.environ["MOCK_FAULT"] = "clean"
                # 1. Generate 1,024-sample refs.
                rc = bench.main(
                    [
                        "refs",
                        "--rendom", str(shim),
                        "--film-dir", str(film_dir),
                        "--refs-dir", str(refs_dir),
                        "--film-lock", str(lock_path),
                        "--no-card-lock",
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue((refs_dir / "manifest.json").is_file())

                # 2. Run measure TWICE on clean build and verify repeatability within 3%.
                run1 = root / "run1"
                run2 = root / "run2"
                for out_d, lbl in ((run1, "main_r1"), (run2, "main_r2")):
                    rc = bench.main(
                        [
                            "measure",
                            "--rendom", str(shim),
                            "--out-dir", str(out_d),
                            "--label", lbl,
                            "--film-dir", str(film_dir),
                            "--refs-dir", str(refs_dir),
                            "--repeats", "5",
                            "--warmup", "1",
                            "--film-lock", str(lock_path),
                            "--no-card-lock",
                        ]
                    )
                    self.assertEqual(rc, 0)
                rc_rep = bench.main(["repeatability", str(run1 / "result.json"), str(run2 / "result.json")])
                self.assertEqual(rc_rep, 0)

                # 3. Verify all three deliberate faults are caught (exit code 2).
                for fault, expected_substr in (
                    ("one_sample_less", "RMS worse"),
                    ("shadow_left_out", "RMS worse"),
                    ("noise_from_prev_frame", "determinism failed"),
                ):
                    os.environ["MOCK_FAULT"] = fault
                    f_out = root / f"fault_{fault}"
                    rc_f = bench.main(
                        [
                            "measure",
                            "--rendom", str(shim),
                            "--out-dir", str(f_out),
                            "--label", fault,
                            "--film-dir", str(film_dir),
                            "--refs-dir", str(refs_dir),
                            "--baseline", str(run1 / "result.json"),
                            "--repeats", "5",
                            "--warmup", "1",
                            "--film-lock", str(lock_path),
                            "--no-card-lock",
                        ]
                    )
                    self.assertEqual(rc_f, 2, f"Fault {fault} was NOT caught!")
                    res = json.loads((f_out / "result.json").read_text(encoding="utf-8"))
                    reasons_joined = " | ".join(res["verdict"]["reasons"])
                    self.assertIn(expected_substr, reasons_joined, f"{fault}: {reasons_joined}")
            finally:
                if old_fault is None:
                    os.environ.pop("MOCK_FAULT", None)
                else:
                    os.environ["MOCK_FAULT"] = old_fault


if __name__ == "__main__":
    unittest.main()
