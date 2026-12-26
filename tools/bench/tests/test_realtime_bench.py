"""CPU-only unit tests for tools/bench/realtime_bench.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import realtime_bench as rb  # noqa: E402


SAMPLE_SCENE = {
    "schema": "rendom.scene/1",
    "name": "sample",
    "frame": [1080, 1920],
    "objects": [
        {"name": "bg", "build": {"kind": "pieces", "table": {"file": "t.json"}}},
        {"name": "ground", "build": {"kind": "plane"}},
        {"name": "hero", "build": {"kind": "field"}},
        {"name": "statue", "build": {"kind": "field"}},
    ],
    "looks": {
        "key_light": {"kind": "light.key", "values": {"strength": 4.0}},
        "lamp0": {"kind": "light.small", "values": {"strength": 17.0}},
        "night": {"kind": "light.sky", "values": {"low": [0, 0, 0]}},
        "fog": {"kind": "air.fog", "values": {"dense": 0.13, "shafts": 3.0}},
        "hero": {"kind": "material.plain", "values": {"colour": [0.1, 0.1, 0.1]}},
    },
    "tracks": {
        "key_light.strength": [{"at": 0.0, "value": 4.0}],
        "lamp0.strength": [{"at": 0.0, "value": 17.0}],
        "fog.dense": [{"at": 0.0, "value": 0.13}],
        "cr000": [{"at": 0.0, "value": 1.0}],
    },
    "film": {"distance": "shaders/dist.slang", "operators": []},
}


class RealtimeBenchTests(unittest.TestCase):
    def test_make_empty_fields_scene_strips_fields_and_distance(self) -> None:
        out = rb.make_empty_fields_scene(SAMPLE_SCENE)
        names = [o["name"] for o in out["objects"]]
        self.assertEqual(names, ["bg", "ground"])
        self.assertNotIn("distance", out.get("film", {}))
        # Original must remain untouched.
        self.assertEqual(len(SAMPLE_SCENE["objects"]), 4)
        self.assertIn("distance", SAMPLE_SCENE["film"])

    def test_make_no_shadows_scene_zeroes_lights_and_shafts(self) -> None:
        out = rb.make_no_shadows_scene(SAMPLE_SCENE)
        self.assertEqual(out["looks"]["key_light"]["values"]["strength"], 0.0)
        self.assertEqual(out["looks"]["lamp0"]["values"]["strength"], 0.0)
        self.assertEqual(out["looks"]["fog"]["values"]["shafts"], 0.0)
        self.assertNotIn("key_light.strength", out["tracks"])
        self.assertNotIn("lamp0.strength", out["tracks"])
        self.assertIn("cr000", out["tracks"])

    def test_make_no_haze_scene_removes_fog_and_tracks(self) -> None:
        out = rb.make_no_haze_scene(SAMPLE_SCENE)
        self.assertNotIn("fog", out["looks"])
        self.assertNotIn("fog.dense", out["tracks"])
        self.assertIn("key_light", out["looks"])

    def test_parse_frame_range(self) -> None:
        self.assertEqual(rb.parse_frame_range("306f..310f"), [306, 307, 308, 309])
        self.assertEqual(rb.parse_frame_range("306..=308"), [306, 307, 308])

    def test_summarize_samples(self) -> None:
        samples = [
            {"gpu_ms": 100.0, "wall_ms": 500.0, "passes": [{"name": "trace", "ms": 60.0, "runs": 16}]},
            {"gpu_ms": 102.0, "wall_ms": 510.0, "passes": [{"name": "trace", "ms": 61.0, "runs": 16}]},
            {"gpu_ms": 98.0, "wall_ms": 495.0, "passes": [{"name": "trace", "ms": 59.0, "runs": 16}]},
            {"gpu_ms": 101.0, "wall_ms": 505.0, "passes": [{"name": "trace", "ms": 60.5, "runs": 16}]},
            {"gpu_ms": 100.0, "wall_ms": 500.0, "passes": [{"name": "trace", "ms": 60.0, "runs": 16}]},
        ]
        s = rb.summarize_samples(samples)
        self.assertAlmostEqual(s["gpu_ms_median"], 100.0)
        self.assertAlmostEqual(s["gpu_ms_min"], 98.0)
        self.assertAlmostEqual(s["gpu_ms_max"], 102.0)
        self.assertAlmostEqual(s["gpu_ms_spread_pct"], 4.0)
        self.assertEqual(s["passes"][0]["name"], "trace")
        self.assertAlmostEqual(s["passes"][0]["share_pct"], 60.0)

    def test_verify_detects_tampered_frozen_scene(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sc = root / "scene.json"
            sc.write_text(json.dumps(SAMPLE_SCENE), encoding="utf-8")
            tm = root / "time.json"
            tm.write_text('{"rate":[24,1],"end":48000,"strikes":{}}', encoding="utf-8")
            manifest = {
                "scene": str(sc),
                "scene_sha256": "0" * 64,
                "time": str(tm),
                "quality": "final",
                "stills": [],
            }
            mp = root / "manifest.json"
            mp.write_text(json.dumps(manifest), encoding="utf-8")
            rc = rb.main(["verify", "--manifest", str(mp), "--rendom", "rendom.exe", "--out-dir", str(root / "v")])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
