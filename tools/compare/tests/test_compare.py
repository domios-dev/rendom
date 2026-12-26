"""Pure-CPU tests for tools/compare/export_scene.py and build_blender.py.

Never renders any frame on CPU or GPU: Blender runs strictly with
`--background --factory-startup` to build .blend files and verify 20 points.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import py_compile
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOLS_DIR = REPO_ROOT / "tools"
COMPARE_DIR = TOOLS_DIR / "compare"
sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(COMPARE_DIR))

import export_scene  # noqa: E402
import measure_tones  # noqa: E402
import rendom_table  # noqa: E402

CLI_BLENDER_PATH: str | None = None


def _find_blender() -> Path | None:
    for cand in (CLI_BLENDER_PATH, os.environ.get("RENDOM_BLENDER"), os.environ.get("BLENDER")):
        if cand and Path(cand).is_file():
            return Path(cand)
    on_path = shutil.which("blender")
    if on_path and Path(on_path).is_file():
        return Path(on_path)
    return None


def _write_two_moment_glb(path: Path) -> None:
    """Writes a valid 2-node glTF binary with asset.extras.rendom.ticks."""
    # Node 0: box [0,1]x[0,1]x[0,2] in RENDOM Z-up; Node 1: taller box [0,1]x[0,1]x[0,3]
    def box_verts(sx: float, sy: float, sz: float) -> tuple[list[list[float]], list[list[float]], list[int]]:
        pos: list[list[float]] = []
        nrm: list[list[float]] = []
        idx: list[int] = []
        for n, verts in export_scene._BOX_FACES:
            base = len(pos)
            for v in verts:
                # Shift from [-0.5, 0.5] to [0, s] so mesh_center != 0 (tests center offset!)
                pos.append([(v[0] + 0.5) * sx, (v[1] + 0.5) * sy, (v[2] + 0.5) * sz])
                nrm.append(n)
            idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
        return pos, nrm, idx

    buf = bytearray()
    views: list[dict] = []
    accessors: list[dict] = []
    meshes: list[dict] = []
    nodes: list[dict] = []

    for m_i, sz in enumerate((2.0, 3.0)):
        pos_r, nrm_r, idx = box_verts(1.0, 1.0, sz)
        pos_g = [export_scene.rendom_to_gltf(p) for p in pos_r]
        nrm_g = [export_scene.rendom_to_gltf(n) for n in nrm_r]

        def add_view(data: bytes, target: int) -> int:
            while len(buf) % 4 != 0:
                buf.append(0)
            off = len(buf)
            buf.extend(data)
            vi = len(views)
            views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data), "target": target})
            return vi

        pb = b"".join(struct.pack("<3f", *p) for p in pos_g)
        nb = b"".join(struct.pack("<3f", *n) for n in nrm_g)
        ib = b"".join(struct.pack("<I", i) for i in idx)
        p_vi = add_view(pb, 34962)
        n_vi = add_view(nb, 34962)
        i_vi = add_view(ib, 34963)
        p_lo = [min(p[c] for p in pos_g) for c in range(3)]
        p_hi = [max(p[c] for p in pos_g) for c in range(3)]
        p_ai = len(accessors)
        accessors.append({"bufferView": p_vi, "componentType": 5126, "count": len(pos_g), "type": "VEC3", "min": p_lo, "max": p_hi})
        n_ai = len(accessors)
        accessors.append({"bufferView": n_vi, "componentType": 5126, "count": len(nrm_g), "type": "VEC3"})
        i_ai = len(accessors)
        accessors.append({"bufferView": i_vi, "componentType": 5125, "count": len(idx), "type": "SCALAR"})
        meshes.append({"name": f"m{m_i}", "primitives": [{"attributes": {"POSITION": p_ai, "NORMAL": n_ai}, "indices": i_ai}]})
        nodes.append({"name": f"moment_{m_i}", "mesh": m_i})

    while len(buf) % 4 != 0:
        buf.append(0)

    doc = {
        "asset": {"version": "2.0", "extras": {"rendom": {"ticks": [0, 300]}}},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": nodes,
        "meshes": meshes,
        "buffers": [{"byteLength": len(buf)}],
        "bufferViews": views,
        "accessors": accessors,
    }
    jb = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    jb += b" " * ((-len(jb)) % 4)
    total = 12 + 8 + len(jb) + 8 + len(buf)
    glb = b"glTF" + struct.pack("<III", 2, total, len(jb)) + b"JSON" + jb + struct.pack("<I", len(buf)) + b"BIN\x00" + bytes(buf)
    path.write_bytes(glb)


def _write_offset_mesh_glb(path: Path) -> None:
    """Writes a static mesh whose local AABB is offset [1..3, -2..2, 0..4] in RENDOM Z-up."""
    pos: list[list[float]] = []
    nrm: list[list[float]] = []
    idx: list[int] = []
    for n, verts in export_scene._BOX_FACES:
        base = len(pos)
        for v in verts:
            pos.append([2.0 + v[0] * 2.0, v[1] * 4.0, 2.0 + v[2] * 4.0])
            nrm.append(n)
        idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    path.write_bytes(export_scene.write_glb_bytes("offset_pillar", pos, nrm, idx))


def _build_synthetic_scene(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _write_offset_mesh_glb(root / "pillar.glb")
    _write_two_moment_glb(root / "growing.glb")

    # Pieces table (.rtab) with vertex colours
    stones_ref = rendom_table.write_table(
        str(root),
        "stones",
        {
            "rest_place": ("vec3", [[-1.0, 0.0, 0.5], [1.0, 0.0, 0.5], [0.0, 1.0, 1.2]]),
            "full_size": ("vec3", [[0.8, 0.8, 1.0], [0.8, 0.8, 1.0], [1.2, 0.6, 0.4]]),
            "rest_turn": ("turn", [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.3826834, 0.9238795], [0.0, 0.0, 0.0, 1.0]]),
            "colour": ("vec3", [[0.8, 0.3, 0.2], [0.3, 0.7, 0.4], [0.4, 0.5, 0.8]]),
        },
        script="test_compare.py",
    )

    # Copies table (.rtab) with 500 instances, 2 variants, scale, turn, and lean
    n_copies = 500
    places = []
    turns = []
    variants = []
    scales = []
    leans = []
    for i in range(n_copies):
        gx = (i % 25) * 0.5 - 6.0
        gy = (i // 25) * 0.5 + 3.0
        places.append([gx, gy, 0.0])
        ang = (i % 12) * math.radians(15.0)
        turns.append([0.0, 0.0, math.sin(0.5 * ang), math.cos(0.5 * ang)])
        variants.append(i % 2)
        scales.append(0.8 + 0.4 * ((i % 5) / 4.0))
        # First 10 copies lean (tests shear transform!), rest upright
        leans.append([0.25, -0.15, 0.0] if i < 10 else [0.0, 0.0, 0.0])
    tufts_ref = rendom_table.write_table(
        str(root),
        "tufts",
        {
            "rest_place": ("vec3", places),
            "rest_turn": ("turn", turns),
            "variant": ("u32", variants),
            "scale": ("f32", scales),
            "lean": ("vec3", leans),
        },
        script="test_compare.py",
    )

    clock = {"rate": [24, 1], "end": 7200, "strikes": {"start": 0}}
    (root / "clock.json").write_text(json.dumps(clock), encoding="utf-8")

    scene = {
        "name": "synthetic_compare",
        "frame": [1080, 1920],
        "shots": [
            {
                "name": "main",
                "from": "0f",
                "to": "4f",
                "camera": [
                    {
                        "at": "0f",
                        "pos": [0.0, -10.0, 4.0],
                        "target": [0.5, 2.0, 1.5],
                        "vfov": 42.0,
                        "shift": [0.08, -0.05],
                        "ease": "line",
                    },
                    {
                        "at": "1f",
                        "pos": [1.0, -9.5, 4.2],
                        "target": [0.5, 2.0, 1.5],
                        "vfov": 42.0,
                        "shift": [0.08, -0.05],
                        "ease": "line",
                    },
                ],
            }
        ],
        "models": {
            "tuft_box": [
                {"name": "stem", "build": {"kind": "solid"}, "at": [0.0, 0.0, 0.5], "size": [0.2, 0.2, 1.0], "look": "grass"},
            ],
            "tuft_mesh": [
                {"name": "blade", "build": {"kind": "mesh", "file": "pillar.glb"}, "at": [0.0, 0.0, 0.6], "size": [0.3, 0.3, 1.2], "look": "grass"},
            ],
        },
        "objects": [
            {"name": "ground", "build": {"kind": "plane"}, "at": [0.0, 0.0, -0.5], "size": [40.0, 40.0, 1.0], "look": "stone"},
            {"name": "pillar", "build": {"kind": "mesh", "file": "pillar.glb"}, "at": [-2.5, 1.5, 2.0], "size": [1.5, 1.5, 4.0], "yaw": 25.0, "look": "stone"},
            {"name": "growing", "build": {"kind": "mesh", "file": "growing.glb", "ticks": [0, 300]}, "at": [2.5, 2.0, 1.5], "size": [1.0, 1.0, 3.0], "look": "painted"},
            {"name": "cube", "build": {"kind": "solid"}, "at": [0.0, 3.0, 1.0], "size": [1.2, 0.8, 2.0], "yaw": 30.0, "look": "lantern", "casts": False},
            {"name": "stones", "build": {"kind": "pieces", "table": stones_ref}, "at": [0.0, 0.0, 0.0], "size": [4.0, 4.0, 2.0], "yaw": 15.0, "look": "stone"},
            {"name": "tufts", "build": {"kind": "copies", "of": ["tuft_box", "tuft_mesh"], "table": tufts_ref}, "at": [0.0, 0.0, 0.0], "size": [20.0, 20.0, 2.0], "look": "grass"},
            {"name": "cloud_field", "build": {"kind": "field", "shape": "cloud.slang"}, "at": [0.0, 8.0, 6.0], "size": [3.0, 3.0, 2.0], "look": "stone"},
        ],
        "looks": {
            "stone": {"kind": "material.matte", "values": {"colour": [0.55, 0.52, 0.48], "roughness": 0.8}},
            "grass": {"kind": "material.matte", "values": {"colour": [0.22, 0.48, 0.18]}},
            "painted": {
                "kind": "material.matte",
                "values": {
                    "colour": [0.7, 0.4, 0.3],
                    "bands": [
                        [0.12, 0.08, 0.14, 0.0],
                        [0.42, 0.24, 0.20, 0.25],
                        [0.85, 0.62, 0.48, 0.68],
                    ],
                },
            },
            "lantern": {"kind": "material.pane", "values": {"colour": [1.0, 0.82, 0.45], "glow": 1.0}},
            "sun": {"kind": "light.key", "lights": "pillar", "values": {"direction": [0.4, -0.5, 0.75], "colour": [1.0, 0.94, 0.84], "strength": 1.6, "size": 3.0}},
            "bulb": {"kind": "light.small", "values": {"place": [0.0, 3.0, 2.5], "colour": [1.0, 0.7, 0.3], "strength": 2.4, "size": 0.12}},
            "spot1": {"kind": "light.spot", "values": {"place": [-4.0, -3.0, 6.0], "target": [0.0, 2.0, 1.0], "colour": [0.7, 0.85, 1.0], "strength": 3.0, "angle": 28.0, "edge": 0.4}},
            "sky": {"kind": "light.sky", "values": {"low": [0.25, 0.30, 0.38], "high": [0.06, 0.10, 0.20], "fill": [0.18, 0.18, 0.18]}},
            "fog": {"kind": "air.fog", "values": {"haze": 0.015, "colour": [0.22, 0.26, 0.32]}},
        },
        "tracks": {
            "sun.strength": [
                {"at": "0f", "value": 1.6, "ease": "line"},
                {"at": "1f", "value": 2.0, "ease": "line"},
            ]
        },
    }
    scene_path = root / "synthetic.scene.json"
    scene_path.write_text(json.dumps(scene, indent=2), encoding="utf-8")
    return scene_path


class CompareExportAndBlenderTest(unittest.TestCase):
    def test_export_and_blender_eevee_and_cycles(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rendom_compare_test_") as tmp:
            tmp_path = Path(tmp)
            scene_path = _build_synthetic_scene(tmp_path / "src")
            out_dir = tmp_path / "export"

            # 1. Run exporter for frames 0..1
            data = export_scene.export_scene(scene_path, out_dir, frames_arg="0..1")
            self.assertEqual(data["schema"], "rendom.compare_export/1")
            self.assertEqual(len(data["frames"]), 2)
            self.assertEqual(len(data["verify_points"]), 20)
            self.assertEqual(len(data["unbaked_fields"]), 1)
            self.assertEqual(data["unbaked_fields"][0]["name"], "cloud_field")

            # Verify split --frames .glb files exist
            growing_obj = next(o for o in data["objects"] if o["name"] == "growing")
            self.assertEqual(growing_obj["kind"], "mesh_sequence")
            self.assertTrue((out_dir / growing_obj["frame_glbs"]["0"]).is_file())
            self.assertTrue((out_dir / growing_obj["frame_glbs"]["1"]).is_file())

            # Verify copies instance files
            tufts_obj = next(o for o in data["objects"] if o["name"] == "tufts")
            self.assertEqual(tufts_obj["instance_count"], 500)
            self.assertTrue((out_dir / tufts_obj["instance_json"]).is_file())
            self.assertTrue((out_dir / tufts_obj["instance_tsv"]).is_file())

            # Verify tones.tsv and explicit bands (marked 'assumed' before render measurement)
            tones_text = (out_dir / "tones.tsv").read_text(encoding="utf-8")
            self.assertIn("painted\tmaterial.matte\tassumed\tflat_tones\tnone\t2\t0.680000", tones_text)
            self.assertIn("lantern\tmaterial.pane\tassumed\tflat_tones\tnone\t0\t0.000000", tones_text)

            # Verify Unreal folder completeness and syntax
            ue_dir = out_dir / "unreal"
            for fname in ("README.md", "actors.tsv", "camera.tsv", "lights.tsv", "tones.tsv", "verify_points.tsv", "build_unreal.py"):
                self.assertTrue((ue_dir / fname).is_file(), f"missing unreal/{fname}")
            py_compile.compile(str(ue_dir / "build_unreal.py"), doraise=True)

            # 2. Build in Blender headless (EEVEE & Cycles, NO RENDER!)
            blender = _find_blender()
            if blender is None:
                self.skipTest("Blender executable not found (pass --blender PATH, set RENDOM_BLENDER/BLENDER, or add blender to PATH)")

            for engine in ("eevee", "cycles"):
                blend_out = tmp_path / f"scene_{engine}.blend"
                verify_out = tmp_path / f"verify_{engine}.json"
                proc = subprocess.run(
                    [
                        str(blender),
                        "--background",
                        "--factory-startup",
                        "--python-exit-code",
                        "1",
                        "--python",
                        str(COMPARE_DIR / "build_blender.py"),
                        "--",
                        "--export",
                        str(out_dir),
                        "--out",
                        str(blend_out),
                        "--engine",
                        engine,
                        "--mode",
                        "flat",
                        "--verify-out",
                        str(verify_out),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"Blender {engine} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
                self.assertTrue(blend_out.is_file())
                vdata = json.loads(verify_out.read_text(encoding="utf-8"))
                self.assertTrue(vdata["ok"], f"{engine} 20-point verify failed: {json.dumps(vdata, indent=2)}")
                self.assertEqual(vdata["total"], 20)
                self.assertLess(vdata["max_world_err_m"], 1e-3)
                self.assertLess(vdata["max_uv_err"], 1e-4)

            # 3. Inspect saved .blend files to prove Cycles/EEVEE node graphs, copy instancing & lean shear!
            inspect_code = r"""
import json, sys, bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
eevee_blend, cycles_blend, out_json = argv

res = {}

# Check EEVEE blend
bpy.ops.wm.open_mainfile(filepath=eevee_blend)
s = bpy.context.scene
res["eevee_engine"] = s.render.engine
painted = bpy.data.materials["painted"]
res["eevee_has_shader_to_rgb"] = any(n.bl_idname == "ShaderNodeShaderToRGB" for n in painted.node_tree.nodes)
# Check 500 copies share only 2 mesh data-blocks
copies_col = bpy.data.collections["copies_tufts"]
res["copy_object_count"] = len(copies_col.objects)
res["copy_unique_meshes"] = len({o.data.name for o in copies_col.objects})
# Check leaning copy #0 (stem top at local z=1.0, scale=0.8, lean=[0.25, -0.15])
c0 = bpy.data.objects["tufts_0_0"]
bpy.context.view_layer.update()
top_verts = [c0.matrix_world @ v.co for v in c0.data.vertices if v.co.z > 0.9]
avg_top = sum(top_verts, Vector((0, 0, 0))) / len(top_verts)
# Copy 0: pos=[-6, 3, 0], turn=identity, scale=0.8, lean=[0.25, -0.15], top z = 0.8 -> dx = 0.25*0.8 = 0.2, dy = -0.15*0.8 = -0.12
res["lean_top_actual"] = [avg_top.x, avg_top.y, avg_top.z]
res["lean_top_expected"] = [-6.0 + 0.2, 3.0 - 0.12, 0.8]

# Check Cycles blend
bpy.ops.wm.open_mainfile(filepath=cycles_blend)
s = bpy.context.scene
res["cycles_engine"] = s.render.engine
res["cycles_device"] = s.cycles.device
res["cycles_persistent"] = s.render.use_persistent_data
res["cycles_max_bounces"] = s.cycles.max_bounces
res["cycles_any_shader_to_rgb"] = any(
    any(n.bl_idname == "ShaderNodeShaderToRGB" for n in m.node_tree.nodes)
    for m in bpy.data.materials if m.use_nodes
)
comp_types = {n.bl_idname for n in s.node_tree.nodes} if s.use_nodes else set()
res["cycles_comp_has_idmask"] = "CompositorNodeIDMask" in comp_types
res["cycles_comp_has_ramp"] = "CompositorNodeValToRGB" in comp_types
res["cycles_pass_diffdir"] = s.view_layers[0].use_pass_diffuse_direct
res["cycles_pass_indexma"] = s.view_layers[0].use_pass_material_index

with open(out_json, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
"""
            inspect_py = tmp_path / "inspect.py"
            inspect_py.write_text(inspect_code, encoding="utf-8")
            inspect_json = tmp_path / "inspect.json"
            proc = subprocess.run(
                [
                    str(blender),
                    "--background",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(inspect_py),
                    "--",
                    str(tmp_path / "scene_eevee.blend"),
                    str(tmp_path / "scene_cycles.blend"),
                    str(inspect_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Inspect failed:\n{proc.stdout}\n{proc.stderr}")
            insp = json.loads(inspect_json.read_text(encoding="utf-8"))
            self.assertEqual(insp["eevee_engine"], "BLENDER_EEVEE_NEXT")
            self.assertTrue(insp["eevee_has_shader_to_rgb"])
            self.assertEqual(insp["copy_object_count"], 500)
            self.assertEqual(insp["copy_unique_meshes"], 2)
            for a, e in zip(insp["lean_top_actual"], insp["lean_top_expected"]):
                self.assertAlmostEqual(a, e, places=4)

            self.assertEqual(insp["cycles_engine"], "CYCLES")
            self.assertEqual(insp["cycles_device"], "GPU")
            self.assertTrue(insp["cycles_persistent"])
            self.assertEqual(insp["cycles_max_bounces"], 0)
            self.assertFalse(insp["cycles_any_shader_to_rgb"])
            self.assertTrue(insp["cycles_comp_has_idmask"])
            self.assertTrue(insp["cycles_comp_has_ramp"])
            self.assertTrue(insp["cycles_pass_diffdir"])
            self.assertTrue(insp["cycles_pass_indexma"])

    def test_measure_tones_and_pattern_baking_from_synthetic_render(self) -> None:
        """Pure-CPU proof on a synthetic finished render (color + ids + depth EXR) with known tones, outlines, and patterns."""
        def write_uv_sphere_glb(path: Path, name: str, stacks: int = 24, slices: int = 36) -> None:
            pos: list[list[float]] = []
            nrm: list[list[float]] = []
            idx: list[int] = []
            for i in range(stacks + 1):
                phi = math.pi * i / stacks
                z = math.cos(phi)
                r = math.sin(phi)
                for j in range(slices + 1):
                    th = 2.0 * math.pi * j / slices
                    x = r * math.cos(th)
                    y = r * math.sin(th)
                    pos.append([x, y, z])
                    nrm.append([x, y, z])
            stride = slices + 1
            for i in range(stacks):
                for j in range(slices):
                    a = i * stride + j
                    b = a + stride
                    idx.extend([a, b, a + 1, a + 1, b, b + 1])
            path.write_bytes(export_scene.write_glb_bytes(name, pos, nrm, idx))

        with tempfile.TemporaryDirectory(prefix="rendom_measure_test_") as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "src"
            src.mkdir()
            write_uv_sphere_glb(src / "sphere.glb", "sphere")

            w, h = 240, 240
            cam_pos = [0.0, -8.0, 2.0]
            cam_tgt = [0.0, 0.0, 1.5]
            vfov = 45.0
            key_dir = export_scene.v_norm([0.65, -0.55, 0.52])

            dome_center = [-1.5, 0.0, 1.8]
            dome_r = 1.2
            face_center = [1.5, 0.0, 1.8]
            face_r = 1.2
            cloud_center = [0.0, 1.5, 3.6]
            cloud_r = 0.7

            scene = {
                "name": "synthetic_measured",
                "frame": [w, h],
                "shots": [{
                    "name": "s0",
                    "from": "0f",
                    "to": "2f",
                    "camera": [{"at": "0f", "pos": cam_pos, "target": cam_tgt, "vfov": vfov, "shift": [0.0, 0.0]}],
                }],
                "objects": [
                    {"name": "dome", "build": {"kind": "mesh", "file": "sphere.glb"}, "at": dome_center, "size": [2 * dome_r] * 3, "look": "dome_film"},
                    {"name": "face", "build": {"kind": "mesh", "file": "sphere.glb"}, "at": face_center, "size": [2 * face_r] * 3, "look": "face_film"},
                    {"name": "ground", "build": {"kind": "plane"}, "at": [0.0, 2.0, -0.5], "size": [14.0, 14.0, 1.0], "look": "ground_film"},
                    {"name": "cloud_field", "build": {"kind": "field", "shape": "cloud.slang"}, "at": cloud_center, "size": [2 * cloud_r] * 3, "look": "cloud_film"},
                    {"name": "hidden_rock", "build": {"kind": "solid"}, "at": [0.0, -20.0, 2.0], "size": [1.0, 1.0, 1.0], "look": "hidden_film"},
                ],
                "looks": {
                    "dome_film": {"kind": "material.film", "surface": "shaders/dome.slang", "values": {}},
                    "face_film": {"kind": "material.film", "surface": "shaders/face.slang", "values": {}},
                    "ground_film": {"kind": "material.film", "surface": "shaders/ground.slang", "values": {}},
                    "cloud_film": {"kind": "material.film", "surface": "shaders/cloud.slang", "values": {}},
                    "hidden_film": {"kind": "material.film", "surface": "shaders/hidden.slang", "values": {}},
                    "sun": {"kind": "light.key", "values": {"direction": key_dir, "colour": [1.0, 1.0, 1.0], "strength": 1.0, "size": 1.0}},
                },
            }
            scene_path = src / "synthetic_measured.scene.json"
            scene_path.write_text(json.dumps(scene, indent=2), encoding="utf-8")

            out_dir = tmp_path / "export"
            export_scene.export_scene(scene_path, out_dir)

            # Before measuring, every material.film look must be marked 'assumed'
            pre_tsv = (out_dir / "tones.tsv").read_text(encoding="utf-8")
            self.assertIn("dome_film\tmaterial.film\tassumed\t", pre_tsv)
            self.assertNotIn("\tmeasured\t", pre_tsv)

            # Synthesize exact finished picture (color, ids, depth) analytically on CPU
            right, fwd, up = export_scene.camera_axes(cam_pos, cam_tgt)
            half_h = math.tan(math.radians(vfov) * 0.5)
            aspect = float(w) / float(h)
            u = (np.arange(w, dtype=np.float32) + 0.5) / float(w)
            v = (np.arange(h, dtype=np.float32) + 0.5) / float(h)
            rx = (2.0 * u - 1.0) * (half_h * aspect)
            ry = (1.0 - 2.0 * v) * half_h
            ray_dir = (
                np.asarray(fwd, dtype=np.float32)[None, None, :]
                + rx[None, :, None] * np.asarray(right, dtype=np.float32)[None, None, :]
                + ry[:, None, None] * np.asarray(up, dtype=np.float32)[None, None, :]
            )
            ray_len = np.linalg.norm(ray_dir, axis=-1, keepdims=True)
            rd = ray_dir / ray_len
            ro = np.asarray(cam_pos, dtype=np.float32)

            color = np.full((h, w, 3), 0.04, dtype=np.float32)
            ids = np.zeros((h, w), dtype=np.uint32)
            depth = np.zeros((h, w), dtype=np.float32)
            best_t = np.full((h, w), 1e9, dtype=np.float32)

            # Known ground-truth flat tones, light edges, and 2-px outline for `dome`
            true_bands = [
                np.array([0.10, 0.14, 0.24], dtype=np.float32),
                np.array([0.34, 0.42, 0.56], dtype=np.float32),
                np.array([0.78, 0.82, 0.88], dtype=np.float32),
            ]
            true_edges = [0.0, 0.30, 0.65]
            true_outline_col = np.array([0.02, 0.01, 0.03], dtype=np.float32)

            # 1. Ray-plane hit for `ground` (top surface at z = 0.0) with 4 layered horizontal colour stripes
            t_ground = (0.0 - ro[2]) / np.where(np.abs(rd[:, :, 2]) > 1e-6, rd[:, :, 2], 1e-6)
            hit_g = (rd[:, :, 2] < -1e-6) & (t_ground > 0.0) & (t_ground < best_t)
            gp = ro[None, None, :] + t_ground[:, :, None] * rd
            hit_g &= (np.abs(gp[:, :, 0]) <= 7.0) & (np.abs(gp[:, :, 1] - 2.0) <= 7.0)
            strata_cols = [
                np.array([0.65, 0.22, 0.14], dtype=np.float32),
                np.array([0.20, 0.52, 0.28], dtype=np.float32),
                np.array([0.74, 0.66, 0.25], dtype=np.float32),
                np.array([0.18, 0.34, 0.62], dtype=np.float32),
            ]
            strata_idx = (np.floor((gp[:, :, 1] + 5.0) * 1.1).astype(np.int32)) % 4
            g_col = np.zeros((h, w, 3), dtype=np.float32)
            for si, sc_val in enumerate(strata_cols):
                g_col[strata_idx == si] = sc_val
            g_id = measure_tones.rendom_object_id("ground")
            best_t = np.where(hit_g, t_ground, best_t)
            ids = np.where(hit_g, g_id, ids)
            depth = np.where(hit_g, t_ground * np.sum(rd * np.asarray(fwd, dtype=np.float32), axis=-1), depth)
            color = np.where(hit_g[:, :, None], g_col, color)

            def trace_sphere(center: list[float], rad: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                oc = ro - np.asarray(center, dtype=np.float32)
                b = np.sum(rd * oc[None, None, :], axis=-1)
                c = float(np.dot(oc, oc) - rad * rad)
                disc = b * b - c
                hit = disc > 0.0
                t = np.where(hit, -b - np.sqrt(np.maximum(disc, 0.0)), 1e9)
                hit &= (t > 0.0) & (t < best_t)
                p = ro[None, None, :] + t[:, :, None] * rd
                n = (p - np.asarray(center, dtype=np.float32)[None, None, :]) / float(rad)
                return hit, t, n

            # 2. `dome` — curved sphere with exact 3-step light bands
            hit_d, t_d, n_d = trace_sphere(dome_center, dome_r)
            ndl_d = np.clip(np.sum(n_d * np.asarray(key_dir, dtype=np.float32)[None, None, :], axis=-1), 0.0, 1.0)
            dome_col = np.broadcast_to(true_bands[0], (h, w, 3)).copy()
            dome_col[ndl_d >= true_edges[1]] = true_bands[1]
            dome_col[ndl_d >= true_edges[2]] = true_bands[2]
            d_id = measure_tones.rendom_object_id("dome")
            best_t = np.where(hit_d, t_d, best_t)
            ids = np.where(hit_d, d_id, ids)
            depth = np.where(hit_d, t_d * np.sum(rd * np.asarray(fwd, dtype=np.float32), axis=-1), depth)
            color = np.where(hit_d[:, :, None], dome_col, color)

            # 3. `face` — dense sphere painted with spatial quadrants + eyes (independent of light!)
            hit_f, t_f, n_f = trace_sphere(face_center, face_r)
            p_f = ro[None, None, :] + t_f[:, :, None] * rd - np.asarray(face_center, dtype=np.float32)[None, None, :]
            face_col = np.zeros((h, w, 3), dtype=np.float32)
            # 4 strong spatial colour quadrants + bright eye patches (not aligned with key_dir)
            q_x = p_f[:, :, 0] >= 0.0
            q_z = p_f[:, :, 2] >= 0.0
            face_col[q_x & q_z] = [0.85, 0.22, 0.18]
            face_col[(~q_x) & q_z] = [0.18, 0.72, 0.30]
            face_col[q_x & (~q_z)] = [0.20, 0.32, 0.84]
            face_col[(~q_x) & (~q_z)] = [0.88, 0.76, 0.16]
            f_id = measure_tones.rendom_object_id("face")
            best_t = np.where(hit_f, t_f, best_t)
            ids = np.where(hit_f, f_id, ids)
            depth = np.where(hit_f, t_f * np.sum(rd * np.asarray(fwd, dtype=np.float32), axis=-1), depth)
            color = np.where(hit_f[:, :, None], face_col, color)

            # 4. `cloud_field` — unbaked field proxy painted with vertical stripes
            hit_c, t_c, _ = trace_sphere(cloud_center, cloud_r)
            safe_tc = np.where(hit_c, t_c, 0.0)
            p_c = ro[None, None, :] + safe_tc[:, :, None] * rd - np.asarray(cloud_center, dtype=np.float32)[None, None, :]
            c_col = np.where((np.floor((p_c[:, :, 0] + 1.0) * 6.0).astype(np.int32) % 2 == 0)[:, :, None], [0.85, 0.40, 0.75], [0.20, 0.75, 0.80]).astype(np.float32)
            c_id = measure_tones.rendom_object_id("cloud_field")
            best_t = np.where(hit_c, t_c, best_t)
            ids = np.where(hit_c, c_id, ids)
            depth = np.where(hit_c, t_c * np.sum(rd * np.asarray(fwd, dtype=np.float32), axis=-1), depth)
            color = np.where(hit_c[:, :, None], c_col, color)

            # Draw known 2-pixel outline inside `dome`
            bdist = measure_tones.compute_boundary_distance(ids, depth, max_dist=5)
            dome_outline_mask = (ids == d_id) & (bdist >= 0) & (bdist < 2)
            color[dome_outline_mask] = true_outline_col

            # Record exact ground-truth interior shares of `dome`
            dome_int = (ids == d_id) & (bdist >= 2)
            true_shares = [
                float(np.mean(ndl_d[dome_int] < true_edges[1])),
                float(np.mean((ndl_d[dome_int] >= true_edges[1]) & (ndl_d[dome_int] < true_edges[2]))),
                float(np.mean(ndl_d[dome_int] >= true_edges[2])),
            ]

            # Write real 3-part ZIP16 OpenEXR and run measure_tones
            exr_path = tmp_path / "synthetic_frame.exr"
            measure_tones.write_multipart_exr(exr_path, color, ids, depth, compression=3)
            summary = measure_tones.measure_export_tones(out_dir, render_path=exr_path)

            self.assertEqual(summary["measured_looks"], 4)
            self.assertEqual(summary["assumed_looks"], 1)
            self.assertEqual(summary["baked_vertex_colour_objects"], 1)
            self.assertEqual(summary["baked_texture_objects"], 1)

            updated = json.loads((out_dir / "scene_export.json").read_text(encoding="utf-8"))
            tones_by_look = {t["look"]: t for t in updated["tones"]}

            # Verify `dome_film` recovered exact 3 flat colours, shares, light edges, and 2-px outline!
            dome_t = tones_by_look["dome_film"]
            self.assertEqual(dome_t["source"], "measured")
            self.assertEqual(dome_t["surface_mode"], "flat_tones")
            self.assertEqual(len(dome_t["steps"]), 3)
            for idx_s, st in enumerate(dome_t["steps"]):
                for c_i in range(3):
                    self.assertAlmostEqual(st["colour"][c_i], float(true_bands[idx_s][c_i]), delta=0.015)
                self.assertAlmostEqual(st["share"], true_shares[idx_s], delta=0.03)
            self.assertAlmostEqual(dome_t["steps"][1]["edge"], true_edges[1], delta=0.06)
            self.assertAlmostEqual(dome_t["steps"][2]["edge"], true_edges[2], delta=0.06)
            self.assertAlmostEqual(dome_t["outline_width_px"], 2.0, delta=0.5)
            for c_i in range(3):
                self.assertAlmostEqual(dome_t["outline_colour"][c_i], float(true_outline_col[c_i]), delta=0.02)

            # Verify `face_film` -> pattern baked into COLOR_0 vertex colours!
            face_t = tones_by_look["face_film"]
            self.assertEqual(face_t["source"], "measured")
            self.assertEqual(face_t["surface_mode"], "pattern")
            self.assertEqual(face_t["pattern_carrier"], "vertex_colours")
            face_doc, _ = export_scene.parse_glb((out_dir / "meshes/face.glb").read_bytes())
            self.assertIn("COLOR_0", face_doc["meshes"][0]["primitives"][0]["attributes"])

            # Verify `ground_film` -> pattern baked into texture_png + TEXCOORD_0 + embedded PNG!
            ground_t = tones_by_look["ground_film"]
            self.assertEqual(ground_t["source"], "measured")
            self.assertEqual(ground_t["surface_mode"], "pattern")
            self.assertEqual(ground_t["pattern_carrier"], "texture_png")
            self.assertTrue((out_dir / ground_t["pattern_texture"]).is_file())
            g_doc, _ = export_scene.parse_glb((out_dir / "meshes/ground.glb").read_bytes())
            self.assertIn("TEXCOORD_0", g_doc["meshes"][0]["primitives"][0]["attributes"])
            self.assertEqual(len(g_doc.get("images", [])), 1)

            # Verify `cloud_film` (unbaked field proxy) explicitly reports what cannot be carried over!
            cloud_t = tones_by_look["cloud_film"]
            self.assertEqual(cloud_t["source"], "measured")
            self.assertEqual(cloud_t["surface_mode"], "pattern")
            self.assertEqual(cloud_t["pattern_carrier"], "none")
            self.assertIn("Build::Field", cloud_t["note"])

            # Verify `hidden_film` stays 'assumed'!
            self.assertEqual(tones_by_look["hidden_film"]["source"], "assumed")

            # Verify tones.tsv has both 'measured' and 'assumed' rows
            post_tsv = (out_dir / "tones.tsv").read_text(encoding="utf-8")
            self.assertIn("dome_film\tmaterial.film\tmeasured\tflat_tones\tnone\t", post_tsv)
            self.assertIn("face_film\tmaterial.film\tmeasured\tpattern\tvertex_colours\t", post_tsv)
            self.assertIn("ground_film\tmaterial.film\tmeasured\tpattern\ttexture_png\t", post_tsv)
            self.assertIn("hidden_film\tmaterial.film\tassumed\t", post_tsv)

            # If Blender is configured, build both EEVEE and Cycles .blends from the measured export (NO RENDER!)
            blender = _find_blender()
            if blender is None:
                return
            for engine in ("eevee", "cycles"):
                blend_out = tmp_path / f"measured_{engine}.blend"
                verify_out = tmp_path / f"verify_measured_{engine}.json"
                proc = subprocess.run(
                    [
                        str(blender),
                        "--background",
                        "--factory-startup",
                        "--python-exit-code",
                        "1",
                        "--python",
                        str(COMPARE_DIR / "build_blender.py"),
                        "--",
                        "--export",
                        str(out_dir),
                        "--out",
                        str(blend_out),
                        "--engine",
                        engine,
                        "--mode",
                        "flat",
                        "--verify-out",
                        str(verify_out),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"Blender {engine} measured build failed:\n{proc.stdout}\n{proc.stderr}")
                vdata = json.loads(verify_out.read_text(encoding="utf-8"))
                self.assertTrue(vdata["ok"], f"{engine} 20-point verify failed: {json.dumps(vdata, indent=2)}")

            # Inspect measured .blends to verify vertex colour, texture image, and 2-px outline dilation nodes
            check_code = r"""
import json, sys, bpy
argv = sys.argv[sys.argv.index("--") + 1:]
eevee_b, cycles_b, out_j = argv
res = {}
bpy.ops.wm.open_mainfile(filepath=eevee_b)
res["face_has_vcol_node"] = any(n.bl_idname == "ShaderNodeVertexColor" for n in bpy.data.materials["face_film"].node_tree.nodes)
res["face_mesh_has_color_attr"] = len(bpy.data.objects["face"].data.color_attributes) > 0
res["ground_has_tex_node"] = any(n.bl_idname == "ShaderNodeTexImage" for n in bpy.data.materials["ground_film"].node_tree.nodes)
res["ground_mesh_has_uv"] = len(bpy.data.objects["ground"].data.uv_layers) > 0
res["eevee_has_dilate"] = any(n.bl_idname == "CompositorNodeDilateErode" for n in bpy.context.scene.node_tree.nodes)
bpy.ops.wm.open_mainfile(filepath=cycles_b)
res["cycles_face_has_vcol"] = any(n.bl_idname == "ShaderNodeVertexColor" for n in bpy.data.materials["face_film"].node_tree.nodes)
res["cycles_ground_has_tex"] = any(n.bl_idname == "ShaderNodeTexImage" for n in bpy.data.materials["ground_film"].node_tree.nodes)
res["cycles_has_dilate"] = any(n.bl_idname == "CompositorNodeDilateErode" for n in bpy.context.scene.node_tree.nodes)
with open(out_j, "w", encoding="utf-8") as f:
    json.dump(res, f)
"""
            chk_py = tmp_path / "chk_measured.py"
            chk_py.write_text(check_code, encoding="utf-8")
            chk_j = tmp_path / "chk_measured.json"
            proc = subprocess.run(
                [
                    str(blender),
                    "--background",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(chk_py),
                    "--",
                    str(tmp_path / "measured_eevee.blend"),
                    str(tmp_path / "measured_cycles.blend"),
                    str(chk_j),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Inspect measured failed:\n{proc.stdout}\n{proc.stderr}")
            insp = json.loads(chk_j.read_text(encoding="utf-8"))
            for key, val in insp.items():
                self.assertTrue(val, f"expected {key}=True, got {insp}")


def _parse_cli_and_run() -> None:
    global CLI_BLENDER_PATH
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--blender", default=None)
    known, rest = parser.parse_known_args()
    CLI_BLENDER_PATH = known.blender
    unittest.main(argv=[sys.argv[0], *rest])


if __name__ == "__main__":
    _parse_cli_and_run()
