"""Pure-CPU tests for tools/compare/export_scene.py and build_blender.py.

Never renders any frame on CPU or GPU: Blender runs strictly with
`--background --factory-startup` to build .blend files and verify 20 points.
"""

from __future__ import annotations

import json
import math
import os
import py_compile
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOLS_DIR = REPO_ROOT / "tools"
COMPARE_DIR = TOOLS_DIR / "compare"
sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(COMPARE_DIR))

import export_scene  # noqa: E402
import rendom_table  # noqa: E402


def _find_blender() -> Path | None:
    env = os.environ.get("RENDOM_BLENDER")
    if env and Path(env).is_file():
        return Path(env)
    default = Path("C:/Developer/Tools/blender-4.5.9-windows-x64/blender.exe")
    if default.is_file():
        return default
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

            # Verify tones.tsv and explicit bands
            tones_text = (out_dir / "tones.tsv").read_text(encoding="utf-8")
            self.assertIn("painted\tmaterial.matte\t2\t0.680000", tones_text)
            self.assertIn("lantern\tmaterial.pane\t0\t0.000000", tones_text)

            # Verify Unreal folder completeness and syntax
            ue_dir = out_dir / "unreal"
            for fname in ("README.md", "actors.tsv", "camera.tsv", "lights.tsv", "tones.tsv", "verify_points.tsv", "build_unreal.py"):
                self.assertTrue((ue_dir / fname).is_file(), f"missing unreal/{fname}")
            py_compile.compile(str(ue_dir / "build_unreal.py"), doraise=True)

            # 2. Build in Blender headless (EEVEE & Cycles, NO RENDER!)
            blender = _find_blender()
            if blender is None:
                self.skipTest("Blender executable not found (set RENDOM_BLENDER)")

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


if __name__ == "__main__":
    unittest.main()
