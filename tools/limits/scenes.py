"""Scene generators for Part A (weight ladders) and Part B (hard picture probes).

Every generated scene is a clean, self-contained folder under the caller's scratch directory
(e.g. B:/rendom-lane-results/limits/scenes/<name>/), containing scene.json, time.json, and
any generated .glb / .rtab / .slang assets. Zero private names or paths.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

from . import assets


def _write_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, separators=(",", ":"))


def _base_time(seconds: float = 4.0, fps: int = 24) -> dict[str, Any]:
    ticks = int(round(seconds * 48000.0))
    return {"rate": [fps, 1], "end": ticks, "strikes": {}}


def _base_scene(
    name: str,
    frame: list[int],
    cam_pos: list[float],
    cam_target: list[float],
    vfov: float = 34.0,
    seconds: float = 4.0,
    shutter: float = 0.0,
    aperture: float = 0.0,
    focus: float | None = None,
    cam_end_pos: list[float] | None = None,
) -> dict[str, Any]:
    dist = math.dist(cam_pos, cam_target)
    f_dist = dist if focus is None else focus
    k0: dict[str, Any] = {"at": 0, "pos": cam_pos, "target": cam_target, "vfov": vfov, "focus": f_dist}
    if aperture > 0.0:
        k0["aperture"] = aperture
    keys = [k0]
    if cam_end_pos is not None:
        k1 = dict(k0)
        k1["at"] = seconds
        k1["pos"] = cam_end_pos
        keys.append(k1)
    return {
        "schema": "rendom.scene/1",
        "name": name,
        "frame": frame,
        "seed": 11,
        "speed": "auto",
        "objects": [
            {
                "name": "floor",
                "class": "stage",
                "size": [400, 400, 0.2],
                "at": [0, 0, -0.1],
                "look": "floor_mat",
                "build": {"kind": "plane"},
            }
        ],
        "looks": {
            "floor_mat": {"kind": "material.plain", "values": {"colour": [0.16, 0.16, 0.18], "roughness": 0.72}},
            "obj_mat": {"kind": "material.plain", "values": {"colour": [0.62, 0.58, 0.54], "roughness": 0.48}},
            "sun": {"kind": "light.key", "values": {"direction": [-0.55, -0.48, 0.68], "strength": 2.4, "colour": [1.0, 0.96, 0.90], "size": 2.0}},
            "sky": {"kind": "light.sky", "values": {"low": [0.12, 0.16, 0.24], "high": [0.05, 0.09, 0.18], "fill": [0.08, 0.10, 0.14]}},
        },
        "shots": [{"name": "s1", "from": 0, "to": seconds, "shutter": shutter, "camera": keys}],
    }


def _grid_dims_for_tris(target_tris: int) -> tuple[int, int]:
    half = max(1, target_tris // 2)
    nx = max(1, int(round(math.sqrt(half))))
    ny = max(1, int(round(half / nx)))
    return nx, ny


def build_part_a_scene(axis: str, value: Any, out_dir: str, frame: list[int] | None = None) -> dict[str, Any]:
    """Generate one Part A ladder step scene. Returns metadata dict with scene/time paths and stats."""
    frame = frame or [1920, 1080]
    os.makedirs(out_dir, exist_ok=True)
    meta: dict[str, Any] = {"axis": axis, "value": value, "frame": frame}

    if axis == "tri_one":
        # Single static .glb mesh with ~value triangles
        nx, ny = _grid_dims_for_tris(int(value))
        glb_rel = "meshes/hero.glb"
        digest, actual_tris = assets.write_grid_glb(os.path.join(out_dir, glb_rel), nx, ny, width=3.2, height=3.2, depth=0.35, wavy=True)
        sc = _base_scene("tri_one", frame, [0, -6.5, 2.0], [0, 0, 1.6])
        sc["objects"].append({
            "name": "hero",
            "class": "free",
            "size_reason": "triangle density benchmark mesh",
            "size": [3.2, 0.4, 3.2],
            "at": [0, 0, 1.6],
            "look": "obj_mat",
            "build": {"kind": "mesh", "file": glb_rel, "digest": digest},
        })
        meta["actual_tris"] = actual_tris

    elif axis == "diff_models":
        # N distinct .glb files (~1,024 tris each, unique seed & digest -> N distinct BLASes)
        n = int(value)
        cols = max(1, int(math.ceil(math.sqrt(n))))
        rows = max(1, int(math.ceil(n / cols)))
        span = max(6.0, cols * 1.15)
        sc = _base_scene("diff_models", frame, [0, -span * 1.25 - 4.0, span * 0.55 + 2.0], [0, 0, 0.5])
        mesh_dir = os.path.join(out_dir, "meshes")
        os.makedirs(mesh_dir, exist_ok=True)
        total_tris = 0
        for i in range(n):
            glb_rel = f"meshes/m_{i:05d}.glb"
            digest, tris = assets.write_sphere_glb(
                os.path.join(out_dir, glb_rel), 24, 21, radius=0.42, seed=i + 1, bump_amp=0.04
            )
            total_tris += tris
            gx = (i % cols) - 0.5 * (cols - 1)
            gy = (i // cols) - 0.5 * (rows - 1)
            sc["objects"].append({
                "name": f"m_{i:05d}",
                "class": "free",
                "size_reason": "distinct model instance",
                "size": [0.85, 0.85, 0.85],
                "at": [round(gx * 1.05, 3), round(gy * 1.05, 3), 0.425],
                "look": "obj_mat",
                "build": {"kind": "mesh", "file": glb_rel, "digest": digest},
            })
        meta["actual_models"] = n
        meta["actual_tris"] = total_tris

    elif axis == "copies":
        # N copies of one shared model via Build::Copies + .rtab (and 1-object model with mesh)
        # Note: RENDOM models hold static solids/pieces; for mesh instancing, multiple objects sharing one .glb
        # share one compacted BLAS! Let's test Build::Copies (pieces model, scales to 1M) when value >= 100,
        # and also expose `mesh_copies` for shared-.glb objects.
        n = int(value)
        cols = max(1, int(math.ceil(math.sqrt(n))))
        spacing = 0.85
        span = max(8.0, cols * spacing)
        sc = _base_scene("copies", frame, [0, -span * 0.85 - 6.0, span * 0.45 + 3.0], [0, 0, 0.5])
        sc["models"] = {
            "tuft": [
                {"name": "blade_a", "class": "free", "size_reason": "model blade", "size": [0.12, 0.12, 0.75], "at": [-0.1, 0.0, 0.375], "yaw": 12, "look": "obj_mat"},
                {"name": "blade_b", "class": "free", "size_reason": "model blade", "size": [0.12, 0.12, 0.65], "at": [0.1, 0.08, 0.325], "yaw": -28, "look": "obj_mat"},
                {"name": "blade_c", "class": "free", "size_reason": "model blade", "size": [0.12, 0.12, 0.55], "at": [0.0, -0.1, 0.275], "yaw": 40, "look": "obj_mat"},
            ]
        }
        tbl = assets.write_copies_rtab(out_dir, f"copies_{n}", n, spacing=spacing)
        sc["objects"].append({
            "name": "field",
            "class": "free",
            "size_reason": "instanced copies benchmark",
            "size": [span + 2.0, span + 2.0, 1.0],
            "at": [0, 0, 0.5],
            "look": "obj_mat",
            "build": {"kind": "copies", "of": ["tuft"], "table": tbl, "operators": []},
        })
        meta["actual_copies"] = n
        meta["virtual_bodies"] = n * 3

    elif axis == "mesh_copies":
        # N objects referencing the SAME 10k-tri .glb (shared compacted BLAS)
        n = int(value)
        glb_rel = "meshes/shared_10k.glb"
        digest, tris_each = assets.write_sphere_glb(os.path.join(out_dir, glb_rel), 72, 70, radius=0.42, bump_amp=0.02)
        cols = max(1, int(math.ceil(math.sqrt(n))))
        rows = max(1, int(math.ceil(n / cols)))
        span = max(6.0, cols * 1.1)
        sc = _base_scene("mesh_copies", frame, [0, -span * 1.15 - 4.0, span * 0.5 + 2.0], [0, 0, 0.5])
        for i in range(n):
            gx = (i % cols) - 0.5 * (cols - 1)
            gy = (i // cols) - 0.5 * (rows - 1)
            sc["objects"].append({
                "name": f"c_{i:05d}",
                "class": "free",
                "size_reason": "shared mesh instance",
                "size": [0.85, 0.85, 0.85],
                "at": [round(gx * 1.05, 3), round(gy * 1.05, 3), 0.425],
                "look": "obj_mat",
                "build": {"kind": "mesh", "file": glb_rel, "digest": digest},
            })
        meta["actual_copies"] = n
        meta["virtual_tris"] = n * tris_each

    elif axis == "vis_vs_total":
        # Fixed 100k tris visible in front of camera, plus `value` off-screen tris behind camera (y = -40)
        off_tris = int(value)
        vis_rel = "meshes/vis_100k.glb"
        nx_v, ny_v = _grid_dims_for_tris(100_000)
        vis_dig, vis_tris = assets.write_grid_glb(os.path.join(out_dir, vis_rel), nx_v, ny_v, width=3.2, height=3.2, depth=0.3)
        sc = _base_scene("vis_vs_total", frame, [0, -6.5, 2.0], [0, 0, 1.6])
        sc["objects"].append({
            "name": "visible_hero",
            "class": "free",
            "size_reason": "visible foreground mesh",
            "size": [3.2, 0.4, 3.2],
            "at": [0, 0, 1.6],
            "look": "obj_mat",
            "build": {"kind": "mesh", "file": vis_rel, "digest": vis_dig},
        })
        total_off = 0
        if off_tris > 0:
            # Split into 2M-tri chunks behind the camera so large total counts load cleanly
            chunk = min(off_tris, 2_000_000)
            n_chunks = max(1, int(round(off_tris / chunk)))
            nx_o, ny_o = _grid_dims_for_tris(chunk)
            off_rel = "meshes/off_chunk.glb"
            off_dig, chunk_tris = assets.write_grid_glb(os.path.join(out_dir, off_rel), nx_o, ny_o, width=4.0, height=4.0, depth=0.3, seed=5)
            for k in range(n_chunks):
                sc["objects"].append({
                    "name": f"off_{k:03d}",
                    "class": "free",
                    "size_reason": "off-screen geometry stress",
                    "size": [4.0, 0.4, 4.0],
                    "at": [(k % 8 - 3.5) * 4.5, -35.0 - (k // 8) * 5.0, 2.0],
                    "look": "obj_mat",
                    "build": {"kind": "mesh", "file": off_rel, "digest": off_dig},
                })
                total_off += chunk_tris
        meta["visible_tris"] = vis_tris
        meta["offscreen_tris"] = total_off

    elif axis == "tiny_tris":
        # 1m x 1m panel at y=0 viewed from y=-6.2 (~250x250 px = 62,500 px) with `value` triangles -> sub-pixel tris
        nx, ny = _grid_dims_for_tris(int(value))
        glb_rel = "meshes/tiny.glb"
        digest, actual_tris = assets.write_grid_glb(os.path.join(out_dir, glb_rel), nx, ny, width=1.0, height=1.0, depth=0.04, wavy=True)
        sc = _base_scene("tiny_tris", frame, [0, -6.2, 1.2], [0, 0, 1.0])
        sc["objects"].append({
            "name": "tiny_panel",
            "class": "free",
            "size_reason": "sub-pixel triangle stress panel",
            "size": [1.0, 0.06, 1.0],
            "at": [0, 0, 0.5],
            "look": "obj_mat",
            "build": {"kind": "mesh", "file": glb_rel, "digest": digest},
        })
        meta["actual_tris"] = actual_tris
        meta["approx_px_per_tri"] = round(65000.0 / max(actual_tris, 1), 5)

    elif axis == "rigged":
        # value can be int (people count, 44 bones, 50k tris) or tuple/str "people:bones:tris"
        if isinstance(value, str) and ":" in value:
            p_cnt, b_cnt, t_cnt = [int(x) for x in value.split(":")]
        else:
            p_cnt, b_cnt, t_cnt = int(value), 44, 50_000
        glb_rel = f"meshes/rig_{b_cnt}b_{t_cnt}t.glb"
        digest, actual_tris = assets.write_skinned_glb(os.path.join(out_dir, glb_rel), n_bones=b_cnt, target_tris=t_cnt)
        cols = max(1, int(math.ceil(math.sqrt(p_cnt))))
        rows = max(1, int(math.ceil(p_cnt / cols)))
        span = max(4.0, cols * 1.1)
        sc = _base_scene("rigged", frame, [0, -span * 1.3 - 4.0, 2.2 + span * 0.25], [0, 0, 0.9])
        for i in range(p_cnt):
            gx = (i % cols) - 0.5 * (cols - 1)
            gy = (i // cols) - 0.5 * (rows - 1)
            sc["objects"].append({
                "name": f"actor_{i:03d}",
                "class": "person",
                "size": [0.55, 0.45, 1.75],
                "at": [round(gx * 1.05, 3), round(gy * 1.05, 3), 0.875],
                "look": "obj_mat",
                "build": {"kind": "mesh", "file": glb_rel, "digest": digest},
            })
        meta["people"] = p_cnt
        meta["bones_per_person"] = b_cnt
        meta["tris_per_person"] = actual_tris
        meta["total_skinned_tris"] = p_cnt * actual_tris

    elif axis == "lights":
        # N point lights (light.small) casting shadows onto a grid of pillars
        n = int(value)
        sc = _base_scene("lights", frame, [0, -14.0, 5.5], [0, 0, 1.5])
        sc["looks"]["sun"]["values"]["strength"] = 0.08
        sc["looks"]["sky"]["values"]["low"] = [0.01, 0.01, 0.02]
        sc["looks"]["sky"]["values"]["high"] = [0.005, 0.005, 0.01]
        sc["looks"]["sky"]["values"]["fill"] = [0.005, 0.005, 0.01]
        # 16 shadow-casting pillars
        for r in range(4):
            for c in range(4):
                sc["objects"].append({
                    "name": f"p_{r}_{c}",
                    "class": "free",
                    "size_reason": "shadow caster pillar",
                    "size": [0.7, 0.7, 2.8],
                    "at": [(c - 1.5) * 3.0, (r - 1.5) * 3.0, 1.4],
                    "look": "obj_mat",
                })
        cols = max(1, int(math.ceil(math.sqrt(n))))
        rows = max(1, int(math.ceil(n / cols)))
        per_strength = max(0.5, 22.0 / math.sqrt(n))
        for i in range(n):
            gx = ((i % cols) - 0.5 * (cols - 1)) * (11.0 / max(cols, 1))
            gy = ((i // cols) - 0.5 * (rows - 1)) * (11.0 / max(rows, 1))
            gz = 2.6 + (i % 3) * 0.45
            hue = (i * 0.61803398875) % 1.0
            col = [0.6 + 0.4 * math.cos(6.28 * hue), 0.6 + 0.4 * math.cos(6.28 * (hue + 0.33)), 0.6 + 0.4 * math.cos(6.28 * (hue + 0.67))]
            sc["looks"][f"l_{i:04d}"] = {
                "kind": "light.small",
                "values": {"place": [round(gx, 3), round(gy, 3), round(gz, 3)], "strength": round(per_strength, 3), "colour": [round(x, 3) for x in col]},
            }
        meta["actual_lights"] = n

    elif axis == "tex_size":
        # Single textured .glb with WxW PNG texture
        sz = int(value)
        png = assets.make_texture_png(sz, sz, pattern="checker", seed=42)
        glb_rel = f"meshes/tex_{sz}.glb"
        digest, _ = assets.write_grid_glb(os.path.join(out_dir, glb_rel), 4, 4, width=3.2, height=3.2, depth=0.05, wavy=False, base_png=png)
        sc = _base_scene("tex_size", frame, [0, -6.0, 1.8], [0, 0, 1.6])
        sc["objects"].append({
            "name": "card",
            "class": "free",
            "size_reason": "texture resolution test card",
            "size": [3.2, 0.1, 3.2],
            "at": [0, 0, 1.6],
            "build": {"kind": "mesh", "file": glb_rel, "digest": digest},
        })
        meta["tex_px"] = sz
        meta["uncompressed_mb"] = round((sz * sz * 4) / (1024 * 1024), 2)

    elif axis == "tex_count":
        # N distinct meshes each carrying a unique 1024x1024 PNG texture (~4 MB RGBA + mips ~5.3 MB each)
        n = int(value)
        cols = max(1, int(math.ceil(math.sqrt(n))))
        rows = max(1, int(math.ceil(n / cols)))
        span = max(5.0, cols * 1.1)
        sc = _base_scene("tex_count", frame, [0, -span * 1.25 - 4.0, span * 0.45 + 1.5], [0, 0, 0.6])
        for i in range(n):
            png = assets.make_texture_png(1024, 1024, pattern="checker", seed=i + 1)
            glb_rel = f"meshes/t_{i:04d}.glb"
            digest, _ = assets.write_grid_glb(os.path.join(out_dir, glb_rel), 2, 2, width=0.9, height=0.9, depth=0.02, wavy=False, base_png=png)
            gx = (i % cols) - 0.5 * (cols - 1)
            gy = (i // cols) - 0.5 * (rows - 1)
            sc["objects"].append({
                "name": f"t_{i:04d}",
                "class": "free",
                "size_reason": "distinct textured tile",
                "size": [0.9, 0.05, 0.9],
                "at": [round(gx * 1.0, 3), round(gy * 1.0, 3), 0.45],
                "build": {"kind": "mesh", "file": glb_rel, "digest": digest},
            })
        meta["tex_count"] = n
        meta["tex_px"] = 1024
        meta["raw_rgba_mb"] = round(n * 4.0, 1)

    elif axis == "seethrough":
        # N stacked alpha-cutout layers (glTF MASK, since BLEND is also binary cutout in rendom-mesh)
        n = int(value)
        png = assets.make_texture_png(512, 512, pattern="alpha_leaf", seed=3)
        glb_rel = f"meshes/layers_{n}.glb"
        digest, actual_tris = assets.write_grid_glb(
            os.path.join(out_dir, glb_rel), 8, 8, width=3.0, height=3.0, depth=0.0, wavy=False,
            layers=n, layer_spacing=0.05, alpha_mode="MASK", alpha_cutoff=0.5, base_png=png,
        )
        sc = _base_scene("seethrough", frame, [0, -6.5, 1.8], [0, 0, 1.6])
        sc["objects"].append({
            "name": "backdrop",
            "class": "wall",
            "size": [5.0, 0.3, 4.0],
            "at": [0, 4.5, 2.0],
            "look": "obj_mat",
        })
        sc["objects"].append({
            "name": "stack",
            "class": "free",
            "size_reason": "alpha-cutout layer depth test",
            "size": [3.0, max(0.1, n * 0.05 + 0.05), 3.0],
            "at": [0, 0, 1.5],
            "build": {"kind": "mesh", "file": glb_rel, "digest": digest},
        })
        meta["layers"] = n
        meta["actual_tris"] = actual_tris

    elif axis == "fog_dust":
        # value = ("fog_mode", point_count) or int point_count with full shafts fog
        if isinstance(value, str) and ":" in value:
            fog_mode, n_pts_s = value.split(":")
            n_pts = int(n_pts_s)
        else:
            fog_mode, n_pts = "shafts", int(value)
        sc = _base_scene("fog_dust", frame, [0, -12.0, 3.2], [0, 0, 2.5])
        sc["objects"].append({
            "name": "tower",
            "class": "tower",
            "size": [3.2, 3.2, 9.0],
            "at": [0, 2.0, 4.5],
            "look": "obj_mat",
        })
        if fog_mode != "none":
            sc["looks"]["fog"] = {
                "kind": "air.fog",
                "values": {
                    "dense": 0.045,
                    "height": 6.0,
                    "haze": 0.002,
                    "patches": 0.7 if fog_mode == "shafts" else 0.0,
                    "patch_size": 5.0,
                    "shafts": 3.0 if fog_mode == "shafts" else 0.0,
                    "key": 1.0,
                    "forward": 0.6,
                },
            }
        if n_pts > 0:
            tbl = assets.write_points_rtab(out_dir, f"dust_{n_pts}", n_pts, box=(16.0, 16.0, 9.0), radius=0.025)
            sc["looks"]["dust_look"] = {"preset": "floating_dust"}
            sc["objects"].append({
                "name": "air_dust",
                "class": "free",
                "size_reason": "particle dust volume",
                "size": [16.0, 16.0, 9.0],
                "at": [0, 0, 4.5],
                "look": "dust_look",
                "build": {"kind": "points", "table": tbl, "operators": []},
            })
        meta["fog_mode"] = fog_mode
        meta["points"] = n_pts

    elif axis == "cloth":
        # Free cloth sheet with ~value triangles pinned along top edge
        nx, ny = _grid_dims_for_tris(int(value))
        glb_rel = f"meshes/cloth_{nx}x{ny}.glb"
        digest, actual_tris = assets.write_grid_glb(
            os.path.join(out_dir, glb_rel), nx, ny, width=1.6, height=1.6, depth=0.0, wavy=False,
            base_color=(0.68, 0.22, 0.18, 1.0), roughness=0.78,
        )
        sc = _base_scene("cloth", frame, [0, -4.8, 1.5], [0, 0, 1.2], seconds=2.0)
        sc["objects"].append({
            "name": "banner",
            "class": "free",
            "size_reason": "free cloth sheet stress test",
            "size": [1.6, 0.05, 1.6],
            "at": [0, 0, 1.4],
            "look": "obj_mat",
            "build": {
                "kind": "mesh",
                "file": glb_rel,
                "digest": digest,
                "cloth_setup": {
                    "kind": "sheet",
                    "preroll": 0.5,
                    "free": {
                        "pins": [{"edge": [[-0.8, 0.0, 0.8], [0.8, 0.0, 0.8]]}],
                        "weight": 0.5,
                        "drag": 0.8,
                    },
                },
            },
        })
        meta["actual_tris"] = actual_tris

    elif axis == "rigid":
        # N rigid stones simulated via `rendom bake`
        n = int(value)
        sc = _base_scene("rigid", frame, [0, -10.0, 3.5], [0, 0, 1.5], seconds=2.0)
        tbl = assets.write_rigid_pieces_rtab(out_dir, f"stones_{n}", n)
        cols = max(2, int(round(n ** (1.0 / 3.0))))
        layers_z = max(1, int(math.ceil(n / (cols * cols))))
        h_tot = max(0.5, layers_z * 0.32)
        w_tot = max(1.0, cols * 0.44)
        sc["objects"].append({
            "name": "pile",
            "class": "free",
            "size_reason": "rigid body simulation pile",
            "size": [w_tot, w_tot, h_tot],
            "at": [0, 0, 0.5 * h_tot],
            "look": "obj_mat",
            "build": {
                "kind": "pieces",
                "table": tbl,
                "operators": [{"name": "crash", "operator": "simulate", "set": {"at": 0.0, "burst": 8.0, "seconds": 1.5}}],
            },
        })
        meta["rigid_bodies"] = n

    elif axis == "sdf_forms":
        # value = "count:octaves" or int count of named field boxes sharing film.distance
        if isinstance(value, str) and ":" in value:
            n_fields, octaves = [int(x) for x in value.split(":")]
        else:
            n_fields, octaves = int(value), 4
        # Write a clean parametric film distance shader
        slang_path = os.path.join(out_dir, "field.slang")
        slang = f"""import film;
float hash31(float3 p) {{
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}}
float fbm(float3 p) {{
    float a = 0.0, amp = 0.12;
    for (int i = 0; i < {octaves}; i++) {{
        a += amp * (sin(p.x) * cos(p.y) * sin(p.z));
        p = p * 2.03 + float3(1.7, 2.3, 0.9);
        amp *= 0.5;
    }}
    return a;
}}
Field film_distance(float3 place, Moment moment) {{
    float best = 1e6;
    uint best_id = 0;
    float3 best_p = place;
    int cols = {max(1, int(math.ceil(math.sqrt(n_fields))))};
    int rows = {max(1, int(math.ceil(n_fields / max(1, int(math.ceil(math.sqrt(n_fields)))))))};
    for (int i = 0; i < {n_fields}; i++) {{
        float gx = float(i % cols) - 0.5 * float(cols - 1);
        float gy = float(i / cols) - 0.5 * float(rows - 1);
        float3 c = float3(gx * 1.6, gy * 1.6, 0.7);
        float3 q = place - c;
        float d = length(q) - 0.55 + fbm(q * 3.5);
        if (d < best) {{ best = d; best_p = q; best_id = 1; }}
    }}
    Field f = {{ best, best_id, best_p }};
    return f;
}}
"""
        with open(slang_path, "w", encoding="utf-8") as fh:
            fh.write(slang)

        cols = max(1, int(math.ceil(math.sqrt(n_fields))))
        span = max(5.0, cols * 1.8)
        sc = _base_scene("sdf_forms", frame, [0, -span * 1.15 - 3.5, span * 0.45 + 1.5], [0, 0, 0.7])
        sc["film"] = {"distance": "field.slang"}
        sc["objects"].append({
            "name": "sdf_cloud",
            "class": "free",
            "size_reason": "distance field effects benchmark",
            "size": [span + 1.5, span + 1.5, 1.8],
            "at": [0, 0, 0.9],
            "look": "obj_mat",
            "build": {"kind": "field"},
        })
        meta["fields"] = n_fields
        meta["octaves"] = octaves

    elif axis == "film_length":
        # Test film duration in seconds (24 fps): 1s, 60s, 600s, 3600s, 36000s, 45000s (past i32::MAX ticks!)
        secs = float(value)
        sc = _base_scene("film_length", frame, [0, -6.5, 2.0], [0, 0, 1.0], seconds=secs)
        sc["objects"].append({
            "name": "marker",
            "class": "free",
            "size_reason": "film length marker pillar",
            "size": [1.0, 1.0, 1.8],
            "at": [0, 0, 0.9],
            "look": "obj_mat",
        })
        meta["seconds"] = secs
        meta["frames_at_24fps"] = int(round(secs * 24.0))
        meta["ticks"] = int(round(secs * 48000.0))

    else:
        raise ValueError(f"Unknown Part A axis: {axis}")

    scene_path = os.path.join(out_dir, "scene.json")
    time_path = os.path.join(out_dir, "time.json")
    _write_json(scene_path, sc)
    _write_json(time_path, _base_time(seconds=float(meta.get("seconds", 4.0))))
    meta["scene"] = scene_path
    meta["time"] = time_path
    return meta


PART_B_SCENES = [
    ("01_skin_closeup", "Skin close-up"),
    ("02_hair_fur", "Long hair and fur"),
    ("03_water_wave_splash", "Water surface, wave, splash"),
    ("04_glass_refract_caustics", "Glass with refraction & caustics"),
    ("05_brushed_metal_carpaint", "Brushed metal & car paint"),
    ("06_thin_fabric_backlight", "Thin fabric with light through it"),
    ("07_dense_foliage", "Dense foliage"),
    ("08_fire_smoke", "Fire and smoke"),
    ("09_snow_wet_ground", "Snow and wet ground"),
    ("10_dark_room_candle", "Dark room by one candle (noise)"),
    ("11_big_city_night", "Big city view at night"),
    ("12_sharp_mirror", "Sharp mirror"),
    ("13_text_letters", "Text (3D letters & flat sign)"),
    ("14_mblur_dof_thin", "Motion blur & DoF on thin things"),
    ("15_fine_lines_flicker", "Fine lines at a distance (flicker)"),
]


def build_part_b_scene(slug: str, out_dir: str, frame: list[int] | None = None) -> dict[str, Any]:
    """Generate one honest 1080p Part B test scene."""
    frame = frame or [1920, 1080]
    os.makedirs(out_dir, exist_ok=True)
    seconds = 2.0
    extra_cli: list[list[str]] = []
    sc_name = f"b_{slug}"

    if slug == "01_skin_closeup":
        # Close-up backlit warm head/sphere with skin texture + normal map (probing lack of SSS)
        png = assets.make_texture_png(1024, 1024, "skin", seed=7)
        nrm = assets.make_texture_png(1024, 1024, "skin_normal", seed=7)
        glb = "meshes/head.glb"
        dig, _ = assets.write_sphere_glb(os.path.join(out_dir, glb), 64, 48, radius=0.14, roughness=0.42, base_png=png, normal_png=nrm, bump_amp=0.004)
        sc = _base_scene(sc_name, frame, [0, -0.58, 1.55], [0, 0, 1.52], vfov=30.0, seconds=seconds)
        sc["looks"]["sun"]["values"] = {"direction": [0.45, 0.72, 0.52], "strength": 3.8, "colour": [1.0, 0.90, 0.78], "size": 3.0}
        sc["looks"]["fill_lamp"] = {"kind": "light.small", "values": {"place": [-0.5, -0.6, 1.65], "strength": 0.45, "colour": [0.85, 0.9, 1.0]}}
        sc["objects"].append({"name": "head_probe", "class": "free", "size_reason": "skin close-up probe", "size": [0.24, 0.24, 0.28], "at": [0, 0, 1.52], "hangs": "portrait head on invisible bust", "build": {"kind": "mesh", "file": glb, "digest": dig}})
        # Ear-like thin lobe to reveal missing backlit subsurface glow
        sc["objects"].append({"name": "ear_probe", "class": "free", "size_reason": "thin skin ear probe", "size": [0.04, 0.015, 0.07], "at": [0.125, -0.01, 1.52], "hangs": "attached to head_probe", "into": ["head_probe"], "build": {"kind": "mesh", "file": glb, "digest": dig}})

    elif slug == "02_hair_fur":
        # Layered alpha-cutout hair cards draped around a head sphere (probing absence of hair curves/Marschner BSDF)
        png = assets.make_texture_png(512, 512, "hair_cards", seed=11)
        glb = "meshes/hair.glb"
        dig, _ = assets.write_grid_glb(os.path.join(out_dir, glb), 12, 16, width=0.55, height=0.75, depth=0.05, wavy=True, layers=8, layer_spacing=0.025, alpha_mode="MASK", alpha_cutoff=0.5, base_png=png, roughness=0.35)
        s_glb = "meshes/core.glb"
        s_dig, _ = assets.write_sphere_glb(os.path.join(out_dir, s_glb), 32, 24, radius=0.14, base_color=(0.18, 0.12, 0.08, 1.0), roughness=0.55)
        sc = _base_scene(sc_name, frame, [0, -1.5, 1.35], [0, 0, 1.25], vfov=32.0, seconds=seconds)
        sc["looks"]["sun"]["values"] = {"direction": [0.3, 0.7, 0.65], "strength": 3.2, "colour": [1.0, 0.94, 0.85], "size": 2.5}
        sc["objects"].append({"name": "core", "class": "free", "size_reason": "hair probe core", "size": [0.28, 0.28, 0.28], "at": [0, 0.08, 1.32], "hangs": "portrait head", "build": {"kind": "mesh", "file": s_glb, "digest": s_dig}})
        sc["objects"].append({"name": "hair_layers", "class": "free", "size_reason": "hair card stack", "size": [0.55, 0.22, 0.75], "at": [0, -0.02, 1.18], "hangs": "draped from head", "into": ["core"], "build": {"kind": "mesh", "file": glb, "digest": dig}})

    elif slug == "03_water_wave_splash":
        # Built-in choppy water + wave mesh + water_spray dust points
        sc = _base_scene(sc_name, frame, [0, -12.0, 2.6], [0, 2.0, 0.4], vfov=34.0, seconds=seconds)
        sc["looks"]["sea"] = {"preset": "choppy_water"}
        sc["looks"]["spray"] = {"preset": "water_spray"}
        sc["looks"]["moon"] = {"preset": "full_moon"}
        sc["looks"]["sky"] = {"preset": "dawn_sky"}
        sc["objects"][0]["look"] = "sea"
        glb = "meshes/wave.glb"
        dig, _ = assets.write_grid_glb(os.path.join(out_dir, glb), 64, 32, width=8.0, height=2.2, depth=0.65, wavy=True, base_color=(0.10, 0.22, 0.30, 1.0), roughness=0.05)
        sc["objects"].append({"name": "wave_crest", "class": "free", "size_reason": "breaking wave mesh", "size": [8.0, 1.4, 1.8], "at": [0, 2.0, 0.9], "look": "sea", "build": {"kind": "mesh", "file": glb, "digest": dig}})
        tbl = assets.write_points_rtab(out_dir, "splash", 12000, box=(6.0, 1.5, 1.8), radius=0.025, seed=33)
        sc["objects"].append({"name": "splash", "class": "free", "size_reason": "water splash spray", "size": [6.0, 1.5, 1.8], "at": [0, 1.6, 1.2], "hangs": "airborne spray", "into": ["wave_crest"], "look": "spray", "build": {"kind": "points", "table": tbl, "operators": []}})

    elif slug == "04_glass_refract_caustics":
        # Attempt glass sphere + goblet using glTF BLEND + smooth shiny plain material (exposes lack of refraction/transmission/caustics)
        png = assets.make_texture_png(256, 256, "alpha_glass_grid", seed=4)
        g_glb = "meshes/glass_pane.glb"
        g_dig, _ = assets.write_grid_glb(os.path.join(out_dir, g_glb), 8, 8, width=1.1, height=1.2, depth=0.02, wavy=False, alpha_mode="BLEND", base_color=(0.82, 0.94, 1.0, 0.35), roughness=0.04, base_png=png)
        s_glb = "meshes/glass_ball.glb"
        s_dig, _ = assets.write_sphere_glb(os.path.join(out_dir, s_glb), 48, 36, radius=0.42, base_color=(0.85, 0.96, 1.0, 0.25), roughness=0.03)
        c_png = assets.make_texture_png(512, 512, "checker", seed=2)
        bg_glb = "meshes/checker.glb"
        bg_dig, _ = assets.write_grid_glb(os.path.join(out_dir, bg_glb), 4, 4, width=4.0, height=2.5, depth=0.02, wavy=False, base_png=c_png)
        sc = _base_scene(sc_name, frame, [0, -3.6, 1.15], [0, 0, 0.72], vfov=34.0, seconds=seconds)
        sc["looks"]["sun"]["values"] = {"direction": [-0.5, -0.35, 0.78], "strength": 4.0, "colour": [1.0, 0.98, 0.92], "size": 0.6}
        sc["looks"]["finish"] = {"kind": "picture.finish", "values": {"bounces": 2}}
        sc["objects"].append({"name": "checker_bg", "class": "free", "size_reason": "refraction checker backdrop", "size": [4.0, 0.05, 2.5], "at": [0, 1.6, 1.25], "build": {"kind": "mesh", "file": bg_glb, "digest": bg_dig}})
        sc["objects"].append({"name": "glass_ball", "class": "free", "size_reason": "glass sphere probe", "size": [0.84, 0.84, 0.84], "at": [-0.65, 0.0, 0.42], "build": {"kind": "mesh", "file": s_glb, "digest": s_dig}})
        sc["objects"].append({"name": "glass_pane", "class": "free", "size_reason": "glass pane probe", "size": [1.1, 0.05, 1.2], "at": [0.68, 0.0, 0.6], "build": {"kind": "mesh", "file": g_glb, "digest": g_dig}})

    elif slug == "05_brushed_metal_carpaint":
        # Left: brushed metal cylinder/sphere with normal grooves; Right: car paint glossy metallic sphere (no anisotropy / no clearcoat dual lobe)
        bnrm = assets.make_texture_png(1024, 1024, "brushed_normal", seed=5)
        m_glb = "meshes/brushed.glb"
        m_dig, _ = assets.write_sphere_glb(os.path.join(out_dir, m_glb), 64, 48, radius=0.45, base_color=(0.82, 0.84, 0.86, 1.0), metallic=1.0, roughness=0.28, normal_png=bnrm)
        c_glb = "meshes/carpaint.glb"
        c_dig, _ = assets.write_sphere_glb(os.path.join(out_dir, c_glb), 64, 48, radius=0.45, base_color=(0.75, 0.06, 0.08, 1.0), metallic=0.65, roughness=0.06)
        sc = _base_scene(sc_name, frame, [0, -3.2, 1.05], [0, 0, 0.52], vfov=32.0, seconds=seconds)
        sc["looks"]["finish"] = {"kind": "picture.finish", "values": {"bounces": 2}}
        sc["looks"]["key_spot"] = {"kind": "light.small", "values": {"place": [1.4, -1.6, 2.2], "strength": 12.0, "colour": [1.0, 0.97, 0.92]}}
        sc["objects"].append({"name": "brushed", "class": "free", "size_reason": "brushed metal probe", "size": [0.9, 0.9, 0.9], "at": [-0.62, 0, 0.45], "build": {"kind": "mesh", "file": m_glb, "digest": m_dig}})
        sc["objects"].append({"name": "carpaint", "class": "free", "size_reason": "car paint probe", "size": [0.9, 0.9, 0.9], "at": [0.62, 0, 0.45], "build": {"kind": "mesh", "file": c_glb, "digest": c_dig}})

    elif slug == "06_thin_fabric_backlight":
        # Thin curtain sheet directly between camera and strong sun + lamp behind it (exposes lack of thin-surface transmission)
        glb = "meshes/curtain.glb"
        dig, _ = assets.write_grid_glb(os.path.join(out_dir, glb), 32, 32, width=1.8, height=2.2, depth=0.14, wavy=True, base_color=(0.92, 0.86, 0.78, 1.0), roughness=0.88)
        sc = _base_scene(sc_name, frame, [0, -4.0, 1.2], [0, 0, 1.15], vfov=34.0, seconds=seconds)
        sc["looks"]["sun"]["values"] = {"direction": [0.05, 0.95, 0.30], "strength": 4.5, "colour": [1.0, 0.88, 0.72], "size": 2.0}
        sc["looks"]["back_lamp"] = {"kind": "light.small", "values": {"place": [0.0, 1.2, 1.3], "strength": 28.0, "colour": [1.0, 0.82, 0.55]}}
        sc["objects"].append({"name": "curtain", "class": "free", "size_reason": "backlit thin fabric probe", "size": [1.8, 0.16, 2.2], "at": [0, 0, 1.1], "build": {"kind": "mesh", "file": glb, "digest": dig}})

    elif slug == "07_dense_foliage":
        # Dense canopy of alpha-cutout leaf cards (10 layers x 9 clusters)
        png = assets.make_texture_png(512, 512, "alpha_leaf", seed=7)
        glb = "meshes/canopy.glb"
        dig, _ = assets.write_grid_glb(os.path.join(out_dir, glb), 12, 12, width=2.2, height=2.2, depth=0.25, wavy=True, layers=10, layer_spacing=0.14, alpha_mode="MASK", alpha_cutoff=0.5, base_png=png, roughness=0.62)
        sc = _base_scene(sc_name, frame, [0, -7.5, 2.4], [0, 0, 1.8], vfov=36.0, seconds=seconds)
        names_all = [f"bush_{k}" for k in range(9)]
        for i in range(9):
            gx = (i % 3 - 1) * 1.65
            gy = (i // 3 - 1) * 1.4
            sc["objects"].append({"name": f"bush_{i}", "class": "free", "size_reason": "dense foliage cluster", "size": [2.2, 1.5, 2.2], "at": [gx, gy, 1.1 + (i % 2) * 0.35], "hangs": "canopy foliage cluster", "into": [x for x in names_all if x != f"bush_{i}"], "yaw": i * 37, "build": {"kind": "mesh", "file": glb, "digest": dig}})

    elif slug == "08_fire_smoke":
        # Attempt fire + smoke with built-in sparks/embers dust + ground_mist fog (exposes lack of volumetric fire/smoke grid)
        sc = _base_scene(sc_name, frame, [0, -7.5, 1.8], [0, 0, 1.6], vfov=34.0, seconds=seconds)
        sc["looks"]["sun"]["values"]["strength"] = 0.25
        sc["looks"]["sky"] = {"preset": "night_sky"}
        sc["looks"]["fog"] = {"kind": "air.fog", "values": {"dense": 0.08, "height": 4.5, "patches": 0.9, "patch_size": 2.2, "key": 0.8, "colour": [0.15, 0.14, 0.14]}}
        sc["looks"]["fire_lamp"] = {"kind": "light.small", "values": {"place": [0, 0, 0.9], "strength": 24.0, "colour": [1.0, 0.42, 0.08]}}
        sc["looks"]["ember_look"] = {"preset": "embers"}
        sc["looks"]["spark_look"] = {"preset": "sparks"}
        sc["looks"]["smoke_look"] = {"kind": "material.dust", "values": {"bright": 0.9, "glow": 0.0, "colour": [0.22, 0.22, 0.24], "size": 2.5}}
        sc["objects"].append({"name": "log_a", "class": "block", "size": [1.2, 0.22, 0.22], "at": [0, 0, 0.11], "yaw": 20, "look": "obj_mat"})
        t1 = assets.write_points_rtab(out_dir, "fire_core", 15000, box=(0.8, 0.8, 1.4), radius=0.04, seed=81)
        t2 = assets.write_points_rtab(out_dir, "smoke_plume", 25000, box=(1.8, 1.8, 3.2), radius=0.09, seed=82)
        sc["objects"].append({"name": "fire_pts", "class": "free", "size_reason": "fire particle core", "size": [0.8, 0.8, 1.4], "at": [0, 0, 0.9], "hangs": "rising flames", "into": ["log_a", "smoke_pts"], "look": "ember_look", "build": {"kind": "points", "table": t1, "operators": []}})
        sc["objects"].append({"name": "smoke_pts", "class": "free", "size_reason": "smoke particle plume", "size": [1.8, 1.8, 3.2], "at": [0, 0, 2.4], "hangs": "rising smoke", "into": ["fire_pts"], "look": "smoke_look", "build": {"kind": "points", "table": t2, "operators": []}})

    elif slug == "09_snow_wet_ground":
        # Built-in snowy_slate + wet_slate + falling_snow (engine strength test!)
        sc = _base_scene(sc_name, frame, [0, -10.5, 3.0], [0, 0, 1.4], vfov=34.0, seconds=seconds)
        sc["looks"]["wet_floor"] = {"preset": "wet_slate", "values": {"soaked": 0.95, "snow": 0.25}}
        sc["looks"]["snow_stone"] = {"preset": "snowy_slate", "values": {"snow": 0.85, "soaked": 0.4}}
        sc["looks"]["sky"] = {"preset": "night_sky"}
        sc["looks"]["sun"] = {"preset": "moonlight"}
        sc["looks"]["lamp_warm"] = {"preset": "candle_lamp", "values": {"place": [-2.2, -1.5, 2.2], "strength": 18.0}}
        sc["looks"]["snow_air"] = {"preset": "falling_snow"}
        sc["looks"]["finish"] = {"kind": "picture.finish", "values": {"bounces": 2}}
        sc["objects"][0]["look"] = "wet_floor"
        sc["objects"].append({"name": "keep", "class": "free", "size_reason": "snowy small tower", "size": [3.5, 3.5, 5.0], "at": [0.4, 1.2, 2.5], "yaw": 22, "look": "snow_stone"})
        sc["objects"].append({"name": "wall", "class": "wall", "size": [6.0, 0.8, 1.4], "at": [-1.2, -2.2, 0.7], "yaw": -10, "look": "snow_stone"})
        tbl = assets.write_points_rtab(out_dir, "snowflakes", 18000, box=(14.0, 14.0, 8.0), radius=0.02, seed=91)
        sc["objects"].append({"name": "snow_pts", "class": "free", "size_reason": "falling snow", "size": [14.0, 14.0, 8.0], "at": [0, 0, 4.0], "into": ["keep", "wall"], "look": "snow_air", "build": {"kind": "points", "table": tbl, "operators": []}})

    elif slug == "10_dark_room_candle":
        # Enclosed dark room lit ONLY by one small candle lamp + multi-bounce indirect (noise stress test!)
        sc = _base_scene(sc_name, frame, [0, -3.4, 1.45], [0, 1.0, 1.05], vfov=45.0, seconds=seconds)
        sc["looks"]["sun"]["values"]["strength"] = 0.0
        sc["looks"]["sky"]["values"] = {"low": [0, 0, 0], "high": [0, 0, 0], "fill": [0, 0, 0]}
        sc["looks"]["wall_mat"] = {"kind": "material.plain", "values": {"colour": [0.22, 0.19, 0.17], "roughness": 0.85}}
        sc["looks"]["table_mat"] = {"kind": "material.plain", "values": {"colour": [0.14, 0.10, 0.08], "roughness": 0.35}}
        sc["looks"]["candle_glow"] = {"kind": "material.plain", "values": {"colour": [1.0, 0.7, 0.3], "roughness": 0.8, "glow": [12.0, 6.5, 2.0]}}
        sc["looks"]["candle"] = {"kind": "light.small", "values": {"place": [0.0, 0.2, 1.05], "strength": 2.8, "colour": [1.0, 0.56, 0.20]}}
        sc["looks"]["finish"] = {"kind": "picture.finish", "values": {"bounces": 2}}
        sc["objects"][0]["look"] = "wall_mat"
        # Room box (back, left, right, ceiling)
        sc["objects"].append({"name": "back_wall", "class": "wall", "size": [5.8, 0.2, 3.2], "at": [0, 2.8, 1.6], "look": "wall_mat"})
        sc["objects"].append({"name": "left_wall", "class": "wall", "size": [0.2, 7.0, 3.2], "at": [-3.0, -0.5, 1.6], "look": "wall_mat"})
        sc["objects"].append({"name": "right_wall", "class": "wall", "size": [0.2, 7.0, 3.2], "at": [3.0, -0.5, 1.6], "look": "wall_mat"})
        sc["objects"].append({"name": "ceiling", "class": "stage", "size": [6.4, 7.2, 0.2], "at": [0, -0.5, 3.3], "hangs": "room ceiling supported by walls", "look": "wall_mat"})
        sc["objects"].append({"name": "table", "class": "table_top", "size": [1.4, 0.9, 0.75], "at": [0, 0.2, 0.375], "look": "table_mat"})
        sc["objects"].append({"name": "pillar_occ", "class": "block", "size": [0.35, 0.35, 1.2], "at": [-1.2, 0.9, 0.6], "look": "wall_mat"})
        sc["objects"].append({"name": "flame", "class": "free", "size_reason": "candle flame", "size": [0.03, 0.03, 0.06], "at": [0, 0.2, 0.78], "look": "candle_glow"})

    elif slug == "11_big_city_night":
        # Skyline of 64 towers with glowing pane windows + night sky + haze + reflections on wet floor
        sc = _base_scene(sc_name, frame, [0, -48.0, 22.0], [0, 12.0, 8.0], vfov=36.0, seconds=seconds)
        sc["looks"]["sky"] = {"preset": "night_sky"}
        sc["looks"]["sun"] = {"preset": "moonlight", "values": {"strength": 0.45}}
        sc["looks"]["fog"] = {"preset": "clear_night", "values": {"haze": 0.0045, "dense": 0.008, "height": 8.0}}
        sc["looks"]["bldg"] = {"preset": "wet_slate", "values": {"soaked": 0.35}}
        sc["looks"]["win_warm"] = {"preset": "candle_window", "values": {"cast": 4.0, "glow": 2.4}}
        sc["looks"]["win_cool"] = {"preset": "cool_window", "values": {"cast": 3.0, "glow": 2.0}}
        sc["looks"]["water"] = {"preset": "still_water"}
        sc["looks"]["finish"] = {"kind": "picture.finish", "values": {"bounces": 1, "bloom": 0.14}}
        sc["objects"][0]["look"] = "water"
        for r in range(8):
            for c in range(8):
                h = 10.0 + ((r * 7 + c * 13) % 7) * 5.2
                w = 4.2 + ((r + c) % 3) * 1.1
                x = (c - 3.5) * 9.5 + ((r % 2) * 2.2)
                y = r * 9.5 - 6.0
                sc["objects"].append({"name": f"b_{r}_{c}", "class": "tower", "size": [w, w, h], "at": [x, y, 0.5 * h], "look": "bldg"})
                sc["objects"].append({
                    "name": f"w_{r}_{c}",
                    "class": "free",
                    "size_reason": "skyscraper window facade",
                    "size": [w * 0.72, 0.12, h * 0.78],
                    "at": [x, y - 0.5 * w - 0.08, 0.52 * h],
                    "hangs": "mounted on facade",
                    "look": "win_warm" if (r + c) % 2 == 0 else "win_cool",
                })

    elif slug == "12_sharp_mirror":
        # Flat mirror slab (roughness=0.0, mirror=1.0, metal=1.0) reflecting colourful objects + text/stripes
        sc = _base_scene(sc_name, frame, [0.4, -5.2, 1.5], [0, 0.8, 1.2], vfov=34.0, seconds=seconds)
        sc["looks"]["mirror_mat"] = {"kind": "material.plain", "values": {"colour": [0.96, 0.96, 0.98], "roughness": 0.03, "metal": 1.0, "mirror": 0.2}}
        sc["looks"]["red_mat"] = {"kind": "material.plain", "values": {"colour": [0.85, 0.12, 0.12], "roughness": 0.35}}
        sc["looks"]["blue_mat"] = {"kind": "material.plain", "values": {"colour": [0.12, 0.35, 0.88], "roughness": 0.35}}
        sc["looks"]["gold_mat"] = {"kind": "material.plain", "values": {"colour": [0.92, 0.72, 0.18], "roughness": 0.25, "metal": 0.9}}
        sc["looks"]["finish"] = {"kind": "picture.finish", "values": {"bounces": 2}}
        sc["objects"].append({"name": "mirror_wall", "class": "wall", "size": [3.6, 0.15, 2.4], "at": [0, 1.6, 1.2], "yaw": -8, "look": "mirror_mat"})
        sc["objects"].append({"name": "pillar_red", "class": "block", "size": [0.5, 0.5, 1.4], "at": [-0.9, -1.2, 0.7], "yaw": 20, "look": "red_mat"})
        sc["objects"].append({"name": "pillar_blue", "class": "block", "size": [0.45, 0.45, 1.0], "at": [0.65, -0.8, 0.5], "yaw": -15, "look": "blue_mat"})
        sc["objects"].append({"name": "pillar_gold", "class": "block", "size": [0.35, 0.35, 0.7], "at": [-0.15, -1.5, 0.35], "look": "gold_mat"})

    elif slug == "13_text_letters":
        # Built-in `rendom scene letters add` for 3D solid beveled text + flat glowing sign
        sc = _base_scene(sc_name, frame, [0, -6.5, 1.6], [0, 0, 1.25], vfov=32.0, seconds=seconds)
        sc["looks"]["sign_glow"] = {"kind": "material.plain", "values": {"colour": [0.95, 0.92, 0.80], "roughness": 0.4, "glow": [1.8, 1.6, 1.2]}}
        sc["objects"].append({"name": "back_board", "class": "wall", "size": [5.5, 0.25, 2.6], "at": [0, 0.6, 1.3], "look": "floor_mat"})
        extra_cli = [
            ["scene", "letters", "add", "title_3d", "text=LIMITS\nTEST 2026", "height=0.62", "depth=0.14", "bevel=0.015", "on=floor", "at=[0,-0.4,0]", "yaw=-15", "look=obj_mat", "--by", "kelvin"],
            ["scene", "letters", "add", "sign_flat", "text=SHARP TEXT", "height=0.35", "depth=0", "at=[0,0.42,2.05]", "look=sign_glow", "hangs=mounted on board", "--by", "kelvin"],
        ]

    elif slug == "14_mblur_dof_thin":
        # Fast-moving thin poles + shallow DoF (aperture=0.18, shutter=0.5)
        sc = _base_scene(sc_name, frame, [0, -6.0, 1.4], [0, 0, 1.2], vfov=34.0, seconds=seconds, shutter=0.5, aperture=0.18, focus=6.0)
        sc["looks"]["wire_mat"] = {"kind": "material.plain", "values": {"colour": [0.92, 0.82, 0.22], "roughness": 0.3}}
        sc["looks"]["bg_mat"] = {"kind": "material.plain", "values": {"colour": [0.22, 0.55, 0.85], "roughness": 0.4}}
        # Foreground thin bars (out of focus)
        for i in range(5):
            sc["objects"].append({"name": f"fg_bar_{i}", "class": "free", "size_reason": "thin foreground rod", "size": [0.025, 0.025, 2.2], "at": [(i - 2) * 0.45, -3.2, 1.1], "look": "wire_mat"})
        # Fast-moving thin bar at focal plane using arrival operator across t=0..1s
        sc["objects"].append({
            "name": "fast_rod",
            "class": "free",
            "size_reason": "fast moving thin bar",
            "size": [0.04, 0.04, 2.0],
            "at": [1.8, 0.0, 1.0],
            "look": "wire_mat",
            "build": {
                "kind": "solid",
                "extra": {"start_place": {"vec3": [[-3.6, 0.0, 0.0]]}, "spin": {"vec3": [[0.0, 0.0, 0.0]]}, "lift": {"f32": [0.0]}, "arrive": {"i32": [0]}},
                "operators": [{"name": "zip", "operator": "arrival", "set": {"land": 1.0, "flight": 1.0, "power": 1.0}}],
            },
        })
        # Background thin fence (out of focus behind)
        for i in range(9):
            sc["objects"].append({"name": f"bg_bar_{i}", "class": "free", "size_reason": "thin background picket", "size": [0.04, 0.04, 2.6], "at": [(i - 4) * 0.55, 5.5, 1.3], "look": "bg_mat"})

    elif slug == "15_fine_lines_flicker":
        # Thin geometric railings + high-frequency striped wall at 22m with slow camera pan (for short flicker clip!)
        png = assets.make_texture_png(1024, 1024, "fine_stripes", seed=15)
        glb = "meshes/stripes.glb"
        dig, _ = assets.write_grid_glb(os.path.join(out_dir, glb), 4, 4, width=8.0, height=3.5, depth=0.02, wavy=False, base_png=png)
        sc = _base_scene(sc_name, frame, [-0.6, -22.0, 2.2], [0, 0, 1.6], vfov=30.0, seconds=seconds, cam_end_pos=[0.6, -22.0, 2.2])
        sc["looks"]["bar_mat"] = {"kind": "material.plain", "values": {"colour": [0.92, 0.92, 0.95], "roughness": 0.25}}
        sc["objects"].append({"name": "striped_wall", "class": "free", "size_reason": "high-frequency line texture wall", "size": [8.0, 0.08, 3.5], "at": [0, 2.5, 1.75], "build": {"kind": "mesh", "file": glb, "digest": dig}})
        # 40 thin geometric pickets (1.5 cm wide at 22m -> ~1.2 px wide, classic aliasing/flicker edge!)
        for i in range(40):
            sc["objects"].append({"name": f"picket_{i:02d}", "class": "free", "size_reason": "thin distant railing bar", "size": [0.016, 0.016, 2.6], "at": [(i - 19.5) * 0.16, 0.0, 1.3], "look": "bar_mat"})

    else:
        raise ValueError(f"Unknown Part B scene: {slug}")

    scene_path = os.path.join(out_dir, "scene.json")
    time_path = os.path.join(out_dir, "time.json")
    _write_json(scene_path, sc)
    _write_json(time_path, _base_time(seconds=seconds))
    return {"slug": slug, "scene": scene_path, "time": time_path, "extra_cli": extra_cli}
