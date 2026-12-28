"""Forest & foliage limits benchmark: 50,000 trees (with cutout twigs) + 1,000,000 small plants.

Isolates each bottleneck in `fast` (1080p and 4K) and `final` (any-hit cutout check):
  - Instanced mesh copies scaling (1k / 10k / 50k trees x 4k tris via Build::Copies)
  - Triangle count vs draw-call/instance overhead (50k x 12-tri impostor vs 50k x 4k-tri)
  - Distance-merged LOD mix (500 near 4k-tri + 4.5k mid 400-tri + 45k far 12-tri)
  - Shadow ray / TLAS cost (casts=true vs casts=false on dense crowns)
  - Alpha-cutout any-hit cost (MASK cutout twigs vs opaque solid crowns in final & fast)
  - 1,000,000 small ground plants at 1080p and 4K
  - Combined forest (50,000 trees + 1,000,000 small plants in one scene)
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import subprocess
import sys
from typing import Any

import numpy as np

from . import assets, runner, scenes


def _make_tree_glb(path: str, twig_cards: int, alpha_cutout: bool = True, seed: int = 11) -> tuple[str, int]:
    """Generate a tree .glb: 1 tapered trunk + `twig_cards` crossed foliage cards (2 tris each)."""
    if os.path.exists(path):
        # Quick triangle count estimate without rebuilding if already cached
        return assets.sha256_file(path), 16 + twig_cards * 2

    rng = np.random.default_rng(seed)
    pos_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    uv_list: list[np.ndarray] = []
    idx_list: list[np.ndarray] = []
    vbase = 0

    # Tapered 8-sided trunk (16 tris), glTF Y-up (Y in [0, 10])
    segs = 8
    ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False, dtype=np.float32)
    ca, sa = np.cos(ang), np.sin(ang)
    p_bot = np.stack([0.28 * ca, np.zeros(segs, np.float32), 0.28 * sa], axis=1)
    p_top = np.stack([0.08 * ca, np.full(segs, 7.5, np.float32), 0.08 * sa], axis=1)
    n_ring = np.stack([ca, np.zeros(segs, np.float32), sa], axis=1)
    uv_bot = np.stack([ang / (2.0 * math.pi), np.zeros(segs, np.float32)], axis=1)
    uv_top = np.stack([ang / (2.0 * math.pi), np.ones(segs, np.float32)], axis=1)
    pos_list.extend([p_bot, p_top])
    nrm_list.extend([n_ring, n_ring])
    uv_list.extend([uv_bot, uv_top])
    t_idx = []
    for i in range(segs):
        j = (i + 1) % segs
        a, b, c, d = vbase + i, vbase + j, vbase + segs + i, vbase + segs + j
        t_idx.extend([a, b, d, a, d, c])
    idx_list.append(np.array(t_idx, dtype=np.uint32))
    vbase += 2 * segs

    # Crown cards distributed inside a pine cone (Y in [2.0, 10.0], radius tapering 2.4 -> 0.25)
    if twig_cards > 0:
        h_frac = rng.random(twig_cards).astype(np.float32)
        cy = 2.0 + 8.0 * h_frac
        max_r = 2.4 * (1.0 - 0.85 * h_frac) + 0.25
        rad = max_r * np.sqrt(rng.random(twig_cards).astype(np.float32))
        theta = rng.uniform(0.0, 2.0 * math.pi, twig_cards).astype(np.float32)
        cx = rad * np.cos(theta)
        cz = rad * np.sin(theta)
        yaw = rng.uniform(0.0, 2.0 * math.pi, twig_cards).astype(np.float32)
        pitch = rng.uniform(-0.55, 0.55, twig_cards).astype(np.float32)
        half = (0.55 if twig_cards > 64 else (1.1 if twig_cards > 12 else 2.2))

        cyaw, syaw = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        ux = np.stack([cyaw, np.zeros_like(cyaw), -syaw], axis=1) * half
        vy = np.stack([syaw * sp, cp, cyaw * sp], axis=1) * half
        nrm = np.stack([syaw * cp, -sp, cyaw * cp], axis=1)
        ctr = np.stack([cx, cy, cz], axis=1)

        q0 = ctr - ux - vy
        q1 = ctr + ux - vy
        q2 = ctr + ux + vy
        q3 = ctr - ux + vy
        qpos = np.stack([q0, q1, q2, q3], axis=1).reshape(-1, 3).astype(np.float32)
        qnrm = np.repeat(nrm[:, None, :], 4, axis=1).reshape(-1, 3).astype(np.float32)
        quv = np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32), (twig_cards, 1))
        base = vbase + (np.arange(twig_cards, dtype=np.uint32) * 4)
        qidx = np.stack([base, base + 1, base + 2, base, base + 2, base + 3], axis=1).reshape(-1)
        pos_list.append(qpos)
        nrm_list.append(qnrm)
        uv_list.append(quv)
        idx_list.append(qidx)

    pos = np.concatenate(pos_list, axis=0)
    nrm = np.concatenate(nrm_list, axis=0)
    uv = np.concatenate(uv_list, axis=0)
    idx = np.concatenate(idx_list, axis=0)

    chunks: list[bytes] = []
    p_off, p_len = assets._append_chunk(chunks, pos.tobytes())
    n_off, n_len = assets._append_chunk(chunks, nrm.tobytes())
    u_off, u_len = assets._append_chunk(chunks, uv.tobytes())
    i_off, i_len = assets._append_chunk(chunks, idx.tobytes())

    views = [
        {"buffer": 0, "byteOffset": p_off, "byteLength": p_len},
        {"buffer": 0, "byteOffset": n_off, "byteLength": n_len},
        {"buffer": 0, "byteOffset": u_off, "byteLength": u_len},
        {"buffer": 0, "byteOffset": i_off, "byteLength": i_len},
    ]
    mat: dict[str, Any] = {
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.16, 0.30, 0.14, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.78,
        },
        "doubleSided": True,
    }
    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []
    if alpha_cutout:
        png = assets.make_texture_png(256, 256, pattern="alpha_leaf", seed=seed)
        img_off, img_len = assets._append_chunk(chunks, png)
        views.append({"buffer": 0, "byteOffset": img_off, "byteLength": img_len})
        images.append({"bufferView": len(views) - 1, "mimeType": "image/png"})
        textures.append({"source": 0})
        mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
        mat["alphaMode"] = "MASK"
        mat["alphaCutoff"] = 0.5

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0"},
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
        "materials": [mat],
        "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
             "min": [float(v) for v in pos.min(axis=0)], "max": [float(v) for v in pos.max(axis=0)]},
            {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(uv), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": len(idx), "type": "SCALAR"},
        ],
    }
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
    dig = assets._pack_glb(gltf, chunks, path)
    return dig, int(len(idx) // 3)


def _write_forest_copies_rtab(out_dir: str, name: str, count: int, span_x: float, y_min: float, y_max: float, seed: int) -> dict[str, str]:
    """Write a Build::Copies table placing `count` instances inside the camera's forward frustum."""
    import rendom_table

    rng = np.random.default_rng(seed)
    # Place inside a widening cone in front of camera at (0, -30, 18) looking toward +Y
    u = rng.random(count).astype(np.float32)
    y = y_min + (y_max - y_min) * np.sqrt(u)
    half_w = np.minimum(0.5 * span_x, 0.55 * (y + 30.0))
    x = rng.uniform(-1.0, 1.0, count).astype(np.float32) * half_w
    z = np.zeros(count, dtype=np.float32)
    place = np.stack([x, y, z], axis=1)
    scale = rng.uniform(0.75, 1.30, count).astype(np.float32)
    ids = np.arange(count, dtype=np.uint32) + np.uint32(1)
    seeds = (ids * np.uint32(2654435761) + np.uint32(seed)).astype(np.uint32)
    return rendom_table.write_table(
        out_dir,
        name,
        {
            "id": ("u32", ids),
            "seed": ("u32", seeds),
            "rest_place": ("vec3", place),
            "scale": ("f32", scale),
        },
        parameters={"count": count, "span_x": span_x, "y_min": y_min, "y_max": y_max},
        script="tools/limits/forest_limits.py",
    )


def prepare_case(case_id: str, res_name: str, out_root: str) -> dict[str, Any]:
    frame = runner.RES_MAP[res_name]
    sdir = os.path.join(out_root, "forest", f"{case_id}_{res_name}")
    os.makedirs(sdir, exist_ok=True)
    sc = scenes._base_scene(f"forest_{case_id}", frame, [0.0, -30.0, 18.0], [0.0, 120.0, 6.0], seconds=2.0)
    sc["objects"][0]["size"] = [2400.0, 2400.0, 0.5]
    sc["objects"][0]["at"] = [0.0, 800.0, -0.25]
    sc["looks"]["sun"]["values"]["direction"] = [-0.65, -0.40, 0.64]
    sc["looks"]["sun"]["values"]["size"] = 2.0
    sc["looks"]["plant_mat"] = {"kind": "material.plain", "values": {"colour": [0.14, 0.28, 0.12], "roughness": 0.85}}

    models: dict[str, Any] = {}
    meta: dict[str, Any] = {"case": case_id, "res": res_name}

    def add_tree_model(mname: str, twig_cards: int, cutout: bool, seed: int) -> int:
        glb_rel = f"meshes/{mname}.glb"
        dig, tris = _make_tree_glb(os.path.join(sdir, glb_rel), twig_cards=twig_cards, alpha_cutout=cutout, seed=seed)
        models[mname] = [{
            "name": f"{mname}_body",
            "class": "free",
            "size_reason": f"tree model {mname}",
            "size": [4.8, 4.8, 10.0],
            "at": [0.0, 0.0, 5.0],
            "build": {"kind": "mesh", "file": glb_rel, "digest": dig},
        }]
        return tris

    def add_plant_model() -> None:
        models["small_plant"] = [
            {"name": "blade_a", "class": "free", "size": [0.08, 0.04, 0.36], "at": [0.0, 0.0, 0.18], "look": "plant_mat"},
            {"name": "blade_b", "class": "free", "size": [0.04, 0.08, 0.30], "at": [0.04, -0.02, 0.15], "look": "plant_mat"},
            {"name": "blade_c", "class": "free", "size": [0.07, 0.05, 0.24], "at": [-0.04, 0.03, 0.12], "look": "plant_mat"},
        ]

    if case_id in ("trees_1k_4ktri", "trees_10k_4ktri", "trees_50k_4ktri"):
        n = {"trees_1k_4ktri": 1_000, "trees_10k_4ktri": 10_000, "trees_50k_4ktri": 50_000}[case_id]
        tris = add_tree_model("pine_4k", twig_cards=1992, cutout=True, seed=11)
        tbl = _write_forest_copies_rtab(sdir, f"trees_{n}", n, 1200.0, 0.0, 1200.0, seed=101)
        sc["objects"].append({
            "name": "forest_trees", "class": "free", "size_reason": f"{n} cutout trees",
            "size": [1250.0, 1250.0, 16.0], "at": [0.0, 600.0, 8.0], "look": "obj_mat",
            "build": {"kind": "copies", "of": ["pine_4k"], "table": tbl},
        })
        meta.update({"trees": n, "tris_per_tree": tris, "virtual_tris": n * tris, "cutout": True})

    elif case_id == "trees_50k_impostor_12tri":
        tris = add_tree_model("pine_imp", twig_cards=6, cutout=True, seed=12)
        tbl = _write_forest_copies_rtab(sdir, "trees_50k_imp", 50_000, 1200.0, 0.0, 1200.0, seed=101)
        sc["objects"].append({
            "name": "forest_trees", "class": "free", "size_reason": "50k impostor trees",
            "size": [1250.0, 1250.0, 16.0], "at": [0.0, 600.0, 8.0], "look": "obj_mat",
            "build": {"kind": "copies", "of": ["pine_imp"], "table": tbl},
        })
        meta.update({"trees": 50_000, "tris_per_tree": tris, "virtual_tris": 50_000 * tris, "cutout": True})

    elif case_id == "trees_50k_lod_mix":
        t_near = add_tree_model("pine_near", twig_cards=1992, cutout=True, seed=11)
        t_mid = add_tree_model("pine_mid", twig_cards=192, cutout=True, seed=13)
        t_far = add_tree_model("pine_far", twig_cards=6, cutout=True, seed=14)
        tbl_n = _write_forest_copies_rtab(sdir, "near_500", 500, 120.0, 0.0, 90.0, seed=201)
        tbl_m = _write_forest_copies_rtab(sdir, "mid_4500", 4500, 360.0, 90.0, 320.0, seed=202)
        tbl_f = _write_forest_copies_rtab(sdir, "far_45000", 45000, 1200.0, 320.0, 1200.0, seed=203)
        sc["objects"].extend([
            {"name": "trees_near", "class": "free", "size_reason": "500 near trees", "size": [140.0, 100.0, 16.0], "at": [0.0, 45.0, 8.0], "look": "obj_mat", "build": {"kind": "copies", "of": ["pine_near"], "table": tbl_n}},
            {"name": "trees_mid", "class": "free", "size_reason": "4500 mid trees", "size": [380.0, 240.0, 16.0], "at": [0.0, 205.0, 8.0], "into": ["trees_near"], "look": "obj_mat", "build": {"kind": "copies", "of": ["pine_mid"], "table": tbl_m}},
            {"name": "trees_far", "class": "free", "size_reason": "45000 far impostor trees", "size": [1250.0, 900.0, 16.0], "at": [0.0, 760.0, 8.0], "into": ["trees_mid"], "look": "obj_mat", "build": {"kind": "copies", "of": ["pine_far"], "table": tbl_f}},
        ])
        meta.update({"trees": 50_000, "virtual_tris": 500 * t_near + 4500 * t_mid + 45000 * t_far})

    elif case_id in ("trees_10k_cutout", "trees_10k_opaque", "trees_10k_noshadow"):
        cutout = case_id != "trees_10k_opaque"
        casts = case_id != "trees_10k_noshadow"
        tris = add_tree_model("pine_10k", twig_cards=1992, cutout=cutout, seed=15)
        tbl = _write_forest_copies_rtab(sdir, "trees_10k_cmp", 10_000, 400.0, 0.0, 400.0, seed=105)
        sc["objects"].append({
            "name": "forest_trees", "class": "free", "size_reason": "10k comparison trees",
            "size": [420.0, 420.0, 16.0], "at": [0.0, 200.0, 8.0], "look": "obj_mat", "casts": casts,
            "build": {"kind": "copies", "of": ["pine_10k"], "table": tbl},
        })
        meta.update({"trees": 10_000, "tris_per_tree": tris, "cutout": cutout, "casts": casts})

    elif case_id == "plants_1m_boxes":
        add_plant_model()
        tbl = _write_forest_copies_rtab(sdir, "plants_1m", 1_000_000, 600.0, 0.0, 600.0, seed=301)
        sc["objects"].append({
            "name": "ground_plants", "class": "free", "size_reason": "1M small plants",
            "size": [620.0, 620.0, 1.0], "at": [0.0, 300.0, 0.5], "look": "plant_mat",
            "build": {"kind": "copies", "of": ["small_plant"], "table": tbl},
        })
        meta.update({"plants": 1_000_000, "bodies": 3_000_000})

    elif case_id == "forest_50k_trees_1m_plants":
        t_near = add_tree_model("pine_near", twig_cards=1992, cutout=True, seed=11)
        t_mid = add_tree_model("pine_mid", twig_cards=192, cutout=True, seed=13)
        t_far = add_tree_model("pine_far", twig_cards=6, cutout=True, seed=14)
        add_plant_model()
        tbl_n = _write_forest_copies_rtab(sdir, "near_500", 500, 120.0, 0.0, 90.0, seed=201)
        tbl_m = _write_forest_copies_rtab(sdir, "mid_4500", 4500, 360.0, 90.0, 320.0, seed=202)
        tbl_f = _write_forest_copies_rtab(sdir, "far_45000", 45000, 1200.0, 320.0, 1200.0, seed=203)
        tbl_p = _write_forest_copies_rtab(sdir, "plants_1m", 1_000_000, 600.0, 0.0, 600.0, seed=301)
        sc["objects"].extend([
            {"name": "trees_near", "class": "free", "size_reason": "500 near trees", "size": [140.0, 100.0, 16.0], "at": [0.0, 45.0, 8.0], "look": "obj_mat", "build": {"kind": "copies", "of": ["pine_near"], "table": tbl_n}},
            {"name": "trees_mid", "class": "free", "size_reason": "4500 mid trees", "size": [380.0, 240.0, 16.0], "at": [0.0, 205.0, 8.0], "into": ["trees_near"], "look": "obj_mat", "build": {"kind": "copies", "of": ["pine_mid"], "table": tbl_m}},
            {"name": "trees_far", "class": "free", "size_reason": "45000 far trees", "size": [1250.0, 900.0, 16.0], "at": [0.0, 760.0, 8.0], "into": ["trees_mid"], "look": "obj_mat", "casts": False, "build": {"kind": "copies", "of": ["pine_far"], "table": tbl_f}},
            {"name": "ground_plants", "class": "free", "size_reason": "1M small plants", "size": [620.0, 620.0, 1.0], "at": [0.0, 300.0, 0.5], "into": ["trees_near", "trees_mid", "trees_far"], "look": "plant_mat", "casts": False, "build": {"kind": "copies", "of": ["small_plant"], "table": tbl_p}},
        ])
        meta.update({"trees": 50_000, "plants": 1_000_000, "virtual_tris": 500 * t_near + 4500 * t_mid + 45000 * t_far})

    elif case_id == "forest_50k_1m_casts_true":
        t_near = add_tree_model("pine_near", twig_cards=1992, cutout=True, seed=11)
        t_mid = add_tree_model("pine_mid", twig_cards=192, cutout=True, seed=13)
        t_far = add_tree_model("pine_far", twig_cards=6, cutout=True, seed=14)
        add_plant_model()
        tbl_n = _write_forest_copies_rtab(sdir, "near_500", 500, 120.0, 0.0, 90.0, seed=201)
        tbl_m = _write_forest_copies_rtab(sdir, "mid_4500", 4500, 360.0, 90.0, 320.0, seed=202)
        tbl_f = _write_forest_copies_rtab(sdir, "far_45000", 45000, 1200.0, 320.0, 1200.0, seed=203)
        tbl_p = _write_forest_copies_rtab(sdir, "plants_1m", 1_000_000, 600.0, 0.0, 600.0, seed=301)
        sc["objects"].extend([
            {"name": "trees_near", "class": "free", "size_reason": "500 near trees", "size": [140.0, 100.0, 16.0], "at": [0.0, 45.0, 8.0], "look": "obj_mat", "build": {"kind": "copies", "of": ["pine_near"], "table": tbl_n}},
            {"name": "trees_mid", "class": "free", "size_reason": "4500 mid trees", "size": [380.0, 240.0, 16.0], "at": [0.0, 205.0, 8.0], "into": ["trees_near"], "look": "obj_mat", "build": {"kind": "copies", "of": ["pine_mid"], "table": tbl_m}},
            {"name": "trees_far", "class": "free", "size_reason": "45000 far trees", "size": [1250.0, 900.0, 16.0], "at": [0.0, 760.0, 8.0], "into": ["trees_mid"], "look": "obj_mat", "casts": True, "build": {"kind": "copies", "of": ["pine_far"], "table": tbl_f}},
            {"name": "ground_plants", "class": "free", "size_reason": "1M small plants", "size": [620.0, 620.0, 1.0], "at": [0.0, 300.0, 0.5], "into": ["trees_near", "trees_mid", "trees_far"], "look": "plant_mat", "casts": True, "build": {"kind": "copies", "of": ["small_plant"], "table": tbl_p}},
        ])
        meta.update({"trees": 50_000, "plants": 1_000_000, "virtual_tris": 500 * t_near + 4500 * t_mid + 45000 * t_far})

    elif case_id in ("real_trees_256_4ktri", "real_trees_1k_4ktri", "real_trees_4k_4ktri"):
        # Separate Build::Mesh objects (the ONLY path fast actually rasterizes mesh triangles today, 1 draw call/tree)
        n = {"real_trees_256_4ktri": 256, "real_trees_1k_4ktri": 1024, "real_trees_4k_4ktri": 4096}[case_id]
        glb_rel = "meshes/pine_real_4k.glb"
        dig, tris = _make_tree_glb(os.path.join(sdir, glb_rel), twig_cards=1992, alpha_cutout=True, seed=11)
        cols = int(math.ceil(math.sqrt(n)))
        spacing = 7.0
        for idx in range(n):
            gx = (idx % cols) - 0.5 * (cols - 1)
            gy = (idx // cols)
            sc["objects"].append({
                "name": f"tree_{idx:05d}",
                "class": "free",
                "size_reason": "real rasterized mesh tree",
                "size": [4.8, 4.8, 10.0],
                "at": [float(gx * spacing), float(12.0 + gy * spacing), 5.0],
                "build": {"kind": "mesh", "file": glb_rel, "digest": dig},
            })
        meta.update({"trees": n, "tris_per_tree": tris, "virtual_tris": n * tris, "real_mesh_draws": True})
    else:
        raise ValueError(f"unknown forest case: {case_id}")

    sc["models"] = models
    sc_path = os.path.join(sdir, "scene.json")
    tm_path = os.path.join(sdir, "time.json")
    scenes._write_json(sc_path, sc)
    scenes._write_json(tm_path, scenes._base_time(seconds=2.0))
    return {"scene": sc_path, "time": tm_path, "sdir": sdir, **meta}


ALL_CASES = [
    ("trees_1k_4ktri", ["fast"], ["1080p", "4k"]),
    ("trees_10k_4ktri", ["fast"], ["1080p", "4k"]),
    ("trees_50k_4ktri", ["fast"], ["1080p", "4k"]),
    ("trees_50k_impostor_12tri", ["fast"], ["1080p", "4k"]),
    ("trees_50k_lod_mix", ["fast"], ["1080p", "4k"]),
    ("trees_10k_cutout", ["fast", "final"], ["1080p"]),
    ("trees_10k_opaque", ["fast", "final"], ["1080p"]),
    ("trees_10k_noshadow", ["fast"], ["1080p"]),
    ("plants_1m_boxes", ["fast"], ["1080p", "4k"]),
    ("forest_50k_trees_1m_plants", ["fast"], ["1080p", "4k"]),
    ("forest_50k_1m_casts_true", ["fast"], ["1080p"]),
    ("real_trees_256_4ktri", ["fast"], ["1080p", "4k"]),
    ("real_trees_1k_4ktri", ["fast"], ["1080p", "4k"]),
    ("real_trees_4k_4ktri", ["fast"], ["1080p", "4k"]),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="50k trees + 1M plants forest limits study")
    ap.add_argument("--exe", default=runner.DEFAULT_EXE)
    ap.add_argument("--out", default=runner.DEFAULT_OUT)
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--cases", nargs="+")
    ap.add_argument("--run-id", default="forest_r1")
    args = ap.parse_args()

    selected = [c for c in ALL_CASES if not args.cases or c[0] in args.cases]
    if not args.direct:
        for cid, _, ress in selected:
            for res in ress:
                prepare_case(cid, res, args.out)
        if args.prepare_only:
            print("All forest scenes prepared on CPU.", flush=True)
            return
        # Run in <= 3-min slices via card.py alone when RENDOM_CARD_PY is set
        for i in range(0, len(selected), 3):
            batch = [c[0] for c in selected[i : i + 3]]
            base_cmd = [
                sys.executable, "-m", "tools.limits.forest_limits",
                "--direct", "--cases", *batch, "--exe", args.exe, "--out", args.out, "--run-id", args.run_id,
            ]
            cmd = (["py", runner.CARD_PY, "alone", "--wait", runner.CARD_WAIT_S, "--"] + base_cmd) if runner.CARD_PY else base_cmd
            print(f"\n>>> forest slice {batch}", flush=True)
            subprocess.run(cmd, cwd=runner.REPO_ROOT, check=False)
        return

    build_info = runner.get_build_info(args.exe)
    out_jsonl = os.path.join(args.out, "forest_limits.jsonl")
    for cid, quals, ress in selected:
        for res in ress:
            info = prepare_case(cid, res, args.out)
            for q in quals:
                n_frames = 8 if q == "fast" else 2
                m = runner.measure_render_step(args.exe, info["scene"], info["time"], q, info["sdir"], frames=n_frames, timeout_s=90.0)
                rec = {
                    "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "run_id": args.run_id,
                    **build_info,
                    "axis": "forest",
                    "case": cid,
                    "quality": q,
                    "res": res,
                    **{k: v for k, v in info.items() if k not in ("scene", "time", "sdir")},
                    **m,
                }
                runner.append_jsonl(out_jsonl, rec)
                top = ", ".join(f"{p['name']}={p['ms_per_frame']:.2f}" for p in m["top_passes"][:4])
                print(
                    f"  [forest] {cid:26s} {res:5s} {q:5s} | gpu={str(m['steady_gpu_ms']):>7s} ms | "
                    f"wall={str(m['steady_wall_ms']):>7s} ms | start={str(m['startup_ms']):>6s} ms | "
                    f"vram=+{m['vram_delta_mib']:>4d} MiB | {m['error_code']} | {top}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
