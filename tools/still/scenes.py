"""Deterministic mesh scenes and off-axis projection for the flicker probe."""

import math
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw

from tools.limits import assets

VIEWS = ("twigs", "wires", "leaves", "wet")
PACES = (0.1, 0.25, 0.5)
RATE = 24
WIDTHS = (1920, 3840)
SKY = [0.46, 0.58, 0.72]
BARK = [0.028, 0.017, 0.012]
VFOV = 34


def plain(colour, roughness=0.8):
    return {"kind": "material.plain", "values": {"colour": colour, "roughness": roughness}}


def mesh_object(name, size, at, digest, look="mesh_colours"):
    return {
        "name": name, "class": "free", "size_reason": "flicker probe mesh",
        "size": size, "at": at, "look": look,
        "build": {"kind": "mesh", "file": f"{name}.glb", "digest": digest},
    }


def tubes(folder, name, lines, look):
    """Round six-sided sections with continuous side normals and flat end caps."""
    positions, normals, triangles = [], [], []
    for start, end, diameter in lines:
        delta = np.asarray(end) - start
        tangent = delta / np.linalg.norm(delta)
        across = np.cross(tangent, [0, 1, 0])
        across /= np.linalg.norm(across)
        other = np.cross(tangent, across)
        at = len(positions)
        for centre in (start, end):
            for side in range(6):
                angle = side * math.tau / 6
                normal = math.cos(angle) * across + math.sin(angle) * other
                positions.append(centre + diameter * 0.5 * normal)
                normals.append(normal)
        for side in range(6):
            a, b = at + side, at + (side + 1) % 6
            triangles.extend(((a, b, a + 6), (b, b + 6, a + 6)))
        for side in range(1, 5):
            triangles.extend(((at, at + side + 1, at + side),
                              (at + 6, at + side + 6, at + side + 7)))
    positions = np.asarray(positions, dtype=np.float32)
    lower, upper = positions.min(axis=0), positions.max(axis=0)
    # glTF uses Y-up. RENDOM maps (x,y,z) to (x,-z,y).
    positions = positions[:, [0, 2, 1]] * [1, 1, -1]
    normals = np.asarray(normals)[:, [0, 2, 1]] * [1, 1, -1]
    chunks, views, accessors = [], [], []
    for kind, dimension, array in (
        (5126, "VEC3", positions.astype("<f4")),
        (5126, "VEC3", normals.astype("<f4")),
        (5125, "SCALAR", np.asarray(triangles, dtype="<u4").reshape(-1)),
    ):
        offset, length = assets._append_chunk(chunks, array.tobytes())
        i = len(views)
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": length})
        accessor = {"bufferView": i, "componentType": kind, "type": dimension, "count": len(array)}
        if i == 0:
            accessor.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
        accessors.append(accessor)
    gltf = {
        "asset": {"version": "2.0", "generator": "rendom-still"}, "scene": 0,
        "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}]}],
        "accessors": accessors, "bufferViews": views,
    }
    digest = assets._pack_glb(gltf, chunks, str(folder / f"{name}.glb"))
    return mesh_object(name, (upper - lower).tolist(), ((upper + lower) / 2).tolist(), digest, look)


def twigs(scene, folder, height, line_shares=None):
    rng = random.Random(72)
    centre = -1.65
    trunk = [([centre - 0.24, 0.27, -2.35], [centre, 0.29, -0.5], 0.092),
             ([centre, 0.29, -0.5], [centre + 0.04, 0.32, 0.92], 0.052),
             ([centre + 0.04, 0.32, 0.92], [centre - 0.22, 0.35, 2.45], 0.019)]
    limbs = []
    grouped = {0.00052: [], 0.00085: [], 0.0015: [], 0.0025: []}
    for i in range(24):
        z = -1.6 + i * 0.149
        direction = -1 if i % 3 == 0 else 1
        length = rng.uniform(0.65, 2.6) * (1 - 0.019 * i)
        y = rng.uniform(-0.02, 0.08)
        root = [centre, 0.29, z]
        joint = [centre + direction * length * 0.5, y, z + rng.uniform(0.05, 0.35)]
        tip = [centre + direction * length, y + 0.14, joint[2] + rng.uniform(0.12, 0.55)]
        limbs.extend(((root, joint, rng.uniform(0.011, 0.025)), (joint, tip, 0.006)))
        for j in range(13):
            f = j / 14
            start = list(np.asarray(joint) * (1 - f) + np.asarray(tip) * f)
            end = (np.asarray(start) + [direction * rng.uniform(0.09, 0.65),
                                         rng.uniform(-0.13, 0.13),
                                         rng.choice([-1, 1]) * rng.uniform(0.08, 0.48)]).tolist()
            diameter = rng.choice(list(grouped))
            grouped[diameter].append((start, end, diameter))
    scene["looks"]["bark"] = plain(BARK)
    scene["objects"].append(tubes(folder, "limbs", trunk + limbs, "bark"))
    for i, (diameter, lines) in enumerate(grouped.items()):
        new_diameter = diameter
        if line_shares is not None:
            far = max(7 + end[1] for line in lines for end in line[:2])
            new_diameter = max(diameter, 1.2 * 2 * math.tan(math.radians(VFOV / 2)) * far / height)
            line_shares[f"twigs_{i}"] = diameter / new_diameter
        look = f"bark_{i}"
        scene["looks"][look] = plain(BARK)
        lines = [(start, end, new_diameter) for start, end, _ in lines]
        scene["objects"].append(tubes(folder, f"twigs_{i}", lines, look))


def wires(scene, folder, height, line_shares=None):
    scene["looks"]["wire"] = plain([0.048, 0.036, 0.019], 0.63)
    spans = []
    for i in range(34):
        left = np.array([-4.4, i * 0.012, -2.65 + 0.132 * i])
        right = np.array([4.4, i * 0.012, left[2] + 1.15 + 0.025 * i])
        spans.append((left, right, 0.00058 + (i % 7) * 0.00029))
        length = np.linalg.norm(right - left)
        middle = 0.5 * (right + left)
        angle = math.atan2(right[2] - left[2], right[0] - left[0])
        rise = 0.0018 + 0.0008 * (i % 5)
        curls = []
        for x in np.linspace(-0.49 * length, 0.49 * length, 162):
            root = np.array([x, 0, 0])
            curls.append((root, root + [0.006, -0.001, rise], 0.0012))
        barbs = tubes(folder, f"barbs_{i}", curls, "wire")
        barbs.update(roll=-math.degrees(angle), casts=False)
        rest = np.array(barbs["at"])
        across = np.array([math.cos(angle), 0, math.sin(angle)])
        up = np.array([-math.sin(angle), 0, math.cos(angle)])
        barbs["at"] = (middle + across * rest[0] + [0, rest[1], 0] + up * rest[2]).tolist()
        scene["objects"].append(barbs)
    if line_shares is None:
        scene["objects"].append(tubes(folder, "spans", spans, "wire"))
    else:
        for i, (start, end, diameter) in enumerate(spans):
            far = 7 + max(start[1], end[1])
            drawn = max(diameter, 1.2 * 2 * math.tan(math.radians(VFOV / 2)) * far / height)
            name = f"span_{i}"
            line_shares[name] = diameter / drawn
            scene["objects"].append(tubes(folder, name, [(start, end, drawn)], "wire"))


def leaf_texture():
    rng = random.Random(211)
    size = 1024
    image = Image.new("RGBA", (size, size), (69, 112, 37, 0))
    draw = ImageDraw.Draw(image)
    for row in range(11):
        for col in range(12):
            cx = 40 + col * 84 + rng.randint(-13, 13)
            cy = 45 + row * 88 + rng.randint(-15, 15)
            angle = rng.uniform(-math.pi, math.pi)
            width, length = rng.uniform(9, 21), rng.uniform(23, 55)
            colour = (rng.randint(47, 82), rng.randint(97, 150), rng.randint(25, 55), 255)
            def point(x, y):
                return (cx + x * math.cos(angle) - y * math.sin(angle),
                        cy + x * math.sin(angle) + y * math.cos(angle))
            outline = [point(length * math.cos(t), width * math.sin(t) * (0.75 + 0.25 * math.sin(t) ** 2))
                       for t in np.linspace(0, math.tau, 27)]
            draw.polygon(outline, fill=colour)
            draw.line([point(-length * 0.78, 0), point(length * 0.84, 0)], fill=(108, 147, 56, 255), width=1)
            for _ in range(8):
                x, y = point(rng.uniform(-0.7, 0.72) * length, rng.uniform(-0.75, 0.75) * width)
                radius = rng.uniform(0.7, 3.8)
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(*colour[:3], 0))
    return assets._encode_png_rgba(np.asarray(image))


def leaves(scene, folder):
    digest, _ = assets.write_grid_glb(
        str(folder / "leaves.glb"), 3, 3, width=2.2, height=2.2, depth=0.12, wavy=True,
        layers=1, base_png=leaf_texture(), alpha_mode="MASK", roughness=0.75, double_sided=True,
    )
    for i, (x, y, z, size) in enumerate([
        (-1.6, -2.6, 0.2, 1.27), (-0.66, -1.9, 0.45, 0.94), (0.85, 0, 0.5, 0.9),
        (2.12, 2.8, -0.21, 0.86), (4.1, 6, 0.75, 1.05), (7.5, 18, 1.5, 1.47),
        (-1.1, 4.7, -0.67, 1.05), (-1.97, 14, -2.45, 1.55), (2.9, 28, -1.28, 1.65),
    ]):
        leaf = mesh_object("leaves", [size, 0.1, size], [x, y, z], digest)
        leaf.update(name=f"leaves_{i}", yaw=i * 21 - 45, casts=False)
        scene["objects"].append(leaf)


def wet(scene, folder):
    shader = Path(__file__).with_name("wet.slang").read_text()
    (folder / "wet_surface.slang").write_text(shader, encoding="utf-8")
    scene["looks"]["ground"] = {"kind": "material.film", "surface": "wet_surface.slang"}
    scene["objects"].append({"name": "ground", "class": "stage", "size": [36, 36, 0.2],
                             "at": [0, 8, -0.1], "look": "ground", "build": {"kind": "plane"}})
    scene["looks"]["key"]["values"]["strength"] = 0.1
    scene["looks"]["sky"]["values"].update(low=[0.05, 0.063, 0.09], high=[0.025, 0.035, 0.052], fill=[0.022, 0.027, 0.036])
    for i, (place, colour, power) in enumerate([
        ([-1.85, 1.35, 0.94], [1, 0.49, 0.19], 27),
        ([0.18, 4.55, 1.05], [0.21, 0.47, 1], 48),
        ([2.2, 1.03, 0.78], [1, 0.92, 0.72], 23),
        ([-3.4, 8.5, 1.1], [1, 0.25, 0.09], 31),
    ]):
        scene["looks"][f"lamp_{i}"] = {"kind": "light.small", "values": {
            "place": place, "strength": power, "colour": colour,
        }}
        body = f"bulb_{i}"
        digest, _ = assets.write_sphere_glb(str(folder / f"{body}.glb"), 16, 8, radius=0.075)
        scene["looks"][body] = {"kind": "material.plain", "values": {
            "colour": colour, "roughness": 0.4, "glow": [2 * c for c in colour],
        }}
        bulb = mesh_object(body, [0.15, 0.15, 0.15], place, digest, body)
        bulb["casts"] = False
        scene["objects"].append(bulb)


def make_scene(view, folder, width, count, pace):
    folder.mkdir(parents=True, exist_ok=True)
    height = width * 9 // 16
    pose = ([0, -6.8, 1.5], [0, 4, 0.6]) if view == "wet" else ([0, -7, 0], [0, 0, 0])
    zoom_amount = 0.15 * pace * (count - 1) / (width / 2) if view == "wires" else 0
    zoom = [(0, 1), (count - 1, 1 + zoom_amount)]
    scene = {
        "schema": "rendom.scene/1", "name": view, "frame": [width, height], "seed": 71,
        "objects": [], "looks": {
            "sky": {"kind": "light.sky", "values": {"low": SKY, "high": SKY, "fill": [0.35, 0.35, 0.35]}},
            "finish": {"kind": "picture.finish", "values": {"grain": 0, "bloom": 0}},
            "key": {"kind": "light.key", "values": {
                "direction": [-0.5, -0.6, 0.62], "colour": [1, 0.95, 0.87], "strength": 1.2,
            }},
        },
        "shots": [{"name": "study", "from": 0, "to": count / RATE, "shutter": 0, "camera": []}],
    }
    if view == "twigs":
        twigs(scene, folder, height)
    elif view == "wires":
        wires(scene, folder, height)
    elif view == "leaves":
        leaves(scene, folder)
    else:
        wet(scene, folder)
    return scene, pose, zoom[-1][1]


def camera_keys(pose, width, count, pace, zoom, square=1, tile=(0, 0)):
    """Each tile is an off-axis sub-frustum of the same supersized camera."""
    height = width * 9 // 16
    x, y = tile
    keys = []
    for f in range(count):
        travel = (f - (count - 1) / 2) * pace
        magnification = 1 + (zoom - 1) * f / max(1, count - 1)
        half = math.tan(math.radians(VFOV / 2)) / magnification
        shift = [square * travel / height + (x + 0.5 - square / 2) * width / height,
                 -square * travel * 0.285 / height + square / 2 - y - 0.5]
        keys.append({"at": f / RATE, "ease": "line", "pos": pose[0], "target": pose[1],
                     "vfov": math.degrees(2 * math.atan(half / square)), "shift": shift})
    return keys
