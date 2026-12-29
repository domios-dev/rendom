"""Backlit rock island over calm water with sculpted sea monolith, dark near crags, red traveller, and wash/gouache look.

    rendom model land examples/island/island.land.json --out examples/island/monolith.glb --no-gpu
    rendom bake form rock --box -1,-1,0,1,1,2 --cell 0.08 --out examples/island/crag.glb
    py examples/island/make_island.py [wash|gouache]
    rendom frame --scene examples/island/island.scene.json --at 0f --quality fast --out examples/island/out/island.png
"""
import hashlib
import json
import pathlib
import shutil
import struct
import sys

HERE = pathlib.Path(__file__).parent


def sha256_hex(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def glb_bounds(path: pathlib.Path) -> tuple[list[float], list[float]]:
    data = path.read_bytes()
    json_len = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    mn = [1e30, 1e30, 1e30]
    mx = [-1e30, -1e30, -1e30]
    for acc in gltf.get("accessors", []):
        if acc.get("type") == "VEC3" and "min" in acc and "max" in acc:
            for i in range(3):
                mn[i] = min(mn[i], acc["min"][i])
                mx[i] = max(mx[i], acc["max"][i])
    return [mn[0], -mx[2], mn[1]], [mx[0], -mn[2], mx[1]]


def main() -> None:
    style = sys.argv[1] if len(sys.argv) > 1 else "wash"
    if style == "wash":
        picture_values = {"bare": [0.68], "dark": [1.25], "line": [2.4], "far": [280.0]}
    elif style == "gouache":
        picture_values = {"line": [1.0], "grain": [0.42]}
    else:
        raise SystemExit("use wash or gouache")

    monolith = HERE / "monolith.glb"
    crag = HERE / "crag.glb"
    traveller_src = HERE.parent / "desert" / "traveller_far.glb"
    traveller = HERE / "traveller_far.glb"
    if traveller_src.is_file() and not traveller.is_file():
        shutil.copy2(traveller_src, traveller)
    if not monolith.is_file() or not crag.is_file():
        raise SystemExit(
            "Build the monolith and crag meshes first:\n"
            "  rendom model land examples/island/island.land.json --out examples/island/monolith.glb --no-gpu\n"
            "  rendom bake form rock --box -1,-1,0,1,1,2 --cell 0.08 --out examples/island/crag.glb"
        )

    m_min, m_max = glb_bounds(monolith)
    m_size = [round(m_max[i] - m_min[i], 3) for i in range(3)]
    m_at = [round(0.5 * (m_min[i] + m_max[i]), 3) for i in range(3)]
    crag_digest = sha256_hex(crag)

    # No sky dome mesh: rays past the monolith hit object==0 so the sky stays bare paper.
    scene = {
        "schema": "rendom.scene/1",
        "name": "rock_island",
        "frame": [1920, 1080],
        "seed": 9,
        "film": {
            "picture": style,
            "picture_values": picture_values,
        },
        "objects": [
            {
                "name": "water",
                "class": "stage",
                "size": [1200, 1200, 0.2],
                "at": [0, 300, -0.1],
                "look": "sea",
                "into": ["monolith", "crag_left", "crag_right", "far_stack"],
                "build": {"kind": "plane"},
            },
            {
                "name": "monolith",
                "class": "rock",
                "size": m_size,
                "at": m_at,
                "hangs": "sea stack rising from water",
                "into": ["crag_left", "crag_right", "far_stack", "figure"],
                "look": "island_rock",
                "build": {"kind": "mesh", "file": "monolith.glb", "digest": sha256_hex(monolith)},
            },
            {
                "name": "crag_left",
                "class": "rock",
                "size": [18, 16, 13],
                "at": [-14, 24, 3.0],
                "yaw": 18,
                "hangs": "sunk coastal crag",
                "look": "near_crag",
                "into": ["figure"],
                "build": {"kind": "mesh", "file": "crag.glb", "digest": crag_digest},
            },
            {
                "name": "crag_right",
                "class": "rock",
                "size": [20, 16, 11],
                "at": [17, 28, 2.0],
                "yaw": -42,
                "hangs": "sunk coastal crag",
                "look": "near_crag",
                "build": {"kind": "mesh", "file": "crag.glb", "digest": crag_digest},
            },
            {
                "name": "far_stack",
                "class": "rock",
                "size": [75, 55, 48],
                "at": [-95, 310, 18.0],
                "yaw": 34,
                "hangs": "distant sea stack",
                "look": "far_rock",
                "build": {"kind": "mesh", "file": "crag.glb", "digest": crag_digest},
            },
            {
                "name": "figure",
                "class": "person",
                "size": [1.026, 0.806, 1.967],
                "at": [-10.5, 21.5, 10.42],
                "yaw": 155,
                "hangs": "standing on coastal crag",
                "look": "red_accent",
                "build": {
                    "kind": "mesh",
                    "file": "traveller_far.glb",
                    "digest": sha256_hex(traveller),
                    "parts": {"cloak": "red_accent", "sack": "near_crag", "boots": "near_crag", "staff": "near_crag"},
                },
            },
        ],
        "looks": {
            "sea": {"kind": "material.water", "values": {"colour": [0.92, 0.93, 0.96], "ripple_height": [0.001]}},
            "near_crag": {"kind": "material.plain", "values": {"colour": [0.004, 0.005, 0.007], "roughness": [0.95]}},
            "island_rock": {"kind": "material.plain", "values": {"colour": [0.016, 0.018, 0.022], "roughness": [0.90]}},
            "far_rock": {"kind": "material.plain", "values": {"colour": [0.22, 0.23, 0.25], "roughness": [0.95]}},
            "red_accent": {"kind": "material.plain", "values": {"colour": [0.85, 0.14, 0.08], "roughness": [0.85]}},
            "sun": {
                "kind": "light.key",
                "values": {
                    "direction": [0.64, 0.66, 0.39],
                    "colour": [1.0, 0.98, 0.94],
                    "strength": [5.8],
                    "size": [1.6],
                },
            },
            "sky": {
                "kind": "light.sky",
                "values": {
                    "low": [0.76, 0.74, 0.70],
                    "high": [0.18, 0.21, 0.25],
                    "fall": [0.50],
                    "fill": [0.015, 0.015, 0.02],
                },
            },
        },
        "shots": [
            {
                "name": "s1",
                "from": 0,
                "to": 4,
                "shutter": 0,
                "camera": [
                    {
                        "at": 0,
                        "pos": [0, 0, 2.4],
                        "target": [0, 112, 32.0],
                        "vfov": 46,
                    }
                ],
            }
        ],
    }

    (HERE / "island.scene.json").write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")
    (HERE / "time.json").write_text('{"rate": [24, 1], "end": 192000, "strikes": {}}\n', encoding="utf-8")
    print(f"wrote {HERE / 'island.scene.json'} ({style})")


if __name__ == "__main__":
    main()
