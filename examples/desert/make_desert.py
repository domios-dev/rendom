"""Desert evening with S-curve dune crest, traveller, wind-blown crest plumes, and gouache look.

    rendom model land examples/desert/desert.land.json --out examples/desert/dunes.glb --no-gpu
    py examples/desert/make_desert.py [gouache|plain]
    rendom frame --scene examples/desert/desert.scene.json --at 0f --quality fast --out examples/desert/out/desert.png
"""
import hashlib
import json
import pathlib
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
    # glTF Y-up -> engine Z-up: engine (x, y, z) = (gltf_x, -gltf_z, gltf_y)
    e_min = [mn[0], -mx[2], mn[1]]
    e_max = [mx[0], -mn[2], mx[1]]
    return e_min, e_max


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "gouache"
    dunes = HERE / "dunes.glb"
    traveller = HERE / "traveller_far.glb"
    if not dunes.is_file():
        raise SystemExit(
            "Build the dune mesh first:\n"
            "  rendom model land examples/desert/desert.land.json --out examples/desert/dunes.glb --no-gpu"
        )
    if not traveller.is_file():
        raise SystemExit(f"Missing {traveller}")

    d_min, d_max = glb_bounds(dunes)
    d_size = [round(d_max[i] - d_min[i], 3) for i in range(3)]
    d_at = [round(0.5 * (d_min[i] + d_max[i]), 3) for i in range(3)]

    film = (
        {"picture": "gouache", "picture_values": {"line": [0.0], "grain": [0.42]}}
        if mode == "gouache"
        else {}
    )

    scene = {
        "schema": "rendom.scene/1",
        "name": "desert_evening",
        "frame": [1920, 1080],
        "seed": 77,
        "wind": {
            "direction": 8.0,
            "speed": 13.5,
            "gust_size": 26.0,
            "gust_strength": 0.88,
            "irregularity": 0.72,
            "turbulence": 0.55,
            "ground": 0.0,
            "reference_height": 45.0,
            "height_exponent": 0.14,
            "seed": 77,
        },
        "film": film,
        "objects": [
            {
                "name": "dunes",
                "class": "free",
                "size_reason": "desert dunes",
                "size": d_size,
                "at": d_at,
                "hangs": "terrain",
                "look": "sand_mesh",
                "into": ["traveller"],
                "build": {
                    "kind": "mesh",
                    "file": "dunes.glb",
                    "digest": sha256_hex(dunes),
                },
            },
            {
                "name": "traveller",
                "class": "person",
                "size": [1.026, 0.806, 1.967],
                "at": [12.0, 18.0, 22.92],
                "yaw": 165,
                "hangs": "standing on dune crest",
                "look": "cloak_indigo",
                "build": {
                    "kind": "mesh",
                    "file": "traveller_far.glb",
                    "digest": sha256_hex(traveller),
                    "parts": {
                        "cloak": "cloak_indigo",
                        "sack": "cloak_dark",
                        "boots": "cloak_dark",
                        "staff": "staff_wood",
                    },
                },
            },
            {
                "name": "crest_plume",
                "class": "air",
                "size": [180, 260, 70],
                "at": [0, 60, 28],
                "look": "sand_plume",
                "build": {
                    "kind": "volume",
                    "shape": "ribbon",
                    "path": [
                        [20.0, -82.0, -12.0],
                        [12.0, -42.0, -5.8],
                        [1.0, -4.0, 0.2],
                        [-16.0, 50.0, 14.2],
                        [-42.0, 115.0, 20.2],
                    ],
                    "radius": 22.0,
                },
            },
            {
                "name": "ground_snake",
                "class": "air",
                "size": [40, 40, 12],
                "at": [10, 16, 21.8],
                "look": "sand_snake",
                "build": {
                    "kind": "volume",
                    "shape": "ribbon",
                    "path": [[-4.0, -10.0, -1.6], [0.0, 0.0, 0.0], [2.0, 10.0, 1.2]],
                    "radius": 1.6,
                },
            },
        ],
        "looks": {
            "sand_mesh": {"kind": "material.mesh", "values": {"tint": [1.0, 0.78, 0.56], "roughness": [0.95]}},
            "cloak_indigo": {"kind": "material.plain", "values": {"colour": [0.04, 0.08, 0.24], "roughness": [0.9]}},
            "cloak_dark": {"kind": "material.plain", "values": {"colour": [0.025, 0.03, 0.06], "roughness": [0.92]}},
            "staff_wood": {"kind": "material.plain", "values": {"colour": [0.18, 0.12, 0.07], "roughness": [0.85]}},
            "sand_plume": {
                "kind": "air.volume",
                "values": {
                    "albedo": [1.0, 0.78, 0.46],
                    "dense": [2.4],
                    "anvil": [1.0],
                    "scale": [5.5],
                    "rise": [0.32],
                    "curl": [0.35],
                },
            },
            "sand_snake": {
                "kind": "air.volume",
                "values": {
                    "albedo": [1.0, 0.72, 0.38],
                    "dense": [1.3],
                    "anvil": [0.0],
                    "scale": [4.0],
                    "rise": [0.05],
                    "curl": [0.35],
                },
            },
            "sun": {
                "kind": "light.key",
                "values": {
                    "direction": [-0.955, 0.25, 0.13],
                    "colour": [1.0, 0.42, 0.06],
                    "strength": [4.2],
                    "size": [0.6],
                },
            },
            "sky": {
                "kind": "light.sky",
                "values": {
                    "low": [0.42, 0.70, 0.99],
                    "high": [0.015, 0.13, 0.76],
                    "fall": [0.48],
                    "glow": [0.90, 0.52, 0.24],
                    "glow_way": [-0.955, 0.25, 0.06],
                    "glow_size": [14.0],
                    "fill": [0.002, 0.006, 0.18],
                    "fill_up": [0.98],
                },
            },
            "fog": {
                "kind": "air.fog",
                "values": {
                    "colour": [0.84, 0.64, 0.44],
                    "haze": [3.5e-6],
                    "floor": [0.0],
                    "dense": [1.8e-4],
                    "height": [85.0],
                    "patches": [0.35],
                    "patch_size": [320.0],
                    "key": [0.85],
                    "forward": [0.62],
                    "glow": [0.32],
                    "far": [6500.0],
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
                        "pos": [6.5, -2.0, 23.6],
                        "target": [2.0, 65.0, 29.0],
                        "vfov": 38,
                    }
                ],
            }
        ],
    }

    (HERE / "desert.scene.json").write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")
    (HERE / "time.json").write_text('{"rate": [24, 1], "end": 192000, "strikes": {}}\n', encoding="utf-8")
    print(f"wrote {HERE / 'desert.scene.json'} ({mode})")


if __name__ == "__main__":
    main()
