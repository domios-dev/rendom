"""Mountain valley with drawn ridges, river, grouped painted spruces, river fog bank, clouds, and overcast gouache.

    rendom model land examples/valley/valley.land.json --out examples/valley/valley.glb --maps examples/valley/maps --mask-size 256 --no-gpu
    py examples/valley/make_valley.py [gouache|plain]
    rendom frame --scene examples/valley/valley.scene.json --at 0f --quality fast --out examples/valley/out/valley.png
"""
import hashlib
import json
import pathlib
import struct
import subprocess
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
    mode = sys.argv[1] if len(sys.argv) > 1 else "gouache"
    terrain = HERE / "valley.glb"
    if not terrain.is_file():
        raise SystemExit(
            "Build the valley mesh and maps first:\n"
            "  rendom model land examples/valley/valley.land.json --out examples/valley/valley.glb --maps examples/valley/maps --mask-size 256 --no-gpu"
        )

    v_min, v_max = glb_bounds(terrain)
    v_size = [round(v_max[i] - v_min[i], 3) for i in range(3)]
    v_at = [round(0.5 * (v_min[i] + v_max[i]), 3) for i in range(3)]

    mid_tab = HERE / "tables" / "spruce_mid.rtab"
    far_tab = HERE / "tables" / "spruce_far.rtab"
    hmap = HERE / "maps" / "height16.png"
    masks = HERE / "maps" / "masks_rgba.png"
    if hmap.is_file() and (not mid_tab.is_file() or not far_tab.is_file()):
        rendom_exe = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("rendom")
        subprocess.run(
            [
                str(rendom_exe),
                "scene",
                "plant",
                "--spec",
                str(HERE / "valley.grow.json"),
                "--heightmap",
                str(hmap),
                "--elevation",
                f"{v_min[2]:.2f},{v_max[2]:.2f}",
                "--masks",
                str(masks),
                "--out",
                str(HERE / "tables"),
            ],
            check=True,
        )

    models = {}
    objects = [
        {
            "name": "valley",
            "class": "free",
            "size_reason": "drawn ridge valley",
            "size": v_size,
            "at": v_at,
            "hangs": "terrain",
            "look": "terrain_mat",
            "into": ["forest_mid", "forest_far", "river_water"],
            "build": {
                "kind": "mesh",
                "file": "valley.glb",
                "digest": sha256_hex(terrain),
            },
        },
        {
            "name": "river_water",
            "class": "stage",
            "size": [1200, 1200, 0.2],
            "at": [0, 400, 19.9],
            "hangs": "river surface",
            "look": "river_mat",
            "build": {"kind": "plane"},
        },
        {
            "name": "fog_river",
            "class": "air",
            "size": [380, 600, 62],
            "at": [10, 320, 48],
            "look": "valley_mist",
            "build": {"kind": "volume", "shape": "slab"},
        },
        {
            "name": "clouds",
            "class": "air",
            "size": [1400, 1200, 80],
            "at": [0, 560, 305],
            "look": "cloud_deck",
            "casts": True,
            "build": {"kind": "volume", "shape": "slab"},
        },
    ]

    for key, glb_name, tab_path, obj_name, other_obj in [
        ("spruce_mid", "spruce_mid.glb", mid_tab, "forest_mid", "forest_far"),
        ("spruce_far", "spruce_far.glb", far_tab, "forest_far", "forest_mid"),
    ]:
        glb = HERE / glb_name
        if glb.is_file() and tab_path.is_file():
            mn, mx = glb_bounds(glb)
            sz = [round(mx[i] - mn[i], 3) for i in range(3)]
            models[key] = [
                {
                    "name": f"{key}_mesh",
                    "class": "tree",
                    "size": sz,
                    "at": [0, 0, round(0.5 * sz[2], 3)],
                    "look": "tree_mat",
                    "build": {"kind": "mesh", "file": glb.name, "digest": sha256_hex(glb)},
                }
            ]
            objects.append(
                {
                    "name": obj_name,
                    "class": "free",
                    "size_reason": "planted valley forest",
                    "size": [1200, 1200, 260],
                    "at": [0, 0, 0],
                    "hangs": "planted on valley slopes",
                    "into": ["river_water", other_obj],
                    "look": "forest_base",
                    "build": {
                        "kind": "copies",
                        "of": [key],
                        "table": {"file": f"tables/{tab_path.name}", "digest": sha256_hex(tab_path)},
                    },
                }
            )

    film = (
        {
            "picture": "gouache_overcast",
            "picture_values": {
                "line": [0.70],
                "grain": [0.38],
                "dark_shd": [0.10, 0.13, 0.11],
                "dark_mid": [0.19, 0.24, 0.20],
                "dark_lit": [0.33, 0.38, 0.31],
                "air_shd": [0.24, 0.31, 0.38],
                "air_lit": [0.60, 0.66, 0.72],
            },
        }
        if mode == "gouache"
        else {}
    )

    scene = {
        "schema": "rendom.scene/1",
        "name": "valley_fog",
        "frame": [1920, 1080],
        "seed": 31,
        "wind": {"speed": 2.4, "direction": 26.0, "turbulence": 0.52},
        "film": film,
        "models": models,
        "objects": objects,
        "looks": {
            "terrain_mat": {"kind": "material.mesh", "values": {"tint": [0.46, 0.50, 0.45], "roughness": [0.95]}},
            "tree_mat": {"kind": "material.mesh", "values": {"tint": [0.58, 0.64, 0.56], "roughness": [0.92]}},
            "forest_base": {"kind": "material.plain", "values": {"colour": [0.08, 0.11, 0.09], "roughness": [0.9]}},
            "river_mat": {"kind": "material.water", "values": {"colour": [0.48, 0.58, 0.64], "ripple_height": [0.004]}},
            "valley_mist": {
                "kind": "air.volume",
                "values": {
                    "albedo": [0.95, 0.97, 1.0],
                    "dense": [0.052],
                    "height_fall": [0.42],
                    "anvil": [0.0],
                    "scale": [95.0],
                    "softness": [0.38],
                    "coverage": [0.78],
                    "forward": [0.55],
                    "multi_scatter": [1.15],
                    "wind": [1.0],
                    "curl": [0.60],
                },
            },
            "cloud_deck": {
                "kind": "air.cloud",
                "values": {
                    "dense": [0.030],
                    "scale": [195.0],
                    "coverage": [0.68],
                    "shadow": [0.85],
                },
            },
            "sun": {
                "kind": "light.key",
                "values": {
                    "direction": [-0.82, 0.32, 0.42],
                    "colour": [0.96, 0.98, 1.0],
                    "strength": [1.85],
                },
            },
            "sky": {
                "kind": "light.sky",
                "values": {
                    "low": [0.70, 0.76, 0.82],
                    "high": [0.34, 0.40, 0.47],
                    "glow": [1.85, 1.88, 1.84],
                    "glow_way": [-0.04, 1.0, 0.20],
                    "glow_size": [21.0],
                    "fill": [0.28, 0.33, 0.37],
                },
            },
            "fog": {
                "kind": "air.fog",
                "values": {
                    "froxel": [1.0],
                    "dense": [0.00045],
                    "haze": [0.00018],
                    "height": [62.0],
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
                        "pos": [-28, -52, 56],
                        "target": [12, 420, 70],
                        "vfov": 36,
                    }
                ],
            }
        ],
    }

    (HERE / "valley.scene.json").write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")
    (HERE / "time.json").write_text('{"rate": [24, 1], "end": 192000, "strikes": {}}\n', encoding="utf-8")
    print(f"wrote {HERE / 'valley.scene.json'} ({mode}, v_z={v_min[2]:.2f}..{v_max[2]:.2f})")


if __name__ == "__main__":
    main()
