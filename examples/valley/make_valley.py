"""Mountain valley with drawn ridges, river, planted spruces, layered fog, clouds, and overcast gouache.

    rendom model land examples/valley/valley.land.json --out examples/valley/valley.glb --maps examples/valley/maps --mask-size 256 --no-gpu
    rendom model tree --kind spruce --seed 1 --height 15 --out examples/valley/spruce_a.glb
    rendom model tree --kind spruce --seed 5 --height 15 --out examples/valley/spruce_b.glb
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

    spruce_tab = HERE / "tables" / "spruce.rtab"
    hmap = HERE / "maps" / "height16.png"
    masks = HERE / "maps" / "masks_rgba.png"
    if hmap.is_file() and not spruce_tab.is_file():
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
            "into": ["forest", "river_water"],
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
            "name": "fog_near",
            "class": "air",
            "size": [380, 280, 65],
            "at": [0, 230, 52],
            "look": "valley_mist",
            "build": {"kind": "volume", "shape": "slab"},
        },
        {
            "name": "fog_mid",
            "class": "air",
            "size": [560, 360, 90],
            "at": [15, 520, 78],
            "look": "valley_mist",
            "build": {"kind": "volume", "shape": "slab"},
        },
        {
            "name": "clouds",
            "class": "air",
            "size": [1400, 1200, 85],
            "at": [0, 560, 330],
            "look": "cloud_deck",
            "casts": True,
            "build": {"kind": "volume", "shape": "slab"},
        },
    ]

    spruce_a = HERE / "spruce_a.glb"
    spruce_b = HERE / "spruce_b.glb"
    if spruce_a.is_file() and spruce_b.is_file() and spruce_tab.is_file():
        for name, glb in [("spruce_a", spruce_a), ("spruce_b", spruce_b)]:
            mn, mx = glb_bounds(glb)
            sz = [round(mx[i] - mn[i], 3) for i in range(3)]
            models[name] = [
                {
                    "name": f"{name}_mesh",
                    "class": "tree",
                    "size": sz,
                    "at": [0, 0, round(0.5 * sz[2], 3)],
                    "look": "tree_mat",
                    "build": {"kind": "mesh", "file": glb.name, "digest": sha256_hex(glb)},
                }
            ]
        objects.append(
            {
                "name": "forest",
                "class": "free",
                "size_reason": "planted valley forest",
                "size": [1200, 1200, 260],
                "at": [0, 0, 0],
                "hangs": "planted on valley slopes",
                "into": ["river_water"],
                "look": "forest_base",
                "build": {
                    "kind": "copies",
                    "of": ["spruce_a", "spruce_b"],
                    "table": {"file": "tables/spruce.rtab", "digest": sha256_hex(spruce_tab)},
                },
            }
        )

    film = (
        {
            "picture": "gouache_overcast",
            "picture_values": {
                "line": [0.75],
                "grain": [0.42],
                "dark_shd": [0.11, 0.14, 0.11],
                "dark_mid": [0.20, 0.25, 0.19],
                "dark_lit": [0.34, 0.38, 0.30],
                "air_shd": [0.21, 0.28, 0.35],
                "air_lit": [0.55, 0.61, 0.67],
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
            "terrain_mat": {"kind": "material.mesh", "values": {"tint": [0.62, 0.68, 0.58], "roughness": [0.95]}},
            "tree_mat": {"kind": "material.mesh", "values": {"tint": [0.48, 0.62, 0.45], "roughness": [0.9]}},
            "forest_base": {"kind": "material.plain", "values": {"colour": [0.08, 0.14, 0.08], "roughness": [0.9]}},
            "river_mat": {"kind": "material.water", "values": {"colour": [0.55, 0.68, 0.72], "ripple_height": [0.004]}},
            "valley_mist": {
                "kind": "air.volume",
                "values": {
                    "dense": [0.022],
                    "height_fall": [0.65],
                    "scale": [95.0],
                    "softness": [0.68],
                    "coverage": [0.68],
                    "wind": [1.0],
                    "curl": [0.58],
                },
            },
            "cloud_deck": {
                "kind": "air.cloud",
                "values": {
                    "dense": [0.028],
                    "scale": [195.0],
                    "coverage": [0.68],
                    "shadow": [0.85],
                },
            },
            "sun": {
                "kind": "light.key",
                "values": {
                    "direction": [-0.78, 0.36, 0.48],
                    "colour": [0.96, 0.98, 1.0],
                    "strength": [1.65],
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
                    "fill": [0.33, 0.38, 0.41],
                },
            },
            "fog": {
                "kind": "air.fog",
                "values": {
                    "froxel": [1.0],
                    "dense": [0.00025],
                    "haze": [0.00008],
                    "height": [95.0],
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
                        "pos": [-22, -35, 92],
                        "target": [10, 480, 96],
                        "vfov": 38,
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
