# Grow: Trees, Vines, and Branching Models

Grow unique trees, vines, roots, and branching forms as .glb meshes with `rendom model tree` and `rendom model grow`.

## Example

```json scene
{
  "schema": "rendom.scene/1", "name": "grow_demo", "frame": [1920, 1080], "seed": 7,
  "objects": [
    {"name": "ground", "class": "stage", "size": [120, 120, 0.2], "at": [0, 0, -0.1], "look": "floor", "build": {"kind": "plane"}}
  ],
  "looks": {
    "floor": {"kind": "material.plain", "values": {"colour": [0.14, 0.18, 0.12], "roughness": [0.9]}},
    "coral_mat": {"kind": "material.plain", "values": {"colour": [0.74, 0.34, 0.24], "roughness": [0.75]}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.72, -0.45, 0.52], "colour": [1.0, 0.92, 0.80], "strength": [2.8]}},
    "sky": {"kind": "light.sky", "values": {"low": [0.68, 0.78, 0.88], "high": [0.22, 0.38, 0.62], "fill": [0.16, 0.20, 0.24]}}
  },
  "shots": [{"name": "s1", "from": 0, "to": 2, "shutter": 0, "camera": [{"at": 0, "pos": [1.0, -26.0, 5.5], "target": [1.0, 0.0, 5.4], "vfov": 32}]}]
}
```

```json time
{"rate": [24, 1], "end": 96000, "strikes": {}}
```

```sh gpu
rendom model tree --kind spruce --seed 7 --height 11 --out meshes/spruce.glb
rendom model grow --like coral --seed 3 --steps 22 --out meshes/coral.glb
rendom scene mesh add spruce meshes/spruce.glb height=11 at=[-2.5,0,5.5] --by anna
rendom scene mesh add coral meshes/coral.glb height=3.8 at=[4.5,-1.5,1.9] look=coral_mat --by anna
rendom frame --scene scene.json --at 0f --quality fast_half --out out/grow.png
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `rendom model tree` / `plant`: build full-foliage models (`--kind spruce`, `pine`, `birch`, `olive`, `fern`, `grass`, `shrub`, optional `--sheet FILE`).
- `rendom model grow --like NAME`: grow branching skeletons and forms (`spruce`, `birch`, `ivy`, `roots`, `coral`, `antlers`, `spiral`, `crystal`).
- `--seed N` & `--compare GLB`: vary seeds for distinct silhouettes; `--compare` checks 4-view overlap and warns above `0.85`.
- Tree shaping flags: `--age` (`0` sapling to `1` ancient), `--height`, `--lean`, `--bare-trunk`, `--sag`, `--tip-up`, `--dead`, and `--fallen`.
- Wind & LODs: run `rendom model foliage` (`rendom guide foliage`) to bake wind attributes and middle/far levels before instancing.

Make three or four distinct seeds, then scatter them across terrain with `rendom scene plant` (`rendom guide plant`). Sink roots `0.5`–`0.7` m into slopes so trunks never float. Full options: `rendom help model grow`, `rendom help model tree`.

## Picture

Run `rendom guide grow --picture` to write `grow.png` from the example above (a full-foliage spruce beside a branching coral).

## Usual mistake

- Reusing one seed across a forest or skipping `--compare`: grow three distinct seeds so repeated trees never read as stamps.
