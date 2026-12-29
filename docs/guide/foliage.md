# Foliage: Wind and Levels of Detail

One command bakes a plant's hierarchical wind map (`_RENDOM_WIND`, `_RENDOM_WIND_PIVOT`, `_RENDOM_WIND_ID`, without touching `COLOR_0`) and its far levels of detail into one self-contained `.glb`. Near twigs carry cut-out leaves, middle clusters merge twigs with kept area, and far crowns turn into prefiltered anisotropic micro-voxels before any card drops below 16 dots across.

## Example

```json scene
{
  "schema": "rendom.scene/1", "name": "foliage_demo", "frame": [1920, 1080], "seed": 7,
  "objects": [
    {"name": "ground", "class": "stage", "size": [400, 400, 0.2], "at": [0, 60, -0.1], "look": "floor", "build": {"kind": "plane"}}
  ],
  "looks": {
    "floor": {"kind": "material.plain", "values": {"colour": [0.24, 0.32, 0.18], "roughness": [0.92]}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.78, -0.32, 0.52], "colour": [1.0, 0.92, 0.78], "strength": [3.0]}},
    "sky": {"kind": "light.sky", "values": {"low": [0.74, 0.84, 0.94], "high": [0.22, 0.44, 0.74], "fill": [0.20, 0.24, 0.28]}}
  },
  "shots": [{"name": "s1", "from": 0, "to": 2, "shutter": 0, "camera": [{"at": 0, "pos": [-1.5, -24, 5.4], "target": [2.5, 14, 5.2], "vfov": 34}]}]
}
```

```json time
{"rate": [24, 1], "end": 96000, "strikes": {}}
```

```sh gpu
rendom model tree --kind spruce --seed 7 --height 11 --out raw.glb
rendom model foliage raw.glb --kind tree --wood spruce --voxel-grid 24 --out spruce.glb
rendom scene mesh add near_tree spruce.glb height=11 at=[-4.2,0,5.5] --by anna
rendom scene mesh add far_tree spruce.glb height=11 at=[6.5,32,5.5] --by anna
rendom frame --scene scene.json --at 0f --quality fast_half --out out/foliage.png
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `--kind` picks the habit (`tree`, `shrub`, `grass`, `fern`, `moss`, `lichen`, `hedge`); `--wood` picks species defaults (`larch`, `spruce`, `pine`, `birch`, `olive`, `fern`, `grass`).
- `--stiffness`, `--trunk-stiffness`, `--bough-stiffness`, `--twig-stiffness`, and `--damping` tune how each level bends and swings on with scene wind (`rendom guide wind`).
- `--flutter-hz` sets leaf tremble speed; `--pale-underside` lifts twisted leaf backs toward the light while keeping every twig card rigid.
- `--voxel-grid` (`8..48`, default `24`) sets far micro-voxel density with conserved projected crown area and smooth dither cross-fade in `fast`.
- `--middle-ratio` sets middle-LOD triangle share (default `0.30`); `model foliage` audits storm edge/area stretch (limit 5%) and card-foot drift (limit 5 mm).

## Picture

Run `rendom guide foliage --picture` to write `foliage.png` (one baked spruce near on the left and its far step receding in warm daylight).

## Usual mistake

- Never pack wind weights into `COLOR_0`: the engine multiplies `COLOR_0` into albedo. Always use `_RENDOM_WIND` attributes or let `rendom model foliage` write them.
