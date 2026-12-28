# Air: Valley Fog, Clouds, and Blown Sand

Place 3D valley fog, shadowed clouds, smoke, and wind-torn sand ribbons in fast renders under one scene wind.

## Example

```json scene
{
  "schema": "rendom.scene/1", "name": "air_demo", "frame": [1080, 1920], "seed": 7,
  "wind": {"direction": 12, "speed": 13, "gust_size": 24, "gust_strength": 0.85, "turbulence": 0.5},
  "objects": [
    {"name": "ground", "class": "stage", "size": [400, 400, 0.2], "at": [0, 80, -0.1], "look": "floor", "build": {"kind": "plane"}},
    {"name": "left_crag", "class": "rock", "size": [36, 26, 22], "at": [-24, 65, 11], "yaw": 18, "look": "stone"},
    {"name": "right_crag", "class": "rock", "size": [40, 28, 28], "at": [26, 82, 14], "yaw": -14, "look": "stone"},
    {"name": "valley_fog", "class": "air", "size": [180, 180, 18], "at": [0, 72, 7], "look": "mist", "build": {"kind": "volume", "shape": "slab"}},
    {"name": "crest_plume", "class": "air", "size": [50, 20, 12], "at": [-24, 65, 22], "look": "sand", "build": {"kind": "volume", "shape": "ribbon", "path": [[-16, 0, 0], [0, 0, 0.6], [16, 0, 0]], "radius": 14}},
    {"name": "clouds", "class": "air", "size": [500, 500, 48], "at": [0, 220, 108], "look": "cloud", "casts": true, "build": {"kind": "volume", "shape": "slab"}}
  ],
  "looks": {
    "floor": {"kind": "material.honey"},
    "stone": {"kind": "material.slate"},
    "mist": {"kind": "air.volume", "values": {"dense": [0.042], "height_fall": [0.7], "scale": [75], "coverage": [0.65], "wind": [1], "curl": [0.55]}},
    "sand": {"kind": "air.volume", "values": {"albedo": [1.0, 0.72, 0.38], "dense": [1.5], "anvil": [1], "scale": [5.5], "rise": [0.28], "curl": [0.3]}},
    "cloud": {"kind": "air.cloud", "values": {"dense": [0.045], "coverage": [0.58], "scale": [210], "shadow": [0.85]}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.88, 0.3, 0.25], "colour": [1.0, 0.62, 0.32], "strength": [3.4]}},
    "sky": {"kind": "light.sky", "values": {"low": [0.52, 0.62, 0.78], "high": [0.08, 0.16, 0.42], "fill": [0.09, 0.11, 0.17]}}
  },
  "shots": [{"name": "s1", "from": 0, "to": 2, "shutter": 0, "camera": [{"at": 0, "pos": [0, -18, 12], "target": [0, 72, 18], "vfov": 38}]}]
}
```

```json time
{"rate": [24, 1], "end": 96000, "strikes": {}}
```

```sh gpu
rendom scene wind set direction=15 speed=13 gust_strength=0.85 --by anna
rendom frame --scene scene.json --at 0f --quality fast_half --out out/air.png
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `build.kind` `"volume"` (`class: "air"`): shapes `box`, `sphere`, `slab`, `path`, `ribbon`, `mould`, or `grid`; evaluated in `fast` and `fast_half`.
- Valley fog (`air.volume` slab): set `height_fall` above `0.35` (`0.7`), `dense` `0.015`–`0.04`, `scale` `80`–`140` m, `coverage` `0.55`, `curl` `0.6`.
- Clouds (`air.cloud` slab): set `dense` `0.03`–`0.08`, `coverage` `0.5`–`0.68`, `scale` `195`–`450` m, `shadow` `0.85`, `casts: true` to shade ground.
- Blown sand (`air.volume`, `shape: "ribbon"`): give crest `path` points, `radius` `12`–`15` m and `anvil` `1` for plumes (`1.3` m, `0` for snakes).
- One scene `wind` moves all air: set `direction`, `speed`, `gust_size`, `gust_strength`, `turbulence`; frames stay stateless, so stills match clips.

Set `air.fog` with `froxel` `1` to evaluate scene-wide fog in the same 3D grid with shadowed lamps. Place clouds inside the upper camera frustum so they stay visible; `air.smoke` uses the same volume knobs with `absorb` and `rise`. All knobs: `rendom guide list materials volume`, `rendom guide list materials cloud`, `rendom guide fog`, `rendom guide wind`.

## Picture

Run `rendom guide air --picture` to write the example picture (valley mist between two crags, shadowed clouds, and a crest sand ribbon).

## Usual mistake

- Putting `dense` above `0.2` on kilometre slabs (turns into a wall) or writing `colour` instead of `albedo` on `air.volume`.
