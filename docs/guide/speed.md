# Speed: one word for how light is calculated

Make a film quicker without touching a number: one word in the scene, and a command that says what gains most.

## Example

```text grove.grow.json
{"schema":"rendom.grow/1","seed":11,"bounds":[-75,-10,75,140],"flat_height_m":0.0,"paths":[{"name":"walk","points":[[0,-10],[0,140]],"half_width_m":6.0,"margin_m":2.0}],"species":[{"name":"spruce","layer":"canopy","variants":1,"count":140,"min_height_m":-5.0,"max_height_m":50.0,"max_slope_deg":45.0,"min_spacing_m":6.2,"scale_range":[0.7,1.3],"sink_m":0.3}]}
```

```text scene.json
{
  "schema": "rendom.scene/1", "name": "speed_demo", "frame": [1920, 1080], "seed": 11,
  "models": {"spruce": [{"name": "spruce_m", "class": "tree", "size": [5.746, 5.733, 11.159], "at": [0, 0, 5.58], "look": "tmat", "build": {"kind": "mesh", "file": "spruce.glb", "digest": "7a0f383828be1266d1a02747c3f3447d3d8a6adc8c4cefb40877041a1969e995"}}]},
  "objects": [
    {"name": "ground", "class": "stage", "size": [400, 400, 0.2], "at": [0, 60, -0.1], "look": "floor", "build": {"kind": "plane"}},
    {"name": "grove", "class": "free", "size_reason": "instanced grove", "size": [160, 160, 20], "at": [0, 0, 0], "hangs": "planted", "into": ["ground"], "look": "fmat", "build": {"kind": "copies", "of": ["spruce"], "table": {"file": "tables/spruce.rtab", "digest": "c03500c4c6a0e3930a0eb61f8cdf080944f63b61bfda54040a3ceb3e9b06465a"}}}
  ],
  "looks": {
    "floor": {"kind": "material.plain", "values": {"colour": [0.28, 0.34, 0.20], "roughness": [0.94]}},
    "tmat": {"kind": "material.mesh", "values": {"tint": [0.86, 0.92, 0.84], "roughness": [0.92]}},
    "fmat": {"kind": "material.plain", "values": {"colour": [0.12, 0.18, 0.10]}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.86, 0.28, 0.32], "colour": [1.0, 0.82, 0.54], "strength": [3.2]}},
    "sky": {"kind": "light.sky", "values": {"low": [0.90, 0.84, 0.72], "high": [0.24, 0.44, 0.74], "fill": [0.18, 0.22, 0.26]}}
  },
  "shots": [{"name": "s1", "from": 0, "to": 2, "shutter": 0, "camera": [{"at": 0, "pos": [0, -18, 8.5], "target": [0, 48, 6.0], "vfov": 38}]}]
}
```

```json time
{"rate": [24, 1], "end": 96000, "strikes": {}}
```

```sh gpu
rendom model tree --kind spruce --seed 7 --height 10 --out spruce.glb
rendom scene plant --spec grove.grow.json --out tables --seed 11
rendom scene set speed auto --by anna
rendom frame --scene scene.json --at 0f --quality fast_half --out out/speed.png
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `speed auto` & `exact`: in `final`, `auto` steers samples and smooths dull light; `exact` turns those off for a clean reference.
- **4K `fast` 16.6 ms budget**: floor is `3.9`–`5.8 ms` (shadows, bounce); `gouache` adds `+2.15 ms`, valley fog + clouds ~`2.0 ms`, ribbons ~`0.1 ms`.
- **Copies & levels**: group repeated props into `copies` tables (packed into 48 m GPU cells) and bake tree LODs and wind via `rendom model foliage`.
- **Shadow stand-ins & bakes**: keep solid things as baked 3D meshes (`22×` faster than live distance functions) and simplify far hero meshes.
- `rendom scene faster --for 4k --budget 16ms --quality fast`: finds, applies, proves by picture difference, and undoes scene speed-ups; `rendom speed` inspects `final` shares.

A gain counts only on a quiet card, alternating old and new, with picture difference checked. Bake solid distance functions with `rendom bake scene` or `rendom bake form` (the solid-form note is a speed warning, not a drawing error), bound small ground cover near the camera, and let `rendom guide foliage` handle far trees. Under `film.picture`, `focus` and `soften` stay off and `auto` only calms water. All finish knobs: `rendom guide list materials finish`.

## Picture

Run `rendom guide speed --picture` to write `speed.png` from the example above (a sunlit grove of 140 instanced spruce copies).

## Usual mistake

- Duplicating identical rocks as separate objects or leaving high-triangle cut-out trees un-simplified far away: use `copies` tables and `rendom model foliage`.
