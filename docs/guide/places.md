# Places, Axes, and Turns

RENDOM uses a right-handed world in metres:
- `+X` is right in the picture.
- `+Y` is forward (away from a camera looking from `-Y` towards `+Y`).
- `+Z` is up. `X cross Y = Z`.

## Example: resting, stacking, and turning

```json scene
{
  "schema": "rendom.scene/1",
  "name": "places_demo",
  "frame": [1080, 1920],
  "seed": 1,
  "objects": [
    {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "dark", "build": {"kind": "plane"}},
    {"name": "base", "class": "block", "size": [2.0, 1.2, 0.8], "at": [0.0, 0.0, 0.4], "look": "stone"},
    {"name": "top_box", "class": "block", "size": [0.8, 0.8, 0.6], "at": [0.0, 0.0, 1.1], "yaw": 30, "look": "warm"},
    {"name": "side_box", "class": "block", "size": [0.6, 0.6, 1.0], "at": [1.5, 0.0, 0.5], "look": "stone"}
  ],
  "looks": {
    "dark": {"kind": "material.plain", "values": {"colour": [0.05, 0.05, 0.06], "roughness": [0.5]}},
    "stone": {"kind": "material.plain", "values": {"colour": [0.30, 0.34, 0.40], "roughness": [0.8]}},
    "warm": {"kind": "material.plain", "values": {"colour": [0.55, 0.35, 0.18], "roughness": [0.7]}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [3, 2.8, 2.5]}}
  },
  "shots": [
    {"name": "s1", "from": 0, "to": 1, "shutter": 0, "camera": [
      {"at": 0, "pos": [0, -7, 2.0], "target": [0.3, 0, 0.7], "vfov": 34}
    ]}
  ]
}
```

## Computing `at` (box middle)

`at` is always the centre `[x, y, z]` of the object's box in metres:
- Floor plane at `z = 0`: `"size": [40, 40, 0.2], "at": [0, 0, -0.1], "build": {"kind": "plane"}`.
  A plane sits on the TOP face of its box (`-0.1 + 0.2 / 2 = 0.0 m`).
- Standing on `z = 0`: set `at[2] = size[2] / 2`. Example: `base` (`height = 0.8 m`) has `at[2] = 0.4 m`.
- Stacking B on A: set `B.at[2] = A.at[2] + A.size[2] / 2 + B.size[2] / 2`.
  Example: `top_box` (`height = 0.6 m`) on `base` (`top = 0.8 m`) has `at[2] = 0.8 + 0.3 = 1.1 m`.
- Placing B to the right of A with a `0.2 m` gap:
  `B.at[0] = A.at[0] + A.size[0] / 2 + 0.2 + B.size[0] / 2`.
  Example: `side_box` right of `base`: `0 + 1.0 + 0.2 + 0.3 = 1.5 m`.

## Turns (`yaw`) and object space

- `yaw` turns an object around Z in degrees, counterclockwise when seen from above (`+Z`). Default is `0`.
- For `pieces` and `points`, `rest_place`, `rest_turn`, and `start_place` in `table` are in object space (relative to `at`, unturned). Moving `at` or changing `yaw` moves all pieces and their flights together.
- Note: Today `scene.json` uses explicit `at` and `yaw`. Relational placement keys (`on`, `right_of`, `gap`) belong to `rendom-layout`, which is not built yet.

Next: `rendom guide camera`, `rendom guide looking`.
