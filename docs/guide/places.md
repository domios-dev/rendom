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
    "dark": {"kind": "material.plain", "values": {"colour": [0.03, 0.035, 0.045], "roughness": 0.5}},
    "stone": {"kind": "material.slate"},
    "warm": {"kind": "material.plain", "values": {"colour": [0.55, 0.35, 0.18], "roughness": 0.7}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [1.0, 0.93, 0.84], "strength": 2.4}}
  },
  "shots": [
    {"name": "s1", "from": 0, "to": 1, "shutter": 0, "camera": [
      {"at": 0, "pos": [0, -7, 2.0], "target": [0.3, 0, 0.7], "vfov": 34}
    ]}
  ]
}
```

Omitting `"build"` makes a solid box. Omitting `"focus"` in a camera key defaults to `1.0 m` (with `aperture: 0`, everything is sharp).

## Computing `at` (box middle)

`at` is always the centre `[x, y, z]` of the object's box in metres:
- Floor plane at `z = 0`: `"size": [40, 40, 0.2], "at": [0, 0, -0.1], "build": {"kind": "plane"}`.
  A plane sits on the TOP face of its box (`-0.1 + 0.2 / 2 = 0.0 m`).
- Standing on `z = 0`: set `at[2] = size[2] / 2`. Example: `base` (`height = 0.8 m`) has `at[2] = 0.4 m`.
- Stacking B on A: set `B.at[2] = A.at[2] + A.size[2] / 2 + B.size[2] / 2`.
  Example: `top_box` (`height = 0.6 m`) on `base` (`top = 0.8 m`) has `at[2] = 0.8 + 0.3 = 1.1 m`.
- Side-by-side (`yaw = 0`) with a `gap` in metres:
  `B.at[0] = A.at[0] + A.size[0] / 2 + gap + B.size[0] / 2`.
  Example: `side_box` right of `base` with `0.2 m` gap: `0 + 1.0 + 0.2 + 0.3 = 1.5 m`.

## Turns (`yaw`) and rotated footprints

- `yaw` turns an object around Z in degrees, counterclockwise seen from above (`+Z`). Default is `0`.
- When a box is turned (`yaw != 0`, `r = radians(yaw)`), its world half-width along X is:
  `half_x = 0.5 * (size[0] * |cos(r)| + size[1] * |sin(r)|)`
  and along Y is `half_y = 0.5 * (size[0] * |sin(r)| + size[1] * |cos(r)|)`.
  Use `half_x` / `half_y` instead of `size[0] / 2` when placing a neighbour beside a turned box.
- For `pieces` and `points`, `rest_place`, `rest_turn`, and `start_place` in `table` are in object space (relative to `at`, unturned). Moving `at` or changing `yaw` moves all pieces together.

To let the engine do this arithmetic, write relations: `rendom guide parts`.

Next: `rendom guide camera`, `rendom guide looking`.
