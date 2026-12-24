# Sizes, Units, and Size Classes

One scene unit is 1 metre (`m`). Every `size`, `at`, `pos`, `target`, `focus`, and `aperture` is in metres.

## Example: human-scale objects

```json scene
{
  "schema": "rendom.scene/1",
  "name": "sizes_demo",
  "frame": [1080, 1920],
  "seed": 1,
  "objects": [
    {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "mat", "build": {"kind": "plane"}},
    {"name": "person_ref", "class": "person", "size": [0.5, 0.35, 1.75], "at": [-1.2, 0, 0.875], "look": "mat"},
    {"name": "door_ref", "class": "door", "size": [0.9, 0.15, 2.1], "at": [0.8, 0, 1.05], "look": "mat"}
  ],
  "looks": {
    "mat": {"kind": "material.plain", "values": {"colour": [0.35, 0.35, 0.38], "roughness": [0.8]}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.4, -0.6, 0.7], "colour": [3, 2.8, 2.5]}}
  },
  "shots": [
    {"name": "s1", "from": 0, "to": 1, "shutter": 0, "camera": [
      {"at": 0, "pos": [0, -7, 1.6], "target": [0, 0, 1.0], "vfov": 34}
    ]}
  ]
}
```

## List all size classes from the binary

```sh
rendom guide list classes --json
```

```json expect
{"ok": true, "command": "guide list", "data": {"kind": "classes", "items": []}}
```

Run `rendom guide list classes` (plain text) for every class name, alias, and allowed real height and longest-side range in metres.

## Rules for `size` and `class`

- `size` is `[width_x, depth_y, height_z]` in full metres, never half-extents.
- All three numbers must be finite and strictly greater than `0` (`scene.bad_size` otherwise).
- Every object requires `"class"` from `rendom guide list classes` (such as `person`, `door`, `block`, `wall`, `tower`, `rock`, `stage`, or `free`).
- Class `free` allows any size but requires a non-empty `"size_reason"` sentence. Any other class outside its real range also uses `"size_reason"` to explain why.

## Model scale (`groups[].scale`)

- A miniature model puts `"scale": 24` on its group (`1 m` in the scene = `24 m` real, 1:24).
- `scale` does not move or resize geometry; it gives **real size = size * scale**.
- Keep a real `person` (`1.75 m` high) outside the scaled model group. Never scale a person to fake a miniature.

Next: `rendom guide places`, `rendom guide camera`.
