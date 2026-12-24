# Materials and Light

Materials and lights live under `"looks"` in `scene.json`. Each entry has `"kind"`, optional `"surface"`, and `"values"`.

## Example: plain materials and one key light

```json scene
{
  "schema": "rendom.scene/1",
  "name": "mat_demo",
  "frame": [1080, 1920],
  "seed": 1,
  "objects": [
    {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "slate", "build": {"kind": "plane"}},
    {"name": "cube", "class": "block", "size": [1, 1, 1], "at": [0, 0, 0.5], "look": "brass"}
  ],
  "looks": {
    "slate": {"kind": "material.plain", "values": {"colour": [0.08, 0.10, 0.14], "roughness": [0.75], "metal": [0.0]}},
    "brass": {"kind": "material.plain", "values": {"colour": [0.65, 0.48, 0.22], "roughness": [0.35], "metal": [0.8]}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [3.0, 2.8, 2.5]}}
  },
  "shots": [
    {"name": "s1", "from": 0, "to": 1, "shutter": 0, "camera": [
      {"at": 0, "pos": [0, -6, 1.8], "target": [0, 0, 0.5], "vfov": 34}
    ]}
  ]
}
```

## List available materials from the binary

```sh
rendom guide list materials --json
```

```json expect
{"ok": true, "command": "guide list", "data": {"kind": "materials", "items": []}}
```

## What `rendom frame` draws today

Every entry in `"values"` is a JSON array of numbers (`[0.8]`, not `0.8`). Use British spelling `"colour"`.

1. `material.plain` (built-in surface):
   - `colour`: `[r, g, b]` linear Rec.709 (default `[0.5, 0.5, 0.5]`).
   - `roughness`: `[x]` from `0.0` mirror to `1.0` matte (default `[0.8]`).
   - `metal`: `[x]` from `0.0` dielectric to `1.0` metal (default `[0.0]`).
2. `material.film` (custom Slang surface):
   - Requires `"surface": "path/to/file.slang"` relative to `scene.json`.
   - Any arrays under `"values"` are exposed to Slang via `import names; filmValue(...)` / `filmValue3(...)`.
3. `light.key` (directional light):
   - Required: exactly one `light.key` per scene today (`render.no_light` if missing, `render.look_kind` if more than one).
   - `direction`: `[x, y, z]` vector pointing **towards** the light (non-zero; normalized automatically).
   - `colour`: `[r, g, b]` linear light intensity arriving at a hit.

## Colour and pattern rules

- All colours inside the engine are linear Rec.709. PNG output converts to sRGB; EXR stays linear.
- A white matte surface (`colour: [1, 1, 1]`) facing a light of `[1, 1, 1]` produces exactly `1.0`.
- There are no UVs. Solid 3D patterns evaluate `hit.pattern_point + hit.pattern_offset` in metres, so patterns never stretch or swim when pieces move or grow.

Next: `rendom guide shaders`, `rendom guide rendering`.
