# Materials, Light, Sky, Fog, and Brightness

Materials, lights, sky, fog, and tone curve live under `"looks"` in `scene.json`. Each entry has `"kind"`, optional `"surface"` (only for `material.film`), and optional `"values"` (defaults to `{}`).

## Example: built-in stone, glowing pane, key light, and sky

```json scene
{
  "schema": "rendom.scene/1",
  "name": "mat_demo",
  "frame": [1080, 1920],
  "seed": 1,
  "objects": [
    {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "ground", "build": {"kind": "plane"}},
    {"name": "stone_block", "class": "block", "size": [0.9, 0.9, 1.4], "at": [0, 0, 0.7], "look": "slate"},
    {"name": "lantern", "class": "block", "size": [0.35, 0.35, 0.35], "at": [0, 0, 1.575], "look": "lamp"}
  ],
  "looks": {
    "ground": {"kind": "material.plain", "values": {"colour": [0.03, 0.035, 0.045], "roughness": 0.6}},
    "slate": {"kind": "material.slate", "values": {"wet": 0.6}},
    "lamp": {"kind": "material.pane", "values": {"glow": 2.0, "warmth": 2500, "cast": 2.0, "dark_share": 0}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [0.85, 0.92, 1.0], "strength": 2.2}},
    "sky": {"kind": "light.sky", "values": {"low": [0.015, 0.023, 0.037], "high": [0.002, 0.003, 0.005]}}
  },
  "shots": [
    {"name": "s1", "from": 0, "to": 1, "shutter": 0, "camera": [
      {"at": 0, "pos": [0, -6, 1.8], "target": [0, 0, 0.9], "vfov": 34}
    ]}
  ]
}
```

## List all built-in looks and knobs

```sh
rendom guide list materials --json
```

```json expect
{"ok": true, "command": "guide list", "data": {"kind": "materials", "items": [{"name": "material.slate"}]}}
```

Run `rendom guide list materials` for one line per kind, or `rendom guide list materials slate` (or `material.plain`, `light.key`, `air.fog`, `picture.finish`) for its knobs in priority order.

## Writing values

- Single numbers need no brackets: `"roughness": 0.6`, `"strength": 2.2`, `"wet": 0.6`.
- Colours and vectors take 3 numbers: `"colour": [0.5, 0.4, 0.3]`. Always spell `colour`.
- Animate any scalar knob without a shader by adding a track named `"<look>.<knob>"` (e.g. `"lamp.glow"`).
- `material.plain` has `colour`, `roughness`, `metal`, `mirror`, `chalk`, and `glow` (self-emission only).
- `material.pane` is a glowing window that **also casts real light** onto nearby objects (`cast`).
- At most one each of `light.key`, `light.rim`, `light.sky`, `air.fog`, and `picture.finish` (`look.twice`).

## Sky, tone curve, and how bright is bright

- **Default sky** (when no `light.sky` is written) is dark night blue: `low: [0.015, 0.023, 0.037]` at the horizon to `high: [0.0016, 0.0026, 0.0044]` straight above. Add `light.sky` to change it or add ambient shadow `fill`.
- **Tone curve and bloom** (`picture.finish`) run automatically with defaults:
  - Linear `0.18` maps to `0.17` on screen (mid grey); `0.02` is dark charcoal.
  - Linear values **above `1.0`** (e.g. `strength: 2.2` or `glow: 2.0..6.0`) compress smoothly towards `white: 0.94` and create soft bloom rather than hard clipping. Very high `glow` (`> 8`) washes faces flat bright.
- There are no UVs: 3D patterns use `hit.pattern_point + hit.pattern_offset` in metres.

Next: `rendom guide shaders`, `rendom guide rendering`.
