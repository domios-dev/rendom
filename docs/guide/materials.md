# Materials, Light, Sky, Snow, Moon, Dawn, and Fog

Materials, lights, sky, moon, fog, and tone curve live under `"looks"` in `scene.json`. Each entry has `"kind"`, optional `"surface"` (only for `material.film`), and optional `"values"` (defaults to `{}`).

## Example: slate with snow, glowing pane, key light, moon, and sky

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
    "ground": {"kind": "material.plain", "values": {"colour": [0.03, 0.035, 0.045], "roughness": 0.6, "snow": 0.4}},
    "slate": {"kind": "material.slate", "values": {"wet": 0.5, "snow": 0.6}},
    "lamp": {"kind": "material.pane", "values": {"glow": 2.0, "warmth": 2500, "cast": 2.0, "dark_share": 0}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.25, 1.0, 0.30], "colour": [0.75, 0.86, 1.0], "strength": 2.2}},
    "moon": {"kind": "light.moon", "values": {"way": [-0.25, 1.0, 0.30], "bright": 3.0, "size": 3.5}},
    "sky": {"kind": "light.sky", "values": {"low": [0.015, 0.023, 0.037], "high": [0.002, 0.003, 0.005], "dawn": 0.0}}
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

Run `rendom guide list materials` for one line per kind, `rendom guide list materials slate` (or `plain`, `pane`, `key`, `moon`, `sky`, `fog`, `finish`) for its knobs with main knobs first, or `rendom guide list presets` for ready-made looks and lights (`"preset": "wet_slate"` with overrides beside it or in `"values"`).

## Writing values, snow, moon, and dawn

- Single numbers take no brackets: `"roughness": 0.6`, `"strength": 2.2`, `"snow": 0.6`. Colours/vectors take 3 numbers. Always spell `colour`.
- Animate any scalar knob without a shader using a track named `"<look>.<knob>"` (e.g. `"lamp.glow"` or `"sky.dawn"`).
- **Snow:** `snow` (`0..1`) on `material.plain`, `material.slate`, `material.honey`, and `material.rock` lays snow on upward-facing surfaces (`0` none, `0.5` flat tops, `1` steeper roofs too).
- **Moon:** `light.moon` draws a glowing disc in the sky behind fog (`way`, `bright`, `size`, `colour`, `halo`, `halo_size`, `marks`). It is visual only — give `light.key`'s `direction` the same vector as `way` to cast moonlight from it.
- **Dawn:** `dawn` (`0..1`) on `light.sky` blends from night (`low`, `high`, `glow`, `fill`) to dawn (`dawn_low`, `dawn_high`, `dawn_glow`, `dawn_fill`), and `air.fog`'s `dawn_colour` follows it. Animate `"sky.dawn"` with a track.
- `material.plain` has `glow` (self-emission only); `material.pane` glows **and** casts real light onto nearby objects (`cast`).
- At most one each of `light.key`, `light.rim`, `light.sky`, `light.moon`, `air.fog`, and `picture.finish` (`look.twice`).

## Sky, tone curve, and how bright is bright

- **Default sky** (if `light.sky` is omitted) is dark night blue (`low: [0.015, 0.023, 0.037]`, `high: [0.0016, 0.0026, 0.0044]`).
- **Tone curve and bloom** (`picture.finish`) run automatically: linear `0.18` maps to `0.17` on screen (mid grey); `0.02` is dark charcoal; linear values **above `1.0`** (`strength: 2.2`, `glow: 2.0..6.0`) roll off smoothly towards `white: 0.94` with soft bloom. Very high `glow` (`> 8`) washes faces flat bright.
- There are no UVs: 3D patterns use `hit.pattern_point + hit.pattern_offset` in metres.

Next: `rendom guide shaders`, `rendom guide rendering`.
