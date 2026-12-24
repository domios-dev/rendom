# Start: Your First Still

Create a folder with two files: `scene.json` and `time.json`. Then render one frame.

## 1. Minimal scene (3 objects, no custom shaders)

Save as `scene.json`:

```json scene
{
  "schema": "rendom.scene/1",
  "name": "demo",
  "frame": [1080, 1920],
  "seed": 1,
  "objects": [
    {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "ground", "build": {"kind": "plane"}},
    {"name": "pillar", "class": "block", "size": [0.8, 0.8, 2.0], "at": [-0.9, 0.5, 1.0], "yaw": 15, "look": "stone"},
    {"name": "crate", "class": "block", "size": [1.0, 1.0, 1.0], "at": [1.0, 0.0, 0.5], "look": "warm"}
  ],
  "looks": {
    "ground": {"kind": "material.plain", "values": {"colour": [0.06, 0.06, 0.07], "roughness": [0.6]}},
    "stone": {"kind": "material.plain", "values": {"colour": [0.30, 0.34, 0.40], "roughness": [0.8]}},
    "warm": {"kind": "material.plain", "values": {"colour": [0.55, 0.38, 0.20], "roughness": [0.7]}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [3.0, 2.8, 2.5]}}
  },
  "shots": [
    {"name": "main", "from": 0, "to": 2, "shutter": 0, "camera": [
      {"at": 0, "pos": [0, -8, 2.2], "target": [0, 0, 1.0], "vfov": 34, "focus": 8}
    ]}
  ]
}
```

Save beside it as `time.json` (24 fps, 2 s = 96,000 ticks):

```json time
{"rate": [24, 1], "end": 96000, "strikes": {}}
```

## 2. Render a still (needs GPU card)

```sh gpu
rendom frame --scene scene.json --at 0f --out out/demo_0.png
```

Expected JSON envelope on stdout:

```json expect
{"ok": true, "command": "frame", "data": {"file": "out/demo_0.png", "frame": 0, "tick": 0, "size": [540, 960], "samples": 8, "check": {"verdict": "pass"}}, "next": []}
```

Progress lines go to stderr (one line per crate). Stdout holds only the JSON envelope.

## 3. Move one object and look again

Edit `"at"` on `"crate"` from `[1.0, 0.0, 0.5]` to `[0.4, -1.2, 0.5]` in `scene.json`.
Run `rendom frame` again with `--out out/demo_1.png`, then inspect both PNGs.

## Key rules to avoid mistakes

- `frame` must have a 9:16 ratio (`[1080, 1920]`) to match built-in qualities.
- Every object needs `name` (no dots), `class`, `size` (full metres), `at` (box middle), `look`.
- A scene needs one `light.key` look; without it, `rendom frame` refuses (`render.no_light`).
- Every entry in `looks.<name>.values` is a JSON array (`[0.8]`, not `0.8`). Use `colour`.
- `time.json` is read from the same folder as `--scene` unless you pass `--time FILE`.

Next: `rendom guide places`, `rendom guide camera`, `rendom guide scene`.
