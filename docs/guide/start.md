# Start: Your First Still and Film

Work in an empty folder. Begin with commands; nobody edits `scene.json` by hand:

- `rendom scene new --name demo --by anna` writes a ground, a sun and one shot of 2 s.
- `rendom clock set end 2 --by anna` gives the film its length.
- Then build: `rendom guide changing`.

## 1. The same as text (3 objects, no custom shaders)

A whole scene at once: save it as `demo.json` and take it over with `rendom scene new demo.json --by anna`. It becomes `scene.json`.

```json scene
{
  "schema": "rendom.scene/1",
  "name": "demo",
  "frame": [1080, 1920],
  "seed": 1,
  "objects": [
    {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "ground", "build": {"kind": "plane"}},
    {"name": "pillar", "class": "block", "size": [0.8, 0.8, 1.4], "at": [-0.9, 0.5, 0.7], "yaw": 15, "look": "stone"},
    {"name": "cube", "class": "block", "size": [1.0, 1.0, 1.0], "at": [1.0, 0.0, 0.5], "look": "warm"}
  ],
  "looks": {
    "ground": {"kind": "material.plain", "values": {"colour": [0.04, 0.045, 0.055], "roughness": 0.6}},
    "stone": {"kind": "material.slate"},
    "warm": {"kind": "material.plain", "values": {"colour": [0.55, 0.38, 0.20], "roughness": 0.7}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [1.0, 0.92, 0.82], "strength": 2.4}}
  },
  "shots": [
    {"name": "main", "from": 0, "to": 2, "shutter": 0, "camera": [
      {"at": 0, "pos": [0, -8, 2.2], "target": [0, 0, 0.8], "vfov": 34}
    ]}
  ]
}
```

Its times, if there is no `clock.json`, are in `time.json` beside it (24 fps, 2 s = 96,000 ticks):

```json time
{"rate": [24, 1], "end": 96000, "strikes": {}}
```

## 2. Render one still (needs GPU card)

```sh gpu
rendom frame --scene scene.json --at 0f --out out/demo_0.png
```

Expected JSON envelope on stdout:

```json expect
{"ok": true, "command": "frame", "data": {"file": "out/demo_0.png", "frame": 0, "tick": 0, "size": [540, 960], "samples": 32, "check": {"verdict": "pass"}}, "next": []}
```

- `--quality` defaults to `draft` (`540x960`, 32 samples — half the `[1080, 1920]` full size).
- Progress goes to stderr. Stdout holds only the JSON envelope.

## 3. Move one object, then render a full film

```sh
rendom scene set cube.at [0.4,-1.2,0.5] --by anna
```

Run `rendom frame` again with `--out out/demo_1.png`.

When your stills look right, go from scene to video clip:
1. Check GPU, driver, ffmpeg, and disk space: `rendom doctor`.
2. Render a draft sequence (resumes automatically if interrupted): `rendom render draft --scene scene.json --out out/draft`.
3. Check the sequence for missing frames, exposure, or jumps: `rendom film check --scene scene.json --dir out/draft`.
4. Encode a verified MP4 + `clip.json`: `rendom export clip --scene scene.json --dir out/draft --out out/draft/clip.mp4`.
5. Repeat with `rendom render final` (full 1080x1920, 32 samples) or `rendom render look` (64 samples for hero frames).

## Defaults and key rules

- Omitting `"build"` creates a solid box of `"size"` (`{"kind": "solid"}`).
- `focus` (`1.0 m`), `aperture` (`0.0 m`, all sharp), `shift` (`[0, 0]`), and `ease` (`"line"`) are optional in camera keys.
- `frame` must have a 9:16 ratio (`[1080, 1920]`). Object names cannot contain dots.
- Look values: single numbers need no brackets (`"roughness": 0.6`); colours/vectors take 3 numbers. Use spelling `colour`.
- Times come from `clock.json` beside the scene, or from `time.json` if there is none; the answer says which. `--time FILE` shares one across several scenes.

Next: `rendom guide changing`, `rendom guide places`, `rendom guide materials`, `rendom guide rendering`.
