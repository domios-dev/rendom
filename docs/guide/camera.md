# Camera and Shots

A film is a list of ordered, non-overlapping `shots`. Each shot defines a camera path over time.

## Example: two shots with camera motion

```json scene
{
  "schema": "rendom.scene/1",
  "name": "cam_demo",
  "frame": [1080, 1920],
  "seed": 1,
  "objects": [
    {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "mat", "build": {"kind": "plane"}},
    {"name": "pillar", "class": "block", "size": [0.8, 0.8, 1.4], "at": [0, 0, 0.7], "look": "mat"}
  ],
  "looks": {
    "mat": {"kind": "material.plain", "values": {"colour": [0.35, 0.38, 0.42], "roughness": 0.8}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [1.0, 0.93, 0.84], "strength": 2.4}}
  },
  "shots": [
    {
      "name": "wide", "from": 0, "to": 2, "shutter": 0.5,
      "camera": [
        {"at": 0, "pos": [0, -10, 2.5], "target": [0, 0, 1.0], "vfov": 34, "focus": 10, "aperture": 0.0, "shift": [0, 0.05], "ease": "smooth"},
        {"at": 2, "pos": [2, -8, 2.2], "target": [0, 0, 1.0], "vfov": 34}
      ]
    },
    {
      "name": "close", "from": 2, "to": 4, "shutter": 0,
      "camera": [
        {"at": 2, "pos": [0, -5, 1.5], "target": [0, 0, 0.7], "vfov": 30}
      ]
    }
  ]
}
```

## Shot keys

- `name`: unique shot name.
- `from`, `to`: start and end time (seconds or strike expression). Must satisfy `from < to`.
- `shutter` (optional, default `0`): fraction of one frame (`0` to `1`) open for motion blur. `0` is no blur; `0.5` is a 180-degree shutter.
- `camera`: one or more keyframes in strictly increasing `at` order.

## Camera keyframe fields

Required:
- `at`: time in seconds or strike expression (e.g. `0`, `"cut"`, `"box.hit+0.2"`).
- `pos`: camera position `[x, y, z]` in metres.
- `target`: point `[x, y, z]` at screen centre (when `shift` is `[0, 0]`). Must not lie straight above or below `pos`.
- `vfov`: vertical field of view in degrees (`30` to `40` is a natural lens).

Optional:
- `focus` (default `1.0`): sharp focus distance in metres along the view axis.
- `aperture` (default `0.0`): lens opening diameter in metres. `0` keeps everything sharp (so `focus` has no blur effect when `aperture` is `0`).
- `shift` (default `[0, 0]`): `[x, y]` shift in shares of picture height. `[0, 0.25]` shows more sky while keeping vertical walls upright.
- `ease` (default `"line"`): `"line"`, `"hold"`, `"smooth"` (smoothstep), `"in"` (`u^2`), `"out"` (alias `"stop"`), or `"spline"` (monotone cubic).

## Screen coordinates and framing

- Screen `x` runs `0` (left) to `1` (right); `y` runs `0` (top) to `1` (bottom). No camera roll.
- At distance `d` metres, visible height is `H = 2 * d * tan(vfov / 2)` metres, and visible width is `W = H * (frame[0] / frame[1])`.
  For 9:16 (`[1080, 1920]`) with `vfov = 34` degrees at `d = 8 m`: `H = 4.89 m`, `W = 2.75 m`.

Next: `rendom guide time`, `rendom guide looking`.
