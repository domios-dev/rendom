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
    {"name": "pillar", "class": "block", "size": [1, 1, 2], "at": [0, 0, 1], "look": "mat"}
  ],
  "looks": {
    "mat": {"kind": "material.plain", "values": {"colour": [0.35, 0.38, 0.42], "roughness": [0.8]}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [3, 2.8, 2.5]}}
  },
  "shots": [
    {
      "name": "wide", "from": 0, "to": 2, "shutter": 0.5,
      "camera": [
        {"at": 0, "pos": [0, -10, 2.5], "target": [0, 0, 1.0], "vfov": 34, "focus": 10, "aperture": 0.0, "shift": [0, 0.05], "ease": "smooth"},
        {"at": 2, "pos": [2, -8, 2.2], "target": [0, 0, 1.2], "vfov": 34, "focus": 8.2}
      ]
    },
    {
      "name": "close", "from": 2, "to": 4, "shutter": 0,
      "camera": [
        {"at": 2, "pos": [0, -5, 1.5], "target": [0, 0, 1.0], "vfov": 30}
      ]
    }
  ]
}
```

## Shot keys

- `name`: unique shot name.
- `from`, `to`: start and end time (seconds or strike expression). Must satisfy `from < to`.
- `shutter` (optional, default `0`): fraction of one frame (`0` to `1`) that the shutter stays open for motion blur. `0` means no motion blur; `0.5` is a 180-degree shutter.
- `camera`: one or more keyframes in strictly increasing `at` order.

## Camera keyframe fields

- `at` (required): time in seconds or strike expression (e.g. `0`, `"cut"`, `"box.hit+0.2"`).
- `pos` (required): camera position `[x, y, z]` in metres.
- `target` (required): point `[x, y, z]` at screen centre (when `shift` is `[0, 0]`). Must not lie straight above or below `pos`.
- `vfov` (required): vertical field of view in degrees (e.g. `30` to `40` for a clean lens).
- `focus` (optional, default `1.0`): sharp focus distance in metres along the view axis.
- `aperture` (optional, default `0.0`): lens opening diameter in metres. `0` keeps everything sharp.
- `shift` (optional, default `[0, 0]`): `[x, y]` shift in shares of picture height. `[0, 0.25]` shows more sky while keeping vertical walls upright.
- `ease` (optional, default `"line"`): interpolation to the next key:
  `"line"`, `"hold"`, `"smooth"` (cubic smoothstep), `"in"` (`u^2`), `"out"` (alias `"stop"`), or `"spline"` (monotone cubic, never overshoots).

## Screen coordinates and framing

- Screen `x` runs `0` (left) to `1` (right); `y` runs `0` (top) to `1` (bottom). No camera roll.
- At distance `d` metres, visible height is `2 * d * tan(vfov / 2)` metres.
  With `vfov = 34` degrees and `d = 8 m`, visible height is `4.89 m` and width (9:16) is `2.75 m`.

Next: `rendom guide time`, `rendom guide looking`.
