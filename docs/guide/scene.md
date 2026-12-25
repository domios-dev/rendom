# Scene JSON Format (`rendom.scene/1`)

A scene file is one JSON object. Unknown keys are refused with file and line (`scene.unknown_key`).

## Example root structure

```json scene
{
  "schema": "rendom.scene/1",
  "name": "sample",
  "frame": [1080, 1920],
  "seed": 11,
  "objects": [
    {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "mat", "build": {"kind": "plane"}},
    {"name": "box_a", "class": "block", "size": [1, 1, 1], "at": [0, 0, 0.5], "look": "mat"}
  ],
  "groups": [{"name": "all_boxes", "members": ["box_a"], "scale": 1}],
  "looks": {
    "mat": {"kind": "material.plain", "values": {"colour": [0.4, 0.4, 0.4], "roughness": 0.8}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [1.0, 0.93, 0.84], "strength": 2.5}}
  },
  "tracks": {"pulse": [{"at": 0, "value": 0}, {"at": 1, "value": 1, "ease": "smooth"}]},
  "shots": [
    {"name": "s1", "from": 0, "to": 2, "shutter": 0, "camera": [
      {"at": 0, "pos": [0, -6, 2], "target": [0, 0, 0.5], "vfov": 34}
    ]}
  ]
}
```

## Root keys

- `schema` (required): must be `"rendom.scene/1"`.
- `name` (required): film name, lowercase ASCII, digits, `_` or `.`.
- `frame` (required): `[width, height]` in pixels; only the aspect ratio matters (`[1080, 1920]`).
- `seed` (required): unsigned integer seed for deterministic sampling and piece randomness.
- `film` (optional): `{distance, light, air, operators}` for custom Slang shaders and operators.
- `objects` (required): list of visible objects.
- `groups` (optional): list of `{name, members, scale}`.
- `looks` (optional in schema, required for object materials): map of name to `{kind, surface, values}`.
- `tracks` (optional): map of name to list of `{at, value, ease}`.
- `shots` (required): ordered, non-overlapping list of `{name, from, to, shutter, camera}`.

## Object keys and `build.kind`

Required: `name` (no dots), `class` (string), `size` (`[x, y, z]` in metres, all > 0), `at` (`[x, y, z]` in metres), `look` (key in `looks`).
Optional: `yaw` (degrees around Z, default `0`), `seen` (`"both"`, `"direct"`: the camera sees it but no mirror does, `"mirror"`: only mirrors show it, and it casts no shadow and no light; not for `field`; default `"both"`), `casts` (default `true`; `false`: light does not notice it, so it casts no shadow, throws no light back and a glowing one lights nothing, while the camera and mirrors see it as before; for small things in the air such as snow, dust, sparks or birds; not for `field`), `size_reason` (string), `build` (default `{"kind": "solid"}`, a box of `size`).

Five `build.kind` values:
- `"solid"` (default when `"build"` is omitted): one box of `size`. Optional `extra` (1-row attribute table) and `operators`.
- `"pieces"`: many boxes in `table` (inline or external file), optional `operators`.
- `"points"`: many points in `table`, optional `operators`.
- `"plane"`: flat horizontal top face of the object's box (`z = at[2] + size[2] / 2`).
- `"field"`: distance field drawn by `film.distance` (`size` and `at` give its bounds).

## Names and external tables

- Objects and groups share one name space. Dots are forbidden in object and group names.
- Piece/point `table` values count from the object's `at` with `yaw = 0` (object space).
- Large tables can live outside `scene.json`: `"table": {"file": "tables/wall.json", "digest": "<sha256>"}`.
  The external file uses `"schema": "rendom.table/1"` with `maker` (`script`, `parameters`, `digest`) and `columns`.

This is the plain form. The written form, with relations, parts and repeats, works in the same commands: `rendom guide parts`.

Next: `rendom guide sizes`, `rendom guide places`, `rendom guide motions`.
