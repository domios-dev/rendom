# Scene JSON Format (`rendom.scene/1`)

Reference the `rendom.scene/1` root keys, five `build.kind` object types, visibility switches, and external table layout.

## Example

File `scene.json`:

```json scene
{
  "schema": "rendom.scene/1", "name": "sample", "frame": [1080, 1920], "seed": 11,
  "objects": [
    {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "mat", "build": {"kind": "plane"}},
    {"name": "box_a", "class": "block", "size": [1, 1, 1], "at": [0, 0, 0.5], "look": "mat", "casts": true, "seen": "both"}
  ],
  "groups": [{"name": "all_boxes", "members": ["box_a"], "scale": 1}],
  "looks": {
    "mat": {"kind": "material.slate"},
    "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "strength": 2.5}}
  },
  "tracks": {"pulse": [{"at": 0, "value": 0}, {"at": 1, "value": 1, "ease": "smooth"}]},
  "shots": [{"name": "s1", "from": 0, "to": 2, "shutter": 0, "camera": [{"at": 0, "pos": [0, -6, 2], "target": [0, 0, 0.5], "vfov": 34}]}]
}
```

```sh gpu
rendom clock set end 2 --by anna
rendom frame --scene scene.json --at 0f
```

## Five values

- Root keys: `schema` (`"rendom.scene/1"`), `name`, `frame` (`[1080, 1920]`), `seed`, `objects`, `shots`, optional `groups`, `looks`, `tracks`, `film`, `parts`, `speed`, `models` (name to a list of objects drawn only as copies).
- `build.kind` (default `"solid"`): `"solid"` box, `"pieces"` box table, `"points"` point table, `"copies"` one row per copy of a thing in `models` (grass, trees), `"plane"` flat face, `"field"` bounds for `film.distance`.
- `seen` (default `"both"`): `"both"` everywhere, `"direct"` hidden from mirrors, `"mirror"` only in reflections.
- `casts` (default `true`): `false` casts no shadow and emits no light — for snow, sparks, or dust.
- `table`: `{"file": "tables/wall.json", "digest": "<sha256>"}` storing `maker` (`script`, `parameters`, `digest`) and `columns` (or binary `.rtab`).

Axes: `[right, away from the camera, up]` metres. What is there already: `rendom scene show`. More: `rendom guide changing`, `rendom guide tables`.

## Picture

Run `rendom guide scene --picture` to write `scene.png` from the example above (the slate block on the ground plane).

## Usual mistake

- Writing an unknown key (`scene.unknown_key`), putting a dot in a name, or drawing without `clock.json` / `time.json` (`rendom clock set end 2`).
