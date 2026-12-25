# Scene JSON Format (`rendom.scene/1`)

Reference the `rendom.scene/1` root keys, five `build.kind` object types, visibility switches, and external table layout.

## Example

```json scene
{
  "schema": "rendom.scene/1", "name": "sample", "frame": [1080, 1920], "seed": 11,
  "objects": [
    {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "mat", "build": {"kind": "plane"}},
    {"name": "box_a", "class": "block", "size": [1, 1, 1], "at": [0, 0, 0.5], "look": "mat", "casts": true, "seen": "both"}
  ],
  "groups": [{"name": "all_boxes", "members": ["box_a"], "scale": 1}],
  "looks": {"mat": {"kind": "material.slate"}, "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "strength": 2.5}}},
  "tracks": {"pulse": [{"at": 0, "value": 0}, {"at": 1, "value": 1, "ease": "smooth"}]},
  "shots": [{"name": "s1", "from": 0, "to": 2, "shutter": 0, "camera": [{"at": 0, "pos": [0, -6, 2], "target": [0, 0, 0.5], "vfov": 34}]}]
}
```

## Five values

- Root keys: `schema` (`"rendom.scene/1"`), `name`, `frame` (`[1080, 1920]`), `seed`, `objects` (sizes/places in `[right, away from the camera, up]` metres), `shots`, plus optional `groups` (`members`, `scale` default `1`), `looks`, `tracks`, `film`, `parts`.
- `build.kind` (default `"solid"`): `"solid"` (box, optional `extra`/`operators`), `"pieces"` (many boxes in `table`), `"points"` (point `table`), `"plane"` (flat top face), `"field"` (bounds for `film.distance`).
- `seen` (default `"both"`): `"both"`, `"direct"` (hidden from mirrors), `"mirror"` (only in reflections; casts no shadow or light).
- `casts` (default `true`): `false` casts no shadow and emits no light — for snow, sparks, dust.
- External `table`: `{"file": "tables/wall.json", "digest": "<sha256>"}` storing `maker` (`script`, `parameters`, `digest`) and `columns` (or binary `.rtab`).

What is there already: `rendom scene show`. All values: `rendom guide changing`, `rendom guide places`, `rendom guide parts`, `rendom guide tables`.

## Picture

Run `rendom guide scene --picture` to write `scene.png` from the example above (the slate block on the ground plane from the `rendom.scene/1` file).

## Usual mistake

- Writing an unknown key (`scene.unknown_key`) or putting a dot in an object or group name: objects and groups share one dot-free namespace.
- Editing `scene.json` by hand instead of using `rendom scene set` or `rendom scene apply`: commands validate classes, relations, and revisions before writing.
