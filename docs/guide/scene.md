# Scene JSON Format (`rendom.scene/1`)

Reference the `rendom.scene/1` root keys, `build.kind` object types, visibility switches, and external table layout.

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

- Root keys: `schema` (`"rendom.scene/1"`), `name`, `frame` (`[1080, 1920]`), `seed`, `objects`, `shots`, optional `groups`, `looks`, `tracks`, `film`, `parts`, `speed`, `models`.
- `build.kind` & `build.set`: `"mesh"`, `"copies"`, `"plane"`, `"volume"`, `"field"` (`rendom guide shapes`; shape values go under `build.set`, e.g. `tower.build.set.crenels 0`).
- `scene new` & placement: starts with `ground` plus `sun`/`earth`; with `on=`, `at` takes `[x,y]`; add `hangs="reason"` when placed above `ground`.
- `scene set` & `size_reason`: `scene set` applies all-or-nothing; pass `size_reason="headland"` when an object exceeds its class size bounds.
- `seen`, `casts`, `table`: `seen` (`"both"`, `"direct"`, `"mirror"`), `casts` (`false` for snow/dust), external `table` (`file` + `digest`, JSON or `.rtab`).

`frame` is `[width, height]` in any shape: `[1080, 1920]` upright, `[1920, 1080]` wide. Axes: `[right, away from the camera, up]` metres. Inspect `ground` and existing looks with `rendom scene show` before adding a sea plane. More: `rendom guide changing`, `rendom guide tables`.

## Picture

Run `rendom guide scene --picture` to write `scene.png` from the example above (the slate block on the ground plane).

## Usual mistake

- Writing an unknown key (`scene.unknown_key`), putting a dot in a name, or drawing without `clock.json` / `time.json` (`rendom clock set end 2`).
