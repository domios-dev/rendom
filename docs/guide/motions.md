# Motions and Operators

Every motion follows from film time, attributes and parameters alone, so any frame can be drawn by itself.

## Example: a flying box with `arrival`

```json scene
{
  "schema": "rendom.scene/1",
  "name": "motion_demo",
  "frame": [1080, 1920],
  "seed": 11,
  "objects": [
    {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "mat", "build": {"kind": "plane"}},
    {
      "name": "flying_box", "class": "block", "size": [0.8, 0.6, 0.5], "at": [0, 0, 0.25], "look": "mat",
      "build": {
        "kind": "solid",
        "extra": {
          "start_place": {"vec3": [[1.5, -2.0, 3.0]]},
          "spin": {"vec3": [[0.4, 1.1, -0.8]]},
          "lift": {"f32": [0.6]},
          "arrive": {"i32": [0]}
        },
        "operators": [
          {"name": "fly", "operator": "arrival", "set": {"land": "box.hit", "flight": 0.62, "power": 2.2}}
        ]
      }
    }
  ],
  "looks": {
    "mat": {"kind": "material.plain", "values": {"colour": [0.35, 0.38, 0.42], "roughness": 0.8}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [1.0, 0.93, 0.84], "strength": 2.4}}
  },
  "shots": [
    {"name": "s1", "from": 0, "to": 2, "shutter": 0.5, "camera": [
      {"at": 0, "pos": [0, -8, 2.2], "target": [0, 0, 1.0], "vfov": 34}
    ]}
  ]
}
```

## List all built-in operators from the binary

```sh
rendom guide list operators --json
```

```json expect
{"ok": true, "command": "guide list", "data": {"kind": "operators", "items": [{"name": "arrival"}]}}
```

`rendom guide list operators arrival` has unit, range, default and look of every parameter.

## Operator graph rules

`operators` is an ordered list of nodes. Each node has:
- `name`: unique node name in this graph.
- `operator`: built-in name (from `rendom guide list operators`) or a film operator in `film.operators`.
- `inputs` (optional): at most one earlier node name. Omitting it starts from the resting elements.
- `set`: map of parameters. Omitted parameters use their default; only required parameters (such as `land` or `at`) must be set. For `grow`, `axis` takes `"x"`, `"y"`, or `"z"` (default `"z"`).

Rules checked when loading `scene.json`:
- An input stands earlier in the list (`operator.input`), and every node feeds the last one (`operator.unused`).
- A missing column in `table` or `extra` is `operator.missing_attribute`.

## Static vs moving attributes

- Times are ticks, 48000 a second. `arrive` counts from `land`, below zero is earlier. `fall_after` counts from `at`, above zero is later. Before the tick `birth` of the film a piece is not there.
- `floor` of `fall` is a height in the world, as `at` of an object: 0 is the ground. `fall_speed` is `[right, back, up]`, so down is below zero.
- `fall` moves `pieces` only; `points` have no `full_size` (but `rest_radius`) and are not drawn yet.
- Built-in static piece columns: `id` (`u32`), `rest_place` (`vec3`), `full_size` (`vec3`), `rest_turn` (`turn`), `seed` (`u32`), `birth` (`i32`), `group` (`u32`), `colour` (`vec3`), `anchor_place` (`vec3`), `anchor_turn` (`turn`), `pattern_offset` (`vec3`), `arrive` (`i32`).
- Operators may write only moving attributes (`place`, `turn`, `size` for pieces; `place`, `radius` for points) or custom film columns. Writing a static attribute is refused (`operator.writes_static`).
- `rest_place`, `rest_turn`, and `start_place` are in object space (relative to `at`, `yaw = 0`).

Next: `rendom guide shaders`, `rendom guide time`.
