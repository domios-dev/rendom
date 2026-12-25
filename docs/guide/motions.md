# Motions and Operators

Move boxes and pieces as pure functions of film time so any frame renders alone without simulation history.

## Example

```json scene
{
  "schema": "rendom.scene/1", "name": "motion_demo", "frame": [1080, 1920], "seed": 11,
  "objects": [
    {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "mat", "build": {"kind": "plane"}},
    {"name": "box", "class": "block", "size": [1.0, 0.8, 0.7], "at": [0, 0, 0.35], "look": "stone",
     "build": {"kind": "solid",
      "extra": {"start_place": {"vec3": [[1.4, -0.6, 2.6]]}, "spin": {"vec3": [[0.4, 1.1, -0.8]]}, "lift": {"f32": [0.5]}, "arrive": {"i32": [0]}},
      "operators": [{"name": "fly", "operator": "arrival", "set": {"land": 1.0, "flight": 0.8, "power": 2.2}}]}}
  ],
  "looks": {"mat": {"kind": "material.plain", "values": {"colour": [0.05, 0.06, 0.07]}}, "stone": {"kind": "material.slate"}, "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [1.0, 0.93, 0.84], "strength": 2.4}}},
  "shots": [{"name": "s1", "from": 0, "to": 2, "shutter": 0.5, "camera": [{"at": 0, "pos": [0, -7, 1.8], "target": [0, 0, 1.0], "vfov": 34}]}]
}
```

## Five values

- `operator`: built-in motion (`arrival`, `strike`, `hang`, `stop`, `fall`, `swap`, `grow`, `noise`) or a custom entry in `film.operators`.
- `land` / `at` (required): strike or seconds when pieces stop dead (`arrival`, `strike`, `swap`, `grow`) or begin moving (`hang`, `stop`, `fall`).
- `flight` & `power` (`arrival` defaults `0.62 s`, `2.2`): travel span in seconds and speed curve (`1` even, `> 1` whips hard into the stop, `< 1` eases slowly).
- `inputs` (default: resting pieces): optional earlier node name in `operators` (every node must feed the last: `operator.input`, `operator.unused`).
- Attributes (`extra` / `table`, `[right, away from the camera, up]` object-space metres): static columns (`id`, `rest_place`, `full_size`, `rest_turn`, `seed`, `birth`, `group`, `colour`, `anchor_place`, `anchor_turn`, `pattern_offset`, `arrive`, `start_place`, `spin`, `lift`, `fall_after`, `fall_speed`) vs moving outputs (`place`, `turn`, `size`, `radius`); `birth` hides pieces before that tick, and `fall.floor` (default `0 m`) is world Z.

What is there already: `rendom scene show`. All 8 operators and knobs: `rendom guide list operators` and `rendom guide list operators arrival`.

## Picture

Run `rendom guide motions --picture` to write `motions.png` from the example above (three moments showing the box spinning down with motion blur and stopping dead at `1.0 s`).

## Usual mistake

- Using `fall` on `points` (`points` have `rest_radius`, no `full_size`, and are not drawn yet) or omitting a required column (`operator.missing_attribute`).
- Writing a static attribute from a custom operator (`operator.writes_static`): operators may write only moving attributes (`place`, `turn`, `size`, `radius`) or custom columns.
