# Light from behind

Stand a huge moon behind a tower, so that it throws dark shafts through the fog and its edges catch the light.

## Example

```sh gpu
rendom scene new --name backlight_demo --by anna
rendom table make keep --builtin round_wall class=tower size=[10,10,20] on=ground --scene scene.json --by anna
rendom scene set looks.sun "{}" looks.sun.preset moon_behind looks.sun.behind keep --by anna
rendom scene set looks.moon.preset poster_moon looks.moon.behind keep looks.fog.preset moonlit_layers --by anna
rendom frame --scene scene.json --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `looks.<light>.behind` or `.lights`, the name of an object or group: moon and lamps find their place by themselves; `aside` and `above` turn them, in degrees.
- `looks.fog.values.shafts` (default `0`): `1` dark shafts as in real air, `2.5` drawn clearly, `6` for small flying things; at `0` light shines through towers.
- `looks.<key>.values.size` (`key` default `2.5` deg): `1` sharp rays, `10` one soft shadow in the air.
- `looks.<key>.values.edges` (default `0`): `2.5` draws the edges of stones on their dark side, `0` leaves a black shape.
- `looks.<key>.values.glint` (default `1`): `0` water shows only the moon, `1` also a burnt second light beside it.

A window: track `<pane>.lit` from 0 to 1 lights the panes one after another, each with a `flare`. Sky and water: presets `moon_night`, `black_mirror`. All values: `rendom guide list materials key`, `rendom guide list materials fog`.

## Picture

Run `rendom guide backlight --picture` to write `backlight.png` from the example above (a dark tower before a huge moon, bright fog around it).

## Usual mistake

- Moon and key stand in two directions: the shafts then do not run away from the moon. Give both the same `behind`, `aside` and `above`.
