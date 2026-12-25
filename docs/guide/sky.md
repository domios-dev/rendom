# Sky, Moon, and Dawn

Set the sky backdrop, place a moon disc behind the fog, and animate night into dawn under `"looks"`.

## Example

```sh gpu
rendom scene new --name sky_demo --by anna
rendom scene add keep class=tower size=[10,10,18] on=ground --by anna
rendom scene set looks.sky.preset night_sky looks.sky.values.dawn 0.35 --by anna
rendom scene set looks.moon.preset full_moon looks.moon.values.size 5 --by anna
rendom frame --scene scene.json --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `looks.sky.values.low` & `high` (defaults `[0.015,0.023,0.037]`, `[0.0016,0.0026,0.0044]`): horizon and overhead sky colour.
- `looks.sky.values.dawn` (default `0`): `0` night, `0.35` twilight, `1` full dawn (`dawn_low`, `dawn_high`, `dawn_glow`, `dawn_fill`); animate with track `sky.dawn`.
- `looks.sky.values.fill` (default `[0,0,0]`): ambient shadow light — `[0,0,0]` black shadows, `[0.01,0.02,0.04]` deep blue readable shadows.
- `looks.moon.values.way` & `size` (`light.moon` defaults `[-0.25,1,0.3]`, `2.4` deg): direction (`[right, away from the camera, up]`; `full_moon` `[-0.08,1,0.19]`) and width (`0.5` real, `5` poster).
- `looks.moon.values.bright` & `halo` (`light.moon` defaults `0`, `0.06`): disc brightness (`3` bright) and glow ring (`halo_size` default `9` deg, `marks` `0.35`).

Sky and moon work on the whole scene by themselves (unlike material looks, which objects name with `keep.look`). Existing looks: `rendom scene show`. All values: `rendom guide list materials sky`, `rendom guide list materials moon`, `rendom guide list presets`.

## Picture

Run `rendom guide sky --picture` to write `sky.png` from the example above (a large glowing moon over a twilight horizon behind the tower).

## Usual mistake

- Adding `light.moon` without pointing `light.key` `direction` to the same `way`: the moon is a sky disc only and casts no shadows (`look.twice` if doubled).
