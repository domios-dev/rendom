# Sky, Moon, and Dawn

Set the sky backdrop, place a moon disc behind the fog, and animate night into dawn under `"looks"`.

## Example

```sh
rendom scene new --name sky_demo --by anna
rendom scene add keep class=tower size=[10,10,18] on=ground look=earth --by anna
rendom scene set looks.sky.preset night_sky looks.sky.values.dawn 0.35 looks.moon.preset full_moon looks.moon.values.size 5 looks.sun.preset moonlight looks.sun.values.direction [-0.08,1,0.19] looks.sun.values.strength 2 --by anna
```

```json expect
{"ok": true, "command": "scene set", "data": {"rev": 3, "check": {"failed": 0}}}
```

## Five values

- `low` & `high` (`light.sky`, defaults `[0.015,0.023,0.037]` / `[0.0016,0.0026,0.0044]`): horizon and overhead sky colour (omitting `light.sky` gives dark night blue).
- `dawn` (`light.sky`, default `0`, `0..1`): `0` night, `0.3` early twilight, `0.5` warm twilight, `1` full dawn (`dawn_low`/`dawn_high`/`dawn_glow`/`dawn_fill`); animate with track `"sky.dawn"`.
- `fill` (`light.sky`, default `[0,0,0]`): ambient light in shadows (`[0,0,0]` black shadows; `[0.01,0.02,0.04]` deep blue readable shadows).
- `way` & `size` (`light.moon`, `full_moon` defaults `[-0.08,1,0.19]`, `2.8` deg): `[right, away from the camera, up]` direction (`+Y` behind the subject; keep `x` near `-0.12..0.12` in a 9:16 portrait frame) and disc width (`0.5` real sky, `4`–`6` poster moon).
- `bright` & `halo` (`light.moon`, defaults `0` / `0.06`, `full_moon` `3` / `0.08`): disc brightness and glow ring (`halo_size` default `9` deg; `marks` default `0.35` for grey plains).

What is there already: `rendom scene show`. All values and presets: `rendom guide list materials sky`, `rendom guide list materials moon`, and `rendom guide list presets`.

## Picture

Run `rendom guide sky --picture` to write `sky.png` from the example above (a large glowing moon over a twilight horizon behind the tower silhouette).

## Usual mistake

- Adding `light.moon` without pointing `light.key` (`direction`) to the same `way`: `light.moon` is a sky disc only and casts no shadows.
- Adding a second `light.sky` or `light.moon` entry (`look.twice`): check `rendom scene show` first; at most one of each per scene.
