# Sky, Moon, and Dawn

Set the sky backdrop, place a moon disc behind the fog, and animate night into dawn under `"looks"`.

## Example

```sh
rendom scene new --name sky_demo --by anna
rendom scene set looks.sky '{"preset":"night_sky","values":{"dawn":0.4}}' looks.moon '{"preset":"full_moon","values":{"way":[-0.08,1.0,0.19],"size":5.0,"bright":3.5}}' looks.sun '{"preset":"moonlight","values":{"direction":[-0.08,1.0,0.19],"strength":2.0}}' --by anna
rendom scene add keep class=tower size=[10,10,18] on=ground look=earth --by anna
```

```json expect
{"ok": true, "command": "scene add", "data": {"rev": 3, "check": {"failed": 0}}}
```

## Five values

- `low` & `high` (`light.sky`): horizon colour and zenith colour (omitting `light.sky` gives dark night blue).
- `dawn` (`light.sky`, `0..1`): `0` night (`low`/`high`/`glow`/`fill`), `0.5` twilight amber, `1` full dawn (`dawn_low`/`dawn_high`/`dawn_glow`/`dawn_fill`); animate with track `"sky.dawn"`.
- `fill` (`light.sky`): ambient light colouring shadows (`[0,0,0]` pitch-black shadows; `[0.01,0.02,0.04]` deep blue readable shadows).
- `way` & `size` (`light.moon`): direction to the disc and its width in degrees (`0.5` real sky, `4`–`6` dramatic poster moon).
- `bright` & `halo` (`light.moon`): disc glow (`3` luminous silver) and halo ring (`halo_size` sets radius; `marks` shows dark plains).

All values: `rendom guide list materials sky` and `rendom guide list materials moon`.

## Picture

Run `rendom guide sky --picture` to write `sky.png` from the example above (a large glowing moon over a twilight horizon behind the tower silhouette).

## Usual mistake

- Adding `light.moon` and expecting moonlight on objects: `light.moon` is a sky disc only — set `light.key`'s `direction` to the same vector as `moon.way` to light the scene from it.
- Adding two `light.sky` or two `light.moon` entries (`look.twice`): at most one of each per scene.
