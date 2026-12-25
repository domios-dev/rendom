# Lights

Light a scene with key light, rim outlines, spotlight cones, and small point lamps under `"looks"`.

## Example

```sh
rendom scene new --name light_demo --by anna
rendom table make keep --builtin round_wall class=tower size=[10,10,22] on=ground look=earth with.thick=1 --scene scene.json --by anna
rendom scene set looks.sun.preset moonlight looks.sun.values.direction [-0.7,-0.4,0.5] looks.sun.values.strength 1.8 looks.rim.preset silver_rim looks.rim.values.direction [0.85,0.4,0.2] looks.rim.values.strength 3 looks.rim.values.draw 5 looks.rim.values.draw_wide 0.15 looks.lamp.preset candle_lamp looks.lamp.values.place [0,-7,1.5] looks.lamp.values.strength 40 --by anna
```

```json expect
{"ok": true, "command": "scene set", "data": {"rev": 3, "check": {"failed": 0}}}
```

## Five values

- `direction` (`key` default `[-0.8,0.42,0.36]`, `rim` `[0.62,0.74,0.3]`): `[right, away from the camera, up]` pointing **towards** the light (`-Y` lights the front face, `+Y` backlights from behind).
- `strength` (`key` default `1`, `rim` `0.6`, `small` `1`): `0` off, `2` clear moonlight; for `light.small`, brightness at 1 m fading by distance squared (`4` right against a wall, `35`–`50` at 3 m, `200` at 8 m).
- `size` (`key` default `2.5` deg, `rim` `6` deg): `0.5` sharp shadows, `3` crisp filmic edge, `20` soft overcast shadow.
- `draw` & `draw_wide` (`rim`, `key`): `draw` (default `0`, `3`–`5` bright silhouette line along curved or angled edges — a flat box viewed straight-on has no grazing edge); `draw_wide` (default `0.3`: `0.08` thin hairline, `0.6` broad wrap).
- `place`, `angle`, `beam` (`small`, `spot`): `place` in `[right, away from the camera, up]` metres; `spot` `angle` (default `24` deg: `18` tight pool, `50` wide wash) and `beam` (default `1`, visibility in fog).

What is there already (existing lights and positions): `rendom scene show`. All values and presets: `rendom guide list materials key` (or `rim`, `spot`, `small`) and `rendom guide list presets`.

## Picture

Run `rendom guide lights --picture` to write `lights.png` from the example above (cool moonlight on the left, a bright silver rim line down the right silhouette, and a warm lamp at its foot).

## Usual mistake

- Defining two `light.key` or two `light.rim` looks (`look.twice`): check `rendom scene show` first and edit the existing one (or add extra lamps as `light.spot` or `light.small`).
- Expecting `draw` on a flat box facing straight at the camera, or leaving `light.small` `strength` at `2` several metres away where it is too dim to see.
