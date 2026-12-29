# Lights

Light a scene with key light, rim outlines, spotlight cones, and small point lamps under `"looks"`.

## Example

```sh gpu
rendom scene new --name light_demo --by anna
rendom table make keep --builtin round_wall class=tower size=[10,10,20] on=ground --scene scene.json --by anna
rendom scene set looks.rim.preset silver_rim looks.rim.values.strength 3 looks.rim.values.draw 5 --by anna
rendom frame --scene scene.json --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `looks.<name>.values.direction` (`key` default `[-0.8,0.42,0.36]`, `rim` `[0.62,0.74,0.3]`): `[right, away from the camera, up]` pointing **towards** the light.
- `looks.<name>.values.strength` (`key` default `1`, `rim` `0.6`, `small` `1`): `0` off, `2` clear key; `light.small` fades by distance squared (`40` at 3 m).
- `looks.<name>.values.size` (`key` default `2.5` deg, `rim` `6` deg): `0.5` sharp shadow, `3` crisp filmic edge, `20` soft overcast.
- `looks.<name>.values.draw` & `draw_wide` (`rim`, `key`, defaults `0`, `0.3`): `draw` `3`–`5` rims curved or angled edges; `draw_wide` `0.08` hairline to `0.6` broad.
- `looks.<name>.values.place` & `angle` (`small`, `spot`, `angle` default `24` deg): `place` in metres; `18` tight beam, `50` wide wash (`beam` default `1`).

A lamp placed inside a mesh with `casts: true` is shut in by its own walls: place the lamp just outside the glass, or split the glass into a separate object with `casts: false`. A light may name a thing: `looks.<name>.lights keep` or `looks.<name>.behind keep` finds place and direction automatically (`rendom guide backlight`, unknown names fail with `scene.unknown_name`). For a thin pixel-width rim line on mesh silhouettes, see `rendom guide rim`.

Fast gives area shadows to a key wider than 1° and to the two strongest small lamps with radii above 1 mm (two lights total; dense arrays keep per-surface shadow choice). For dense forests in fast, `film.forest` is `exact` by default (34 ms on a dense forest at 1080p: cut-out leaf shadows everywhere and no plant thinned) or `light` (23 ms: direct leaf shadows stay cut out within 30 m while far crowns and sky probes use opaque cards, and small plants below 4 px thin out; far crowns read slightly darker inside). Lights act scene-wide. All values: `rendom guide list materials key` and `rendom guide list presets`.

## Picture

Run `rendom guide lights --picture` to write `lights.png` from the example above (warm key light on the left and a bright silver rim line down the right edge of the round tower).

## Usual mistake

- Adding a second `light.key` (`look.twice`) or switching `looks.sun.preset` without resetting `looks.sun "{}"` (old `values.colour` stays).
