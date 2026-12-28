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
- `looks.<name>.values.screen_width` (`rim`, default `0`): width in output pixels measured in from a mesh's lit silhouette. Pair with `screen_falloff` (`0`–`1`, tapers the line as the edge turns away from the light), `screen_aim` (`0`–`1`, aims the lit side toward `aim`), `screen_depth_gap` (metres behind the silhouette required to draw a line, keeping touching pairs clean), `screen_marked` (`1` restricts the rim to mesh parts whose `material.plain` sets `rim_receiver: 1`, without lighting the rest of the scene or fog), and `screen_light` (`0`–`1`, default `0`: scales the line by shadowed light reaching the surface from beams and lamps so figures fade out of the light). For near-black rimmed figures across Fast, Look and Final, set `colour: [0,0,0]`, `mirror: 0`, `chalk: 0`, `rim_receiver: 1` on their material. Example for a thin warm 4K rim: `screen_width: 1.25`, `screen_falloff: 0.72`, `screen_aim: 1`, `screen_depth_gap: 0.42`, `screen_marked: 1`, `screen_light: 1`, `aim: [0.28, 3.8, 1.9]`, `colour: [2.15, 0.92, 0.15]`, `strength: 1`, `draw: 0`. This mode takes a sample across the whole picture each round.
- `looks.<name>.values.place` & `angle` (`small`, `spot`, `angle` default `24` deg): `place` in metres; `18` tight beam, `50` wide wash (`beam` default `1`).

A light may name a thing: `looks.<name>.lights keep` or `looks.<name>.behind keep` finds place and direction by itself (`rendom guide backlight`); an unknown name is refused (`scene.unknown_name`).

Fast gives area shadows to a key wider than 3° and to the strongest small lamps with radii above 1 mm, with two lights total. Dense lamp arrays keep their per-surface shadow choice.
At 1080p on an RTX 4090, paired measurements added a median 1.1 ms with one qualifying light and 1.5 ms with two. The visibility pass runs only when a light qualifies.

Lights work on the whole scene by themselves (unlike material looks, which objects name with `keep.look`). Existing looks and active values: `rendom scene show` and `rendom scene show <look>`. All values: `rendom guide list materials key` and `rendom guide list presets`.

## Picture

Run `rendom guide lights --picture` to write `lights.png` from the example above (warm key light on the left and a bright silver rim line down the right edge of the round tower).

## Usual mistake

- Adding a second `light.key` (`look.twice`) or switching `looks.sun.preset` without resetting `looks.sun "{}"` (old `values.colour` stays).
