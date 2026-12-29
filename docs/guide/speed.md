# Speed: one word for how light is calculated

Make a film quicker without touching a number: one word in the scene, and a command that says what gains most.

## Example

```sh gpu
rendom scene new --name speed_demo --by anna
rendom table make keep --builtin round_wall class=tower size=[10,10,20] on=ground --scene scene.json --by anna
rendom scene set looks.sky.preset night_sky speed auto --by anna
rendom frame --scene scene.json --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `speed auto` & `exact`: in `final`, `auto` steers samples and smooths dull light; `exact` turns those off for a clean reference.
- **4K `fast` 16.6 ms budget**: floor is `3.9`–`5.8 ms` (shadows, bounce); `gouache` adds `+2.15 ms`, valley fog + clouds ~`2.0 ms`, ribbons ~`0.1 ms`.
- **Copies & levels**: group repeated props into `copies` tables (packed into 48 m GPU cells) and bake tree LODs and wind via `rendom model foliage`.
- **Shadow stand-ins**: cut-out foliage shadows stay leafy within `30 m` and switch to opaque geometry beyond `30 m`; bake solid distance functions (`22×` faster).
- `rendom scene faster --for 4k --budget 16ms --quality fast`: finds, applies, proves by picture difference, and undoes scene speed-ups; `rendom speed` inspects `final` shares.

A gain counts only on a quiet card, alternating old and new, with picture difference checked. Keep solid things as baked 3D meshes, bound small ground cover near the camera, and let `rendom guide foliage` handle far trees with micro-voxels. Under `film.picture`, `focus` and `soften` stay off and `auto` only calms water. All finish knobs: `rendom guide list materials finish`.

## Picture

Run `rendom guide speed --picture` to write `speed.png` from the example above (a round tower under a blue night).

## Usual mistake

- Duplicating identical rocks as separate objects or leaving high-triangle cut-out trees un-simplified far away: use `copies` tables and `rendom model foliage`.
