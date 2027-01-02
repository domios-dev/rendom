# Materials

Give objects stone, rock, water, metal, plain paint, or glowing window surfaces under `"looks"` with no UVs.

## Example

```sh gpu
rendom scene new --name stone_demo --by anna
rendom scene set looks.slate.preset wet_slate looks.slate.values.soaked 0.7 looks.slate.values.snow 0.6 --by anna
rendom scene add keep class=tower size=[10,10,9] on=ground look=slate --by anna
rendom frame --scene scene.json --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `looks.<name>.preset` & `<object>.look`: material looks act on objects naming them (`keep.look slate`, all users change together); lights and sky act scene-wide.
- `looks.<name>.values.soaked` (`slate`, `rock`, default `0`): wetness on walls and tops — `0` dry stone, `0.5` damp sheen, `1` rain-slick gloss.
- `looks.<name>.values.snow` (`slate`, `honey`, `rock`, `plain`, `metal`, default `0`): snow on upward faces — `0` bare, `0.5` flat tops white, `1` steep roofs too.
- `looks.<name>.values.warmth` / `glow` / `cast` (`pane`, defaults `2500` K, `1.9`, `1`): `pane` `glow` is one number; `material.plain` `glow` is three RGB numbers `[r,g,b]`.
- `looks.<name>.values.roughness` (`plain` default `0.6`, `water` `0.035`, `metal` `0.3`): `0.03` crisp mirror, `0.3` satin sheen, `0.9` matte chalk.

All surface kinds and presets: `rendom guide list materials` and `rendom guide list presets`. Look values belong to one material kind (`rock` takes `colour_light` and `colour_dark`, not `colour`); `rendom guide list materials rock` names the knobs of one kind.

With `"film": {"rules": 2}`, Fast reflects nearby geometry on polished metal, wet stone, water and clear screens. For a sharp mirror give `material.metal` `"roughness":0.03,"roughness_spread":0,"scale":0,"hammer_depth":0`: its defaults are forged iron. To show something that stands outside the picture, reflect the camera's place across the mirror plane and put the object on a line from there through the mirror. The reflection blends into the room's baked diffuse light or visible sky between roughness `0.25` and `0.45`. Use `--view mirrors` with `--quality fast` to see the reflected contribution on its own.

## Picture

Run `rendom guide materials --picture` to write `materials.png` from the example above (rain-soaked slate tower with snow on its flat top).

## Usual mistake

- Spelling `color` instead of `colour` (`look.unknown_value`), or putting `snow` on a flat roof above eye level where the camera cannot see it.
