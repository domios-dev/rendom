# Materials

Give objects stone, rock, water, metal, plain paint, or glowing window surfaces under `"looks"` with no UVs.

## Example

```sh
rendom scene new --name stone_demo --by anna
rendom scene add keep class=tower size=[10,10,14] on=ground --by anna
rendom scene add lantern class=window size=[2.4,2.4,3.2] on=keep --by anna
rendom scene set looks.slate.preset wet_slate looks.slate.values.soaked 0.7 looks.slate.values.snow 0.6 looks.win.preset candle_window looks.win.values.warmth 2600 looks.win.values.glow 2.8 looks.win.values.cast 14 keep.look slate lantern.look win s1.camera.0.pos [0,-38,26] s1.camera.0.target [0,0,9] --by anna
```

```json expect
{"ok": true, "command": "scene set", "data": {"rev": 4, "check": {"failed": 0}}}
```

## Five values

- `preset` & `<object>.look`: start from a preset (`wet_slate`, `dry_slate`, `wet_rock`, `still_water`, `candle_window`, `forged_iron`) and assign it to an existing object with `keep.look slate` (what is there already: `rendom scene show`).
- `soaked` (`slate`, `rock`, default `0`): wetness on walls and tops together — `0` dry chalky stone, `0.3` damp sheen, `0.6` rain-slick dark stone, `1` streaming gloss.
- `snow` (`slate`, `honey`, `rock`, `plain`, `metal`, default `0`): snow on upward faces — `0` bare, `0.5` flat tops white (visible when the camera looks down onto the top), `1` steep roofs covered too.
- `warmth`, `glow`, `cast` (`pane`): `warmth` (default `2500` K: `1900` fiery orange, `2500`–`3200` candle gold, `5200` white); `glow` (default `1.9`, `> 8` washes white); `cast` (default `1`: `5` soft spill, `12`–`18` clear warm light on dark wet stone under a key light).
- `roughness` (`plain` default `0.6`, `water` `0.035`, `metal` `0.3`): `0.03` crisp mirror, `0.3` satin sheen, `0.9` dry matte chalk.

All values (8 surface kinds, 26 presets): `rendom guide list materials` and `rendom guide list presets` (also `rendom guide lights`, `rendom guide sky`, `rendom guide fog`, `rendom guide finish`).

## Picture

Run `rendom guide materials --picture` to write `materials.png` from the example above (rain-soaked slate with snow on its top face and warm candle light cast onto the stone).

## Usual mistake

- Turning `wet` (a fine-tuning knob for upward tops only, default `0.9`) instead of `soaked`: use `soaked` for wet vertical walls and tops together.
- Spelling `color` instead of `colour` (`look.unknown_value`), or leaving `cast` at `1`–`2` under a bright key light where the warm spill is too faint to see.
