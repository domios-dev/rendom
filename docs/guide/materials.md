# Materials

Give objects stone, rock, water, metal, plain paint, or glowing window surfaces under `"looks"` with no UVs.

## Example

```sh
rendom scene new --name stone_demo --by anna
rendom scene set looks.slate '{"preset":"wet_slate","values":{"soaked":0.7,"snow":0.5}}' looks.win '{"preset":"candle_window","values":{"warmth":3000,"glow":2.6,"cast":2.5}}' --by anna
rendom scene add keep class=tower size=[10,10,22] on=ground look=slate --by anna
rendom scene add lantern class=window size=[2.4,2.4,3.2] on=keep look=win --by anna
```

```json expect
{"ok": true, "command": "scene add", "data": {"rev": 4, "check": {"failed": 0}}}
```

## Five values

- `preset`: tested starting point (`wet_slate`, `dry_slate`, `wet_rock`, `still_water`, `candle_window`, `forged_iron`); override any knob in `values`.
- `soaked` (`slate`, `rock`): wetness on walls and tops together — `0` dry chalky stone, `0.3` damp sheen, `0.6` rain-slick dark stone, `1` streaming gloss.
- `snow` (`slate`, `honey`, `rock`, `plain`, `metal`): lying snow on upward faces — `0` bare, `0.5` flat tops white, `1` steep roofs covered too.
- `warmth` (`pane`, Kelvin): `1900` fiery orange-red, `2500`–`3200` warm candle gold, `5200` neutral white, `8500` cold blue (`cast` throws light onto nearby stone).
- `roughness` (`plain`, `water`, `metal`): `0.03` crisp mirror reflections, `0.3` satin sheen, `0.9` dry matte chalk.

All values (all 8 surface kinds, 26 presets): `rendom guide list materials` and `rendom guide list presets` (also `rendom guide lights`, `rendom guide sky`, `rendom guide fog`, `rendom guide finish`).

## Picture

Run `rendom guide materials --picture` to write `materials.png` from the example above (rain-soaked snow-topped slate lit by a warm candle-gold window lantern).

## Usual mistake

- Raising `wet` instead of `soaked` on a vertical wall: `wet` only wets upward tops (defaults to `0.9` already); use `soaked` for walls and tops together.
- Spelling `color` instead of `colour` (`look.unknown_value`), or setting `glow > 8` which washes faces flat white.
