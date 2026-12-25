# Finish: Tone Curve, Bloom, and Grain

Shape exposure, contrast, glow bloom, film grain, and calm sampling for the whole picture with `picture.finish`.

## Example

```sh
rendom scene new --name finish_demo --by anna
rendom scene set looks.finish '{"preset":"film_finish","values":{"exposure":0.3,"contrast":1.35,"bloom":0.12,"grain":0.025}}' looks.win '{"preset":"candle_window","values":{"glow":4.0,"warmth":2800,"cast":2.0}}' --by anna
rendom scene add keep class=tower size=[10,10,20] on=ground look=earth --by anna
rendom scene add lantern class=window size=[2.6,2.6,3.2] on=keep look=win --by anna
```

```json expect
{"ok": true, "command": "scene add", "data": {"rev": 4, "check": {"failed": 0}}}
```

## Five values

- `exposure` (stops): overall brightness — `-1` half as bright, `0` natural (`0.18` linear -> `0.17` mid-grey), `+1` twice as bright; values above `1.0` roll smoothly towards `white` (`0.94`).
- `contrast`: `0.8` soft misty shadows, `1.22` crisp poster blacks, `2.0` stark graphic darks.
- `bloom`: halo spreading around bright lights above `1.0` — `0` hard edge, `0.05` subtle film glow, `0.25` dreamy haze.
- `grain`: film texture — `0` clean digital, `0.015` fine film grain, `0.06` gritty stock.
- `focus` / `still` / `bake` (`0` or `1`): `focus: 1` sends samples to noisy reflections; `still: 1` freezes grain on resting things; `bake: 1` calms dull bounce light.

All values (`bounces`, `dots`, `saturation`, `middle_in`, `middle_out`, `white`, `bloom_*`): `rendom guide list materials finish`.

## Picture

Run `rendom guide finish --picture` to write `finish.png` from the example above (a bright lantern on the tower with soft bloom, rich contrast, and fine grain).

## Usual mistake

- Adding two `picture.finish` entries (`look.twice`): at most one per scene; omitting it still runs balanced defaults automatically.
- Lifting `exposure` to fix dark noisy shadows: that boosts grain too; raise light `strength` or set `focus: 1`.
