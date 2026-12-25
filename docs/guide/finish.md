# Finish: Tone Curve, Bloom, and Grain

Shape exposure, contrast, glow bloom, film grain, and calm sampling for the whole picture with `picture.finish`.

## Example

```sh
rendom scene new --name finish_demo --by anna
rendom scene add keep class=tower size=[10,10,20] on=ground look=earth --by anna
rendom scene add lantern class=window size=[2.6,2.6,3.2] on=keep --by anna
rendom scene set looks.finish.preset film_finish looks.finish.values.exposure 0.2 looks.finish.values.contrast 1.35 looks.finish.values.bloom 0.18 looks.finish.values.grain 0.02 looks.win.preset candle_window looks.win.values.glow 4 looks.win.values.warmth 2800 lantern.look win --by anna
```

```json expect
{"ok": true, "command": "scene set", "data": {"rev": 4, "check": {"failed": 0}}}
```

## Five values

- `exposure` (default `0` stops): brightness — `-1` half as bright, `0` neutral, `+1` twice as bright; bright scene light above `1.0` rolls smoothly towards `white` (`0.94`).
- `contrast` (default `1.22`): `0.9` soft shadows, `1.22` balanced default, `1.45` deeper darks and brighter highlights, `2.0` stark graphic contrast.
- `bloom` (default `0.045`): soft glow around lights and bright edges above `1.0` — `0` hard edge, `0.045` subtle default, `0.15`–`0.25` visible halo.
- `grain` (default `0.014`): added film grain texture — `0` clean digital, `0.005` very fine, `0.014` default film, `0.05` heavy stock.
- `focus` / `still` / `bake` (defaults `0`, set `1` to enable): `focus: 1` sends samples to noisy reflections; `still: 1` keeps sampling noise steady on resting things; `bake: 1` calms dull bounce light.

What is there already: `rendom scene show`. All values and presets (`bounces`, `dots`, `saturation`, `middle_in`, `middle_out`, `bloom_*`): `rendom guide list materials finish` and `rendom guide list presets`.

## Picture

Run `rendom guide finish --picture` to write `finish.png` from the example above (a bright lantern on the tower with visible bloom halo, crisp contrast, and fine film grain).

## Usual mistake

- Assuming `contrast` defaults to `1.0` and setting `1.15` for "more contrast": the default is `1.22`, so `1.15` lowers contrast.
- Adding a second `picture.finish` (`look.twice`), or raising `exposure` to fix noisy dark shadows: check `rendom scene show`, and raise light `strength` or set `focus: 1` instead.
