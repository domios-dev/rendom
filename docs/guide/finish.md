# Finish: Tone Curve, Bloom, and Grain

Shape exposure, contrast, glow bloom, film grain, and calm sampling for the whole picture with `picture.finish`.

## Example

```sh gpu
rendom scene new --name finish_demo --by anna
rendom clock set end 2 --by anna
rendom scene add keep class=tower size=[10,10,20] on=ground --by anna
rendom scene set looks.fin.preset film_finish looks.fin.values.contrast 1.6 looks.fin.values.grain 0.04 --by anna
rendom frame --scene scene.json --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `looks.finish.values.exposure` (default `0` stops): brightness — `-1` half, `0` neutral, `+1` double; highlights roll smoothly towards `white` (`0.94`).
- `looks.finish.values.contrast` (default `1.22`): `0.9` soft, `1.22` balanced default, `1.5` deep darks and crisp highlights.
- `looks.finish.values.bloom` (default `0.045`): halo around bright lights — `0` none, `0.045` subtle default, `0.2` visible glow.
- `looks.finish.values.grain` (default `0.014`): film grain — `0` clean digital, `0.014` fine film default, `0.05` heavy stock.
- `looks.finish.values.focus` / `still` / `bake` (defaults `0`): set `1` to aim samples at noisy mirrors, freeze resting noise, or calm bounce.

Finish works on the whole scene by itself (at most one `picture.finish`). Existing looks: `rendom scene show`. All values: `rendom guide list materials finish` and `rendom guide list presets`.

## Picture

Run `rendom guide finish --picture` to write `finish.png` from the example above (the tower with deep contrast and visible film grain).

## Usual mistake

- Assuming `contrast` defaults to `1.0` and setting `1.15` for more contrast: default is `1.22`, so `1.15` lowers it (`look.twice` if doubled).
