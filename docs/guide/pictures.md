# Pictures: Gouache, Wash, and Print Looks

Lay a painted or printed look lightly over a scene with `film.picture` — light steps, air, and paper tooth without changing models or lights.

## Example

```sh gpu
rendom scene new --name gouache_demo --by anna
rendom table make keep --builtin wall class=tower size=[9,9,18] on=ground with.thick=1 --scene scene.json --by anna
rendom scene set film.picture gouache film.picture_values.line 1.2 film.picture_values.grain 0.5 --by anna
rendom frame --scene scene.json --at 0f --quality fast_half
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `film.picture` (default none): `gouache` (warm evening), `gouache_morning` (cold), `gouache_overcast` (green), `wash`, `pencil`, `plates`, `black_plate`, or custom `.slang`.
- `film.picture_values.line` & `grain` (`gouache` defaults `1.15`, `0.5`): start `line` at `0.6`–`0.85` (`0` off) and `grain` at `0.38`–`0.48`.
- Gouache palette (`film.picture_values`): set sRGB triples `sky_low`, `sky_mid`, `sky_high`, `light_tint`, `shadow_tint`, `dark_shd`, `dark_mid`, `dark_lit`, `air_shd`, `air_lit`, `water_near`, `water_far`, `glare`.
- `wash` & `plates`: `bare` / `dark` (`wash` defaults `0.6`, `0.95`), `light` / `slide_x` (`plates` defaults `0.55`, `0`), `line` (`wash` default `3.2`, `plates` `2.6`).
- `film.picture_spared` & tracks: list up to four objects spared from outlines; animate any number with tracks (`picture.line`, `picture.bare`) without recompiling.

To make a gouache palette from a reference picture, run `rendom compose from ref.png` for light and sky, then pick the thirteen sRGB palette colours from the picture (three sky bands, light and shadow tints, three dark tones, two far-air tones, water near and far, glare) and set them in `film.picture_values` on `gouache`. Swapping colours compiles no shaders, and `gouache` also paints `air.volume` fog, `air.cloud`, and sand ribbons as drifting strokes locked to world wind. Aim camera `target` at the midground so near, mid, and far air planes separate cleanly. All styles: `rendom guide list pictures`, `rendom guide list pictures gouache`.

## Picture

Run `rendom guide pictures --picture` to write `pictures.png` from the example above (a stone tower in the warm evening gouache look).

## Usual mistake

- Passing linear light or 0..255 numbers to gouache palette colours: every `film.picture_values` colour is sRGB `0..1`; list snow in `film.picture_spared`.
