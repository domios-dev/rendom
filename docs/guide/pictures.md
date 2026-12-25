# Pictures: Painted and Print Styles

Redraw any finished scene as ink-and-wash, pencil, or two-ink print by setting `film.picture` without changing scene, times, or lights.

## Example

```sh gpu
rendom scene new --name wash_demo --by anna
rendom clock set end 2 --by anna
rendom table make keep --builtin wall class=tower size=[9,9,18] on=ground with.thick=1 --scene scene.json --by anna
rendom scene set film.picture wash film.picture_values.bare 0.35 film.picture_values.dark 1.1 --by anna
rendom frame --scene scene.json --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `film.picture` (default none): `"wash"` (ink and wash), `"pencil"`, `"plates"` (two inks on black), `"black_plate"`, or custom `"my.slang"`.
- `film.picture_values.bare` & `dark` (`wash` defaults `0.6`, `0.95`): `bare` leaves more pale paper as light; `dark` deepens ink shadows.
- `film.picture_values.line` (`wash` default `3.2`, `plates` `2.6`, px of 1920): ink outline width (`0` draws none; drops beyond `3x far`).
- `film.picture_values.light` & `slide_x` (`plates` defaults `0.55`, `0`): `light` widens first ink (`ink_two` colours second); `slide_x` shifts second plate on twos.
- `film.picture_spared` & tracks: up to four objects spared from outlines (like snow); animate knobs with tracks (`picture.bare`).

What is there already: `rendom scene show`. All 4 styles and knobs: `rendom guide list pictures`, `rendom guide list pictures wash`, `rendom guide list presets`.

## Picture

Run `rendom guide pictures --picture` to write `pictures.png` from the example above (a stone tower redrawn in ink-and-wash style).

## Usual mistake

- Missing outlines on far towers or black dots on snow: raise `film.picture_values.far` (default `160` m) or list snow in `film.picture_spared`.
