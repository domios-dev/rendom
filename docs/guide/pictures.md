# Pictures: Painted and Print Styles

Redraw any finished scene as ink-and-wash, pencil, or two-ink print by setting `film.picture` without changing scene, times, or lights.

## Example

```sh
rendom scene new --name wash_demo --by anna
rendom scene add keep class=tower size=[10,10,20] on=ground --by anna
rendom scene set looks.slate.preset wet_slate keep.look slate film.picture wash film.picture_values.bare 0.5 film.picture_values.dark 0.7 film.picture_values.line 2.2 --by anna
```

```json expect
{"ok": true, "command": "scene set", "data": {"rev": 3, "check": {"failed": 0}}}
```

## Five values

- `film.picture` (default none): `"wash"` (ink and wash on paper), `"pencil"` (pencil and hatching), `"plates"` (two flat inks on black), `"black_plate"` (black plate on pale paper), or `"my.slang"` (custom `film_picture`).
- `bare` & `dark` (`wash`, defaults `0.45`, `0.55`): `bare` leaves more pale paper as light; `dark` deepens ink shadows (a warm sky turns wash rose and gold).
- `line` (`wash` default `2.0`, `plates` `2.6`, `px of 1920`): outline width (`0` draws none; matches between draft and final; drops beyond 3× `far` metres).
- `light` & `slide_x` (`plates`, defaults `0.55`, `0`): `light` widens solid first ink (`ink_two` sets second ink colour); `slide_x` offsets the gold plate sideways on twos (`0` in register).
- `picture_spared` & tracks: up to four object names spared from ink outlines (such as falling snow); animate any scalar knob via a track like `picture.bare` or `picture.slide_x`.

What is there already: `rendom scene show`. All 4 styles, knobs, and presets: `rendom guide list pictures`, `rendom guide list pictures wash`, `rendom guide list presets`.

## Picture

Run `rendom guide pictures --picture` to write `pictures.png` from the example above (the slate tower redrawn in ink-and-wash style).

## Usual mistake

- Falling snow turning into black dots: name the snow object in `film.picture_spared`.
- Missing outlines on distant towers: things farther than three times `far` (metres) drop their ink line; raise `far` in `picture_values`.
