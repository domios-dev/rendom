# Pictures: Gouache, Ink, Wash, and Print Looks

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

- `film.picture`: `gouache`, `gouache_morning`, `gouache_overcast`, `ink`, `ink_indigo`, `ink_sepia`, `wash`, `pencil`, `plates`, `black_plate`, or a `.slang` file.
- `line`, `grain` & `paint`: `gouache` defaults `1.15`, `0.5`, `0`; `ink` defaults `2.0`, `0.55`, `0`; set `paint` to `0.85`–`1.0` on painted models.
- Gouache palette: sRGB triples `sky_low`, `sky_mid`, `sky_high`, `light_tint`, `shadow_tint`, `dark_shd`, `dark_mid`, `dark_lit`, `air_shd`, `air_lit`, `water_near`, `water_far`, `glare`.
- Ink palette: sRGB triples `paper`, `wash`, `ink`, `accent`; note that `ink` leaves soft grey blotches on bumpy stone indoors.
- `film.picture_spared` & tracks: spares up to four objects from outlines only (not palette); animate knobs via tracks (`picture.line`, `picture.paint`, `picture.bare`).

To keep a red scarf or accent vivid under `gouache` or `gouache_overcast`, clear `glow` (`looks.<name>.values.glow null` or `[0,0,0]`; any non-zero `glow` blends toward cream `glare` into peach even at `paint` `1.0`, and `scene set` leaves earlier keys behind), set `film.picture_values.paint` to `0.85`–`1.0` (`0` mutes red to wine; `0.85`–`1.0` keeps lit red scarlet and shaded red deep crimson even under an orange evening sun), and keep dense fog behind the subject so the painted fog veil does not wash it pale. `gouache` defaults to warm evening; for a cool evening use `gouache_morning` or set `sky_low`/`sky_mid`/`sky_high` and `shadow_tint` in `film.picture_values`. To build a palette from a reference picture, run `rendom compose from ref.png` and set the thirteen sRGB stops in `film.picture_values`. Both `gouache` and `ink` paint `air.volume`, `air.cloud`, and sand ribbons locked to wind; aim camera `target` at midground. All styles: `rendom guide list pictures`, `rendom guide list pictures gouache`, `rendom guide list pictures ink`.

## Picture

Run `rendom guide pictures --picture` to write `pictures.png` from the example above (a stone tower in the warm evening gouache look).

## Usual mistake

- Passing linear light or 0..255 numbers to palette colours: every `film.picture_values` colour is sRGB `0..1`; list snow in `film.picture_spared`.
