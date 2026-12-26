# Speed: one word for how light is calculated

Make a film quicker without touching a number: one word in the scene, and a command that says what gains most.

## Example

```sh gpu
rendom scene new --name speed_demo --by anna
rendom table make keep --builtin round_wall class=tower size=[10,10,20] on=ground --scene scene.json --by anna
rendom scene set looks.sky.preset night_sky speed auto --by anna
rendom frame --scene scene.json --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `speed auto`: samples go where noise is, light on dull faces is smoothed, dots and grain in water are evened. Quicker, nearer to the truth.
- `speed exact`: none of the methods that change the picture. Take it to compare, or as a reference with many more samples.
- `looks.<finish>.values.focus` / `soften` / `calm_water`: what the scene names itself wins over `auto`. Over `exact` it does not, and `rendom scene check` says so (`speed.overruled`).
- `looks.<finish>.values.still` / `bake`: not part of `auto`; they make noise stand still and calm mirrors. Look before you keep them.
- `rendom speed` (default `--quality final`): five lines on shares, costly distance functions (`rendom bake form`), and best change; `--budget 0.5s` finds samples or refuses.

A gain is only promised on a quiet card, and with it whether one sees the change and where. `speed null` takes the word away. In a film with a style (`film.picture`) `focus` and `soften` do nothing: a style needs all pixels drawn alike. There `auto` only calms water. What is set now: `rendom scene show`. All values: `rendom guide list materials finish`.

## Picture

Run `rendom guide speed --picture` to write `speed.png` from the example above (a round tower under a blue night).

## Usual mistake

- Comparing two speeds by eye at `draft`: draw one frame at `--quality final` with each word, then `rendom compare`.
