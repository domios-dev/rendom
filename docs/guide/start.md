# Start

Create `scene.json` in the current folder, add a stone tower, and draw one checked still without editing JSON by hand.

## Example

```sh gpu
rendom scene new --name demo --by anna
rendom scene set looks.stone.kind material.slate --by anna
rendom scene add keep class=tower size=[10,10,22] on=ground look=stone --by anna
rendom frame --scene scene.json --at 0f --out out/still.png
```

```json expect
{"ok": true, "command": "frame", "data": {"file": "out/still.png", "frame": 0, "tick": 0, "size": [540, 960], "samples": 32, "check": {"verdict": "pass"}}, "next": []}
```

## Five values

- `--by NAME`: author name saved on every revision; keep one name so `rendom scene undo` reverts your edits.
- `size` & `on`: `[right, away from the camera, up]` metres; `on=ground` rests on the floor; `keep.look stone` changes a look.
- `--at TIME`: frame (`0f`, zero-based) or bare seconds (`1.5`, no `s`); named moments live in `rendom guide time`.
- `--quality NAME` (default `draft`): `clay` (forms and flat colours, at once, while you build), `draft` (540x960 fast still), `look` (1080x1920 clean still), `final` (1080x1920 film).
- `--out FILE` (default `out/f_NNNNN.png`): PNG written only after checks pass; pick a new name to compare edits.

Solid things are 3D models (`rendom guide meshes`); keep `film.distance` only where it measures faster or for things that flow, else bake it (`rendom bake form`).

What is there already: `rendom scene show`. All values: `rendom help frame`, `rendom guide changing`, `rendom guide materials`, `rendom guide rendering`.

## Picture

Run `rendom guide start --picture` to write `start.png` from the example above (a 22 m slate tower on the ground).

## Usual mistake

- Passing `--at 1.5s` (`clock.bad_time`) or naming an undefined look (`look.not_described`): use bare seconds (`1.5`) and set `looks.<name>.kind` first.
