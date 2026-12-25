# Start

Create `scene.json` in the current folder, add a stone tower, and draw one checked still without editing JSON by hand.

## Example

```sh gpu
rendom scene new --name demo --by anna
rendom clock set end 2 --by anna
rendom scene set looks.stone.kind material.slate --by anna
rendom scene add keep class=tower size=[10,10,22] on=ground look=stone --by anna
rendom frame --scene scene.json --at 0f --out out/still.png
```

```json expect
{"ok": true, "command": "frame", "data": {"file": "out/still.png", "frame": 0, "tick": 0, "size": [540, 960], "samples": 32, "check": {"verdict": "pass"}}, "next": []}
```

## Five values

- `--by NAME`: author name saved on every revision; keep one name so you can undo your own edits (`rendom scene show` shows what is in the scene already).
- `size`, `on`, `look`: `size=[width,depth,height]` along `[right, away from the camera, up]` in metres; `on=ground` sets it on the default ground; change an existing thing's look with `rendom scene set keep.look stone --by anna`.
- `--at TIME`: moment to draw — frame (`0f`, zero-based) or bare seconds (`1.5`, no `s`); named moments live in `rendom guide time`.
- `--quality NAME`: `draft` (default: 540x960 fast check), `look` (1080x1920 clean still), `final` (1080x1920 film).
- `--out FILE`: PNG path (default `out/f_NNNNN.png`) written only after checks pass; pick a new name to compare before and after.

All values: `rendom help frame`, `rendom guide changing`, `rendom guide materials`, `rendom guide rendering`.

## Picture

Run `rendom guide start --picture` to write `start.png` from the example above (a 22 m slate tower on the ground under the default key light).

## Usual mistake

- Passing `--at 1.5s` (`clock.bad_time`) or naming an undescribed look (`look.not_described`): use bare seconds (`1.5`), and describe looks with `looks.<name>.kind material.slate` (list all kinds: `rendom guide list materials`).
- Editing `scene.json` by hand: commands check every change before writing; recover a broken file with `rendom scene undo`.
