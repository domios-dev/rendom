# Start

Create a film folder, draw one checked still, and render a clip without editing JSON by hand.

## Example

```sh gpu
rendom scene new --name demo --by anna
rendom clock set end 2 --by anna
rendom scene add keep class=tower size=[10,10,22] on=ground look=earth --by anna
rendom frame --scene scene.json --at 0f --out out/still.png
```

```json expect
{"ok": true, "command": "frame", "data": {"file": "out/still.png", "frame": 0, "tick": 0, "size": [540, 960], "samples": 32, "check": {"verdict": "pass"}}, "next": []}
```

## Five values

- `--by NAME`: author name saved on every revision; keep one name so you can undo your own edits.
- `--at TIME`: moment to draw — frame (`0f`), bare seconds (`1.5`, no `s`), or strike (`beat+0.2`).
- `--quality NAME`: `draft` (default: 540x960 fast check), `look` (1080x1920 clean still), `final` (1080x1920 film).
- `--out FILE`: PNG path written only after checks pass; pick a new name to compare before and after.
- `clock set end N`: film length in seconds (`2` = 48 frames at 24 fps); creates `clock.json` beside `scene.json`.

All values: `rendom help frame`, `rendom guide changing`, `rendom guide rendering`.

## Picture

Run `rendom guide start --picture` to write `start.png` from the example above (a 22 m tower on the ground under the default key light).

## Usual mistake

- Passing `--at 1.5s` (`clock.bad_time`): seconds take no `s` suffix (`--at 1.5` or `--at 36f`).
- Editing `scene.json` by hand: commands check every change before writing; recover a broken file with `rendom scene undo`.
