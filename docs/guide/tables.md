# Tables: Walls, Snow, and Scripts

Generate thousands of masonry stones or falling snow flakes with built-in builders or Python scripts via `rendom table make`.

## Example

```sh gpu
rendom scene new --name wall_demo --by anna
rendom clock set end 2 --by anna
rendom table make keep --builtin wall class=tower size=[9,9,18] on=ground with.thick=1 --scene scene.json --by anna
rendom scene set looks.slate.preset wet_slate keep.look slate --by anna
rendom frame --scene scene.json --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `--builtin NAME`: `wall` (straight wall, or 4-sided tower with `thick > 0`), `round_wall` (round tower), `window_frame` (pointed window of single stones), `scatter` (snow, ash, leaves).
- `wall` & `round_wall` knobs: `with.stone` (default `0.9` m), `with.course` (default `0.45` m), `with.thick` (default `0` / `0.5` m), `with.teeth` (default `0` m).
- `scatter` knobs: `with.count` (default `300`), `with.grain` (default `0.05` m), `with.speed` (default `1.4` m/s), `with.wind` (default `0.3` m/s).
- `--land T` / `--fall T`: `--land` flies stones in to stop dead at `T`; `--fall` lets scattered flakes drift from `T`.
- `table show` / `filter` / `set` / `clean` / `convert`: edit rows as one revision, prune old files, or convert to `.rtab`.

Stones that are no boxes: `"shapes": [{"stone": "corbel"}]` in `build`, counted from 1 by a table column `shape`; `rendom guide list stones` shows corbel, voussoir, ring, wedge, slate and their knobs.

Axes: `[right, away from the camera, up]` object-space metres. What is there already: `rendom scene show`. Custom Python `made_by` scripts and all knobs: `rendom help table make`, `rendom guide list tables wall`, `rendom guide list presets`.

## Picture

Run `rendom guide tables --picture` to write `tables.png` from the example above (the castellated masonry tower built by `rendom table make --builtin wall`).

## Usual mistake

- Changing a knob, script, or size without rebuilding (`table.stale`): run the `rendom table make` command printed in `error.next`.
