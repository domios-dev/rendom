# Tables: Walls, Snow, and Scripts

Generate thousands of masonry stones or falling snow flakes with built-in builders or Python scripts via `rendom table make`.

## Example

```sh gpu
rendom scene new --name wall_demo --by ben
rendom table make keep --builtin round_wall class=tower size=[9,9,18] on=ground with.teeth=1 --scene scene.json --by ben
rendom scene set looks.slate.preset wet_slate keep.look slate --by ben
rendom frame --scene scene.json --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `--builtin NAME`: `wall` (straight wall, or 4-sided tower with `thick > 0`), `round_wall` (round tower), `window_frame` (pointed stone window), `scatter` (snow, ash).
- `wall` & `round_wall`: `with.stone` (default `0.9` m), `with.course` (default `0.45` m), `with.thick` (`wall` default `0` m, `round_wall` `0.5` m), `with.teeth` (default `0` m).
- `--land T`, `with.over`, `--fall T`: `--land` flies stones in over `with.over` (default `2` s) to stop dead at `T`; `--fall` drifts flakes from `T`.
- `scatter`: `with.count` (default `300`), `with.grain` (default `0.05` m), `with.speed` (default `1.4` m/s), `with.wind` (default `0.3` m/s).
- `table show` / `filter` / `set` / `clean` / `convert`: edit rows as one revision, prune old files, or convert to `.rtab`.

Stones that hang out of the picture before they fly: in a table of your own script or rows, give them a column `birth` (whole ticks, 48000 per second) shortly before the flight. Then a change of their material draws only the frames in which they are there. It changes the picture a little: waiting stones shade and colour the ground even from outside it (36 m above a wall 2 % of the pixels, by up to 10 of 255).

Grass, trees, a row of towers: put the thing once into `models` and let `"build": {"kind": "copies", "of": ["tuft_a", "tuft_b"], "table": ..}` set it many times. One row per copy: `id`, `rest_place`, `variant` (from 0), `rest_turn`, `scale`, `lean`, `colour`. Give each its own turn, size, lean and tone, and mix three variants, or the eye finds the row.

Axes: `[right, away from the camera, up]` object-space metres. What is there already: `rendom scene show`. Things that lie on another thing, and breaking: `rendom guide breaking`. Stone shapes, Python `made_by` scripts, and all knobs: `rendom guide list stones`, `rendom guide list tables wall`, `rendom help table make`.

A hanging line makes its own copy rows. Put this in the object's `build`:

```json
{"kind":"copies","of":["round_rope_piece","lantern"],"table":{},
 "hang":{"from":[-3,0,3],"to":[3,0,3],"links":24,"length":6.6,"thickness":0.028,"weight":0.19,
         "bodies":[{"node":12,"model":"lantern","light":{"look":"flame","at":[0,0,-0.25]}}]},
 "cloth_setup":{"touch":["nearby_box"],"preroll":2}}
```

Use one centred mesh link along local +Z. For `"kind":"chain"`, model its link at the chosen pitch. Adjacent links turn a quarter turn. Body models have zero at the mount. Set body `mass` in kg and `drag_area` in m². Omit `to` for a free end and `bodies` for a bare line. An anchor can also be `{"object":"moving_post","at":[0,0,0.5]}`, with the offset in local metres. Use 1–24 links, length and thickness in metres, and weight in kg/m. Lines use the scene wind and cloth cache, and contact the floor and rigid `touch` objects. For a free mesh sheet use `build.cloth_setup` with `"kind":"sheet"` and `"free":{"pins":[{"edge":[[-1,0,1],[1,0,1]],"line":{"object":"wash_line","span":[0.2,0.5]}}]}`. Edge coordinates are in mesh axes. A pin can have a named `release`.

## Picture

Run `rendom guide tables --picture` to write `tables.png` from the example above (the castellated round stone tower built by `rendom table make --builtin round_wall`).

## Usual mistake

- Changing a knob, script, or size without rebuilding (`table.stale`): run the `rendom table make` command printed in `error.next`.
