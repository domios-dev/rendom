# Dust, Snow and Sparks

Fill the air with up to millions of lit points that fall into shadow, fade in fog and show in water in the full renderer.

## Example

```sh gpu
rendom scene new --name dust_demo --by anna
rendom scene add keep class=tower size=[8,8,16] on=ground --by anna
rendom table make air --builtin dust size=[40,40,24] on=ground with.count=60000 with.grain=0.1 --by anna
rendom scene set looks.air.preset falling_snow --by anna
rendom frame --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `looks.air.preset`: `floating_dust` (what `table make` takes), `falling_snow`, `sparks`, `embers`, `water_spray`.
- `looks.air.values.bright` & `glow`: `bright` is lamp light thrown back (`0` none, `2` strong), `glow` light of their own (above `3` large grains burn white).
- `looks.air.values.forward`: `0` alike from all sides, `0.7` grains shine up with a window or the moon behind them.
- `with.count`, `with.grain`, `with.clumped`: how many, how wide the largest are in metres, and `0` spread evenly to `1` in drifts and thin streams.
- `drift` and `puff` take the scene air. Set `wind=[x,y,z]` in m/s for air of their own. `carry=0.3` suits heavier grains and `carry=1` follows air closely.

Use `near` to fade grains by camera distance, and `screen_radius` to fade them by projected pixel radius before lens blur. The shot's shutter and `streak` set the length of their strokes. All values: `rendom guide list materials dust`, `rendom guide list tables dust`, `rendom guide list operators drift`.

A plain `dust` table fills its box and drifts when the scene has wind. Use finite-life `puff` grains to follow a vortex or gust front. The card advances them from birth at 60 steps per second and stores 8 bytes per grain at 15 samples per second. A puff history can use up to 128 MiB. Shorten shots, thin the puff table, or use `drift` for motes that fill a box.

Keep large tables in separate binary `.rtab` files and reference them from scene JSON. The wheel shot opened in 0.09 s with binary tables, compared with 1.28 s inline.

`render fast`, `play` and `serve` draw the same points with lamp and sky light, shadows, fog and bloom. Fast tests their discs against the rasterized surfaces and their edge coverage. A shot with an open shutter can still show grain streaks. The camera, solids and lights are sampled at shutter open. Use the full renderer for grain reflections in level water. Grains are absent from bent mirrors and glass in the full renderer too.

## Picture

Run `rendom guide dust --picture` to write `dust.png` from the example above (snow around a tower, bright in the sun and dark in its shadow).

## Usual mistake

- Few large grains look like snow, not like air: take a smaller `with.grain`, a larger `with.count`, and an `aperture` that blurs near ones.
