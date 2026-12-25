# Dust, Snow and Sparks

Fill the air with up to millions of lit points that fall into shadow, fade in fog and show in water.

## Example

```sh gpu
rendom scene new --name dust_demo --by anna
rendom scene add keep class=tower size=[8,8,16] on=ground --by anna
rendom table make air --builtin dust size=[40,40,24] on=ground with.count=60000 with.grain=0.1 --by anna
rendom scene motion add air drift wind=[0.6,0,-1.2] --by anna
rendom scene set looks.air.preset falling_snow s1.shutter 0.5 --by anna
rendom frame --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `looks.air.preset`: `floating_dust` (what `table make` takes), `falling_snow`, `sparks`, `embers`, `water_spray`.
- `looks.air.values.bright` & `glow`: `bright` is lamp light thrown back (`0` none, `2` strong), `glow` light of their own; equal steps look equal.
- `looks.air.values.forward`: `0` alike from all sides, `0.7` grains shine up with a window or the moon behind them.
- `with.count`, `with.grain`, `with.clumped`: how many, how wide the largest are in metres, and `0` spread evenly to `1` in drifts and thin streams.
- `scene motion add air drift wind=[x,y,z]`: wind in m/s through the object's box without end; add `noise` after it for eddies.

Other values: `size`, `soft`, `streak` (length of the stroke of a moving grain; the shot needs a `shutter` above 0), `mirror`. All: `rendom guide list materials dust`, `rendom guide list tables dust`, `rendom guide list operators drift`. What is there already: `rendom scene show`.

## Picture

Run `rendom guide dust --picture` to write `dust.png` from the example above (snow around a tower, bright in the sun and dark in its shadow).

## Usual mistake

- Few large grains look like snow or noise, not like air: for dust take `with.grain` smaller (default `0.04` m) and `with.count` larger (default `200000`), and give the camera an `aperture`, so that near grains blur.
