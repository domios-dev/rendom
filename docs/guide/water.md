# Pool Water

Give a pool a moving surface, then ask for its height, normal and depth anywhere in its footprint.

## Example

```sh gpu
rendom scene new --name water_demo --by a
rendom scene add pool class=block size=[2,2,1] on=ground build='{"kind":"water","waves":0.1,"length":1,"wind":0}' --by a
rendom scene set looks.teal '{"kind":"material.plain","values":{"colour":[0.03,0.24,0.26]}}' pool.look teal --by a
rendom scene set frame '[960,540]' s1.camera.0.pos '[3,-4,3]' s1.camera.0.target '[0,0,0.3]' --by a
rendom frame --at 1 --quality fast --out out/water.png
```

```json expect
{"ok": true, "command": "frame", "data": {"check": {"verdict": "pass"}}}
```

Ask the same moment with `rendom probe pool --at 1 --place 0,0`. The answer gives the height, upward normal, depth and vertical velocity of the triangle there. A dry triangle has zero depth. Outside the footprint the surface is null.

## Five values

- `at.z` sets the still water level. The width, length and yaw of the pool box set its footprint.
- `waves` is the maximum vertical offset in metres. `length` is the longest wavelength in metres.
- `wind` is the direction in degrees, counterclockwise from world +X.
- `cell` is grid spacing in metres. It defaults to 0.1, allows 512 cells per axis and must be at most one eighth of `length`.
- `bed` names a stationary solid or mesh. The query looks down from the crest and uses the box bottom if it finds no bed.

Pool footprints must be disjoint, including across different storeys.

## Picture

Run `rendom guide water --picture` to write `water.png` from the example above.

## Usual mistake

- A pool needs `film.rules` set to 2. If the grid is too fine, `water.too_fine` gives the spacing that fits.
