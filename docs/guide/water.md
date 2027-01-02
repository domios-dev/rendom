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

Ask the same moment with `rendom probe pool --at 1 --place 0,0`. The answer gives the surface in metres and the upward normal in world space. Outside the pool or where the bed is dry, the surface is null.

## Five values

- `at.z` sets the still water level. The width, length and yaw of the pool box set its footprint.
- `waves` is the maximum vertical offset in metres. `length` is the longest wavelength in metres.
- `wind` is the direction in degrees, counterclockwise from world +X.
- `cell` sets grid spacing in metres, 0.1 by default. Each axis allows up to 512 cells.
- `bed` names a stationary solid or mesh. At a corner without a bed hit, depth is measured to the bottom of the pool box.

## Picture

Run `rendom guide water --picture` to write `water.png` from the example above.

## Usual mistake

- A pool needs `film.rules` set to 2. If the grid is too fine, `water.too_fine` gives the spacing that fits.
