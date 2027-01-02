# Pool water

A pool uses `build.kind: water` under `film.rules: 2`. Its `at.z` sets the still
water level. Its width, length and yaw set the footprint of a grid fixed in
world space. The surface height and normal between corners come from the
triangle at that point.

- `waves` is the maximum vertical offset in metres.
- `length` is the longest wavelength in metres.
- `wind` is the direction in degrees, counterclockwise from world +X.
- `cell` is the grid spacing in metres and defaults to 0.1. The last cell on
  either axis may be shorter. If an axis needs more than 512 cells,
  `water.too_fine` gives the minimum spacing.
- `bed` names a stationary solid or mesh. The query samples its elevation at
  each grid corner. Without a bed hit, the bottom of the pool box supplies the
  elevation at that corner.

## Ask the surface at one place

Save this as `scene.json` in an empty folder.

```json
{
  "schema": "rendom.scene/1",
  "name": "stone_pool",
  "seed": 1,
  "frame": [1920, 1080],
  "film": {"rules": 2},
  "objects": [
    {
      "name": "bed",
      "class": "block",
      "at": [0, 0, -0.5],
      "size": [4, 3, 0.4],
      "look": "stone"
    },
    {
      "name": "pool",
      "class": "block",
      "at": [0, 0, 0],
      "size": [3.8, 2.8, 2],
      "look": "stone",
      "build": {"kind": "water", "waves": 0.05, "length": 1.2, "wind": 35, "bed": "bed"}
    }
  ],
  "looks": {"stone": {"kind": "material.plain", "values": {"colour": [0.55, 0.47, 0.39]}}},
  "shots": [
    {
      "name": "above",
      "from": 0,
      "to": 2,
      "shutter": 0,
      "camera": [{"at": 0, "pos": [2, -4, 3], "target": [0, 0, 0], "vfov": 40}]
    }
  ]
}
```

```sh
rendom probe pool --at 1.5 --place 0.2,0.3
```

The answer gives the height and depth in metres and the upward normal in
world coordinates. A point outside the pool or above a dry part of the bed
returns a null surface.
