# Rigging and Weights

Bind any raw or foreign-skeleton model with smooth geodesic weights, fix joints and weights, and judge bends on one sheet.

## Example

```text quad.body.json
{
  "name": "quad",
  "symmetry": "x",
  "cell_m": 0.015,
  "ground_z": 0.0,
  "joints": [
    { "name": "pelvis", "at": [0, 0.10, 0.20], "radius": 0.045 },
    { "name": "chest", "parent": "pelvis", "at": [0, -0.10, 0.20], "radius": 0.050 },
    { "name": "head", "parent": "chest", "at": [0, -0.20, 0.28], "radius": 0.042 },
    { "name": "paw_f", "parent": "chest", "at": [0.04, -0.10, 0.02], "radius": 0.018, "mirror": true },
    { "name": "paw_b", "parent": "pelvis", "at": [0.04, 0.10, 0.02], "radius": 0.020, "mirror": true }
  ]
}
```

```sh
rendom model body quad.body.json --clay-only --out raw.glb
rendom model rig raw.glb --as quadruped --out rigged.glb --bend rig-bend.png
rendom model joints move rigged.glb head --by 0,0,0.01 --out moved.glb
rendom model weights smooth moved.glb --passes 4 --out clean.glb
rendom model bend clean.glb --out bend.png
```

```json expect
{"ok": true, "command": "model bend", "data": {"file": "bend.png"}}
```

## Five values

- `model rig`: one command fits a template or sibling draft skeleton, binds geodesic weights, names joints, checks faults, and draws a bend sheet.
- `model joints`: `show`, `move`, `rename --canonical`, `mirror`, and `delete` keep the rest-pose skin untorn and name unnamed chains for retargeting.
- `model weights`: `show`, `smooth`, `limit`, `assign`, `cloth`, `skin`, `mirror`, and `transfer` fix coat bleed, cut welds, switch linear/dual skinning, and transfer weights.
- `model bend`: renders rest, skeleton, weight zones, three bent poses, and a zoomed worst-tear close-up on one sheet.
- `model check`: flags unweighted corners, wrong sums, outside joints, nameless chains, left-right or arm-to-cloth bleed, and faces stretching over 3x.

## Picture

Run `rendom guide rig --picture` to write `rig.png` (six-panel rest, weight-zone, bend, and worst-tear sheet from the example above).

## Usual mistake

- Moving a joint without updating inverse bind matrices or smoothing across air gaps: use `model joints move` and edge-only `model weights smooth`.
