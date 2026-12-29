# Lights

Light a scene with key light, rim outlines, spotlights, small lamps, and baked 3D `light_zones` for rooms lit by their own lamps.

## Example

```json scene
{"schema":"rendom.scene/1","name":"room_light","frame":[1920,1080],"seed":11,"looks":{"cream":{"kind":"material.plain","values":{"colour":[0.74,0.7,0.64],"roughness":[0.9]}},"wood":{"kind":"material.plain","values":{"colour":[0.14,0.1,0.08],"roughness":[0.88]}},"red":{"kind":"material.plain","values":{"colour":[0.56,0.09,0.05],"roughness":[0.9]}},"teal":{"kind":"material.plain","values":{"colour":[0.1,0.24,0.36],"roughness":[0.9]}},"lamp":{"kind":"light.small","light_mode":"mixed","values":{"place":[-2,0.2,2.3],"colour":[1,0.78,0.45],"strength":[20],"size":[0.18]}},"bulb":{"kind":"material.plain","values":{"colour":[1,0.88,0.6],"glow":[8,6,3.2]}},"fin":{"kind":"picture.finish","values":{"bounces":[2],"bloom":[0],"grain":[0]}}},"objects":[{"name":"ground","class":"stage","at":[0,0,-0.1],"size":[6.4,5.4,0.2],"look":"wood","build":{"kind":"plane"}},{"name":"ceil","class":"stage","at":[0,0,3.1],"size":[6.4,5.4,0.2],"hangs":"ceiling","look":"cream"},{"name":"back","class":"wall","at":[0,2.6,1.5],"size":[6.4,0.2,3],"hangs":"wall","look":"cream"},{"name":"front","class":"wall","at":[0,-2.6,1.5],"size":[6.4,0.2,3],"hangs":"wall","look":"cream"},{"name":"left","class":"wall","at":[-3.1,0,1.5],"size":[0.2,5,3],"hangs":"wall","look":"red"},{"name":"right","class":"wall","at":[3.1,0,1.5],"size":[0.2,5,3],"hangs":"wall","look":"teal"},{"name":"baffle","class":"wall","at":[-0.5,0.8,1.5],"size":[0.16,2.2,3],"hangs":"wall","look":"cream"},{"name":"bench","class":"furniture","at":[1.25,1.2,0.22],"size":[1.3,0.48,0.44],"look":"wood"},{"name":"sconce","class":"free","size_reason":"lamp","at":[-2,0.2,2.3],"size":[0.22,0.22,0.22],"hangs":"lamp","casts":false,"look":"bulb"}],"light_zones":[{"name":"room","min":[-2.95,-2.45,0.08],"max":[2.95,2.45,2.95],"spacing":0.45,"fade":0.5,"bounces":2,"rays":192}],"shots":[{"name":"s1","from":0,"to":2,"shutter":0,"camera":[{"at":0,"pos":[0.2,-2.2,1.35],"target":[0.3,2.4,1.25],"vfov":58}]}]}
```

```json time
{"rate":[24,1],"end":96000,"strikes":{}}
```

```sh gpu
rendom frame --scene scene.json --at 0f --quality fast_half --out out/before.png
rendom bake light --scene scene.json
rendom frame --scene scene.json --at 0f --quality fast_half --out out/after.png
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `looks.<name>.values.direction` (`key` default `[-0.8,0.42,0.36]`, `rim` `[0.62,0.74,0.3]`): `[right, away from the camera, up]` pointing **towards** the light.
- `looks.<name>.values.strength` (`key` default `1`, `rim` `0.6`, `small` `1`): `0` off, `2` clear key; `light.small` fades by distance squared (`40` at 3 m).
- `looks.<name>.values.size` & `draw` (`key` default `2.5` deg, `rim` `6` deg; `draw` default `0`): `0.5` sharp shadow, `20` overcast; `draw` `3`–`5` rims edges.
- `looks.<name>.values.place` & `angle` (`small`, `spot`, `angle` default `24` deg): `place` in metres; `18` tight beam, `50` wide wash (`beam` default `1`).
- `light_zones` & `light_mode`: `min`/`max` (or `inside`), `spacing` `0.4`–`0.6` m indoors (`fade` `0.5`–`1` m, `bounces` `2`, `rays` `128`–`256`); `light_mode` `mixed` (standing) or `live` (moving).

For a room lit by its own lamps in `fast`, add `light_zones` and run `rendom bake light [ZONE]` (`--propose` estimates probes/VRAM, `--dry-run` checks freshness, `--force` rebakes) to write `.rendom/light/<zone>.rlight` (`+0.28 ms` at 1080p, `0 ms` when absent). `render fast` refuses stale or missing zones unless `--live-light` is passed, while interactive `frame`/`play` fall back to live bounce; keep `min`/`max` inside the walls and rebake after moving static walls or standing lamps.

A narrow `light.spot` (`angle` `15`, `beam` `20`–`65`) through froxel fog draws as one smooth cone even while turning (`+2.3 ms` at 1080p, `0 ms` without a beam). A lamp inside a mesh with `casts: true` is still shut in: place it outside the glass and railing, or set `casts: false` on the glass. A light may target an object (`looks.<name>.lights keep` or `behind keep`, `rendom guide backlight`, `rendom guide rim`). Fast gives area shadows to a key wider than 1° and to the two strongest small lamps with radii above 1 mm. All values: `rendom guide list materials key`, `rendom guide list presets`.

## Picture

Run `rendom guide lights --picture` to write `lights.png` from the example above (before vs after `rendom bake light` in an enclosed lamp-lit room).

## Usual mistake

- Adding a second `light.key` (`look.twice`), placing `light_zones` outside walls, or forgetting to rebake after moving a static wall or lamp.
