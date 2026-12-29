# Recipe: A Person Walks Through a Scene

Take a ready walking figure or build one from nothing with `model body`, ground-locked `retarget joints`, and `scene cloth dress`.

## Example

```text walker.body.json
{"name":"walker","symmetry":"x","cell_m":0.028,"ground_z":0.0,"joints":[{"name":"pelvis","at":[0,0,0.92],"radius":0.13},{"name":"spine","parent":"pelvis","at":[0,0,1.20],"radius":0.13},{"name":"chest","parent":"spine","at":[0,0,1.44],"radius":0.14},{"name":"neck","parent":"chest","at":[0,0,1.55],"radius":0.06},{"name":"head","parent":"neck","at":[0,0,1.70],"radius":0.11},{"name":"scarf_0","parent":"neck","at":[0,0.09,1.50],"radius":0.045},{"name":"scarf_1","parent":"scarf_0","at":[0,0.34,1.38],"radius":0.038},{"name":"scarf_2","parent":"scarf_1","at":[0,0.62,1.24],"radius":0.032},{"name":"arm","parent":"chest","at":[0.21,0,1.40],"radius":0.055,"mirror":true},{"name":"hand","parent":"arm","at":[0.24,0,0.90],"radius":0.045,"mirror":true},{"name":"thigh","parent":"pelvis","at":[0.10,0,0.88],"radius":0.075,"mirror":true},{"name":"shin","parent":"thigh","at":[0.10,0,0.46],"radius":0.055,"mirror":true},{"name":"foot","parent":"shin","at":[0.10,0,0.08],"radius":0.048,"mirror":true},{"name":"toe","parent":"foot","at":[0.10,-0.14,0.03],"radius":0.038,"mirror":true}]}
```

```text walk.json
{"names":["pelvis","spine","chest","thigh_L","shin_L","foot_L","toe_L","thigh_R","shin_R","foot_R","toe_R"],"parents":[null,0,1,0,3,4,5,0,7,8,9],"times":[0.0,0.35,0.65,1.0],"feet":[{"chain":["thigh_L","shin_L","foot_L"],"contact":"toe_L","contact_height":0.03},{"chain":["thigh_R","shin_R","foot_R"],"contact":"toe_R","contact_height":0.03}],"people":[{"positions":[[[0,0,0.90],[0,0,1.18],[0,0,1.42],[0.10,0,0.86],[0.10,-0.12,0.45],[0.10,-0.22,0.08],[0.10,-0.36,0.03],[-0.10,0,0.86],[-0.10,0.12,0.45],[-0.10,0.22,0.08],[-0.10,0.08,0.03]],[[0,-0.25,0.92],[0,-0.25,1.20],[0,-0.25,1.44],[0.10,-0.25,0.88],[0.10,-0.22,0.46],[0.10,-0.22,0.08],[0.10,-0.36,0.03],[-0.10,-0.25,0.88],[-0.10,-0.12,0.52],[-0.10,-0.02,0.22],[-0.10,-0.16,0.18]],[[0,-0.52,0.90],[0,-0.52,1.18],[0,-0.52,1.42],[0.10,-0.52,0.86],[0.10,-0.40,0.46],[0.10,-0.32,0.14],[0.10,-0.46,0.10],[-0.10,-0.52,0.86],[-0.10,-0.64,0.45],[-0.10,-0.74,0.08],[-0.10,-0.88,0.03]],[[0,-0.78,0.92],[0,-0.78,1.20],[0,-0.78,1.44],[0.10,-0.78,0.88],[0.10,-0.66,0.52],[0.10,-0.56,0.22],[0.10,-0.70,0.18],[-0.10,-0.78,0.88],[-0.10,-0.74,0.46],[-0.10,-0.74,0.08],[-0.10,-0.88,0.03]]]}]}
```

```json scene
{"schema":"rendom.scene/1","name":"walk_demo","frame":[1080,1920],"seed":7,"wind":{"direction":75,"speed":14,"gust_size":18,"gust_strength":0.5,"turbulence":0.4},"objects":[{"name":"ground","class":"stage","size":[80,80,0.2],"at":[0,0,-0.1],"look":"floor","build":{"kind":"plane"}}],"looks":{"floor":{"kind":"material.plain","values":{"colour":[0.46,0.4,0.3],"roughness":[0.92]}},"cloak":{"kind":"material.plain","values":{"colour":[0.2,0.24,0.32],"roughness":[0.85]}},"sun":{"kind":"light.key","values":{"direction":[-0.78,-0.35,0.52],"colour":[1,0.88,0.68],"strength":[3]}},"sky":{"kind":"light.sky","values":{"low":[0.88,0.86,0.82],"high":[0.28,0.48,0.76],"fill":[0.2,0.24,0.28]}}},"shots":[{"name":"s1","from":0,"to":2,"shutter":0,"camera":[{"at":0,"pos":[4.6,-0.45,1.3],"target":[0,-0.45,0.95],"vfov":34}]}]}
```

```json time
{"rate": [24, 1], "end": 96000, "strikes": {}}
```

```sh gpu
rendom model body walker.body.json --out body.glb --triangles 2400 --clay-only
rendom retarget joints walk.json --to body.glb --out walker.glb --lock-feet --name walk
rendom scene mesh add hero walker.glb height=1.75 on=ground look=cloak --by anna
rendom scene cloth dress hero clip=walk direction=75 stream=1.2 --by anna
rendom sheet --at 0,0.45,0.9 --out out/walk.png
```

```json expect
{"ok": true, "command": "sheet", "data": {"file": "out/walk.png"}}
```

## Five values

- **Shorter way first**: `examples/desert/traveller_far.glb` already walks (`tracks.traveller.clip [{"at":0,"value":1}]`) with `skirt_*` cloth chains.
- **Body spec (`model body`)**: JSON needs `name`, `symmetry` (`"x"` expands `mirror: true` into `_L`/`_R`), `ground_z`, and `joints` (`name`, `parent`, `at`, `radius`; `scarf_*` for scarf).
- **Walk table (`retarget joints --lock-feet`)**: add `feet` (`chain`, `contact`, `contact_height`) and `--lock-feet` so soles pin to floor without hand-tuning pelvis height.
- **Cloth & clip (`scene cloth dress`)**: `dress hero clip=walk direction=75 stream=1.2` binds `scarf_*` bones, starts the clip, and sets wind in one command.
- **Check & tune**: `rendom sheet --at 0,0.45,0.9` checks stride and scarf flow; drive `tracks.hero.pace` or `phase` (`rendom guide joints`, `rendom guide wind`).

## Picture

Run `rendom guide walk --picture` to write `walk.png` from the example above (three frames of a walking figure with a wind-blown scarf).

## Usual mistake

- Tuning pelvis Z by hand or omitting `scarf_*` bone names: pass `feet` + `--lock-feet` on `retarget joints`, and name scarf bones `scarf_0..N` for cloth dress.
