# Recipe: A Person Walks Through a Scene

Take a ready walker or rig a figure with `model body`, `--lock-feet`, and `scene cloth dress`.

## Example

```text fig.parts.json
{"name":"walker","materials":[{"id":0,"name":"coat"},{"id":1,"name":"scarf"}],"parts":[{"name":"c","primitive":{"kind":"post","radius_m":0.142,"height_m":0.68},"at_m":[0,0,1.18]},{"name":"h","primitive":{"kind":"knob","radius_m":[0.095,0.105,0.12]},"at_m":[0,-0.01,1.67]},{"name":"al","primitive":{"kind":"post","radius_m":0.04,"height_m":0.62},"at_m":[0.21,0,1.17]},{"name":"ar","primitive":{"kind":"post","radius_m":0.04,"height_m":0.62},"at_m":[-0.21,0,1.17]},{"name":"ll","primitive":{"kind":"post","radius_m":0.056,"height_m":0.84},"at_m":[0.1,0,0.46]},{"name":"lr","primitive":{"kind":"post","radius_m":0.056,"height_m":0.84},"at_m":[-0.1,0,0.46]},{"name":"bl","primitive":{"kind":"knob","radius_m":[0.05,0.125,0.042]},"at_m":[0.1,-0.06,0.042]},{"name":"br","primitive":{"kind":"knob","radius_m":[0.05,0.125,0.042]},"at_m":[-0.1,-0.06,0.042]},{"name":"n","material_id":1,"primitive":{"kind":"post","radius_m":0.132,"height_m":0.1},"at_m":[0,0,1.52]},{"name":"s","material_id":1,"primitive":{"kind":"swept","radius_m":0.044,"path_m":[[0,0.08,1.5],[0,0.32,1.3],[0,0.58,1.08]]},"scale_m":[1.5,1,0.5]}]}
```

```text walker.body.json
{"name":"walker","symmetry":"x","ground_z":0,"joints":[{"name":"pelvis","at":[0,0,0.9],"radius":0.13},{"name":"spine","parent":"pelvis","at":[0,0,1.18],"radius":0.13},{"name":"chest","parent":"spine","at":[0,0,1.44],"radius":0.14},{"name":"neck","parent":"chest","at":[0,0,1.53],"radius":0.06},{"name":"head","parent":"neck","at":[0,-0.01,1.67],"radius":0.1},{"name":"scarf_0","parent":"neck","at":[0,0.1,1.5],"radius":0.05},{"name":"scarf_1","parent":"scarf_0","at":[0,0.28,1.34],"radius":0.045},{"name":"scarf_2","parent":"scarf_1","at":[0,0.54,1.12],"radius":0.04},{"name":"arm","parent":"chest","at":[0.21,0,1.44],"radius":0.045,"mirror":true},{"name":"hand","parent":"arm","at":[0.21,0,0.87],"radius":0.036,"mirror":true},{"name":"thigh","parent":"pelvis","at":[0.1,0,0.88],"radius":0.072,"mirror":true},{"name":"shin","parent":"thigh","at":[0.1,0,0.46],"radius":0.056,"mirror":true},{"name":"foot","parent":"shin","at":[0.1,0,0.08],"radius":0.048,"mirror":true},{"name":"toe","parent":"foot","at":[0.1,-0.15,0.03],"radius":0.038,"mirror":true}]}
```

```text walk.json
{"names":["pelvis","chest","arm_L","hand_L","arm_R","hand_R","thigh_L","shin_L","foot_L","toe_L","thigh_R","shin_R","foot_R","toe_R"],"parents":[null,0,1,2,1,4,0,6,7,8,0,10,11,12],"times":[0,0.35,0.7],"feet":[{"chain":["thigh_L","shin_L","foot_L"],"contact":"toe_L","contact_height":0.03},{"chain":["thigh_R","shin_R","foot_R"],"contact":"toe_R","contact_height":0.03}],"people":[{"positions":[[[0,0,0.9],[0,0,1.44],[0.21,0,1.44],[0.21,0.22,0.92],[-0.21,0,1.44],[-0.21,-0.24,0.94],[0.1,0,0.88],[0.1,-0.14,0.46],[0.1,-0.26,0.08],[0.1,-0.4,0.03],[-0.1,0,0.88],[-0.1,0.12,0.46],[-0.1,0.24,0.11],[-0.1,0.1,0.03]],[[0,-0.26,0.93],[0,-0.26,1.47],[0.21,-0.26,1.47],[0.21,-0.28,0.9],[-0.21,-0.26,1.47],[-0.21,-0.28,0.9],[0.1,-0.26,0.91],[0.1,-0.26,0.47],[0.1,-0.26,0.08],[0.1,-0.4,0.03],[-0.1,-0.26,0.91],[-0.1,-0.16,0.52],[-0.1,0.02,0.22],[-0.1,-0.12,0.17]],[[0,-0.52,0.9],[0,-0.52,1.44],[0.21,-0.52,1.44],[0.21,-0.76,0.94],[-0.21,-0.52,1.44],[-0.21,-0.3,0.92],[0.1,-0.52,0.88],[0.1,-0.4,0.46],[0.1,-0.28,0.11],[0.1,-0.42,0.03],[-0.1,-0.52,0.88],[-0.1,-0.66,0.46],[-0.1,-0.78,0.08],[-0.1,-0.92,0.03]]]}]}
```

```json scene
{"schema":"rendom.scene/1","name":"walk_demo","frame":[1080,1920],"seed":7,"film":{"picture":"gouache","picture_values":{"line":0.7,"grain":0,"paint":1}},"wind":{"direction":90,"speed":6},"objects":[{"name":"ground","class":"stage","size":[80,80,0.2],"at":[0,0,-0.1],"look":"g","build":{"kind":"plane"}},{"name":"hero","class":"person","size":[0.5,0.9,1.8],"at":[0,0,0.9],"hangs":"walking","look":"c","build":{"kind":"mesh","file":"walker.glb","digest":"8ca486cf6a34b0f0807457be0f0871a0d01886a8e6b502d6515c90b87e7f6249","parts":{"coat":"c","scarf":"r"}}}],"looks":{"g":{"kind":"material.plain","values":{"colour":[0.42,0.36,0.28]}},"c":{"kind":"material.plain","values":{"colour":[0.05,0.07,0.12]}},"r":{"kind":"material.plain","values":{"colour":[0.82,0.006,0.01]}},"s":{"kind":"light.key","values":{"direction":[0.65,-0.55,0.52],"colour":[1,0.9,0.72],"strength":[2.8]}},"k":{"kind":"light.sky","values":{"low":[0.86,0.84,0.8],"high":[0.28,0.48,0.76],"fill":[0.16,0.2,0.24]}}},"shots":[{"name":"s1","from":0,"to":2,"shutter":0,"camera":[{"at":0,"pos":[5.1,-2.35,1.3],"target":[0,-0.48,0.94],"vfov":35}]}]}
```

```json time
{"rate":[24,1],"end":96000,"strikes":{}}
```

```sh gpu
rendom model make fig.parts.json --out fig.glb
rendom model body walker.body.json --mesh fig.glb --out body.glb
rendom retarget joints walk.json --to body.glb --out walker.glb --lock-feet --name walk
rendom scene cloth dress hero clip=walk direction=90 stream=0.35 --by anna
rendom sheet --at 0,0.35,0.7 --out out/walk.png
```

```json expect
{"ok": true, "command": "sheet", "data": {"file": "out/walk.png"}}
```

## Five values

- **Shorter way first**: `examples/desert/traveller_far.glb` already walks (`tracks.traveller.clip [{"at":0,"value":1}]`) with `skirt_*` cloth chains.
- **Parts & body**: `model make` splits `coat` and `scarf` materials; `model body --mesh` rigs them (`mirror: true` makes `_L`/`_R`; `scarf_*` for scarf).
- **Walk & arms**: swing `arm_L`/`arm_R` opposite the legs and pass `feet` + `--lock-feet` on `retarget joints`.
- **Cloth & clip**: `scene cloth dress hero clip=walk direction=90 stream=0.35` binds `scarf_*`, starts the clip, and sets wind.
- **Check & hold**: `rendom sheet --at 0,0.35,0.7` checks stride (`rendom guide joints`, `rendom guide wind`, `rendom guide hold`).

## Picture

Run `rendom guide walk --picture` to write `walk.png` (three stride frames with swinging arms and a red scarf).

## Usual mistake

- Leaving arms stiff or omitting `scarf_*`: swing `arm_L`/`arm_R` opposite the legs, pass `--lock-feet`, and name scarf bones `scarf_0..N`.
