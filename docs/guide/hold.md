# Hands That Hold

Bake arm reach, trunk lean, real-surface finger contact, and prop keys in one command.

## Example

```text hand.parts.json
{"name":"holder","materials":[{"id":0,"name":"coat"},{"id":1,"name":"skin"}],"parts":[{"name":"t","primitive":{"kind":"post","radius_m":0.14,"height_m":0.9},"at_m":[0,0,1.04]},{"name":"ua","primitive":{"kind":"post","radius_m":0.045,"height_m":0.3},"at_m":[0.2,0,1.27]},{"name":"fa","primitive":{"kind":"post","radius_m":0.036,"height_m":0.28},"at_m":[0.22,0,1]},{"name":"p","material_id":1,"primitive":{"kind":"knob","radius_m":[0.018,0.044,0.048]},"at_m":[0.22,0,0.825]},{"name":"f0","material_id":1,"primitive":{"kind":"swept","radius_m":0.011,"path_m":[[0.208,0.036,0.84],[0.194,0.056,0.805],[0.184,0.068,0.772]]}},{"name":"f1","material_id":1,"primitive":{"kind":"swept","radius_m":0.0095,"path_m":[[0.22,0.033,0.785],[0.22,0.033,0.742],[0.22,0.033,0.702]]}},{"name":"f2","material_id":1,"primitive":{"kind":"swept","radius_m":0.0095,"path_m":[[0.22,0.011,0.782],[0.22,0.011,0.735],[0.22,0.011,0.692]]}},{"name":"f3","material_id":1,"primitive":{"kind":"swept","radius_m":0.009,"path_m":[[0.22,-0.011,0.784],[0.22,-0.011,0.74],[0.22,-0.011,0.7]]}},{"name":"f4","material_id":1,"primitive":{"kind":"swept","radius_m":0.008,"path_m":[[0.22,-0.033,0.79],[0.22,-0.033,0.754],[0.22,-0.033,0.722]]}}]}
```

```text holder.body.json
{"name":"holder","symmetry":"none","joints":[{"name":"pelvis","at":[0,0,0.9],"radius":0.13},{"name":"spine_mid","parent":"pelvis","at":[0,0,1.18],"radius":0.13},{"name":"chest","parent":"spine_mid","at":[0,0,1.42],"radius":0.14},{"name":"upper_arm_L","parent":"chest","at":[0.2,0,1.4],"radius":0.046},{"name":"forearm_L","parent":"upper_arm_L","at":[0.22,0,1.12],"radius":0.036},{"name":"hand_L","parent":"forearm_L","at":[0.22,0,0.865],"radius":0.032},{"name":"thumb_01_L","parent":"hand_L","at":[0.208,0.036,0.84],"radius":0.011},{"name":"thumb_02_L","parent":"thumb_01_L","at":[0.194,0.056,0.805],"radius":0.01},{"name":"thumb_03_L","parent":"thumb_02_L","at":[0.184,0.068,0.772],"radius":0.009},{"name":"index_01_L","parent":"hand_L","at":[0.22,0.033,0.785],"radius":0.0095},{"name":"index_02_L","parent":"index_01_L","at":[0.22,0.033,0.742],"radius":0.009},{"name":"index_03_L","parent":"index_02_L","at":[0.22,0.033,0.702],"radius":0.008},{"name":"middle_01_L","parent":"hand_L","at":[0.22,0.011,0.782],"radius":0.0095},{"name":"middle_02_L","parent":"middle_01_L","at":[0.22,0.011,0.735],"radius":0.009},{"name":"middle_03_L","parent":"middle_02_L","at":[0.22,0.011,0.692],"radius":0.008},{"name":"ring_01_L","parent":"hand_L","at":[0.22,-0.011,0.784],"radius":0.009},{"name":"ring_02_L","parent":"ring_01_L","at":[0.22,-0.011,0.74],"radius":0.0085},{"name":"ring_03_L","parent":"ring_02_L","at":[0.22,-0.011,0.7],"radius":0.0075},{"name":"pinky_01_L","parent":"hand_L","at":[0.22,-0.033,0.79],"radius":0.008},{"name":"pinky_02_L","parent":"pinky_01_L","at":[0.22,-0.033,0.754],"radius":0.0075},{"name":"pinky_03_L","parent":"pinky_02_L","at":[0.22,-0.033,0.722],"radius":0.007}]}
```

```json scene
{"schema":"rendom.scene/1","name":"hold_demo","frame":[1080,1920],"seed":5,"objects":[{"name":"ground","class":"stage","size":[12,12,0.2],"at":[0,0,-0.1],"look":"g","build":{"kind":"plane"}},{"name":"hero","class":"free","size_reason":"arm","size":[0.4,0.28,0.9],"at":[0.06,0,1.04],"hangs":"bust","look":"c","build":{"kind":"mesh","file":"holder.glb","digest":"09ce00dac98d1e503f1bd3de523d0a9e82fc32b92e4f4ed629511fcab239b1da","parts":{"coat":"c","skin":"s"}}},{"name":"stick","class":"free","size_reason":"baton","hangs":"held","size":[0.036,0.036,0.38],"at":[0.18,0.32,1.12],"look":"w","build":{"kind":"solid"}}],"looks":{"g":{"kind":"material.plain","values":{"colour":[0.46,0.42,0.36]}},"c":{"kind":"material.plain","values":{"colour":[0.08,0.12,0.2]}},"s":{"kind":"material.plain","values":{"colour":[0.68,0.45,0.32]}},"w":{"kind":"material.plain","values":{"colour":[0.22,0.06,0.03]}},"sun":{"kind":"light.key","values":{"direction":[0.55,0.65,0.52],"colour":[1,0.94,0.84],"strength":[2.2]}},"sky":{"kind":"light.sky","values":{"low":[0.84,0.82,0.78],"high":[0.32,0.5,0.76],"fill":[0.14,0.16,0.2]}}},"shots":[{"name":"s1","from":0,"to":2,"shutter":0,"camera":[{"at":0,"pos":[0.44,0.94,1.36],"target":[0.16,0.24,1.19],"vfov":38}]}]}
```

```json time
{"rate":[24,1],"end":96000,"strikes":{}}
```

```sh gpu
rendom model make hand.parts.json --out hand.glb
rendom model body holder.body.json --mesh hand.glb --out holder.glb
rendom scene hold hero stick --from 6f --to 48f --to-at 0.18,0.32,1.22 --by anna
rendom scene check
rendom sheet --at 0.1,0.55,1.2 --out out/hold.png
```

```json expect
{"ok": true, "command": "sheet", "data": {"file": "out/hold.png"}}
```

## Five values

- **Short form (`scene hold hero stick`)**: picks hand, grasp site, and grip from shape and reports its choice in one line.
- **Overrides (`hero.left`, `--at`, `--grip`)**: overrule hand, site (`edge_left`, `top`, `handle`, `[x,y,z]`), or grip (`fist`, `pinch`, `flat`, `pen`).
- **One contact rule**: driven props lead (`follow`) and free props follow the hand via editable `object.keys`; two hands stay together.
- **Baked tracks & layer**: writes arm IK tracks and a small `.glb` wrist/finger clip so single frames equal clips with zero draw cost.
- **Audit & undo**: `rendom scene check` reports finger penetration (mm), reach shortfall, `hold.wrist`, `hold.not_held`, and unheld props; `scene undo` reverts cleanly.

## Picture

Run `rendom guide hold --picture` to write `hold.png` (three close-up frames of a five-fingered hand reaching for and lifting a stick).

## Usual mistake

- Leaving a gap between two holds on a carried prop: start the second hand's `--from` at the first hand's `--to` for a seamless handoff.
