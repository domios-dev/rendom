# Hands That Hold

Bake arm reach, trunk lean, real-surface finger contact, and prop keys in one command.

## Example

```text holder.body.json
{"name":"holder","symmetry":"x","cell_m":0.028,"ground_z":0.0,"joints":[{"name":"pelvis","at":[0,0,0.92],"radius":0.13},{"name":"spine_mid","parent":"pelvis","at":[0,0,1.18],"radius":0.13},{"name":"chest","parent":"spine_mid","at":[0,0,1.42],"radius":0.14},{"name":"neck","parent":"chest","at":[0,0,1.55],"radius":0.06},{"name":"head","parent":"neck","at":[0,0,1.70],"radius":0.10},{"name":"upper_arm","parent":"chest","at":[0.18,0,1.38],"radius":0.048,"mirror":true},{"name":"forearm","parent":"upper_arm","at":[0.24,0,1.12],"radius":0.038,"mirror":true},{"name":"hand","parent":"forearm","at":[0.28,0,0.88],"radius":0.032,"mirror":true},{"name":"thumb_01","parent":"hand","at":[0.26,0.03,0.85],"radius":0.012,"mirror":true},{"name":"index_01","parent":"hand","at":[0.28,0.03,0.80],"radius":0.010,"mirror":true},{"name":"middle_01","parent":"hand","at":[0.28,0.01,0.79],"radius":0.010,"mirror":true},{"name":"pinky_01","parent":"hand","at":[0.28,-0.03,0.80],"radius":0.009,"mirror":true},{"name":"thigh","parent":"pelvis","at":[0.10,0,0.88],"radius":0.075,"mirror":true},{"name":"shin","parent":"thigh","at":[0.10,0,0.46],"radius":0.055,"mirror":true},{"name":"foot","parent":"shin","at":[0.10,0,0.08],"radius":0.048,"mirror":true}]}
```

```json scene
{"schema":"rendom.scene/1","name":"hold_demo","frame":[1080,1920],"seed":5,"objects":[{"name":"ground","class":"stage","size":[12,12,0.2],"at":[0,0,-0.1],"look":"floor","build":{"kind":"plane"}},{"name":"plate","class":"free","size_reason":"plate","hangs":"on rack","size":[0.22,0.008,0.16],"at":[0.16,0.44,1.14],"look":"glass","build":{"kind":"solid"}}],"looks":{"floor":{"kind":"material.plain","values":{"colour":[0.56,0.54,0.52],"roughness":[0.9]}},"body":{"kind":"material.plain","values":{"colour":[0.74,0.58,0.46],"roughness":[0.6]}},"glass":{"kind":"material.plain","values":{"colour":[0.42,0.74,0.84],"roughness":[0.2]}},"sun":{"kind":"light.key","values":{"direction":[0.45,0.75,0.65],"colour":[1,0.96,0.9],"strength":[3.2]}},"sky":{"kind":"light.sky","values":{"low":[0.8,0.78,0.76],"high":[0.64,0.7,0.8],"fill":[0.5,0.5,0.52]}}},"shots":[{"name":"s1","from":0,"to":2,"shutter":0,"camera":[{"at":0,"pos":[0.28,1.22,1.22],"target":[0.14,0.34,1.12],"vfov":42}]}]}
```

```json time
{"rate": [24, 1], "end": 96000, "strikes": {}}
```

```sh gpu
rendom model body holder.body.json --out holder.glb --triangles 2400 --clay-only
rendom scene mesh add hero holder.glb height=1.75 on=ground look=body --by anna
rendom scene hold hero plate --from 8f --to 36f --to-at 0.24,0.44,1.22 --by anna
rendom scene check
rendom sheet --at 0.2,0.6,1.2 --out out/hold.png
```

```json expect
{"ok": true, "command": "sheet", "data": {"file": "out/hold.png"}}
```

## Five values

- **Short form (`scene hold hero plate`)**: picks hand, grasp site, and grip from shape and reports its choice in one line.
- **Overrides (`hero.left`, `--at`, `--grip`)**: overrule hand, site (`edge_left`, `top`, `handle`, `[x,y,z]`), or grip (`fist`, `pinch`, `flat`, `pen`).
- **One contact rule**: driven props lead (`follow`) and free props follow the hand via editable `object.keys`; two hands stay together.
- **Baked tracks & layer**: writes arm IK tracks and a small `.glb` wrist/finger clip so single frames equal clips with zero draw cost.
- **Audit & undo**: `rendom scene check` reports finger penetration (mm), reach shortfall, and unheld props; `rendom scene undo` reverts cleanly.

## Picture

Run `rendom guide hold --picture` to write `hold.png` from the example above (three frames of a figure reaching for and lifting a plate).

## Usual mistake

- Leaving a gap between two holds on a carried prop: start the second hand's `--from` at the first hand's `--to` for a seamless handoff.
