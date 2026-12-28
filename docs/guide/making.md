# Models: Which Way for Which Thing

Choose the starting way by form, and always finish hero models in the workshop: no generator reaches a finished near-camera prop alone.

## Example

```sh gpu
rendom scene new --name making_demo --by anna
rendom bake form rock --box -1,-1,0,1,1,2 --cell 0.06 --out meshes/rock.glb
rendom scene mesh add boulder meshes/rock.glb height=2 on=ground --by anna
rendom scene set s1.camera "{}" s1.camera.eye_z 1.4 s1.camera.vfov 30 s1.camera.want.boulder.height 55 --by anna
rendom frame --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- Straight, bevelled, or turned form: start with parts (`rendom model make`), then `rendom model paint`; plain painted furniture works near by as-is.
- Carved, creased, organic, or weathered form: build from pictures outside the engine, then `rendom model clean`, `rendom model maps`, or `rendom model relief`.
- Living thing that moves: mixed — form and coat from pictures, bones, separate eyes, and motion via `rendom model body`.
- Branching or strewn plants: procedural branches or cushions plus one chroma-key botanical sheet cut with normals, translucency, and bark (`rendom guide tables`).
- Ground, air, and flow: mountains from elevation data (`rendom scene mesh add`), fog/smoke/water live (`rendom guide shaders`), every solid baked (`rendom bake form`).

Regular ground (dunes, basalt) uses procedural meshes; formula baked once loses near the camera and resists edits, so keep it for drafts only. Always bevel or chamfer every hard edge (razor edges look like plastic) and avoid star fans; near by, every way ends in the workshop (`rendom model check`, clean UVs, no flat bark fill). See `rendom guide workshop`, `rendom guide from-pictures`, and `rendom guide textures`.

## Picture

Run `rendom guide making --picture` to write `making.png` from the example above (a rock formula baked to `.glb` and placed in a scene).

## Usual mistake

- Expecting a raw generated mesh to pass near the camera without workshop repair, or leaving a solid distance form unbaked (`rendom bake form`).
