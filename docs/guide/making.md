# Models: Which Way for Which Thing

Choose how to make a solid 3D model — from parts, a distance formula, or a foreign `.glb` — and keep every mesh clean.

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

- From parts: furniture, walls, modular props — build reusable `parts` (`rendom guide parts`) or masonry tables (`rendom guide tables`).
- From a formula: organic rocks, arches, custom Slang shapes — draft as `field`, then bake once with `rendom bake form` (`rendom guide shapes`).
- From a foreign `.glb`: characters, sculpted heroes — place via `rendom scene mesh add`, inspect via `rendom scene mesh show` (`rendom guide meshes`).
- Bevel every hard edge: chamfer in geometry, as a mesh strip, or in a normal map — razor edges catch no light and look plastic.
- No stars: avoid fans of thin triangles around one vertex — light shades poorly across poles; keep even triangles and clean loops.

Every solid thing in a scene is a 3D model; repeat it via `models` and `copies` instead of duplicating triangles. Keep a live distance function (`film.distance`) only when measured faster or for air, fog, smoke, flowing water, or morphing forms. For moving forms, bake per frame with `rendom bake form NAME --frames A..B`. Workshop commands (`model make`, `try`, `edit`, `tune`, `check`, `light`, `unwrap`, `maps`, `paint`): `rendom help models`.

## Picture

Run `rendom guide making --picture` to write `making.png` from the example above (a rock formula baked to `.glb` and placed in a scene).

## Usual mistake

- Leaving a solid distance form unbaked in a scene or shipping razor edges and star fans: bake solid forms once (`rendom bake form`).
