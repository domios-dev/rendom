# Recipe: Make a Slow Scene Fast

Say "make this scene fast" — `rendom scene faster` finds what costs time and memory, applies each step on a copy, proves the picture held, and writes the faster scene beside the source.

## Example

```sh gpu
rendom scene new --name faster_demo --by anna
rendom bake form rock --box -1,-1,0,1,1,2 --cell 0.08 --out meshes/rock.glb
rendom scene mesh add crag meshes/rock.glb height=2 on=ground --by anna
rendom scene faster --for 1080p --out scene.faster.scene.json
rendom frame --scene scene.faster.scene.json --at 0f --out out/faster.png
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

```sh
rendom scene faster --dry-run
```

## Five values

- `rendom scene faster --dry-run`: look only; ranks live fields, repeated objects, off-screen geometry, dense meshes, oversized textures, and dead lamps in ms and MB.
- `rendom scene faster --for 4k --budget 16ms`: applies each step on a copy, proves the picture held, and writes `<stem>.faster.scene.json` plus a proof sheet.
- `--take 1,3`: run only chosen step numbers or kinds (`bake_fields`, `equal_to_copies`, `cull_unseen`, `light_versions`, `resize_textures`, `prune_lamps`, `dedup_moments`, `speed_auto`).
- `--in-place --by NAME`: write the proven result as one revision so `rendom scene undo --by NAME` reverts it; without `--in-place` the source stays untouched.
- `rendom speed`: measures finish and light trade-offs at `final` when creative choices remain.

Details on finish knobs, baking, and comparison: `rendom guide speed`, `rendom guide shapes`, `rendom help scene faster`.

## Picture

Run `rendom guide faster --picture` to write `faster.png` from the example above (a baked rock mesh sped up and proven unchanged).

## Usual mistake

- Editing the source scene by hand before checking `--dry-run`, or skipping the proof sheet when a step is taken back for a visible shift.
