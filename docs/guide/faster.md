# Recipe: Make a Slow Scene Fast

He says "this scene draws too slowly" — measure with `rendom speed`, bake solid fields, and keep verified wins.

## Example

```sh gpu
rendom scene new --name faster_demo --by anna
rendom bake form rock --box -1,-1,0,1,1,2 --cell 0.08 --out meshes/rock.glb
rendom scene mesh add crag meshes/rock.glb height=2 on=ground --by anna
rendom scene set speed auto --by anna
rendom frame --at 0f --out out/faster.png
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

```sh
rendom speed --dry-run
```

## Five values

- "See what takes the time": run `rendom speed --dry-run`, then `rendom speed` on a quiet card for pass shares and top win.
- "Replace slow distance shapes": run `rendom bake form NAME --for scene.json` and swap the `field` for its `.glb` model.
- "Enable safe speedups": run `rendom scene set speed auto --by anna` for adaptive focus, matte softening, and calm water.
- "Hit a frame budget": run `rendom speed --budget 0.5s` to find clip `--samples` fitting the budget without visible grain.
- "Prove the picture held": draw `--quality final` before and after, then compare with `rendom compare A B --at 0f`.

Details on `auto` vs `exact`, finish knobs, and Fast limits: `rendom guide speed`, `rendom guide rendering`, `rendom help speed`.

## Picture

Run `rendom guide faster --picture` to write `faster.png` from the example above (a baked rock mesh drawn with `speed auto`).

## Usual mistake

- Measuring on a busy GPU (`speed.busy`) or judging speed changes at `draft` instead of `--quality final`.
