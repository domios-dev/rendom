# Stones that Fall and Pile Up

Let pieces come loose at a moment, hit each other and the ground, and lie as a heap: `rendom bake` calculates it once, every frame only reads the result.

## Example

```sh gpu
rendom scene new --name simulate_demo --by anna
rendom table make keep --builtin round_wall class=tower size=[6,6,9] on=ground with.stone=0.7 with.course=0.4 --by anna
rendom scene motion add keep simulate at=0.5 burst=14 mortar=0.5 seconds=3 --by anna
rendom bake
rendom frame --at 1.5 --out out/simulate.png
```

```json expect
{"ok": true, "command": "frame", "data": {"check": {"verdict": "pass"}}}
```

## Five values

- `at` (required): strike or seconds when the pieces come loose, at the speed the motion before gave them; always the last motion.
- `burst` (default `0` m/s): a blow at one side of the foot (`from`, degrees); it falls there. `10` tears a hole, `20` fells a tower.
- `mortar` (default `0`): `0` loose stones, `0.5` breaks into lumps, `1` falls in large pieces.
- `grip` (default `0.6`): how steep the heap is; `0` flat like ice, `1.2` a high rough heap.
- `seconds` (default `0`): how long they may move; `0` until all lies still, at most 20 s.

`bounce` (default `0.1`) is stone, `0.6` rubber. Objects with the same motion name (`crash`) fall together and hit each other. Ground, distance field and all that stands is in the way; stones sink in water. Panes, doors and lamps that take no part stay in the air: `motion add` and `bake` name them. A film operator that only writes values, such as heat, goes on while they fall.

Bake again after a change of stones, ground or values (`cache.outdated`); camera, light, looks and a moved strike keep the result. `rendom bake --dry-run` says how long it takes and how large it gets; interrupted, the same command goes on. `baked/crash/*.hits.*.rtab` tells where each stone hit; `rendom guide puffs` makes dust of it. To draw on another machine copy `baked/`.

## Picture

Run `rendom guide simulate --picture` to write `simulate.png` from the example above (the round tower blown at its right foot, leaning and breaking into lumps).

## Usual mistake

- Drawing before baking (`cache.missing`): run `rendom bake`.
