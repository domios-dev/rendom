# Stones that Fall and Pile Up

Let pieces come loose at a moment, hit each other and the ground, and lie as a heap: `rendom bake` calculates it once, every frame only reads the result.

## Example

```sh gpu
rendom scene new --name simulate_demo --by anna
rendom clock set end 6 --by anna
rendom table make keep --builtin round_wall class=tower size=[6,6,9] on=ground with.stone=0.7 with.course=0.4 --scene scene.json --by anna
rendom scene set looks.slate.preset wet_slate keep.look slate --by anna
rendom scene motion add keep simulate at=1 burst=5 seconds=4 --by anna
rendom bake
rendom frame --at 2.2 --out out/simulate.png
```

```json expect
{"ok": true, "command": "frame", "data": {"check": {"verdict": "pass"}}}
```

## Five values

- `at`: strike or seconds when the pieces come loose, with the place, turn and speed the motion before it gave them. `simulate` is always the last motion.
- `burst` (default `0` m/s): how hard they fly apart; `0` only drops what hangs and leaves a good wall standing, `3` crumbles it, `8` blows it up.
- `bounce` (default `0.1`): `0` dead like wet clay, `0.1` stone, `0.6` rubber.
- `grip` (default `0.6`): how steep the heap is; `0` flat like ice, `1.2` a high rough heap.
- `seconds` (default `0`): how long they may move; `0` until all lies still, at most 20 s.

Objects with the same motion name (`crash`) fall together and hit each other. Ground, distance field and all that stands is in the way; stones sink in water. Panes, doors and lamps that take no part stay in the air: `motion add` and `bake` name them.

Bake again after a change of stones, ground or values (`cache.outdated`); camera, light, looks and a moved strike keep the result. `rendom bake --dry-run` says how long it takes and how large it gets; interrupted, the same command goes on. To draw on another machine copy `baked/` with the scene.

## Picture

Run `rendom guide simulate --picture` to write `simulate.png` from the example above (the round tower bursting, its stones in the air and on the ground).

## Usual mistake

- Drawing before baking (`cache.missing`): run `rendom bake`.
