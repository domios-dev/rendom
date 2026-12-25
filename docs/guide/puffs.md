# Dust where Stones Strike

Let dust rise wherever the stones of a baked fall hit something: more where they hit harder, joined into one cloud.

## Example

```sh gpu
rendom scene new --name puffs_demo --by anna
rendom table make keep --builtin round_wall class=tower size=[6,6,9] on=ground with.stone=0.7 with.course=0.4 --by anna
rendom scene motion add keep simulate at=0.5 burst=14 mortar=0.5 seconds=3 --by anna
rendom bake
rendom table make smoke --builtin puffs --by anna
rendom frame --at 1.9 --out out/puffs.png
```

```json expect
{"ok": true, "command": "frame", "data": {"check": {"verdict": "pass"}}}
```

## Five values

- `with.spread` (default `2.2` m): how far a blow drives the dust; `1` small puffs, `4` one large cloud.
- `with.haze` (default `0.6`): `0` only single grains, `0.2` a thin veil, `1` a thick white cloud.
- `with.weakest` (default `0.05`): weaker strikes, as a share of the hardest, raise nothing; `table make` says how many are left and from which strength.
- `smoke.build.operators.0.set.life` (default `6` s): how long it hangs; `2` a short burst, `20` a fog that stays.
- `smoke.build.operators.0.set.wind` (default `[0.4,0,0]` m/s): where it drifts; `sink` and `curl` beside it settle and swirl it.

Several simulations: name one, `with.on_hits=crash`. Light and colour: look `smoke`, preset `stone_dust` (`rendom guide dust`). The grains lie where the stones struck, wherever the object stands. All: `rendom guide list tables puffs`, `rendom guide list operators puff`.

## Picture

Run `rendom guide puffs --picture` to write `puffs.png` from the example above (the tower breaks and pale dust rolls out along the ground).

## Usual mistake

- After another `rendom bake` the dust is old (`table.stale`): run `rendom table make smoke --builtin puffs` again, it keeps your values.
