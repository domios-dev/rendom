# Break, Flow Round, Draw Together, Strew

Let a blow break a thing into parts that fit exactly, lead them round a shape, draw them to a place, and strew small things on a surface.

## Example

```sh gpu
rendom scene new --name breaking_demo --by anna
rendom table make keep --builtin wall class=wall size=[14,1,13] on=ground with.stone=2 with.course=1 --by anna
rendom scene motion add keep break at=0.5 from=[0,1,0] reach=4 speed=14 grain=0.3 --by anna
rendom scene motion add keep attract at=1.2 to=point middle=[0,-3,6] takes=1 --by anna
rendom frame --at 0.8 --out out/breaking.png
```

```json expect
{"ok": true, "command": "frame", "data": {"check": {"verdict": "pass"}}}
```

## Five values

- `scene motion add keep break at=0.5`: `from` where it strikes, `reach` (default `1.5` m), `speed` (default `6` m/s), `grain` (default `0.15` m), `into=blocks` cuts flat.
- `scene motion add keep follow at=0.5 shape=ball middle=[0,-3,2] size=[3,3,3]`: parts slide round the ball; `way`: `slide`, `stop` on it, `keep` to it, or `clear` it.
- `scene motion add keep attract at=1.2 to=point`: arrive after `takes` (default `1` s) seconds; `to`: `line`, `ball`, `box`, `floor`, `film`, or `own` for home.
- `table make snow --builtin scatter with.on=keep`: things lie on `keep`: `with.dense` (default `20` per m2), `with.grain`, `with.up` (`1` only flat tops, `-1` everywhere).
- `shape=film` and `to=film`: use the scene's distance field instead of a simple shape (only where one exists); `size` estimates its bounds.

A stone stays one piece until it is struck; those beyond twice the `reach` never break. `middle` counts in the world, `from` from the middle of the thing: `[right, away from the camera, up]` metres. Every moment is calculated by itself, nothing is baked; parts pass through each other. Parts slide for `lasts` (default `2` s) and miss what is thinner than about `0.1` m only when faster than some `50` m/s (at `lasts=20`: `20` m/s). If they must collide and pile up: `rendom guide simulate`. A copy of a model flies as well once `rendom table apart towers --at 0.5 --ids 3` has made it pieces. All knobs: `rendom guide list tables break`, `rendom guide list tables lie`, `rendom guide list operators follow`.

## Picture

Run `rendom guide breaking --picture` to write `breaking.png` from the example above (the middle of the wall flying towards the camera, small parts near the blow, large ones around).

## Usual mistake

- Changing the wall after it was broken: the parts are a finished table. Take the break back with `rendom scene undo`, change, break again (`fracture.already`).
