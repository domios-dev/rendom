# Places, Relations, and Turns

Place objects by relations (`on`, `left_of`, `front_of`), by screen position (`screen`), or by metre coordinates (`at`).

## Example

```sh
rendom scene new --name place_demo --by anna
rendom scene add keep class=tower size=[8,8,20] on=ground --by anna
rendom scene add west class=wall size=[6,6,11] on=ground left_of=keep gap=2 yaw=30 --by anna
rendom scene add person class=person size=[0.5,0.35,1.75] on=ground front_of=keep gap=12 screen.x=78 screen.at=0 --by anna
```

```json expect
{"ok": true, "command": "scene add", "data": {"rev": 4, "check": {"failed": 0}}}
```

## Five values

- `on`, `left_of`, `right_of`, `front_of`, `behind`: place against a neighbour (`gap` default `0` m; `lift` default `0` m above `on`; `aside` `[x,y]` nudges right/back); an unset axis shares the neighbour's centre.
- `screen.x` / `screen.at`: horizontal centre (`0` left to `100` right) at time `screen.at`; `front_of`/`behind` sets depth.
- `yaw` (default `0` deg): turn around vertical `+Z`, counterclockwise seen from above; axes are `[right, away from the camera, up]` in metres.
- `align` / `inside`: `align.back=keep` matches faces or centres; `inside.left=2` steps inward from the edge of what it stands on.
- `at`: `[right, away from the camera, up]` box **middle** in metres (on height `0`, `z` = half the height); `into: ["rock"]` allows cutting into named neighbours.

What is there already (positions and sizes): `rendom scene show`. All values: `rendom guide parts`, `rendom guide changing`, `rendom help scene move`.

## Picture

Run `rendom guide places --picture` to write `places.png` from the example above (the keep, the turned wall on its left, and the foreground person at `x = 78`).

## Usual mistake

- Fixing the same axis twice (`place.twice`), or overlapping another object by more than 1 cm (`place.overlap`): `gap=0` touches cleanly; list intentional cuts in `into`.
- Expecting `screen.x` to follow a moving camera: `screen` holds at `screen.at` only; afterwards the object stays fixed in world space.
