# Places, Relations, and Turns

Place objects by relations (`on`, `left_of`, `front_of`), by screen position (`screen`), or by metre coordinates (`at`).

## Example

```sh gpu
rendom scene new --name place_demo --by anna
rendom clock set end 2 --by anna
rendom scene add keep class=tower size=[8,8,20] on=ground --by anna
rendom scene add west class=wall size=[6,6,11] on=ground left_of=keep gap=2 yaw=30 --by anna
rendom frame --scene scene.json --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `on`, `left_of`, `right_of`, `front_of`, `behind`: place against a neighbour (`gap` default `0` m, `lift` default `0` m, `aside` `[x,y]` nudges).
- `<name>.screen.x` & `screen.at`: horizontal screen centre (`0` left to `100` right) at `screen.at`; `front_of`/`behind` sets depth.
- `<name>.yaw` (default `0` deg): turn around vertical `+Z`, counterclockwise from above (`0` straight, `30` turned left).
- `<name>.align` & `inside`: `align.back=keep` matches faces; `inside.left=2` steps inward from the edge of what it stands on.
- `<name>.at` & `into`: `[right, away from the camera, up]` box **middle** in metres; `into` lists neighbours allowed to cut into.

What is there already: `rendom scene show`. All values: `rendom guide parts`, `rendom guide changing`, `rendom help scene move`.

## Picture

Run `rendom guide places --picture` to write `places.png` from the example above (the keep and the 30-degree turned wall to its left).

## Usual mistake

- Fixing one axis twice (`place.twice`) or overlapping another object (`place.overlap`): `gap=0` touches cleanly; list intentional cuts in `into`.
