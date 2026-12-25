# Places, Axes, and Turns

The world is in metres: `+X` is right, `+Y` is to the back, away from the camera, `+Z` is up.

## Example: standing on, standing beside, turned

```sh
rendom scene add base class=block size=[2,1.2,0.8] on=floor left_of=pillar gap=1 look=stone --by anna
rendom scene add top class=block size=[0.8,0.8,0.6] on=base yaw=30 look=warm --by anna
rendom scene add side class=block size=[0.6,0.6,1] on=floor left_of=base gap=0.2 look=stone --by anna
rendom scene show top
```

```json expect
{"ok": true, "command": "scene show", "data": {"objects": [{"name": "top", "on": "base", "at": [0, 0, 0], "size": [0.8, 0.8, 0.6]}], "written": {"on": "base", "yaw": 30}}}
```

Say on what and beside what a thing stands; the engine finds the numbers, and everything follows when the neighbour moves. All relations: `rendom guide parts`.

## Placed by the picture: `screen`

```sh
rendom scene add person class=person size=[0.5,0.35,1.75] on=floor screen='{"x":80,"at":0}' front_of=cube gap=0.5 --by anna
rendom scene set person.screen.x 70 --by anna
```

```json expect
{"ok": true, "command": "scene set", "data": {"changed": [{"what": "person.screen.x"}], "moved": [{"name": "person", "because": "person.screen.x"}]}}
```

- `screen.x`: where the **middle** of the thing is in the picture, 0 (left) to 100 (right). 10 points further left is 10 less.
- `screen.at`: the time at which this holds, in seconds or as a strike. The thing then stands still in the world; if the camera moves, it leaves this point.
- `screen` fixes left and right only. How near it stands comes from `front_of`, `behind` or the thing it stands on.

## Placed by numbers: `at`

- `at` is the **middle** of the box, `[x, y, z]`. What stands on height 0 has `z` = half its height.
- `rendom scene move cube 0.5 0 0 --by anna` moves by metres, whatever holds the thing; a gap or `at` changes.
- A `plane` lies on the top of its box.

## Turns

- `yaw`: degrees round the vertical axis, counterclockwise seen from above.
- Relations count with the box round the turned thing. Two things that go into each other, or one that floats, are refused.
- Stones of a table count from the middle of the object, unturned, so they come along.

Next: `rendom guide camera`, `rendom guide changing`.
