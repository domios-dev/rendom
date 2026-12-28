# Object Keyframes

Move, turn, and scale any object over time on a smooth spline, in one command or live in `rendom play`.

## Example

```sh gpu
rendom scene new --name keys_demo --by anna
rendom scene add keep class=tower size=[6,6,12] at=[-12,0] on=ground --by anna
rendom scene motion keys keep "0s at=-12,0,6 ; 0.9s at=+12,0,10 yaw=35 ; 1.8s at=+12,0,-10 ease=out corner" --by anna
rendom scene motion strip keep --out out/keys.png
```

```json expect
{"ok": true, "command": "scene motion strip", "data": {"file": "out/keys.png"}}
```

## Five values

- `scene motion keys TARGET "T at=x,y,z yaw=D ease=E ; ..."` (or `--from FILE`) sets a whole movement atomically.
- Times take seconds (`1.5s`), frames (`24f`), strikes (`hit`), or shifts (`+0.5s`); leading `+` (`at=+0,0,1.2`) is relative.
- Curves are smooth monotone splines by default; add `corner` for a sharp stop and `ease=line|smooth|in|out|hold` per stretch.
- Edit without a window: `list`, `move`, `stretch A..B to C..D`, `copy --to`, `delete`, and `strip` (keys + midpoints + 3D path).
- Answers report stretch distances, top speeds, and warnings (`keys.jump`, `keys.through_ground`, `keys.collision`), updating open `rendom play` live.

## Picture

Run `rendom guide keys --picture` to write `keys.png` from the example above (the tower moving across keys and midpoints with its 3D orange spline drawn in).

## Usual mistake

- Placing two keys on the same tick or omitting `--by` (`keys.invalid`, `cli.no_name`).
