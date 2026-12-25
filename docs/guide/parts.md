# Parts and Repeats

Build a multi-piece structure once as a `part`, place it many times with knobs, repeat it in rows or rings, and `split` copies when needed.

## Example

```text tower.txt
set looks.stone.preset wet_slate looks.roof.kind material.honey
set parts.tower {"with":{"roof":{"unit":"m","range":[2,12],"default":5,"see":"roof height"}},"objects":[{"name":"wall","class":"tower","size":["self-1","self-1","self-$roof"],"look":"stone"},{"name":"cap","class":"wall","size":["self","self","$roof"],"on":"wall","look":"roof"}]}
```

```sh
rendom scene new --name parts_demo --by anna
rendom scene apply tower.txt --by anna
rendom scene add main class=tower size=[10,10,22] on=ground part=tower with.roof=6 --by anna
rendom scene add row class=tower size=[9,9,15] on=ground behind=main gap=4 part=tower repeat.count=3 repeat.along=x repeat.gap=2 --by anna
```

```json expect
{"ok": true, "command": "scene add", "data": {"rev": 4, "check": {"failed": 0}}}
```

## Five values

- `parts.<name>`: reusable template with `with` knobs (`$roof`) and `objects` in `[right, away from the camera, up]` metres; at least one member per axis uses `self` (`self-1`, `self/2`) so members fill the object's `size` (`part.box`).
- `part` & `with`: instantiate a part (`part=tower with.roof=6`; omitted knobs use their default); changing the part updates every copy, changing `with` updates one.
- `repeat`: `repeat.count=3 repeat.along=x repeat.gap=2` builds a row (`z` stacks upward), centred on the anchor (or starting beside a neighbour); `repeat.around=main repeat.radius=24` builds a ring starting at `+X` going counterclockwise.
- `scene split NAME`: first split turns a `repeat` into separate objects (`row_1`, `row_2`) still using the `part`; a second split opens the `part`.
- Member names: reference parts or copies as `main/wall`, `row/2`, `row/2_cap` in relations or `camera.want`.

What is there already: `rendom scene show`. Presets and flags: `rendom guide list presets`, `rendom help scene repeat`, `rendom help scene split`, `rendom guide tables`.

## Picture

Run `rendom guide parts --picture` to write `parts.png` from the example above (the tall main tower and a repeated row of three towers built from one part).

## Usual mistake

- Editing one copy (`row/2`) directly or nesting a `part`/`repeat` inside a `part` (`part.member`, `part.nested`): run `rendom scene split row --by anna` first, then edit `row_2.with.roof`.
- Leaving `self` out on any axis of a part (`size.twice`): every axis of a part must depend on `self` in at least one member.
