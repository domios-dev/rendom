# Parts and Repeats

Build a multi-piece structure once as a `part`, place it many times with knobs, repeat it in rows or rings, and `split` copies when needed.

## Example

File `tower.txt`:

```text tower.txt
set looks.stone.preset wet_slate looks.roof.kind material.honey
set parts.tower {"with":{"roof":{"unit":"m","range":[2,12],"default":5,"see":"roof height"}},"objects":[{"name":"wall","class":"tower","size":["self-1","self-1","self-$roof"],"look":"stone"},{"name":"cap","class":"wall","size":["self","self","$roof"],"on":"wall","look":"roof"}]}
add main class=tower size=[10,10,22] on=ground part=tower with.roof=6
add row class=tower size=[8,8,15] on=ground behind=main gap=5 part=tower
set s1.camera {} s1.camera.eye_z 24 s1.camera.round 22 s1.camera.vfov 42 s1.camera.want.main.height 24 s1.camera.want.main.x 44
```

```sh gpu
rendom scene new --name parts_demo --by anna
rendom clock set end 2 --by anna
rendom scene apply tower.txt --by anna
rendom scene repeat row --count 3 --along x --gap 3 --by anna
rendom frame --scene scene.json --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `parts.<name>`: reusable template in `[right, away from the camera, up]` metres; at least one member per axis uses `self` (`part.box`).
- `<name>.part` & `<name>.with.<knob>`: instantiate a part (`part=tower with.roof=6`); omitted knobs use their default.
- `scene repeat`: `--count 3 --along x --gap 3` builds a row (`z` stacks up); `--around main --radius 24` builds a ring.
- `scene split NAME`: first split turns a repeat into separate objects (`row_1`, `row_2`); a second split opens the part.
- Member paths: reference parts or copies as `main/wall`, `row/2`, or `row/2_cap` in relations or `camera.want`.

What is there already: `rendom scene show`. All values: `rendom guide list presets`, `rendom help scene repeat`, `rendom help scene split`, `rendom guide tables`.

## Picture

Run `rendom guide parts --picture` to write `parts.png` from the example above (the main tower and all three repeated towers behind it).

## Usual mistake

- Editing one copy (`row/2`) directly (`part.member`): run `rendom scene split row --by anna` first, then edit `row_2.with.roof`.
