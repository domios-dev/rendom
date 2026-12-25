# Change a Scene by Commands

Never edit `scene.json` by hand. A command checks the change before writing, says what else moved, and can be taken back.

## Example: a small castle from one part

```sh
rendom scene new --name castle --scene castle.json --by anna
rendom scene set looks.stone '{"kind":"material.slate"}' parts.tower '{"with":{"roof":{"unit":"m","range":[3,12],"default":7,"see":"how tall the roof is"}},"objects":[{"name":"wall","class":"tower","size":["self-1","self-1","self-$roof"],"look":"stone"},{"name":"roof","class":"wall","size":["self","self","$roof"],"on":"wall","look":"stone"}]}' --scene castle.json --by anna
rendom scene add main class=tower size=[12,12,40] on=ground part=tower with.roof=12 --scene castle.json --by anna
rendom scene copy main west left_of=main gap=3 --scene castle.json --by anna
rendom scene set west.size [8,8,25] west.with.roof 5 --scene castle.json --by anna
rendom scene add back class=tower size=[6,6,30] behind=main gap=5 on=ground part=tower --scene castle.json --by anna
rendom scene repeat back --count 3 --along x --gap 8 --scene castle.json --by anna
rendom scene swap main west --scene castle.json --by anna
```

```json expect
{"ok": true, "command": "scene swap", "data": {"rev": 8, "changed": [{"what": "main.left_of"}], "moved": [{"name": "west", "because": "west.left_of", "place": [[0, 0, 0], [0, 0, 0]]}], "check": {"failed": 0}, "noop": false}, "next": ["rendom probe"]}
```

- `--scene` is `scene.json` where you stand. `--by` is your name, the same one each time.
- `changed`: what you wrote. `moved`: what moved because of it, with old and new. `on_screen`: stands still, but is elsewhere in the picture. `reached`: copies of a part that changed.
- `--dry-run` writes nothing; its `next` is the real command.

## Read

- `rendom scene show [NAME]`: all objects with place and size, looks, parts, shots; or one with its text.
- `rendom scene find --class tower` (also `--look`, `--group`, `--near NAME --within METRES`, `--in-frame --at T`).
- `rendom scene check`: all faults.
- `rendom probe [NAME...]`: is it in the picture, how large, does it float? `next` has the command that repairs it.
- `rendom pick --at 1.5 --screen 50 60`: what is there, 0 to 100 from the left and from the top.
- `rendom camera solve SHOT`: the camera and its wishes.

## Change

- `rendom scene set NAME.KEY VALUE [NAME.KEY VALUE...]`: one step for all. `person.screen.x 93`, `main.size.z 42`, `s1.camera.vfov 30`, `looks.stone.values.roughness 0.6`, `parts.tower.with.roof.default 9`. The value `null` takes a key away.
- `rendom scene move NAME X Y Z`: metres to the right, to the back, up.
- `rendom scene scale NAME 4/3`: a thing or a group as a whole; with `--axis z` only taller.
- A track of a look: `rendom scene set tracks.lamp.glow '[{"at":0,"value":1}]'`.
- `rendom scene add`, `copy`, `rm`, `rename`, `repeat`, `swap` as above.
- One copy, `back/2`, is not changed alone: change the part, a knob of its object, or `rendom scene split back`: then `back_2` is an object that still uses the part.
- `rendom scene apply "move main 0 2 0" "set west.size.z 30"`: one step, all or none.
- **If the shell eats your quotes or cuts JSON at spaces** (`cli.broken_json`), write the lines into a file: `rendom scene apply lines.txt`, or send them: `rendom scene apply -` reads what is piped in. Nothing is quoted there, in any shell: `set looks.stone {"kind": "material.slate"}`.

The same command twice changes nothing (`noop`). To really `move`, `scale`, `swap` or `apply` again, add `--again`.

`tables_old` in an answer: run `rendom table make`.

Next: `rendom guide parts`, `rendom guide together`, `rendom guide camera`.
