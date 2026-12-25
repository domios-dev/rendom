# Relations, Parts, and Repeats

Say where a thing stands, not which numbers that gives.

## Example: one tower, used three times

```json scene
{"schema": "rendom.scene/1", "name": "three_towers", "frame": [1080, 1920], "seed": 11,
 "parts": {"tower": {"with": {"roof": {"unit": "m", "range": [3, 12], "default": 7, "see": "how tall the roof is"}}, "objects": [
   {"name": "wall", "class": "tower", "size": ["self-1", "self-1", "self-$roof"], "look": "stone"},
   {"name": "roof", "class": "wall", "size": ["self", "self", "$roof"], "on": "wall", "look": "tile"}]}},
 "objects": [{"name": "ground", "class": "stage", "size": [300, 300, 1], "at": [0, 0, -0.5], "look": "stone"},
  {"name": "main", "class": "tower", "size": [12, 12, 40], "on": "ground", "part": "tower", "with": {"roof": 12}},
  {"name": "west", "class": "tower", "size": [8, 8, 25], "on": "ground", "left_of": "main", "gap": 3, "part": "tower"},
  {"name": "east", "class": "tower", "size": [8, 8, 25], "on": "ground", "right_of": "main", "gap": 3, "part": "tower"}],
 "looks": {"stone": {"kind": "material.slate"}, "tile": {"kind": "material.honey"}, "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "strength": 2.5}}},
 "shots": [{"name": "s1", "from": 0, "to": 2, "camera": {"eye_z": 12, "vfov": 34, "want": {"main": {"height": 40, "x": 50}}}}]}
```

The answer says what was solved: `"solved": {"objects": 7, "parts": 3, "repeats": 0, "tables": 0}`.

## Relations

- `on`: stands on that thing; `lift` adds metres. `left_of`, `right_of`, `front_of`, `behind`: beside it, `gap` metres away.
- `align`: `{"x": "main"}` same middle, `{"back": "main"}` same back face. `inside`: `{"left": 2}` two metres in from that edge of the thing it stands on.
- `aside`: `[1, -2]` metres to the right and to the back, added to the place that the other keys give.
- A direction that nothing fixes takes the middle of the neighbour. Two keys for one direction are refused (`place.twice`).
- A size may name another object: `"main"`, `"main-2"`.

## Parts and repeats

- `self` is the size that the object gives, `self/2` half of it; the members together must fill it (`part.box`), and on each axis one of them says `self`. A member without `on` stands on the floor of this box.
- `$roof` takes the value of a knob. Change the part, and all its uses change; change `with`, and one changes.
- `"repeat": {"count": 6, "along": "x", "gap": 4}` makes a row (`"z"`: a pile), `{"count": 6, "around": "main", "radius": 30}` a ring.
- A row stands with its middle where the relations put it; beside a neighbour it begins there. A ring begins on the right and goes counterclockwise, seen from above; its copies do not turn, all keep the `yaw` of the object.
- At once with the thing: `rendom scene add ring class=tower size=[10,10,24] on=ground part=tower repeat.count=4 repeat.around=main repeat.radius=28 --by anna`.
- Things may touch (`gap` 0); more than 1 cm into each other is refused, unless one says `"into": ["rock"]`: these it may cut.
- `rendom scene split ring` makes one object of each copy (`ring_1`), which still uses the part. A second split, of `ring_1`, opens the part.
- Names: `west/wall`, `tower/3`, `tower/3_wall`. Use them in relations and in `want`. One member alone cannot be changed without a split.

## Many stones, falling snow

- `rendom table make keep --builtin wall class=tower size=[6,6,12] on=ground behind=main gap=4 look=stone with.thick=1 with.teeth=1 --land 1.5 --scene scene.json --by anna`: a tower of stones that fly in and stand at 1.5 s. Also `round_wall`.
- `rendom table make snow --builtin scatter size=[9,4,14] on=ground front_of=main look=stone with.count=200 --fall 1 --scene scene.json --by anna`
- Again with other knobs (`rendom guide list tables wall`) it makes the stones anew.
- `--builtin window_frame` makes a pointed window of single stones. `"shapes": [{"stone": "corbel"}]` in a `build` gives stones for its column `shape`: `rendom guide list stones`.

## Tables that a script makes

- `"build": {"kind": "pieces", "table": {"made_by": {"script": "stones.py", "with": {"seed": 1}}}}`
- `stones.py` lies beside the scene and has `def table(size, seed):`, which returns `{"id": ("u32", [1]), "rest_place": ("vec3", [[0, 0, 0]]), "full_size": ("vec3", [[1, 1, 1]])}`.
- `rendom table make --scene scene.json` runs it. After a change of script, values or size every command refuses the old stones (`table.stale`) and names the command to run.
- Old files stay, so an undo finds them. `rendom table clean --scene scene.json` shows what nothing uses any more.

Next: `rendom guide changing`, `rendom guide camera`, `rendom guide sizes`.
