# Sizes, Units, and Size Classes

One unit is 1 metre. Every size is the full `[width, depth, height]`, never a half.

## Example: a door and a person beside it

```sh
rendom scene add door class=door size=[0.9,0.15,2.1] on=floor right_of=cube gap=0.5 look=stone --by anna
rendom scene add person class=person size=[0.5,0.35,1.75] on=floor right_of=door gap=0.3 look=warm --by anna
rendom scene set door.size.z 2.2 --by anna
```

```json expect
{"ok": true, "command": "scene set", "data": {"changed": [{"what": "door.size"}], "moved": [{"name": "door", "because": "door.size"}], "check": {"failed": 0}}}
```

## Size classes

`class` says what a thing is, and so how large it can be: `rendom guide list classes`, or `rendom guide list classes tower` for one.

```sh
rendom guide list classes --json
```

```json expect
{"ok": true, "command": "guide list", "data": {"kind": "classes", "items": [{"name": "person"}]}}
```

- The ranges are for the **real** height and the longest side in metres.
- A thing outside its range is refused (`size.outside_class`) by `rendom scene check`, by every command that changes the scene, and when a scene with relations is drawn. Only a scene in plain form is drawn without this check.
- If it shall be so: `rendom scene set tower.size_reason "ruin, only its foot stands" --by anna`.
- Class `free` allows any size and always needs `size_reason`.

## Larger and smaller

- `rendom scene scale castle 4/3 --by anna`: the thing, or all members of the group with their gaps, one third larger.
- If a shot wishes its height in the picture, the camera goes back and it looks as large as before. The answer says so and names the command that changes the wish: `rendom guide camera`.

## Models (`scale` of a group)

- A small model of something large has `scale` on its group: with `24`, one metre in the scene is 24 metres in truth. This moves and enlarges nothing; it says how large the things really are.
- `rendom scene add model members='["wall","roof"]' scale=24 --by anna`
- A person beside the model stays 1.75 m high, outside the group.

Next: `rendom guide places`, `rendom guide camera`.
