# Sizes and Classes

Declare real full-box dimensions in metres so checks catch wrong proportions and `size sheet` compares against a person.

## Example

```sh
rendom scene new --name size_demo --by anna
rendom scene add door class=door size=[0.9,0.2,2.1] on=ground --by anna
rendom scene add person class=person size=[0.5,0.35,1.75] on=ground right_of=door gap=0.4 --by anna
rendom size sheet door --out out/size_door.png
```

```json expect
{"ok": true, "command": "size sheet", "data": {"name": "door", "class": "door", "file": "out/size_door.png"}}
```

## Five values

- `size`: full `[width, depth, height]` along `[right, away from the camera, up]` in metres (never half-sizes); may reference another object (`keep`, `keep-2`).
- `class`: real-world category (`person`, `door`, `block`, `wall`, `hall`, `tower`, `rock`, `stage`, `free`) checking height and longest side.
- `size_reason` (default none): required explanation for `class=free` or any size intentionally outside its class range (`size.outside_class`).
- `scene scale NAME FACTOR`: multiplies a thing or group (`4/3` = one third larger; `--axis z` height only) while feet stay grounded.
- `groups[].scale` (default `1`): real-to-model ratio (`24` means 1 scene metre = 24 real metres for class checks without moving anything).

What is there already: `rendom scene show`. All 20 size classes: `rendom guide list classes` and `rendom help size sheet`.

## Picture

Run `rendom guide sizes --picture` to write `sizes.png` from the example above (the scale sheet showing the 2.1 m door beside a 1.75 m person).

## Usual mistake

- Writing a size outside its class range (`size.outside_class`, e.g. `tower` requires `8..160 m`): check `rendom guide list classes <name>` or set `size_reason`.
- Scaling a subject in a wish-camera shot and seeing no change on screen: the camera backed up (`wishes_kept`; see `rendom guide camera`).
