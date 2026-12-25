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

- `<name>.size`: full `[right, away from the camera, up]` box metres (never half-sizes); may reference another object (`keep`, `keep-2`).
- `<name>.class`: real-world size class (`person`, `door`, `block`, `wall`, `tower`, `stage`, `free`) checking height and longest side.
- `<name>.size_reason`: required explanation for `class=free` or any size intentionally outside its class range (`size.outside_class`).
- `scene scale NAME FACTOR`: multiplies a thing or group (`4/3` larger; `--axis z` height only) while feet stay grounded.
- `groups[].scale` (default `1`): model-to-real ratio (`24` treats 1 scene metre as 24 real metres for class checks).

What is there already: `rendom scene show`. All 20 size classes: `rendom guide list classes` and `rendom help size sheet`.

## Picture

Run `rendom guide sizes --picture` to write `sizes.png` from the example above (the 2.1 m door beside a 1.75 m person).

## Usual mistake

- Picking a size outside its class range (`size.outside_class`, e.g. `tower` needs `8..160 m`): check `rendom guide list classes <name>` or set `size_reason`.
