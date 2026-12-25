# Changing a Scene

Inspect and edit any object, group, look, part, or shot through commands that check before writing.

## Example

```sh
rendom scene new --name castle --by anna
rendom scene add keep class=tower size=[8,8,18] on=ground --by anna
rendom scene copy keep west left_of=keep gap=2 --by anna
rendom scene apply "scale keep 4/3 --axis z" "set west.size.z 12" --dry-run --by anna
rendom scene apply "scale keep 4/3 --axis z" "set west.size.z 12" --by anna
```

```json expect
{"ok": true, "command": "scene apply", "data": {"rev": 4, "check": {"failed": 0}, "noop": false}}
```

## Five values

- `scene show [NAME]`: prints every object's place and size, or the written keys of one object, group, shot, part, or look.
- `scene set PATH VALUE`: edits one key (`keep.size.z 32`, `looks.earth.values.roughness 0.3`, `s1.camera.vfov 30`, `tracks.lamp.glow [...]`); `null` removes a key.
- `scene scale NAME FACTOR`: enlarges a thing or group (`4/3` = one third larger); add `--axis z` for height only while feet stay grounded.
- `scene apply "CMD" ...`: commits several changes as one revision; `scene apply -` reads unquoted lines from stdin.
- `--dry-run`: shows `changed`, `moved`, `on_screen`, `cameras_moved`, `wishes_kept`, and `tables_old` without writing `scene.json`.

All values (`add`, `copy`, `rm`, `rename`, `move`, `swap`, `repeat`, `split`, `find`, `probe`, `pick`): `rendom help scene` and `rendom guide together`.

## Picture

Run `rendom guide changing --picture` to write `changing.png` from the example above (the raised 24 m keep with the shorter 12 m west tower beside it).

## Usual mistake

- Passing JSON with spaces on the command line in PowerShell (`cli.broken_json` or `scene.unknown_name`): pipe unquoted lines into `rendom scene apply -` or pass a file.
- Running the same `move`, `scale`, `swap`, or `apply` twice and getting `"noop": true`: add `--again` to apply the change a second time.
