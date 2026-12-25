# Changing a Scene

Inspect and edit any object, group, look, part, or shot through commands that check before writing.

## Example

```sh gpu
rendom scene new --name castle --by anna
rendom clock set end 2 --by anna
rendom scene add keep class=tower size=[8,8,18] on=ground --by anna
rendom scene apply "copy keep west left_of=keep gap=2" "scale keep 4/3 --axis z" "set west.size.z 12" --by anna
rendom frame --scene scene.json --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `scene show [NAME]`: lists existing objects, groups, looks, parts, and shots in `[right, away from the camera, up]` metres.
- `scene set PATH VALUE`: edits dotted paths (`keep.size.z 24`, `keep.look slate`, `looks.slate.preset wet_slate`); `null` removes a key.
- `scene scale NAME FACTOR`: multiplies sizes (`4/3` larger; `--axis z` height only) while feet stay grounded.
- `scene apply`: runs several edits as one revision from quoted strings, a file (`lines.txt`), or stdin (`-`).
- `--dry-run` (default `off`): previews without writing; reports `changed`, `moved`, `on_screen`, `cameras_moved`, `wishes_kept`, `tables_old`, `noop`.

All commands (`add`, `copy`, `rm`, `rename`, `move`, `swap`, `repeat`, `split`, `--again`, `--group`, `--look`, `--scene`, `rev`, `reached`): `rendom help scene` and `rendom guide together`.

## Picture

Run `rendom guide changing --picture` to write `changing.png` from the example above (the raised 24 m keep beside the 12 m west tower).

## Usual mistake

- Putting single-quoted JSON on the command line (`cli.broken_json` in PowerShell): use dotted paths or `rendom scene apply lines.txt --by anna`.
