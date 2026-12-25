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

- `scene show [NAME]`: what is there already — lists objects, groups, looks, parts, and shots in `[right, away from the camera, up]` metres, or one item's written keys.
- `scene set PATH VALUE`: edits keys with dotted paths (`keep.size.z 24`, `keep.look slate`, `looks.slate.preset wet_slate`, `s1.camera.vfov 30`); `null` removes a key.
- `scene scale NAME FACTOR`: multiplies sizes (`4/3` = one third larger); add `--axis z` for height only (metres) while feet stay grounded.
- `scene apply`: runs several edits as one revision — pass quoted commands, a file (`rendom scene apply lines.txt --by anna`), or stdin (`rendom scene apply - --by anna`) with one unquoted verb line each (`set tracks.win.glow [...]`, no `scene` prefix).
- `--dry-run` (default off): previews without writing and omits empty keys; reports `changed`, `moved`, `on_screen`, `cameras_moved`, `wishes_kept` (wish camera backed up to keep screen height), and `tables_old` (run `rendom table make`).

All values (`add`, `copy`, `rm`, `rename`, `move`, `swap`, `repeat`, `split`, `find`, `probe`, `pick`): `rendom help scene` and `rendom guide together`.

## Picture

Run `rendom guide changing --picture` to write `changing.png` from the example above (the raised 24 m keep with the shorter 12 m west tower beside it).

## Usual mistake

- Putting JSON in single quotes on the command line (`cli.broken_json` in PowerShell): use dotted paths (`looks.slate.preset wet_slate`), or put unquoted lines in a file and run `rendom scene apply lines.txt --by anna`.
- Running the same `move`, `scale`, `swap`, or `apply` twice and getting `"noop": true`: add `--again` to apply the change a second time.
