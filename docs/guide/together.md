# Several in One Scene

Every change has a name (`--by`) and a revision. A clash is refused, never decided silently.

## Say which revision you thought about

`rendom scene show` answers with `rev`. Give it back: `--base-rev 12`. If somebody has changed the **same** key since, you get `scene.conflict`; other keys go through, yours and theirs.

```sh fail=4
rendom scene new --name castle --scene castle.json --by anna
rendom scene add keep class=tower size=[12,12,40] on=ground --scene castle.json --by anna
rendom scene set keep.size [12,12,44] --base-rev 2 --scene castle.json --by anna
rendom scene set keep.yaw 10 --base-rev 2 --scene castle.json --by ben
rendom scene set keep.size [12,12,36] --base-rev 2 --scene castle.json --by ben
```

```json expect
{"ok": false, "command": "scene set", "error": {"code": "scene.conflict", "message": "keep.size: anna wrote [12,12,44] in revision 3, you want [12,12,36]", "next": "rendom scene log --since 2"}}
```

Look, decide, repeat with the revision that `next` names. `--expect-rev N` refuses if anything at all has changed.

## Hold what you work on

A held thing is neither changed nor moved by others, also not through its neighbour.

```sh fail=6
rendom scene hold cube --why "finding its place" --by anna
rendom scene set cube.yaw 20 --by ben
```

```json expect
{"ok": false, "command": "scene set", "error": {"code": "scene.held", "message": "cube is held by anna"}}
```

```sh
rendom scene hold cube --by anna
rendom scene release cube --by anna
```

```json expect
{"ok": true, "command": "scene release", "data": {"held": []}}
```

- One key only: `rendom scene hold cube.size --by anna`.
- `rendom scene lock cube --why "approved"` holds for everybody, until `rendom scene unlock cube`.

## Who did what

```sh
rendom scene set cube.yaw 20 --by anna
rendom scene set pillar.yaw 30 --by ben
rendom scene log --since 2
```

```json expect
{"ok": true, "command": "scene log", "data": {"rev": 3, "revisions": [{"rev": 3, "by": "ben", "command": "set pillar.yaw 30", "changed": ["changed pillar.yaw from 15 to 30"]}]}}
```

`rendom scene diff 1 3` compares two revisions.

## Go back

`rendom scene undo` takes back the last revision, `--to N` goes back to revision N. An undo is a new revision, so nothing is lost. What others did since goes only if you name them:

```sh
rendom scene set cube.yaw 20 --by anna
rendom scene set pillar.yaw 30 --by ben
rendom scene undo --to 1 --including ben --by anna
```

```json expect
{"ok": true, "command": "scene undo", "data": {"rev": 4, "changed": [{"what": "pillar.yaw"}]}}
```

Without `--including` the answer is `scene.undo_others`. A second `undo` right after the first does nothing; `--again` goes one more step back.

If the file was broken by hand (`scene.invalid_json`), `rendom scene undo` brings back the last good revision and keeps the broken text in a file that `broken_text_kept_in` names.

`clock.json` has the same names, log and undo: `rendom scene log --scene clock.json`.

Next: `rendom guide changing`, `rendom guide errors`.
