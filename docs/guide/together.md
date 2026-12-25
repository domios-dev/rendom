# Working Together in One Scene

Let several authors edit one scene safely with optimistic revisions, holds, locks, history, and undo.

## Example

```sh
rendom scene new --name shared --by anna
rendom scene add keep class=tower size=[8,8,18] on=ground --by anna
rendom scene set keep.size.z 24 --base-rev 2 --by anna
rendom scene set keep.yaw 25 --base-rev 2 --by ben
rendom scene log --since 2
```

```json expect
{"ok": true, "command": "scene log", "data": {"rev": 4, "revisions": [{"rev": 4, "by": "ben", "command": "set keep.yaw 25"}]}}
```

## Five values

- `--base-rev N` (default: latest): revision you read from `rendom scene show`; edits to **other** keys merge cleanly, while a clash on the same key refuses (`scene.conflict`); `--expect-rev N` refuses any change at all.
- `scene hold` / `release`: reserves an object or key (`keep.size`) for `--by NAME`, blocking others (`scene.held`) including indirect moves.
- `scene lock` / `unlock`: protects an approved object from everyone until unlocked.
- `scene log` / `diff`: lists revisions (`--since N`), authors, and commands, or compares two revisions (`scene diff 2 4`); works on `--scene clock.json` too.
- `scene undo`: reverts the last revision (`--to N` jumps to revision `N`) as a new revision so nothing is lost; pass `--including NAME` to undo another author's work (`scene.undo_others`) or `--again` to step further back.

What is there already (current `rev` and holds): `rendom scene show`. All values: `rendom help scene undo`, `rendom help scene hold`, `rendom guide errors`.

## Picture

Run `rendom guide together --picture` to write `together.png` from the example above (before/after comparison of revision 2 and revision 4 after anna's height change and ben's turn merged).

## Usual mistake

- Running `scene undo` over another author's revision without `--including` (`scene.undo_others`): inspect `rendom scene log` first, then pass `--including <name>`.
- Breaking `scene.json` by hand (`scene.invalid_json`): `rendom scene undo` restores the last good revision and keeps the broken text under `broken_text_kept_in`.
