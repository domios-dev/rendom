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
{"ok": true, "command": "scene log", "data": {"rev": 4, "revisions": [
  {"rev": 3, "by": "anna", "command": "set keep.size.z 24"},
  {"rev": 4, "by": "ben", "command": "set keep.yaw 25"}
]}}
```

## Five values

- `--base-rev N`: revision from `rendom scene show`; edits to other keys merge cleanly, same-key clashes refuse (`scene.conflict`).
- `scene hold` / `release`: reserves an object or key for `--by NAME`, blocking others (`scene.held`) including indirect moves.
- `scene lock` / `unlock`: protects an approved object from every author until unlocked.
- `scene log` / `diff`: lists revisions (`--since N`) or compares two (`scene diff 2 4`); works on `--scene clock.json` too.
- `scene undo`: reverts the last revision (`--to N` jumps back) as a new revision; `--including NAME` undoes another author (`scene.undo_others`).

What is there already (`rev`, `held`): `rendom scene show`. All flags (`--expect-rev`, `--again`): `rendom help scene undo` and `rendom help scene hold`.

## Picture

Run `rendom guide together --picture` to write `together.png` from the example above (before/after comparison of revision 2 and revision 4).

## Usual mistake

- Undoing another author's revision without `--including` (`scene.undo_others`), or breaking `scene.json` by hand (`scene.invalid_json`, recover via `scene undo`, `broken_text_kept_in`).
