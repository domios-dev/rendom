# Errors, Envelopes, and Exit Codes

Read structured JSON answers, map exit codes `0` and `2..6` to causes, and look up any error code with `rendom guide list errors`.

## Example

```sh fail=3
rendom guide camra --json
```

```json expect
{"ok": false, "command": "guide", "error": {"code": "cli.unknown_topic"}}
```

## Five values

- `ok` & `command`: `true` returns `data` and `next`; `false` returns `error` (`code`, `message`, `next`, optional `file`, `line`, `more`).
- Exit `2` & `3` (`1` unused): `2` bad flags or command (`cli.usage`); `3` missing file, name, or time (`scene.missing`, `clock.outside`, `cli.unknown_topic`).
- Exit `4` (conflict): another author edited the same key (`scene.conflict`) or a render job already runs.
- Exit `5` (engine): GPU failure, shader compile error (`shader.compile`), ffmpeg, or disk I/O error.
- Exit `6` (refused by check): invalid value, held/locked item, overlapping shots (`scene.shot_overlap`), NaN pixel, or wrong aspect ratio.

Operational commands always emit JSON; `guide` and `help` print text unless `--json` is passed. All error codes: `rendom guide list errors` and `rendom guide list errors <code_or_command>`.

## Picture

Run `rendom guide errors --picture` to write `errors.png` from the example above (the JSON error envelope and exit-code card).

## Usual mistake

- Ignoring `error.next` or guessing an error code instead of running `rendom guide list errors <code_or_command>`.
