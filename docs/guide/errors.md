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

- `ok` & `command`: `true` carries `data` and `next`; `false` carries `error` (`code`, `message`, `next`, optional `file`, `line`, `more`).
- Exit `2` (usage) & `3` (not found): `2` = bad flags or unknown command (`cli.usage`); `3` = missing file, unknown name/strike/topic, or frame outside film (`scene.missing`, `clock.outside`, `cli.unknown_topic`).
- Exit `4` (conflict): another author edited the same key (`scene.conflict`) or a render job is already running.
- Exit `5` (engine): GPU error, shader compile (`shader.compile`), ffmpeg, or disk I/O failure.
- Exit `6` (refused by check): invalid scene value, held or locked item, overlapping shots (`scene.shot_overlap`), NaN pixel, or wrong aspect ratio (`--json` adds envelopes to `guide` and `help`, default plain text).

All values (every error code by command): `rendom guide list errors` and `rendom guide list errors <code_or_command>`.

## Picture

Run `rendom guide errors --picture` to write `errors.png` from the example above (the JSON error envelope and exit-code card produced by running the failing command).

## Usual mistake

- Ignoring `error.next` or parsing `rendom guide` output as JSON without `--json`: operational commands always emit one JSON line; manual commands print text unless `--json` is passed.
- Guessing what an error code means instead of running `rendom guide list errors <code_or_command>`.
