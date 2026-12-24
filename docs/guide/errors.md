# Errors, Envelopes, and Exit Codes

Operational commands (`rendom frame`, `rendom render draft`, `rendom film check`, `rendom export clip`, `rendom job status`, `rendom doctor`) always print **one JSON envelope** on stdout.
Manual commands (`rendom`, `rendom guide`, `rendom help`, `--help`) print plain readable text by default and one JSON envelope when you pass `--json`. Nothing ever waits for stdin.

## Envelope shapes

Success (exit `0`):
```json
{"ok": true, "command": "frame", "data": { ... }, "next": []}
```

Failure (exit `2`..`6`):
```json
{"ok": false, "command": "frame", "error": {"code": "scene.missing", "message": "...", "next": "...", "file": "...", "line": 1, "more": []}}
```

- `code`: dotted lowercase identifier (e.g. `scene.unknown_key`, `clock.outside`, `scene.shot_overlap`).
- `message`: one sentence naming the bad value or symbol.
- `next`: actionable command or fix to try next.
- `file`, `line` (optional): exact file and 1-based line number for JSON or shader errors.
- `more` (optional): additional errors found in the same run.

## Exit codes

- `0`: success
- `2`: usage error (bad flags, missing required flag, unknown command)
- `3`: not found (missing file, unknown name, unknown strike, unknown topic/list, frame outside film)
- `4`: conflict (revision, lock, or concurrent job conflict)
- `5`: engine error (GPU, shader compile, ffmpeg, disk I/O)
- `6`: refused by a check (invalid scene value, overlapping shots, NaN/Inf pixel, brightness jump, wrong aspect ratio)

## Live examples

Missing scene file (exit `3`, never touches the GPU):

```sh fail=3
rendom frame --scene missing_scene.json --at 0f
```

```json expect
{"ok": false, "command": "frame", "error": {"code": "scene.missing"}}
```

Unknown guide topic with `--json` (exit `3`, suggests nearest topics):

```sh fail=3
rendom guide camra --json
```

```json expect
{"ok": false, "command": "guide", "error": {"code": "cli.unknown_topic"}}
```

## List all error codes from the binary

```sh
rendom guide list errors --json
```

```json expect
{"ok": true, "command": "guide list", "data": {"kind": "errors", "items": [{"code": "cli.usage"}]}}
```

Run `rendom guide list errors` (plain text) for one line per error code, or `rendom guide list errors <code_name>` for details.
