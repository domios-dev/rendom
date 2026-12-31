---
name: rendom
description: Drive the RENDOM offline Vulkan art-film engine from the CLI — check hardware, create and edit scenes by name with dry runs, check numbers and probes before rendering, and export stills or clips.
---

# RENDOM

Use this skill when creating, editing, inspecting, or rendering 3D scenes, stills, or short art-film clips with `rendom`.
Space is right-handed in metres (`[right, away, up]`, Z up, front `-Y`); time is 48,000 ticks/s.
Never guess commands, scene keys, materials, or error codes — ask `rendom help` and `rendom guide`.

## 1. First steps

1. Check GPU, driver, ffmpeg, free disk space, and Slang tools (`RENDOM_TOOLS` if not beside the binary; touches the card):
   `rendom doctor`
2. Read the walkthrough or one-screen manual:
   `rendom guide start`
   `rendom guide`
3. From an empty folder, create `scene.json` (includes `ground`, `sun`, `earth`, shot `s1`, and `clock.json`), add a 3D model, check it in numbers, and draw a still:
   `rendom scene new --name demo --by agent`
   `rendom model tree --kind spruce --seed 7 --height 11 --out meshes/spruce.glb`
   `rendom scene mesh add tree meshes/spruce.glb height=11 on=ground --by agent`
   `rendom probe tree --shot s1`
   `rendom frame --scene scene.json --at 0f --out out/still.png`

## 2. Order of work

1. **Clock (voice/beat sync):** import takes and bind strikes with `rendom clock import`, `rendom clock set`, and `rendom clock show`. Never type a time twice.
2. **Models first:** every solid is a 3D model with bevelled edges (`rendom model make`, `rendom model tree`, `rendom model land`, `rendom bake form`). Place objects by relations (`on`, `left_of`, `front_of`, `screen`) with `rendom scene add` or `rendom scene mesh add`.
3. **Numbers before pictures:** verify scale, contact, tables, and framing before rendering.
4. **Look and motion:** keep one `scene.json` from draft to final; compare with `rendom variant new` and `rendom compare`, inspect strips with `rendom sheet`, or scrub live with `rendom watch` / `rendom play`.
5. **Render and export:** fast preview `rendom render fast --video out/fast.mp4`, full-path draft `rendom render draft`, check `rendom film check`, encode `rendom export clip`, then `rendom render final`.

## 3. Ask numbers before pictures

- Rules, scale classes, stale tables: `rendom scene check`
- Scale beside a 1.75 m person: `rendom size sheet <name>`
- Camera wishes (`height`, `x`, `horizon_y`): `rendom camera solve`
- Framing and contact across a whole shot (defaults to persons and camera wishes; pass a name for others; reports the worst frame): `rendom probe <name> --shot s1`
- What hits one screen point: `rendom pick --at 0f --screen 50 50`
- Use pictures (`rendom frame`, `rendom sheet`, `rendom compare`) to judge beauty, light, motion, and mood.

## 4. Change by name with `--by` and `--dry-run`

- Inspect before editing: `rendom scene show`
- Every edit takes `--by NAME` (one revision) and accepts `--dry-run` (previews `changed`, `moved`, `cameras_moved`, `wishes_kept`, checks without writing):
  - Single key: `rendom scene set keep.size.z 18 --by agent --dry-run`
  - Scale (feet stay grounded): `rendom scene scale keep 1.2 --by agent --dry-run`
  - Batch edits as one revision: `rendom scene apply edits.txt --by agent --dry-run`
  - Revert: `rendom scene undo --by agent`
- Multi-agent safety: pass `--base-rev N`, reserve with `rendom scene hold`, freeze with `rendom scene lock`, inspect history with `rendom scene log` and `rendom scene diff`.

## 5. Reading `ok`, `next`, and `error`

- Operational commands print one JSON envelope line on stdout; progress goes to stderr. `rendom guide`, `rendom help`, and `rendom skill` print plain text unless `--json` is passed.
- Success: `{"ok": true, "command": "...", "data": {...}, "next": [...]}`
- Failure: `{"ok": false, "command": "...", "error": {"code": "...", "message": "...", "next": "..."}}` — read `error.next` first.
- Exit codes (`1` unused): `0` ok, `2` usage/flags (`cli.usage`), `3` missing file/name/time (`scene.missing`), `4` conflict (`scene.conflict`, `cli.exists`), `5` engine/GPU/shader/IO, `6` refused by check.

## 6. Where to look

- Search pages, commands, keys, errors: `rendom guide find <words>`
- Read a section or topic: `rendom guide <section>` or `rendom guide <topic>`
- Live binary lists: `rendom guide list` (`commands`, `materials`, `presets`, `pictures`, `operators`, `shapes`, `classes`, `qualities`, `errors`)
- Flags, defaults, examples, errors: `rendom help <command>` or `rendom <command> --help`
- Print or install this skill: `rendom skill` or `rendom skill install --to <folder>`

## 7. Traps

- **Bare seconds only:** use `--at 1.5`, `--at 24f`, or a strike name; never `--at 1.5s` (`clock.bad_time`).
- **Quality is a flag:** `clay`, `fast`, `draft`, `look`, `final` belong on the CLI, never in `scene.json`.
- **Define looks first:** set `looks.<name>.kind` before assigning `<obj>.look` (`look.not_described`).
- **No shell-mangled JSON:** avoid single-quoted JSON on Windows shells; use dotted paths in `rendom scene set` or a lines file with `rendom scene apply`.
- **Keep solids as models:** bake solid distance forms with `rendom bake form`; rebuild stale tables (`table.stale`) with `rendom table make`.
- **Compare cleanly:** use a fresh `--out` path or `rendom compare` instead of overwriting the before-image.
- **Shared GPU and speed:** pass `--mode gentle` to `rendom render draft` / `rendom render final`, and run `rendom speed` when a frame is slow.
