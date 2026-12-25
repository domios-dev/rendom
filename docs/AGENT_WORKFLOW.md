# How an agent makes a film with RENDOM

You are an AI agent. You see numbers and still pictures, never the running film. This document is the way of work from the story to the final film. Read it and `docs/SCALE.md` as a whole before you start; together under 7000 words.

**State on 25 December 2026.** The program exists: what a command is called, how it is used and what it answers stands in `rendom guide` and `rendom help`, and only there. This document is the way of work and the reasons. **Still to come, and marked so below:** `rendom variant`, `sheet`, `compare`, `size sheet`, and `probe --picture`. A council of three models wrote it. What was tried in a small trial is marked **[tried]**. The evidence is in `docs/council-agent-workflow.md`, section 12 says what the contracts needed first.

## 1. Five rules

1. **One scene file** from the first draft to the final film. Never copy it, never patch it from a script, never write a second one "for the look".
2. **Numbers before pictures.** Place, size, contact and "in frame" are asked from `check` and `probe`. Pictures are for beauty, light and mood, and they are compared in pairs.
3. **Say what you want, not where it is.** "On the base, right of the hall", "castle 32 percent high". Coordinates are the way out, not the way in.
4. **Say in metres how large a thing is, and what it is.** See `docs/SCALE.md`.
5. **Never type a time twice.** Times live in `clock.json` and have names.

## 2. The way of work

| Step | What you do | Command |
|---|---|---|
| 1. Story and facts | write the lines, one id per line; check facts | (text) |
| 2. Voice | record one take per line with word times | (voice tool) |
| 3. Clock | read takes, set line starts, name the strikes | `rendom clock import`, `clock set a08 --start 39.4`, `clock set tower.hit --on ...`, `clock show` |
| 4. Scene | write objects, groups, shots; read the summary | `rendom scene new`, `scene check`, `scene show` |
| 5. Sizes | look at one scale sheet per main object | `rendom size sheet castle` (to come) |
| 6. Numbers | probe every main object over every shot | `rendom probe --shot model_shot` |
| 7. Moving draft | whole film, true times | `rendom render draft`, then `rendom film check` |
| 8. Council on the video | send clip and sheets; collect wishes | `rendom export clip`, `rendom sheet` (to come) |
| 9. Changes | by name, dry run first; variants for matters of taste | `rendom scene set`, `variant` (to come) |
| 10. Look stills | full size frames **from the same file** | `rendom frame --at light.on+0.5 --quality look` |
| 11. Final | all frames, resumed after a stop | `rendom render final`, `rendom film check` |
| 12. Cut and delivery | clip, sound, subtitles, export | Video Studio, section 9 |

After step 9 go back to 6. After step 10, a change of light or material is a change of the scene, so the draft has it too.

## 3. The scene text **[tried]**

JSON, one object per line. This is the full example: the opening shot of the castle film, 0.8 to 4.3 s. A film model on a table, a person beside it.

<!-- trial:scene -->
```json
{"schema": "rendom.scene/1", "name": "castle", "clock": "clock.json", "frame": [1080, 1920], "seed": 11,
 "objects": [
  {"name": "table", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1], "look": "charcoal"},
  {"name": "base", "class": "rock", "size": [15, 10, 2], "on": "table", "look": "wet_rock"},
  {"name": "west_tower", "class": "fantasy_tower", "size": [1.2, 1.2, 7], "on": "base", "inside": {"back": 1}, "look": "slate"},
  {"name": "hall", "class": "hall", "size": [5, 2, 2.2], "on": "base", "right_of": "west_tower", "inside": {"back": 1}, "look": "slate"},
  {"name": "main_tower", "class": "fantasy_tower", "size": [1.6, 1.6, 10], "on": "base", "right_of": "hall", "inside": {"back": 1}, "look": "slate"},
  {"name": "gate", "class": "gatehouse", "size": [2.2, 1.5, 1.8], "on": "base", "right_of": "main_tower", "inside": {"back": 1}, "look": "slate"},
  {"name": "lawn", "class": "lawn", "size": [4, 3, 0.05], "on": "base", "front_of": "hall", "gap": 1, "look": "turf"},
  {"name": "wall_front", "class": "wall", "size": ["lawn+0.3", 0.15, 0.3], "on": "base", "front_of": "lawn", "look": "honey"},
  {"name": "wall_back", "class": "wall", "size": ["lawn+0.3", 0.15, 0.3], "on": "base", "behind": "lawn", "look": "honey"},
  {"name": "wall_left", "class": "wall", "size": [0.15, "lawn", 0.3], "on": "base", "left_of": "lawn", "look": "honey"},
  {"name": "wall_right", "class": "wall", "size": [0.15, "lawn", 0.3], "on": "base", "right_of": "lawn", "look": "honey"},
  {"name": "person", "class": "person", "size": [0.5, 0.35, 1.75], "on": "table", "front_of": "base", "gap": 1.5, "screen": {"x": 82, "at": "light.on"}, "look": "dark_coat"}],
 "groups": [
  {"name": "castle", "members": ["west_tower", "hall", "main_tower", "gate"], "centre_x": "base"},
  {"name": "model", "members": ["base", "castle", "lawn", "wall_front", "wall_back", "wall_left", "wall_right"], "scale": 24}],
 "shots": [
  {"name": "model_shot", "from": "light.on", "to": "light.off",
   "camera": {"eye_z": 7, "vfov": 30, "want": {"castle": {"height": 32, "x": 40}, "horizon_y": 45}}}]}
```

**Objects.** `name`, `class` and `size` are required. A direction (x, y, z) may have one source; two are refused. If x or y has none, only that direction takes the middle of its neighbour, else of the thing it stands on. "Front" stays the -Y side, also when the camera walks round. z needs `on` or `at`.

| Key | Meaning |
|---|---|
| `on` | stands on the top of that thing. `lift`: metres above it |
| `left_of`, `right_of`, `front_of`, `behind` | beside that thing, faces touching. `gap`: metres between them |
| `align` | `{"back": "hall"}` same back face (also `front`, `left`, `right`); `{"x": "hall"}` same middle |
| `inside` | `{"back": 1}` one metre in from that edge of the thing it stands on |
| `screen` | `{"x": 82, "at": "light.on"}` x on the screen in points at that time. Solved once, then the thing stands still in the scene |
| `aside` | `[1, -2]` one metre to the right and two to the front of the place that the other keys give. It fixes nothing by itself |
| `at` | `[x, y]` or `[x, y, z]`, the plain middle. For the first object, or as a way out |
| `size` | numbers, or another object's measure on the same axis, plus or minus metres: `"lawn"`, `"lawn+0.3"`, `"hall-1"`. Nothing else, and no groups |
| `look` | name of a material. Materials and light are data of the same file; their form is not settled here |
| `yaw` | turn in degrees |

There is no "near" or "somewhere": the solver computes, it does not search. So it is fast and always gives the same result.

**Groups.** Give a name to things you will speak about together. A group name works wherever an object name works. `centre_x` moves the whole group over the middle of a thing. `scale`: see `docs/SCALE.md`. A group may contain a group.

**Pieces.** Stones, dust and sparks are never listed. The object says how it is built (`"build": {...}`, see `docs/references-particles.md`) and when it lands (`"land": "tower.hit"`). For check, probe and summary it stays one object.

**Time.** Where a time is wanted, write a strike name, with seconds added if needed (`"tower.hit+0.2"`), or plain seconds.

**Why JSON and not a program.** You may produce the text with Python. But the file that counts is the text, because `set`, `undo`, dry run and summary need names to hold on to.

### Where a film lives (design, added after the council, not tried)

```text
castle/            a folder of its own, outside the repository of the engine
  scene.json      the text you read and change: names, sizes, relations, parts, looks, light, shots
  clock.json      lines, words, strikes; the only file with times
  tables/         thousands of stones, one file for each object; made by a generator, never by hand
  shaders/        looks and distance fields of this film
  .scene.history/ revisions, written by the store
  out/            pictures, never in git
```

(`clock.json` is the time of a scene. A plain `time.json` with typed strikes is taken only where no `clock.json` lies beside the scene; if both do, the answer says which one was taken.)

**Names** of objects and groups have no dots, because a dot leads to a key: `person.screen.x`.

**Parts.** A thing used more than once stands once under `parts` in scene.json, so there is one file, one history and one undo:

```json
"parts": {"tower": {
  "with": {"roof": {"unit": "m", "range": [3, 12], "default": 7, "see": "how tall the pointed roof is"}},
  "objects": [
   {"name": "wall", "class": "tower", "size": ["self", "self", "self-$roof"], "look": "slate"},
   {"name": "roof", "class": "wall", "size": ["self", "self", "$roof"], "on": "wall", "look": "slate"}]}}
```

- An object uses it: `{"name": "west_tower", "class": "tower", "size": [10, 10, 41], "on": "rock", "part": "tower", "with": {"roof": 9}}`. Ten towers are ten short lines.
- **Measures come from the object's `size` only** (`self`). `with` holds what `size` cannot say. Nothing stands in two places.
- **`self`** is the box that this size gives; the members together fill it. A member that names no support stands on its floor, in the middle; `on`, `align` and `inside` may name `self`.
- **Each parameter is a knob** with range, default and one sentence; `$roof` in a member takes its value. The knob `seed` is special: left out, every copy gets its own stones; given, all copies share them.
- A change of the part changes all its uses, a parameter changes one. There are no parts inside parts.

**Repeats.** `"repeat": {"count": 6, "along": "x", "gap": 4}`, or as a ring `{"count": 6, "around": "rock", "radius": 20}`. One entry; the name then stands for the whole, like a group. The relations place the whole row. The first of a ring stands to the right of the middle, the others follow counterclockwise seen from above.

**Members** have a stroke in their name: `west_tower/roof`, `tower/3`. You can probe and find them, stand things beside them and point the camera at them. **You cannot change one alone.** Change the part or a parameter, or use `scene split`: first it makes an object of each copy, which still uses the part, then of each member. Opening a part does not change the picture; the first step keeps places and sizes, but stones without a seed of their own may take another pattern.

**Tables.** No list of stones stands in scene.json. The object says what makes its table, and the scene lists the tables that were made:

```json
"build": {"kind": "pieces", "table": {"made_by": {"script": "stones.py", "with": {"seed": 42}}}}

"tables": {
  "5b1f0c9e27aa4d10": {"file": "tables/tower_wall.3fa9c2e1.rtab", "digest": "3fa9c2e1..."}}
```

- The script lies in the folder of the film and holds `def table(size, seed): ...`, which gives the columns: `{"id": ("u32", [...]), "rest_place": ("vec3", [...]), ...}`. The size comes from the object. In a part write `"seed": "$seed"`; in a repeat without a part every copy gets its own `seed`.
- The list `tables` at the top of the scene is written by `table make`, one line for each table, found by the digest of script, parameters and size. Copies made from the same values share a line and a file. Only the script counts, not what it imports.

- Places in a table count from the middle of the object, unturned. So its stones and their starting places come along when the object is moved, turned, copied or swapped.
- The name of the file carries the digest of its content. Making a table anew writes a new file and a new revision; the old file stays. So undo finds the old stones.
- If script, parameters or the object's size have changed, `scene check` says `table.stale` and names the command that makes the table anew. If the content does not fit the name, it says `table.digest_mismatch`. The check itself runs nothing.

**Arranging.** Besides `set`, `add`, `rm` and `scale` (section 7):

| Command | Does |
|---|---|
| `rendom scene copy <name> <new> right_of=X gap=3` | a second one; its place in the same words as in the scene. Of a group everything inside is copied too, with the new name in front: `castle2_hall` |
| `rendom scene repeat <name> --count 6 --along x --gap 4` or `--around <name> --radius 20` | writes `repeat` |
| `rendom scene split <name>` | of a repeat: an object of each copy, which still uses the part; of an object with a part: ordinary objects of its members. `--all` does both at once |
| `rendom scene move <name> 0 1.5 0` | moves by metres; they stand after the name, because `--by` says in every command who makes the change. If a relation holds the thing, its `gap` or `lift` changes and the relation stays. If there is no number to change (`align`, `inside`, `screen`, the middle of a neighbour): `place.held`, with the key |
| `rendom scene swap <a> <b>` | the two exchange their places, and in the relations of all others the two names are exchanged. So the neighbours stay, apart from what differs in size |
| `rendom scene rename <name> <new>` | with everything that refers to it. The old seed is written down, so the stones stay the same. Shader files that use the name are listed first |
| `rendom scene lock <name>[.<key>] --why "owner approved"`, `scene unlock` | refuses every change of the thing, also when something below it would move it, and an undo that would change it. The reason stands in every refusal |
| `rendom scene apply <file>` | one change per line, in the words of these commands; one revision, all or none |
| `rendom scene find [--class tower] [--in-frame --at T] [--near X --within 5]` | names, not pictures |
| `rendom pick --at T --screen 47 31` | what is at this point of the picture: object, stone, look, distance |
| `rendom table make [<name>...]` | makes the tables anew that are out of date, as one revision. `--dry-run` shows the program it will start. If the script fails or its table does not pass the check, the scene stays as it was |
| `rendom table clean` | shows how much room old tables take, and with `--yes` removes those that no revision, no variant and no other text of the film speaks of. Without `--yes` it removes nothing |

To speak about many things with one word, add a group with `scene add`. All commands that change something need `--by <name>`, take `--dry-run`, `--base-rev` and `--expect-rev`, and answer with what changed and what moved because of it. All changes of the scene can be undone; a table that `table clean` has removed can only be made anew.

## 4. Who gives way

"Person at 82 percent" can be reached by moving the person or by turning the camera. The order is fixed:

1. things placed in the scene;
2. the camera, solved from wishes about those things;
3. things placed by `screen`, solved from the finished camera at **one** time.

If the camera wants a thing that is itself placed by the screen, that is a circle and is refused (`place.circle`).

After every change the answer says what you changed, **what moved because of it, and which cameras moved**. If a thing gets another size and a shot wishes its height in the picture, the camera takes the new size back; the answer says so (`wishes_kept`) with the command that changes the wish.

## 5. Camera by intent

```json
"camera": {"eye_z": 7, "vfov": 30, "want": {"castle": {"height": 32, "x": 40}, "horizon_y": 45}}
```

- `height` and `x` belong to the box round the thing as you see it on the screen: its height, its middle. `horizon_y` counts from the top.
- `eye_z` is the height of the camera in metres, `vfov` the vertical field of view. `round: 30` walks 30 degrees round the middle of the subject's footprint to the right, `-30` to the left. **[tried]**
- Wishes solved: distance, turn and tilt. No roll. Supported is one subject (thing or group) with these three wishes. The answer always carries asked and got for each wish; if one is missed by more than 0.1 point the command refuses. It never returns a "best effort" as if it were the answer.
- A moving camera is a list with times: `"camera": [{"at": "light.on", ...}, {"at": "light.on+2.4", "ease": "stop", ...}]`. The wishes hold **at these times**; between them the camera flies straight. Whether it looks calm if solved for every frame must be decided by rendering.
- Plain `pos`, `target`, `vfov` is allowed and is never touched by the solver.

`rendom camera solve <shot> [--at T]` shows the result without changing anything:

```json
{"ok": true, "command": "camera solve", "data": {"shot": "model_shot", "pos": [0, -56.22, 7], "target": [0.3, -46.23, 6.73], "vfov": 30,
 "wishes": [{"what": "castle.height", "asked": 32, "got": 32.0}, {"what": "castle.x", "asked": 40, "got": 40.0}, {"what": "horizon_y", "asked": 45, "got": 45.0}]}, "next": ["rendom probe --shot model_shot"]}
```

| Error | Next step in the answer |
|---|---|
| `camera.no_answer` | each wish with asked, got and missing; the commands that help were solved before: the largest height that holds, the key `horizon_y` removed, a wider `vfov` |
| `camera.too_many` | the list of wishes; keep three, or place one thing by `screen` |
| `place.circle` | the chain of names; "give person a place in the scene, or take it out of `want`" |

## 6. Probe: is it there, can it be seen **[tried without pictures]**

`rendom probe [name...] [--at T | --range A..B | --shot S]`; `--picture` is to come. Without names: every object with class `person` and every object or group the camera wants.

```json
{"ok": true, "command": "probe", "data": {"person": {"at": "light.on", "in_frame": "no", "inside_share": 0.0, "screen": {"x0": 106.1, "y0": 64.5, "x1": 109.9, "y1": 71.2},
 "stands_on": "table", "gap_m": 0.0, "size_m": [0.5, 0.35, 1.75], "as_high_as": {"main_tower": 0.175}, "why": "a person is always asked for", "why_this_frame": "the worst of the 84 frames of shot model_shot"}},
 "next": ["rendom scene set person.screen.x 82 --dry-run"]}
```

- `in_frame` is `yes`, `part`, `no`, or `unknown` when only the card knows the place. With `x1` over 100 the thing leaves to the right.
- **Over a range you get the worst time, and the first and last bad frame.** Never probe only the ends: in the castle draft the person was in frame at 0.8 s and at 3.2 s and outside from about 0.9 to 1.9 s.
- From boxes alone we only know `maybe_covered_by`: one can look through the gaps of a wall. True cover comes with `--picture` (to come).
- `--picture` (to come) draws one small frame and adds `covered`, `contrast` (brightness of the thing against the ring around it) and exposure. It needs the graphics card. Black on black is found only here. **The number from which contrast is too low is open; it must be set with rendered frames.**

| Error | Next step |
|---|---|
| `scene.unknown_name` | the nearest known names |
| `clock.unknown_strike` | list of strikes; `rendom clock show` |
| `probe.no_picture` (to come) | the card is busy or missing; the answer still has all numbers that need no picture |

## 7. The other commands

All commands follow the old `drop` CLI (`docs/references.md`, entry 15): `noun verb`, always JSON, one envelope `{ok, command, data, next}` or `{ok: false, error: {code, message, next}}`, no questions, same command twice changes nothing. Exit codes: 2 usage, 3 not found, 4 conflict, 5 engine, 6 refused by a check. Every changing command takes `--dry-run` and `--expect-rev N`.

**Several at once.** Every changing command needs `--by <name>` and refuses without it (`cli.no_name`). `--base-rev N` says on which revision a change was thought out: other keys go through, the same key gives `scene.conflict` with both values and the name. `scene hold` keeps a thing for one writer (`scene.held`), `scene lock` keeps it from everybody. An undo takes back what others did only with `--including <names>`.

**Said twice.** What sets a value is the same the second time. A step (`move`, `scale`, `swap`, `apply`, `undo` without a number) given twice in a row by the same name is answered with `"noop": true` and the revision it made; `--again` makes one more step.

**The check** runs before a change is written. It refuses what the change brings; faults that were there before are only named (`check.known_before`), so that a broken scene can be repaired step by step. An undo is never refused by the check. A change that makes a table old is written and says so (`tables_old`).

**Read**

| Command | Gives | Errors, next step |
|---|---|---|
| `rendom scene show [name] [--full]` | the summary: per object where, how large (scene and real), on what, on screen, when it moves; warnings. Under 60 lines for a film | `scene.unknown_name`: nearest names |
| `rendom scene check` | all failures of `docs/SCALE.md`, not only the first | exit 6, one next step per failure |
| `rendom scene log`, `scene diff A B` | revisions; changes in words | `scene.no_revision`: the last ten |

```json
{"ok": true, "command": "scene show", "data": {"rev": 12, "objects": [{"name": "main_tower", "class": "fantasy_tower", "at": [2, 3.2, 7], "size": [1.6, 1.6, 10], "real": [38.4, 38.4, 240], "on": "base", "screen": {"x0": 46.6, "y0": 29.0, "x1": 55.9, "y1": 60.9}}], "warnings": []}, "next": []}
```

**Change by name**

| Command | Does | Errors, next step |
|---|---|---|
| `rendom scene new <file>`, or `--name <film>` | takes over a scene text after all checks; or begins with a ground, a sun and one shot | `scene.unknown_key`: allowed keys |
| `rendom scene set <name>.<key> <value>` | one value, `null` takes the key away; several pairs in one call are one revision | `place.twice`: "x is fixed by right_of and at; remove one" |
| `rendom scene add <name> KEY=VALUE...` or `'<json>'`, `scene rm <name>` | `rm` is refused while others stand on the thing | `scene.in_use`: who uses it |
| `rendom scene scale <name> <factor>` | multiplies the **written** sizes once. No factor stays in the text | `size.outside_class` |
| `rendom scene undo [--to REV]` | makes a new revision equal to the old one | `scene.no_revision` |

```json
{"ok": true, "command": "scene set", "data": {"dry_run": true, "rev": 12, "changed": [{"what": "person.screen.x", "from": 108, "to": 82}],
 "moved": [{"name": "person", "screen_x": [108.0, 82.0], "because": "person.screen.x"}], "check": {"failed": 0}}, "next": ["rendom scene set person.screen.x 82 --by anna"]}
```

**Variants (to come).** `rendom variant new <name> --set K V ...` keeps only the differences to the scene, `variant sheet A B --at T` draws them side by side, `variant keep <name>` makes them one revision, `variant rm` drops them. If the scene has changed under a variant in the same key: `variant.conflict`, with both values.

```json
{"ok": true, "command": "variant new", "data": {"name": "person_left", "base_rev": 12, "differs": [{"what": "person.screen.x", "from": 82, "to": 72}]}, "next": ["rendom variant sheet scene person_left --at light.on"]}
```

**Look**

| Command | Gives | Errors, next step |
|---|---|---|
| `rendom frame --at T [--quality draft]` | one picture. Wish: under a second. A process that stays open will be needed; to be measured | `clock.outside`: length of the film |
| to come: `rendom sheet --every S`, `--strikes`, `--shot N`, `--at T1,T2` | contact sheet with time, frame and strike name on each picture; `--strikes` draws the frame before, at and after | `sheet.too_many`: the step that fits |
| to come: `rendom compare A B --at T` | A, B and the enlarged difference in one picture, with numbers. A and B are revisions, variants or qualities | `compare.size`: both are brought to the smaller size with `--fit` |
| to come: `rendom size sheet <name>` | see `docs/SCALE.md`, 5 | `size.missing` |

```json
{"ok": true, "command": "compare", "data": {"a": "rev 11", "b": "rev 12", "at": "light.on", "file": "out/compare_11_12.png", "mean_difference": 0.012, "largest_difference": {"value": 0.61, "screen": [82, 68], "object": "person"}}, "next": []}
```

**Whole film**

`rendom render clay|raw|draft|look|final [--range A..B]` draws the missing frames only. `rendom film check` reads the frames that exist: exposure, share of black, burnt out share, still stretches (start, end), jumps in brightness, missing or broken frames. The limits are open until the tower proof has given real frames.

```json
{"ok": false, "command": "film check", "error": {"code": "check.brightness_jump", "message": "brightness jumps by 0.31 at frame 104, no strike or cut there", "next": "look at frames 103 to 105; if wanted: rendom clock set light.off --at 104f"}}
```

(The numbers in this section's examples for `compare` and `film check` only show the form.)

## 8. The film clock **[tried]**

**Owner: `clock.json` beside the scene file. `rendom clock` is the only writer**, through the same store as the scene: names, revisions, conflicts, `rendom scene log --scene clock.json`. Neither studio can own it: Audio Studio counts in bars and beats and has no spoken words, Video Studio places clips. Everybody else reads it.

- Times are whole ticks, 48 000 per second (one sound sample). At 24 frames per second a frame is 2000 ticks; at 25, 30 and 60 it is whole too. For other rates calculate with the fraction and round up once. An event belongs to the first frame at or after it.
- A line has a start and its words **relative to the first spoken word**. `span` is the space the line needs: from the earlier of sound start and first word to the later of sound end and last letter.
- A strike has a name and is bound to words or is fixed. **Only the binding is stored, never the computed time**, so it cannot be stale.
- `sha256` pins the sound and its word times. Other bytes under the same name are refused. The approved mix is pinned in the same way: `"mix": {"file", "revision", "sha256"}`, absent until there is one.

Two of the twelve lines of the castle draft, from its real voice files (hash shortened):

```json
{"schema": "rendom.clock/1", "fps": [24, 1], "end": 3120000, "lines": [
 {"id": "a08", "text": "By film six, the story needs one tall tower. So two old ones come down.", "take": "a08_t1", "sha256": "dec9a3e846d3c230", "start": 1891200, "span": [-1920, 268800],
  "words": [["By", 0, 7680], ["film", 13440, 19200], ["six", 26880, 46080], ["the", 57600, 61440], ["story", 71040, 80640], ["needs", 84480, 96000], ["one", 103680, 111360], ["tall", 115200, 126720], ["tower", 130560, 149760], ["So", 172800, 184320], ["two", 195840, 203520], ["old", 207360, 215040], ["ones", 218880, 230400], ["come", 234240, 238080], ["down", 241920, 257280]]},
 {"id": "a09", "text": "By the last film, every trace of that real place was gone.", "take": "a09_t1", "sha256": "76337ecc1e2eaf3e", "start": 2184000, "span": [-1920, 188160],
  "words": [["By", 0, 3840], ["the", 7680, 11520], ["last", 19200, 26880], ["film", 30720, 42240], ["every", 65280, 76800], ["trace", 80640, 96000], ["of", 97920, 99840], ["that", 103680, 111360], ["real", 115200, 126720], ["place", 130560, 145920], ["was", 149760, 157440], ["gone", 161280, 176640]]}],
 "strikes": {"light.on": {"at": 38400}, "light.off": {"at": 206400},
  "tower.hit": {"line": "a08", "words": "tall tower", "edge": "start", "offset": 9600},
  "towers.fall": {"line": "a08", "words": "come down"}}}
```

`tower.hit` = 1 891 200 + 115 200 + 9 600 = 2 016 000 ticks = 42.000 s = frame 1008.

**A new take moves the picture.** Word times changed by hand, as if a new take had been recorded:

| New take of a08 | `tower.hit` | `towers.fall` | Line a09 |
|---|---|---|---|
| now | 42.000 s, frame 1008 | 44.280 s, frame 1063 | 45.500 s |
| "the story ..." comes 125 ms later | 42.125 s, frame 1011 | 44.405 s, frame 1066 | stays |
| 600 ms later | **refused**: runs 140 ms into a09 | | |
| the same with `--ripple` | 42.600 s, frame 1023 | 44.880 s, frame 1078 | 45.640 s, all later lines move by 140 ms |

Fixed strikes never move by themselves, also not with `--ripple`; the answer lists those which now stand elsewhere against their neighbours.
Found on the way: in the draft the tower strikes at 44.40 s, but "tall tower" is spoken at 41.80 s. The strike really sits on "come down" (44.28 s). A binding makes this visible.

| Command | Does | Errors, next step |
|---|---|---|
| `rendom clock import <lines.json> <takes>` | reads voice files and their letter times, writes lines and words | `clock.no_words`: the take without word times |
| `rendom clock set end 65` | the length of the film; makes the clock where there is none, with the strikes of a `time.json` | |
| `rendom clock set <strike> --on a08:"tall tower" [--edge end] [--nth 2] --add 0.2` or `--at 0.8` | one strike | `clock.words`: "found 0 times in a08", with the text of the line; found twice: use `--nth` |
| `rendom clock set a08 --start 39.4`, `rendom clock set mix <file>` | start of a line; the approved mix | `clock.overrun`: as below |
| `rendom clock retake a08 <take> [--ripple]` | new take; answers with old and new frame of every bound strike | `clock.overrun`: ms and line; `--ripple` or a shorter take |
| `rendom clock show` | all strikes in ticks, seconds, frames | `clock.changed_file`: the hash does not fit; `clock retake` |
| `rendom clock export srt` | subtitles from words | |

```json
{"ok": false, "command": "clock retake", "error": {"code": "clock.overrun", "message": "a08 runs 140 ms into a09", "next": "rendom clock retake --by anna a08 takes/a08_t2 --ripple --dry-run; or record a shorter take"}}
```

## 9. The studios

Checked on 24 December 2026 with `node <folder>/bin/aus.mjs` and `node <folder>/bin/vs.mjs`. Audio Studio: `--help`, `info`, `render`, `export` and `slice` with `--help`, `project ls`, `info --project crown-valley-score --json`. Video Studio: `--help`, `projects list`, and `audio`, `media`, `clip add`, `captions`, `slot take`, `format`, `frame`, `contact-sheet`, `render`, `lint` with `--help`. **No project was changed and the whole way was not run end to end.**

**Audio Studio gives sound, not times.** It mixes, and gives a mix and stems with revision, SHA-256 and 48 000 samples per second (`aus info --json`). It has no spoken word times and no export of film strikes. So the voice's own letter times go into `rendom clock import`, and sound effects are placed at the times `rendom clock show` prints. `aus render pin <rev> --by rendom` keeps a revision from being deleted.

**Video Studio takes the clip and finishes.** RENDOM does not repeat cutting, subtitles, overlays or platform formats.

1. `rendom export clip` writes a clip without sound, with a constant frame rate, and next to it `clip.json`: scene revision, clock revision, quality, first frame, number of frames, frame rate, size.
2. `vs format set --aspect 9:16 --fps 24`
3. `vs media import <clip.mp4> --kind video`, `vs clip add --track <id> --media <id> --start 0 --duration <frames / rate>`. Give the duration: with `--media` the clip otherwise gets a fixed short length. For a film cut in shots: `vs slot take add <shotId> --file <clip> --engine rendom`, then `vs slot take select <shotId> <takeId>`.
4. `vs audio link --app audio-studio --project <id> --pinned`. This pins the **latest** revision at that moment, not one you choose. Compare it with `mix` in `clock.json`; if it differs, import the WAV of the approved revision with `vs media import`.
5. `rendom clock export srt`, then `vs captions import <film.srt>`
6. `vs lint`, `vs render export --preset <p>`

A cut that changes times is first made in `clock.json`, then drawn again. Times moved only in Video Studio would no longer fit the picture. Both sides meet in files only; RENDOM never calls a studio by itself. Whether Video Studio reads a picture sequence was not tested; hence a clip.

## 10. Draft and final

**While a scene is built: `--quality clay`.** Forms, flat colours, one light, lines at the edges, points as dots; no materials, fog, shadows, lens or motion blur. It compiles nothing of the film but its distance function and its operators, bakes nothing, and takes an outdated bake as it is, with one line that says so. What clay shows is where things are, not how they look; that begins with the draft. `raw` stands between them: clay with the colours a look names in `bands`, from shadow to light, and the shadow of the key light. A look without bands gets three steps of its own colour. It compiles no surface of the film either.

`--quality draft|look|final` is an option of the command and is **not** in the scene file. Only this may differ:

1. picture size (540x960 or 1080x1920 and more);
2. samples per pixel, including those for motion blur and depth of field; the draft uses the first samples of the final;
3. passes at half size with upscaling, once `rendom compare` has shown on the same frame that it cannot be seen;
4. denoising;
5. file format and compression.

Everything else is the scene: objects, number and shape of stones, dust, camera, lens, times, light, fog, materials, bounces of light, tone, grain, random seed. If a full draft with all stones and all dust is too slow, that is a measurement to report, not a reason to leave out stones. `still.py` had finer stones, another camera and another person than `mock3.py`: two scenes, and what the council approved in one was not in the other.

## 11. How this was decided

By a council of three models with a small trial. Relations were not more often right than coordinates at the first try, but a change costs only 3 to 8 tokens each time, so they are the form of the scene text.
The trial, the objections, the wishes of the brief and what rendering still has to decide: `docs/council-agent-workflow.md`.

## 12. For the contracts

**Needed now.** Five small things, plain data. None needs a solver, and the tower can use fixed numbers for all of them.

1. **Name and id.** Every object and group has a stable name; every piece knows the id of its object. (Probe, masks and changes by name hold on to it.)
2. **Size.** Object: `size: [f32; 3]` in metres, `class`, optional `size_reason`; group: optional `scale`. Only carried, not yet checked.
3. **Time.** `Tick(i64)` at 48 000 per second, frame rate as a fraction, one function from frame to tick (rounds up) and one from tick to the first frame at or after it. A table of named strikes, name to tick. For the tower the ticks are typed in.
4. **State at a time.** One pure function `(scene, strikes, tick) -> FrameState`; `FrameState` holds the world box of every named object and the camera, and can be asked without a graphics card.
5. **Quality** is an own value given to the renderer beside the scene, with the five fields of section 10 and no others.

**With the CLI crate.** Relations and their solver; class table and `scene check`; `probe` without pictures; `camera solve`; revisions, dry run, undo, variants; `clock.json`, import, retake, export; scale sheet, sheets, `compare`; `clip.json`. The scene crate then produces the plain places of number 4 from the relations; the renderer sees no difference.

**After the tower.** `probe --picture` with cover and contrast (needs a mask layer by object id, so number 1); limits of `film check`; a process that stays open for frames under a second; `show` at another scale; camera solved per frame.

**The tower does not wait for any of this but the five.**
