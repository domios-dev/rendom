# How an agent makes a film with RENDOM

You are an AI agent. You see numbers and still pictures, never the running film. This document is the way of work from the story to the final film. Read it and `docs/SCALE.md` as a whole before you start; together about 7500 words.

**State on 24 December 2026.** The commands below are a specification; the CLI does not exist yet. A council of three models wrote it. What was tried in a small trial is marked **[tried]**, the rest is a design. Section 11 has the evidence, section 12 what the contracts need now.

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
| 5. Sizes | look at one scale sheet per main object | `rendom size sheet castle` |
| 6. Numbers | probe every main object over every shot | `rendom probe --shot model_shot` |
| 7. Moving draft | whole film, true times | `rendom render draft`, then `rendom film check` |
| 8. Council on the video | send clip and sheets; collect wishes | `rendom export clip`, `rendom sheet` |
| 9. Changes | by name, dry run first; variants for matters of taste | `rendom scene set`, `variant` |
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
films/castle/
  scene.json      the text you read and change: names, sizes, relations, parts, looks, light, shots
  clock.json      lines, words, strikes; the only file with times
  tables/         thousands of stones, one file for each object; made by a generator, never by hand
  shaders/        looks and distance fields of this film
  .scene.history/ revisions, written by the store
  out/            pictures, never in git
```

(Until the tower proof is done, `films/tower/` still has a `time.json` with typed strikes. After it `clock.json` takes its place; it can hold fixed strikes too.)

**Names** of objects and groups have no dots, because a dot leads to a key: `person.screen.x`.

**Parts.** A thing used more than once stands once under `parts` in scene.json, so there is one file, one history and one undo:

```json
"parts": {"tower": {"with": {"windows": 30, "seed": 7}, "objects": [
  {"name": "wall", "class": "tower", "size": ["self", "self", "self-7"], "look": "slate"},
  {"name": "roof", "class": "tower", "size": ["self", "self", 7], "on": "wall", "look": "slate"}]}}
```

- An object uses it: `{"name": "west_tower", "class": "tower", "size": [10, 10, 41], "on": "rock", "part": "tower", "with": {"windows": 12}}`. Ten towers are ten short lines.
- **Measures come from the object's `size` only** (`self`). `with` holds what `size` cannot say. Nothing stands in two places.
- A change of the part changes all its uses, a parameter changes one. There are no parts inside parts.

**Repeats.** `"repeat": {"count": 6, "along": "x", "gap": 4}`, or as a ring `{"count": 6, "around": "rock", "radius": 20}`. One entry; the name then stands for the whole, like a group.

**Members** have a stroke in their name: `west_tower/roof`, `tower/3`. You can probe and find them, stand things beside them and point the camera at them. **You cannot change one alone.** Change the part or a parameter, or use `scene split`, which makes ordinary objects of them, once and for all, without changing the picture.

**Tables.** No list of stones stands in scene.json, only the file and what made it:

```json
"table": {"file": "tables/tower_wall.3fa9c2e1.json", "made_by": {"script": "layout.py", "with": {"seed": 42}}}
```

- Places in a table count from the middle of the object, unturned. So its stones and their starting places come along when the object is moved, turned, copied or swapped.
- The name of the file carries the digest of its content. Making a table anew writes a new file and a new revision; the old file stays. So undo finds the old stones.
- If script, parameters or the object's size have changed, `scene check` says `table.stale` and names the command that makes the table anew. If the content does not fit the name, it says `table.changed`. The check itself runs nothing.

**Arranging.** Besides `set`, `add`, `rm` and `scale` (section 7):

| Command | Does |
|---|---|
| `rendom scene copy <name> <new> --set right_of=X gap=3` | a second one; its place in the same words as in the scene. Of a group everything inside is copied too, with the new name in front: `castle2_hall` |
| `rendom scene repeat <name> --count 6 --along x --gap 4` or `--around <name> --radius 20` | writes `repeat` |
| `rendom scene split <name>` | makes ordinary objects of the members of a part or a repeat |
| `rendom scene move <name> --by 0 1.5 0` | moves by metres. If a relation holds the thing, its `gap` or `lift` changes and the relation stays. If there is no number to change (`align`, `inside`, `screen`, the middle of a neighbour): `place.held`, with the key |
| `rendom scene swap <a> <b>` | the two exchange their places, and in the relations of all others the two names are exchanged. So the neighbours stay, apart from what differs in size |
| `rendom scene rename <name> <new>` | with everything that refers to it. The old seed is written down, so the stones stay the same. Shader files that use the name are listed first |
| `rendom scene lock <name>[.<key>] --why "owner approved"`, `scene unlock` | refuses every change of the thing, also when something below it would move it, and an undo that would change it. The reason stands in every refusal |
| `rendom scene apply <file>` | one change per line, in the words of these commands; one revision, all or none |
| `rendom scene find [--class tower] [--in-frame --at T] [--near X --within 5]` | names, not pictures |
| `rendom pick --at T --screen 47 31` | what is at this point of the picture: object, stone, look, distance |
| `rendom table make <name>` | makes the table of an object anew |
| `rendom table clean` | shows how much room old tables take, and removes only those that no revision and no variant refers to. First with `--dry-run` |

To speak about many things with one word, add a group with `scene add`. All commands that change something take `--dry-run` and `--expect-rev` and answer with what changed and what moved because of it. All changes of the scene can be undone; a table that `table clean` has removed can only be made anew.

## 4. Who gives way

"Person at 82 percent" can be reached by moving the person or by turning the camera. The order is fixed:

1. things placed in the scene;
2. the camera, solved from wishes about those things;
3. things placed by `screen`, solved from the finished camera at **one** time.

If the camera wants a thing that is itself placed by the screen, that is a circle and is refused (`place.circle`).

After every change the answer says what you changed **and what moved because of it**. Read the second list.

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
| `camera.no_answer` | each wish with asked, got and missing; the wish that costs most is named: "drop castle.x or raise vfov to 38" |
| `camera.too_many` | the list of wishes; keep three, or place one thing by `screen` |
| `place.circle` | the chain of names; "give person a place in the scene, or take it out of `want`" |

## 6. Probe: is it there, can it be seen **[tried without pictures]**

`rendom probe [name...] [--at T | --range A..B | --shot S] [--picture]`. Without names: every object with class `person` and every object or group the camera wants.

```json
{"ok": true, "command": "probe", "data": {"person": {"at": "light.on", "in_frame": "no", "inside_share": 0.0, "screen": {"x0": 106.1, "y0": 64.5, "x1": 109.9, "y1": 71.2},
 "stands_on": "table", "gap_m": 0.0, "covered": null, "maybe_covered_by": [], "size_m": [0.5, 0.35, 1.75], "as_high_as": {"main_tower": 0.175}, "contrast": null, "null_because": "needs --picture"}},
 "next": ["rendom scene set person.screen.x 82 --dry-run"]}
```

- `in_frame` is `yes`, `part` or `no`. With `x1` over 100 the thing leaves to the right.
- **Over a range you get the worst time, and the first and last bad frame.** Never probe only the ends: in the castle draft the person was in frame at 0.8 s and at 3.2 s and outside from about 0.9 to 1.9 s.
- From boxes alone we only know `maybe_covered_by`: one can look through the gaps of a wall. True cover comes with `--picture`.
- `--picture` draws one small frame and adds `covered`, `contrast` (brightness of the thing against the ring around it) and exposure. It needs the graphics card. Black on black is found only here. **The number from which contrast is too low is open; it must be set with rendered frames.**

| Error | Next step |
|---|---|
| `scene.unknown_name` | the nearest known names |
| `clock.unknown_strike` | list of strikes; `rendom clock show` |
| `probe.no_picture` | the card is busy or missing; the answer still has all numbers that need no picture |

## 7. The other commands

All commands follow the old `drop` CLI (`docs/references.md`, entry 15): `noun verb`, always JSON, one envelope `{ok, command, data, next}` or `{ok: false, error: {code, message, next}}`, no questions, same command twice changes nothing. Exit codes: 2 usage, 3 not found, 4 conflict, 5 engine, 6 refused by a check. Every changing command takes `--dry-run` and `--expect-rev N`.

**Read**

| Command | Gives | Errors, next step |
|---|---|---|
| `rendom scene show [name] [--full]` | the summary: per object where, how large (scene and real), on what, on screen, when it moves; warnings. Under 60 lines for a film | `scene.unknown_name`: nearest names |
| `rendom scene check` | all failures of `docs/SCALE.md`, not only the first | exit 6, one next step per failure |
| `rendom scene log`, `scene diff A B` | revisions; changes in words | `scene.no_revision`: the last ten |

```json
{"ok": true, "command": "scene show", "data": {"rev": 12, "objects": [{"name": "main_tower", "class": "fantasy_tower", "at": [2, 3.2, 7], "size": [1.6, 1.6, 10], "real": [38.4, 38.4, 240], "on": "base", "screen": [46.6, 29.0, 55.9, 60.9], "moves": []}], "warnings": []}, "next": []}
```

**Change by name**

| Command | Does | Errors, next step |
|---|---|---|
| `rendom scene new <file>` | takes over a scene text after all checks | `scene.unknown_key`: allowed keys |
| `rendom scene set <name>.<key> <value>` | one value; several pairs in one call are one revision | `place.twice`: "x is fixed by right_of and at; remove one" |
| `rendom scene add '<json>'`, `scene rm <name>` | `rm` is refused while others stand on the thing | `scene.in_use`: who uses it |
| `rendom scene scale <name> <factor>` | multiplies the **written** sizes once. No factor stays in the text | `size.outside_class` |
| `rendom scene undo [--to REV]` | makes a new revision equal to the old one | `scene.no_revision` |

```json
{"ok": true, "command": "scene set", "data": {"dry_run": true, "rev": 12, "changed": [{"what": "person.screen.x", "from": 108, "to": 82}],
 "moved": [{"name": "person", "screen_x": [108.0, 82.0], "because": "person.screen"}], "check": {"failed": 0}}, "next": ["repeat without --dry-run"]}
```

**Variants.** `rendom variant new <name> --set K V ...` keeps only the differences to the scene, `variant sheet A B --at T` draws them side by side, `variant keep <name>` makes them one revision, `variant rm` drops them. If the scene has changed under a variant in the same key: `variant.conflict`, with both values.

```json
{"ok": true, "command": "variant new", "data": {"name": "person_left", "base_rev": 12, "differs": [{"what": "person.screen.x", "from": 82, "to": 72}]}, "next": ["rendom variant sheet scene person_left --at light.on"]}
```

**Look**

| Command | Gives | Errors, next step |
|---|---|---|
| `rendom frame --at T [--quality draft]` | one picture. Wish: under a second. A process that stays open will be needed; to be measured | `clock.outside`: length of the film |
| `rendom sheet --every S`, `--strikes`, `--shot N`, `--at T1,T2` | contact sheet with time, frame and strike name on each picture; `--strikes` draws the frame before, at and after | `sheet.too_many`: the step that fits |
| `rendom compare A B --at T` | A, B and the enlarged difference in one picture, with numbers. A and B are revisions, variants or qualities | `compare.size`: both are brought to the smaller size with `--fit` |
| `rendom size sheet <name>` | see `docs/SCALE.md`, 5 | `size.missing` |

```json
{"ok": true, "command": "compare", "data": {"a": "rev 11", "b": "rev 12", "at": "light.on", "file": "out/compare_11_12.png", "mean_difference": 0.012, "largest_difference": {"value": 0.61, "screen": [82, 68], "object": "person"}}, "next": []}
```

**Whole film**

`rendom render draft|look|final [--range A..B]` draws the missing frames only. `rendom film check` reads the frames that exist: exposure, share of black, burnt out share, still stretches (start, end), jumps in brightness, missing or broken frames. The limits are open until the tower proof has given real frames.

```json
{"ok": false, "command": "film check", "error": {"code": "film.jump", "message": "brightness jumps by 0.31 at frame 104, no strike there", "next": "rendom sheet --at 103f,104f,105f; if wanted: rendom clock set light.off --at 104f"}}
```

(The numbers in this section's examples for `compare` and `film check` only show the form.)

## 8. The film clock **[tried]**

**Owner: `clock.json` beside the scene file. `rendom clock` is the only writer.** Neither studio can own it: Audio Studio counts in bars and beats and has no spoken words, Video Studio places clips. Everybody else reads it.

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
| `rendom clock set <strike> --on a08:"tall tower" [--edge end] [--nth 2] --add 0.2` or `--at 0.8` | one strike | `clock.words`: "found 0 times in a08", with the text of the line; found twice: use `--nth` |
| `rendom clock set a08 --start 39.4`, `rendom clock set mix <file>` | start of a line; the approved mix | `clock.overrun`: as below |
| `rendom clock retake a08 <take> [--ripple]` | new take; answers with old and new frame of every bound strike | `clock.overrun`: ms and line; `--ripple` or a shorter take |
| `rendom clock show` | all strikes in ticks, seconds, frames | `clock.changed_file`: the hash does not fit; `clock retake` |
| `rendom clock export srt` | subtitles from words | |

```json
{"ok": false, "command": "clock retake", "error": {"code": "clock.overrun", "message": "a08 runs 140 ms into a09", "next": "rendom clock retake a08 takes/a08_t2 --ripple --dry-run"}}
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

`--quality draft|look|final` is an option of the command and is **not** in the scene file. Only this may differ:

1. picture size (540x960 or 1080x1920 and more);
2. samples per pixel, including those for motion blur and depth of field; the draft uses the first samples of the final;
3. passes at half size with upscaling, once `rendom compare` has shown on the same frame that it cannot be seen;
4. denoising;
5. file format and compression.

Everything else is the scene: objects, number and shape of stones, dust, camera, lens, times, light, fog, materials, bounces of light, tone, grain, random seed. If a full draft with all stones and all dust is too slow, that is a measurement to report, not a reason to leave out stones. `still.py` had finer stones, another camera and another person than `mock3.py`: two scenes, and what the council approved in one was not in the other.

## 11. How this was decided

Socrates (Opus 5.6, chair), Hypatia (Gemini Neon), Euler (Codex gpt-6.2-sol). Papers and trial: `C:/Developer/art-engine-refs/council/` (`r1-*`, `r2-*`, `trial/`).

**Trial.** The shot of section 3 as an order in words, written in three forms: `raw` (coordinates), `prog` (Python computing coordinates), `rel` (relations, solved). First tries by hand, checked by `trial/trial.py`: 71 checks of size, contact, overlap, place, person in frame and places on the screen; 72 for the last order.
Change 1: person from 82 to 72, castle 4/3 larger. Change 2: hall 1 m longer, camera walks 30 degrees round.
Each cell: failed checks at the first try / corrections needed / length in tokens (for a change: tokens changed).

| Form | Model | First order | Change 1 | Change 2 |
|---|---|---|---|---|
| raw | Opus | 2 / 1 / 607 | 0 / 0 / 35 | 2 / 2 / 10 |
| raw | Neon | 0 / 0 / 607 | 0 / 0 / 37 | 0 / 0 / 11 |
| raw | Codex | 0 / 0 / 607 | 0 / 0 / 35 | 0 / 0 / 10 |
| prog | Opus | 0 / 0 / 709 | 0 / 0 / 5 | 1 / 1 / 230 |
| prog | Neon | 0 / 0 / 1449 | 0 / 0 / 85 | 0 / 0 / 1073 |
| prog | Codex | 0 / 0 / 630 | 0 / 0 / 31 | 0 / 0 / 613 |
| rel | Opus | 0 / 0 / 759 | 0 / 0 / 8 | 0 / 0 / 7 |
| rel | Neon | 0 / 0 / 795 | 0 / 0 / 3 | 0 / 0 / 7 |
| rel | Codex | 0 / 0 / 835 | 0 / 0 / 8 | 0 / 0 / 7 |

**What it says, and what not.**
- **It does not show that relations are more often right.** All three of us had expected coordinates to fail, as in the papers. Two of three models wrote them without a fault, in raw even with the camera walked round. Relations are also longer than coordinates at the start, in all three.
- Relations win on **change**: 3 to 8 tokens each time. In raw, change 1 rewrote ten of twelve objects by hand. In raw, change 2 is short only because the model did the camera geometry in its head; Neon: "doing that across 17 moving shots is unsustainable". The programs had to grow a camera solver of their own.
- Limits: twelve boxes, one run per model, and the chair wrote grammar and checks. Euler's log shows that the files were written before the first run; for Hypatia we have only a report. A wrong class range of the chair's, for `hall`, was corrected for all.

**The documents were tried too.** Hypatia and Euler wrote a changed shot (lawn before the gate, camera 20 degrees to the left) from this text alone: 25 of 25 general checks at the first try, both. With the person moved to 108 the check printed `in_frame: person: screen box [106.1, 63.2, 109.9, 69.4]`, and both named the right repair, `rendom scene set person.screen.x 82`.

**What changed because of the council**

| Before | After | Because of |
|---|---|---|
| Socrates: size in real metres, scale divides | size in scene metres, scale only for the check | round 2, own second thought; Euler agreed |
| scale can never move anything | a shot can `show` a group at another scale | Hypatia: the film shows the same castle as a model and as a real place |
| Euler: a size outside its class only warns | refused without a reason | Socrates and Hypatia: the 8.2 m person stood in three drafts |
| Hypatia: fine stone detail may differ in the draft | same geometry | Socrates: that was the fault of `still.py` |
| Hypatia: the audio side owns the clock; Euler: computed times are stored | `rendom clock` writes, only bindings are stored | Euler: moving a line makes a stored time stale though the take's hash is the same |
| new take, later lines not thought of | overrun refused, `--ripple` | Socrates asked, Euler measured: only 0.28 to 0.77 s free between the lines |
| things placed by the screen follow the camera | solved at one time, then stand still | Hypatia |
| `covered_by` from boxes | `maybe_covered_by`; the truth needs a picture | Euler |
| relations had `shift` and a lasting `grow` | both gone; `scale` is a command; sizes may refer to others | trial: with `grow`, "one metre longer" had to be written as 0.75; `shift` undoes a contact silently |
| two keys for one direction: the later wins | refused | Euler |

**Objections.** In the last round Hypatia agreed to all sections. Euler objected to three: the camera's promise of one answer (5), `covered: 0.0` without a picture (6), no command for the start of a line and no pinned mix (8), and found three faults in the way to Video Studio (9). All are taken over above. None remains.

**The wishes of the brief (point 3) and where they are**

| Wish | Command |
|---|---|
| in frame, box on the screen, on the ground, size against another thing | `probe` |
| covered by what, contrast to the background | `probe --picture`; from boxes only a suspicion |
| camera by intent, kept over a time range | `camera` with `want`, section 5; between two times it is checked, not forced |
| sheets by time, strikes, shot | `sheet` |
| difference picture of two versions | `compare` |
| one frame at any time in under a second | `frame`; the time is a goal, it must be measured |
| exposure and black share, still stretches, jumps | `film check`; for one frame `probe --picture` |
| times from words, new take moves the picture | `clock` |
| change by name, undo, dry run | `scene set`, `scene undo`, `--dry-run` |
| variants side by side | `variant` |
| short text and summary | section 3, `scene show` |

**Open, to be decided by rendering:** lowest good contrast; limits of `film check`; whether half size can be seen; time of one frame; camera solved per frame or only at its keys; grain when a model is shown at 1:1; largest number of stones and dust in a draft.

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
