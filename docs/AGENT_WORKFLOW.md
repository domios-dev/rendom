# How an agent makes a film with RENDOM

From the story to the final film: the order of work, the decisions, the traps. Commands, keys and errors stand in `rendom help` and `rendom guide` and are not repeated here. Sizes: `docs/SCALE.md`.
A short built-in agent skill is embedded in the binary: `rendom skill` prints it and `rendom skill install --to <folder>` installs it.

**Use the best sense you have.** If you can take in video and sound, judge the film as a film: `rendom render draft`, `rendom export clip`, watch it with its sound. If not, read the same clip as a series: `rendom sheet --strikes` and `--every`, and the times of the words. The way of work is the same for both; motion, rhythm and music are judged as directly as your model allows.

## 1. Rules

1. **Beautiful, quick to make, quick to draw.** Everything solid is a 3D model; see `AGENTS.md`.
2. **One scene file** from the first draft to the final film. No copy, no second one "for the look".
3. **Ask numbers first.** Place, size, contact and "in frame" come from `check` and `probe` in no time; look at pictures and clips for beauty, light, motion and mood, and compare in pairs.
4. **Say what you want, not where it is:** "right of the hall", "castle 32 percent high". Coordinates are the way out.
5. **Every thing has metres and a class.**
6. **No time is typed twice.** Times have names and live in `clock.json`.

## 2. The way of work

| Step | Command |
|---|---|
| Story, then voice: one take per line, with word times | text, voice tool |
| Clock: lines, strikes bound to words | `clock import`, `clock set`, `clock show` |
| Scene in clay, a window that follows each save | `scene new`, `scene add`, `rendom watch` |
| Sizes, and who is in the picture | `size sheet`, `scene check`, `probe --shot` |
| Whole film as a moving draft, with sound | `render draft`, `film check`, `export clip` |
| Judge it, collect wishes, change by name | `sheet`, `scene set --dry-run`, `variant`, `compare` |
| Bake what is solid; look at full size | `bake form`, `frame --quality look` |
| Final, cut, sound, subtitles | `render final`, section 9 |

Every change of light or material is a change of the scene, so the draft has it too. After a change: probe again.

## 3. The scene text

One object per line. The opening shot of a castle film: a film model on a table, a person beside it.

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

**Relations.** `on` (with `lift`), `left_of`, `right_of`, `front_of`, `behind` (with `gap`), `align`, `inside`, `aside`, `centre_x` for a group; `at` for plain coordinates; `screen` for a place in the picture at one time. Each direction may have one source, two are refused. "Front" is always -Y, wherever the camera stands. A size may refer to another thing: `"lawn+0.3"`. The solver computes and never searches: the same text gives the same places.

**Groups** are names for things you speak of together; they work wherever an object name works. **Names** have no dots.

**Pieces** (stones, leaves, dust) are never listed. The object says what makes its table (`"build": {"kind": "pieces", "table": {"made_by": ...}}`), `table make` writes it, the scene keeps file and digest. A table belongs to its object: moved, turned and copied with it. If script, values or size change, `scene check` says `table.stale`.

**Parts** are things used more than once. Measures come from the `size` of each use (`self`), `with` holds what a size cannot say:

```json
"parts": {"tower": {
  "with": {"roof": {"unit": "m", "range": [3, 12], "default": 7, "see": "how tall the pointed roof is"}},
  "objects": [
   {"name": "wall", "class": "tower", "size": ["self", "self", "self-$roof"], "look": "slate"},
   {"name": "roof", "class": "wall", "size": ["self", "self", "$roof"], "on": "wall", "look": "slate"}]}}
```

A use: `{"name": "west_tower", "class": "tower", "size": [10, 10, 41], "on": "rock", "part": "tower", "with": {"roof": 9}}`. A change of the part changes all uses; the knob `seed` gives each its own stones. `repeat` makes a row or a ring. Members are `west_tower/roof`, `tower/3`: they can be probed and pointed at, not changed alone; for that, `scene split`.

**The folder** of a film lies outside the engine: `scene.json`, `clock.json`, `tables/`, `meshes/`, `shaders/`, `out/` (never in git).

## 4. Who gives way

Things placed in the scene first; then the camera, solved from wishes about them; then things placed by `screen`, solved once from the finished camera, after which they stand still. A camera that wants a thing placed by the screen is a circle and is refused. Every answer says what moved because of your change, and which cameras.

## 5. Camera by intent

`"want": {"castle": {"height": 32, "x": 40}, "horizon_y": 45}`: percent of the picture, one subject, three wishes; `eye_z` in metres, `vfov`, `round` in degrees to walk round it. A wish missed by more than 0.1 point is refused, with the nearest that holds. A list with times moves the camera; the wishes hold at these times. Plain `pos` and `target` are never touched.

```json
{"ok": true, "command": "camera solve", "data": {"shot": "model_shot", "pos": [0, -56.22, 7], "target": [0.3, -46.23, 6.73], "vfov": 30,
 "wishes": [{"what": "castle.height", "asked": 32, "got": 32.0}, {"what": "castle.x", "asked": 40, "got": 40.0}, {"what": "horizon_y", "asked": 45, "got": 45.0}]}, "next": ["rendom probe --shot model_shot"]}
```

## 6. Probe

```json
{"ok": true, "command": "probe", "data": {"person": {"at": "light.on", "in_frame": "no", "inside_share": 0.0, "screen": {"x0": 106.1, "y0": 64.5, "x1": 109.9, "y1": 71.2},
 "stands_on": "table", "gap_m": 0.0, "size_m": [0.5, 0.35, 1.75], "as_high_as": {"main_tower": 0.175}, "why": "a person is always asked for", "why_this_frame": "the worst of the 84 frames of shot model_shot"}},
 "next": ["rendom scene set person.screen.x 82 --dry-run"]}
```

Over a shot it gives the **worst** moment and the first and last bad frame; never ask only the ends. Boxes know only `maybe_covered_by`; whether a thing is truly hidden or lost against its ground is for `pick`, a picture or the clip.

## 7. Changing

One envelope for every command: `{ok, command, data, next}`, or `error` with `code`, `message` and the command that helps. Every change needs `--by NAME`, can be tried with `--dry-run`, is one revision and can be undone. Several agents: `--base-rev` lets other keys pass and names a conflict on the same key; `scene hold` for a while, `scene lock` for good. The check refuses what your change breaks and only names what was broken before.

```json
{"ok": true, "command": "scene show", "data": {"rev": 12, "objects": [{"name": "main_tower", "class": "fantasy_tower", "at": [2, 3.2, 7], "size": [1.6, 1.6, 10], "real": [38.4, 38.4, 240], "on": "base", "screen": {"x0": 46.6, "y0": 29.0, "x1": 55.9, "y1": 60.9}}], "warnings": []}, "next": []}
```

```json
{"ok": true, "command": "scene set", "data": {"dry_run": true, "rev": 12, "changed": [{"what": "person.screen.x", "from": 108, "to": 82}],
 "moved": [{"name": "person", "screen_x": [108.0, 82.0], "because": "person.screen.x"}], "check": {"failed": 0}}, "next": ["rendom scene set person.screen.x 82 --by anna"]}
```

Matters of taste: `variant new`, `variant sheet`, `variant keep`. Many changes at once: `scene apply`.

## 8. The film clock

`clock.json` beside the scene, written only by `rendom clock`. 48,000 ticks a second. A line has a start and its words; a strike is bound to words or fixed. Only the binding is stored, so a strike cannot be stale. Take and mix are pinned by their digest.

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

`tower.hit` = 1,891,200 + 115,200 + 9,600 ticks = 42.000 s = frame 1008. A new take moves all that hangs on its words; if it runs into the next line it is refused, `--ripple` moves the later lines. Fixed strikes never move; the answer names those that now stand elsewhere against their neighbours.

```json
{"ok": false, "command": "clock retake", "error": {"code": "clock.overrun", "message": "a08 runs 140 ms into a09", "next": "rendom clock retake --by anna a08 takes/a08_t2 --ripple --dry-run; or record a shorter take"}}
```

If you can hear the music, bind strikes to what you hear and write down why; if not, take beats and word times from the audio tool.

## 9. Sound and cut

RENDOM gives a clip without sound and `clip.json` beside it (scene, clock, quality, frames, rate); the studios mix, cut, subtitle and deliver. Voice times go in by `clock import`, sound effects are placed at the times of `clock show`, subtitles come from `clock export srt`. Compare the revision of the mix with the one pinned in `clock.json`. A cut that changes times is made in the clock first and drawn again: moved only in the cutter, picture and scene no longer agree.

## 10. Qualities

`clay` and `raw` show at once where things are; `draft`, `look` and `final` how they look. The quality is an option of the command, never part of the scene, and only size, samples, denoising and file format may differ. Same stones, same dust, same camera, same light. If a full draft is too slow, `rendom speed` says why; leaving things out makes it another scene.
