# Sizes in RENDOM

Read this with `docs/AGENT_WORKFLOW.md` before you start a film. It says how large things are, how a model beside a person is written, and what the check refuses.

## 1. Units

- One unit is one metre. Z is up, X is right in the picture, the camera looks towards +Y. "Front" is the side towards the camera (-Y).
- `size` is the full width, depth and height `[x, y, z]` of the box around the thing, not half of it.
- Every size, gap and place in the scene text is what a tape measure would show **in the scene**. There is no second unit.
- Every object has a `size` and a `class`. The class says what it is compared with.
- "10 percent" in an order is not clear. In the scene text a share of the frame is always a **point** of frame width (x) or frame height (y, height). A thing made larger is a factor: `4/3`.

## 2. Model and world

A model carries its scale on its group: `{"name": "model", "members": [...], "scale": 24}`. It means: 1 metre in the scene stands for 24 metres of the real thing (1:24).

- The scale moves nothing. It is used for the check: **real size = size x scale**. A tower 7 m high in the model stands for 168 m.
- A person beside the model is not in that group. The person is 1.75 m, always. **Never enlarge a person to make a model look small.**
- One object has one scale. A second one from another group is refused.
- To show the same castle as a model in one shot and as a real place in the next, the shot says `"show": {"model": 1}`: the group is shown at 1:1, here 24 times larger. All its sizes and gaps grow with it, its real size stays the same, the class check does not change. (Designed, not tried in the trial.)
- `rendom scene scale castle 4/3` is something else: the castle itself becomes larger, and the class check runs again.

**Why this rule is here.** The castle draft (`mock3.py`) had one hidden number for all this. It says "70 m = 15 m" (1:4.7), the film's facts say 1:24, and the person was made 8.2 m high to fit. With `size` and `class` that person is refused at once. And with 1:24 the group of buildings, 71 m wide in the script, would be a model of 3 m, not of 15 m. Nobody saw it in three drafts.

## 3. Reference sizes and classes

Height is z, side is the longest of the three. Real metres. The first block holds things to compare with. **The ranges are working values, chosen by the council so that a wrong factor (x 2.5 and more) is caught in small things and a wrong scale in large ones. They are not research.** Change them here and in the engine's class table together.

| Class | Typical | Height allowed | Side allowed |
|---|---|---|---|
| `person` | 1.75 high | 1.45 to 2.05 | same as height |
| `child` | 1.25 high | 0.8 to 1.5 | same as height |
| `door` | 2.1 high, 0.9 wide | 1.9 to 3 | up to 3 |
| `gate_door` | 4 high | 2.5 to 8 | up to 8 |
| `step` | 0.17 high, 0.28 deep | 0.12 to 0.22 | 0.2 to 20 |
| `table_top`, furniture | 0.75 high | 0.3 to 2.5 | 0.3 to 6 |
| `broom` | 1.6 long | any | 1 to 2.2 |
| `window` | 1.7 high | 0.4 to 12 | up to 12 |
| `block` (one stone) | 0.4 high, 0.8 long | 0.1 to 1.5 | 0.15 to 3 |
| `wall` | 7 high | 0.5 to 15 | 1 to 400 |
| `hall` | 20 high, 40 long | 6 to 80 | 10 to 200 |
| `tower` | 30 high | 8 to 160 | same as height |
| `fantasy_tower` | 170 high | 20 to 350 | same as height |
| `gatehouse` | 20 high | 6 to 60 | 6 to 80 |
| `bridge` | 40 long | 1 to 80 | 3 to 600 |
| `lawn` | 30 long | 0 to 2 | 3 to 300 |
| `tree` | 15 high | 1 to 60 | same as height |
| `rock` | 50 high | 1 to 400 | 2 to 2000 |
| `stage` (table, floor, water) | flat | 0 to 1 | 1 to 5000 |
| `free` | none | any | any, but needs `size_reason` |

- `fantasy_tower` exists because the trial's castle, taken as 1:24, has a tower of 240 m. That is not a building one can visit. The class says so openly.
- A thing of thousands of pieces is one object with one size. Its stones get one `block` size with a spread, not one entry each.

## 4. What the check does

`rendom scene check` runs before every render and after every change. It needs no graphics card.

| Code | Refuse or warn | When | What to do next |
|---|---|---|---|
| `size.missing` | refuse | no `size` or no `class`, or a size that is zero or less | give both; see the table above |
| `size.outside_class` | refuse | real size outside the range | correct `size` or `scale`, or write `"size_reason": "why"` at the object. The reason and the value stay in every summary |
| `size.scale_twice` | refuse | two scales on one object | remove one |
| `place.floating` | refuse | more than 1 cm between a thing and what it stands `on`, or less than half its foot on it | correct `lift`, `on` or the place; for a thing that hangs or flies write `"hangs": "why"` |
| `place.overlap` | refuse | two named things go more than 1 cm into each other | correct the gap; for things meant to go into each other write `"into": ["name"]`, a list of names |
| `block.too_large` | warn | in a wide shot a stone is wider than 1.5 percent of the frame | smaller stones, or accept it: in a near shot it is right |
| `scale.compare` | warn | no `person` or other known thing in the whole shot | add one, or accept it |

- The checks use the box around each **named** thing, turned with it. They do not look at single stones. Round and hollow things can overlap as boxes without touching; that is what `into` is for.
- `size_reason` and `hangs` are sentences for the next reader, not switches. An empty one is refused.
- A piece in flight is not floating. During a move the checks run at its start and at its end.

**Block width, an example.** A stone 1.75 m long, seen with the draft's lens (34 mm on a 36 mm high frame): from 205 m the frame is 122 m wide, the stone is 1.4 percent, good. From 63 m the frame is 37.5 m wide, the stone is 4.7 percent, a warning. In the near lawn shot that may be what we want; hence only a warning.

## 5. The scale sheet

`rendom size sheet <name>` draws one picture and prints the same facts as JSON. It holds:

1. front, side and top, without perspective, all three in the same scale, with a grid (1 m, 10 m or 100 m, written on it);
2. measuring lines with numbers for width, depth and height, as scene size and as real size;
3. the person, 1.75 m, standing beside the object twice when the object is a model: once as the real person beside the model, once as a person of the model's world (1.75 / 24 = 0.07 m);
4. one line of text: name, class, allowed range, scale, "as high as N persons";
5. for things made of stones: one stone drawn beside a hand's width of 0.1 m, and its size.

Grid and numbers must be in the picture. In a published test, models placed things worse when such marks were left out (LayoutVLM, see `docs/references.md`, part 4).

## 6. Grain and pattern

The pattern of stone or wood is measured in metres and belongs to the piece (`docs/BRIEF.md`, material patterns). `rendom scene scale` enlarges a thing, not its grain. `show` changes the scale of the whole group in the picture, so its grain grows with it. How this looks must be decided by rendering.
