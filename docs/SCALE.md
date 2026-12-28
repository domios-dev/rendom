# Sizes in RENDOM

## 1. Units

One unit is one metre. Z is up, X right in the picture, the camera looks towards +Y; "front" is -Y. `size` is the full `[width, depth, height]` of the box round a thing, as a tape would show it **in the scene**. Every object has a `size` and a `class`. A share of the picture is counted in **points** of its width or height; a thing made larger is a factor (`4/3`), never "10 percent".

## 2. Model and world

A model carries its scale on its group: `{"name": "model", "members": [...], "scale": 24}`, one metre in the scene for 24 real ones. The scale moves nothing, it feeds the check: **real size = size x scale**. The person beside the model is not in the group and is 1.75 m, always: never enlarge a person to make a model look small. One object has one scale. `rendom scene scale castle 4/3` is something else: the castle itself grows.

## 3. Classes

Real metres; height is z, side the longest of the three. The ranges are working values that catch a wrong factor, not research. The engine's table and this one are compared by a test.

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
| `air` (mist, cloud, smoke) | any | any | any |
| `free` | none | any | any, but needs `size_reason` |

`fantasy_tower` says openly that nobody could visit it. A thing of thousands of pieces is one object with one size.

## 4. What the check refuses

`rendom scene check` runs before every render and after every change, without the card.

| Code | Refuse or warn | When | What to do next |
|---|---|---|---|
| `size.missing` | refuse | no `size` or no `class`, or a size that is zero or less | give both; see the table above |
| `size.outside_class` | refuse | real size outside the range | correct `size` or `scale`, or write `"size_reason": "why"` at the object. The reason and the value stay in every summary |
| `size.scale_twice` | refuse | two scales on one object | remove one |
| `place.floating` | refuse | more than 1 cm between a thing and what it stands `on`, or less than half its foot on it | correct `lift`, `on` or the place; for a thing that hangs or flies write `"hangs": "why"` |
| `place.overlap` | refuse | two named things go more than 1 cm into each other | correct the gap; for things meant to go into each other write `"into": ["name"]`, a list of names |
| `block.too_large` | warn | in a wide shot a stone is wider than 1.5 percent of the frame | smaller stones, or accept it: in a near shot it is right |
| `scale.compare` | warn | no `person` or other known thing in the whole shot | add one, or accept it |

Boxes are compared, not stones: round and hollow things may overlap without touching, `into` is for that. `size_reason` and `hangs` are sentences for the next reader. In a move, start and end are checked.

## 5. The scale sheet

`rendom size sheet NAME`: front, side and top in one scale with a grid, measures in scene and real metres, a person of 1.75 m beside it (for a model also one of the model's world), and one stone beside a hand. The same facts come as JSON.

## 6. Grain and pattern

The pattern of stone or wood is measured in metres and belongs to the piece: `scene scale` enlarges the thing, not its grain.
