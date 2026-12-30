# Examples

Small scenes that show one ability of the engine. Each is a generator and a few shaders, no more than some 50 kB; what it writes (scenes, tables, pictures) stays out of git.

| Folder | Shows |
|---|---|
| `hardcase` | the limits: 100,000 flying stones and 2,000,000 lit grains around a tower |
| `pile` | a baked fall: a tower in mortar is blown at one foot, leans, breaks into lumps and lies in a pile |
| `stones` | bodies of a mason: corbels, voussoirs, slates, mortar |
| `meadow` | copies: 5,000 tufts from three models, no two alike |
| `meshes` | triangles from .glb files: a dead tree, a hut with wires, broken stones as copies, an urn of 170,000 triangles |
| `shapes` | a town of 60 towers, rocks, arches, columns and domes by name, without a shader; also as 1 or 300, moving, or all in one distance function to compare times |
| `operators` | a wall that breaks, glows, flows round a ball and gathers on it: scatter, break, follow, attract, and an operator and a look of its own |
| `desert` | ready settings: desert evening with procedural dunes, wind, crest sand ribbons, low raking sun, and gouache look |
| `island` | ready settings: backlit rock island over calm water with dark near crags, one crimson accent, and gouache look |
| `watercolour` | drawing on the models: a baked column in pencil, then red, blue and ochre watercolour that runs down the flutes and mixes; one shader, one command |

Films and projects do not belong in this repository, nor do their tables, letters or drawings. They live in a folder of their own and call the program `rendom`. Scenes that tests need are in `tests/fixtures`.
