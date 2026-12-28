# Which Way to Make a Model

**Choose the starting way by form, and always finish hero models in the workshop.**
No generator reaches a finished near-camera prop on its own: across two blind critic rounds on twelve objects, raw outputs topped out at 5 to 7 out of 10 near by. Every way ends with checking, unwrapping, maps, and targeted workshop repair.

## The rule (validated on 10 measured things + 2 blind unseen tests)

1. **Straight, bevelled, or turned form** -> **Parts** (`rendom model make`), plus painted/picture surface (**Mixed**) near by. Plain painted furniture hits 7/10 near as-is; machined brass/wood props take seconds and edit parametrically in `< 0.2 s`.
2. **Carved, creased, organic, weathered, or living form** -> **Pictures** (turnaround or reference -> external neural mesh -> workshop clean, `model unwrap`, `model maps`, `model paint`). For carved bas-reliefs and ornamental stonework: one front picture -> tangent-space normal (X-flipped to OpenGL) -> height relief mesh.
3. **Living thing that moves** -> **Mixed**: pictures for hero form and coat, joined to a skeleton spec for bones, separate eyes, and animation clips.
4. **Branching or strewn plants** (trees, ferns, moss, grass, ivy, flowers) -> **Procedural structure + one botanical sheet**: code for trunk, branches, rosettes, or hugging cushions, paired with one flat-lit `#00FF00` sheet cut cleanly (zero halo, X-flipped normals, translucency, matching seamless bark/cushion) copied onto outer shoots or hollows.
5. **Ground and mountains** -> **Procedural** for soft or regular terrain (dunes, basalt); **public-domain elevation data (DEM)** for believable mountains, with near rock meshes from pictures instanced into the walls.
6. **Air, fog, smoke, water surface, melting forms** -> **Live shader function**. Every solid thing is a **baked mesh** (faster from a single rock onward and 3x–15x faster in groups).
7. **Formula baked once** (`rendom bake form`) -> loses near the camera to parts and pictures and resists proportion edits; keep it only for rough volume drafts.

**What the rule does not promise:** near the camera, no generator replaces hand repair. Common repairs found by blind critics were ground contact, pinched ankle/limb folds, open split interiors, branch collars, and flat fill leaking onto bark tiles.

---

## Measured table: which way for which thing

Blind critic scores are **far (~200 px) / middle / near (native)** out of 10, judged under identical camera and light without knowing the method. One-time ML pipeline load (~180–270 s) is amortized once per batch.

| Thing | Far winner | Middle winner | Near winner (critic F/M/N) | Turns | Build time | Triangles | 1-change editability | What goes wrong / hand-off |
|---|---|---|---|---:|---:|---:|---|---|
| **Wooden stool** | Formula (8) / Parts (7) | Parts / Formula (7) | **Parts** (7/7/7) | 1–2 | 0.2 s | 1.9k | **0.2 s** exact leg +20% | Plain painted furniture works as-is; pictures tore at peg holes (6/4/2); formula failed `model light` after edit. |
| **Brass pocket watch** *(unseen test 1)* | **Mixed Parts+dial** (8.5) | **Mixed Parts+dial** (8) | **Mixed Parts+dial** (8.5/8/7) | 2 | 1.2 s | 1.9k | **0.14 s** thicker case + larger bow | **Predicted winner confirmed.** Pictures turned glass crystal into an opaque dome erasing the dial (5/4/3). |
| **Stone vase w/ relief** | **Pictures** (8) | **Pictures** (7) | **Pictures** (8/7/5) or **Mixed** (turned body + picture relief) | 2–3 | 93 s warm / 33 s relief | 9k–14k | Turned body `< 0.2 s`; picture mesh scale/repaint `< 1.4 s` | Raw pictures melted fine figures near by; **1 front picture -> X-flipped normal -> `model relief --from-normal` (33 s)** decisively beats posed-body relief (1.3 s) by eye for carved sculpture. |
| **Old leather boot** | **Pictures** (7) | **Pictures** (6) | **Pictures** (7/6/5) | 3 | 37 s warm + 12 s maps | 10k | Repaint/scale `1.3 s`; proportion change needs re-gen | Needs ankle fold and cuff rim thickness repair near by; formula (4/3/2) and mixed (4.5/4/3) lose crease realism. |
| **Corinthian capital** | **Mixed** (parts + 16x leaf) | **Mixed** | **Mixed** (turned bell + 1 picture leaf x16) | 2–3 | 34 s (1 leaf) | ~11k leaves | Exact ring count / radius in `< 0.5 s` | 1 picture -> normal -> height acanthus leaf repeated 16x beats pure parts (petals) and raw full-capital reconstruction (50k tris, torn volutes). Queued: shared UV tile for repeated parts + inner helices. |
| **Rock face / boulder** | **Pictures** (6) | **Pictures** (6) | **Pictures** (6/6/5) | 2 | 25 s warm + 10 s maps | 9k | Scale/cut/repaint `< 1.5 s` | Raw pictures need a grounded base skirt; procedural rock (5/4/3) reads ruler-striped near by. |
| **Mossy fallen log** *(unseen test 2)* | **Pictures** (6.5) / **Mixed** | **Mixed** (painted wood) | **Mixed** (#2 picture wood + hugging moss cushions + 3.8k tiny tufts) | 3 | 176 s raw + 6 s moss | 9k far / 33.1k near | Moss coverage/height `5.7 s` | **Predicted winner confirmed** (#2 6.5/6/4 vs proc 4/3.5/2). Far/mid: painted moss on wood (9k); near: 5–22 mm hugging cushions + tiny picture tufts, bare on knots/sides/underside. |
| **Gnarled olive tree** | **Code + sheet** (8) | **Code + sheet** (7) | **Code + sheet** (8/7/6 -> higher w/ olive sheet) | 2 | 3.0 s (+1 pic) | 20.6k (9.2k wood + 950 twigs) | **0.6 s** drop branch + lean 15 deg | 1080p `fast`: 3.81 ms (1 tree), 4.75 ms (100 trees / 2.58M tris). Pictures float leaves and cannot sway; formula/clumps look like broccoli (5/4/3). |
| **Woodland fern** *(2nd plant proof)* | **Code + sheet** | **Code + sheet** | **Code + sheet** (17 arching fronds + fiddleheads) | 1 | 2.5 s (+1 pic) | 476 | `< 0.5 s` frond count/arch | Proves the same botanical sheet pipeline works for ferns, grass, ivy, and flowers by changing only the species words. |
| **Human head / bust** | **Pictures** (7) | **Pictures** (6) | **Pictures** (7/6/5); **Mixed** w/ rig eyes for living actors | 3 | 29 s warm + 12 s maps | 12k | Repaint/scale `< 1.5 s`; rig eyes movable | Formula (3/2/1) fails completely; pictures need eye/cheek workshop polish and separate rigged eyeballs for living characters. |
| **Cat (living animal)** | **Mixed** | **Mixed** | **Mixed** (pictures form+coat + skeleton rig+eyes) | 6 | 7.5 min warm (8 pics) | 14.7k near / 2.5k far | Skeleton clips/eyes `0.54 s` | Skeleton alone is stylised (quick to edit, 10 s); pictures alone are stiff; **Mixed** wins at every distance. |
| **Dunes & basalt** | **Procedural** | **Procedural** | **Procedural** | 1–2 | 1.1–1.4 s | mesh | `< 1.5 s` seed/slope | Clean, controllable, exact metric bounds. |
| **Mountain** | **Real DEM** | **Real DEM** | **Real DEM** + picture rock copies in walls | 2 | seconds | mesh + copies | Swap DEM crop / rock density | Pure noise/erosion failed three times; public-domain DEM succeeded on the first try. |

---

## Live functions vs baked meshes (RTX 4090 alone, `steady_gpu_ms`)

Measured on a quiet card (1080p / 4K):

| Effect / Solid | Live function (`final` 32 spp) | Baked mesh (`final` 32 spp) | Asset MB (live / baked) | Winner |
|---|---:|---:|---:|---|
| **Fog** (`air.fog` + shafts vs 32 cards) | **132.3 / 495.5 ms** | 164.6 / 631.0 ms | 0.00 / 0.14 | **Live function** (-17% to -26%, true volume) |
| **Smoke** (`film_air` FBM vs 100k dust pts) | **80.5 / 295.5 ms** | 288.8 / 755.6 ms | 0.00 / 2.29 | **Live function** (2.3x–13.7x faster) |
| **Water surface** (`material.water` vs 200k mesh) | **132.2 / 503.3 ms** | 142.6 / 518.7 ms | 0.00 / 5.49 | **Live function** (faster, 0 MB) |
| **Melting forms** (animated `smin` vs 24f GLB) | **94.9 / 366.0 ms** | 104.3 / 386.5 ms | 0.00 / 31.02 | **Live function** (5–26% faster, saves 31 MB/s) |
| **Solid stone** (counter-check, 1 rock) | 132.3 / 406.3 ms | **116.4** / 439.5 ms | 0.00 / 0.88 | **Baked mesh** (wins from 1 rock; 3x–15x in groups) |

---

## Where one way hands over to the next

- **Form by parts, surface by pictures:** machined props (pocket watch dial), carved columns (turned shaft + 1-picture normal-to-relief drum + 16x repeated picture leaf), furniture with rich grain.
- **Form and coat by pictures, motion and eyes by skeleton:** cats, animals, living human heads.
- **Structure by code, leaves/bark/moss by botanical sheet:** trees, ferns, grass, ivy, mossy logs. One flat-lit `#00FF00` sheet gives zero-halo RGBA cutout, tangent-space normal (X-flipped to OpenGL), translucency (darker veins, brighter thin blades), and seamless crossfaded bark/cushion tiles (strictly inside opaque mask, checked for zero flat-fill blocks).
- **Large form by elevation data, near detail by picture copies:** mountains (public-domain DEM + picture rock meshes placed along cliffs).

---

## Licences & provenance

External ML tools (mesh generators, normal/albedo estimators, auto-riggers) stay strictly outside the engine as file-in / `.glb`-out helpers. Every model folder records the tool name and licence that produced its raw mesh or maps so any film can be audited before release. Code ported into the engine itself comes only from MIT, BSD, or Apache-2.0 sources with notice.
