# Models

Choose the starting way by **form**, and always finish hero models in the workshop. No generator reaches a finished near-camera prop on its own (blind tests cap raw outputs at 5 to 7 out of 10 near by): every way ends with checking, unwrapping, maps, and hand fixes.

## Which way to start

1. **Straight, bevelled, or turned form** (furniture, machined props, columns) -> **Parts** (`rendom model make`), then `rendom model paint` for a near surface. Plain painted furniture reaches near quality directly; edits take under a second.
2. **Carved, creased, organic, weathered, or living form** (boots, busts, stones, fallen wood) -> **Pictures** (generate a raw mesh outside the engine, then `rendom model clean`, `rendom model unwrap`, `rendom model maps`, `rendom model paint`). Record the external tool and its licence beside the model.
3. **Carved bas-relief & ornamental leaves** -> **1 front picture + normals**: `rendom model relief --from-normal` beats posed-body relief by eye (33 s vs 1.3 s); one picture-driven `leaf` repeated in a ring beats full-capital reconstruction.
4. **Living thing that moves** (people, animals) -> **Mixed**: pictures for form and coat, joined to a skeleton file for bones, separate eyes, and motion (`rendom model body --mesh`).
5. **Branching or strewn plants** (trees, ferns, moss, grass, ivy) -> **Procedural structure + one botanical sheet**: code for trunk, branches, or hugging cushions, plus one flat-lit chroma-key sheet cut cleanly with X-flipped normals, translucency, and matching bark, copied onto branch tips or hollows.
6. **Ground and mountains** -> **Procedural** for dunes and basalt; **public-domain elevation data (DEM)** for real mountains, with near rock meshes from pictures copied into the walls (`rendom scene mesh add`).
7. **Air, fog, smoke, water surface, melting forms** -> **Live shader function** (`rendom guide shaders`). Every solid thing is a **baked mesh** (`rendom bake form`). Formula baked once loses near the camera and resists proportion edits; keep it for rough drafts only.

**What this rule does not promise:** near the camera, no single step yields a hero model. Expect to repair silhouette kinks, open seams, flat atlas fill, ground contact, and close-up texture detail in the workshop.

## Workshop steps

Every hard edge needs a bevel in the form, as a strip on the mesh, or in the normal map (3–6 mm furniture, 2–4 mm boards, 8–20 mm cut stone, 0.5–2 mm metal; under one pixel use a normal map).

1. **Build or bake the heavy source.** Keep it as the reference surface.
2. **Simplify** with `rendom model light` to a triangle budget or millimetre error; inspect the wire and six-view silhouette error. For closed boards or masonry, try `--planar --error MM`.
3. **Unwrap** with `rendom model unwrap` into one square atlas; check coverage, overlap, and texels per metre with `rendom model check`.
4. **Transfer maps** with `rendom model maps` (colour, tangent-space normal, height, AO, roughness/metallic).
5. **Paint** with `rendom model paint` via `--atlas` (grain follows each chart's long axis) or orthographic `--view` renders from `rendom model views --cameras 8` (`--min-iou 0.97 --warp --delight`; see `docs/model-from-pictures.md`).
6. **Place and check** with `rendom scene mesh add` and inspect in Fast and Final under the shot light.

## Copyable example

```sh
rendom bake form rock --box "-1,-1,-1,1,1,1" --cell 0.025 --keep 0 --out heavy.glb
rendom model light heavy.glb --triangles 8000 --out light.glb --preview first-wire.png
rendom model light --resume light.model.json --auto --triangles 4000 --error 8 --error-picture second-error.png
rendom model light --resume light.model.json --triangles 2500 --error 8 --preview third-wire.png
rendom model unwrap light.glb --out uv.glb --layout layout.png --size 1024
rendom model check uv.glb --size 1024
rendom model maps heavy.glb uv.glb --out baked.glb --maps maps --size 1024
rendom model paint baked.glb --atlas maps/colour.png --out painted.glb
rendom scene new --name workshop --by anna
rendom scene mesh add model painted.glb on=ground --by anna
rendom frame --at 0f --quality final --out final.png
rendom render fast --range 0f..1f --out fast
```

Each `model light` round updates `light.model.json` and archives the previous mesh (`rendom model restore light.model.json 1 --out earlier.glb`). For custom Slang forms, export helpers with `rendom model library --out model-forms.slang`, or sample a formula directly onto a light mesh with `rendom model maps uv.glb --function NAME=FILE.slang --origin X,Y,Z`. Check stars and slivers with `rendom model check light.glb --quality-picture angles.png`; soften convex razor edges with `--bevel 4mm` or `--bevel worn` (or keep them with `--sharp`). See `docs/models-which-way.md` for the full measured comparison table.

## Usual mistakes

- **Trusting a raw generated mesh near the camera:** raw neural meshes carry pinched joints, non-manifold slits, and melted small details. Clean, check, unwrap, and repair before hero framing.
- **Plain fill or background leaking into a tiled bark or wood swatch:** crop strictly inside the opaque specimen mask, tile by crossfade (not mirror symmetry), and reject any flat-variance block.
- **Painted shadows fighting scene light:** keep colour maps flat and shadowless; let the renderer trace shadows and occlusion.
- **Thin walls vanishing or detail bleeding through:** raise cell resolution when baking, or raise the light mesh budget near thin collars and rims.
