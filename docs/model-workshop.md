# Models

Every hard edge needs a bevel in the form, as a strip on the mesh, or in the normal map. Razor edges catch no light and look like plastic. Start with 3–6 mm for furniture, 2–4 mm for planed boards, 8–20 mm for cut stone and 0.5–2 mm for metal. Vary width on worn stone. Under about one pixel, use a normal map or omit the bevel for that shot.

Bake solid distance forms once. Keep the heavy mesh as a source of detail. Use a light copy for repeated props and distant silhouettes. Keep more triangles for close, thin or sharply edged pieces.

1. Bake at a cell size that resolves the narrowest wall. Keep the heavy result.
2. Light accepts a triangle budget or absolute simplifier error in millimetres. Inspect the wire and the sampled six-view silhouette error at its reported pixel size. A crease, a border or a failed topology check can prevent the requested reduction. For closed axis-aligned boards or masonry, try `--planar --error MM` and inspect the resulting wire.
3. Unwrap packs a single square atlas. Open the layout and check the coverage, overlap and average texels per metre at the chosen size.
4. Maps transfers the nearest heavy surface in the same coordinates. It writes colour, tangent-space normal, height, ambient occlusion, position, material ID and roughness/metallic PNGs. The GLB carries the material maps.
5. Paint the colour atlas without moving its islands. Alternatively, paint the six fixed orthographic views. Keep their framing and alpha. Pass each painted view by name. Depth hides covered surfaces and the projection favours the most face-on view.
6. Add the finished GLB to the scene and inspect it in Fast and Final under the intended lights. The imported material applies base colour, normal and roughness. The engine traces its own occlusion.

## Copyable example

This example uses the transferred colour atlas as input to paint. Substitute artwork using the same atlas layout.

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

Each round updates `light.model.json` and archives its predecessor. Use `rendom model restore light.model.json 1 --out earlier.glb` to retrieve it. Blue in the error picture means less surface displacement; red means more.

For views, run `rendom model views baked.glb --out views --size 768 --cameras 8`, paint the images, then run `rendom model paint baked.glb --view front=front.png --view right=right.png --size 1024 --maps maps --min-iou 0.97 --warp --delight --out painted.glb`. Add more views for undercuts, hidden faces and backs. Remaining patches use smooth diffusion hole fill within the atlas. See `docs/model-from-pictures.md` for the full turnaround-to-model-and-maps recipe (`views-in`, `from-views`, `clean`, `paint`, `raking`).

## Write a form that bakes well

Export helpers with `rendom model library --out model-forms.slang`. Include that file beside your own Slang source. Board, round post, turned leg and stone helpers take metres. Give wood grain to the colour function. A rounded union gives a fillet, a chamfered union gives a straight face. Overlap joints enough to sample both sides, choose a cell smaller than a bevel you want to keep, and reserve finer detail for maps.

Use `rendom model maps uv.glb --function NAME=FILE.slang --origin X,Y,Z --out baked.glb --maps maps` for direct formula sampling on the GPU. Use the `at` coordinates from the standalone bake. Optional `--colour-function` and `--pattern-function` take a function name in the same source with a float3 result. Height is a signed distance along the light mesh normal, encoded as 16-bit grayscale. `maps.json` records the range in metres. The renderer currently uses tangent-space normals for relief. Height is available as an export.

Use `rendom model check light.glb --quality-picture angles.png` to see stars and sliver fans in yellow and small angles in red. Instant Meshes left open edges in the three comparison meshes. Inspect the result of `--bevel 4mm` or `--bevel worn` on a closed, unpainted model. These options work on convex razor edges and can reduce width near a short edge. Use `--sharp` when a razor edge is intentional.

## Usual mistakes

- Thin walls disappear or shells touch. Check the heavy mesh first and rebake with smaller cells or separate the source forms.
- Detail lands on the wrong side of a thin wall. Inspect the transfer distance and the normal map, then raise the light mesh budget where needed.
- Painted shadows fight the scene light. Paint surface colour and keep lighting in the scene.
