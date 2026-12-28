# From pictures: a turnaround to a model and maps

Geometry leads and pictures follow. Generated views disagree in proportion and bake lighting into colour; generated normal pictures look plausible at a glance yet carry wrong broad curvature. Every stage below measures outline agreement before anything is laid onto the surface.

## Recipe: a picture -> a model

1. **Generate turnaround sheets** on pure `#00FF00` chroma-key green, no floor, no shadows, flat even shadowless light, telephoto orthographic framing, neutral symmetric pose with five separated views (`front`, `right` side profile facing left, `back`, `front_right` three-quarter, `top`). Take 2–3 sheets and keep the one with the strongest cross-view pose agreement. Keep at most 3 input images per prompt.
2. **Cut and calibrate the views** into engine axes (`Z` up, front `-Y`, feet on `Z = 0`):
   ```sh
   rendom model views-in turnaround.png --out views_in --size 512 --height-m 0.44 --top-rot 180
   ```
   Border flood-fill removes `#00FF00` while preserving interior green features (such as eyes) and despilling rim pixels. Inspect `views-in.json` for `standing_height_spread_pct`, `front_back_width_diff_pct` and `side_top_length_diff_pct`.
3. **Build a closed, star-free base shape** and verify with `rendom model check`:
   - **Way (a) Visual hull** (2D silhouette SDFs + degree-balanced Surface Nets):
     ```sh
     rendom model from-views views_in --out hull.glb --method hull --triangles 12000 --resolution 128
     ```
   - **Way (b) Skeleton fitted to silhouettes** (optimizes a `*.body.json` skeleton to all views):
     ```sh
     rendom model from-views views_in --out skel.glb --method skeleton --skeleton seed.body.json --body-out fitted.body.json --triangles 12000
     ```
   - **Way (c) Heavy raw sculpt cleaned in the workshop** (e.g. external image-to-3D raw GLB -> watertight, star-free retopology with sub-mm surface projection):
     ```sh
     rendom model clean raw_heavy.glb --out clean.glb --triangles 12000 --height-m 0.44
     ```
   For intricate relief/carving (such as a Corinthian capital), keep a higher-detail near mesh (40k–60k tris) and a far LOD (~6k tris) and bake geometric normal, height and AO from the heavy source first with `rendom model maps heavy.glb light_uv.glb --out baked.glb --maps maps --size 2048`.
4. **Unwrap and render clay back to fixed cameras** (clay, 16-bit depth, camera-space normal, outline, mask):
   ```sh
   rendom model unwrap clean.glb --out uv.glb --layout layout.png --size 1024
   rendom model views uv.glb --out clay_views --size 512 --cameras 8
   ```
5. **Paint the clay views** (2×2 sheets on `#00FF00` green, feeding clay + turnaround to the image generator: "paint this exact silhouette, keep outline and framing, flat even shadowless light"). Optionally generate a normal view sheet for fine surface grain.
6. **Verify outline IoU (>= 0.97), warp small shifts, de-light, extract maps and project**:
   ```sh
   rendom model paint uv.glb \
     --view front=painted/front.png --view front_right=painted/front_right.png \
     --view right=painted/right.png --view back=painted/back.png \
     --view left=painted/left.png --view front_left=painted/front_left.png \
     --view top=painted/top.png --view bottom=painted/bottom.png \
     --normal-view front=painted/front-gen-normal.png \
     --normal-view front_right=painted/front_right-gen-normal.png \
     --normal-view right=painted/right-gen-normal.png \
     --normal-view back=painted/back-gen-normal.png \
     --maps maps --size 1024 --min-iou 0.97 --warp --delight --displace-mm 1.2 \
     --raking-sheet raking_4side.png --out finished.glb
   ```
   - Views below `--min-iou 0.97` after small-shift affine + SDF Demons warping are rejected.
   - Broad form NEVER comes from a generated normal picture: generated normals are strictly high-pass filtered before blending with colour-derived micro-relief on top of the mesh's own normals.
   - Dominant-angle projection (`facing^6` with rim-distance fade and 22% winner threshold) prevents doubled eyes and grazing-edge halo seams while smoothly blending cheek/shoulder overlaps.
   - Ambient occlusion is always raycast from 3D geometry, never generated.
   - `--displace-mm` pushes welded vertices along smooth normals where projected height is strong (muzzle, paws, fur clumps), rolling back if topology would open.
7. **Verify normal polarity under 4-side grazing light** (`raking_4side.png` or `rendom model raking finished.glb --out raking.png`) and inspect in the engine in `final` lighting.

## Measured run budget (cat, height 0.44 m, 12,184 triangles)

| Stage | Generated pictures | Wall time | Notes |
|---|---:|---:|---|
| Turnaround selection | 2 sheets | ~50 s | Picked sheet 1 (3.3% height spread, consistent tail) |
| `views-in` cut & calibrate | 0 | 0.2 s | 5 views, green eyes preserved |
| Shape Way (a) Visual hull | 0 | 4.5 s | 11,220 tris, closed, 0 flat stars, 0.840 mean IoU |
| Shape Way (b) Skeleton fit | 0 | 6.0 s | 11,488 tris, closed, 0 flat stars, 0.842 mean IoU |
| Shape Way (c) TRELLIS.2 raw + `model clean` | 0 | 196 s warm (+293 s cold load) + 0.9 s clean | 12,184 tris, closed, 0 stars, 0 slivers, 0.001 mm error |
| Clay-back-to-picture (8 views + 4 normal views) | 3 sheets (2 colour 2×2 + 1 normal 2×2) | ~80 s | All 8 views pass IoU >= 0.97 (0.970–0.994 after warp) |
| `unwrap` + `paint` + maps + 1.2 mm displace + raking | 0 | 4.5 s | 99.76% direct coverage, geometry AO, 0 UV overlaps |
