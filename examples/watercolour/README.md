# Watercolour & 3D Pencil on a Fluted Column

A self-contained example showing how to draw a 3D surface in progressive graphite pencil and paint it with world-space wet-in-wet watercolour inside a single Slang picture shader.

No 3D meshes are checked into this folder. Running `render.py` builds the fluted column with the engine's own `rendom bake form column` command, writes `scene.json` and `clock.json`, and renders the shot.

## What the 6-second shot shows

1. **0.0–2.1 s — Pencil on paper**: Warm cold-press cotton paper. Graphite strokes sketch the column's outline, individual flutes, and varied-angle shadow hatching in 3D as the camera swings around it.
2. **2.0–3.0 s — First drop (Red)**: Warm crimson bursts across the upper-left drum with flying splash droplets and breaks into 3–6 separate flute-channelled rivulets carrying heavy wet pigment beads.
3. **3.0–3.9 s — Wet-in-wet mixing (Ultramarine + Red -> Violet)**: Deep French ultramarine hits the upper-right flutes. Hard dark capillary rims appear only against dry paper; where red and blue meet in the upper-mid flutes, their inner rims dissolve and feathered curl-warped fingers bloom into luminous violet while open white paper breathes on the sunlit crests.
4. **3.9–6.0 s — Third pigment (Golden Ochre -> Orange & Moss Green)**: Warm ochre lands low in the centre between red and blue, keeping at most two pigments per seam so all six clean colours — red, orange, ochre, moss green, ultramarine, and violet — sit clearly side by side while feathered puddles spill off the plinth onto the cotton paper.

## Requirements & known limits

- **Platform**: Rendered and tested on **Windows only** (`rendom.exe`). Other platforms have not been tested.
- **GPU memory**: Requires a Vulkan-capable GPU with **at least 6 GB of free VRAM** (peak working set is ~2–4 GB at `1080x1920`).
- **Typical runtime** (measured on an NVIDIA RTX 4090, Windows):
  - First-time column mesh bake (`rendom bake form column`, ~12.3k triangles): **~4–5 seconds** (cached in `meshes/column.glb` for subsequent runs).
  - First-time Slang shader compile: **~1 second**.
  - `--stills` (4 frames at `1080x1920`): **~3–5 seconds** total (~2.5–3.5 ms GPU time per frame).
  - Full 6-second clip (`144` frames at `1080x1920`, `24 fps`, H.264 MP4): **~12–20 seconds** wall time (`~6–10 s` at `--half`).
- **Software**: `rendom` executable on your `PATH` (or passed with `--rendom PATH`, or via `RENDOM_BIN`) and Python 3.9+.

## One command to build and render

Render the full 6-second vertical clip (`1080x1920`, 24 fps):

```bash
python render.py
```

Render 4 key poster stills in a few seconds:

```bash
python render.py --stills
```

Quick half-resolution (`540x960`) preview:

```bash
python render.py --half
```

Pass `--rendom /path/to/rendom` if the binary is not on your `PATH`, and `--gentle` when sharing the GPU with another render.

## Files

- `watercolour_column.slang` — Picture shader implementing cold-press paper grain, progressive 3D pencil hatching, splash droplets, beaded flute rivulets, and two-pass Beer-Lambert wet-in-wet pigment mixing.
- `render.py` — Calls `rendom bake form column`, writes `scene.json` and `clock.json`, and runs `rendom render`.
- `.gitignore` — Keeps generated meshes (`meshes/`), frames (`out/`), and built scene files out of version control.

## Customising the paint

- **Timing**: Edit the `picture.pen_prog` and `picture.aqua_t` keyframes in `render.py`, or the per-drop `t_hit` times in `watercolour_column.slang`.
- **Drop positions, spread & colours**: Edit the `drops[3]` definitions (`pos`, `t_hit`, `pid`, `water`, `speed`, `reach`) and Beer-Lambert spectra (`wc_pigment_K`) in `watercolour_column.slang`.
- **Column size**: Adjust the `--box` extents and `--cell` resolution in `bake_column()` inside `render.py`, then pass `--rebake`.
