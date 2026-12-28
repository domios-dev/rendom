# RENDOM Engine Limits Suite (`tools/limits/`)

Rerunnable scene generator and guarded benchmark runner that maps the weight edges (Part A), hard picture probes (Part B), and Blender head-to-head comparisons (Part D) of RENDOM.

## Safety Guardrails

Every run checks hardware headroom before starting and polls every 0.25 s during execution:
- Stops immediately at **85% GPU VRAM** (e.g. 20,879 MiB on a 24,564 MiB GPU).
- Keeps **>= 8 GB host RAM** free.
- Keeps **>= 35 GB free on C:** (all scenes, meshes, videos, and JSONL logs go to `--out`).
- Measures alone on the GPU through `card.py alone --wait 1800` in slices under 3 minutes.
- Opens zero windows on screen.

## Quick Usage

Run the full Part A ladder (< 15 minutes with `--quick`, results appended as JSON lines to `B:/rendom-lane-results/limits/results.jsonl`):

```powershell
python -m tools.limits.runner --quick --out B:/rendom-lane-results/limits
```

Run twice to verify repeatability:

```powershell
python -m tools.limits.runner --quick --repeat 2 --axes tri_one copies lights --out B:/rendom-lane-results/limits
```

Run Part A cheap axes only, or specific axes:

```powershell
python -m tools.limits.runner --group cheap --quick --out B:/rendom-lane-results/limits
python -m tools.limits.runner --axes tri_one tiny_tris --qualities fast,final --res 1080p,4k --out B:/rendom-lane-results/limits
```

Render all 15 Part B hard-picture scenes (`1080p` `final` + `fast` + flicker clips):

```powershell
python -m tools.limits.runner --part-b --out B:/rendom-lane-results/limits
```

Generate the visual limits map and Part B verdict sheet:

```powershell
python -m tools.limits.charts --in B:/rendom-lane-results/limits/results.jsonl --out B:/rendom-lane-results/limits
```
