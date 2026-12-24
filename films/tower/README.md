# Proof Tower Layout (Plain Data)

Generated deterministically by `films/tower/layout.py` (default seed `42`).
Every dimension is in **metres** with **Z up**. No scene-format dependency.

## Summary & Conventions

- **Tower center:** `(14.00, 4.00)` m; nominal shaft outer radius `5.20` m (diameter `10.40` m).
- **Elevations:** lake surface `z = -13.00` m; rock plateau top `z = 0.00` m; shaft top `z = 34.00` m; corbel top `z = 35.20` m; spire tip `z = 50.90` m.
- **Rock crag profile (`rock.csv`):** narrow, steep sea-stack centered at `(14.00, 4.00)` m (`R = 7.40 m` plateau top, `R = 11.00 m` at lake shoreline `z = -13.0 m`, `R = 16.00 m` at `z = -22.0 m`) leaving open black mirror water in front for lower-window reflections. Turn into a radial SDF with up to `±0.45 m` crag noise (all flying stone paths stay at least `0.50 m` outside the profile).
- **Counts:** `3141` stones across `89` courses; `30` recessed window panes (`27` lit, `3` dark); `3` dark core frustum segments; `6` build strikes; `9` rock profile rows; `120` camera frames (`1080x1920`, `24 fps`, `5.0 s`).
- **Reference scale:** person `1.75` m standing at `(20.55, 3.15, 0.00)` m; door `2.10` m; step `0.17` m.
- **Local stone frame:** `p_world = rest + R(rot_x, rot_y, rot_z, rot_w) * p_local`, where `p_local` spans `[-size_x/2, +size_x/2] x [-size_y/2, +size_y/2] x [-size_z/2, +size_z/2]` (`+X` outward normal, `+Y` tangent, `+Z` up).
- **Solid 3D pattern rule (no UV stretching):** evaluate procedural/triplanar stone patterns at `p_pattern = (p_local - anchor) + pattern_offset` in real metres. Because `anchor` is fixed to the block and `pattern_offset` is unique per stone, grain size is identical on every block and never swims in flight or rotation.
- **Flight law (pure function of time `t`):** for `t <= depart_s`, stone rests at least `2.0 m` below the lake surface (`start_z <= -15.0 m`); for `depart_s < t < arrive_s`, `u = (t - depart_s) / 0.62`, `e = u^2.2`, `pos(t) = start + (rest - start) * e + (0, 0, sin(pi * e) * arc_lift_m)`, `R(t) = R(rot) * R_zyx(spin_z*(1-e), spin_y*(1-e), spin_x*(1-e))`; for `t >= arrive_s`, locked dead-stop at `(rest, rot)`. Stones burst out of the black water all around the rock (including in front of the tower and foreground flybys) on steep arcs that never cross the rock or finished wall.
- **Strike rhythm (`strikes.csv`):** frames `0..11` show only rock, water, and fog; the tower then assembles in **6 accelerating strikes** (gaps shorten `16, 15, 14, 13, 12` frames). Each strike lands its band of courses bottom-to-top within `2.6` frames (`<= 3` frames), followed by a dead stop while the next band rises from the lake. All `is_lit = 1` windows light up (`2200..2600 K`, warm halo) at strike 6 (exact frame `96`, `4.000000 s`):
  - `strike_1_plinth_base`: frame `26` (`t = 1.083 s`)
  - `strike_2_lower_shaft`: frame `42` (`t = 1.750 s`)
  - `strike_3_mid_shaft`: frame `57` (`t = 2.375 s`)
  - `strike_4_upper_shaft`: frame `71` (`t = 2.958 s`)
  - `strike_5_corbel_eaves`: frame `84` (`t = 3.500 s`)
  - `strike_6_spire_crown`: frame `96` (`t = 4.000 s`)
- **Camera arc (`camera.csv`):** one straight slow arc (`1080x1920`, `67.5 mm` lens on `36 mm` vertical sensor, `vfov = 29.87 deg`), azimuth `-10 deg -> +6 deg`, distance `171.0 m -> 159.5 m`, eye `z = 5.2 m -> 7.0 m`, target `z = 8.9 m -> 9.7 m`. Tallest course reaches ~`1.44%` of frame width at frame `112` (`< 1.5%`) with the entire roof and full lower-window lake reflections in frame.

## Table Schemas

### `stones.csv`

| Column | Unit | Description |
|---|---|---|
| `id` | `dimensionless` | Unique sequential stone index ordered bottom-to-top |
| `seed` | `dimensionless` | Deterministic per-stone uint32 seed for bevels, chips and shading |
| `part` | `dimensionless` | Structural region: plinth, shaft, lintel, corbel, roof or capstone |
| `course` | `dimensionless` | Zero-based horizontal course index from rock base to spire tip |
| `rest_x` | `m` | Resting bounding-box center X coordinate in world metres |
| `rest_y` | `m` | Resting bounding-box center Y coordinate in world metres |
| `rest_z` | `m` | Resting bounding-box center Z elevation in world metres (rock top = 0, lake = -13) |
| `rot_x` | `dimensionless` | Resting unit quaternion X component (local +X out, +Y tangent, +Z up) |
| `rot_y` | `dimensionless` | Resting unit quaternion Y component |
| `rot_z` | `dimensionless` | Resting unit quaternion Z component |
| `rot_w` | `dimensionless` | Resting unit quaternion scalar W component |
| `size_x` | `m` | Full stone radial depth/thickness along local X axis in metres |
| `size_y` | `m` | Full stone tangential width along local Y axis in metres |
| `size_z` | `m` | Full stone vertical height along local Z axis in metres |
| `material` | `dimensionless` | Material tag: slate_plinth, slate_wall or slate_roof |
| `anchor_x` | `m` | Fixed block rest-space anchor X coordinate in local metres |
| `anchor_y` | `m` | Fixed block rest-space anchor Y coordinate in local metres |
| `anchor_z` | `m` | Fixed block rest-space anchor Z coordinate in local metres |
| `pattern_offset_x` | `m` | Per-stone unique 3D solid-pattern offset X in metres |
| `pattern_offset_y` | `m` | Per-stone unique 3D solid-pattern offset Y in metres |
| `pattern_offset_z` | `m` | Per-stone unique 3D solid-pattern offset Z in metres |
| `start_x` | `m` | Pre-flight start position X under the lake in world metres |
| `start_y` | `m` | Pre-flight start position Y under the lake in world metres |
| `start_z` | `m` | Pre-flight start position Z under the lake in world metres (strictly < -13 m) |
| `depart_s` | `s` | Flight launch time in seconds (exact arrive_s - 0.62 s) |
| `arrive_s` | `s` | Exact dead-stop landing time in seconds (last stone at frame 96 = 4.000000 s) |
| `spin_x` | `rad` | Initial flight spin offset around local X at depart_s in radians |
| `spin_y` | `rad` | Initial flight spin offset around local Y at depart_s in radians |
| `spin_z` | `rad` | Initial flight spin offset around local Z at depart_s in radians |
| `arc_lift_m` | `m` | Peak vertical parabolic arc lift during flight in metres |

### `panes.csv`

| Column | Unit | Description |
|---|---|---|
| `id` | `dimensionless` | Unique sequential window pane identifier |
| `seed` | `dimensionless` | Deterministic per-pane uint32 seed |
| `center_x` | `m` | World-space center X of recessed window pane in metres |
| `center_y` | `m` | World-space center Y of recessed window pane in metres |
| `center_z` | `m` | World-space center Z of recessed window pane in metres |
| `rot_x` | `dimensionless` | Pane orientation unit quaternion X component (+X outward normal) |
| `rot_y` | `dimensionless` | Pane orientation unit quaternion Y component |
| `rot_z` | `dimensionless` | Pane orientation unit quaternion Z component |
| `rot_w` | `dimensionless` | Pane orientation unit quaternion scalar W component |
| `size_x` | `m` | Full pane thickness along local X normal in metres |
| `size_y` | `m` | Full pane horizontal width along local Y tangent in metres |
| `size_z` | `m` | Full pane vertical height along local Z axis in metres |
| `material` | `dimensionless` | Material tag: window_lit or window_dark (about 1 in 10 dark) |
| `is_lit` | `dimensionless` | Lighting flag: 1 lights up at frame 96, 0 stays dark |
| `color_temp_k` | `K` | Warm emission colour temperature in Kelvin (2200..2600 K, or 0 if dark) |
| `light_on_s` | `s` | Time in seconds when lit windows ignite (frame 96 = 4.000000 s) |

### `core.csv`

| Column | Unit | Description |
|---|---|---|
| `id` | `dimensionless` | Unique core frustum segment identifier |
| `name` | `dimensionless` | Segment name: core_shaft, core_corbel or core_roof |
| `shape` | `dimensionless` | Analytic primitive type (frustum; cylinder when r_bottom == r_top) |
| `center_x` | `m` | Axis X coordinate in world metres |
| `center_y` | `m` | Axis Y coordinate in world metres |
| `z_bottom` | `m` | Bottom Z elevation of segment in world metres |
| `z_top` | `m` | Top Z elevation of segment in world metres |
| `r_bottom` | `m` | Outer radius at z_bottom in metres |
| `r_top` | `m` | Outer radius at z_top in metres |
| `material` | `dimensionless` | Dark mortar-backing material tag (core_dark_mortar) |
| `reveal_start_s` | `s` | Time in seconds when this core segment begins rising behind settled stones |
| `reveal_end_s` | `s` | Time in seconds when this core segment reaches full height |

### `camera.csv`

| Column | Unit | Description |
|---|---|---|
| `frame` | `dimensionless` | Zero-based frame index (0..119 at 24 fps) |
| `time_s` | `s` | Film time in seconds (frame / 24.0) |
| `pos_x` | `m` | Camera eye X coordinate in world metres |
| `pos_y` | `m` | Camera eye Y coordinate in world metres |
| `pos_z` | `m` | Camera eye Z elevation in world metres |
| `target_x` | `m` | Camera look-at target X coordinate in world metres |
| `target_y` | `m` | Camera look-at target Y coordinate in world metres |
| `target_z` | `m` | Camera look-at target Z elevation in world metres |
| `up_x` | `dimensionless` | Camera world up hint X component |
| `up_y` | `dimensionless` | Camera world up hint Y component |
| `up_z` | `dimensionless` | Camera world up hint Z component |
| `focal_mm` | `mm` | Equivalent 35 mm vertical-fit focal length in millimetres (55..70 mm feeling) |
| `sensor_h_mm` | `mm` | Vertical camera sensor height in millimetres |
| `vfov_deg` | `deg` | Vertical field of view in degrees |
| `width_px` | `px` | Output image width in pixels |
| `height_px` | `px` | Output image height in pixels |

### `strikes.csv`

| Column | Unit | Description |
|---|---|---|
| `name` | `dimensionless` | Human-readable name of the build strike |
| `frame` | `dimensionless` | Exact 24 fps frame index when this strike finishes dead-stop |

### `rock.csv`

| Column | Unit | Description |
|---|---|---|
| `z_m` | `m` | World elevation Z of the rock profile ring in metres (0 = plateau top, -13 = lake) |
| `radius_m` | `m` | Horizontal rock radius around tower axis (14.0, 4.0) at z_m in metres |

## Verification & Drawings

```powershell
py -3.12 films/tower/layout.py --check
py -3.12 films/tower/layout.py --check --seed 137 --out <tmp_dir>
py -3.12 films/tower/layout.py --verify-only --out <dir>
```

Drawings written to `films/tower/drawings/`:
- `frame_048.png`, `frame_069.png` (2 frames before strike 4), `frame_071.png` (strike 4 dead stop), `frame_096.png` (strike 6 + windows lit), `frame_112.png` (1080x1920 proof camera views)
- `ortho_views.png` (front elevation & top plan with steep rock profile and metric dimensions)
- `wall_crop.png` (~4.5 m full-size wall crop showing courses, jitter, tilt, joints, window & 1.75 m person)
- `arrivals_plot.png` (6-strike staircase arrivals vs time and elevation with 1.75 m scale reference)
