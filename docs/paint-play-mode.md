# Paint Mode Requirements for the Play Window

This document specifies what an interactive paint mode in the Play window (`rendom play`) needs to host `rendom-brush` cleanly. No Play window code is modified here.

## 1. Brush in hand & pointer/pen input
- **Active tool state**: selected `BrushKind` (`bristle`, `dry`, `ink`, `gouache`, `oil`, `chalk`, `airbrush`, `smear`, `eraser`, `watercolour`, `lift`) or `StampPack`, pigment colour, size (screen fraction or world metres), `amount`, `wild`, `wet`, and active `layer` + `blend`.
- **High-frequency pointer stream**: collect `(x, y, pressure, tilt_x, tilt_y, timestamp_ms)` at native tablet/mouse rate (Windows Ink / WinTab / pointer events -> `StrokePoint` with normalized `pressure` in `0..1`; mouse falls back to velocity-derived pressure taper).
- **Cursor feedback**: show a live brush ring scaled to exact screen/world diameter, oriented along stroke direction for chisel/flat tips (`gouache`, `oil`, `chalk`), plus a faint place-mask overlay when painting with a `--where` constraint (e.g. `cracks` or `upper-edges`).

## 2. Live stroke preview & non-destructive history
- **Incremental preview**: run `rendom-brush` on a background worker thread into an RGBA + height tile buffer (never blocking the Play window's frame loop); upload the dirty sub-rectangle to a screen overlay texture or the active model's atlas texture.
- **Deferred watercolour drying**: while the pointer is down (or while "Keep Wet" is toggled), keep charges inside an active wet puddle; run `simulate_wash` on lift or when the user taps "Dry Layer", showing the wet preview immediately and swapping in the dried Kubelka-Munk glaze when finished.
- **Exact shared serialization**: every completed interactive stroke appends one `StrokeRecord` (`rendom.paint.doc/1`) or `ModelStrokeRecord` (`rendom.paint.model/1`) with a deterministic `seed`, so interactive strokes and CLI strokes share one history, one `paint undo` stack, and bit-identical 4K replay.

## 3. Handoff to Shot Paint (`rendom.paint.tile/1`)
- When committing a screen-space paint pass onto the 3D scene (`skin` or `layer`), export the dirty bounding box via `PaintCanvas::export_tile` (`rendom.paint.tile/1`: `colour.png`, `cover.png`, `roughness.png`, 16-bit `height.png`, `tile.json`) and pass the tile folder directly to `rendom shot paint put`.
- On `undo` or layer hide/show in the Play window, toggle the corresponding revision without touching the base scene or model files.

## 4. Controls kept simple
- Hotkeys / compact palette strip: brush picker, size wheel (`[` / `]`), opacity/wetness sliders, colour picker (`Alt`-click to sample `pick:x,y`), layer list (visibility, opacity, blend mode), `Ctrl+Z` / `Ctrl+Shift+Z` bound directly to `StrokeRecord` undo/redo, and a split-screen Before/After toggle.
