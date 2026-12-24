# Lettering proof film (`films/letters`)

Proves `rendom-letters` without carrying any font file in this folder.

## Baked assets (`baked/`)

All baked files carry the first 8 hex digits of their SHA-256 digest in their name and are
produced deterministically (byte-for-byte identical on repeat runs):

- `title_distance.<digest8>.rdl` — sharp-corner 4-channel MTSDF in metres (`r,g,b` edge-colored
  pseudo-distances + `a` true Euclidean signed distance)
- `title_outlines.<digest8>.paths.json` — hand-ordered glyph outlines (`rendom.paths/1`)
- `title_centres.<digest8>.paths.json` — hand-ordered single-stroke centre lines (`rendom.paths/1`,
  shared with the ink task) with honest quality metrics
- `title_points_interior.<digest8>.json` — evenly spaced interior points (`rendom.table/1`)
- `title_points_outline.<digest8>.json` — evenly spaced outline points (`rendom.table/1`)
- `manifest.json` — font provenance (name, licence, licence path, SHA-256 digest) and baked file digests

No `.ttf` or `.otf` file lives in `films/letters/`.

## Commands

Run the automated test suite:

```sh
cargo test -p rendom-letters
```

Rebake `baked/` and render the full-size stills, 48-frame writing clip, points proof, knob sheet,
and contrast calibration sheet into `films/letters/out/` (gitignored):

```sh
cargo run --release -p rendom-letters --example bake_and_render
```
