# Film Shaders and Film Operators

Each film can supply custom Slang shaders and custom motion operators without modifying the engine.
Every shader file path is relative to `scene.json` and compiles into its own pass.

## Example: custom surface shader (`grey_stone.slang`)

In `scene.json`:
```json
"looks": {
  "grey_stone": {
    "kind": "material.film",
    "surface": "grey_stone.slang",
    "values": {"colour": [0.3, 0.32, 0.35], "roughness": [0.8]}
  }
}
```

In `grey_stone.slang`:
```slang
import film;
import hit;

Surface film_surface(Hit hit, float pixel, FilmMoment moment)
{
    float3 p = floor((hit.pattern_point + hit.pattern_offset) * 4.0);
    float dark = fmod(abs(p.x + p.y + p.z), 2.0) < 1.0 ? 1.0 : 0.6;
    return plainSurface(hit.colour * 0.35 * dark, 0.8, hit.normal);
}
```

## Four film shader hooks (`film.slang`)

- `looks.<name>.surface` -> `Surface film_surface(Hit hit, float pixel, FilmMoment moment)`
  Returns `Surface` (`colour`, `roughness`, `normal`, `metal`, `glow`, `mirror`, `chalk`).
  Use `plainSurface(colour, roughness, normal)` to fill defaults. `pixel` is one pixel's width at the hit in metres; fade relief finer than `pixel`.
- `film.distance` -> `FieldPoint film_distance(float3 place, FilmMoment moment)`
  Returns `{ distance_m, object_id, pattern_point }`. Distance must never exceed the true distance.
  Objects with `"build": {"kind": "field"}` require `film.distance` (`scene.no_field`).
- `film.light` -> `float3 film_light(Hit hit, Surface surface, float3 view, float lit, Light light, FilmMoment moment)`
  Replaces engine lighting for each `Light` (`way`, `index`, `colour`). `lit` is `1` free or `0` shadowed.
- `film.air` -> `Air film_air(float3 place, FilmMoment moment)`
  Returns `{ density, glow }` per metre (hook declared in `film.slang`; engine fog pass is not plugged into `rendom frame` yet).

Only `film_distance` participates in tracing. Surface and light shaders read finished `Hit` records and never trace.

## Reading scene names, tracks, and look values (`import names;`)

RENDOM generates a `names` module for each film:
- Object IDs: `OBJECT_<UPPER_NAME>` (e.g. `OBJECT_BALL`).
- Track values at the current sample tick: `filmValue(VALUE_<UPPER_TRACK>)`.
- Current look's values inside `film_surface`: `filmValue(LOOK_<VAL>)` or `filmValue3(LOOK_<VAL>)`.

## Film operators (`film.operators`)

Declare custom Slang motion operators under `"film": {"operators": [...]}` with `name`, `about`, `file`, `reads`, `writes`, and `parameters` (`number`, `vector`, `time`, `span`).
Custom operators run on the GPU only and cannot write static attributes (`operator.writes_static`).

## Shader compile errors

A typo in a film shader returns exit code `5`, error code `shader.compile`, with exact `file` and `line`.

Next: `rendom guide looking`, `rendom guide errors`.
