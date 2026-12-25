# Film Shaders and Film Operators

When built-in looks (`rendom guide list materials`) are not enough, supply custom Slang shaders beside `scene.json`. Paths in `scene.json` are relative to `scene.json` (works with `--scene scene.json`, `./scene.json`, or any folder path).

## Example: custom surface shader (`lantern.slang`)

In `scene.json` (`"values"` is optional and may be `{}` if unused):
```json
"looks": {
  "lantern": {
    "kind": "material.film",
    "surface": "lantern.slang",
    "values": {"base": [0.70, 0.42, 0.12], "glow": [1.2, 0.55, 0.10]}
  }
}
```

In `lantern.slang` (saved beside `scene.json`):
```slang
import film;
import hit;
import names;

Surface film_surface(Hit hit, float pixel, FilmMoment moment)
{
    Surface s = plainSurface(hit.colour * filmValue3(LOOK_BASE), 0.5, hit.normal);
    s.glow = filmValue3(LOOK_GLOW);
    return s;
}
```

- `hit.colour` is the per-piece colour attribute (`float3(1, 1, 1)` white by default).
- `import names;` exposes `OBJECT_<UPPER>`, track values `filmValue(VALUE_<UPPER>)`, and this look's values `filmValue(LOOK_<UPPER>)` / `filmValue3(LOOK_<UPPER>)`.

## `Surface` fields (types, units, and ranges)

`plainSurface(colour, roughness, normal)` fills all seven fields; override what you need:
- `float3 colour`: linear Rec.709 albedo (`0.0..1.0`).
- `float roughness`: `0.03` mirror to `1.0` matte.
- `float3 normal`: world-space unit normal (relief included).
- `float metal`: `0.0` dielectric to `1.0` metal.
- `float3 glow`: camera-visible linear self-emission (added directly to the pixel; triggers bloom above `1.0`). Does **not** cast light onto other objects — use `material.pane` or `light.small` to illuminate neighbours.
- `float mirror`: straight-on reflection share (`0.0..0.2`; `0.04` default for dry stone).
- `float chalk`: `0.0` smooth to `1.0` dusty edge brightening.

## Five film shader hooks

- `looks.<name>.surface` -> `Surface film_surface(Hit hit, float pixel, FilmMoment moment)`
  `pixel` is one pixel's width at the hit in metres; fade fine detail below `pixel`.
- `film.distance` -> `FieldPoint film_distance(float3 place, FilmMoment moment)`
  Returns `{ float distance; uint object; float3 pattern_point; }`. Required for `"build": {"kind": "field"}` (`scene.no_field`).
- `film.light` -> `float3 film_light(Hit hit, Surface surface, float3 view, float lit, Light light, FilmMoment moment)`
  Replaces engine lighting for each `Light` (`float3 way`, `uint index`, `float3 colour`). `lit` is `1` free or `0` shadowed.
- `film.picture` -> `float3 film_picture(uint2 pixel, FilmMoment moment)`
  The last pass over the finished picture: see `rendom guide pictures`.
- `film.air` -> `Air film_air(float3 place, FilmMoment moment)`
  Returns `{ float density; float3 glow; }` per metre, added to fog.

Only `film_distance` traces rays. Surface, light, and air shaders never trace.

## Includes, film operators, and compile errors

- `#include "helper.slang"` resolves relative to the shader file and the scene folder.
- Custom GPU-only motion operators are declared in `"film": {"operators": [...]}` and cannot write static attributes (`operator.writes_static`).
- Shader errors exit `5` with `shader.compile`, naming `file` and `line`.

Next: `rendom guide looking`, `rendom guide errors`.
