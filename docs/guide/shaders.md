# Film Shaders and Custom Operators

Write custom Slang shaders beside `scene.json` for surfaces, light, air, post, or operators; bake solid distance forms to models.

## Example

File `glow.slang`:

```slang glow.slang
import film;
import hit;
import names;
Surface film_surface(Hit hit, float pixel, FilmMoment moment) {
    Surface s = plainSurface(hit.colour * float3(0.7, 0.42, 0.12), 0.4, hit.normal);
    s.glow = filmValue3(LOOK_GLOW);
    return s;
}
```

```sh gpu
rendom scene new --name shader_demo --by anna
rendom scene set looks.lit.kind material.film looks.lit.surface glow.slang looks.lit.values.glow [2,0.8,0.1] --by anna
rendom scene add keep class=tower size=[10,10,18] on=ground look=lit --by anna
rendom frame --scene scene.json --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `looks.<name>.surface` (`material.film`): Slang file beside `scene.json` with `Surface film_surface(Hit, float pixel, FilmMoment)`; fade detail below `pixel`.
- `import names;`: `OBJECT_<UPPER>`, tracks `filmValue(VALUE_<UPPER>)`, look values `filmValue3(LOOK_<UPPER>)`, and `piece_heat(hit)`: column `heat` of the piece, or what an operator writes there.
- `film.distance`: `FieldPoint film_distance(float3 place, FilmMoment)` in `[right, away from the camera, up]` metres for `build.kind="field"` without `shape` (`scene.no_field`).
- `film.light` & `film.air`: replace per-light shading (`lit`, `Light`) or add volumetric `{density, glow}` without tracing rays.
- `film.picture` & `film.operators`: custom post pass (`film_picture`) or GPU motion operators (static writes fail with `operator.writes_static`).

A look's `bands` are its colours from shadow to light, at most 8: `[[0.1,0.1,0.2],[0.8,0.7,0.5,0.4]]`. A fourth number is the light at which one begins. The shader reads one with `filmBand(light)`; `--quality raw` draws with them and compiles no surface. Give every `static` a first value; arrays and structs with an array are not zeroed.

Solid things are 3D models (`rendom guide meshes`); keep `film.distance` only where it measures faster or for things that flow, else bake it (`rendom bake form`).

What is there already: `rendom scene show`. More: `rendom guide pictures`, `rendom guide motions`, `rendom guide materials`.

## Picture

Run `rendom guide shaders --picture` to write `shaders.png` from the example above (a tower shaded by custom `glow.slang`).

## Usual mistake

- Broken `#include` or syntax error (`shader.compile`, exit `5`), or expecting `Surface.glow` to cast bounce light (use `light.small` or `material.pane`).
