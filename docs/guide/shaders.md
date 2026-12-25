# Film Shaders and Custom Operators

Write custom Slang shaders beside `scene.json` when built-in looks, lighting, fog, or geometry are not enough.

## Example

```json scene
{
  "schema": "rendom.scene/1", "name": "shader_demo", "frame": [1080, 1920], "seed": 1,
  "objects": [
    {"name": "floor", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "ground", "build": {"kind": "plane"}},
    {"name": "lantern", "class": "block", "size": [0.8, 0.8, 1.0], "at": [0, 0, 0.5], "look": "glow"}
  ],
  "looks": {
    "ground": {"kind": "material.plain", "values": {"colour": [0.03, 0.035, 0.045], "roughness": 0.6}},
    "glow": {"kind": "material.film", "surface": "lantern.slang", "values": {"base": [0.7, 0.42, 0.12], "glow": [1.4, 0.65, 0.12]}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "colour": [1.0, 0.93, 0.84], "strength": 2.4}}
  },
  "shots": [{"name": "s1", "from": 0, "to": 1, "camera": [{"at": 0, "pos": [0, -5, 1.5], "target": [0, 0, 0.5], "vfov": 34}]}]
}
```

```slang lantern.slang
import film;
import hit;
import names;
Surface film_surface(Hit hit, float pixel, FilmMoment moment) {
    Surface s = plainSurface(hit.colour * filmValue3(LOOK_BASE), 0.4, hit.normal);
    s.glow = filmValue3(LOOK_GLOW);
    return s;
}
```

## Five values

- `surface` (`material.film`): Slang file beside `scene.json` with `Surface film_surface(Hit hit, float pixel, FilmMoment moment)`; `plainSurface(colour, roughness, normal)` sets defaults (`metal 0`, `glow 0`, `mirror 0.04`, `chalk 0`; fade detail below `pixel`; assign to an existing object with `lantern.look glow`).
- `import names;`: exposes `OBJECT_<UPPER>`, tracks `filmValue(VALUE_<UPPER>)`, and this look's values `filmValue(LOOK_<UPPER>)` / `filmValue3(LOOK_<UPPER>)`; `#include` resolves beside the shader and scene.
- `film.distance`: `FieldPoint film_distance(float3 place, FilmMoment moment)` in `[right, away from the camera, up]` metres — required for `"build": {"kind": "field"}` (`scene.no_field`); the only hook that traces rays.
- `film.light` & `film.air`: replace per-light shading (`lit`, `Light`) or add volumetric `{density, glow}` per metre without tracing rays.
- `film.picture` & `film.operators`: custom post pass (`film_picture`) or GPU-only motion operators (writing static attributes fails with `operator.writes_static`).

What is there already: `rendom scene show`. All values: `rendom guide pictures`, `rendom guide motions`, `rendom guide materials`.

## Picture

Run `rendom guide shaders --picture` to write `shaders.png` from the example above (the custom `lantern.slang` glowing amber block on the dark ground).

## Usual mistake

- Expecting `Surface.glow` to light nearby objects: `glow` is camera-visible self-emission only; use `material.pane` or `light.small` to illuminate neighbours.
- Broken `#include` or syntax error (`shader.compile`, exit 5): the JSON error names the exact `file` and `line`.
