# Lights

Light a scene with key light, rim outlines, spotlight cones, and small point lamps under `"looks"`.

## Example

```sh
rendom scene new --name light_demo --by anna
rendom scene set looks.sun '{"preset":"moonlight","values":{"strength":2.2}}' looks.rim '{"preset":"silver_rim","values":{"strength":2.0,"draw":2.0}}' looks.lamp '{"kind":"light.small","values":{"place":[8,-8,10],"strength":250,"colour":[1.0,0.62,0.24]}}' --by anna
rendom scene add keep class=tower size=[10,10,22] on=ground look=earth --by anna
```

```json expect
{"ok": true, "command": "scene add", "data": {"rev": 3, "check": {"failed": 0}}}
```

## Five values

- `direction` (`key`, `rim`): vector pointing **towards** the light (`[-0.8, 0.4, 0.4]` high left behind; `[0.6, 0.7, 0.3]` back right).
- `strength`: brightness — `0` off, `1` soft moonlight, `2.5` clear key light, `6+` stark highlight (for `light.small`, brightness at 1 m).
- `size` (`key`, `rim`, degrees): `0.5` sharp shadows, `3` crisp filmic shadow edge, `20` soft overcast shadow.
- `draw` (`rim`, `key`): `0` natural wrap, `2` bright line tracing the silhouette edge (`draw_wide` sets its width).
- `angle` & `beam` (`spot`): cone width in degrees (`18` tight pool, `50` wide wash) and how strongly the beam shows in fog.

All values (`light.key`, `light.rim`, `light.spot`, `light.small`, `material.pane` `cast`): `rendom guide list materials key` (or `rim`, `spot`, `small`) and `rendom guide list presets`.

## Picture

Run `rendom guide lights --picture` to write `lights.png` from the example above (cool moonlight on the left, silver rim outline on the right, and warm lamp glow on the lower wall).

## Usual mistake

- Defining two `light.key` or two `light.rim` entries (`look.twice`): at most one `key` and one `rim` per scene; add extra lamps as `light.spot` or `light.small`.
- Using `material.plain` `glow` to illuminate nearby stone: `plain.glow` lights only itself; use `light.small` or `material.pane` with `cast > 0`.
