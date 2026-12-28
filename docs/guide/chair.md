# Recipe: A Chair from Parts

He says "build a wooden chair from parts and put three in a row" — define one part, check size, and repeat.

## Example

```text chair.txt
set looks.wood.kind material.plain looks.wood.values.colour [0.36,0.20,0.09] looks.wood.values.roughness 0.55
set parts.chair {"with":{"seat":{"unit":"m","range":[0.35,0.55],"default":0.45,"see":"seat height"}},"objects":[{"name":"legs","class":"free","size_reason":"chair base","size":["self-0.06","self-0.06","$seat"],"look":"wood"},{"name":"seat","class":"free","size_reason":"chair seat","size":["self","self",0.06],"on":"legs","look":"wood"},{"name":"back","class":"free","size_reason":"chair back","size":["self",0.06,"self-$seat-0.06"],"on":"seat","align":{"back":"seat"},"look":"wood"}]}
add chair_a class=furniture size=[0.46,0.46,0.9] on=ground part=chair
set s1.camera {} s1.camera.eye_z 1.1 s1.camera.round 25 s1.camera.vfov 34 s1.camera.want.chair_a.height 35
```

```sh gpu
rendom scene new --name chair_demo --by anna
rendom scene apply chair.txt --by anna
rendom size sheet chair_a --out out/chair_size.png
rendom scene repeat chair_a --count 3 --along x --gap 0.35 --by anna
rendom frame --at 0f --out out/chair.png
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- "Make it reusable": define `parts.chair` with knobs (`with.seat`) and `self` sizes (`rendom guide parts`).
- "Check the scale": give it `class=furniture` and run `rendom size sheet chair_a` beside a person (`rendom guide sizes`).
- "Put three in a row": `rendom scene repeat chair_a --count 3 --along x --gap 0.35` (`--around` builds a ring).
- "Change just the middle one": `rendom scene split chair_a --by anna`, then edit `chair_a_2.with.seat`.
- "Make the wood darker": `rendom scene set looks.wood.values.colour [0.18,0.09,0.04] --by anna` and redraw `rendom frame`.

## Picture

Run `rendom guide chair --picture` to write `chair.png` from the example above (three wooden chairs placed from one reusable part).

## Usual mistake

- Leaving a part axis without `self` (`part.box`) or editing `chair_a/2` before running `rendom scene split` (`part.member`).
