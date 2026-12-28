# Model Rounds

Compare mesh or parts methods on one grazing-light sheet, edit regions or parts in batches, and check quality under a turning light.

## Example

```text lantern.parts.json
{"name":"lantern","uv_size":512,"parts":[{"name":"base","primitive":{"kind":"board","size_m":[0.6,0.6,0.16]},"at_m":[0,0,0.08],"bevel_mm":14,"bevel_segments":2},{"name":"body","primitive":{"kind":"board","size_m":[0.4,0.4,0.44]},"at_m":[0,0,0.34],"bevel_mm":12,"bevel_segments":2}]}
```

```sh
rendom model try lantern.parts.json --ways base,bevel:6mm,seg:1 --cpu --out round1
rendom model edit round1/A.parts.json --do "body bevel 16mm" --cpu --out round2
rendom model recall round2 --round 1 --out round1-exact.glb --json
```

```json expect
{"ok": true, "command": "model recall", "data": {"round": 1}}
```

## Five values

- `try`: compares up to eight methods or part settings on one grazing-light sheet, with wire zoom, stars, error and labelled regions.
- `mix`: combines chosen regions from `try` columns by name, number (`r3`) or picture box (`B:40,55,60,70`) on shared closed borders.
- `edit`: runs a semicolon list of region or part edits in one command, returning a before/after sheet and saved history.
- `tune`: searches within a goal (`triangles<N, error<Nmm, no stars`) and time budget, stopping when met or no longer improving.
- `turn`: circles a grazing light across eight angles against a heavy mesh and writes a strip plus `turn.mp4`.

Every round enforces the model rules: open edges, flat stars, razor edges, excessive triangles, coplanar fighting faces and shallow bevel pokes are marked `not good enough` with a cure. Keep a model warm in memory with `rendom serve --model FILE.glb`, and restore any older round byte for byte with `rendom model recall DIR --round N --out FILE.glb`.

## Picture

Run `rendom guide rounds --picture` to write `rounds.png` from the example above (a before/after grazing-light sheet with diagnostic tiles).

## Usual mistake

- Accepting a mesh whose formula error dropped while two parts fight in one plane: check the sheet rings and apply the reported cure.
