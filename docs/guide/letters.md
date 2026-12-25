# Words in the Scene

Set a line of text as solid letters or as a flat sign. It stands, moves, is lit and throws a shadow like any other thing.

## Example

```sh gpu
rendom scene new --name words_demo --by anna
rendom scene add wall class=wall size=[9,0.4,5] on=ground look=slate --by anna
rendom scene set looks.slate.kind material.slate looks.warm.kind material.plain looks.warm.values.colour [1,0.6,0.25] looks.warm.values.glow [5,2.2,0.7] --by anna
rendom scene set s1.camera "[{\"at\": 0, \"pos\": [0, -16, 2.4], \"target\": [0, 0, 2.6], \"vfov\": 30}]" --by anna
rendom scene letters add title text="NORTH\nWIND" height=0.8 depth=0.2 on=ground front_of=wall gap=1.2 yaw=-25 --by anna
rendom scene letters add sign text="Hotel" font=written height=0.7 depth=0 look=warm on=ground front_of=wall gap=0.02 lift=3 hangs="on the wall" --by anna
rendom frame --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `height`: metres of a capital letter. The command measures the words and writes `size` itself.
- `depth`: metres, default `0.14` of the height; `0` is a flat sign. `bevel` rounds the edges, in metres.
- `font`: `plain`, `written` (both with Cyrillic), or a `.ttf` or `.otf` file beside the scene. A letter the font lacks is refused by name.
- `text`: `\n` begins a new line, or `width=3` breaks lines at 3 metres; `text_align=left`.
- `weight`, `spacing`, `line_gap`: thicker strokes (`-1` to `1`), wider gaps, distance of the lines in letter heights.

Every other key is one of `scene add`: `on`, `front_of`, `at`, `yaw`, `look`, `seen`. Motion: `rendom guide motions`; words fly as one thing. The words lie in a file of the film, `letters/NAME.<digest>.rdl`; the font is not copied.

The answer of `rendom frame` has `data.letters` with `warnings`: `cut_off` at the edge of the picture, `near_edge` (within 5 % of it), `too_weak` against what is behind, `hidden`.

## Picture

Run `rendom guide letters --picture` to write `letters.png` from the example above (solid words before a wall, a lit sign on it).

## Usual mistake

- Another text for the same words: `scene rm title`, then `letters add` again with all values; motion and tracks of the old one are gone.
