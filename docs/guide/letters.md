# Words in the Scene

Set a line of text as solid letters or as a flat sign. It stands, moves, is lit and throws a shadow like any other thing.

## Example

```sh gpu
rendom scene new --name words_demo --by anna
rendom scene letters add title text="NORTH\nWIND" height=0.8 depth=0.2 on=ground yaw=-25 --by anna
rendom scene set s1.camera "{}" s1.camera.eye_z 1.2 s1.camera.vfov 30 s1.camera.want.title.height 30 --by anna
rendom frame --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `height`: metres of a capital letter. The command measures the words and writes `size` itself.
- `depth`: metres, default `0.14` of the height; `0` is a flat sign, lit by a look with `glow`. `bevel` rounds the edges, in metres.
- `font`: `plain`, `written` (both with Cyrillic), or a `.ttf` or `.otf` file beside the scene. A letter the font lacks is refused by name.
- `text`: `\n` begins a new line, or `width=3` breaks lines at 3 metres; `text_align=left`.
- `weight`, `spacing`, `line_gap`: thicker strokes (`-1` to `1`), wider gaps, distance of the lines in letter heights.

Every other key is one of `scene add`: `on`, `at`, `yaw`, `look`, `seen`. A sign on a wall: `on=ground front_of=wall lift=3 hangs="on the wall"`. Motion: `rendom guide motions`; words fly as one thing. The words lie in a file of the film, `letters/NAME.<digest>.rdl`; the font is not copied.

The answer of `rendom frame` has `data.letters` with `warnings`: `cut_off` at the edge of the picture, `near_edge` (within 5 % of it), `too_weak` against what is behind, `hidden`.

## Picture

Run `rendom guide letters --picture` to write `letters.png` from the example above (two lines of solid words with their shadow).

## Usual mistake

- Removing words to write others: `scene letters set title text="SOUTH"` changes text, `font` or `height`, and place, look, motion and tracks stay.
