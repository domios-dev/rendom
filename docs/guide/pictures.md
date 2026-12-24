# Pictures: the same film in another style

One word redraws the finished picture as ink and wash, pencil, or a two-ink print. Scene, times and light stay as they are.

## Smallest example

```json
"film": {"picture": "wash"}
```

Take `"wash"`, `"pencil"`, `"plates"` (two inks on black) or `"black_plate"` (its black alone, on pale paper). `rendom guide list pictures` names them all, `rendom guide list pictures wash` their values.

## With values, snow and a track

```json
"film": {
  "picture": "plates",
  "picture_values": {"light": 0.6, "ink_two": [0.96, 0.64, 0.21]},
  "picture_spared": ["air_flake"]
},
"tracks": {
  "picture.slide_x": [{"at": 1.0, "value": 0.03, "ease": "out"}, {"at": 2.0, "value": 0}]
}
```

- `picture_spared`: up to four objects that get no line and stay bare, such as falling snow.
- A track moves one number, for example `picture.bare`. Colours stand still.

## The values that matter

| Style | Value | What one sees |
|---|---|---|
| wash | `bare` | more of the picture stays paper; paper is the light |
| wash | `dark` | deeper shadows |
| wash | `line` | a wider ink outline; 0 draws none |
| plates | `light` | more solid first ink, less black |
| plates | `slide_x` | the gold plate slips to the side, held on twos; 0 is in register |

`px of 1920` are pixels of a picture 1920 high: a draft shows the same strokes as the final. A warm sky turns the wash rose and gold by itself.

## Usual mistakes

- Snow becomes black dots: name it in `picture_spared`.
- No outline far away: things more than three times further than `far` (metres) have none.

## A style of your own

`"picture": "my.slang"`, beside the scene. It must hold this one function; `import finished;` gives what it may read (colour, light, things, edges, fog), and `filmValue(LOOK_<UPPER>)` your `picture_values`.

```slang
import film;
import finished;
float3 film_picture(uint2 pixel, FilmMoment moment)
{
    Edges e = pictureEdges(int2(pixel));
    return e.outline < 1.5 ? float3(0.0) : pictureColour(int2(pixel));
}
```

Next: `rendom guide shaders`, `rendom guide looking`.
