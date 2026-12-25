# Camera and Shots

A film is a list of ordered shots that do not overlap. Each shot has a camera. Say what it shall show, and it finds its own place; or give its place yourself.

## Example: a camera from wishes

```sh
rendom scene set main.camera '{"eye_z":2.2,"vfov":34,"want":{"cube":{"height":20,"x":60},"horizon_y":45}}' --by anna
rendom camera solve main
```

```json expect
{"ok": true, "command": "camera solve", "data": {"shot": "main", "pos": [0, 0, 0], "target": [0, 0, 0], "vfov": 34, "wishes": [{"what": "cube.height", "asked": 20, "got": 20}]}}
```

- `want`: one thing or one group (`rendom scene add castle members='["main","west"]'`), and what of the picture it shall take. `height`: how high it is there. `x`: where its middle is. `horizon_y`: where the horizon is, from the top (45 if left out).
- **The picture runs from 0 to 100**: `x` from left to right, `y` from top to bottom. All commands count so.
- `eye_z`: height of the camera in metres. `vfov`: how many degrees it sees from bottom to top (30 to 40 is a natural lens). `round` (default `0`, from the front): degrees that the camera walks round the thing, above zero to the right. `35` with a higher `eye_z` is a three-quarter view: `rendom scene set main.camera.round 35 main.camera.eye_z 4 --by anna`.

**The edge.** A wide thing can meet its wishes and still be cut at the sides. `rendom camera solve` then answers `cut_by_the_edge` with the height that fits.

**A wish is kept.** If the thing becomes larger, the camera goes back, and it stays as high in the picture. The answer of a change says so (`cameras_moved`, `wishes_kept`). To show the new size, change the wish: `rendom scene set main.camera.want.cube.height 26 --by anna`; the answer names the largest height that fits.

## Example: a camera by numbers, in motion

```sh
rendom scene set main.camera '[{"at":0,"pos":[0,-10,2.5],"target":[0,0,1],"vfov":34,"ease":"smooth"},{"at":2,"pos":[2,-8,2.2],"target":[0,0,1],"vfov":34}]' --by anna
rendom scene set main.camera.0.pos.y -9 main.shutter 0.5 --by anna
```

```json expect
{"ok": true, "command": "scene set", "data": {"cameras_moved": [{"shot": "main", "pos": [[0, -10, 2.5], [0, -9, 2.5]]}]}}
```

- `at`: seconds or a strike (`"box.hit+0.2"`), each later than the one before.
- `pos`: place of the camera. `target`: the point in the middle of the picture, not straight above or below `pos`.
- `focus` (default `1.0`): metres to what is sharp. `aperture` (default `0`): opening of the lens in metres; at `0` everything is sharp.
- `shift` (default `[0, 0]`): shares of the picture height; `[0, 0.25]` shows more sky and keeps walls upright.
- `ease` (default `"line"`): `"line"`, `"hold"`, `"smooth"`, `"in"`, `"out"` (or `"stop"`), `"spline"`.
- Keys may have wishes too; between them the camera flies.

## Shots

`rendom scene add close from=2 to=4 camera.eye_z=1.5 camera.vfov=30 camera.want.cube.height=30 --by anna`

- `from`, `to`: seconds or strikes. `shutter` (default `0`): share of a frame that is open; `0.5` is the usual blur of motion.
- At `d` metres the picture is `2 * d * tan(vfov / 2)` metres high, and as wide as `frame` says.

Next: `rendom guide time`, `rendom guide looking`.
