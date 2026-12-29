# Screens: Pictures and Videos in the Scene

Put a picture, numbered frames or a video on the front of a thing. It shines from there, lights what is around it, runs with the film, and breaks with its thing.

## Example

```sh gpu
rendom scene new --name screens_demo --by anna
rendom table make wide --builtin wall class=tower size=[11.25,1,20] yaw=30 on=ground with.stone=2 --by anna
rendom frame --at 0.5 --out out/wall.png
rendom screen wide out/wall.png bright=3 --by anna
rendom frame --at 1.0 --out out/screens.png
```

```json expect
{"ok": true, "command": "frame", "data": {"check": {"verdict": "pass"}}}
```

## Five values

- `screen wide a.mp4 b.mp4 start=hit`: one film after the other with a hard cut; `start=1.5,hit` gives each its own; `--add` puts more behind.
- `fit=fill` (default) cuts off what does not fit, `fit=whole` leaves dark bars; the answer says how many percent.
- `looks.wide_screen.values.bright` (default `1`): colours as in the source; `0` off, `3` burns out. A track dims it.
- `looks.wide_screen.values.gloss` (default `0.15`): `0` dull, `1` window glass that mirrors the room.
- `looks.wide_screen.values.cast` (default `1`): its light on people, walls and fog, coloured as the picture; `10` lets a dark film light a room, `0` none.

The picture lies on the front of the thing, its side towards `-y`; turn it with `yaw`. `looks.wide_screen.values.offset_x` and `offset_y` (default `0`, in screens) slide it across the face on a track and stop hard; `clear` (default `0`, `0..1`) turns the screen into clear glass that shows the room and fog behind where the picture is dark, with glowing edges. `speed=0.5` runs half as fast, `end=loop` begins again, `end=black` switches off; before `start` it is black glass. A video of 24 frames in a film of 24 shows each frame once. The files are copied into `pictures/` beside the scene. Changing one PNG there makes only the frames anew that show it. The finish would pale bright colours, so in a film with a screen `fade_colour` is `0` and `saturation` `1` unless the finish says them: colours then come out as in the source up to `215` of `255`, white as `239`. `exposure`, `bloom` and fog still change them.

## Picture

Run `rendom guide screens --picture` to write `screens.png` from the example above (a wall of blocks that shows a bright picture of itself, on every block its piece).

## Usual mistake

- The thing is deeper than wide, so the picture lies on its narrow side: exchange both and give `yaw=90`. The command warns of it.
