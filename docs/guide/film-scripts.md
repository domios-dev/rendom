# Direct a Film

Send a box to a lamp, turn on the light as it arrives, and move the camera with it.

## Example

Save these three files in an empty folder.

```json scene
{
  "schema": "rendom.scene/1", "name": "arrival", "frame": [960,540], "seed": 7,
  "looks": {
    "floor": {"kind":"material.plain","values":{"colour":[0.19,0.22,0.26],"roughness":[0.75]}},
    "blue": {"kind":"material.plain","values":{"colour":[0.07,0.32,0.6],"roughness":[0.35]}},
    "brass": {"kind":"material.plain","values":{"colour":[0.55,0.35,0.13],"roughness":[0.3]}},
    "glow": {"kind":"light.small","values":{"colour":[1,0.62,0.26],"place":[2.2,-0.05,1.1],"strength":[0]}},
    "key": {"kind":"light.key","values":{"colour":[0.65,0.76,1],"strength":[0.75]}}
  },
  "objects": [
    {"name":"ground","class":"stage","at":[0,0,-0.1],"size":[20,20,0.2],"look":"floor","build":{"kind":"plane"}},
    {"name":"box","class":"block","at":[0,0,0.3],"size":[0.6,0.6,0.6],"look":"blue"},
    {"name":"lamp","class":"block","at":[2.2,0,0.45],"size":[0.24,0.24,0.9],"look":"brass"}
  ],
  "scripts": [{"name":"night","file":"arrival.luau","api":1}],
  "shots": [{"name":"s1","from":0,"to":10,"camera":[
    {"at":0,"pos":[0.2,-4,2.4],"target":[0.7,0,0.3],"vfov":40},
    {"at":"arrival.ends","pos":[1.6,-3.3,1.7],"target":[1.6,0,0.4],"vfov":40}
  ]}]
}
```

```json time
{"rate":[24,1],"end":480000,"strikes":{}}
```

```text arrival.luau
local box = actor "box"
local lamp = thing "lamp"
local walk = box:walk_to(lamp, {name = "arrival", from = 1, stop = 0.6})
box:stand {from = walk.ends, face = lamp}
local phase = rand("lamp")
track("glow.strength", function(t)
    if t < walk.ends then return 0 end
    return 7 + 2 * wobble(7 * t + phase)
end)
```

```sh
rendom script check
rendom scene script list
```

```sh gpu
rendom sheet --at 0,1.5,3 --quality fast_half --out out/arrival.png
```

A thing can be a goal and an actor. Replace the walk and stand with this relay.

```lua
local walk = box:walk_to(lamp, {from = 1, stop = 0.6})
actor("lamp"):walk_to({3.2,0,0.45}, {from = walk.ends})
```

`box:stand {at = {0,0,0.3}, face = lamp}` sets both. The next walk starts there.
A point is `{x,y,z}`. Height is the middle of the thing.
The default pace is 1.4 metres per second.
`wobble(x)` can reach −1 and stays below 1.
Set the value outside a span too. A switch on arrival with `{steps = true}` can be one sample late.

```lua
track("glow.strength", function(t)
    return (t >= walk.ends and t < walk.ends + 2) and (7 + wobble(t)) or 0
end)
```

Track memory can escape detection when it changes only between the ticks checked again. The cost of thousands of `stand` calls grows quadratically.

## Five values

- Run `rendom play`. Change `walk_to(lamp,` to `walk_to({1,-1,0.3},` and save. The box heads to the new point.
- `by = {{1,1,0.3}}` adds a waypoint. `pace = 2` means metres per second. `starts` and `ends` are seconds. Name an act for camera keys.
- `box:stand {from = walk.ends, at = {1,1,0.3}}` sets a place. `lamp:place(2).middle` reads a place at two seconds, after its acts are declared.
- `rendom scene script add night arrival.luau --by anna` attaches a script. Remove keys using its strikes before `rendom scene script rm night --by anna`.
- `rendom script check` compares two fresh performances. For a file before adding it, use `rendom script check arrival.luau --film`. Same build and platform only.

## Picture

Run `rendom guide film-scripts --picture` to see the camera framing before, during, and after the glide.

## Usual mistake

- If you misspell `stop`, the window points to the script line and keeps playing the last good film.
