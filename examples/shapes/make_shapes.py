"""A town of towers, rocks, arches, columns and domes by name. The film has no shader of its own.

    py examples/shapes/make_shapes.py [COUNT] [move] [one]     writes shapes.scene.json and time.json beside this file
    rendom frame --scene examples/shapes/shapes.scene.json --at 1

COUNT things (60) share the same ground, so 1, 60 and 300 of them fill about the same part of the picture. `move` pushes
them about and changes a value of each while the film runs. `one` is for comparing times: the same things in a single
distance function of the film, each one asked at every step of a ray.
"""
import json, math, random, shutil, sys
from pathlib import Path

HERE = Path(__file__).parent
KIT = HERE / "../../crates/rendom-kit/slang/rendom/kit"
words = sys.argv[1:]
COUNT = next((int(word) for word in words if word.isdigit()), 60)
MOVE, ONE = "move" in words, "one" in words
WIDE, DEEP, SECONDS = 26.0, 44.0, 2.0
dice = random.Random(11)

# of each kind: its values, how much deeper and higher than wide it is, and the value that moves
KINDS = {
    "round_tower": (lambda: {"taper": dice.uniform(0, 0.4), "crenels": dice.randint(6, 16)}, (1, 1), (1.6, 3.0), "taper", (0.0, 0.5)),
    "rock": (lambda: {"sharp": dice.uniform(0.2, 1), "faces": dice.randint(6, 13), "parts": dice.randint(1, 3)}, (0.7, 1), (0.8, 3.4), "sharp", (0.2, 0.9)),
    "arch": (lambda: {"opening": dice.uniform(0.45, 0.7), "pointed": dice.choice((0, 0.6, 1))}, (0.25, 0.4), (0.8, 1.4), "opening", (0.3, 0.7)),
    "column": (lambda: {"flutes": dice.randint(0, 24)}, (1, 1), (3.0, 4.0), "taper", (0.0, 0.3)),
    "dome": (lambda: {"drum": dice.uniform(0.1, 0.4), "ribs": dice.randint(0, 12)}, (1, 1), (0.6, 1.1), "drum", (0.1, 0.6)),
}
NAMES = list(KINDS)
LOOKS = ("sand", "slate", "chalk")
short = lambda v: [round(x, 3) for x in v]


def things():
    across = max(1, round(math.sqrt(COUNT * WIDE / DEEP)))
    rows = math.ceil(COUNT / across)
    cell = min(WIDE / across, DEEP / rows)
    for n in range(COUNT):
        kind = NAMES[n % 5]
        values, deep, high, moved, (low, top) = KINDS[kind]
        wide = cell * dice.uniform(0.45, 0.62) * (0.45 if kind == "column" else 1)
        size = short([wide, wide * dice.uniform(*deep), wide * dice.uniform(*high)])
        at = short([(n % across - (across - 1) / 2) * WIDE / across, (n // across + 0.5) * DEEP / rows, size[2] / 2])
        thing = {
            "name": f"{kind}_{n + 1}", "class": "free", "size_reason": "a part of the town", "hangs": "it is pushed about",
            "size": size, "at": at, "yaw": round(dice.uniform(-40, 40), 1), "look": dice.choice(LOOKS),
            "build": {"kind": "field", "shape": kind, "set": {k: round(v, 3) for k, v in values().items()}, "seed": n},
        }
        yield thing, moved, (low, top)


def one_field(town):
    """The same town as one function: what a film had to write before it could name shapes."""
    folder = HERE / "rendom/kit"
    folder.mkdir(parents=True, exist_ok=True)
    for file in KIT.glob("*.slang"):
        shutil.copy(file, folder)
    # the default of each value stands in the crate; the page of the guide names them too
    default = {"round_tower": dict(taper=0.1, crown=0.14, crenels=12), "rock": dict(sharp=0.45, faces=11, parts=1, soft=0.12, ledges=0),
               "arch": dict(opening=0.6, height=0.75, pointed=0, frame=0.15), "column": dict(taper=0.12, flutes=20, deep=0.6),
               "dome": dict(drum=0.2, ribs=8, rib=0.5)}
    text = ["// made by make_shapes.py", "import names;"]
    for kind, values in default.items():
        own = "".join(part.title() for part in kind.split("_")) + "In"
        text += [f"struct {own} {{ float3 size; uint seed; {' '.join(f'float {name};' for name in values)} }};",
                 f'#include "rendom/kit/{kind}.slang"']
    text += ["float3 turned(float3 p, float s, float c) { return float3(c * p.x + s * p.y, c * p.y - s * p.x, p.z); }",
             "FieldPoint film_distance(float3 place, FilmMoment moment)", "{", "    float far = 1e9;",
             f"    float t = {'moment.tick / 48000.0' if MOVE else '0.0'};"]
    for n, (thing, moved, (low, top)) in enumerate(town):
        kind, size, at = thing["build"]["shape"], thing["size"], thing["at"]
        own = "".join(part.title() for part in kind.split("_")) + "In"
        values = default[kind] | thing["build"]["set"]
        yaw = math.radians(thing["yaw"])
        push = f" - 0.3 * float3(sin(t * 3.0 + {n}.0), cos(t * 2.0 + {n}.0), 0.0)" if MOVE else ""
        listed = [f"lerp({low}, {top}, 0.5 * t)" if MOVE and name == moved else f"{float(value)}" for name, value in values.items()]
        text.append(f"    {{ {own} my = {{ float3({', '.join(map(str, size))}), {thing['build']['seed']}u, {', '.join(listed)} }}; "
                    f"far = min(far, {kind}(turned(place - float3({', '.join(map(str, at))}){push}, {math.sin(yaw):.6f}, {math.cos(yaw):.6f}), my)); }}")
    text += ["    return { far, OBJECT_TOWN, place };", "}"]
    (HERE / "one.slang").write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    return [{"name": "town", "class": "free", "size_reason": "a whole town", "hangs": "it is a field", "size": [WIDE + 12, DEEP + 12, 60],
             "at": [0, DEEP / 2, 30], "look": "sand", "build": {"kind": "field"}}]


town, tracks = list(things()), {}
objects = [thing for thing, *_ in town]
if ONE:
    objects = one_field(town)
elif MOVE:
    for thing, moved, (low, top) in town:
        tracks[f"{thing['name']}.{moved}"] = [{"at": 0, "value": low}, {"at": SECONDS, "value": top}]
        thing["build"]["operators"] = [{"name": "push", "operator": "noise", "set": {"amount": 0.3, "period": 1.5, "swirl": 3}}]

look = lambda kind, **values: {"kind": kind, "values": values}
ground = {"name": "ground", "class": "stage", "size": [4000, 4000, 0.2], "at": [0, 0, -0.1], "look": "earth", "build": {"kind": "plane"}}
scene = {
    "schema": "rendom.scene/1", "name": "shapes", "frame": [1080, 1920], "seed": 11,
    **({"film": {"distance": "one.slang"}} if ONE else {}),
    "objects": [ground, *objects],
    "looks": {
        "earth": look("material.plain", colour=[0.1, 0.095, 0.085], roughness=0.9),
        "sand": look("material.plain", colour=[0.42, 0.33, 0.22], roughness=0.8),
        "slate": look("material.plain", colour=[0.16, 0.18, 0.21], roughness=0.6),
        "chalk": look("material.plain", colour=[0.55, 0.53, 0.48], roughness=0.85),
        "sun": look("light.key", direction=[-0.75, -0.45, 0.5], colour=[1, 0.9, 0.76], strength=3),
        "sky": look("light.sky", low=[0.4, 0.5, 0.62], high=[0.12, 0.22, 0.42], fill=[0.16, 0.19, 0.25])},
    "tracks": tracks,
    "shots": [{"name": "s1", "from": 0, "to": SECONDS, "shutter": 0.5 if MOVE else 0,
               "camera": [{"at": 0, "pos": [-9, -30, 21], "target": [-0.5, 14, 1], "vfov": 47}]}],
}
(HERE / "shapes.scene.json").write_text(json.dumps(scene, indent=1), encoding="utf-8", newline="\n")
(HERE / "time.json").write_text(json.dumps({"rate": [24, 1], "end": round(48000 * SECONDS), "strikes": {}}), encoding="utf-8", newline="\n")
print(f"{COUNT} things{' that move' if MOVE else ''}{' in one field' if ONE else ''}")
