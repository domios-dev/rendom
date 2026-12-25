"""A meadow from three tufts, each stored once: 5,000 copies with their own place, size, turn, lean, seed and tone, in
wind that runs over them.

    py examples/meadow/make_meadow.py [COPIES]      writes meadow.scene.json and time.json beside this file
    rendom frame --scene examples/meadow/meadow.scene.json --at 0f --quality look
"""
import json, math, pathlib, random, sys

HERE = pathlib.Path(__file__).parent
BLADES = (42, 30, 24)              # of each tuft: a full one, a loose one, a short one
HEIGHT = (0.34, 0.42, 0.2)
near = lambda v, n=4: [round(x, n) for x in v]


def turn(yaw, lean):
    """First `lean` round X, then `yaw` round Z."""
    s, c, ls, lc = math.sin(yaw / 2), math.cos(yaw / 2), math.sin(lean / 2), math.cos(lean / 2)
    return near([c * ls, s * ls, s * lc, c * lc], 6)


def tuft(dice, blades, height):
    """Blades that stand close at the foot and part towards the top. Each is three boxes that
    grow narrower and bend on: it is small in the picture, and a silhouette is all one sees."""
    rows = []
    for _ in range(blades):
        yaw, out = dice.uniform(0, 2 * math.pi), abs(dice.gauss(0, 0.28))
        long, wide = height * dice.uniform(0.55, 1.1), dice.uniform(0.006, 0.013)
        r = 0.09 * math.sqrt(dice.random())
        a = dice.uniform(0, 2 * math.pi)
        foot = [r * math.cos(a), r * math.sin(a), 0.0]
        for share, lean, width in ((0.45, out, wide), (0.33, out * 1.7 + 0.06, 0.7 * wide), (0.28, out * 2.6 + 0.16, 0.32 * wide)):
            # a box leans against -Y when it is turned round X; its middle follows
            up = [math.sin(lean) * math.sin(yaw), -math.sin(lean) * math.cos(yaw), math.cos(lean)]
            half = share * long / 2
            rows.append((near([f + u * half for f, u in zip(foot, up)]), turn(yaw, lean), near([width, 0.003, 2 * half]),
                         near([dice.uniform(0.8, 1.15)] * 3, 3)))
            foot = [f + u * 2 * half * 0.97 for f, u in zip(foot, up)]
    return {"id": {"u32": list(range(1, len(rows) + 1))}, "rest_place": {"vec3": [r[0] for r in rows]},
            "rest_turn": {"turn": [r[1] for r in rows]}, "full_size": {"vec3": [r[2] for r in rows]},
            "colour": {"vec3": [r[3] for r in rows]}}


def meadow(dice, count):
    """Places with some room between neighbours; patches of high and low grass, of green and straw."""
    wide, deep = 15.0, 22.0
    wave = [(dice.uniform(0.15, 0.5), dice.uniform(0, 6.3), dice.uniform(0, 6.3)) for _ in range(4)]
    patch = lambda x, y, shift: sum(math.sin(k * x * math.cos(a + shift) + k * y * math.sin(a + shift) + p) for k, a, p in wave) / 4
    rows = []
    cell = math.sqrt(wide * deep / count)
    nx, ny = int(wide / cell), int(deep / cell) + 1
    for i in range(count):
        x, y = -wide / 2 + (i % nx + dice.random()) * wide / nx, -7 + (i // nx + dice.random()) * deep / ny
        high, straw = patch(x, y, 0.0), patch(x, y, 2.0)
        scale = max(0.45, 1.0 + 0.45 * high + dice.gauss(0, 0.16))
        tone = dice.uniform(0.75, 1.15)
        colour = [tone * (1.0 + 0.5 * max(straw, 0)), tone * (1.0 + 0.12 * straw), tone * (1.0 - 0.3 * straw)]
        wind = 0.12 + 0.1 * patch(x, y, 4.0)
        rows.append((dice.choices((0, 1, 2), (5, 4, 3 - 2 * high))[0], [x, y - 4, -0.3], turn(dice.uniform(0, 2 * math.pi), 0),
                     round(scale, 3), near([wind + dice.gauss(0, 0.06), dice.gauss(0, 0.06), 0], 3), near(colour, 3)))
    return {"id": {"u32": list(range(1, count + 1))}, "variant": {"u32": [r[0] for r in rows]},
            "rest_place": {"vec3": [near(r[1]) for r in rows]}, "rest_turn": {"turn": [r[2] for r in rows]},
            "scale": {"f32": [r[3] for r in rows]}, "lean": {"vec3": [r[4] for r in rows]}, "colour": {"vec3": [r[5] for r in rows]}}


def scene(count):
    dice = random.Random(11)
    names = ["tuft_full", "tuft_loose", "tuft_short"]
    thing = lambda name, look, size, at, build, kind="block": {"name": name, "class": kind, "size_reason": "a meadow to look at",
                                                 "size": size, "at": at, "look": look, "build": build}
    models = {name: [thing(name.replace("tuft", "blades"), "grass", [0.5, 0.5, h], [0, 0, 0], {"kind": "pieces", "table": tuft(dice, n, h)})]
              for name, n, h in zip(names, BLADES, HEIGHT)}
    return {
        "schema": "rendom.scene/1", "name": "meadow", "frame": [1080, 1920], "seed": 5,
        "models": models,
        "objects": [
            thing("grass_field", "grass", [15, 22, 0.6], [0, 4, 0.3], {"kind": "copies", "of": names, "table": meadow(dice, count),
                   "operators": [{"name": "wind", "operator": "sway", "set": {"wind": [4, 1.5, 0]}}]}),
            thing("ground", "soil", [15, 22, 0.1], [0, 4, -0.05], {"kind": "plane"}, "stage"),
        ],
        "looks": {
            "key": {"kind": "light.key", "values": {"direction": [-0.55, 0.6, 0.58], "colour": [1.0, 0.86, 0.66], "strength": 5.0}},
            "sky": {"kind": "light.sky", "values": {"low": [0.5, 0.42, 0.34], "high": [0.12, 0.2, 0.36], "fill": [0.3, 0.38, 0.5]}},
            "grass": {"kind": "material.plain", "values": {"colour": [0.06, 0.1, 0.025], "roughness": 0.6}},
            "soil": {"kind": "material.plain", "values": {"colour": [0.007, 0.0065, 0.004], "roughness": 0.95}},
        },
        "shots": [{"name": "main", "from": 0, "to": 3, "shutter": 0.5, "camera": [
            {"at": 0, "pos": [0, -8.4, 1.15], "target": [0, 2, 0.55], "vfov": 34}]}],
    }


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    text = json.dumps(scene(count)) + "\n"
    (HERE / "meadow.scene.json").write_text(text, encoding="utf-8", newline="\n")
    (HERE / "time.json").write_text(json.dumps({"rate": [24, 1], "end": 144000, "strikes": {}}) + "\n", encoding="utf-8", newline="\n")
    print(count, "copies,", sum(3 * n for n in BLADES), "bodies stored,", len(text), "bytes")
