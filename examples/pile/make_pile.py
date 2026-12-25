"""A round tower of 10,000 stones: a script builds it, then it breaks and falls onto a stony hill.

    py examples/pile/make_pile.py [stones] [side]           writes pile.scene.json, time.json and tables/ beside this file
    rendom bake --scene examples/pile/pile.scene.json          calculates the fall once
    rendom render final --scene examples/pile/pile.scene.json --out out/pile

All sizes in metres. The tower stands at zero; the hill is hill.slang.
"""
import hashlib, json, math, random, sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).parent
COUNT = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
SIDE = float(sys.argv[2]) if len(sys.argv) > 2 else 200.0      # the side of the foot that is blown, in degrees: 200 left, 20 right
SECOND = 48_000
RINGS, COURSE, LONG, DEEP, JOINT = 3, 0.36, 0.62, 0.44, 0.012   # rings of stones in the wall, row, stone, gap
OUTER = 4.6 * max(1.0, (COUNT / 10_000) ** (1 / 3))
FOOT = 1.0                                                      # top of the flat place on the hill
dice = random.Random(5)


def stones():
    row = 0
    while True:
        for ring in range(RINGS):
            radius = OUTER - (ring + 0.5) * DEEP
            inner = radius - 0.5 * DEEP
            around = max(8, round(2 * math.pi * radius / LONG))
            wide = 2 * inner * math.tan(math.pi / around) - JOINT      # neighbours touch at their inner corners at most
            for n in range(around):
                angle = 2 * math.pi * (n + 0.5 * (row + ring) % 1) / around
                yield radius, angle, FOOT + (row + 0.5) * COURSE, (wide, DEEP - JOINT, COURSE - 0.002)
        row += 1


rows = []
for number, (radius, angle, z, size) in zip(range(COUNT), stones()):
    s, c = math.sin(angle), math.cos(angle)
    out = dice.uniform(30, 55)
    rows.append({
        "id": number + 1,
        "seed": dice.getrandbits(32),
        "rest_place": [radius * c, radius * s, z],
        "rest_turn": [0, 0, math.sin((angle + math.pi / 2) / 2), math.cos((angle + math.pi / 2) / 2)],
        "full_size": list(size),
        "start_place": [out * math.cos(angle + dice.uniform(-0.6, 0.6)), out * math.sin(angle + dice.uniform(-0.6, 0.6)), z + dice.uniform(-2, 25)],
        "spin": [dice.uniform(-3, 3) for _ in range(3)],
        "lift": dice.uniform(1, 6),
        "height": z,
    })
top = max(row["height"] for row in rows)
for row in rows:                                                       # from the foot to the top
    row["arrive"] = round((row["height"] / top - 1) * 1.1 * SECOND + dice.uniform(-0.12, 0) * SECOND)
rows.sort(key=lambda row: (row["arrive"], row["id"]))
kinds = {"id": "u32", "seed": "u32", "rest_place": "vec3", "rest_turn": "turn", "full_size": "vec3", "start_place": "vec3",
         "spin": "vec3", "lift": "f32", "arrive": "i32"}
short = lambda v: [round(x, 5) for x in v] if isinstance(v, list) else round(v, 5) if isinstance(v, float) else v
script = {"script": "make_pile.py", "parameters": {"stones": COUNT}}
script["digest"] = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r", b"") + str(COUNT).encode()).hexdigest()
table = {"schema": "rendom.table/1", "maker": script,
         "columns": {name: {kind: [short(row[name]) for row in rows]} for name, kind in kinds.items()}}
text = json.dumps(table, separators=(",", ":")).encode()
digest = hashlib.sha256(text).hexdigest()
(HERE / "tables").mkdir(exist_ok=True)
file = f"tables/tower.{digest[:8]}.json"
(HERE / file).write_bytes(text)

high = top + FOOT
way = 1 if math.cos(math.radians(SIDE)) > 0 else -1               # it falls to that side, and the camera sees where
LENGTH = 19                                                     # until the last stone lies still
scene = {
    "schema": "rendom.scene/1", "name": "pile", "frame": [1080, 1920], "seed": 8,
    "film": {"distance": "hill.slang"},
    "objects": [
        {"name": "hill", "class": "rock", "size": [240, 240, 12], "at": [0, 0, -2], "look": "rock", "build": {"kind": "field"}},
        {"name": "tower", "class": "tower", "size": [2 * OUTER, 2 * OUTER, round(high, 3)], "at": [0, 0, 0], "look": "slate",
         "build": {"kind": "pieces", "table": {"file": file, "digest": digest}, "operators": [
             {"name": "fly", "operator": "arrival", "set": {"land": "tower.hit", "flight": 0.7, "power": 2.2}},
             {"name": "crash", "operator": "simulate", "inputs": ["fly"],
              "set": {"at": "tower.break", "burst": 19, "from": SIDE, "mortar": 0.7, "bounce": 0.12, "grip": 0.65}}]}},
    ],
    "looks": {
        "rock": {"kind": "material.rock"},
        "slate": {"kind": "material.slate"},
        "key": {"kind": "light.key", "values": {"direction": [-0.8, -0.35, 0.55], "colour": [0.72, 0.85, 1.0], "strength": 3, "size": 3}},
        "rim": {"kind": "light.rim", "values": {"direction": [0.6, 0.75, 0.3], "colour": [0.5, 0.7, 1.0], "strength": 1.2, "size": 5}},
        "night": {"kind": "light.sky", "values": {"low": [0.012, 0.02, 0.034], "high": [0.001, 0.002, 0.0045], "fill": [0.018, 0.026, 0.045]}},
        "finish": {"kind": "picture.finish"},
    },
    "shots": [{"name": "fall", "from": 0, "to": LENGTH, "shutter": 0.5, "camera": [
        {"at": 0, "ease": "smooth", "pos": [4 * way, -150, 17], "target": [9 * way, 0, 15], "vfov": 36},
        {"at": LENGTH, "pos": [12 * way, -138, 24], "target": [15 * way, 0, 10], "vfov": 36}]}],
}
(HERE / "pile.scene.json").write_text(json.dumps(scene, indent=1) + "\n", newline="\n")
time = {"rate": [24, 1], "end": LENGTH * SECOND, "strikes": {"tower.hit": 1.9 * SECOND, "tower.break": 2.6 * SECOND}}
time["strikes"] = {name: round(tick) for name, tick in time["strikes"].items()}
(HERE / "time.json").write_text(json.dumps(time) + "\n", newline="\n")
print(f"{COUNT} stones, {high:.1f} m high, {file}")
