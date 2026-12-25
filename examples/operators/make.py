"""Makes operators.scene.json by the commands a film maker would type: a wall breaks, its parts glow and cool, flow round
a ball and are drawn onto it. Pebbles lie on the ball from the beginning.

    py examples/operators/make.py [path of the program]        run it anywhere; it writes into its own folder
"""
import json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).parent.resolve()
PROGRAM = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "../../target/release/rendom.exe")
SCENE = "operators.scene.json"


def rendom(*words):
    words = [word if isinstance(word, str) else json.dumps(word) for word in words]
    done = subprocess.run([PROGRAM, *words, "--scene", SCENE, "--by", "operators"], cwd=HERE, capture_output=True, text=True, encoding="utf-8")
    answer = json.loads(done.stdout)
    print("ok " if answer["ok"] else "NOT", " ".join(words)[:150])
    if not answer["ok"]:
        sys.exit(json.dumps(answer["error"], indent=1))
    return answer["data"]


def scene():
    """What a command would only make longer: the ball, the looks, light and camera."""
    look = lambda kind, **values: {"kind": kind, "values": values}
    return {
        "schema": "rendom.scene/1", "name": "operators", "frame": [1080, 1920], "seed": 5,
        "film": {"distance": "ball.slang", "operators": [{
            "name": "cool", "about": "Hot from the moment it breaks, cooling after", "file": "cool.slang",
            "reads": [{"name": "break_after", "kind": "i32"}, {"name": "part", "kind": "u32"}, {"name": "full_size", "kind": "vec3"}],
            "writes": [{"name": "heat", "kind": "f32"}], "parameters": {"at": "time", "half": "number"},
            "knobs": [{"name": "at", "unit": "a strike or seconds", "see": "the moment of the blow"},
                      {"name": "half", "unit": "s", "range": [0.02, 20], "default": 0.45, "see": "after this time a part of 0.3 m is half as hot"}]}]},
        "objects": [
            {"name": "floor", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1], "look": "earth", "build": {"kind": "plane"}},
            {"name": "ball", "class": "free", "size_reason": "the thing they all meet", "hangs": "it floats", "size": [3, 3, 3], "at": [0, 0, 2.2], "look": "dark", "build": {"kind": "field"}}],
        "looks": {
            "earth": look("material.plain", colour=[0.05, 0.055, 0.065], roughness=0.55),
            "dark": look("material.plain", colour=[0.035, 0.04, 0.05], roughness=0.35),
            "pebble": look("material.plain", colour=[0.22, 0.24, 0.28], roughness=0.7),
            "hot": {"kind": "material.film", "surface": "hot.slang", "values": {"light": [0.50, 0.37, 0.24], "dark": [0.22, 0.14, 0.085], "glow": 3}},
            "sun": look("light.key", direction=[0.7, -0.55, 0.6], strength=1.7, colour=[1.0, 0.93, 0.82], size=3),
            "rim": look("light.rim", direction=[-0.8, 0.5, 0.35], strength=0.7),
            "sky": look("light.sky", low=[0.035, 0.05, 0.08], high=[0.008, 0.014, 0.03], fill=[0.05, 0.06, 0.085]),
            "end": look("picture.finish", bloom=0.12)},
        "shots": [{"name": "s1", "from": 0, "to": 2, "shutter": 0.5, "camera": [
            {"at": 0, "pos": [7.0, -10.4, 3.2], "target": [0.3, 0.9, 2.4], "vfov": 44, "ease": "smooth"},
            {"at": 2, "pos": [5.4, -9.4, 2.7], "target": [0.0, 0.2, 2.3], "vfov": 38}]}],
    }


os.chdir(HERE)
Path(SCENE).write_text(json.dumps(scene(), indent=1), encoding="utf-8", newline="\n")
rendom("table", "make", "pebbles", "--builtin", "scatter", "with.on=ball", "with.dense=90", "with.grain=0.035", "with.up=-1", "look=pebble")
rendom("table", "make", "keep", "--builtin", "wall", "class=wall", "size=[6,0.5,4.4]", "at=[0,3,2.2]", "look=hot", "with.stone=1.1", "with.course=0.55")
rendom("scene", "motion", "add", "keep", "break", "at=blow", "from=[0,0.8,0.1]", "speed=5", "along=[0,-7,1.5]", "reach=1.8", "grain=0.09", "grows=4")
rendom("scene", "motion", "set", "keep.fall.gravity", "3")
rendom("scene", "motion", "add", "keep", "follow", "at=blow", "shape=film", "size=[3,3,3]", "gap=0.02")
rendom("scene", "motion", "add", "keep", "attract", "at=blow+0.75", "to=film", "size=[3,3,3]", "gap=-0.04", "takes=0.7", "spread=0.2", "far=9")
nodes = json.loads(Path(SCENE).read_text(encoding="utf-8"))
keep = next(one for one in nodes["objects"] if one["name"] == "keep")["build"]["operators"]
rendom("scene", "set", "keep.build.operators", keep + [{"name": "cool", "operator": "cool", "inputs": [keep[-1]["name"]], "set": {"at": "blow"}}])
