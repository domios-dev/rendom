"""One-command standalone example: 3D Pencil & Wet-in-Wet Watercolour on a Fluted Column.

Builds a fluted classical column using the engine's own `rendom bake form column`
command, generates `scene.json` + `clock.json`, and renders either:
  - 4 poster stills (`python render.py --stills`)
  - a half-size 6-second preview (`python render.py --half`)
  - the full 1080x1920 6-second clip (`python render.py`)

No pre-baked meshes are committed — the engine generates the 3D column on demand.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def find_rendom(explicit=None):
    for cand in (explicit, os.environ.get("RENDOM_BIN"), shutil.which("rendom"), shutil.which("rendom.exe")):
        if cand and os.path.isfile(cand):
            return cand
    raise SystemExit(
        "Could not find the `rendom` executable. Pass --rendom PATH, set RENDOM_BIN, or add `rendom` to PATH."
    )


def run_json(cmd, cwd):
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise SystemExit(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    # Extract final JSON object printed by rendom
    for line in reversed(proc.stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            return json.loads(s)
    raise RuntimeError(f"Expected JSON output from: {' '.join(cmd)}\n{proc.stdout}")


def bake_column(rendom_bin, rebake=False):
    mesh_rel = "meshes/column.glb"
    mesh_abs = os.path.join(HERE, mesh_rel)
    meta_abs = os.path.join(HERE, "meshes", "column.meta.json")
    os.makedirs(os.path.dirname(mesh_abs), exist_ok=True)
    if not rebake and os.path.isfile(mesh_abs) and os.path.isfile(meta_abs):
        with open(meta_abs, "r", encoding="utf-8") as f:
            return json.load(f)
    # Remove any prior scene.json whose mesh object named "column" would shadow the built-in `column` shape
    scene_abs = os.path.join(HERE, "scene.json")
    if os.path.isfile(scene_abs):
        os.remove(scene_abs)
    cmd = [
        rendom_bin, "bake", "form", "column",
        "--box", "-0.65,-0.65,0,0.65,0.65,4.4",
        "--cell", "0.020",
        "--out", mesh_rel,
        "--again",
    ]
    print("Building fluted column mesh with `rendom bake form column`...", flush=True)
    res = run_json(cmd, cwd=HERE)
    data = res["data"]
    with open(meta_abs, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"  Baked {mesh_rel}: {data['triangles']} tris, closed={data['closed']}, size={data['size']}", flush=True)
    return data


def cam_orbit(angle_deg, dist, z_pos, z_tgt):
    rad = math.radians(angle_deg)
    return (
        [round(dist * math.cos(rad), 4), round(dist * math.sin(rad), 4), round(z_pos, 4)],
        [0.0, 0.0, round(z_tgt, 4)],
    )


def write_scene_and_clock(col_data):
    # 6.0-second vertical 1080x1920 shot @ 24 fps (144 frames):
    #   0.0-2.1 s: progressive 3D pencil drawing as camera swings 38 deg round the column
    #   2.1 s:     warm red drop bursts on upper flutes and runs down by gravity
    #   3.1 s:     deep ultramarine drop hits beside it; wet-in-wet jewel violet blooms on the seam
    #   4.0 s:     warm ochre drop lands lower; orange and moss green creep into the lower shaft & plinth
    #   4.3-6.0 s: camera glides closer to watch the wet pigments mix & pool on the cotton paper
    p0, t0 = cam_orbit(-24.0, 7.6, 2.55, 2.22)
    p1, t1 = cam_orbit( -4.0, 7.2, 2.45, 2.20)
    p2, t2 = cam_orbit(+10.0, 6.2, 2.40, 2.25)
    p3, t3 = cam_orbit(+18.0, 7.1, 2.15, 2.05)

    scene = {
        "schema": "rendom.scene/1",
        "name": "watercolour_column",
        "seed": 4,
        "frame": [1080, 1920],
        "looks": {
            "sun": {
                "kind": "light.key",
                "values": {"size": [2.0], "colour": [1.0, 0.97, 0.92], "direction": [0.55, -0.58, 0.60], "strength": [4.5]},
            },
            "sky": {
                "kind": "light.sky",
                "values": {"fall": [0.25], "fill": [0.96, 0.94, 0.89], "high": [0.96, 0.94, 0.89], "low": [0.96, 0.94, 0.89]},
            },
            "paper_m": {
                "kind": "material.plain",
                "values": {"colour": [0.94, 0.92, 0.88], "roughness": [0.92]},
            },
        },
        "models": {},
        "objects": [
            {
                "name": "floor",
                "class": "free",
                "size": [24.0, 24.0, 0.1],
                "at": [0.0, 0.0, -0.02],
                "build": {"kind": "plane"},
                "look": "paper_m",
                "hangs": "paper stage",
                "size_reason": "warm cotton paper ground sheet",
                "into": ["column"],
            },
            {
                "name": "column",
                "class": "free",
                "size": col_data["size"],
                "at": col_data["at"],
                "build": col_data["build"],
                "look": "paper_m",
                "hangs": "centre",
                "size_reason": "fluted classical column baked by rendom bake form",
                "into": ["floor"],
            },
        ],
        "film": {
            "picture": "watercolour_column.slang",
            "picture_values": {
                "pen_prog": [0.0],
                "aqua_t": [0.0],
            },
        },
        "shots": [
            {
                "name": "column_flow",
                "from": -0.1,
                "to": 6.5,
                "shutter": 0.0,
                "camera": [
                    {"at": -0.1, "ease": "smooth", "focus": 7.6, "aperture": 0.0, "pos": p0, "target": t0, "vfov": 38.0},
                    {"at":  2.4, "ease": "smooth", "focus": 7.2, "aperture": 0.0, "pos": p1, "target": t1, "vfov": 38.0},
                    {"at":  4.2, "ease": "smooth", "focus": 6.2, "aperture": 0.0, "pos": p2, "target": t2, "vfov": 38.0},
                    {"at":  6.0, "ease": "hold",   "focus": 7.1, "aperture": 0.0, "pos": p3, "target": t3, "vfov": 38.0},
                ],
            }
        ],
        "tracks": {
            "picture.pen_prog": [
                {"at": 0.0, "ease": "out",  "value": 0.22},
                {"at": 2.1, "ease": "hold", "value": 1.00},
            ],
            "picture.aqua_t": [
                {"at": 0.0, "ease": "line", "value": 0.0},
                {"at": 6.0, "ease": "hold", "value": 6.0},
            ],
        },
    }

    with open(os.path.join(HERE, "scene.json"), "w", encoding="utf-8") as f:
        json.dump(scene, f, indent=2)
    with open(os.path.join(HERE, "clock.json"), "w", encoding="utf-8") as f:
        json.dump({"rate": [24, 1], "end": 150 * 2000, "strikes": {}}, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description="Build the fluted column and render the watercolour example.")
    ap.add_argument("--rendom", default=None, help="Path to the rendom binary (else RENDOM_BIN or PATH).")
    ap.add_argument("--stills", action="store_true", help="Render 4 key poster frames instead of the full 6s clip.")
    ap.add_argument("--half", action="store_true", help="Render at half resolution (540x960) for a quick draft.")
    ap.add_argument("--gentle", action="store_true", help="Pass --mode gentle when sharing the GPU.")
    ap.add_argument("--rebake", action="store_true", help="Force re-baking meshes/column.glb.")
    args = ap.parse_args()

    rendom_bin = find_rendom(args.rendom)
    col_data = bake_column(rendom_bin, rebake=args.rebake)
    write_scene_and_clock(col_data)

    quality = "fast_half" if args.half else "fast"
    mode_args = ["--mode", "gentle"] if args.gentle else []

    if args.stills:
        out_dir = os.path.join(HERE, "out", "stills")
        os.makedirs(out_dir, exist_ok=True)
        for tag, fr in (("01_pencil", 30), ("02_red_drop", 68), ("03_wet_mix", 98), ("04_three_pigments", 136)):
            cmd = [
                rendom_bin, "render", quality, *mode_args,
                "--scene", "scene.json", "--time", "clock.json",
                "--range", f"{fr}f..{fr + 1}f", "--out", out_dir,
            ]
            print(f"Rendering {tag} (frame {fr})...", flush=True)
            subprocess.run(cmd, cwd=HERE, check=True)
        print(f"Done! Stills written to {out_dir}")
    else:
        out_dir = os.path.join(HERE, "out", "frames_half" if args.half else "frames")
        video_out = os.path.join(HERE, "out", "watercolour_column_half.mp4" if args.half else "watercolour_column.mp4")
        os.makedirs(out_dir, exist_ok=True)
        cmd = [
            rendom_bin, "render", quality, *mode_args,
            "--scene", "scene.json", "--time", "clock.json",
            "--range", "0f..144f", "--out", out_dir, "--video", video_out,
        ]
        print(f"Rendering 144 frames ({quality}) -> {video_out}...", flush=True)
        subprocess.run(cmd, cwd=HERE, check=True)
        print(f"Done! Clip written to {video_out}")


if __name__ == "__main__":
    main()
