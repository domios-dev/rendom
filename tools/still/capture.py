"""Capture untouched RENDOM fast frames and spatial 4x reference frames."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
from PIL import Image

from . import scenes

VIEWS = scenes.VIEWS
WIDTHS = scenes.WIDTHS
PACES = scenes.PACES
REPO = Path(__file__).resolve().parents[2]
LINEAR = np.linspace(0, 1, 256, dtype=np.float32)
LINEAR = np.where(LINEAR <= 0.04045, LINEAR / 12.92, ((LINEAR + 0.055) / 1.055) ** 2.4)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def srgb(light):
    encoded = np.where(light <= 0.0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - 0.055)
    return np.clip(np.rint(encoded * 255), 0, 255).astype(np.uint8)


def path_options(parser, runner=True):
    parser.add_argument("--out", type=Path, default=os.environ.get("RENDOM_STILL_OUT"),
                        help="Output directory (env: RENDOM_STILL_OUT)")
    parser.add_argument("--scene", type=Path, default=Path("scene.json"),
                        help="Location anchor for the default still-out directory beside the scene")
    if runner:
        parser.add_argument("--card", type=Path, default=os.environ.get("RENDOM_STILL_CARD"),
                            help="Optional card.py-compatible Python runner (env: RENDOM_STILL_CARD)")


def output_path(args):
    return (args.out or args.scene.parent / "still-out").resolve()


def card_command(card, cmd, mode="use"):
    if card is None:
        return cmd
    return [sys.executable, str(card.resolve(strict=True)), mode, "--wait", "30", "--", *cmd]


def capture_command(args, path, frame_ids, out, shader_tree=None, use_runner=False):
    cmd = [str(args.exe), "frame", "--scene", str(path), "--at",
           ",".join(f"{frame}f" for frame in frame_ids),
           "--quality", "fast", "--out", str(out / "f_{frame}.png")]
    env = os.environ.copy()
    env.pop("RENDOM_SHADERS", None)
    if shader_tree is not None:
        env["RENDOM_SHADERS"] = str(shader_tree)
    if use_runner:
        cmd = card_command(args.card, cmd)
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    wall_ms = (time.perf_counter() - start) * 1000
    if proc.returncode:
        raise RuntimeError(f"Exited {proc.returncode}: {cmd}\n{proc.stdout[-6000:]}\n{proc.stderr[-6000:]}")
    try:
        envelope = json.loads(proc.stdout)
    except json.JSONDecodeError as err:
        raise RuntimeError(f"No JSON frame result: {proc.stdout[-6000:]}, {proc.stderr[-6000:]}") from err
    if not envelope.get("ok"):
        raise RuntimeError(envelope)
    return envelope["data"], wall_ms


def layout(job, width, count, view, pace):
    folder = job / "fast"
    scene, pose, zoom = scenes.make_scene(view, folder, width, count, pace)
    write_json(folder / "time.json", {"rate": [scenes.RATE, 1], "end": count * 2000, "strikes": {}})
    scene["shots"][0]["camera"] = scenes.camera_keys(pose, width, count, pace, zoom)
    path = folder / "scene.json"
    write_json(path, scene)
    return path, scene, pose, zoom


def capture(args, path, out, frames, shader_tree=None):
    out.mkdir(parents=True, exist_ok=True)
    missing = [i for i in frames if not (out / f"f_{i:05}.png").exists()]
    for start in range(0, len(missing), args.batch):
        group = missing[start:start + args.batch]
        capture_command(args, path, group, out, shader_tree, use_runner=True)


def read_raw_turn(args, path, group, dimensions):
    width, height = dimensions
    if group != list(range(group[0], group[-1] + 1)):
        raise ValueError("A raw-video capture needs a contiguous frame range")
    with tempfile.TemporaryDirectory(prefix="rgba-", dir=args.out) as folder:
        spool = Path(folder)
        # RENDOM's --video code uses the .mkv suffix to validate its argument.
        # The private adapter writes the unchanged RGBA pipe into that temporary file.
        spool_file = spool / "frames.mkv"
        env = os.environ.copy()
        env.pop("RENDOM_SHADERS", None)
        env["PATH"] = str(args.raw_spool) + os.pathsep + env.get("PATH", "")
        env["RENDOM_STILL_SPOOL"] = str(spool)
        cmd = [str(args.exe), "render", "fast", "--scene", str(path),
               "--range", f"{group[0]}f..{group[-1] + 1}f", "--memory", "off",
               "--out", str(spool / "render"), "--video", str(spool_file)]
        run = subprocess.run(card_command(args.card, cmd), capture_output=True, text=True,
                             encoding="utf-8", errors="replace", env=env)
        if run.returncode:
            raise RuntimeError(f"Raw turn exited {run.returncode}: {run.stdout[-6000:]}\n{run.stderr[-6000:]}")
        expected = len(group) * width * height * 4
        if spool_file.stat().st_size != expected:
            raise RuntimeError(f"Invalid RGBA spool at {spool_file}, expected {expected} exact bytes")
        with spool_file.open("rb") as file:
            for i in group:
                rgb = np.fromfile(file, count=width * height * 4, dtype=np.uint8).reshape(height, width, 4)
                yield i, rgb[:, :, :3]


def reference(args, job, base, scene, pose, zoom, width, pace, frames):
    count = args.frames
    height = width * 9 // 16
    # Keep one raster no larger than 4K. At 1080p that is a 2-by-2 tile
    # layout, and at 4K it is a 4-by-4 layout. Each dim is an exact multiple of 4.
    side = width // 960
    if args.tile_side:
        side = args.tile_side
    tile_width, tile_height = width * 4 // side, height * 4 // side
    scene["frame"] = [tile_width, tile_height]
    target = job / "reference" / "frames"
    target.mkdir(parents=True, exist_ok=True)
    for begin in range(0, len(frames), args.batch):
        group = [i for i in frames[begin:begin + args.batch] if not (target / f"f_{i:05}.png").exists()]
        if not group:
            continue
        reduced = {i: np.empty((height, width, 3), dtype=np.uint8) for i in group}
        for y in range(side):
            for x in range(side):
                scene["shots"][0]["camera"] = scenes.camera_keys(pose, width, count, pace, zoom, side, (x, y))
                path = base.parent / f"ref_{y}_{x}.json"
                write_json(path, scene)
                scratch = job / "reference" / f"tile_{y}_{x}"
                if args.raw_spool:
                    # Include completed members of a partial batch in the capture range.
                    contiguous = list(range(group[0], group[-1] + 1))
                    tiles = read_raw_turn(args, path, contiguous, (tile_width, tile_height))
                else:
                    capture(args, path, scratch, group)
                    tiles = ((i, read_rgb(scratch / f"f_{i:05}.png")) for i in group)
                th, tw = tile_height // 4, tile_width // 4
                for i, tile in tiles:
                    if i not in reduced:
                        continue
                    if tile.shape != (tile_height, tile_width, 3):
                        raise RuntimeError(f"Wrong rendered tile dimensions: {tile.shape}")
                    pixels = cv2.resize(LINEAR[tile], (tw, th), interpolation=cv2.INTER_AREA)
                    reduced[i][y * th:(y + 1) * th, x * tw:(x + 1) * tw] = srgb(pixels)
                if not args.raw_spool:
                    for i in group:
                        (scratch / f"f_{i:05}.png").unlink()
        for i, pixels in reduced.items():
            dest = target / f"f_{i:05}.png"
            tmp = dest.with_suffix(".tmp")
            Image.fromarray(pixels).save(tmp, format="PNG", compress_level=1)
            tmp.replace(dest)


def job_path(root, view, width, pace):
    return root / "cases" / view / f"{width}_{pace:g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    path_options(parser)
    parser.add_argument("--view", choices=VIEWS, nargs="+", default=VIEWS)
    parser.add_argument("--width", choices=WIDTHS, type=int, nargs="+", default=WIDTHS)
    parser.add_argument("--pace", choices=(*PACES, 0), type=float, nargs="+", default=PACES)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--tile-side", type=int, choices=(1, 2, 4), help="Override the 4K tile cap for a projection check")
    parser.add_argument("--raw-spool", type=Path, help="Directory holding the optional private ffmpeg spool adapter")
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    args.exe, args.out = args.exe.resolve(strict=True), output_path(args)
    if args.raw_spool:
        args.raw_spool = args.raw_spool.resolve(strict=True)
        spool_binary = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        if not (args.raw_spool / spool_binary).is_file():
            parser.error(f"--raw-spool must point to a directory with the probe's compiled {spool_binary}")
    if 3840 in args.width and not args.native_only and not args.raw_spool:
        parser.error("4K reference tiles can be flat. Compile the RGBA adapter and pass --raw-spool as in the README.")
    if args.frames < 1 or args.batch < 1:
        parser.error("frames and batch must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    frames = list(range(args.frames))
    for view in args.view:
        for width in args.width:
            for pace in args.pace:
                job = job_path(args.out, view, width, pace)
                print(f"{view} {width} {pace:g} px/frame", flush=True)
                base, scene, pose, zoom = layout(job, width, args.frames, view, pace)
                capture(args, base, base.parent / "frames", frames)
                if not args.native_only:
                    reference(args, job, base, scene, pose, zoom, width, pace, frames)


if __name__ == "__main__":
    main()
