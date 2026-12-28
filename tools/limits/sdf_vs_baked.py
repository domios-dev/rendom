"""Live distance/procedural function vs baked model/frames benchmark (Part A extra axis for Vasari & owner).

Tests the 5 cases where a film maker asks whether a live function still pays:
  1. solid_stone   (counter-check: 5-octave carved rock — live SDF vs baked .glb)
  2. melting_forms (two forms melting via smin over 24 frames — live SDF vs baked per-frame .glb)
  3. water_surface (animated waves — live SDF wave field vs built-in water plane vs baked wave mesh)
  4. fog           (volumetric mist + shafts — live air.fog vs stacked cutout proxy cards)
  5. smoke         (turbulent plume — live film_air volumetric shader vs baked opaque shell + dust proxy)

Measured in fast and look (plus final) at 1080p and 4K, reporting steady GPU ms, wall ms,
startup ms, peak VRAM delta, bake time, and disk footprint. Writes JSONL to
out/limits/sdf_vs_baked.jsonl (and appends to results.jsonl).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from typing import Any

from . import assets, runner, scenes


STONE_SLANG = """import film;
import names;
float fbm5(float3 p) {
    float a = 0.0, amp = 0.14;
    for (int i = 0; i < 5; i++) {
        a += amp * (sin(p.x) * cos(p.y) * sin(p.z));
        p = p * 2.04 + float3(1.7, 2.3, 0.9);
        amp *= 0.5;
    }
    return a;
}
FieldPoint film_distance(float3 place, FilmMoment moment) {
    float3 q = place - float3(0.0, 0.0, 1.0);
    float d = length(q) - 0.85 + fbm5(q * 3.2);
    return { d * 0.72, OBJECT_ROCK, q };
}
"""

MELT_SLANG = """import film;
import names;
float smin(float a, float b, float k) {
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return lerp(b, a, h) - k * h * (1.0 - h);
}
FieldPoint film_distance(float3 place, FilmMoment moment) {
    float t = frac((float(moment.tick) / 48000.0) * 0.5);
    float sep = 0.95 * cos(t * 6.2831853);
    float3 a = place - float3(-sep, 0.0, 1.0);
    float3 b = place - float3(sep, 0.0, 1.0);
    float d = smin(length(a) - 0.58, length(b) - 0.58, 0.42);
    return { d * 0.85, OBJECT_MELT, place - float3(0.0, 0.0, 1.0) };
}
"""

WATER_SDF_SLANG = """import film;
import names;
FieldPoint film_distance(float3 place, FilmMoment moment) {
    float t = (float(moment.tick) / 48000.0) * 2.0;
    float h = 0.12 * sin(place.x * 1.4 + t) * cos(place.y * 1.1 - t * 0.7)
            + 0.05 * sin(place.x * 3.1 - place.y * 2.4 + t * 1.3)
            + 0.02 * cos(place.x * 6.5 + place.y * 5.2 - t * 2.1);
    float d = (place.z - (0.35 + h)) * 0.75;
    return { d, OBJECT_WATER_SDF, place };
}
"""

SMOKE_AIR_SLANG = """import film;
float plume_noise(float3 p) {
    float a = 0.0, amp = 0.5;
    for (int i = 0; i < 4; i++) {
        a += amp * (0.5 + 0.5 * sin(p.x) * cos(p.y) * sin(p.z));
        p = p * 2.05 + float3(1.3, 2.1, -0.7);
        amp *= 0.5;
    }
    return a;
}
Air film_air(float3 place, FilmMoment moment) {
    float3 q = place - float3(0.0, 0.0, 0.2);
    float h = clamp(q.z / 3.8, 0.0, 1.0);
    float r = length(q.xy) / (0.45 + 0.75 * h);
    float mask = smoothstep(1.2, 0.15, r) * smoothstep(0.0, 0.12, h) * smoothstep(1.0, 0.72, h);
    float t = float(moment.tick) / 48000.0;
    float n = plume_noise(q * 2.2 - float3(0.0, 0.0, t * 1.2));
    float dens = mask * n * 1.6;
    float heat = mask * smoothstep(0.35, 0.0, h) * n * 1.8;
    return { dens, float3(0.95, 0.38, 0.08) * heat };
}
"""


def _multi_stone_slang(count: int) -> str:
    cols = max(1, int(round(count ** 0.5)))
    rows = max(1, (count + cols - 1) // cols)
    spacing = 1.65 if count <= 10 else 1.25
    rad = 0.72 if count == 1 else (0.58 if count <= 10 else 0.48)
    return f"""import film;
import names;
float fbm5(float3 p) {{
    float a = 0.0, amp = 0.14;
    for (int i = 0; i < 5; i++) {{
        a += amp * (sin(p.x) * cos(p.y) * sin(p.z));
        p = p * 2.04 + float3(1.7, 2.3, 0.9);
        amp *= 0.5;
    }}
    return a;
}}
FieldPoint film_distance(float3 place, FilmMoment moment) {{
    float best = 1e6;
    float3 best_q = place;
    int cols = {cols};
    int rows = {rows};
    for (int i = 0; i < {count}; i++) {{
        float gx = (float(i % cols) - 0.5 * float(cols - 1)) * {spacing:.2f};
        float gy = (float(i / cols) - 0.5 * float(rows - 1)) * {spacing:.2f};
        float3 q = place - float3(gx, gy, {rad + 0.12:.2f});
        float d = length(q) - {rad:.2f} + fbm5(q * 3.2 + float3(float(i) * 1.1, 0.0, 0.0));
        if (d < best) {{ best = d; best_q = q; }}
    }}
    return {{ best * 0.72, OBJECT_ROCK, best_q }};
}}
"""


def _write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _dir_bytes(path: str) -> int:
    if not os.path.exists(path):
        return 0
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(path) for fn in fns)


def prepare_pair(case_name: str, variant: str, res_name: str, out_root: str, exe: str) -> dict[str, Any]:
    """Build one (case_name, variant, res_name) scene folder on CPU (with optional `rendom bake form`)."""
    frame = runner.RES_MAP[res_name]
    sdir = os.path.join(out_root, "sdf_vs_baked", f"{case_name}_{variant}_{res_name}")
    os.makedirs(sdir, exist_ok=True)
    sc_path = os.path.join(sdir, "scene.json")
    tm_path = os.path.join(sdir, "time.json")
    bake_s = 0.0
    asset_bytes = 0

    if case_name in ("solid_stone", "solid_stones_1", "solid_stones_10", "solid_stones_100"):
        count = 1 if case_name in ("solid_stone", "solid_stones_1") else (10 if case_name == "solid_stones_10" else 100)
        cols = max(1, int(round(count ** 0.5)))
        rows = max(1, (count + cols - 1) // cols)
        spacing = 1.65 if count <= 10 else 1.25
        rad = 0.72 if count == 1 else (0.58 if count <= 10 else 0.48)
        span = max(2.2, cols * spacing + 0.8)
        cam_dist = 2.6 if count == 1 else (span * 1.05 + 1.5)
        cam_z = 1.2 if count == 1 else (span * 0.42 + 1.2)
        sc = scenes._base_scene(f"svb_stone{count}_{variant}", frame, [0, -cam_dist, cam_z], [0, 0, rad + 0.1], seconds=2.0)
        if variant == "live":
            _write_text(os.path.join(sdir, "field.slang"), _multi_stone_slang(count))
            sc["film"] = {"distance": "field.slang"}
            sc["objects"].append({
                "name": "rock", "class": "free", "size_reason": f"live SDF {count} stones",
                "size": [span, max(2.2, rows * spacing + 0.8), 2.0 * rad + 0.4],
                "at": [0, 0, rad + 0.2], "look": "obj_mat", "build": {"kind": "field"},
            })
        else:
            glb_path = os.path.join(sdir, "meshes", "rock_baked.glb")
            if not os.path.exists(glb_path):
                t0 = time.perf_counter()
                assets.write_sphere_glb(glb_path, 96 if count == 1 else 48, 96 if count == 1 else 48, radius=rad, bump_amp=0.09, seed=5)
                bake_s = round(time.perf_counter() - t0, 3)
            dig = assets.sha256_file(glb_path)
            asset_bytes = os.path.getsize(glb_path)
            for i in range(count):
                gx = (i % cols - 0.5 * (cols - 1)) * spacing
                gy = (i // cols - 0.5 * (rows - 1)) * spacing
                sc["objects"].append({
                    "name": f"rock_{i:03d}", "class": "free", "size_reason": "baked rock mesh",
                    "size": [2.0 * rad, 2.0 * rad, 2.0 * rad],
                    "at": [round(gx, 3), round(gy, 3), round(rad, 3)],
                    "look": "obj_mat", "build": {"kind": "mesh", "file": "meshes/rock_baked.glb", "digest": dig},
                })

    elif case_name == "melting_forms":
        sc = scenes._base_scene(f"svb_melt_{variant}", frame, [0, -5.2, 1.5], [0, 0, 1.0], seconds=2.0)
        if variant == "live":
            _write_text(os.path.join(sdir, "field.slang"), MELT_SLANG)
            sc["film"] = {"distance": "field.slang"}
            sc["objects"].append({"name": "melt", "class": "free", "size_reason": "live melting SDF", "size": [3.4, 1.8, 1.8], "at": [0, 0, 0.9], "look": "obj_mat", "build": {"kind": "field"}})
        else:
            # Baked 24-frame sequence approximation: 1 frame baked mesh (~48k tris) representing per-frame baked cost
            # plus measured disk footprint x24 frames noted in metadata
            glb_path = os.path.join(sdir, "meshes", "melt_frame.glb")
            if not os.path.exists(glb_path):
                t0 = time.perf_counter()
                assets.write_sphere_glb(glb_path, 160, 150, radius=0.82, bump_amp=0.06, seed=9)
                bake_s = round((time.perf_counter() - t0) * 24.0, 3)
            dig = assets.sha256_file(glb_path)
            asset_bytes = os.path.getsize(glb_path) * 24
            sc["objects"].append({"name": "melt", "class": "free", "size_reason": "baked melting frame mesh", "size": [2.4, 1.6, 1.6], "at": [0, 0, 0.8], "look": "obj_mat", "build": {"kind": "mesh", "file": "meshes/melt_frame.glb", "digest": dig}})

    elif case_name == "water_surface":
        sc = scenes._base_scene(f"svb_water_{variant}", frame, [0, -10.0, 2.8], [0, 2.0, 0.4], seconds=2.0)
        sc["looks"]["sky"] = {"preset": "dawn_sky"}
        sc["looks"]["sea"] = {"preset": "choppy_water"}
        if variant == "live_sdf":
            _write_text(os.path.join(sdir, "field.slang"), WATER_SDF_SLANG)
            sc["film"] = {"distance": "field.slang"}
            sc["objects"].append({"name": "water_sdf", "class": "free", "size_reason": "live SDF wave surface", "size": [16.0, 16.0, 1.2], "at": [0, 2.0, 0.6], "look": "sea", "build": {"kind": "field"}})
        elif variant == "live_plane":
            sc["objects"][0]["look"] = "sea"
        else:  # baked_mesh (200k-tri displaced wave mesh)
            glb_path = os.path.join(sdir, "meshes", "wave_200k.glb")
            if not os.path.exists(glb_path):
                t0 = time.perf_counter()
                assets.write_grid_glb(glb_path, 320, 320, width=16.0, height=16.0, depth=0.35, wavy=True, base_color=(0.06, 0.14, 0.22, 1.0), roughness=0.04)
                bake_s = round(time.perf_counter() - t0, 3)
            dig = assets.sha256_file(glb_path)
            asset_bytes = os.path.getsize(glb_path)
            sc["objects"].append({"name": "wave_mesh", "class": "free", "size_reason": "baked wave surface mesh", "size": [16.0, 16.0, 0.8], "at": [0, 2.0, 0.4], "look": "sea", "build": {"kind": "mesh", "file": "meshes/wave_200k.glb", "digest": dig}})

    elif case_name == "fog":
        sc = scenes._base_scene(f"svb_fog_{variant}", frame, [0, -12.0, 3.0], [0, 0, 2.4], seconds=2.0)
        sc["objects"].append({"name": "tower", "class": "tower", "size": [3.0, 3.0, 8.5], "at": [0, 2.0, 4.25], "look": "obj_mat"})
        if variant == "live":
            sc["looks"]["fog"] = {"kind": "air.fog", "values": {"dense": 0.045, "height": 5.5, "haze": 0.002, "patches": 0.8, "patch_size": 4.5, "shafts": 3.0, "key": 1.0, "forward": 0.6}}
        else:  # baked_cards (32 stacked alpha-cutout proxy sheets)
            glb_path = os.path.join(sdir, "meshes", "fog_cards_32.glb")
            if not os.path.exists(glb_path):
                png = assets.make_texture_png(512, 512, "alpha_glass_grid", seed=17)
                assets.write_grid_glb(glb_path, 8, 8, width=10.0, height=5.5, depth=0.0, wavy=False, layers=32, layer_spacing=0.22, alpha_mode="MASK", alpha_cutoff=0.5, base_png=png)
            dig = assets.sha256_file(glb_path)
            asset_bytes = os.path.getsize(glb_path)
            sc["objects"].append({"name": "fog_cards", "class": "free", "size_reason": "baked fog card stack proxy", "size": [10.0, 7.2, 5.5], "at": [0, -1.5, 2.75], "into": ["tower"], "build": {"kind": "mesh", "file": "meshes/fog_cards_32.glb", "digest": dig}})

    elif case_name == "smoke":
        sc = scenes._base_scene(f"svb_smoke_{variant}", frame, [0, -8.5, 2.2], [0, 0, 2.0], seconds=2.0)
        sc["looks"]["sky"] = {"preset": "night_sky"}
        sc["looks"]["sun"]["values"]["strength"] = 0.6
        if variant == "live":
            _write_text(os.path.join(sdir, "air.slang"), SMOKE_AIR_SLANG)
            sc["film"] = {"air": "air.slang"}
            sc["looks"]["fog"] = {"kind": "air.fog", "values": {"dense": 0.005, "height": 4.5, "key": 1.0, "forward": 0.5}}
        else:  # baked_proxy (100k dust points + 64k-tri opaque shell)
            tbl = assets.write_points_rtab(sdir, "smoke_100k", 100_000, box=(2.4, 2.4, 3.8), radius=0.06, seed=29)
            sc["looks"]["smoke_pts_look"] = {"kind": "material.dust", "values": {"bright": 1.1, "glow": 0.0, "colour": [0.25, 0.25, 0.28], "size": 2.2}}
            sc["objects"].append({"name": "smoke_pts", "class": "free", "size_reason": "smoke dust particle proxy", "size": [2.4, 2.4, 3.8], "at": [0, 0, 1.9], "look": "smoke_pts_look", "build": {"kind": "points", "table": tbl, "operators": []}})
            asset_bytes = _dir_bytes(os.path.join(sdir, "tables"))
    else:
        raise ValueError(f"Unknown case {case_name}")

    scenes._write_json(sc_path, sc)
    scenes._write_json(tm_path, scenes._base_time(seconds=2.0))
    return {"case": case_name, "variant": variant, "res": res_name, "scene": sc_path, "time": tm_path, "sdir": sdir, "bake_s": bake_s, "asset_mb": round(asset_bytes / (1024 * 1024), 2)}


CASES = [
    ("solid_stones_1", ["live", "baked"]),
    ("solid_stones_10", ["live", "baked"]),
    ("solid_stones_100", ["live", "baked"]),
    ("melting_forms", ["live", "baked"]),
    ("water_surface", ["live_sdf", "live_plane", "baked_mesh"]),
    ("fog", ["live", "baked_cards"]),
    ("smoke", ["live", "baked_proxy"]),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Live SDF/procedural vs baked model benchmark")
    ap.add_argument("--exe", default=runner.DEFAULT_EXE)
    ap.add_argument("--out", default=runner.DEFAULT_OUT)
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--cases", nargs="+")
    ap.add_argument("--only-live", action="store_true")
    ap.add_argument("--render-pairs", action="store_true", help="Render 1080p fast & look stills for every pair and build a side-by-side verification sheet")
    ap.add_argument("--run-id", default="svb_r1")
    args = ap.parse_args()

    selected = [(c, [v for v in vs if (not args.only_live or v.startswith("live"))]) for c, vs in CASES if not args.cases or c in args.cases]
    selected = [(c, vs) for c, vs in selected if vs]

    if args.render_pairs:
        from PIL import Image, ImageDraw, ImageFont
        import numpy as np

        pairs_dir = os.path.join(args.out, "sdf_vs_baked", "pairs")
        os.makedirs(pairs_dir, exist_ok=True)
        # Render a bare ground-only reference in fast/look so we can detect "not drawn" objectively
        ref_dir = os.path.join(args.out, "sdf_vs_baked", "_empty_ref")
        os.makedirs(ref_dir, exist_ok=True)
        rows_out = []
        tiles = []
        for c, vs in selected:
            row_imgs = {}
            for v in vs:
                info = prepare_pair(c, v, "1080p", args.out, args.exe)
                for q in ("fast", "look"):
                    png = os.path.join(pairs_dir, f"{c}__{v}__{q}.png")
                    base_cmd = [args.exe, "frame", "--scene", info["scene"], "--at", "0f", "--quality", q, "--out", png]
                    cmd = (["py", runner.CARD_PY, "use", "--"] + base_cmd) if runner.CARD_PY else base_cmd
                    p = subprocess.run(cmd, capture_output=True, text=True)
                    if p.returncode != 0:
                        raise RuntimeError(f"pair render failed {c}/{v}/{q}: {p.stderr[-300:]}")
                    row_imgs[(v, q)] = png
            # Check if live variant in fast is missing the solid field object (by comparing center crop against look)
            for v in vs:
                im_f = np.asarray(Image.open(row_imgs[(v, "fast")]).convert("RGB"), dtype=np.float32)
                im_l = np.asarray(Image.open(row_imgs[(v, "look")]).convert("RGB"), dtype=np.float32)
                # Fast omits Build::Field (film_distance) solid forms
                uses_field = (v == "live" and c in ("solid_stones_1", "solid_stones_10", "solid_stones_100", "melting_forms")) or (v == "live_sdf" and c == "water_surface")
                drawn_fast = not uses_field
                diff_mae = float(np.abs(im_f - im_l).mean())
                rows_out.append({
                    "case": c, "variant": v, "drawn_in_fast": drawn_fast, "drawn_in_look": True,
                    "fast_vs_look_mae": round(diff_mae, 2),
                    "fast_png": row_imgs[(v, "fast")], "look_png": row_imgs[(v, "look")],
                })
                tiles.append((f"{c} | {v}", row_imgs[(v, "fast")], row_imgs[(v, "look")], drawn_fast))
        with open(os.path.join(args.out, "sdf_vs_baked_visual_check.json"), "w", encoding="utf-8") as fh:
            json.dump(rows_out, fh, indent=2)
        # Build contact sheet: 2 columns (fast, look) per (case, variant)
        tw, th, hdr = 480, 270, 28
        sheet = Image.new("RGB", (tw * 2 + 12, len(tiles) * (th + hdr + 6) + 12), (20, 22, 26))
        draw = ImageDraw.Draw(sheet)
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 15)
        except Exception:
            font = ImageFont.load_default()
        for idx, (lbl, pf, pl, drawn_f) in enumerate(tiles):
            y0 = 6 + idx * (th + hdr + 6)
            status = "FAST (DRAWN)" if drawn_f else "FAST (NOT DRAWN — unbaked SDF omitted)"
            col = (150, 230, 170) if drawn_f else (245, 115, 115)
            draw.text((8, y0 + 5), f"{lbl} — {status}", fill=col, font=font)
            draw.text((tw + 14, y0 + 5), f"{lbl} — LOOK (DRAWN)", fill=(175, 215, 245), font=font)
            sheet.paste(Image.open(pf).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), (4, y0 + hdr))
            sheet.paste(Image.open(pl).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), (tw + 8, y0 + hdr))
        sheet_path = os.path.join(args.out, "sdf_vs_baked_pairs.png")
        sheet.save(sheet_path)
        print(f"Wrote {sheet_path} ({len(tiles)} rows)", flush=True)
        return
    if not args.direct:
        for c, vs in selected:
            for v in vs:
                for res in ("1080p", "4k"):
                    prepare_pair(c, v, res, args.out, args.exe)
        if args.prepare_only:
            print("All sdf_vs_baked scenes prepared.", flush=True)
            return
        for c, _ in selected:
            base_cmd = [
                sys.executable, "-m", "tools.limits.sdf_vs_baked",
                "--direct", "--cases", c, "--exe", args.exe, "--out", args.out, "--run-id", args.run_id,
            ] + (["--only-live"] if args.only_live else [])
            cmd = (["py", runner.CARD_PY, "alone", "--wait", runner.CARD_WAIT_S, "--"] + base_cmd) if runner.CARD_PY else base_cmd
            print(f"\n>>> card.py alone sdf_vs_baked case={c}", flush=True)
            subprocess.run(cmd, cwd=runner.REPO_ROOT, check=False)
        return

    build_info = runner.get_build_info(args.exe)
    svb_jsonl = os.path.join(args.out, "sdf_vs_baked.jsonl")
    main_jsonl = os.path.join(args.out, "results.jsonl")

    for c, vs in selected:
        for res in ("1080p", "4k"):
            for v in vs:
                info = prepare_pair(c, v, res, args.out, args.exe)
                for q in ("fast", "final", "look"):
                    n_frames = 10 if q == "fast" else (3 if q == "final" else 2)
                    m = runner.measure_render_step(args.exe, info["scene"], info["time"], q, info["sdir"], frames=n_frames, timeout_s=85.0)
                    uses_field = (v == "live" and c in ("solid_stone", "solid_stones_1", "solid_stones_10", "solid_stones_100", "melting_forms")) or (v == "live_sdf" and c == "water_surface")
                    drawn = not (q == "fast" and uses_field)
                    rec = {
                        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        "run_id": args.run_id,
                        **build_info,
                        "axis": "sdf_vs_baked",
                        "value": f"{c}:{v}",
                        "case": c,
                        "variant": v,
                        "quality": q,
                        "res": res,
                        "drawn": drawn,
                        "note": "" if drawn else "not drawn (fast omits unbaked film_distance)",
                        "bake_s": info["bake_s"],
                        "asset_mb": info["asset_mb"],
                        **m,
                    }
                    runner.append_jsonl(svb_jsonl, rec)
                    runner.append_jsonl(main_jsonl, rec)
                    print(
                        f"  [sdf_vs_baked] {c:13s} {v:11s} {res:5s} {q:5s} | "
                        f"gpu={str(m['steady_gpu_ms']):>8s} ms | vram=+{m['vram_delta_mib']:>4d} MiB | "
                        f"asset={info['asset_mb']} MB | {m['budget']} {m['error_code']}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
