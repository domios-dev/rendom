"""Visual map and Part B verdict sheet generators for tools/limits.

Produces:
  1. limits_map.png   -- One-glance map of all Part A axes with Green / Yellow / Red bands,
                         exact last-good / first-bad values, VRAM, and cause.
  2. part_b_sheet.png -- Side-by-side 1080p `final` vs `fast` sheet for all 15 Part B scenes
                         with honest verdicts (GOOD / PASSES AT A DISTANCE / NO) and one-line reasons.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageDraw, ImageFont


AXIS_LABELS = [
    ("tri_one", "Triangles in 1 model", "tris"),
    ("diff_models", "Different models (BLASes)", "models"),
    ("copies", "Instanced copies (Build::Copies)", "copies"),
    ("mesh_copies", "Shared-.glb mesh objects", "objects"),
    ("vis_vs_total", "Off-screen tris (100k visible)", "off-screen tris"),
    ("tiny_tris", "Tiny triangles (< 1 px)", "tris on 1m²"),
    ("rigged", "Moving rigged people", "ppl:bones:tris"),
    ("lights", "Shadowed point lights", "lights"),
    ("tex_size", "Single texture resolution", "px (square)"),
    ("tex_count", "Distinct 1024px textures", "textures"),
    ("seethrough", "Alpha-cutout layers (no glass)", "layers"),
    ("fog_dust", "Fog + dust particles", "mode:points"),
    ("cloth", "Free cloth sheet", "tris"),
    ("rigid", "Rigid body sim (bake+render)", "bodies"),
    ("sdf_forms", "Distance forms for effects", "fields:octaves"),
    ("world_size", "World size cleanliness", "span m (before->after)"),
    ("load_edit", "Load & edit-to-picture", "case"),
    ("film_length", "Film length (24 fps dry-run)", "seconds"),
]


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def fmt_val(v: Any) -> str:
    if isinstance(v, int):
        if v >= 1_000_000:
            return f"{v / 1_000_000:.1f}M".replace(".0M", "M")
        if v >= 1_000:
            return f"{v / 1_000:.1f}k".replace(".0k", "k")
        return str(v)
    return str(v)


def fmt_ms(ms: float | None) -> str:
    if ms is None:
        return "FAIL"
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f}s"
    if ms >= 100.0:
        return f"{ms:.0f}ms"
    return f"{ms:.1f}ms"


def budget_color(ms: float | None, ok: bool) -> str:
    if not ok or ms is None:
        return "#D9383A"  # Red: error/OOM/crash
    if ms <= 16.67:
        return "#1E9E5A"  # Deep green: >= 60 fps
    if ms <= 33.33:
        return "#52B788"  # Light green: >= 30 fps
    if ms <= 1000.0:
        return "#E9B44C"  # Yellow: <= 1 s/frame
    if ms <= 10000.0:
        return "#E76F51"  # Orange: <= 10 s/frame
    return "#D9383A"      # Red: > 10 s/frame


def summarize_axis(rows: list[dict[str, Any]], axis: str, quality: str, res: str = "1080p") -> dict[str, Any]:
    """Extract ordered steps, last-good per budget, and first-bad with cause for (axis, quality, res)."""
    # Keep the latest run per (value) so reruns update cleanly
    by_val: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for r in rows:
        if r.get("axis") != axis or r.get("quality") != quality or r.get("res") != res:
            continue
        k = str(r.get("value"))
        if k not in by_val:
            order.append(k)
        by_val[k] = r

    steps = [by_val[k] for k in order]
    last_16 = last_33 = last_1s = last_10s = None
    first_bad = None
    peak_vram = 0
    for r in steps:
        peak_vram = max(peak_vram, int(r.get("vram_delta_mib") or 0))
        ok = bool(r.get("ok"))
        ms = r.get("steady_gpu_ms")
        if ok and ms is not None:
            if ms <= 16.67:
                last_16 = r
            if ms <= 33.33:
                last_33 = r
            if ms <= 1000.0:
                last_1s = r
            if ms <= 10000.0:
                last_10s = r
            elif first_bad is None:
                first_bad = (r, f">{10}s ({fmt_ms(ms)})")
        elif not ok and first_bad is None:
            cause = r.get("abort_reason") or r.get("error_code") or f"exit {r.get('returncode')}"
            first_bad = (r, cause)

    return {
        "steps": steps,
        "last_16": last_16,
        "last_33": last_33,
        "last_1s": last_1s,
        "last_10s": last_10s,
        "first_bad": first_bad,
        "peak_vram": peak_vram,
    }


def fmt_step_label(axis_key: str, v: Any) -> str:
    s = str(v)
    if axis_key == "fog_dust":
        mode, _, pts = s.partition(":")
        n = int(pts) if pts.isdigit() else 0
        if n == 0:
            return mode
        return fmt_val(n)
    if axis_key == "rigged":
        parts = s.split(":")
        if len(parts) == 3:
            p, b, t = parts
            if b == "44" and t == "50000":
                return f"{p}p"
            if t == "50000":
                return f"{p}p/{b}b"
            return f"{p}p/{fmt_val(int(t))}"
    return fmt_val(v)


def draw_limits_map(jsonl_path: str, out_png: str, title_suffix: str = "") -> None:
    rows = load_jsonl(jsonl_path)
    if not rows:
        raise RuntimeError(f"No rows in {jsonl_path}")

    present_axes = [(ax, lbl, unit) for ax, lbl, unit in AXIS_LABELS if any(r.get("axis") == ax for r in rows)]
    git_sha = next((r.get("git_sha", "")[:8] for r in reversed(rows) if r.get("git_sha")), "unknown")

    n = len(present_axes)
    fig_h = max(6.5, 2.2 + n * 0.72)
    fig, ax = plt.subplots(figsize=(20, fig_h), dpi=160)
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, n + 2.2)
    ax.axis("off")

    # Header
    ax.text(1.0, n + 1.65, f"RENDOM Engine Weight Limits Map{title_suffix}", fontsize=19, fontweight="bold", color="#111827")
    ax.text(
        1.0, n + 1.15,
        f"RTX 4090 (24 GB, quiet card alone)  |  Build {git_sha}  |  1080p steady GPU ms/frame  |  Stop cap: 85% VRAM / 8 GB free RAM / 10 s",
        fontsize=10.5, color="#4B5563",
    )

    # Legend pills
    leg_items = [
        ("#1E9E5A", "<= 16.7 ms (60 fps)"),
        ("#52B788", "<= 33.3 ms (30 fps)"),
        ("#E9B44C", "<= 1.0 s"),
        ("#E76F51", "<= 10 s"),
        ("#D9383A", "Fail / >10s / Cap"),
    ]
    lx = 52.0
    for col, txt in leg_items:
        ax.add_patch(patches.FancyBboxPatch((lx, n + 1.48), 1.3, 0.34, boxstyle="round,pad=0.05", fc=col, ec="none"))
        ax.text(lx + 1.7, n + 1.65, txt, fontsize=8.4, va="center", color="#1F2937", fontweight="semibold")
        lx += 9.5

    # Column headers
    y_hdr = n + 0.55
    ax.plot([0.8, 99.2], [y_hdr - 0.25, y_hdr - 0.25], color="#CBD5E1", lw=1.2)
    ax.text(1.0, y_hdr, "Axis", fontsize=10, fontweight="bold", color="#374151")
    ax.text(20.5, y_hdr, "FAST 1080p (doubling ladder)", fontsize=10, fontweight="bold", color="#374151")
    ax.text(50.0, y_hdr, "FINAL 1080p (doubling ladder)", fontsize=10, fontweight="bold", color="#374151")
    ax.text(79.0, y_hdr, "Edge Summary (Fast <=33ms / Final <=1s / Break)", fontsize=10, fontweight="bold", color="#374151")

    for idx, (axis_key, label, unit) in enumerate(present_axes):
        y = n - 0.5 - idx
        if idx % 2 == 1:
            ax.add_patch(patches.Rectangle((0.6, y - 0.42), 98.8, 0.84, fc="#EEF2F6", ec="none", zorder=0))

        ax.text(1.0, y + 0.10, label, fontsize=9.8, fontweight="bold", color="#111827", va="center")
        ax.text(1.0, y - 0.20, f"({unit})", fontsize=8.2, color="#6B7280", va="center")

        # Special rows: film_length and load_edit
        if axis_key == "film_length":
            steps = [r for r in rows if r.get("axis") == "film_length"]
            seen: dict[str, dict[str, Any]] = {}
            for r in steps:
                seen[str(r["value"])] = r
            ordered = list(seen.values())
            w = 27.5 / max(len(ordered), 1)
            for j, r in enumerate(ordered):
                col = "#1E9E5A" if r.get("ok") else "#D9383A"
                x0 = 20.5 + j * w
                ax.add_patch(patches.FancyBboxPatch((x0 + 0.12, y - 0.26), w - 0.24, 0.52, boxstyle="round,pad=0.04", fc=col, ec="none"))
                lbl_s = f"{fmt_val(r['value'])}s"
                sub_s = f"{r.get('dry_run_wall_ms', 0):.0f}ms" if r.get("ok") else (r.get("error_code") or "ERR")
                ax.text(x0 + w * 0.5, y + 0.08, lbl_s, fontsize=7.5, ha="center", va="center", color="white", fontweight="bold")
                ax.text(x0 + w * 0.5, y - 0.13, sub_s, fontsize=6.6, ha="center", va="center", color="white")
            last_ok = [r for r in ordered if r.get("ok")]
            first_err = [r for r in ordered if not r.get("ok")]
            ok_str = f"OK up to {last_ok[-1]['value']}s ({last_ok[-1]['meta']['frames_at_24fps']:,}f)" if last_ok else "none"
            err_str = f"Breaks at {first_err[0]['value']}s ({first_err[0].get('error_code')})" if first_err else "no hard fail"
            ax.text(79.0, y, f"{ok_str}\n{err_str}", fontsize=8.0, va="center", color="#1F2937")
            continue

        if axis_key == "world_size":
            ws_rows = [r for r in rows if r.get("axis") == "world_size"]
            by_q = {"fast_before": [], "fast_after": [], "final_after": []}
            for r in ws_rows:
                k = f"{r.get('quality')}_{r.get('phase', 'after')}"
                if k in by_q:
                    by_q[k].append(r)
            for col_x, key_list in ((20.5, by_q["fast_before"]), (34.8, by_q["fast_after"]), (50.0, by_q["final_after"])):
                if not key_list:
                    continue
                span_w = 13.6 if col_x < 50.0 else 27.8
                w = span_w / max(len(key_list), 1)
                for j, r in enumerate(key_list):
                    clean = bool(r.get("clean"))
                    col = "#1E9E5A" if clean else "#D9383A"
                    x0 = col_x + j * w
                    ax.add_patch(patches.FancyBboxPatch((x0 + 0.08, y - 0.26), w - 0.16, 0.52, boxstyle="round,pad=0.03", fc=col, ec="none"))
                    lbl_s = f"{fmt_val(r['value'])}m"
                    sub_s = "clean" if clean else "hatch"
                    ax.text(x0 + w * 0.5, y + 0.08, lbl_s, fontsize=6.6, ha="center", va="center", color="white", fontweight="bold")
                    ax.text(x0 + w * 0.5, y - 0.13, sub_s, fontsize=6.2, ha="center", va="center", color="white")
            ax.text(20.5, y + 0.34, "before fix", fontsize=6.8, color="#6B7280")
            ax.text(34.8, y + 0.34, "after fix (b302639)", fontsize=6.8, color="#065F46", fontweight="bold")
            ax.text(79.0, y, "Fast: 100m -> 40km clean after fix\nFinal: 100m..40km clean before & after", fontsize=7.8, va="center", color="#111827")
            continue

        if axis_key == "load_edit":
            le_fast: list[dict[str, Any]] = []
            le_final: list[dict[str, Any]] = []
            seen_le: dict[str, dict[str, Any]] = {}
            for r in rows:
                if r.get("axis") == "load_edit":
                    seen_le[str(r["value"])] = r
            for k, r in seen_le.items():
                if r.get("quality") == "fast" or k.endswith("_fast"):
                    le_fast.append(r)
                else:
                    le_final.append(r)
            for col_x, le_list in ((20.5, le_fast), (50.0, le_final)):
                w = 27.8 / max(len(le_list), 1)
                for j, r in enumerate(le_list):
                    k = str(r["value"])
                    ms = r.get("edit_wall_med_ms") if "warm" in k else r.get("cold_wall_ms")
                    col = budget_color(ms, bool(r.get("ok")))
                    x0 = col_x + j * w
                    ax.add_patch(patches.FancyBboxPatch((x0 + 0.1, y - 0.28), w - 0.2, 0.56, boxstyle="round,pad=0.03", fc=col, ec="none"))
                    sz = "10k" if "10k" in k else ("1M" if "1m" in k else "16M")
                    kind = "warm" if "warm" in k else "cold"
                    ax.text(x0 + w * 0.5, y + 0.10, f"{sz} {kind}", fontsize=6.8, ha="center", va="center", color="white", fontweight="bold")
                    ax.text(x0 + w * 0.5, y - 0.12, fmt_ms(ms), fontsize=6.7, ha="center", va="center", color="white")
            ax.text(79.0, y, "Warm serve edits: 48–54ms (fast), ~200ms (final)\nCold CLI pays GLB+BLAS load (up to 2.9s @16M)", fontsize=7.6, va="center", color="#1F2937")
            continue

        # Standard Fast + Final strips
        s_fast = summarize_axis(rows, axis_key, "fast", "1080p")
        s_final = summarize_axis(rows, axis_key, "final", "1080p")

        for col_x, summary in ((20.5, s_fast), (50.0, s_final)):
            steps = summary["steps"]
            if not steps:
                ax.text(col_x + 1.0, y, "(not measured yet)", fontsize=8.2, color="#9CA3AF", va="center")
                continue
            w = 27.8 / max(len(steps), 1)
            for j, r in enumerate(steps):
                ms = r.get("steady_gpu_ms")
                c = budget_color(ms, bool(r.get("ok")))
                if col_x < 50.0 and axis_key == "sdf_forms":
                    c = "#64748B"  # Slate grey: fast omits unbaked film_distance solids
                x0 = col_x + j * w
                ax.add_patch(patches.FancyBboxPatch((x0 + 0.10, y - 0.28), w - 0.20, 0.56, boxstyle="round,pad=0.03", fc=c, ec="none"))
                v_txt = fmt_step_label(axis_key, r.get("value"))
                if col_x < 50.0 and axis_key == "sdf_forms":
                    m_txt = "omitted"
                else:
                    m_txt = fmt_ms(ms) if r.get("ok") else (r.get("abort_reason") or r.get("error_code") or "ERR")[:8]
                ax.text(x0 + w * 0.5, y + 0.10, v_txt[:9], fontsize=7.0, ha="center", va="center", color="white", fontweight="bold")
                ax.text(x0 + w * 0.5, y - 0.12, m_txt, fontsize=6.7, ha="center", va="center", color="white")

        # Edge summary text
        f33 = s_fast["last_33"]
        fn1 = s_final["last_1s"]
        f_str = f"Fast<=33ms: {fmt_step_label(axis_key, f33['value'])} ({fmt_ms(f33['steady_gpu_ms'])})" if f33 else "Fast<=33ms: none"
        fn_str = f"Final<=1s: {fmt_step_label(axis_key, fn1['value'])} ({fmt_ms(fn1['steady_gpu_ms'])})" if fn1 else "Final<=1s: none"
        brk = s_fast["first_bad"] or s_final["first_bad"]
        b_str = f"Break: {fmt_step_label(axis_key, brk[0]['value'])} ({brk[1]})" if brk else f"Peak VRAM +{max(s_fast['peak_vram'], s_final['peak_vram'])} MiB"
        if axis_key == "sdf_forms":
            f_str = "Fast: omits unbaked SDFs"
            b_str = "Final >1s at 256:4 (4.57s) | Peak VRAM +1760 MiB"
        elif axis_key == "seethrough":
            b_str = "Fast ignores MASK (opaque) | Peak VRAM +1664 MiB"
        elif axis_key == "copies":
            b_str = "Fast draws boxes (mesh copies fallback) | +2142 MiB"
        ax.text(79.0, y + 0.14, f"{f_str}  |  {fn_str}", fontsize=7.6, va="center", color="#111827", fontweight="semibold")
        ax.text(79.0, y - 0.16, b_str, fontsize=7.4, va="center", color="#B91C1C" if brk else "#4B5563")

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.tight_layout(pad=0.4)
    plt.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}", flush=True)


def draw_part_b_sheet(part_b_dir: str, verdicts_json: str, out_png: str) -> None:
    """Build one clean contact sheet showing all 15 Part B scenes (final vs fast) with verdicts."""
    with open(verdicts_json, "r", encoding="utf-8") as fh:
        entries = json.load(fh)

    cols = 3
    rows_n = (len(entries) + cols - 1) // cols
    thumb_w, thumb_h = 360, 202
    gap = 6
    cell_w = thumb_w * 2 + gap + 24
    cell_h = thumb_h + 74
    header_h = 84
    canvas = Image.new("RGB", (cols * cell_w + 24, header_h + rows_n * cell_h + 24), (246, 248, 250))
    draw = ImageDraw.Draw(canvas)

    try:
        font_title = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 28)
        font_bold = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 16)
        font_sm = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 13)
    except Exception:
        font_title = font_bold = font_sm = ImageFont.load_default()

    draw.text((24, 18), "RENDOM Part B — Hard Picture Probes (1080p: FINAL left | FAST right)", fill=(17, 24, 39), font=font_title)
    draw.text((24, 52), "Honest visual verdicts after full-size inspection:  GREEN = good  |  AMBER = passes at a distance  |  RED = no", fill=(75, 85, 99), font=font_sm)

    badge_colors = {
        "good": (26, 150, 84),
        "passes at a distance": (217, 138, 24),
        "no": (205, 45, 48),
    }

    for idx, item in enumerate(entries):
        r = idx // cols
        c = idx % cols
        x0 = 18 + c * cell_w
        y0 = header_h + r * cell_h
        draw.rounded_rectangle([x0, y0, x0 + cell_w - 12, y0 + cell_h - 10], radius=8, fill=(255, 255, 255), outline=(210, 216, 224))

        slug = item["slug"]
        title = item["title"]
        verdict = item["verdict"].lower()
        reason = item["reason"]
        bc = badge_colors.get(verdict, (100, 100, 100))

        draw.text((x0 + 10, y0 + 8), f"{idx + 1:02d}. {title}", fill=(17, 24, 39), font=font_bold)
        badge_txt = verdict.upper()
        bw = max(72, len(badge_txt) * 9 + 16)
        draw.rounded_rectangle([x0 + cell_w - 22 - bw, y0 + 7, x0 + cell_w - 22, y0 + 29], radius=5, fill=bc)
        draw.text((x0 + cell_w - 22 - bw + 8, y0 + 10), badge_txt, fill=(255, 255, 255), font=font_sm)

        for side, q in enumerate(("final", "fast")):
            p = os.path.join(part_b_dir, slug, f"{q}.png")
            tx = x0 + 10 + side * (thumb_w + gap)
            ty = y0 + 34
            if os.path.exists(p):
                im = Image.open(p).convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
                canvas.paste(im, (tx, ty))
            else:
                draw.rectangle([tx, ty, tx + thumb_w, ty + thumb_h], fill=(40, 40, 44))
                draw.text((tx + 12, ty + 85), f"missing {q}.png", fill=(220, 80, 80), font=font_sm)
            draw.rectangle([tx, ty, tx + 52, ty + 20], fill=(0, 0, 0))
            draw.text((tx + 6, ty + 3), q.upper(), fill=(255, 255, 255), font=font_sm)

        draw.text((x0 + 10, y0 + 34 + thumb_h + 6), reason[:106], fill=(55, 65, 81), font=font_sm)

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    canvas.save(out_png, format="PNG")
    print(f"Wrote {out_png}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate limits_map.png and part_b_sheet.png")
    ap.add_argument("--in", dest="jsonl", default="out/limits/results.jsonl")
    ap.add_argument("--out", default="out/limits")
    ap.add_argument("--title-suffix", default="")
    ap.add_argument("--part-b-verdicts", help="Path to part_b_verdicts.json to also draw part_b_sheet.png")
    args = ap.parse_args()

    if os.path.exists(args.jsonl):
        draw_limits_map(args.jsonl, os.path.join(args.out, "limits_map.png"), title_suffix=args.title_suffix)
    if args.part_b_verdicts and os.path.exists(args.part_b_verdicts):
        draw_part_b_sheet(os.path.join(args.out, "part_b"), args.part_b_verdicts, os.path.join(args.out, "part_b_sheet.png"))


if __name__ == "__main__":
    main()
