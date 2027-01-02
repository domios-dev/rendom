"""Scope the guide example gate from the git diff against a base ref.

Prints shell-safe KEY=VALUE lines describing which guide topics and help commands
to run:
- Unrelated diff: MODE=skip
- Guide pages only: run only the changed pages (both CPU and GPU blocks).
- CLI command files: run all pages without the card, and run GPU examples only for
  pages and help commands that name the changed command(s) (plus any changed pages).
- Shared CLI / guide test harness files: run the full set.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
GUIDE_DIR = ROOT / "docs" / "guide"
CLI_SRC = ROOT / "crates" / "rendom-cli" / "src"
COMMANDS_DIR = CLI_SRC / "commands"

# Files that only affect guide/help rendering or search, not GPU drawing.
GUIDE_UI_FILES = {
    "crates/rendom-cli/src/guide.rs",
    "crates/rendom-cli/src/guide_find.rs",
}

# Files whose changes can affect any guide test or any GPU command.
FULL_TRIGGER_PREFIXES = (
    "crates/rendom-cli/tests/guide.rs",
    "crates/rendom-cli/tests/shell/",
    "tests/fixtures/first/",
    "crates/rendom-cli/src/main.rs",
    "crates/rendom-cli/src/table.rs",
    "crates/rendom-cli/src/load.rs",
    "crates/rendom-cli/src/still.rs",
    "crates/rendom-cli/src/surface.rs",
    "crates/rendom-cli/src/letters.rs",
    "crates/rendom-cli/src/commands/mod.rs",
    "crates/rendom-cli/src/commands/words.rs",
    "crates/rendom-cli/src/commands/draw.rs",
    "crates/rendom-cli/src/commands/drawn.rs",
    "crates/rendom-cli/src/commands/knobs.rs",
    "crates/rendom-cli/src/commands/scene/change.rs",
    "crates/rendom-cli/src/commands/scene/mod.rs",
    "crates/rendom-cli/src/commands/scene/read.rs",
    "crates/rendom-cli/src/commands/scene/hook.rs",
)

RENDER_QUALITIES = ("clay", "raw", "draft", "look", "final", "fast", "fast_half")

# Pipeline help commands that run inside `every_gpu_example_in_guide_and_help_runs_on_card_and_matches_form`
# even though their own `needs_gpu` flag is false.
GPU_PIPELINE_COMMANDS = {
    "job status",
    "film check",
    "export clip",
    "shot paint look",
    "shot paint put",
    "compose choose",
}


def git_changed_files(base: str) -> list[str]:
    files: set[str] = set()
    has_base = (
        subprocess.run(
            ["git", "rev-parse", "--verify", "-q", base],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )
    if has_base:
        diff_cmd = ["git", "diff", "--name-only", base]
    else:
        diff_cmd = ["git", "diff", "--name-only", "HEAD~1", "HEAD"]
    out = subprocess.run(diff_cmd, cwd=ROOT, capture_output=True, text=True)
    if out.returncode == 0:
        files.update(line.strip().replace("\\", "/") for line in out.stdout.splitlines() if line.strip())
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if untracked.returncode == 0:
        files.update(line.strip().replace("\\", "/") for line in untracked.stdout.splitlines() if line.strip())
    return sorted(files)


def parse_commands_in_file(path: pathlib.Path) -> tuple[set[str], set[str], set[str]]:
    """Return `(all_commands, gpu_or_pipeline_commands, topic_names)` declared in a command file."""
    if not path.is_file():
        return set(), set(), set()
    txt = path.read_text(encoding="utf-8", errors="ignore")
    cmds: set[str] = set()
    gpu_cmds: set[str] = set()
    topics: set[str] = set()

    # Scan each `path: &[...]` and check whether its owning Command block has `needs_gpu: true`.
    matches = list(re.finditer(r"path:\s*&\[([^\]]+)\]", txt))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(txt)
        chunk = txt[m.start():end]
        is_gpu = re.search(r"needs_gpu:\s*true", chunk) is not None
        lits = re.findall(r'"([^"]+)"', m.group(1))
        names: list[str] = []
        if lits == ["render"] and "Quality::" in m.group(1):
            names = [f"render {q}" for q in RENDER_QUALITIES]
        elif lits:
            names = [" ".join(lits)]
        for name in names:
            cmds.add(name)
            if is_gpu or name in GPU_PIPELINE_COMMANDS:
                gpu_cmds.add(name)

    for m in re.findall(r"command!\s*\(\s*\[([^\]]+)\]", txt):
        lits = re.findall(r'"([^"]+)"', m)
        if lits:
            name = " ".join(lits)
            cmds.add(name)
            if name in GPU_PIPELINE_COMMANDS:
                gpu_cmds.add(name)

    for t in re.findall(r'topic:\s*"([^"]+)"', txt):
        topics.add(t)

    return cmds, gpu_cmds, topics


def commands_for_source(rel: str) -> tuple[set[str], set[str], set[str], bool]:
    """Map a changed file under `crates/rendom-cli/src/commands/` to `(cmds, gpu_cmds, topics, fallback_full)`."""
    p = ROOT / rel
    cmds, gpu_cmds, topics = parse_commands_in_file(p)
    if cmds:
        return cmds, gpu_cmds, topics, False

    parts = pathlib.PurePosixPath(rel).parts
    # crates / rendom-cli / src / commands / <sub...>
    if len(parts) >= 6:
        sub = parts[4]
        stem = pathlib.PurePosixPath(rel).stem
        if sub == "scene":
            scene_cmds, scene_gpu_cmds, _ = parse_commands_in_file(COMMANDS_DIR / "scene" / "mod.rs")
            prefix_map = {
                "cloth": ("scene cloth",),
                "edges": ("scene check",),
                "hold": ("scene hold", "scene release", "scene lock", "scene unlock"),
                "ik": ("scene ik",),
                "keys": ("scene motion",),
                "letters": ("scene letters",),
                "mesh": ("scene mesh",),
                "motion": ("scene motion",),
                "retarget": ("scene retarget",),
                "together": ("scene undo", "scene log", "scene diff", "scene hold", "scene release"),
                "wind": ("scene wind",),
            }
            prefixes = prefix_map.get(stem, (f"scene {stem}",))
            matched = {c for c in scene_cmds if any(c == pre or c.startswith(pre + " ") for pre in prefixes)}
            matched_gpu = matched & scene_gpu_cmds
            if matched:
                return matched, matched_gpu, {stem} if (GUIDE_DIR / f"{stem}.md").is_file() else set(), False
        if sub == "frame_cache":
            p_cmds, p_gpu, p_topics = parse_commands_in_file(COMMANDS_DIR / "play.rs")
            c_cmds, c_gpu, c_topics = parse_commands_in_file(COMMANDS_DIR / "cache.rs")
            return p_cmds | c_cmds, p_gpu | c_gpu, p_topics | c_topics, False
        for parent in (COMMANDS_DIR / f"{sub}.rs", COMMANDS_DIR / sub / "mod.rs"):
            p_cmds, p_gpu, p_topics = parse_commands_in_file(parent)
            if p_cmds:
                return p_cmds, p_gpu, p_topics, False

    return set(), set(), set(), True


def guide_gpu_topics() -> dict[str, str]:
    """Return `{topic: full_markdown_text}` for every guide page that has a `sh gpu` block."""
    out: dict[str, str] = {}
    for md in sorted(GUIDE_DIR.glob("*.md")):
        raw = md.read_text(encoding="utf-8", errors="ignore")
        if "```sh gpu" in raw:
            out[md.stem] = raw
    return out


def topic_names_command(raw: str, cmd: str) -> bool:
    pat = r"\brendom\s+" + r"\s+".join(re.escape(w) for w in cmd.split()) + r"(?=\s|$|[`.,;)\"'])"
    return re.search(pat, raw) is not None


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "main"
    changed = git_changed_files(base)

    changed_pages: set[str] = set()
    changed_cmd_files: list[str] = []
    touched_guide_ui = False
    need_full = False
    matched_files: list[str] = []

    for f in changed:
        if any(f == pre or f.startswith(pre) for pre in FULL_TRIGGER_PREFIXES):
            need_full = True
            matched_files.append(f)
        elif f.startswith("docs/guide/"):
            matched_files.append(f)
            if f.endswith(".md"):
                changed_pages.add(pathlib.PurePosixPath(f).stem)
            elif f.startswith("docs/guide/pictures/") and f.endswith(".png"):
                changed_pages.add(pathlib.PurePosixPath(f).stem)
        elif f in GUIDE_UI_FILES:
            touched_guide_ui = True
            matched_files.append(f)
        elif f.startswith("crates/rendom-cli/src/commands/") and f.endswith(".rs"):
            changed_cmd_files.append(f)
            matched_files.append(f)
        elif f.startswith("crates/rendom-cli/src/"):
            need_full = True
            matched_files.append(f)

    if not matched_files:
        print("MODE=skip")
        return 0

    gpu_pages = guide_gpu_topics()

    if need_full:
        print("MODE=full")
        print("CPU_TOPICS=all")
        print("CPU_HELP=all")
        print("GPU_TOPICS=all")
        print("GPU_HELP=all")
        print(f"MATCHED={' '.join(matched_files[:5])}")
        return 0

    if not changed_cmd_files and not touched_guide_ui:
        # Only docs/guide files changed (e.g. one or more pages or manifest.json).
        if not changed_pages:
            print("MODE=skip")
            return 0
        pages_csv = ",".join(sorted(changed_pages))
        gpu_csv = ",".join(sorted(p for p in changed_pages if p in gpu_pages)) or "none"
        print("MODE=pages")
        print(f"CPU_TOPICS={pages_csv}")
        print("CPU_HELP=none")
        print(f"GPU_TOPICS={gpu_csv}")
        print("GPU_HELP=none")
        print(f"MATCHED={' '.join(matched_files[:5])}")
        return 0

    # Command files and/or guide UI files changed: run all pages without the card, and run
    # GPU examples only for pages/help that name the changed commands (plus any changed pages).
    all_cmds: set[str] = set()
    all_gpu_cmds: set[str] = set()
    all_topics: set[str] = set(changed_pages)
    for f in changed_cmd_files:
        cmds, gpu_cmds, topics, fallback = commands_for_source(f)
        if fallback:
            print("MODE=full")
            print("CPU_TOPICS=all")
            print("CPU_HELP=all")
            print("GPU_TOPICS=all")
            print("GPU_HELP=all")
            print(f"MATCHED={' '.join(matched_files[:5])}")
            return 0
        all_cmds |= cmds
        all_gpu_cmds |= gpu_cmds
        all_topics |= topics

    matched_gpu_topics: set[str] = {t for t in all_topics if t in gpu_pages}
    for topic, raw in gpu_pages.items():
        if any(topic_names_command(raw, cmd) for cmd in all_cmds):
            matched_gpu_topics.add(topic)

    gpu_topics_csv = ",".join(sorted(matched_gpu_topics)) or "none"
    gpu_help_csv = ",".join(sorted(all_gpu_cmds)) or "none"

    print("MODE=commands")
    print("CPU_TOPICS=all")
    print("CPU_HELP=all")
    print(f"GPU_TOPICS={gpu_topics_csv}")
    print(f"GPU_HELP={gpu_help_csv}")
    print(f"MATCHED={' '.join(matched_files[:5])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
