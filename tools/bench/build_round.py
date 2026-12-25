"""Build a contestant commit in a detached worktree outside the repo.

Because RENDOM crates locate their `.slang` shader folders via `CARGO_MANIFEST_DIR`
at runtime, each built `rendom.exe` must stay paired with the worktree where it was
compiled while it is being measured.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

DEFAULT_WORKTREE = Path("C:/Developer/art-engine-refs/bench/wt-round")
DEFAULT_TARGET_DIR = Path("C:/Developer/art-engine-refs/bench/wt-target")


def run(cmd: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"cwd: {cwd}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc


def prepare_worktree(repo: Path, worktree: Path, commit: str, merge_main: bool) -> Path:
    if worktree.exists():
        # Reuse existing worktree cleanly.
        run(["git", "reset", "--hard"], cwd=worktree)
        run(["git", "clean", "-fdx"], cwd=worktree)
        run(["git", "checkout", "--detach", commit], cwd=worktree)
    else:
        worktree.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "worktree", "add", "--detach", str(worktree), commit], cwd=repo)

    if merge_main:
        run(["git", "merge", "--no-edit", "main"], cwd=worktree)
    return worktree


def build_rendom(worktree: Path, target_dir: Path) -> Path:
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir)
    proc = subprocess.run(
        ["cargo", "build", "--release", "-p", "rendom-cli"],
        cwd=str(worktree),
        env=env,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"cargo build failed with rc={proc.returncode}")
    exe = target_dir / "release" / "rendom.exe"
    if not exe.is_file():
        raise RuntimeError(f"Expected binary missing: {exe}")
    return exe


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Checkout and build a commit in an isolated judge worktree.")
    p.add_argument("--commit", required=True, help="Commit SHA or ref to build")
    p.add_argument("--repo", default=".", help="Path to git repository")
    p.add_argument("--worktree", default=str(DEFAULT_WORKTREE))
    p.add_argument("--target-dir", default=str(DEFAULT_TARGET_DIR))
    p.add_argument(
        "--merge-main",
        action="store_true",
        help="Real-merge `main` into the detached worktree before building (for commits predating --linear).",
    )
    args = p.parse_args(argv)

    repo = Path(args.repo).resolve()
    worktree = Path(args.worktree).resolve()
    target_dir = Path(args.target_dir).resolve()

    prepare_worktree(repo, worktree, args.commit, args.merge_main)
    exe = build_rendom(worktree, target_dir)
    print(str(exe))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
