"""Makes a folder from which RENDOM runs, without this source folder.

    py tools/pack.py out/rendom [--no-build]

The folder must be new or empty. The script builds the program, copies what it needs beside it, and prints every file
with its size and licence, and the sum. Nothing leaves this computer.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OWN = "RENDOM's own; no licence is given yet"
SLANG = "Apache-2.0 WITH LLVM-exception"
MICROSOFT = "Microsoft Visual C++ Redistributable terms"
# Slang loads the second one to optimise the SPIR-V. It asks for no other of its libraries here.
SLANG_FILES = {
    "slang-compiler.dll": SLANG,
    "slang-glslang.dll": "BSD-3-Clause, Apache-2.0 and others: glslang and SPIRV-Tools, third-party-notices/",
}
RUNTIME = ["msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"]
FONTS = {
    "crates/rendom-letters/assets/fonts/LICENSE_CAVEAT_OFL.txt": "OFL-1.1",
    "crates/rendom-letters/assets/fonts/LICENSE_FIRA_SANS_OFL.txt": "OFL-1.1",
    "crates/rendom-sheet/assets/fonts/LICENSE_DEJAVU.txt": "Bitstream Vera and Arev terms",
}


def stop(message, step):
    sys.exit(f"pack: {message}\n  next step: {step}")


def cargo(*words):
    done = subprocess.run(["cargo", *words], cwd=ROOT, stdout=subprocess.PIPE, encoding="utf-8")
    if done.returncode:
        stop(f"cargo {words[0]} failed", "read the lines above")
    return done.stdout


def slang_folder():
    """The release that the program is built with; crates/rendom-shader/build.rs names it."""
    text = (ROOT / "crates/rendom-shader/build.rs").read_text(encoding="utf-8")
    default, release = (re.search(rf'const {name}: &str = "(.+?)"', text)[1] for name in ("DEFAULT_TOOLS", "SLANG"))
    folder = Path(os.environ.get("RENDOM_TOOLS", default)) / release
    if not (folder / "bin/slang-compiler.dll").is_file():
        stop(f"{folder} holds no Slang", f"unpack {release} there, or set RENDOM_TOOLS to the folder that holds {release}")
    return folder


def runtime_folder():
    """The libraries of the C++ runtime that may be handed on, from the newest Visual Studio."""
    search = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    words = ["-products", "*", "-latest", "-find", r"VC\Redist\MSVC\*\x64\Microsoft.VC*.CRT\vcruntime140.dll"]
    found = []
    if search.is_file():
        found = subprocess.run([str(search), *words], stdout=subprocess.PIPE, encoding="utf-8").stdout.split("\n")
    found = [Path(line.strip()).parent for line in found if line.strip()]
    if not found:
        stop("the redistributable C++ runtime is not on this computer", "install the C++ build tools of Visual Studio")
    return found[-1]


def rust_licences():
    """Name, licence and licence text of every foreign crate that is linked into the program."""
    data = json.loads(cargo("metadata", "--format-version", "1", "--locked", "--filter-platform", "x86_64-pc-windows-msvc"))
    packages = {package["id"]: package for package in data["packages"]}
    nodes = {node["id"]: node for node in data["resolve"]["nodes"]}
    open_, seen = [id for id, package in packages.items() if package["name"] == "rendom-cli"], set()
    while open_:
        id = open_.pop()
        if id in seen:
            continue
        seen.add(id)
        for dep in nodes[id]["deps"]:
            macro = any("proc-macro" in target["kind"] for target in packages[dep["pkg"]]["targets"])
            if not macro and any(kind["kind"] is None for kind in dep["dep_kinds"]):
                open_.append(dep["pkg"])
    parts = ["Rust libraries inside rendom.exe, each with its licence. The Rust standard library is MIT OR Apache-2.0.\n"]
    without = []
    foreign = sorted((packages[id] for id in seen if packages[id]["source"]), key=lambda p: (p["name"], p["version"]))
    for package in foreign:
        folder = Path(package["manifest_path"]).parent
        texts = [f for f in sorted(folder.iterdir()) if f.is_file() and re.match(r"(?i)licen[cs]e|copying|unlicense|notice", f.name)]
        parts.append(f"{'=' * 100}\n{package['name']} {package['version']}: {package['license']}\n{package['repository'] or ''}\n")
        parts += [f"--- {text.name}\n{text.read_text(encoding='utf-8', errors='replace')}\n" for text in texts]
        if not texts:
            without.append(package["name"])
    return "\n".join(parts), len(foreign), without


def main():
    words = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    words.add_argument("folder", type=Path)
    words.add_argument("--no-build", action="store_true", help="take the release program that is there")
    asked = words.parse_args()
    out = asked.folder.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        stop(f"{out} is not empty", "name a new folder; this script deletes nothing")
    slang, runtime = slang_folder(), runtime_folder()
    if not asked.no_build:
        cargo("build", "--release", "--locked", "-p", "rendom-cli")
    target = Path(json.loads(cargo("metadata", "--format-version", "1", "--no-deps"))["target_directory"])
    program = target / "release/rendom.exe"
    if not program.is_file():
        stop(f"{program} is not there", "leave out --no-build")
    rust, crates, without = rust_licences()

    files = []

    def put(source, name, licence):
        place = out / name
        place.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(source, Path):
            shutil.copy2(source, place)
        else:
            place.write_text(source, encoding="utf-8", newline="\n")
        files.append((name, place.stat().st_size, licence))

    put(program, "rendom.exe", f"{OWN}. Inside: {crates} Rust libraries and three fonts, see licences/")
    for name in RUNTIME:
        put(runtime / name, name, MICROSOFT)
    for name, licence in SLANG_FILES.items():
        put(slang / "bin" / name, f"{slang.name}/bin/{name}", licence)
    put(slang / "LICENSE", f"{slang.name}/LICENSE", "text of the licence of Slang")
    for folder in ("LICENSES", "third-party-notices"):
        for file in sorted((slang / folder).iterdir()):
            put(file, f"{slang.name}/{folder}/{file.name}", "text of a licence of a part of Slang")
    put(rust, "licences/rust-libraries.txt", "texts of the licences of the Rust libraries")
    for file in ("LICENSE", "NOTICE.md"):
        put(ROOT / "crates/rendom-model/vendor/xatlas" / file, f"licences/xatlas-{file}", "xatlas and included MIT notices")
    put(ROOT / "crates/rendom-model/vendor/pmp-notice/LICENSE.txt", "licences/PMP-LICENSE.txt", "PMP remeshing algorithm, MIT")
    for file, licence in FONTS.items():
        put(ROOT / file, f"licences/{Path(file).name}", f"text of the licence of a font: {licence}")

    print(f"{out}\n")
    wide = max(len(name) for name, _, _ in files)
    for name, size, licence in files:
        print(f"{name:<{wide}}  {size:>12,}  {licence}")
    print(f"{f'sum of {len(files)} files':<{wide}}  {sum(size for _, size, _ in files):>12,}  bytes")
    if without:
        print(f"\nThese libraries bring no text of their licence, only its name: {', '.join(without)}")
    print("\nMust be on the computer: Windows 10 or 11, a graphics card with ray queries and its driver (Vulkan),")
    print("ffmpeg and ffprobe on PATH for clips, Python only for scenes whose tables a script makes.")
    print("Try it: rendom.exe doctor")


main()
