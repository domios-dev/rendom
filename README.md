# RENDOM

![Four frames of a short film drawn with this engine](docs/pictures/jack.jpg)

An offline renderer for short vertical art films, in Rust on raw Vulkan with ray queries. It draws 3D models and very many moving pieces (stones, dust, blades) in one picture, and it is made to be driven from the command line, by people and by AI agents. Its rule: beautiful, quick to make, quick to draw (`AGENTS.md`). From a story to a film: `docs/AGENT_WORKFLOW.md`.

- **Every frame stands alone.** A frame drawn by itself, in a row or after a restart has the same bytes, and after a change only the frames that show it are drawn again.
- **A scene is text.** Names, relations and strikes of a clock instead of loose numbers; every change is a command with a dry run and an undo.
- **Many pieces.** 100,000 flying stones and 2,000,000 lit grains of dust in one frame; walls fall by a simulation that is calculated once.
- **Many looks.** Drawn, washed or plain, over the same scene.
- **Made for agents, open to hands.** Every tool is a command with a guide page, a dry run and an error that says what to do next, and the agent skill is built in (`rendom skill`, `rendom skill install --to <folder>`). The play window lets a person scrub, move the camera and move things while an agent works on the same scene.
- **From an idea to a light model.** Think a form up as a distance function, bake it to a mesh (`rendom bake form`), cut its triangles (`rendom model light`), paint it (`rendom paint`).
- **Paint over a frame, inside the scene.** `rendom shot paint` captures a frame, takes your painting and lays it back onto the surfaces.

It is built for one person's way of working. It may still be useful to you; take what you like.

## Build it

You need Windows, a graphics card with Vulkan 1.3 and ray queries (tested on an NVIDIA RTX 4090 only), Rust (the version in `rust-toolchain.toml` installs itself) and the Slang compiler 2026.24.2.

1. Download the Windows x86_64 release `slang-2026.24.2` from <https://github.com/shader-slang/slang/releases> and unpack it so that you have `C:\tools\slang-2026.24.2\bin\slang-compiler.dll`.
2. Build and look:

```powershell
$env:RENDOM_TOOLS = "C:\tools"
git clone https://github.com/domios-dev/rendom
cd rendom
cargo build --release -p rendom-cli
.\target\release\rendom.exe doctor    # is this machine ready?
.\target\release\rendom.exe guide     # start here: one page for each subject, each with an example that runs
```

Your first picture: `rendom guide start`. From a story to a film, with an agent: `docs/AGENT_WORKFLOW.md`.

`docs/ARCHITECTURE.md` explains the crates and their contracts, `docs/measurements.md` what was measured. `py tools/pack.py <new folder>` makes a folder from which the program runs alone. The project is young, and its formats still change.

## Licence

[MIT](LICENSE). Parts of others and their licences are listed in `docs/ARCHITECTURE.md`; fonts have theirs beside them. The pictures of the film in `docs/pictures` show what the engine does; the film itself is not part of the licence.

## Contributing

This is one person's engine, built around one way of working, so pull requests are closed. Fork it, change it, ship it: the licence allows all of that.

## Security

See [SECURITY.md](SECURITY.md).
