# RENDOM

An offline renderer for short vertical art films, in Rust on raw Vulkan with ray queries. It draws 3D models and very many moving pieces (stones, dust, blades) in one picture, and it is made to be driven from the command line, by people and by AI agents. Its rule: beautiful, quick to make, quick to draw (`AGENTS.md`). From a story to a film: `docs/AGENT_WORKFLOW.md`.

- **Every frame stands alone.** A frame drawn by itself, in a row or after a restart has the same bytes, and after a change only the frames that show it are drawn again.
- **A scene is text.** Names, relations and strikes of a clock instead of loose numbers; every change is a command with a dry run and an undo.
- **Many pieces.** 100,000 flying stones and 2,000,000 lit grains of dust in one frame; walls fall by a simulation that is calculated once.
- **Many looks.** Drawn, washed or plain, over the same scene.

```sh
rendom guide          # start here: one page for each subject, each with an example that runs
rendom doctor         # is this machine ready?
```

`docs/ARCHITECTURE.md` explains the crates and their contracts, `docs/measurements.md` what was measured. Built and tested on Windows with an NVIDIA RTX 4090; it needs Vulkan 1.3 with ray queries, a Rust toolchain and the Slang compiler (`RENDOM_TOOLS`). Other systems have not been tried. `py tools/pack.py <new folder>` makes a folder from which the program runs alone.

The project is young, and its formats still change.

## Licence

No licence has been chosen yet: the source may be read here, all other rights are reserved. Parts of others and their licences are listed in `docs/ARCHITECTURE.md`; fonts have theirs beside them.

## Security

See [SECURITY.md](SECURITY.md).
