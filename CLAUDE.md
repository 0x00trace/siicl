# SIICL

Research tools toward a Switch 2 compatibility layer (SIICL) that runs the user's own Switch 2 game dumps natively on Linux and on Windows, never through Wine. The repo holds readers for the dump formats, a scanner that measures what a game's code needs from the CPU and the OS, a GPU shader translator, and the start of the layer itself (`siicl boot`). `docs/roadmap.md` plans the work from the research tools to running the sample with 1:1 parity with the console, in milestones and stages, and records the status of each stage.

## Rule: no game content in this repository

Never commit game files or anything taken from them. This covers dumps, extracted executables and NPDM files, romfs files, icons, shaders, disassembly or decompiled code, strings, screenshots, video or audio of a game, and reports generated from a dump.

- Keep these outside the repository. The tools write to `~/.cache/siicl` by default and refuse an output folder inside the repository.
- This includes saved output of `siicl vzip disasm`. The hook refuses `.sass` and `.disasm` files, but can't recognize disassembly saved under other names.
- Tests use synthetic data that the test builds itself. Never point a test at a real dump.
- The pre-commit hook in `.githooks/` refuses such files. Enable it in each clone with `git config core.hooksPath .githooks`.
- Describe formats in `docs/` in general terms. Don't name the game a sample came from, and don't copy its file names or values.

## Rule: keep the roadmap current

- A pull request that starts or finishes a stage of `docs/roadmap.md` changes the stage's status there in the same pull request: `Done`, `In progress` or `Planned`. When the boot of the sample gets further, it also updates the progress note of the current milestone: a summary of a few sentences in its first paragraph, and the account in the paragraphs after it. The progress site shows the summary and folds the account away.
- After a change to a stage table, run `uv run siicl roadmap` to redraw `docs/roadmap.svg`. `tests/test_roadmap.py` fails when the drawing doesn't match the tables.
- When work shows that a stage is missing, is too large or belongs to another milestone, change the tables in a pull request of its own.

## Commands

`docs/development.md` has every command (describing, scanning and booting dumps, `vzip`, the native and Windows builds, parity runs against the Python reference, running on Windows) and the tools each needs. The everyday ones:

- Rust: `cargo test`, `cargo clippy --all-targets` and `cargo fmt`. `siicl-cpu` needs `git submodule update --init native/dynarmic`.
- Python: `uv run --offline pytest` (the system `pytest` can't import `unicorn`), `uvx ruff check` and `uvx ruff format`.
- CI (`.github/workflows/ci.yml`) runs all of these on Linux, and the Rust tests on Windows, cross-built with MinGW.

## Rules for the code

- Targets are native Linux and native Windows. Keep platform code behind the seams milestone 4's design decisions name (the Vulkan loader, the window and its input, the native libraries, file locks and paths), and add no Linux-only assumptions to new code. Measure speed natively on Windows: WSL's Vulkan is lavapipe, on the CPU.
- siicl is being rewritten in Rust (`crates/`, stages 6, 7 and 10 of milestone 4). The Python code is frozen at the tag `pyref-1`, the reference each Rust part is checked against: byte for byte for logs and output, pixel for pixel for frames. Don't change the Python runtime on `main`; a fix to the reference goes on the `python-reference` branch and is tagged again. Remove a Python module and its tests only once Rust tests of the same names check what they checked, except the Unicorn-only tests in `test_cpu.py` and `test_cpu_compare.py`, which go with Unicorn; the tests there that check dynarmic against the architecture's definition are ported. Python stays only for the progress site, the roadmap chart and the pre-commit hook.
- Record each new Rust crate in `docs/development.md`, with what it's for, in the pull request that adds it. Add no Python runtime packages without asking. Rust tests build their synthetic data the way the Python tests do.
- A change to dynarmic is a commit on the `siicl` branch of `github.com/0x00trace/dynarmic`, pushed there before the commit here that moves the `native/dynarmic` submodule to it.
- Dumps live on the Windows drive D:, in `D:\switch_2` (`/mnt/d/switch_2` in WSL). Keep a boot's `--save` folder on the Windows side too.
