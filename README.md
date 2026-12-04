# SIICL

SIICL is a research project toward a Switch 2 compatibility layer for Linux and Windows, to run your own Switch 2 game dumps. It runs natively on each, not through Wine: on Windows with the same Python code, DLLs built from `native/`, the GPU driver's Vulkan and a Win32 window ([docs/boot.md](docs/boot.md#running-on-windows)). It measures what a game needs, and has started on the layer itself: `siicl boot` loads a game and runs it until it reaches something siicl does not implement yet. [docs/roadmap.md](docs/roadmap.md) plans the work from these tools to running a game with 1:1 parity with the console. The current milestone is to boot the game and show the first frame it presents.

The progress site, [0x00trace.github.io/siicl](https://0x00trace.github.io/siicl/), shows the current milestone, the status of every stage and the history of the work. `uv run siicl site` builds it from the repository, and GitHub Actions deploys it on each push to main.

![The stages of each roadmap milestone, by status](docs/roadmap.svg)

## What it does today

- `siicl info` reads a NUP dump container and lists its files and metadata. It checks the table of contents against its SHA-256 hash.
- `siicl scan` extracts the executables from a NUP container in memory and reports:
  - which AArch64 architecture features the code uses (for example Armv8.1 atomics, Armv8.2 half-precision arithmetic, Armv8.3 pointer authentication), with counts
  - which supervisor calls (SVCs) the code makes, and which ones the process descriptor (NPDM) allows
  - which system registers the code reads and writes
  - the services the process may connect to

Reports go to `~/.cache/siicl/<title id>/` as `report.md` and `report.json`.

- `siicl boot` loads a game's executables into a guest address space and runs its threads in a CPU emulator. It handles their SVCs and answers their requests to system services (applet, time, file system with the romfs, accounts, network), until the game needs something siicl does not implement yet. It writes every SVC and service request, the game's own log messages, then where and why the run ended, with the registers and a named backtrace, to `~/.cache/siicl/<title id>/boot.log`.

- `siicl vzip` reads the VZIP archive that holds a game's data (the romfs of a NUP container):
  - `stats`: a summary and a count of file types
  - `list`: the index entries, with their asset paths when known
  - `paths`: recovers asset paths for index names and writes them to `~/.cache/siicl/<title id>/vzip-paths.tsv`
  - `extract`: writes chosen entries (by name, path or file type) to a folder outside the repository
  - `verify`: decompresses every entry and checks its CRC-32
  - `grep`: lists entries whose data contains a byte pattern
  - `shaders`: checks and summarises the compiled GPU shader binaries (`--nvdisasm SM86` also decodes each one)
  - `disasm`: disassembles one shader binary with NVIDIA's `nvdisasm`, or with siicl's own decoder (`--decoder siicl`)
  - `check-decoder`: compares siicl's instruction decoder with `nvdisasm` on every shader program
  - `check-gpu`: translates each compute program to SPIR-V, runs it on a Vulkan GPU, and compares the results with siicl's reference interpreter
  - `buffers`: matches GPU data entries, such as shader binaries, to the resources that own them

## Requirements

- Arch Linux packages: `python` (3.14), `uv`, `lz4`, `aarch64-linux-gnu-binutils`
- Optional: `cuda`, for `nvdisasm` (`siicl vzip disasm`, `siicl vzip shaders --nvdisasm`)
- Optional: a Vulkan driver and `vulkan-icd-loader`, for `siicl vzip check-gpu`; `spirv-tools`, for the tests that validate SPIR-V
- One package from PyPI at runtime, which `uv` installs: `unicorn`, the CPU emulator that runs the game's code
- Recommended: `cmake`, `boost` and `ninja`, to build the dynarmic backend in `native/` ([docs/cpu-backend.md](docs/cpu-backend.md)). Without it, `siicl boot` runs on Unicorn, about nine times slower
- On Windows: `uv` (`winget install astral-sh.uv`) and a GPU driver with Vulkan. `siicl_dynarmic.dll` and `lz4.dll` are cross-compiled on Linux with `mingw-w64-gcc` ([docs/cpu-backend.md](docs/cpu-backend.md#for-windows)), and `scripts/windows.sh` runs siicl on Windows from WSL

## Usage

```sh
uv run siicl info  ~/Games/game_dumps/switch_2/game.nup
uv run siicl scan  ~/Games/game_dumps/switch_2/game.nup
uv run siicl scan  ~/Games/game_dumps/switch_2/game.nup --module main --jobs 8
uv run siicl boot  ~/Games/game_dumps/switch_2/game.nup
uv run siicl vzip stats  ~/Games/game_dumps/switch_2/game.nup
uv run siicl vzip paths  ~/Games/game_dumps/switch_2/game.nup
uv run siicl vzip extract ~/Games/game_dumps/switch_2/game.nup --out ~/siicl-out --path data/dir/file.png.import
```

To build the dynarmic backend, which `siicl boot` runs the game on when it is built:

```sh
git submodule update --init native/dynarmic
cmake -S native -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/native
```

## No game content in this repository

Game files, anything extracted from them, and screenshots or recordings of a game must never be committed. See [CLAUDE.md](CLAUDE.md) for the full rule. After cloning, enable the pre-commit hook that enforces it:

```sh
git config core.hooksPath .githooks
```

## Formats

- [docs/roadmap.md](docs/roadmap.md): the milestones from the research tools to parity with the console, and the status of each stage. `uv run siicl roadmap` redraws its chart from the stage tables
- [docs/nup-format.md](docs/nup-format.md): the NUP container, as worked out from a sample
- [docs/vzip-format.md](docs/vzip-format.md): the VZIP archive in a NUP container's romfs
- [docs/zbic-format.md](docs/zbic-format.md): ZBIC, the Zstandard variant that compresses some NSO segments
- [docs/shader-format.md](docs/shader-format.md): the compiled GPU shader binaries in a VZIP archive
- [docs/sass-decoder.md](docs/sass-decoder.md): the GPU instruction decoder and the encoding it reads
- [docs/interpreter.md](docs/interpreter.md): the reference interpreter that runs compute programs on the CPU
- [docs/translation.md](docs/translation.md): the translation of compute programs to SPIR-V
- [docs/gpu-check.md](docs/gpu-check.md): how translations are checked on a GPU, and the results on the sample
- [docs/boot.md](docs/boot.md): how `siicl boot` loads a game and starts it, and what the boot log shows
- [docs/cpu-backend.md](docs/cpu-backend.md): measurements of the Unicorn backend, and the plan for a CPU backend for real-time play

## License

Copyright (C) 2026 0x00trace

siicl is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. The text of version 2 is in [LICENSE](LICENSE).

siicl is distributed in the hope that it will be useful, but without any warranty; without even the implied warranty of merchantability or fitness for a particular purpose. See the GNU General Public License for more details.
