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

- Rust tests, lint and format: `cargo test`, `cargo clippy --all-targets` and `cargo fmt`. Build for Windows in WSL: `cargo build --release --target x86_64-pc-windows-gnu`. `siicl-cpu` builds dynarmic from `native/` with CMake, so the workspace needs `git submodule update --init native/dynarmic` (pacman packages `cmake` and `boost`; Ninja when installed)
- Tests: `uv run --offline pytest`. The system `pytest` does not work: it can't import `unicorn` from the project's environment.
- Lint and format: `uvx ruff check` and `uvx ruff format`
- Describe a dump: `uv run siicl info <file.nup>`, or with the Rust `siicl`: `cargo build --release`, then `target/release/siicl info <file.nup>`. The crates of the rewrite so far: `siicl-host` (paths, PNG, Python's formatting: `repr`, `,`, `g`, `.6f`, `#x`, `round` and `Counter` order), `siicl-dump` (NUP, LZ4, NSO, ZBIC, NPDM, romfs, symbols), `siicl-cpu` (dynarmic, linked in), `siicl-gpu` (GPFIFO, the macro engine, the 3D, compute, inline-to-memory and copy engines, surfaces), `siicl-kernel` (the address space, the loader, the kernel objects and the boot log) and `siicl` (the program); `testkit` features build synthetic dumps for tests, assemble AArch64 test programs without binutils, and build macro programs
- Scan a dump: `uv run siicl scan <file.nup>`
- Boot a dump until it stops, and write `boot.log`: `uv run siicl boot <file.nup>`. It runs on dynarmic when the library below is built, and on Unicorn otherwise; `--cpu unicorn` or `--cpu dynarmic` chooses
- Read the game data archive: `uv run siicl vzip stats|list|paths|extract|verify|grep|shaders|disasm|buffers|check-decoder <file.nup>`
- Check the SPIR-V translation of compute programs on the GPU: `uv run siicl vzip check-gpu <file.nup>`
- Redraw the roadmap chart from the stage tables: `uv run siicl roadmap`. `--check` only reports whether `docs/roadmap.svg` matches them
- Build the progress site: `uv run siicl site`, which writes `build/site`. GitHub Actions deploys it to GitHub Pages on each push to main (`.github/workflows/pages.yml`)
- Build the dynarmic backend's C library: `git submodule update --init native/dynarmic`, then `cmake -S native -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release` and `cmake --build build/native`
- Build the Windows DLLs (`siicl_dynarmic.dll` and `lz4.dll`) in WSL with MinGW: `git submodule update --init native/dynarmic native/lz4`, then `cmake -S native -B build/native-windows -DCMAKE_TOOLCHAIN_FILE=cmake/mingw-w64.cmake -DCMAKE_BUILD_TYPE=Release` and `cmake --build build/native-windows`
- Compare the Rust `siicl` with the Python reference (`pyref-1`) on a command, such as a boot: `scripts/parity.sh boot /mnt/d/switch_2/<file>.nup --gpu null --seconds 60`. It prints the first line that differs. The reference runs from a worktree at `~/.cache/siicl-reference`, and both sides write under `~/.cache/siicl/parity`. See the script's header
- Continuous integration (`.github/workflows/ci.yml`) runs `cargo fmt --check`, clippy, `cargo test`, ruff and pytest on Linux, and the Rust tests on Windows, cross-built with MinGW
- Run natively on Windows from WSL: `scripts/windows.sh run boot 'D:\switch_2\<file>.nup' --gpu vulkan --window`, and the tests with `scripts/windows.sh test -q`. The script copies the checkout and the DLLs to `%USERPROFILE%\siicl` and runs uv for Windows there. Windows has no git, so the site tests skip there. For the Rust `siicl`, `scripts/windows.sh exe ARGS` cross-builds `siicl.exe` and runs it there, and `scripts/windows.sh cargo-test [-p CRATE]` cross-builds the Rust tests and runs them there

## Environment

- Targets: native Linux and native Windows (stage 5 of milestone 4 in `docs/roadmap.md` builds the Windows side). Keep platform code behind the seams that milestone's design decisions name: the Vulkan loader, the window and its input, the native libraries, file locks and paths. Don't add assumptions that hold only on Linux to new code. In WSL on the reference host, Vulkan has only lavapipe, which renders on the CPU: its images are right, but speed is measured natively on Windows.

- siicl is being rewritten in Rust as one native program, `siicl` (stages 6, 7 and 10 of milestone 4 in `docs/roadmap.md`): a cargo workspace at the root, with its crates in `crates/`. The Python code is frozen while the rewrite runs, at the tag `pyref-1` that the rewrite's first pull request makes: it is the reference each Rust part is checked against, byte for byte for logs and command output, and pixel for pixel for frames. Don't change the Python runtime on `main`; a fix to the reference goes on the `python-reference` branch and is tagged again. A Python module and its tests are removed only once Rust tests of the same names check what they checked. The one exception is the tests whose only reference is Unicorn (in `test_cpu.py` and `test_cpu_compare.py`): they go with Unicorn and aren't ported. The tests there that check dynarmic against the architecture's definition are ported. Python stays only for the progress site, the roadmap chart and the pre-commit hook.
- The crates may use the crates the rewrite needs. Record each new crate here, with what it is for, in the pull request that adds it. Today: `ash`, `winit`, `gilrs` (controllers), `zstd` (NUP files), `lz4_flex` (LZ4 blocks), `memmap2` (guest memory), `cmake` (siicl-cpu's build of dynarmic), `cc`, `clap` (the command line), `sha2` (NUP hashes), and `miniz_oxide` and `crc32fast` (PNG files). Rust tests build their synthetic data the way the Python tests do.
- Python 3.14. The runtime uses the standard library (`compression.zstd`, and `ctypes` for the system liblz4, pacman package `lz4`) and one package from PyPI: `unicorn`, the CPU emulator that runs game code. Add no other runtime packages without asking.
- The scanner runs `aarch64-linux-gnu-objdump` (pacman package `aarch64-linux-gnu-binutils`). Tests also use `aarch64-linux-gnu-as` from the same package.
- `nvdisasm` comes from the pacman package `cuda` and is in `/opt/cuda/bin`. The shader tests that need it skip when it is missing.
- The GPU runner (`siicl.vk`) calls the system `libvulkan` through `ctypes` (pacman package `vulkan-icd-loader`). The tests that need a Vulkan GPU skip without one, and the SPIR-V tests use `spirv-val` (pacman package `spirv-tools`). `vulkan-headers`, `spirv-headers` and `vulkan-validation-layers` help when changing the runner or the translator; `vk.Gpu(validation=True)` turns the validation layer on.
- The dynarmic backend (`siicl.dynarmic`, the default CPU of `siicl boot`) loads `build/native/libsiicl_dynarmic.so`, or the file `$SIICL_DYNARMIC` names, through `ctypes`. It is built from `native/` with CMake (pacman packages `cmake`, `boost` and `ninja`) and the git submodule `native/dynarmic` (siicl's fork of dynarmic 6.7.0, `github.com/0x00trace/dynarmic`, branch `siicl`, licensed 0BSD). A change to dynarmic is a commit on that branch, pushed to the fork before the commit here that moves the submodule to it. The tests that need it skip when it isn't built. The Rust crate `siicl-cpu` builds the same C interface as a static library (`-DSIICL_STATIC=ON`) from its `build.rs` and links it into the program, with MinGW-w64 for Windows. See `docs/cpu-backend.md`.
- Dumps live on the Windows drive D:, in `D:\switch_2` (`/mnt/d/switch_2` in WSL). Keep a boot's `--save` folder on the Windows side too, such as `%LOCALAPPDATA%\siicl\save`.
- Windows: uv for Windows is installed with winget, and fetches Python 3.14 and Unicorn into the run folder. Boot output goes to `%LOCALAPPDATA%\siicl`. Draws run on the RTX 5080 there, many times faster than on lavapipe in WSL.
