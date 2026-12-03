"""Write the shader programs of a dump's game data archive with what the Python translator gives for
each, so that another implementation of the translator can translate the same programs and compare:
the Rust port's example `shader_check` (crates/siicl-shader/examples/shader_check.rs) does.

    uv run python scripts/shader_check.py <file.nup> [--out DIR] [--limit N] [--jobs N]

The output is taken from a game dump, so it goes to shader-check in siicl's cache folder by default
(paths.cache_dir(): %LOCALAPPDATA%\\siicl on Windows, $XDG_CACHE_HOME/siicl or ~/.cache/siicl elsewhere)
and never inside the repository (see CLAUDE.md):

    programs/<sha1>.bin   the bytes a case passes to the translator
    expected/<n>.spv      the SPIR-V of case n, when it has one
    manifest.tsv          one line per case: n, call, program, options and the result

The calls are the runtime's (siicl.gpuvk):

    graphics KIND CLIP    translate_program(program, KIND, CLIP, constants), the program a header and its code
    graphics KIND CLIP unsigned=N,...
                          the same with the texture bindings N, ... sampled as unsigned integers
    compute               translate_compute(code, a launch of the program's own shape)
    compute-info          translate.translate(code, the program's ComputeInfo with its constants)
    scaled                scaled_copy_shape(code)

The options of a compute case are the program's launch shape, `X,Y,Z SHARED REGISTERS`: its workgroup
size, its bytes of shared memory and its registers; a compute-info case adds its constants in hex, or
`-` for none. The options of a graphics case are the constant data it passes in hex, or `-` for none:
as the runtime does, a program with BRX gets its constant data, where the compiler puts the jump tables
(see graphics_constants), and the others none. A program that samples textures has a second case with
every texture binding that is not a compare sampled as unsigned integers, as the runtime samples the
stencil of a depth-stencil surface. The scaled call has none: `-`.

The result is the metadata as text: `error=...` with the error's text, or the bindings and what else the
call returns (see `describe`).
"""

from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from siicl import gpuvk, nvshader, paths, sass, translate, vzip

KINDS = {"vertex": "vertex", "fragment": "pixel"}
CLIP_SUBSET = 0x05  # a second clip_enable for vertex programs that write clip distances


def escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n").replace("\r", "\\r")


def binding_text(b: translate.Binding) -> str:
    fields = (b.binding, b.kind, b.bank, f"{b.handle[0]},{b.handle[1]}", b.dim, b.channels, b.offset, b.offset2)
    return ":".join(str(f) for f in fields) + f":{int(b.arrayed)}:{int(b.shadow)}"


def describe(result: object) -> str:
    """The metadata of a call's result as one line of text."""
    if isinstance(result, str):
        return f"error={escape(result)}"
    if isinstance(result, gpuvk.Shader):
        if result.error:
            return f"error={escape(result.error)}"
        return (
            f"bindings={';'.join(binding_text(b) for b in result.bindings)}"
            f" inputs={','.join(map(str, result.inputs))} targets={','.join(map(str, result.targets))}"
            f" textures={int(result.textures)} clips={int(result.clips)}"
        )
    if isinstance(result, translate.Translation):
        x, y, z = result.local_size
        return f"bindings={';'.join(binding_text(b) for b in result.bindings)} local_size={x},{y},{z}"
    if isinstance(result, gpuvk.ScaledCopy):
        bank, offset, offset2 = result.texture
        return f"texture={bank},{offset},{offset2} surface={result.surface[0]},{result.surface[1]}"
    if result is None:
        return "none"
    raise TypeError(f"no description for {type(result).__name__}")


def decode(code: bytes) -> list[sass.Instruction]:
    size = nvshader.INSTRUCTION_SIZE
    return [sass.decode(*struct.unpack_from("<QQ", code, i), i) for i in range(0, len(code), size)]


def graphics_constants(binary: bytes, sh: nvshader.ShaderBinary) -> bytes:
    """A vertex or pixel program's constant data (docs/shader-format.md), or b"" when it is not inside the
    code: its size is the word at 0x3C of the control section, and its offset the word at 0x40, counted
    from the start of the code section, program header included."""
    if len(sh.control) < 0x44:
        return b""
    size, offset = struct.unpack_from("<II", sh.control, 0x3C)
    section = binary[nvshader.HEADER_SIZE : nvshader.HEADER_SIZE + nvshader.SPH_SIZE] + sh.code
    return section[offset : offset + size] if offset + size <= len(section) else b""


def cases(binary: bytes) -> tuple[str, list[tuple[str, bytes, str, bytes | None, str]]]:
    """The cases of one shader binary: (call, program, options, SPIR-V, result) for each, after the
    program's stage, or a reason it has none in place of the stage."""
    try:
        sh = nvshader.parse(binary)
        code = sh.program_bytes()
    except nvshader.ShaderError as err:
        return f"skipped: {err}", []
    out: list[tuple[str, bytes, str, bytes | None, str]] = []
    if sh.header is None:
        try:
            info = sh.compute_info()
        except nvshader.ShaderError as err:
            return f"skipped: {err}", []
        launch = SimpleNamespace(block=info.local_size, shared_size=info.shared_size, registers=info.registers)
        shape = f"{','.join(map(str, info.local_size))} {info.shared_size} {info.registers}"
        tr = gpuvk.translate_compute(code, launch)
        out.append(("compute", code, shape, tr.spirv if isinstance(tr, translate.Translation) else None, describe(tr)))
        options = f"{shape} {info.constants.hex() or '-'}"
        try:
            full = translate.translate(decode(code), info)
            out.append(("compute-info", code, options, full.spirv, describe(full)))
        except Exception as err:  # noqa: BLE001 - the error's text is the result
            out.append(("compute-info", code, options, None, describe(f"{type(err).__name__}: {err}")))
        out.append(("scaled", code, "-", None, describe(gpuvk.scaled_copy_shape(code))))
        return "compute", out
    data = binary[nvshader.HEADER_SIZE : nvshader.HEADER_SIZE + nvshader.SPH_SIZE] + code
    kind = KINDS.get(sh.stage, "vertex")
    clips = [0xFF]
    if kind == "vertex":
        try:
            if nvshader.GraphicsHeader.parse(data[: nvshader.SPH_SIZE]).clip_distances:
                clips.append(CLIP_SUBSET)
        except Exception:  # noqa: BLE001, S110 - translate_program reports the header
            pass
    # The runtime passes a program with BRX its constant buffer 1, which holds its jump tables.
    constants = graphics_constants(binary, sh) if gpuvk._has_brx(data) else b""
    for clip in clips:
        call = f"graphics {kind} {clip:#04x}"
        shader = gpuvk.translate_program(data, kind, clip, constants)
        out.append((call, data, constants.hex() or "-", shader.spirv or None, describe(shader)))
        unsigned = sorted(b.binding for b in shader.bindings if b.kind == "texture" and not b.shadow)
        if unsigned:
            shader = gpuvk.translate_program(data, kind, clip, constants, frozenset(unsigned))
            call += f" unsigned={','.join(map(str, unsigned))}"
            out.append((call, data, constants.hex() or "-", shader.spirv or None, describe(shader)))
    return sh.stage, out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("nup", type=Path)
    parser.add_argument("--out", type=Path, default=paths.cache_dir() / "shader-check")
    parser.add_argument("--limit", type=int, default=0, help="only the first N shader binaries")
    parser.add_argument("--jobs", type=int, default=None, help="processes (default: one per CPU)")
    args = parser.parse_args(argv)
    out = paths.ensure_outside_repo(args.out)
    for folder in (out / "programs", out / "expected"):
        # Through a link the output could go anywhere, the repository included.
        if paths.is_link(folder):
            print(f"shader_check: {folder} is a link; it writes only to a folder of its own", file=sys.stderr)
            return 2
        paths.ensure_outside_repo(folder)
        folder.mkdir(parents=True, exist_ok=True)
    reader = vzip.VzipReader.open(args.nup)
    binaries = []
    for entry in reader.unique_data():
        if args.limit and len(binaries) == args.limit:
            break
        if reader.head(entry, 4) == nvshader.MAGIC_BYTES:
            binaries.append(reader.read(entry))
    # The manifest goes last: until it does, no old one pairs its cases with the new modules.
    (out / "manifest.tsv").unlink(missing_ok=True)
    stages: Counter[str] = Counter()
    calls: Counter[str] = Counter()
    lines = []
    written: set[str] = set()
    with ProcessPoolExecutor(args.jobs) as pool:
        for stage, found in pool.map(cases, binaries, chunksize=4):
            stages[stage] += 1
            for call, program, options, spv, result in found:
                n = len(lines)
                name = hashlib.sha1(program).hexdigest() + ".bin"
                # Written again each run: a file left by an earlier one may not hold these bytes.
                if name not in written:
                    paths.write_file(out / "programs" / name, program)
                    written.add(name)
                if spv is not None:
                    paths.write_file(out / "expected" / f"{n}.spv", spv)
                else:
                    # A module left by an earlier run would be read as this case's.
                    (out / "expected" / f"{n}.spv").unlink(missing_ok=True)
                lines.append(f"{n}\t{call}\t{name}\t{options}\t{result}\n")
                calls[f"{call.split()[0]} {'ok' if not result.startswith('error=') else 'error'}"] += 1
    paths.write_file(out / "manifest.tsv", "".join(lines).encode("utf-8"))
    print(f"{len(binaries)} shader binaries, {len(lines)} cases in {out}")
    for key, count in sorted(stages.items()) + sorted(calls.items()):
        print(f"  {count:6}  {key}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
