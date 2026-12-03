"""Reader for compiled GPU shader binaries (magic 0x19866891) found in VZIP archives.

Each binary holds one NVIDIA GPU program in the 128-bit instruction encoding
that NVIDIA has used since Volta. The layout was worked out from one sample and
is described in docs/shader-format.md.
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field

MAGIC = 0x19866891
MAGIC_BYTES = struct.pack("<I", MAGIC)
CONTROL_MAGIC = 0x98761234
HEADER_SIZE = 0x18
SPH_SIZE = 0x80  # NVIDIA shader program header, used by graphics stages
INSTRUCTION_SIZE = 16
SPH_VERSION = 4

STAGES = {1: "vertex", 2: "tessellation control", 3: "tessellation evaluation", 4: "geometry", 5: "fragment"}

OP_NOP, OP_EXIT, OP_BRA = 0x918, 0x94D, 0x947
OP_KILL, OP_ULDC = 0x95B, 0xAB9

# Opcode names in NVIDIA's 128-bit encoding (bits 0-11 of an instruction).
# Only opcodes this project has checked are named; others print as hex.
_FIXED_NAMES = {
    0x918: "NOP",
    0x94D: "EXIT",
    0x947: "BRA",
    0x945: "BSSY",
    0x941: "BSYNC",
    0x919: "S2R",
    0xB82: "LDC",
    0xAB9: "ULDC",
    0x308: "MUFU",
    0x326: "IPA",
    0x321: "ALD",
    0x322: "AST",
    0x95B: "KILL",
    0xB1D: "BAR",
    0x981: "LDG",
    0x986: "STG",
    0x984: "LDS",
    0x988: "STS",
}
# ALU opcodes keep their low 9 bits across operand forms (register, immediate,
# constant buffer, uniform register); bits 9-11 select the form.
_ALU_NAMES = {
    0x002: "MOV",
    0x00B: "FSETP",
    0x00C: "ISETP",
    0x010: "IADD3",
    0x012: "LOP3",
    0x019: "SHF",
    0x020: "FMUL",
    0x021: "FADD",
    0x023: "FFMA",
    0x024: "IMAD",
}


class ShaderError(ValueError):
    """The data is not a shader binary of this kind, or it is damaged."""


def opcode(word_lo: int) -> int:
    return word_lo & 0xFFF


def opcode_name(op: int) -> str:
    if op in _FIXED_NAMES:
        return _FIXED_NAMES[op]
    if 1 <= op >> 9 <= 6 and (op & 0x1FF) in _ALU_NAMES:
        return _ALU_NAMES[op & 0x1FF]
    return f"0x{op:03x}"


def is_branch_to_self(word_lo: int) -> bool:
    """BRA with a relative target of -16 bytes, the loop that ends every program."""
    return opcode(word_lo) == OP_BRA and word_lo >> 32 == 0xFFFFFFF0


@dataclass(frozen=True)
class ProgramHeader:
    """The fields of the first word of an NVIDIA shader program header (SPH)."""

    sph_type: int  # 1 vertex/tessellation/geometry, 2 pixel
    version: int
    shader_type: int
    mrt_enable: bool
    kills_pixels: bool

    @classmethod
    def from_word(cls, w: int) -> ProgramHeader:
        return cls(w & 0x1F, (w >> 5) & 0x1F, (w >> 10) & 0xF, bool(w >> 14 & 1), bool(w >> 15 & 1))

    @property
    def plausible(self) -> bool:
        return self.sph_type in (1, 2) and self.version == SPH_VERSION and self.shader_type in STAGES


PIXEL_INTERPOLATION = ("", "constant", "perspective", "linear")  # 2-bit input kinds of a pixel program


def _nibbles(data: bytes, count: int) -> tuple[int, ...]:
    """count 4-bit masks, two per byte, low nibble first."""
    return tuple(data[i // 2] >> (4 * (i % 2)) & 0xF for i in range(count))


@dataclass(frozen=True)
class GraphicsHeader:
    """The whole program header (SPH) of a graphics stage: 0x80 bytes before the instructions.

    The layout is public (NVIDIA's shader program header description; Mesa's nak and yuzu
    read it the same way). Five common words come first:

    - word 0: bits 0-4 header type (1 vertex, tessellation and geometry; 2 pixel), 5-9
      version, 10-13 stage, 14 multiple render targets, 15 the program kills pixels, 16
      global stores, 26 loads or stores, 27 64-bit floats, 28-31 stream output mask.
    - words 1-3: bits 0-23 local memory sizes (low, high, call/return stack); word 1 bits
      24-31 per-patch attribute count, word 2 bits 24-31 threads per input primitive, word 3
      bits 24-27 output topology.
    - word 4: bits 0-11 maximum output vertices, 12-19 and 24-31 the first and last stored
      attribute (store requests).

    Then the input map at 0x14 and, for vertex-type programs, the output map at 0x32. An
    attribute map has the same parts in both:

    - 3 bytes of system values A (tessellation factors; not decoded here) and 1 byte of
      system values B: bit 0 primitive id, 1 layer, 2 viewport index, 3 point size, 4-7 the
      position's x, y, z and w.
    - the 32 generic attributes, 4 components each. A vertex-type map gives one bit per
      component: 16 bytes, two attributes per byte, low nibble first, bit 0 = x. A pixel input
      map gives each component a 2-bit interpolation kind: 32 bytes, bits 0-1 x to 6-7 w,
      kinds 0 unused, 1 constant (flat), 2 perspective, 3 screen linear.
    - 2 bytes of fixed-function colours, then 2 bytes of system values C: bits 0-7 clip
      distances, 8-9 point sprite s and t, 10 fog coordinate, 12-13 tessellation u and v, 14
      instance id, 15 vertex id.
    - fixed-function texture coordinates and padding: 6 bytes in a vertex-type map, 12 in a
      pixel input map.

    A pixel program's output map at 0x48 is a word with 4 component bits per colour target
    (target 0 in bits 0-3), then a word with bit 0 sample mask and bit 1 depth.
    """

    program: ProgramHeader
    local_memory: int  # bytes of local memory per thread (low + high sizes)
    input_system: int  # system values B of the input map
    inputs: tuple[int, ...]  # 32 component masks of the generic attributes read
    interpolation: tuple[tuple[str, str, str, str], ...]  # pixel: per generic and component, PIXEL_INTERPOLATION
    input_extra: int  # system values C of the input map
    output_system: int  # vertex types: system values B of the output map
    outputs: tuple[int, ...]  # vertex types: 32 component masks of the generic attributes written
    output_extra: int  # vertex types: system values C of the output map
    targets: tuple[int, ...]  # pixel: 8 component masks of the colour targets written
    sample_mask: bool  # pixel: writes the sample mask
    depth: bool  # pixel: writes depth

    @classmethod
    def parse(cls, data: bytes) -> GraphicsHeader:
        if len(data) < SPH_SIZE:
            raise ShaderError(f"a program header is {SPH_SIZE:#x} bytes, not {len(data):#x}")
        words = struct.unpack_from("<5I", data, 0)
        program = ProgramHeader.from_word(words[0])
        if not program.plausible:
            raise ShaderError(f"not a graphics program header (first word {words[0]:#010x})")
        local = (words[1] & 0xFFFFFF) + (words[2] & 0xFFFFFF)
        if program.sph_type == 2:
            interp = tuple(
                tuple(PIXEL_INTERPOLATION[data[0x18 + g] >> (2 * c) & 3] for c in range(4)) for g in range(32)
            )
            inputs = tuple(sum(1 << c for c in range(4) if kinds[c]) for kinds in interp)
            colour_bits, special = struct.unpack_from("<II", data, 0x48)
            return cls(
                program, local, data[0x17], inputs, interp, int.from_bytes(data[0x3A:0x3C], "little"),
                0, (0,) * 32, 0, tuple(colour_bits >> (4 * t) & 0xF for t in range(8)),
                bool(special & 1), bool(special & 2),
            )  # fmt: skip
        return cls(
            program, local, data[0x17], _nibbles(data[0x18:0x28], 32), (), int.from_bytes(data[0x2A:0x2C], "little"),
            data[0x35], _nibbles(data[0x36:0x46], 32), int.from_bytes(data[0x48:0x4A], "little"), (), False, False,
        )  # fmt: skip

    @property
    def stage(self) -> str:
        return STAGES.get(self.program.shader_type, "unknown")

    @property
    def input_position(self) -> int:
        """Component mask of the position read (a pixel program's fragment coordinates)."""
        return self.input_system >> 4

    @property
    def output_position(self) -> int:
        return self.output_system >> 4

    @property
    def vertex_id(self) -> bool:
        return bool(self.input_extra >> 15 & 1)

    @property
    def instance_id(self) -> bool:
        return bool(self.input_extra >> 14 & 1)

    @property
    def clip_distances(self) -> int:
        """Bit i: the program writes clip distance i (vertex types)."""
        return self.output_extra & 0xFF

    @property
    def point_size(self) -> bool:
        """The program writes the point size."""
        return bool(self.output_system >> 3 & 1)


@dataclass
class ShaderBinary:
    code_size: int
    control_size: int
    hash: int
    header: ProgramHeader | None
    code: bytes  # instruction words, after the program header if there is one
    control: bytes

    @property
    def stage(self) -> str:
        return STAGES.get(self.header.shader_type, "unknown") if self.header else "compute"

    @property
    def control_magic_ok(self) -> bool:
        return self.control[:4] == struct.pack("<I", CONTROL_MAGIC)

    def instructions(self) -> list[tuple[int, int]]:
        """(low, high) 64-bit halves of each instruction, up to the BRA that ends the program.

        Raises ShaderError if the program has no EXIT followed by a BRA to itself.
        """
        out = []
        seen_exit = False
        for off in range(0, len(self.code) - INSTRUCTION_SIZE + 1, INSTRUCTION_SIZE):
            lo, hi = struct.unpack_from("<QQ", self.code, off)
            out.append((lo, hi))
            if opcode(lo) == OP_EXIT:
                seen_exit = True
            elif seen_exit and is_branch_to_self(lo):
                return out
        raise ShaderError("program has no EXIT followed by a BRA to itself")

    def program_bytes(self) -> bytes:
        """The program's instructions, without the program header and the padding after it."""
        return b"".join(struct.pack("<QQ", lo, hi) for lo, hi in self.instructions())

    def compute_info(self) -> ComputeInfo:
        """The launch parameters that a compute program's control section holds."""
        if self.header is not None:
            raise ShaderError(f"a {self.stage} program has no compute parameters")
        if len(self.control) < CONTROL_COMPUTE_END:
            raise ShaderError(f"control section is {len(self.control)} bytes, too short for compute parameters")
        const_offset, const_size = struct.unpack_from("<II", self.control, 0x38)
        registers = struct.unpack_from("<I", self.control, 0x4C)[0]
        local = struct.unpack_from("<III", self.control, 0x58)
        shared = struct.unpack_from("<I", self.control, 0x64)[0]
        if const_offset + const_size > len(self.code):
            raise ShaderError(f"constant data {const_offset:#x}+{const_size:#x} is outside the code")
        if not all(local):
            raise ShaderError(f"workgroup size {local} has a zero dimension")
        constants = self.code[const_offset : const_offset + const_size]
        return ComputeInfo(local, shared, registers, constants)


CONTROL_COMPUTE_END = 0x68


@dataclass(frozen=True)
class ComputeInfo:
    """Launch parameters of a compute program (docs/shader-format.md)."""

    local_size: tuple[int, int, int]  # threads per workgroup in x, y and z
    shared_size: int  # bytes of shared memory per workgroup
    registers: int  # general registers per thread
    constants: bytes  # constant data that the program reads as constant buffer 1


def parse(data: bytes) -> ShaderBinary:
    if len(data) < HEADER_SIZE or data[:4] != MAGIC_BYTES:
        raise ShaderError("not a shader binary (magic is not 0x19866891)")
    _, code_size, control_size, _, digest = struct.unpack_from("<IIIIQ", data, 0)
    if HEADER_SIZE + code_size + control_size != len(data):
        raise ShaderError(f"sizes in the header ({code_size:#x} + {control_size:#x}) do not match the file")
    code = data[HEADER_SIZE : HEADER_SIZE + code_size]
    header = ProgramHeader.from_word(struct.unpack_from("<I", code, 0)[0]) if len(code) >= 4 else None
    if header is not None and header.plausible and len(code) >= SPH_SIZE:
        code = code[SPH_SIZE:]
    else:
        header = None
    return ShaderBinary(code_size, control_size, digest, header, code, data[HEADER_SIZE + code_size :])


# -- disassembly with NVIDIA's nvdisasm (CUDA toolkit) -------------------------

NVDISASM_CANDIDATES = ("nvdisasm", "/opt/cuda/bin/nvdisasm")


def find_nvdisasm() -> str | None:
    override = os.environ.get("SIICL_NVDISASM")
    if override:
        return override
    for name in NVDISASM_CANDIDATES:
        path = shutil.which(name)
        if path:
            return path
    return None


@dataclass
class Disassembly:
    text: str
    errors: list[str] = field(default_factory=list)


def disassemble(code: bytes, arch: str = "SM86", *, nvdisasm: str | None = None) -> Disassembly:
    """Disassemble raw instruction bytes with nvdisasm --binary <arch>."""
    tool = nvdisasm or find_nvdisasm()
    if tool is None:
        raise ShaderError("nvdisasm not found: install the cuda package or set SIICL_NVDISASM")
    with tempfile.NamedTemporaryFile(prefix="siicl-", suffix=".bin") as f:
        f.write(code)
        f.flush()
        proc = subprocess.run([tool, "--binary", arch, f.name], capture_output=True, text=True)
    errors = [line.strip() for line in (proc.stdout + proc.stderr).splitlines() if "error" in line.lower()]
    if proc.returncode and not errors:
        errors.append(f"nvdisasm exited with status {proc.returncode}")
    return Disassembly(proc.stdout, errors)


_LINE = re.compile(r"^\s+/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;\s*$")


def disassembly_lines(text: str) -> dict[int, str]:
    """Instruction text from nvdisasm output, by instruction index (address / 16)."""
    out = {}
    for line in text.splitlines():
        m = _LINE.match(line)
        if m:
            out[int(m.group(1), 16) // INSTRUCTION_SIZE] = m.group(2)
    return out
