"""Graphics program headers and the translation of vertex and pixel programs, on synthetic programs."""

import struct

import pytest

from siicl import sass, spirv, translate
from siicl.nvshader import GraphicsHeader, ShaderError
from tests.sassasm import bra_self, exit_, program
from tests.test_translate import validate


def vertex_header(inputs=(), outputs=(), *, position=0xF, extra_in=0, output_system=None) -> bytes:
    """A vertex program header: generic attribute and varying masks by index, the position mask written."""
    h = bytearray(0x80)
    struct.pack_into("<I", h, 0, 1 | 4 << 5 | 1 << 10)
    for i, mask in enumerate(inputs):
        h[0x18 + i // 2] |= mask << (4 * (i % 2))
    for i, mask in enumerate(outputs):
        h[0x36 + i // 2] |= mask << (4 * (i % 2))
    struct.pack_into("<H", h, 0x2A, extra_in)
    h[0x35] = position << 4 if output_system is None else output_system
    return bytes(h)


def pixel_header(kinds: dict[int, int], targets: int, special: int) -> bytes:
    h = bytearray(0x80)
    struct.pack_into("<I", h, 0, 2 | 4 << 5 | 5 << 10)
    for g, byte in kinds.items():
        h[0x18 + g] = byte
    struct.pack_into("<II", h, 0x48, targets, special)
    return bytes(h)


def test_vertex_header():
    h = GraphicsHeader.parse(vertex_header([0xF, 0, 0, 0x3], [0, 0xF], extra_in=1 << 15, output_system=0xF8))
    assert h.stage == "vertex"
    assert h.inputs[:4] == (0xF, 0, 0, 0x3) and not any(h.inputs[4:])
    assert h.outputs[:2] == (0, 0xF) and not any(h.outputs[2:])
    assert h.output_position == 0xF and h.point_size and h.input_position == 0
    assert h.vertex_id and not h.instance_id
    assert h.targets == () and not h.depth


def test_pixel_header():
    h = GraphicsHeader.parse(pixel_header({0: 0b10101010, 2: 0b0101, 3: 0b11 << 6}, 0x3F, 0b10))
    assert h.stage == "fragment"
    assert h.interpolation[0] == ("perspective",) * 4
    assert h.interpolation[2] == ("constant", "constant", "", "")
    assert h.interpolation[3] == ("", "", "", "linear")
    assert h.inputs[:4] == (0xF, 0, 0x3, 0x8) and not any(h.inputs[4:])
    assert h.targets == (0xF, 0x3, 0, 0, 0, 0, 0, 0)
    assert h.depth and not h.sample_mask


def test_header_errors():
    with pytest.raises(ShaderError):
        GraphicsHeader.parse(vertex_header()[:0x40])
    with pytest.raises(ShaderError):
        GraphicsHeader.parse(bytes(0x80))


def ald(d: int, attr: int, size: str = "128"):
    sizes = {"": 0, "64": 1, "96": 2, "128": 3}
    text = f"ALD{'.' + size if size else ''} R{d}, a[{attr:#x}]"
    return (text, 0x321, {16: d, 24: 0xFF, 32: 0xFF, 40: attr, 74: sizes[size]})


def ast(attr: int, r: int, size: str = "128", vertex: int = 0xFF):
    sizes = {"": 0, "64": 1, "96": 2, "128": 3}
    text = f"AST{'.' + size if size else ''} a[{attr:#x}], R{r}" + (f", R{vertex}" if vertex != 0xFF else "")
    return (text, 0x322, {24: 0xFF, 32: r, 40: attr, 64: vertex, 74: sizes[size]})


def fmul_cbuf(d: int, a: int, offset: int):
    return (f"FMUL R{d}, R{a}, c[0x0][{offset:#x}]", 0xA20, {16: d, 24: a, 38: offset, 54: 0, 84: 4})


def fma_cbuf(d: int, a: int, offset: int, c: int):
    return (f"FFMA R{d}, R{a}, c[0x0][{offset:#x}], R{c}", 0xA23, {16: d, 24: a, 38: offset, 54: 0, 64: c})


# Position from attribute 0, varying 0 from attribute 1.
PASS_THROUGH = [ald(0, 0x80), ast(0x70, 0), ald(4, 0x90), ast(0x80, 4), exit_(), bra_self(5)]

# Position scaled by c[0][0..0xc] plus attribute 1 times c[0][0x10]; varying 0 x is the vertex id.
TRANSFORMED = [
    ald(0, 0x80),
    ald(8, 0x90, ""),
    *(fmul_cbuf(4 + k, k, 4 * k) for k in range(4)),
    fma_cbuf(4, 8, 0x10, 4),
    ast(0x70, 4),
    ald(9, 0x2FC, ""),
    ast(0x80, 9, ""),
    exit_(),
    bra_self(11),
]

HEADER = vertex_header([0xF, 0xF], [0xF], extra_in=1 << 15)


def instructions(lines) -> list[sass.Instruction]:
    code = program(*lines)
    return [sass.decode(*struct.unpack_from("<QQ", code, i), i) for i in range(0, len(code), 16)]


@pytest.mark.parametrize("lines", [PASS_THROUGH, TRANSFORMED], ids=["pass-through", "transformed"])
def test_vertex_program_is_valid_spirv(lines, tmp_path):
    tr = translate.translate_graphics(instructions(lines), GraphicsHeader.parse(HEADER), "vertex")
    assert tr.stage == "vertex"
    validate(tr, tmp_path)


def test_vertex_bindings():
    tr = translate.translate_graphics(instructions(TRANSFORMED), GraphicsHeader.parse(HEADER), "vertex")
    assert [(b.binding, b.kind, b.bank) for b in tr.bindings] == [(0, "status", 0), (1, "cbuf", 0)]


@pytest.mark.parametrize(
    "lines",
    [
        [ald(0, 0x70), exit_(), bra_self(2)],  # position is not an input of a vertex program
        [ast(0x80, 0, vertex=3), exit_(), bra_self(2)],
        [ast(0x2FC, 0, ""), exit_(), bra_self(2)],
    ],
    ids=["position input", "vertex register", "vertex id output"],
)
def test_unsupported_attributes(lines):
    with pytest.raises(translate.Unsupported):
        translate.translate_graphics(instructions(lines), GraphicsHeader.parse(HEADER), "vertex")


def ipa(d: int, attr: int, freq: str = "PASS", guard: int = 7, guard_text: str = ""):
    f = {"PASS": 0, "CONSTANT": 1}[freq]
    return (f"{guard_text}IPA.{freq} R{d}, a[{attr:#x}]", 0x326, {16: d, 32: 0xFF, 64: attr >> 2, 78: f, 81: 7}, guard)


def kill(guard: int = 7, guard_text: str = ""):
    return (f"{guard_text}KILL", 0x95B, {87: 7}, guard)


def spirv_ops(binary: bytes) -> list[tuple[int, tuple[int, ...]]]:
    """The instructions of a SPIR-V module as (opcode, operand words)."""
    words = struct.unpack(f"<{len(binary) // 4}I", binary)
    out, i = [], 5
    while i < len(words):
        count = words[i] >> 16
        out.append((words[i] & 0xFFFF, words[i + 1 : i + count]))
        i += count
    return out


def interface(binary: bytes) -> dict[tuple[str, int], set[str]]:
    """The decorations of each Input and Output variable with a Location, by (storage, location)."""
    ops = spirv_ops(binary)
    storage = {w[1]: {1: "Input", 3: "Output"}.get(w[2]) for op, w in ops if op == 59}
    names = {v: k for k, v in spirv.DECORATION.items()}
    decorations: dict[int, dict[str, tuple[int, ...]]] = {}
    for op, w in ops:
        if op == 71:
            decorations.setdefault(w[0], {})[names[w[1]]] = w[2:]
    return {
        (storage[var], d["Location"][0]): set(d) - {"Location"}
        for var, d in decorations.items()
        if "Location" in d and storage.get(var)
    }


def execution_modes(binary: bytes) -> set[str]:
    names = {v: k for k, v in spirv.EXECUTION_MODE.items()}
    return {names[w[1]] for op, w in spirv_ops(binary) if op == 16}


# A perspective varying to colour target 0.
VARYING = [*(ipa(k, 0x80 + 4 * k) for k in range(4)), exit_(), bra_self(5)]

# Input 0 perspective, input 1 flat and input 2 linear (x and y), and the position's w, to target 0.
KINDS = [ipa(0, 0x80), ipa(1, 0x94, "CONSTANT"), ipa(2, 0xA4), ipa(3, 0x7C), exit_(), bra_self(5)]
KINDS_HEADER = {0: 0xAA, 1: 0x55, 2: 0x0F}

# The position's x, y and w to target 0, and its z to depth, which follows a register after the colours.
FRAG_COORD = [ipa(0, 0x70), ipa(1, 0x74), ipa(3, 0x7C), ipa(5, 0x78), exit_(), bra_self(5)]

# Discard unless P0, and discard unconditionally on a branch that skips it.
DISCARD = [
    kill(0x8, "@!P0 "),
    ("@P0 BRA 0x30", 0x947, {32: 0x10, 87: 7}, 0),
    kill(),
    *(ipa(k, 0x80 + 4 * k) for k in range(4)),
    exit_(),
    bra_self(8),
]


@pytest.mark.parametrize(
    ("lines", "kinds", "special"),
    [(VARYING, {0: 0xAA}, 0), (KINDS, KINDS_HEADER, 0), (FRAG_COORD, {}, 0b10), (DISCARD, {0: 0xAA}, 0)],
    ids=["varying", "flat-and-linear", "frag-coord-and-depth", "discard"],
)
def test_pixel_program_is_valid_spirv(lines, kinds, special, tmp_path):
    header = GraphicsHeader.parse(pixel_header(kinds, 0xF, special))
    tr = translate.translate_graphics(instructions(lines), header, "fragment")
    assert tr.stage == "fragment"
    validate(tr, tmp_path)
    modes = execution_modes(tr.spirv)
    assert "OriginUpperLeft" in modes and ("DepthReplacing" in modes) == bool(special)


def test_pixel_interface():
    header = GraphicsHeader.parse(pixel_header(KINDS_HEADER, 0xF, 0))
    tr = translate.translate_graphics(instructions(KINDS), header, "fragment")
    assert interface(tr.spirv) == {
        ("Input", 0): set(),
        ("Input", 1): {"Flat"},
        ("Input", 2): {"NoPerspective"},
        ("Output", 0): set(),
    }


@pytest.mark.parametrize(
    ("lines", "kinds", "special", "match"),
    [
        ([ipa(0, 0x80, "CONSTANT"), exit_(), bra_self(2)], {0: 0xAA}, 0, "CONSTANT of a perspective"),
        ([ipa(0, 0x84), exit_(), bra_self(2)], {0: 0x03}, 0, "not in the header"),
        ([ipa(0, 0x80), exit_(), bra_self(2)], {0: 0x9A}, 0, "interpolation kinds"),
        ([ipa(0, 0x3FC), exit_(), bra_self(2)], {}, 0, "attribute 0x3fc"),
        ([ald(0, 0x80), exit_(), bra_self(2)], {}, 0, "ALD"),
        ([exit_(), bra_self(1)], {}, 0b01, "sample mask"),
    ],
    ids=["constant of perspective", "unmapped component", "mixed kinds", "front face", "ald", "sample mask"],
)
def test_unsupported_pixel_forms(lines, kinds, special, match):
    header = GraphicsHeader.parse(pixel_header(kinds, 0xF, special))
    with pytest.raises(translate.Unsupported, match=match):
        translate.translate_graphics(instructions(lines), header, "fragment")


def test_stage_must_match_header():
    pixel = GraphicsHeader.parse(pixel_header({0: 0xAA}, 0xF, 0))
    with pytest.raises(translate.Unsupported, match="header"):
        translate.translate_graphics(instructions([exit_(), bra_self(1)]), pixel, "vertex")
    vertex = GraphicsHeader.parse(HEADER)
    for lines in ([ipa(0, 0x80), exit_(), bra_self(2)], [kill(), exit_(), bra_self(2)]):
        with pytest.raises(translate.Unsupported, match="in a vertex program"):
            translate.translate_graphics(instructions(lines), vertex, "vertex")
