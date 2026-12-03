"""Graphics program headers and the translation of vertex programs, on synthetic programs."""

import struct

import pytest

from siicl import sass, translate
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


def test_pixel_programs_are_not_translated_yet():
    header = GraphicsHeader.parse(pixel_header({0: 0xAA}, 0xF, 0))
    with pytest.raises(translate.Unsupported, match="pixel"):
        translate.translate_graphics(instructions([exit_(), bra_self(1)]), header, "fragment")
    with pytest.raises(translate.Unsupported, match="header"):
        translate.translate_graphics(instructions([exit_(), bra_self(1)]), header, "vertex")
