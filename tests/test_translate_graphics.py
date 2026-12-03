"""Graphics program headers and the translation of vertex and pixel programs, on synthetic programs."""

import struct

import pytest

from siicl import sass, spirv, translate
from siicl.nvshader import GraphicsHeader, ShaderError
from tests.sassasm import bra_self, exit_, mov_imm, program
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


# -- textures ----------------------------------------------------------------------------------------

_DIMS = {"1D": 0, "2D": 1, "3D": 2, "CUBE": 3, "ARRAY_1D": 4, "ARRAY_2D": 5, "ARRAY_CUBE": 7}
_LODS = {"": 0, "LZ": 1, "LB": 2, "LL": 3}
_BINDLESS = {"TEX": 0x361, "TLD": 0x366, "TXD": 0x36D, "TXQ": 0x370}  # the opcode of each with a handle in a register


def tex(name, d, a, b, d2, offset, dim="2D", mask=0xF, mods=(), handle="cbuf", field=0):
    """A texture instruction with a bound handle in bank 2 at a byte offset (in the words of the test).

    With handle="ureg", offset is the number of the uniform register that holds the handle."""
    opcode = {"TEX": 0xB60, "TLD": 0xB66, "TXD": 0xB6C, "TXQ": 0xB6F}[name]
    opcode = {"cbuf": opcode, "bindless": _BINDLESS[name], "ureg": opcode | 0xF00}[handle]
    lod = next((m for m in mods if m in _LODS), "")
    f = {16: d, 24: a, 32: b, 64: d2, 72: mask, 84: 1, 87: _LODS[lod], 78: "DC" in mods, 76: "AOFFI" in mods}
    if handle == "cbuf":
        f |= {54: 2, 40: offset // 4}
    elif handle == "ureg":
        f |= {54: field, 40: offset}
    if name == "TXQ":
        f |= {62: 0}
    else:
        f |= {61: _DIMS[dim]}
    r = lambda n: "RZ" if n == 255 else f"R{n}"  # noqa: E731
    bindless = "B" if handle == "bindless" and name in ("TEX", "TLD") else ""  # TXD and TXQ have no B
    shown = [m for m in (bindless, lod, *mods) if m and m not in _LODS or m == lod and m]
    text = ".".join([name, *dict.fromkeys(shown)])
    ops = [r(d2), r(d), r(a)] + ([] if name == "TXQ" else [r(b)])
    if name == "TXQ":
        ops.append("TEX_HEADER_DIMENSION")
    ops += {"cbuf": ["0x2", f"{offset // 4:#x}"], "ureg": [f"UR{offset}", f"{field:#x}"], "bindless": []}[handle]
    if name != "TXQ":
        ops.append(dim)
    if mask != 0xF:
        ops.append(f"{mask:#x}")
    return (f"{text} {', '.join(ops)}", opcode, f)


def texture_program(*lines):
    coords = [mov_imm(k, 0x3F000000 + k) for k in range(4, 10)]
    return instructions([*coords, *lines, exit_(), bra_self(len(coords) + len(lines) + 1)])


def texture_bindings(tr):
    return [(b.bank, b.offset, b.dim, b.shadow) for b in tr.bindings if b.kind == "texture"]


def names(binary: bytes) -> set[str]:
    out = set()
    for opcode, words in spirv_ops(binary):
        if opcode == 5:  # OpName
            out.add(struct.pack(f"<{len(words) - 1}I", *words[1:]).split(b"\0")[0].decode())
    return out


PIXEL_TEXTURE_FORMS = {
    "implicit-2d": [tex("TEX", 0, 4, 5, 255, 0x20)],
    "lod-zero": [tex("TEX", 0, 4, 6, 2, 0x20, mask=0x7, mods=("LZ",))],
    "bias": [tex("TEX", 0, 4, 6, 2, 0x28, mask=0x3, mods=("LB",))],
    "lod-zero-3d": [tex("TEX", 0, 4, 6, 2, 0x28, "3D", mods=("LZ",))],
    "explicit-lod": [tex("TEX", 0, 4, 6, 2, 0x20, mods=("LL",))],
    "shadow": [tex("TEX", 0, 4, 6, 255, 0x24, mask=0x1, mods=("DC",))],
    "shadow-lod-zero-1d": [tex("TEX", 0, 4, 6, 2, 0x24, "1D", mods=("LZ", "DC"))],
    "cube": [tex("TEX", 0, 4, 6, 2, 0x28, "CUBE", mods=("LZ",))],
    "fetch": [tex("TLD", 0, 4, 5, 255, 0x30, mask=0x5, mods=("LZ",))],
    "fetch-lod": [tex("TLD", 0, 4, 6, 2, 0x30, mods=("LL",))],
    "gradient": [tex("TXD", 0, 4, 6, 2, 0x30)],
    "query": [tex("TXQ", 0, 4, 255, 2, 0x34)],
    # Arrays: the layer comes first (a), then the coordinates and the LOD (a+1, b, b+1). TXD has it after them in a.
    "array-implicit": [tex("TEX", 0, 4, 6, 255, 0x20, "ARRAY_2D")],
    "array-explicit-lod": [tex("TEX", 0, 4, 6, 2, 0x20, "ARRAY_2D", mods=("LL",))],
    "array-lod-zero-1d": [tex("TEX", 0, 4, 6, 255, 0x20, "ARRAY_1D", mask=0x1, mods=("LZ",))],
    "array-fetch": [tex("TLD", 0, 4, 6, 255, 0x30, "ARRAY_2D", mods=("LZ",))],
    "array-fetch-lod": [tex("TLD", 0, 4, 6, 2, 0x30, "ARRAY_2D", mods=("LL",))],
    "array-gradient": [tex("TXD", 0, 4, 6, 2, 0x30, "ARRAY_2D")],
}
PIXEL_TEXTURE_BINDINGS = {
    "implicit-2d": [(2, 0x20, "2D", False)],
    "lod-zero": [(2, 0x20, "2D", False)],
    "bias": [(2, 0x28, "2D", False)],
    "lod-zero-3d": [(2, 0x28, "3D", False)],
    "explicit-lod": [(2, 0x20, "2D", False)],
    "shadow": [(2, 0x24, "2D", True)],
    "shadow-lod-zero-1d": [(2, 0x24, "1D", True)],
    "cube": [(2, 0x28, "CUBE", False)],
    "fetch": [(2, 0x30, "2D", False)],
    "fetch-lod": [(2, 0x30, "2D", False)],
    "gradient": [(2, 0x30, "2D", False)],
    "query": [(2, 0x34, "2D", False)],
    "array-implicit": [(2, 0x20, "ARRAY_2D", False)],
    "array-explicit-lod": [(2, 0x20, "ARRAY_2D", False)],
    "array-lod-zero-1d": [(2, 0x20, "ARRAY_1D", False)],
    "array-fetch": [(2, 0x30, "ARRAY_2D", False)],
    "array-fetch-lod": [(2, 0x30, "ARRAY_2D", False)],
    "array-gradient": [(2, 0x30, "ARRAY_2D", False)],
}


@pytest.mark.parametrize("form", PIXEL_TEXTURE_FORMS)
def test_texture_program_is_valid_spirv(form, tmp_path):
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0))
    tr = translate.translate_graphics(texture_program(*PIXEL_TEXTURE_FORMS[form]), header, "fragment")
    validate(tr, tmp_path)
    assert texture_bindings(tr) == PIXEL_TEXTURE_BINDINGS[form]


@pytest.mark.parametrize(("form", "dim"), [("array-implicit", 1), ("array-fetch", 1), ("array-lod-zero-1d", 0)])
def test_array_texture_is_an_arrayed_image(form, dim):
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0))
    tr = translate.translate_graphics(texture_program(*PIXEL_TEXTURE_FORMS[form]), header, "fragment")
    images = [words for opcode, words in spirv_ops(tr.spirv) if opcode == 25]  # OpTypeImage
    assert [(w[2], w[4]) for w in images] == [(dim, 1)]  # the dimension (1D or 2D), arrayed
    assert [b.arrayed for b in tr.bindings if b.kind == "texture"] == [True]


@pytest.mark.parametrize("form", ["implicit-2d", "explicit-lod", "fetch", "gradient", "array-fetch", "query"])
def test_unsigned_texture_is_an_image_of_unsigned_integers(form, tmp_path):
    # A binding named unsigned is an image of u32, whose texels the registers take as they are.
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0))
    program = texture_program(*PIXEL_TEXTURE_FORMS[form])
    plain = translate.translate_graphics(program, header, "fragment")
    numbers = frozenset(b.binding for b in plain.bindings if b.kind == "texture")
    tr = translate.translate_graphics(program, header, "fragment", unsigned_textures=numbers)
    validate(tr, tmp_path)
    ops = spirv_ops(tr.spirv)
    u32 = next(w[0] for opcode, w in ops if opcode == 21 and w[1:] == (32, 0))  # OpTypeInt 32, unsigned
    assert [w[1] == u32 for opcode, w in ops if opcode == 25] == [True]  # OpTypeImage's sampled type
    assert texture_bindings(tr) == PIXEL_TEXTURE_BINDINGS[form]


def test_texture_binding_numbers():
    # The handle at 0x20 is sampled as 2D and 3D, and the one at 0x24 is queried, so TXQ takes its 3D.
    lines = [
        tex("TXQ", 0, 255, 255, 2, 0x24),
        tex("TEX", 0, 4, 5, 255, 0x24, "3D", mask=0x1, mods=("LZ",)),
        tex("TEX", 0, 4, 5, 255, 0x20, mask=0x1),
        tex("TEX", 0, 4, 6, 2, 0x20, "3D"),
    ]
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0))
    tr = translate.translate_graphics(texture_program(*lines), header, "fragment")
    assert [(b.binding, b.kind) for b in tr.bindings] == [(0, "status"), (1, "texture"), (2, "texture"), (3, "texture")]
    assert texture_bindings(tr) == [(2, 0x20, "2D", False), (2, 0x20, "3D", False), (2, 0x24, "3D", False)]


@pytest.mark.parametrize(
    ("d", "d2", "mask", "written"),
    [(10, 255, 0x5, {10, 11}), (10, 12, 0xD, {10, 11, 12}), (10, 12, 0xF, {10, 11, 12, 13}), (255, 12, 0x7, {12})],
    ids=["two", "three", "four", "discard-first-two"],
)
def test_texture_write_mask(d, d2, mask, written):
    header = GraphicsHeader.parse(pixel_header({}, 0, 0))
    tr = translate.translate_graphics(texture_program(tex("TEX", d, 4, 5, d2, 0x20, mask=mask)), header, "fragment")
    regs = {int(n[1:]) for n in names(tr.spirv) if n[0] == "R" and n[1:].isdigit()}
    assert regs - set(range(4, 10)) == written


@pytest.mark.parametrize(
    ("line", "stage", "match"),
    [
        (tex("TEX", 0, 4, 6, 255, 0x20, mask=0x1, mods=("LZ", "AOFFI", "DC")), "fragment", "AOFFI"),
        (tex("TEX", 0, 4, 5, 255, 0, mods=("LZ",), handle="bindless"), "fragment", "traced to"),
        (tex("TEX", 0, 4, 5, 255, 0, mods=("LB",), handle="bindless"), "fragment", "bindless TEX.B.LB"),
        (tex("TXD", 0, 4, 6, 255, 0, handle="bindless"), "fragment", "bindless TXD"),
        (tex("TEX", 0, 4, 5, 255, 4, mods=("LZ",), handle="ureg", field=2), "fragment", "uniform register"),
        (tex("TEX", 0, 4, 5, 255, 4, mods=("LZ",), handle="ureg"), "fragment", "writes ureg 4"),
        (tex("TEX", 0, 4, 5, 255, 0x20, "ARRAY_CUBE", mask=0x1, mods=("LZ",)), "fragment", "ARRAY_CUBE"),
        (tex("TEX", 0, 4, 6, 2, 0x20, mods=("LB", "DC")), "fragment", "4 source values"),
        (tex("TEX", 0, 4, 5, 255, 0x20, mask=0x1), "vertex", "implicit LOD"),
    ],
    ids=[
        "offset-with-compare",
        "bindless-immediate",
        "bindless-bias",
        "bindless-gradient",
        "uniform-register-field",
        "uniform-register-unwritten",
        "cube-array",
        "four-sources",
        "implicit-in-vertex",
    ],
)
def test_unsupported_texture_forms(line, stage, match):
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0) if stage == "fragment" else HEADER)
    with pytest.raises(translate.Unsupported, match=match):
        translate.translate_graphics(texture_program(line), header, stage)


def test_vertex_texture_with_lod_zero(tmp_path):
    lines = [tex("TEX", 0, 4, 5, 255, 0x20, mask=0x3, mods=("LZ",)), tex("TXQ", 2, 255, 255, 255, 0x20, mask=0x3)]
    tr = translate.translate_graphics(texture_program(*lines), GraphicsHeader.parse(HEADER), "vertex")
    validate(tr, tmp_path)
    assert texture_bindings(tr) == [(2, 0x20, "2D", False)]


def raw(opcode: int, fields: dict, guard: int = 7):
    """A line whose text is whatever the decoder prints for the fields."""
    from tests.sassasm import word

    return (sass.decode(*word(opcode, fields, guard), 0).text(), opcode, fields, guard)


def shfl_bfly(d: int, a: int, lane: int, clamp: int = 0x1C03):
    return raw(0xF89, {16: d, 24: a, 40: clamp, 53: lane, 58: 3, 81: 7})


def fswzadd(d: int, a: int, b: int, mode: int):
    return raw(0x822, {16: d, 24: a, 32: mode, 64: b})


QUAD = [
    ipa(0, 0x3FC, "CONSTANT"),
    ipa(1, 0x70),
    shfl_bfly(2, 1, 1),
    fswzadd(2, 2, 1, 0x66),
    shfl_bfly(3, 1, 2),
    fswzadd(3, 3, 1, 0x5A),
    exit_(),
    bra_self(7),
]


def test_front_face_and_quad_ops_are_valid_spirv(tmp_path):
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0))
    tr = translate.translate_graphics(instructions(QUAD), header, "fragment")
    validate(tr, tmp_path)
    ops = {op for op, _ in spirv_ops(tr.spirv)}
    assert spirv.OPS["OpGroupNonUniformQuadSwap"] in ops


@pytest.mark.parametrize(
    ("mode", "lanes"),
    [(0x66, [2, 1, 2, 1]), (0x5A, [2, 2, 1, 1]), (0x00, [0, 0, 0, 0]), (0x01, None), (0xFF, None)],
)
def test_fswzadd_lanes(mode, lanes):
    pattern = "".join("N" if mode >> i & 1 else "P" for i in range(8))
    if lanes is None:
        with pytest.raises(translate.Unsupported):
            translate.fswzadd_lanes(pattern)
    else:
        assert translate.fswzadd_lanes(pattern) == lanes


@pytest.mark.parametrize(
    ("line", "match"),
    [(shfl_bfly(2, 1, 4), "quad swap"), (shfl_bfly(2, 1, 1, 0x1F), "quad swap"), (ipa(0, 0x3FC), "0x3fc")],
    ids=["lane 4", "whole-warp clamp", "front face pass"],
)
def test_unsupported_quad_forms(line, match):
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0))
    with pytest.raises(translate.Unsupported, match=match):
        translate.translate_graphics(instructions([line, exit_(), bra_self(2)]), header, "fragment")


def test_clip_distances(tmp_path):
    import dataclasses

    header = GraphicsHeader.parse(HEADER)
    header = dataclasses.replace(header, output_extra=header.output_extra | 0b101)
    lines = [mov_imm(0, 0x3F800000), ast(0x2C0, 0, ""), ast(0x2C8, 0, ""), exit_(), bra_self(4)]
    tr = translate.translate_graphics(instructions(lines), header, "vertex")
    validate(tr, tmp_path)
    with pytest.raises(translate.Unsupported, match="clip distance 1"):
        bad = [mov_imm(0, 0), ast(0x2C4, 0, ""), exit_(), bra_self(3)]
        translate.translate_graphics(instructions(bad), header, "vertex")


def test_clip_distances_the_user_clip_enables_leave_out_are_dropped(tmp_path):
    import dataclasses

    header = GraphicsHeader.parse(HEADER)
    header = dataclasses.replace(header, output_extra=header.output_extra | 0b101)
    lines = [mov_imm(0, 0x3F800000), ast(0x2C0, 0, ""), ast(0x2C8, 0, ""), exit_(), bra_self(4)]
    clip_distance = lambda tr: any(op == 71 and tuple(w[1:3]) == (11, 3) for op, w in spirv_ops(tr.spirv))  # noqa: E731
    tr = translate.translate_graphics(instructions(lines), header, "vertex", clip_enable=0b100)
    validate(tr, tmp_path)
    assert clip_distance(tr)
    tr = translate.translate_graphics(instructions(lines), header, "vertex", clip_enable=0)
    validate(tr, tmp_path)
    assert not clip_distance(tr)


def uldc(u: int, offset: int):
    return raw(0xAB9, {16: u, 38: offset, 54: 2, 73: 4})


def ldc(d: int, offset: int, guard: int = 7):
    return raw(0xB82, {16: d, 24: 255, 38: offset, 54: 2, 73: 4}, guard)


def lop3_or_cbuf(d: int, a: int, offset: int, guard: int = 7):
    """LOP3.LUT Rd, Ra, c[0x2][offset], RZ, 0xfc, PT: Rd = Ra | the word."""
    return raw(0xA12, {16: d, 24: a, 38: offset, 54: 2, 64: 255, 72: 0xFC, 81: 7, 87: 7}, guard)


def handles(tr):
    return [(b.bank, b.offset, b.offset2, b.dim) for b in tr.bindings if b.kind == "texture"]


def has_traced_check(tr) -> bool:
    return spirv.OPS["OpINotEqual"] in {op for op, _ in spirv_ops(tr.spirv)}


@pytest.mark.parametrize("words", [1, 2])
def test_uniform_register_handle_is_traced_to_its_words(tmp_path, words):
    ulop3 = raw(0x292, {16: 6, 24: 4, 32: 5, 64: 63, 72: 0xFC, 81: 7, 87: 7})
    setup = [uldc(4, 0x30), uldc(5, 0x34), ulop3] if words == 2 else [uldc(6, 0x30)]
    lines = [*setup, tex("TEX", 0, 4, 5, 255, 6, handle="ureg"), tex("TXQ", 2, 255, 255, 255, 6, handle="ureg")]
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0))
    tr = translate.translate_graphics(texture_program(*lines), header, "fragment")
    validate(tr, tmp_path)
    assert handles(tr) == [(2, 0x30, 0x34 if words == 2 else -1, "2D")]
    assert has_traced_check(tr)


@pytest.mark.parametrize("guard", [7, 0])
def test_bindless_handle_is_traced_to_its_words(tmp_path, guard):
    """TEX.B.LZ of a 3D texture: coordinates in R12, R13 and R2, the handle in R3."""
    coords = [mov_imm(12, 0x3F000000), mov_imm(13, 0x3F000000), mov_imm(2, 0x3F000000)]
    setup = [ldc(3, 0x40, guard), lop3_or_cbuf(3, 3, 0x44, guard)]
    sample = tex("TEX", 0, 12, 2, 255, 0, dim="3D", mods=("LZ",), handle="bindless")
    lines = [*coords, *setup, sample if guard == 7 else raw(*sample[1:], guard)]
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0))
    tr = translate.translate_graphics(texture_program(*lines), header, "fragment")
    validate(tr, tmp_path)
    assert handles(tr) == [(2, 0x40, 0x44, "3D")]
    assert has_traced_check(tr)


def test_bindless_handle_loaded_under_another_guard_is_unsupported():
    coords = [mov_imm(12, 0), mov_imm(13, 0), mov_imm(2, 0)]
    sample = tex("TEX", 0, 12, 2, 255, 0, dim="3D", mods=("LZ",), handle="bindless")
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0))
    with pytest.raises(translate.Unsupported, match="another guard"):
        translate.translate_graphics(texture_program(*coords, ldc(3, 0x40, 0), sample), header, "fragment")


def voteu(mode: int, up: int, p: int, not_: int = 0):
    """VOTEU.ALL (mode 0), .ANY (1) or .EQ (2) URZ, UPup, Pp (!Pp when not_)."""
    return raw(0x886, {16: 63, 72: mode, 81: up, 87: p, 90: not_})


ISETP_P0 = raw(
    0xA0C, {24: 4, 38: 0x20, 54: 2, 76: 6, 81: 0, 84: 7, 87: 7}
)  # ISETP.GE.U32.AND P0, PT, R4, c[0x2][0x20], PT


def voted_handle(mode: int, writer_guard: int, use_guard: int, between=(), not_: int = 0):
    """A pixel program whose TEX handle UR6 is the OR of UR4 and UR5 when the vote leaves UP0 so."""
    ulop3 = raw(0x292, {16: 6, 24: 4, 32: 5, 64: 63, 72: 0xFC, 81: 7, 87: 7}, writer_guard)
    sample = tex("TEX", 0, 4, 5, 255, 6, handle="ureg")
    lines = [ISETP_P0, uldc(4, 0x30), uldc(5, 0x34), voteu(mode, 0, 0, not_), ulop3, *between]
    return texture_program(*lines, raw(*sample[1:], use_guard))


@pytest.mark.parametrize(
    ("mode", "writer_guard", "use_guard", "not_"),
    [(0, 8, 8, 0), (1, 0, 0, 0), (0, 8, 0, 1), (1, 0, 8, 1)],
    ids=["all", "any", "all-of-not", "any-of-not"],
)
def test_handle_written_under_a_voted_guard_is_traced(tmp_path, mode, writer_guard, use_guard, not_):
    """VOTEU.ALL UP0, P0 then @!UP0 writes the handle: each thread that runs @!P0 TEX saw !UP0.

    VOTEU.ANY UP0, P0 then @UP0 writes it: each thread that runs @P0 TEX saw UP0."""
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0))
    tr = translate.translate_graphics(voted_handle(mode, writer_guard, use_guard, (), not_), header, "fragment")
    validate(tr, tmp_path)
    assert handles(tr) == [(2, 0x30, 0x34, "2D")]
    assert has_traced_check(tr)


@pytest.mark.parametrize(
    ("mode", "writer_guard", "use_guard", "between"),
    [(0, 8, 0, ()), (0, 0, 8, ()), (1, 8, 8, ()), (1, 0, 8, ()), (2, 8, 8, ()), (0, 8, 8, (ISETP_P0,))],
    ids=["all-use-p", "all-writer-up", "any-writer-not", "any-use-not", "eq", "p-written-between"],
)
def test_handle_written_under_a_vote_that_does_not_imply_the_use_is_unsupported(mode, writer_guard, use_guard, between):
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0))
    with pytest.raises(translate.Unsupported, match="another guard"):
        translate.translate_graphics(voted_handle(mode, writer_guard, use_guard, between), header, "fragment")


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_votes_translate_to_subgroup_votes(tmp_path, mode):
    vote = raw(0x806, {16: 255, 72: mode, 81: 1, 87: 0})  # VOTE.mode RZ, P1, P0
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0))
    tr = translate.translate_graphics(texture_program(ISETP_P0, vote, voteu(mode, 2, 1, 1)), header, "fragment")
    validate(tr, tmp_path)
    name = ["OpGroupNonUniformAll", "OpGroupNonUniformAny", "OpGroupNonUniformAllEqual"][mode]
    assert sum(op == spirv.OPS[name] for op, _ in spirv_ops(tr.spirv)) == 2


def test_vote_with_a_ballot_is_unsupported():
    vote = raw(0x806, {16: 3, 72: 0, 81: 1, 87: 0})  # VOTE.ALL R3, P1, P0
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0))
    with pytest.raises(translate.Unsupported, match="VOTE.ALL writing reg 3"):
        translate.translate_graphics(texture_program(vote), header, "fragment")


def image_operands(binary: bytes, name: str) -> list[int]:
    """The image operand masks of each sample instruction called name."""
    return [words[4] for op, words in spirv_ops(binary) if op == spirv.OPS[name] and len(words) > 4]


@pytest.mark.parametrize(("lod", "mask"), [((), 0x8), (("LZ",), 0xA)])
def test_constant_texture_offset(tmp_path, lod, mask):
    """TEX.AOFFI: x in bits 0-3 and y in bits 4-7 of the last source register, each 4-bit signed."""
    lines = [mov_imm(10, 0xF1), tex("TEX", 0, 4, 10, 255, 0x20, mask=0x1, mods=(*lod, "AOFFI"))]
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0))
    tr = translate.translate_graphics(texture_program(*lines), header, "fragment")
    validate(tr, tmp_path)
    name = "OpImageSampleExplicitLod" if lod else "OpImageSampleImplicitLod"
    assert image_operands(tr.spirv, name) == [mask]
    consts = {tuple(words[2:]) for op, words in spirv_ops(tr.spirv) if op == spirv.OPS["OpConstant"]}
    assert (1,) in consts and (0xFFFFFFFF,) in consts
    assert has_traced_check(tr)


def test_texture_offset_computed_at_run_time_is_unsupported():
    lines = [ldc(10, 0x50), tex("TEX", 0, 4, 10, 255, 0x20, mask=0x1, mods=("LZ", "AOFFI"))]
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0))
    with pytest.raises(translate.Unsupported, match="offset computed at run time"):
        translate.translate_graphics(texture_program(*lines), header, "fragment")


def test_too_many_interface_variables_for_one_entry_point():
    # Texture uses of distinct handles and dimensions, with the program's two other variables one more
    # than an OpEntryPoint lists.
    dims = ("1D", "2D", "3D", "CUBE")
    lines = [tex("TEX", 0, 4, 5, 255, k // 4 * 4, dim=dims[k % 4], mask=0x1) for k in range(65529)]
    header = GraphicsHeader.parse(pixel_header({}, 0xF, 0))
    with pytest.raises(
        translate.Unsupported, match=r"^65531 interface variables, more than one entry point holds \(65530\)$"
    ):
        translate.translate_graphics(texture_program(*lines), header, "fragment")
