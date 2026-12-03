"""What a draw of the 3D engine needs, decoded from its registers (method byte offset -> value) at
the draw method: the shader programs, vertex streams and attributes, the topology, viewports and
scissors, colour and depth targets, blend, depth, stencil and cull state, and the bound constant
buffers. Pure Python: siicl.gpuvk turns it into a vkdraw pipeline key and draw.

The methods are those of the 3D class's open register layout (clc797.h). OpenGL and Direct3D style
values of the comparison, stencil and blend methods are both accepted."""

from __future__ import annotations

import struct
from collections.abc import Mapping
from dataclasses import dataclass, field

from siicl import surfaces, vkdraw
from siicl.surfaces import SurfaceDesc

# -- methods (byte offsets)

RASTER_ENABLE = 0x37C
VERTEX_STREAM_SIZE = 0x600  # (j): A upper, B lower, 8 bytes apart
VIEWPORT = 0xA00  # (j), 32 bytes: SCALE_X/Y/Z, OFFSET_X/Y/Z
VIEWPORT_CLIP = 0xC00  # (j), 16 bytes: HORIZONTAL, VERTICAL, MIN_Z, MAX_Z
VIEWPORT_Z_CLIP = 0xD7C
FRONT_POLYGON_MODE, BACK_POLYGON_MODE = 0xDAC, 0xDB0
SCISSOR = 0xE00  # (j), 16 bytes: ENABLE, HORIZONTAL, VERTICAL
BACK_STENCIL_REF, BACK_STENCIL_MASK, BACK_STENCIL_FUNC_MASK = 0xF54, 0xF58, 0xF5C
SINGLE_CT_WRITE_CONTROL = 0xF90
VERTEX_ATTRIBUTE = 0x1160  # (i), 32 of them
CT_SELECT = 0x121C
DEPTH_TEST, BLEND_STATE_PER_TARGET, DEPTH_WRITE = 0x12CC, 0x12E4, 0x12E8
D3D_CULL_MODE, DEPTH_FUNC = 0x1308, 0x130C
BLEND_CONST = 0x131C  # RGBA floats
BLEND_GLOBAL = 0x133C  # SEPARATE_FOR_ALPHA, COLOR_OP, SRC, DST, ALPHA_OP, ALPHA_SRC, (unused), ALPHA_DST
BLEND_ENABLE = 0x1360  # (i)
STENCIL_TEST, STENCIL = 0x1380, 0x1384  # OP_FAIL, OP_ZFAIL, OP_ZPASS, FUNC, REF, FUNC_MASK, MASK
WINDOW_ORIGIN = 0x13AC
GLOBAL_BASE_VERTEX_INDEX, GLOBAL_BASE_INSTANCE_INDEX = 0x1434, 0x1438
ZT_SELECT = 0x1538
STENCIL_TWO_SIDED, BACK_STENCIL = 0x1594, 0x1598  # OP_FAIL, OP_ZFAIL, OP_ZPASS, FUNC
PRIMITIVE_RESTART, PRIMITIVE_RESTART_INDEX = 0x1644, 0x1648
STREAM_INSTANCE = 0x1880  # (i)
OGL_CULL, OGL_FRONT_FACE, OGL_CULL_FACE = 0x1918, 0x191C, 0x1920
VIEWPORT_SCALE_OFFSET = 0x192C
CT_WRITE = 0x1A00  # (i)
VERTEX_STREAM = 0x1C00  # (j), 16 bytes: FORMAT, LOCATION_A, LOCATION_B, FREQUENCY
BLEND_PER_TARGET = 0x1E00  # (j), 32 bytes: SEPARATE_FOR_ALPHA, COLOR_OP, SRC, DST, ALPHA_OP, ALPHA_SRC, ALPHA_DST
PIPELINE = 0x2000  # (j), 64 bytes: SHADER, ..., BINDING +0x10, PROGRAM_ADDRESS_A/B +0x14/+0x18
BIND_GROUP_CONSTANT_BUFFER = 0x2410  # (group), 32 bytes apart

STREAMS, ATTRIBUTES, VIEWPORTS, TARGETS, PIPELINES, GROUPS = 16, 32, 16, 8, 6, 5

# SET_PIPELINE_SHADER TYPE
PROGRAM_TYPES = {0: "vertex cull before fetch", 1: "vertex", 2: "tessellation init", 3: "tessellation", 4: "geometry"}
PROGRAM_TYPES[5] = "pixel"
# The bind group of each program type when its SET_PIPELINE_BINDING was never written: a driver may
# leave it unset and bind each stage's constant buffers in the stage's own group, vertex 0 ... pixel 4.
DEFAULT_GROUPS = {0: 0, 1: 0, 2: 1, 3: 2, 4: 3, 5: 4}

# -- topology: BEGIN OP -> (vkdraw topology, host conversion of the indices or None)

TOPOLOGIES = {
    0: (vkdraw.TOPOLOGY_POINT_LIST, None),
    1: (vkdraw.TOPOLOGY_LINE_LIST, None),
    2: (vkdraw.TOPOLOGY_LINE_STRIP, "line loop"),
    3: (vkdraw.TOPOLOGY_LINE_STRIP, None),
    4: (vkdraw.TOPOLOGY_TRIANGLE_LIST, None),
    5: (vkdraw.TOPOLOGY_TRIANGLE_STRIP, None),
    6: (vkdraw.TOPOLOGY_TRIANGLE_FAN, None),
    7: (vkdraw.TOPOLOGY_TRIANGLE_LIST, "quads"),
    8: (vkdraw.TOPOLOGY_TRIANGLE_LIST, "quad strip"),
    9: (vkdraw.TOPOLOGY_TRIANGLE_FAN, None),  # a polygon is drawn as a fan
    0xA: (vkdraw.TOPOLOGY_LINE_LIST_ADJACENCY, None),
    0xB: (vkdraw.TOPOLOGY_LINE_STRIP_ADJACENCY, None),
    0xC: (vkdraw.TOPOLOGY_TRIANGLE_LIST_ADJACENCY, None),
    0xD: (vkdraw.TOPOLOGY_TRIANGLE_STRIP_ADJACENCY, None),
    0xE: (vkdraw.TOPOLOGY_PATCH_LIST, None),
}
_STRIPS = {
    vkdraw.TOPOLOGY_LINE_STRIP,
    vkdraw.TOPOLOGY_TRIANGLE_STRIP,
    vkdraw.TOPOLOGY_TRIANGLE_FAN,
    vkdraw.TOPOLOGY_LINE_STRIP_ADJACENCY,
    vkdraw.TOPOLOGY_TRIANGLE_STRIP_ADJACENCY,
}


def convert_indices(indices: list[int], conversion: str) -> list[int]:
    """The vertex indices of a quad, quad strip or line loop draw as a triangle list or line strip."""
    if conversion == "quads":
        return [i for q in range(0, len(indices) - 3, 4) for i in _quad(indices[q : q + 4])]
    if conversion == "quad strip":
        return [i for q in range(0, len(indices) - 3, 2) for i in _quad([indices[q + k] for k in (0, 1, 3, 2)])]
    if conversion == "line loop":
        return indices + indices[:1] if len(indices) > 1 else indices
    raise ValueError(f"unknown index conversion {conversion}")


def _quad(q: list[int]) -> tuple[int, ...]:
    return q[0], q[1], q[2], q[0], q[2], q[3]


# -- vertex attribute formats

# COMPONENT_BIT_WIDTHS -> (group, first VkFormat of the group). The 8- and 16-bit groups go UNORM,
# SNORM, USCALED, SSCALED, UINT, SINT (16-bit: then SFLOAT); the 32-bit ones UINT, SINT, SFLOAT.
_WIDTHS = {
    0x1D: ("8", 9),  # R8
    0x18: ("8", 16),  # R8G8
    0x32: ("8", 16),  # G8R8
    0x13: ("8", 23),  # R8G8B8
    0x0A: ("8", 37),  # R8G8B8A8
    0x2F: ("8", 37),  # A8B8G8R8: the same bytes
    0x33: ("8", 37),  # X8B8G8R8
    0x30: ("8", 64),  # A2B10G10R10 (the packed group has the 8-bit order)
    0x1B: ("16", 70),  # R16
    0x0F: ("16", 77),  # R16G16
    0x05: ("16", 84),  # R16G16B16
    0x03: ("16", 91),  # R16G16B16A16
    0x12: ("32", 98),  # R32
    0x04: ("32", 101),  # R32G32
    0x02: ("32", 104),  # R32G32B32
    0x01: ("32", 107),  # R32G32B32A32
    0x31: ("11", 122),  # B10G11R11 (float only)
}
_SWAPPED = {37: 44, 64: 58}  # SWAP_R_AND_B: R8G8B8A8 -> B8G8R8A8, A2B10G10R10 -> A2R10G10B10
# NUMERICAL_TYPE -> offset in the 8/16-bit groups
_SMALL_TYPE = {2: 0, 1: 1, 5: 2, 6: 3, 4: 4, 3: 5, 7: 6}
TYPE_NAMES = {1: "snorm", 2: "unorm", 3: "sint", 4: "uint", 5: "uscaled", 6: "sscaled", 7: "float"}


def attribute_format(word: int) -> tuple[int | None, str]:
    """(VkFormat, note) of a VERTEX_ATTRIBUTE word. The shaders read every attribute as 32-bit
    floats, so 32-bit integers come as SFLOAT (the bits are kept) and 8- and 16-bit integers as
    scaled floats (the values, not the bits: noted). VkFormat None when Vulkan has none for it."""
    widths, kind = word >> 21 & 0x3F, word >> 27 & 7
    group, base = _WIDTHS.get(widths, (None, 0))
    name = f"widths {widths:#x} {TYPE_NAMES.get(kind, kind)}"
    if group is None or kind not in TYPE_NAMES:
        return None, name
    note = ""
    if group == "32":
        if kind in (3, 4):
            kind, note = 7, "32-bit integers read as float bits"
        elif kind != 7:
            return None, name
        fmt = base + {7: 2}[kind]
    elif group == "11":
        if kind != 7:
            return None, name
        fmt = base
    else:
        if kind in (3, 4):
            kind, note = {3: 6, 4: 5}[kind], "8/16-bit integers read as scaled floats"
        if kind == 7 and group != "16":
            return None, name
        fmt = base + _SMALL_TYPE[kind]
    if word >> 31 & 1:
        swapped = {b + k: s + k for b, s in _SWAPPED.items() for k in range(6)}
        if fmt not in swapped:
            return None, name + " swapped"
        fmt = swapped[fmt]
    return fmt, note


# -- comparison, stencil and blend values


def _both(ogl: dict[int, int], d3d: dict[int, int]) -> dict[int, int]:
    return {**ogl, **d3d}


COMPARES = _both({0x200 + n: n for n in range(8)}, {1 + n: n for n in range(8)})
STENCIL_OPS = _both(
    {
        0x1E00: vkdraw.STENCIL_KEEP,
        0: vkdraw.STENCIL_ZERO,
        0x1E01: vkdraw.STENCIL_REPLACE,
        0x1E02: vkdraw.STENCIL_INCREMENT_CLAMP,
        0x1E03: vkdraw.STENCIL_DECREMENT_CLAMP,
        0x150A: vkdraw.STENCIL_INVERT,
        0x8507: vkdraw.STENCIL_INCREMENT_WRAP,
        0x8508: vkdraw.STENCIL_DECREMENT_WRAP,
    },
    {
        1: vkdraw.STENCIL_KEEP,
        2: vkdraw.STENCIL_ZERO,
        3: vkdraw.STENCIL_REPLACE,
        4: vkdraw.STENCIL_INCREMENT_CLAMP,
        5: vkdraw.STENCIL_DECREMENT_CLAMP,
        6: vkdraw.STENCIL_INVERT,
        7: vkdraw.STENCIL_INCREMENT_WRAP,
        8: vkdraw.STENCIL_DECREMENT_WRAP,
    },
)
BLEND_OPS = _both(
    {
        0x8006: vkdraw.BLEND_OP_ADD,
        0x800A: vkdraw.BLEND_OP_SUBTRACT,
        0x800B: vkdraw.BLEND_OP_REVERSE_SUBTRACT,
        0x8007: vkdraw.BLEND_OP_MIN,
        0x8008: vkdraw.BLEND_OP_MAX,
    },
    {
        1: vkdraw.BLEND_OP_ADD,
        2: vkdraw.BLEND_OP_SUBTRACT,
        3: vkdraw.BLEND_OP_REVERSE_SUBTRACT,
        4: vkdraw.BLEND_OP_MIN,
        5: vkdraw.BLEND_OP_MAX,
    },
)
_FACTORS = (  # vkdraw factor, OGL value, D3D value
    (vkdraw.BLEND_ZERO, 0x4000, 1),
    (vkdraw.BLEND_ONE, 0x4001, 2),
    (vkdraw.BLEND_SRC_COLOR, 0x4300, 3),
    (vkdraw.BLEND_ONE_MINUS_SRC_COLOR, 0x4301, 4),
    (vkdraw.BLEND_SRC_ALPHA, 0x4302, 5),
    (vkdraw.BLEND_ONE_MINUS_SRC_ALPHA, 0x4303, 6),
    (vkdraw.BLEND_DST_ALPHA, 0x4304, 7),
    (vkdraw.BLEND_ONE_MINUS_DST_ALPHA, 0x4305, 8),
    (vkdraw.BLEND_DST_COLOR, 0x4306, 9),
    (vkdraw.BLEND_ONE_MINUS_DST_COLOR, 0x4307, 0xA),
    (vkdraw.BLEND_SRC_ALPHA_SATURATE, 0x4308, 0xB),
    (vkdraw.BLEND_CONSTANT_COLOR, 0xC001, 0xE),
    (vkdraw.BLEND_ONE_MINUS_CONSTANT_COLOR, 0xC002, 0xF),
    (vkdraw.BLEND_CONSTANT_ALPHA, 0xC003, None),
    (vkdraw.BLEND_ONE_MINUS_CONSTANT_ALPHA, 0xC004, None),
    (vkdraw.BLEND_SRC1_COLOR, 0xC900, 0x10),
    (vkdraw.BLEND_ONE_MINUS_SRC1_COLOR, 0xC901, 0x11),
    (vkdraw.BLEND_SRC1_ALPHA, 0xC902, 0x12),
    (vkdraw.BLEND_ONE_MINUS_SRC1_ALPHA, 0xC903, 0x13),
)
BLEND_FACTORS = {v: f for f, ogl, d3d in _FACTORS for v in (ogl, d3d) if v is not None}
CULL_FACES = {0x404: vkdraw.CULL_FRONT, 0x405: vkdraw.CULL_BACK, 0x408: vkdraw.CULL_FRONT_AND_BACK}
POLYGON_MODES = {0x1B00: vkdraw.POLYGON_POINT, 0x1B01: vkdraw.POLYGON_LINE, 0x1B02: vkdraw.POLYGON_FILL}


# -- the decoded state


@dataclass(frozen=True)
class Program:
    pipe: int  # SET_PIPELINE index
    kind: str  # PROGRAM_TYPES
    address: int  # GPU address of the program header
    group: int  # bind group of its constant buffers


@dataclass(frozen=True)
class Stream:
    index: int
    address: int  # GPU address
    size: int  # bytes, 0 when not set
    stride: int
    per_instance: bool
    divisor: int


@dataclass(frozen=True)
class Attribute:
    location: int
    stream: int
    offset: int
    format: int | None  # VkFormat, None when Vulkan has none
    note: str = ""  # how the shaders see it when not exactly, or why there is no format


@dataclass
class DrawState:
    programs: list[Program]
    streams: dict[int, Stream]
    attributes: dict[int, Attribute]  # active attributes by location
    topology: int  # vkdraw TOPOLOGY_*
    conversion: str | None  # host index conversion: "quads", "quad strip", "line loop"
    primitive_restart: bool
    restart_index: int
    base_vertex: int
    base_instance: int
    viewports: list[tuple[float, float, float, float, float, float]]  # x, y, w, h, min depth, max depth
    scissors: list[tuple[int, int, int, int]]
    colors: list[SurfaceDesc | None]  # by shader output: the target CT_SELECT maps it to
    depth: SurfaceDesc | None
    blend: tuple[vkdraw.Blend, ...]
    blend_constants: tuple[float, float, float, float]
    depth_test: bool
    depth_write: bool
    depth_compare: int
    stencil_test: bool
    stencil_front: vkdraw.Stencil
    stencil_back: vkdraw.Stencil
    cull_mode: int
    front_face: int
    polygon_mode: int
    cbufs: dict[int, dict[int, tuple[int, int]]]  # group -> slot -> (GPU address, size)
    raster: bool = True
    notes: list[str] = field(default_factory=list)  # state the decoder approximates or leaves out

    def program(self, kind: str) -> Program | None:
        return next((p for p in self.programs if p.kind == kind), None)


def decode(
    regs: Mapping[int, int], begin: int, cbufs: Mapping[int, Mapping[int, tuple[int, int]]] | None = None
) -> DrawState:
    """The draw state of the registers, for a draw of BEGIN word `begin`. `cbufs` holds the constant
    buffers the BIND_GROUP_CONSTANT_BUFFER methods bound: group -> slot -> (address, size)."""

    def r(method: int) -> int:
        return regs.get(method, 0)

    def address(upper: int, lower: int) -> int:
        return (r(upper) & 0xFF) << 32 | r(lower)

    notes: list[str] = []
    topology, conversion = TOPOLOGIES.get(begin & 0xFFFF, (None, None))
    if topology is None:
        notes.append(f"topology {begin & 0xFFFF:#x} unknown: drawn as triangles")
        topology = vkdraw.TOPOLOGY_TRIANGLE_LIST

    programs = []
    for j in range(PIPELINES):
        word = r(PIPELINE + 64 * j)
        if word & 1:
            kind = PROGRAM_TYPES.get(word >> 4 & 0xF, f"type {word >> 4 & 0xF}")
            binding = regs.get(PIPELINE + 64 * j + 0x10)
            group = binding & 7 if binding is not None else DEFAULT_GROUPS.get(word >> 4 & 0xF, 0)
            programs.append(Program(j, kind, address(PIPELINE + 64 * j + 0x14, PIPELINE + 64 * j + 0x18), group))

    streams = {}
    for j in range(STREAMS):
        word = r(VERTEX_STREAM + 16 * j)
        if word >> 12 & 1:
            base = VERTEX_STREAM + 16 * j
            size = (r(VERTEX_STREAM_SIZE + 8 * j) & 0xFF) << 32 | r(VERTEX_STREAM_SIZE + 8 * j + 4)
            per_instance = bool(r(STREAM_INSTANCE + 4 * j) & 1)
            streams[j] = Stream(j, address(base + 4, base + 8), size, word & 0xFFF, per_instance, r(base + 12))
    attributes = {}
    for i in range(ATTRIBUTES):
        word = r(VERTEX_ATTRIBUTE + 4 * i)
        if word >> 6 & 1 or not word >> 21 & 0x3F or (word & 0x1F) not in streams:
            continue  # inactive, never set or on a disabled stream: the shader reads (0, 0, 0, 1)
        fmt, note = attribute_format(word)
        attributes[i] = Attribute(i, word & 0x1F, word >> 7 & 0x3FFF, fmt, note)

    restart = bool(r(PRIMITIVE_RESTART) & 1)
    if restart and topology not in _STRIPS:
        restart = False  # restarting a list changes nothing

    # targets: shader output i writes colour target TARGET(i) of CT_SELECT
    select = r(CT_SELECT)
    colors = [surfaces.target_desc(regs, select >> (4 + 3 * i) & 7) for i in range(select & 0xF)]
    depth = surfaces.depth_desc(regs) if r(ZT_SELECT) & 1 else None
    reference = next((d for d in [*colors, depth] if d is not None), None)
    width, height = (reference.width, reference.height) if reference else (0, 0)

    viewports, scissors = _viewports(r, width, height, notes)
    blend = _blend(r, len(colors), notes)
    stencil_front = _stencil(r, STENCIL, STENCIL + 0x10, STENCIL + 0x14, STENCIL + 0x18)
    stencil_back = stencil_front
    if r(STENCIL_TWO_SIDED) & 1:
        stencil_back = _stencil(r, BACK_STENCIL, BACK_STENCIL_REF, BACK_STENCIL_FUNC_MASK, BACK_STENCIL_MASK)

    flip = bool(r(WINDOW_ORIGIN) >> 4 & 1)
    cull, front = vkdraw.CULL_NONE, vkdraw.FRONT_CCW
    if r(OGL_CULL) & 1:
        cull = CULL_FACES.get(r(OGL_CULL_FACE), vkdraw.CULL_BACK)
        front = vkdraw.FRONT_CW if r(OGL_FRONT_FACE) == 0x900 else vkdraw.FRONT_CCW
    elif r(D3D_CULL_MODE) in (2, 3):
        cull = vkdraw.CULL_BACK
        front = vkdraw.FRONT_CCW if r(D3D_CULL_MODE) == 2 else vkdraw.FRONT_CW  # culls the other winding
    if flip:
        front = vkdraw.FRONT_CCW if front == vkdraw.FRONT_CW else vkdraw.FRONT_CW
    polygon = POLYGON_MODES.get(r(FRONT_POLYGON_MODE), vkdraw.POLYGON_FILL)
    if r(BACK_POLYGON_MODE) not in (0, r(FRONT_POLYGON_MODE)):
        notes.append("back faces with another polygon mode: front mode used")

    return DrawState(
        programs=programs,
        streams=streams,
        attributes=attributes,
        topology=topology,
        conversion=conversion,
        primitive_restart=restart,
        restart_index=r(PRIMITIVE_RESTART_INDEX),
        base_vertex=_signed(r(GLOBAL_BASE_VERTEX_INDEX)),
        base_instance=r(GLOBAL_BASE_INSTANCE_INDEX),
        viewports=viewports,
        scissors=scissors,
        colors=colors,
        depth=depth,
        blend=blend,
        blend_constants=tuple(_float(r(BLEND_CONST + 4 * k)) for k in range(4)),
        depth_test=bool(r(DEPTH_TEST) & 1) and depth is not None,
        depth_write=bool(r(DEPTH_WRITE) & 1) and depth is not None,
        depth_compare=COMPARES.get(r(DEPTH_FUNC), vkdraw.COMPARE_ALWAYS),
        stencil_test=bool(r(STENCIL_TEST) & 1) and depth is not None,
        stencil_front=stencil_front,
        stencil_back=stencil_back,
        cull_mode=cull,
        front_face=front,
        polygon_mode=polygon,
        cbufs={g: dict(slots) for g, slots in (cbufs or {}).items()},
        raster=bool(r(RASTER_ENABLE) & 1) if RASTER_ENABLE in regs else True,
        notes=notes,
    )


def _signed(value: int) -> int:
    return value - (1 << 32) if value >> 31 else value


def _float(word: int) -> float:
    return struct.unpack("<f", struct.pack("<I", word & 0xFFFFFFFF))[0]


def _viewports(r, width: int, height: int, notes: list[str]):
    """Vulkan viewports (x, y, w, h, min depth, max depth) and scissors (x, y, w, h). A lower-left
    window origin flips viewports and scissors in the target's height; a depth range of -1..1 is
    mapped as 0..1 (the shaders are not changed), which is noted."""
    viewports, scissors = [], []
    lower_left = bool(r(WINDOW_ORIGIN) & 1)
    zero_to_one = bool(r(VIEWPORT_Z_CLIP) & 1)
    if not zero_to_one:
        notes.append("depth range -1..1: not converted")
    if r(VIEWPORT_SCALE_OFFSET) == 0:
        notes.append("viewport transform disabled: applied anyway")
    for j in range(VIEWPORTS):
        base = VIEWPORT + 32 * j
        sx, sy, sz, ox, oy, oz = (_float(r(base + 4 * k)) for k in range(6))
        x, w, y, h = ox - sx, 2 * sx, oy - sy, 2 * sy
        if lower_left and height:
            y, h = height - y, -h
        near, far = (oz, oz + sz) if zero_to_one else (oz - sz, oz + sz)
        viewports.append((x, y, w, h, min(max(near, 0.0), 1.0), min(max(far, 0.0), 1.0)))

        # the scissor, cut by the viewport clip rectangle when one is set
        x0, y0, x1, y1 = 0, 0, width or 16384, height or 16384
        clip_h, clip_v = r(VIEWPORT_CLIP + 16 * j), r(VIEWPORT_CLIP + 16 * j + 4)
        if clip_h >> 16 and clip_v >> 16:
            x0, x1 = clip_h & 0xFFFF, (clip_h & 0xFFFF) + (clip_h >> 16)
            y0, y1 = clip_v & 0xFFFF, (clip_v & 0xFFFF) + (clip_v >> 16)
        if r(SCISSOR + 16 * j) & 1:
            sh, sv = r(SCISSOR + 16 * j + 4), r(SCISSOR + 16 * j + 8)
            x0, x1 = max(x0, sh & 0xFFFF), min(x1, sh >> 16)
            y0, y1 = max(y0, sv & 0xFFFF), min(y1, sv >> 16)
        if lower_left and height:
            y0, y1 = max(0, height - y1), height - y0
        scissors.append((x0, y0, max(0, x1 - x0), max(0, y1 - y0)))
    return viewports, scissors


def _blend(r, count: int, notes: list[str]) -> tuple[vkdraw.Blend, ...]:
    """One Blend per colour target: its own state when BLEND_STATE_PER_TARGET is set, the global
    state otherwise, with the CT_WRITE mask of the target (or of target 0, under SINGLE_CT_WRITE)."""
    per_target = bool(r(BLEND_STATE_PER_TARGET) & 1)
    single_mask = bool(r(SINGLE_CT_WRITE_CONTROL) & 1)
    out = []
    for i in range(count):
        mask_word = r(CT_WRITE + 4 * (0 if single_mask else i))
        mask = sum(bit for k, bit in enumerate((1, 2, 4, 8)) if mask_word >> (4 * k) & 1)
        if per_target:
            b = BLEND_PER_TARGET + 32 * i
            separate, op, src, dst, a_op, a_src, a_dst = (r(b + 4 * k) for k in range(7))
        else:
            g = BLEND_GLOBAL
            separate, op, src, dst, a_op, a_src, a_dst = (r(g + 4 * k) for k in (0, 1, 2, 3, 4, 5, 7))
        if not separate & 1:
            a_op, a_src, a_dst = op, src, dst
        enable = bool(r(BLEND_ENABLE + 4 * i) & 1)
        values = (op, src, dst, a_op, a_src, a_dst)
        if enable and any(v not in table for v, table in zip(values, _BLEND_TABLES, strict=True)):
            notes.append(f"target {i}: blend values {[hex(v) for v in values]} unknown: blend off")
            enable = False
        if not enable:
            out.append(vkdraw.Blend(write_mask=mask))
            continue
        out.append(
            vkdraw.Blend(
                True,
                BLEND_FACTORS[src],
                BLEND_FACTORS[dst],
                BLEND_OPS[op],
                BLEND_FACTORS[a_src],
                BLEND_FACTORS[a_dst],
                BLEND_OPS[a_op],
                mask,
            )
        )
    return tuple(out)


_BLEND_TABLES = (BLEND_OPS, BLEND_FACTORS, BLEND_FACTORS, BLEND_OPS, BLEND_FACTORS, BLEND_FACTORS)


def _stencil(r, ops: int, reference: int, func_mask: int, mask: int) -> vkdraw.Stencil:
    """A face's stencil state: ops holds OP_FAIL, OP_ZFAIL, OP_ZPASS, FUNC."""
    return vkdraw.Stencil(
        fail=STENCIL_OPS.get(r(ops), vkdraw.STENCIL_KEEP),
        pass_=STENCIL_OPS.get(r(ops + 8), vkdraw.STENCIL_KEEP),
        depth_fail=STENCIL_OPS.get(r(ops + 4), vkdraw.STENCIL_KEEP),
        compare=COMPARES.get(r(ops + 12), vkdraw.COMPARE_ALWAYS),
        compare_mask=r(func_mask) & 0xFF,
        write_mask=r(mask) & 0xFF,
        reference=r(reference) & 0xFF,
    )
