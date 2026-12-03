"""The Vulkan backend of the GPU executor on synthetic pushbuffers. The tests need a Vulkan device
(lavapipe is enough) and skip without one."""

import struct
from array import array

import pytest

from siicl import drawstate as ds
from siicl import gpu, gpucopy, gpuvk, png, surfaces, translate, vk, vkdraw
from siicl import surfaces as s
from siicl.gpfifo import INCREASING, header
from tests.sassasm import bra_self, exit_, mov_imm, program, s2r, word
from tests.test_drawstate import attribute, f
from tests.test_gpu import COMPUTE, THREE_D, bind, qmd_words, write
from tests.test_surfaces import bits
from tests.test_translate_graphics import (
    PASS_THROUGH,
    VARYING,
    ald,
    ast,
    ipa,
    pixel_header,
    spirv_ops,
    tex,
    vertex_header,
)

ADDRESS = 0x12_3400_0000
A8B8G8R8 = 0xD5


@pytest.fixture(scope="module")
def renderer():
    try:
        device = vk.Gpu()
    except vk.VulkanError as err:
        pytest.skip(f"no Vulkan GPU: {err}")
    r = vkdraw.Renderer(device)
    yield r
    r.close()
    device.close()


@pytest.fixture
def drawer(renderer):
    """The renderer, for a test that draws: skipped on a device that can't (Vulkan 1.3 dynamic rendering)."""
    if not renderer.gpu.dynamic_rendering:
        pytest.skip(f"{renderer.gpu.name} can't draw with dynamic rendering")
    return renderer


def _floats(*values):
    return struct.unpack("<4I", struct.pack("<4f", *values))


def target(width, height, block_height_log2=0):
    """Colour target 0: address, width, height, format, memory layout."""
    return write(
        THREE_D, gpu.SET_COLOR_TARGET_A, ADDRESS >> 32, ADDRESS & 0xFFFFFFFF, width, height, A8B8G8R8,
        block_height_log2 << 4,
    )  # fmt: skip


def run(backend, *parts):
    executor = gpu.Executor(backend=backend)
    executor.run(bind() + [w for part in parts for w in part])
    return executor


def test_a_clear_and_present_writes_the_clear_colour_as_a_png(renderer, tmp_path):
    backend = gpuvk.VulkanBackend(renderer, frames_dir=tmp_path, max_frames=2, frame_step=1)
    executor = run(
        backend,
        target(64, 32, 1),
        write(THREE_D, gpu.SET_COLOR_CLEAR_VALUE, *_floats(1.0, 0.0, 0.0, 1.0)),
        write(THREE_D, gpu.CLEAR_SURFACE, 0x3C),
        write(THREE_D, gpu.SET_COLOR_CLEAR_VALUE, *_floats(0.0, 0.0, 1.0, 1.0)),
        write(THREE_D, gpu.SET_SCISSOR_ENABLE, 1),
        write(THREE_D, gpu.SET_SCISSOR_HORIZONTAL, 4 | 8 << 16),  # x 4..8
        write(THREE_D, gpu.SET_SCISSOR_VERTICAL, 2 | 3 << 16),  # y 2..3
        write(THREE_D, gpu.SET_CLEAR_SURFACE_CONTROL, 1 << 8),
        write(THREE_D, gpu.CLEAR_SURFACE, 0x3C),
    )
    assert executor.counts["clear"] == 2 and backend.counts["clears"] == 2
    images = [gpuvk.window_image(ADDRESS, 64, 32)]
    note = executor.present(1, 16, 4, images)
    assert note.startswith("frame-0001.png (rendered")
    red, blue = bytes((255, 0, 0, 255)), bytes((0, 0, 255, 255))
    rows = [red * 16] * 2 + [red * 4 + blue * 4 + red * 8] + [red * 16]
    assert (tmp_path / "frame-0001.png").read_bytes() == png.encode(16, 4, b"".join(rows))
    assert backend.frames == [tmp_path / "frame-0001.png"]


def test_presents_are_written_by_the_step_and_bound(renderer, tmp_path):
    backend = gpuvk.VulkanBackend(renderer, frames_dir=tmp_path, max_frames=2, frame_step=3)
    executor = run(
        backend,
        target(8, 8),
        write(THREE_D, gpu.SET_COLOR_CLEAR_VALUE, *_floats(0.0, 1.0, 0.0, 1.0)),
        write(THREE_D, gpu.CLEAR_SURFACE, 0x3C),
    )
    images = [gpuvk.window_image(ADDRESS, 8, 8)]
    notes = [executor.present(n, 8, 8, images) for n in range(1, 11)]
    assert [n for n, note in enumerate(notes, 1) if note] == [1, 4]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["frame-0001.png", "frame-0004.png"]


def test_an_image_the_gpu_has_not_written_is_read_from_memory(renderer, tmp_path):
    desc = gpuvk.window_image(0x8000, 64, 16)
    linear = bytes(range(256)) * (64 * 16 * 4 // 256)
    padded = surfaces.surface_size(desc)
    memory = bytearray(padded)
    tiled = surfaces.swizzle(linear, desc)
    memory[: len(tiled)] = tiled
    backend = gpuvk.VulkanBackend(
        renderer, frames_dir=tmp_path, read=lambda a, n: bytes(memory[a - 0x8000 : a - 0x8000 + n])
    )
    note = backend.present(1, 64, 16, [desc])
    assert note.startswith("frame-0001.png (from memory")
    assert (tmp_path / "frame-0001.png").read_bytes() == png.encode(64, 16, opaque(linear))


def opaque(pixels):
    out = bytearray(pixels)
    out[3::4] = b"\xff" * (len(pixels) // 4)
    return bytes(out)


def test_a_frame_is_opaque_whatever_alpha_the_window_image_holds():
    """The display shows a window image without its alpha: a game that leaves it at 0 is not shown
    as a transparent PNG."""
    texels = bytes((10, 20, 30, 0)) * 6 + bytes((40, 50, 60, 77)) * 2  # 4x2
    for code, first, last in ((A8B8G8R8, (10, 20, 30), (40, 50, 60)), (0xCF, (30, 20, 10), (60, 50, 40))):
        desc = surfaces.SurfaceDesc(0x8000, 4, 2, surfaces.COLOR_TARGET_FORMATS[code])
        pixels = gpuvk.frame_pixels(texels, desc, 3, 2)
        assert pixels == bytes((*first, 255)) * 5 + bytes((*last, 255))


class FakeWindow:
    def __init__(self):
        self.closed, self.shown, self.polls = False, [], 0

    def poll(self):
        self.polls += 1
        return []

    def show(self, width, height, rgba):
        self.shown.append((width, height, rgba))
        return True

    def close(self):
        self.closed = True


def test_the_window_shows_presents_throttled_by_wall_time(renderer, tmp_path):
    desc = surfaces.SurfaceDesc(0x8000, 64, 16, surfaces.COLOR_TARGET_FORMATS[A8B8G8R8])
    linear = bytes(range(256)) * 16
    memory = surfaces.swizzle(linear, desc).ljust(surfaces.surface_size(desc), b"\0")
    now = [0.0]
    window = FakeWindow()
    backend = gpuvk.VulkanBackend(
        renderer,
        read=lambda a, n: memory[a - 0x8000 : a - 0x8000 + n],
        window=window,
        window_interval=1.0,
        clock=lambda: now[0],
    )
    for number in range(1, 8):  # presents at 0, 0.4, 0.8, ... 2.4 s: shown at 0, 1.2 and 2.4 s
        assert backend.present(number, 32, 8, [desc]) == ""  # no frames folder: no PNG
        now[0] += 0.4
    assert window.polls == 7
    expected = opaque(b"".join(linear[y * 256 : y * 256 + 128] for y in range(8)))
    assert window.shown == [(32, 8, expected)] * 3
    assert "3 shown in the window" in backend.summary()
    window.closed = True  # closed by the user: the backend stops showing
    now[0] += 5
    backend.present(8, 32, 8, [desc])
    assert backend.window is None and len(window.shown) == 3


# -- draws: programs, a vertex stream and indices in guest memory

MEMORY = 0x1_0000_0000
VERTEX_PROGRAM, PIXEL_PROGRAM, VERTICES, INDICES = MEMORY + 0x2000, MEMORY + 0x3000, MEMORY + 0x4000, MEMORY + 0x5000


def guest(size=0x6000):
    """Guest memory at MEMORY, with GPU addresses that are the CPU addresses, and its reader."""
    memory = bytearray(size)

    def read(address, n):
        start = address - MEMORY
        return bytes(memory[start : start + n]) if 0 <= start and start + n <= size else None

    return memory, read


def quad_state():
    """A vertex program passing attribute 0 to the position and attribute 1 to a varying, a pixel
    program writing the varying to target 0, one stream of 32-byte vertices, a 64x32 colour target
    and its viewport, as 3D engine writes."""
    regs = {
        ds.PIPELINE + 64 * 1: 1 | 1 << 4,
        ds.PIPELINE + 64 * 1 + 0x14: VERTEX_PROGRAM >> 32,
        ds.PIPELINE + 64 * 1 + 0x18: VERTEX_PROGRAM & 0xFFFFFFFF,
        ds.PIPELINE + 64 * 5: 1 | 5 << 4,
        ds.PIPELINE + 64 * 5 + 0x10: 4,
        ds.PIPELINE + 64 * 5 + 0x14: PIXEL_PROGRAM >> 32,
        ds.PIPELINE + 64 * 5 + 0x18: PIXEL_PROGRAM & 0xFFFFFFFF,
        ds.VERTEX_STREAM: 32 | 1 << 12,
        ds.VERTEX_STREAM + 4: VERTICES >> 32,
        ds.VERTEX_STREAM + 8: VERTICES & 0xFFFFFFFF,
        ds.VERTEX_STREAM_SIZE + 4: 4 * 32,
        ds.VERTEX_ATTRIBUTE: attribute(0, 0, 0x01, 7),  # R32G32B32A32 float
        ds.VERTEX_ATTRIBUTE + 4: attribute(0, 16, 0x01, 7),
        ds.CT_SELECT: 1,
        ds.CT_WRITE: 0xFFFF,
        ds.VIEWPORT_SCALE_OFFSET: 1,
        ds.VIEWPORT_Z_CLIP: 1,
        **{ds.VIEWPORT + 4 * i: f(v) for i, v in enumerate((32, 16, 1, 32, 16, 0))},
    }
    return [write(THREE_D, method, value) for method, value in regs.items()]


def quad_memory(size=0x6000, w=1.0, vertex_program=PASS_THROUGH):
    """The programs, vertices and indices of the quad. It covers the same pixels at any clip `w`."""
    memory, read = guest(size)

    def put(address, data):
        memory[address - MEMORY : address - MEMORY + len(data)] = data

    vertex = vertex_header([0xF, 0xF], [0xF]) + program(*vertex_program)
    pixel = pixel_header({0: 0xAA}, 0xF, 0) + program(*VARYING)
    put(VERTEX_PROGRAM, vertex)
    put(PIXEL_PROGRAM, pixel)
    green = (0.0, 1.0, 0.0, 1.0)
    corners = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
    data = b"".join(struct.pack("<8f", x * w, y * w, 0.0, w, *green) for x, y in corners)
    put(VERTICES, data)
    indices = struct.pack("<7H", 0xFFFF, 0, 1, 2, 0, 2, 3)  # the draw starts at index 1
    put(INDICES, indices)
    return memory, read


def indexed_quad():
    return [
        write(THREE_D, gpu.SET_INDEX_BUFFER_A, INDICES >> 32, INDICES & 0xFFFFFFFF),
        write(THREE_D, gpu.SET_INDEX_BUFFER_E, 1, 1),  # 16-bit indices from index 1
        write(THREE_D, gpu.BEGIN, 4),  # triangles
        write(THREE_D, gpu.DRAW_INDEX_BUFFER, 6),
        write(THREE_D, gpu.END, 0),
    ]


def red_clear():
    return [
        target(64, 32),
        write(THREE_D, gpu.SET_COLOR_CLEAR_VALUE, *_floats(1.0, 0.0, 0.0, 1.0)),
        write(THREE_D, gpu.CLEAR_SURFACE, 0x3C),
    ]


def test_the_index_ranges_kept_stay_within_their_byte_budget():
    ranges = gpuvk._IndexRanges(budget=100)
    raw = array("H", [3, 1, 2]).tobytes()  # 6 bytes, and 12 packed
    assert ranges.get(raw, 2, None) == (1, 3, array("I", [3, 1, 2]).tobytes(), 3)
    assert ranges.get(bytes(200), 1, None)[:2] == (0, 0)  # larger than the budget: answered, not kept
    assert ranges.used == 18 and list(ranges.entries) == [(raw, 2, None)]
    for n in range(20):
        ranges.get(array("H", [n]).tobytes(), 2, None)  # 6 bytes each
    assert (raw, 2, None) not in ranges.entries
    assert ranges.used == sum(ranges._cost(r, found) for (r, _, _), found in ranges.entries.items()) <= 100
    few = gpuvk._IndexRanges(budget=1 << 20, max_entries=3)
    for n in range(5):
        few.get(array("H", [n]).tobytes(), 2, None)
    assert [r for r, _, _ in few.entries] == [array("H", [n]).tobytes() for n in (2, 3, 4)]


def test_an_indexed_quad_is_drawn_from_guest_memory(drawer, tmp_path):
    memory, read = quad_memory()
    backend = gpuvk.VulkanBackend(drawer, frames_dir=tmp_path, max_frames=1, frame_step=1, read=read)
    executor = run(backend, *red_clear(), *quad_state(), *indexed_quad())
    assert backend.counts == {"clears": 1, "draws": 1}, backend.summary()
    assert backend.shader_counts == {"vertex programs translated": 1, "pixel programs translated": 1}
    executor.present(1, 64, 32, [gpuvk.window_image(ADDRESS, 64, 32)])
    red, green = bytes((255, 0, 0, 255)), bytes((0, 255, 0, 255))
    rows = [red * 64] * 8 + [red * 16 + green * 32 + red * 16] * 16 + [red * 64] * 8
    assert (tmp_path / "frame-0001.png").read_bytes() == png.encode(64, 32, b"".join(rows))

    # The same programs again come from the cache; a draw whose index buffer is not mapped is skipped.
    run(backend, *red_clear(), *quad_state(), *indexed_quad())
    run(backend, *red_clear(), *quad_state(), write(THREE_D, gpu.SET_INDEX_BUFFER_A, 0x7, 0), *indexed_quad()[1:])
    assert len(backend.shaders) == 2 and backend.counts["draws"] == 2
    assert backend.counts["draws skipped: index buffer not mapped"] == 1


def test_a_perspective_varying_read_with_pass_is_the_varying_over_w(drawer, tmp_path):
    # The hardware leaves the second half of the perspective division to the pixel program, which
    # multiplies what IPA.PASS gives by the reciprocal of the position's w. This program does not.
    memory, read = quad_memory(w=4.0)
    backend = gpuvk.VulkanBackend(drawer, frames_dir=tmp_path, max_frames=1, frame_step=1, read=read)
    executor = run(backend, *red_clear(), *quad_state(), *indexed_quad())
    assert backend.counts == {"clears": 1, "draws": 1}, backend.summary()
    executor.present(1, 64, 32, [gpuvk.window_image(ADDRESS, 64, 32)])
    red, quarter_green = bytes((255, 0, 0, 255)), bytes((0, 64, 0, 255))
    rows = [red * 64] * 8 + [red * 16 + quarter_green * 32 + red * 16] * 16 + [red * 64] * 8
    assert (tmp_path / "frame-0001.png").read_bytes() == png.encode(64, 32, b"".join(rows))


def test_the_output_components_a_vertex_program_does_not_write_are_0_0_0_1(drawer, tmp_path):
    # A full-screen pass often writes only x and y of the position and of a varying. The hardware gives
    # the rest (0, 0, 0, 1); with w left undefined the quad would not be drawn.
    xy_only = [ald(0, 0x80), ast(0x70, 0, "64"), ald(4, 0x90), ast(0x80, 4, "64"), exit_(), bra_self(5)]
    memory, read = quad_memory(vertex_program=xy_only)
    backend = gpuvk.VulkanBackend(drawer, frames_dir=tmp_path, max_frames=1, frame_step=1, read=read)
    executor = run(backend, *red_clear(), *quad_state(), *indexed_quad())
    assert backend.counts == {"clears": 1, "draws": 1}, backend.summary()
    executor.present(1, 64, 32, [gpuvk.window_image(ADDRESS, 64, 32)])
    # The varying is (0, 1) from the vertices and (0, 1) by default: opaque green.
    red, green = bytes((255, 0, 0, 255)), bytes((0, 255, 0, 255))
    rows = [red * 64] * 8 + [red * 16 + green * 32 + red * 16] * 16 + [red * 64] * 8
    assert (tmp_path / "frame-0001.png").read_bytes() == png.encode(64, 32, b"".join(rows))


@pytest.mark.parametrize("supported", [True, False], ids=["supported", "unsupported"])
def test_a_program_that_writes_clip_distances_needs_shader_clip_distance(renderer, request, monkeypatch, supported):
    memory, read = quad_memory()
    header = bytearray(vertex_header([0xF, 0xF], [0xF]))
    header[0x48] |= 1  # writes clip distance 0
    lines = [*PASS_THROUGH[:4], mov_imm(8, 0x3F800000), ast(0x2C0, 8, ""), exit_(), bra_self(7)]
    code = bytes(header) + program(*lines)
    memory[VERTEX_PROGRAM - MEMORY : VERTEX_PROGRAM - MEMORY + len(code)] = code
    assert gpuvk.translate_program(code, "vertex", 1).clips and not gpuvk.translate_program(code, "vertex", 0).clips
    if supported:  # the draw is carried out: it needs a device that draws and has the feature
        request.getfixturevalue("drawer")
        if not renderer.gpu.features.get("shaderClipDistance"):
            pytest.skip(f"{renderer.gpu.name} has no shaderClipDistance")
    else:  # the draw is skipped, so any device will do
        monkeypatch.setitem(renderer.gpu.features, "shaderClipDistance", False)
    backend = gpuvk.VulkanBackend(renderer, read=read)
    run(backend, *red_clear(), *quad_state(), write(THREE_D, gpuvk.USER_CLIP_ENABLE, 1), *indexed_quad())
    if supported:
        assert backend.counts == {"clears": 1, "draws": 1}, backend.summary()
    else:
        assert backend.counts == {"clears": 1, "draws skipped: clip distances not supported": 1}
        assert any("shaderClipDistance" in note for note in backend.notes)


def test_a_program_that_cannot_be_translated_skips_its_draws_and_is_noted_once(renderer):
    memory, read = quad_memory()
    memory[PIXEL_PROGRAM - MEMORY : PIXEL_PROGRAM - MEMORY + 4] = bytes(4)  # not a pixel program header
    backend = gpuvk.VulkanBackend(renderer, read=read)
    run(backend, *red_clear(), *quad_state(), *indexed_quad(), *indexed_quad())
    assert backend.counts["draws skipped: untranslated program"] == 2
    assert backend.shader_counts == {"vertex programs translated": 1, "pixel programs not translated": 1}
    assert sum("pixel program at" in text for text in backend.notes) == 1
    assert "pixel program at" in backend.summary()


@pytest.mark.parametrize("size", [0x6000, 0x48000], ids=["not mapped", "no end"])
def test_a_program_not_found_is_looked_for_again_once_its_memory_changes(size):
    memory, read = quad_memory(size)
    start = PIXEL_PROGRAM - MEMORY
    pixel = bytes(memory[start : VERTICES - MEMORY])
    memory[start : VERTICES - MEMORY] = bytes(len(pixel))  # not uploaded yet
    reads = []
    backend = gpuvk.VulkanBackend(object(), read=lambda a, n: reads.append(n) or read(a, n))
    program = ds.Program(5, "pixel", PIXEL_PROGRAM, 4)
    missing = backend.shader(program)
    assert missing.error == ("not mapped" if size == 0x6000 else "no end in 0x40000 bytes")
    reads.clear()
    assert backend.shader(program) is missing  # the same memory: not looked through again
    assert len(reads) <= 2

    memory[start : start + len(pixel)] = pixel  # uploaded
    found = backend.shader(program)
    assert not found.error and backend.shader(program) is found
    assert backend.shader_counts == {"pixel programs not found": 1, "pixel programs translated": 1}
    assert sum("pixel program at" in text for text in backend.notes) == 1


def test_descriptor_sets_are_moved_to_the_stage_set():
    shader = gpuvk.translate_program(pixel_header({0: 0xAA}, 0xF, 0) + program(*VARYING), "pixel")
    assert not shader.error and shader.targets[0] == 0xF
    sets = [operands[2] for op, operands in spirv_ops(shader.spirv) if op == 71 and operands[1] == 34]
    assert sets and set(sets) == {1}


# -- textures: a block-linear texture in guest memory, named by a handle in a constant buffer

TIC, TSC, CBUF, TEXEL = MEMORY + 0x6000, MEMORY + 0x6200, MEMORY + 0x6400, MEMORY + 0x8000
# Quadrants of the 16x16 texture, top left, top right, bottom left, bottom right.
QUADRANTS = [(255, 0, 0, 128), (0, 255, 0, 128), (0, 0, 255, 128), (255, 255, 0, 128)]


def texture_header(
    address, width, height, block_height_log2, swizzle, kind=s.TEX_2D, layers=1, fmt=0x08, types=(s.UNORM,) * 4
):
    """A version 3 (block-linear) header of a texture, A8B8G8R8 UNORM and 2D unless told otherwise."""
    fields = {
        (6, 0): fmt, (9, 7): types[0], (12, 10): types[1], (15, 13): types[2], (18, 16): types[3],
        (21, 19): swizzle[0], (24, 22): swizzle[1], (27, 25): swizzle[2], (30, 28): swizzle[3],
        (63, 41): address >> 9 & 0x7FFFFF, (79, 64): address >> 32, (87, 85): s.HEADER_BLOCKLINEAR,
        (101, 99): block_height_log2, (143, 128): width - 1, (154, 151): kind, (175, 160): height - 1,
        (189, 176): layers - 1, (191, 191): 1,
    }  # fmt: skip
    return bits(fields)


def texture_memory():
    """quad_memory with texture coordinates in attribute 1, a pixel program sampling the texture whose
    handle is at c[2][0x20], TIC entry 3 and TSC entry 5 (nearest filtering, clamped) in their pools,
    and the 16x16 texture, swizzled into blocks two GOBs high."""
    memory, read = quad_memory(0x9000)

    def put(address, data):
        memory[address - MEMORY : address - MEMORY + len(data)] = data

    pixel = [ipa(4, 0x80), ipa(5, 0x84), tex("TEX", 0, 4, 5, 2, 0x20), exit_(), bra_self(4)]
    put(PIXEL_PROGRAM, pixel_header({0: 0xAA}, 0xF, 0) + program(*pixel))
    corners = [(-0.5, -0.5, 0.0, 0.0), (0.5, -0.5, 1.0, 0.0), (0.5, 0.5, 1.0, 1.0), (-0.5, 0.5, 0.0, 1.0)]
    put(VERTICES, b"".join(struct.pack("<8f", x, y, 0.0, 1.0, u, v, 0.0, 1.0) for x, y, u, v in corners))
    swizzle = (s.SOURCE_B, s.SOURCE_G, s.SOURCE_R, s.SOURCE_ONE_FLOAT)
    header = texture_header(TEXEL, 16, 16, 1, swizzle)
    put(TIC + 32 * 3, header)
    put(TSC + 32 * 5, struct.pack("<8I", 2 | 2 << 3 | 2 << 6, 1 | 1 << 4 | 1 << 6, 0, 0, 0, 0, 0, 0))
    put(CBUF + 0x20, struct.pack("<I", 3 | 5 << 20))
    linear = b"".join(bytes(QUADRANTS[(y >= 8) * 2 + (x >= 8)]) for y in range(16) for x in range(16))
    put(TEXEL, s.swizzle(linear, s.TextureHeader.parse(header).desc()))
    return memory, read


def texture_state():
    return [
        write(THREE_D, gpuvk.TIC_POOL, TIC >> 32, TIC & 0xFFFFFFFF, 7),
        write(THREE_D, gpuvk.TSC_POOL, TSC >> 32, TSC & 0xFFFFFFFF, 7),
        write(THREE_D, gpu.SET_CONSTANT_BUFFER_SELECTOR_A, 0x100, CBUF >> 32, CBUF & 0xFFFFFFFF),
        write(THREE_D, gpu.BIND_GROUP_CONSTANT_BUFFER + 32 * 4, 1 | 2 << 4),  # pixel programs, bank 2
    ]


def black_clear():
    return [
        target(64, 32),
        write(THREE_D, gpu.SET_COLOR_CLEAR_VALUE, *_floats(0.0, 0.0, 0.0, 1.0)),
        write(THREE_D, gpu.CLEAR_SURFACE, 0x3C),
    ]


def test_a_block_linear_texture_is_sampled_through_its_header_and_sampler(drawer, tmp_path):
    memory, read = texture_memory()
    backend = gpuvk.VulkanBackend(drawer, frames_dir=tmp_path, max_frames=2, frame_step=1, read=read)
    executor = run(backend, *black_clear(), *quad_state(), *texture_state(), *indexed_quad())
    assert backend.counts == {"clears": 1, "draws": 1}, backend.summary()
    assert backend.shader_counts["pixel programs translated, sampling textures"] == 1
    executor.present(1, 64, 32, [gpuvk.window_image(ADDRESS, 64, 32)])
    # The swizzle swaps red and blue and makes alpha one; each texel covers 2x1 pixels.
    seen = [bytes((c[2], c[1], c[0], 255)) for c in QUADRANTS]
    black = bytes((0, 0, 0, 255))
    top = black * 16 + seen[0] * 16 + seen[1] * 16 + black * 16
    bottom = black * 16 + seen[2] * 16 + seen[3] * 16 + black * 16
    rows = [black * 64] * 8 + [top] * 8 + [bottom] * 8 + [black * 64] * 8
    assert (tmp_path / "frame-0001.png").read_bytes() == png.encode(64, 32, b"".join(rows))
    uploads = lambda: sum(n for k, n in backend.texture_counts.items() if k.startswith("uploads"))  # noqa: E731
    assert uploads() == 1

    # Drawn again unchanged, the upload is reused; after the CPU rewrites it, it is uploaded again.
    run(backend, *black_clear(), *quad_state(), *texture_state(), *indexed_quad())
    assert uploads() == 1
    memory[TEXEL - MEMORY : TEXEL - MEMORY + 4] = bytes(4)
    executor.present(2, 64, 32, [gpuvk.window_image(ADDRESS, 64, 32)])
    run(backend, *black_clear(), *quad_state(), *texture_state(), *indexed_quad())
    assert uploads() == 2 and backend.counts["draws"] == 3


@pytest.mark.parametrize("dim", ["3D", "2D"])
def test_a_3d_texture_one_slice_deep_is_sampled_in_3d_or_as_its_slice(drawer, tmp_path, dim):
    """A 3D texture header of depth one makes a 3D image, so a program sampling it in 3D draws; a
    program sampling it in 2D samples its one slice."""
    memory, read = texture_memory()
    if dim == "3D":
        pixel = [ipa(4, 0x80), ipa(5, 0x84), ipa(6, 0x88), tex("TEX", 0, 4, 6, 2, 0x20, "3D", mods=("LZ",))]
        code = pixel_header({0: 0xAA}, 0xF, 0) + program(*pixel, exit_(), bra_self(5))
        memory[PIXEL_PROGRAM - MEMORY : PIXEL_PROGRAM - MEMORY + len(code)] = code
    header = texture_header(TEXEL, 1, 1, 0, (s.SOURCE_R, s.SOURCE_G, s.SOURCE_B, s.SOURCE_A), s.TEX_3D)
    memory[TIC + 32 * 3 - MEMORY : TIC + 32 * 4 - MEMORY] = header
    desc = s.TextureHeader.parse(header).desc()
    assert (desc.width, desc.height, desc.depth, desc.is_3d) == (1, 1, 1, True)
    colour = bytes((10, 200, 30, 255))
    texels = s.swizzle(colour, desc)
    memory[TEXEL - MEMORY : TEXEL - MEMORY + len(texels)] = texels
    backend = gpuvk.VulkanBackend(drawer, frames_dir=tmp_path, max_frames=2, frame_step=1, read=read)
    executor = run(backend, *black_clear(), *quad_state(), *texture_state(), *indexed_quad())
    assert backend.counts == {"clears": 1, "draws": 1}, backend.summary()
    executor.present(1, 64, 32, [gpuvk.window_image(ADDRESS, 64, 32)])
    black = bytes((0, 0, 0, 255))
    row = black * 16 + colour * 32 + black * 16
    rows = [black * 64] * 8 + [row] * 16 + [black * 64] * 8
    assert (tmp_path / "frame-0001.png").read_bytes() == png.encode(64, 32, b"".join(rows))


ARRAY_PROGRAMS = {
    # The layer comes before the coordinates, except in TXD, where it follows them (with zero derivatives).
    "TEX": lambda layer: [mov_imm(4, layer), ipa(5, 0x80), ipa(6, 0x84), tex("TEX", 0, 4, 6, 2, 0x20, "ARRAY_2D")],
    "TLD": lambda layer: [
        mov_imm(4, layer), mov_imm(5, 0), mov_imm(6, 0), tex("TLD", 0, 4, 6, 2, 0x20, "ARRAY_2D", mods=("LZ",)),
    ],
    "TXD": lambda layer: [
        ipa(4, 0x80), ipa(5, 0x84), mov_imm(6, layer), *(mov_imm(r, 0) for r in range(8, 12)),
        tex("TXD", 0, 4, 8, 2, 0x20, "ARRAY_2D"),
    ],
}  # fmt: skip


@pytest.mark.parametrize(("name", "layer"), [("TEX", 2), ("TLD", 1), ("TXD", 2)])
def test_a_2d_array_texture_is_sampled_at_the_layer_the_program_names(drawer, tmp_path, name, layer):
    """A 2D array header of three layers, one colour each, makes a view of every layer, and the
    program's layer register picks the colour."""
    memory, read = texture_memory()
    pixel = ARRAY_PROGRAMS[name](layer)
    code = pixel_header({0: 0xAA}, 0xF, 0) + program(*pixel, exit_(), bra_self(len(pixel) + 1))
    memory[PIXEL_PROGRAM - MEMORY : PIXEL_PROGRAM - MEMORY + len(code)] = code
    rgba = (s.SOURCE_R, s.SOURCE_G, s.SOURCE_B, s.SOURCE_A)
    header = texture_header(TEXEL, 1, 1, 0, rgba, s.TEX_2D_ARRAY, layers=3)
    memory[TIC + 32 * 3 - MEMORY : TIC + 32 * 4 - MEMORY] = header
    desc = s.TextureHeader.parse(header).desc()
    assert (desc.width, desc.height, desc.layers, desc.is_3d) == (1, 1, 3, False)
    colours = [bytes((10, 200, 30, 255)), bytes((200, 10, 30, 255)), bytes((30, 10, 200, 255))]
    texels = s.swizzle(b"".join(colours), desc)
    memory[TEXEL - MEMORY : TEXEL - MEMORY + len(texels)] = texels
    backend = gpuvk.VulkanBackend(drawer, frames_dir=tmp_path, max_frames=2, frame_step=1, read=read)
    executor = run(backend, *black_clear(), *quad_state(), *texture_state(), *indexed_quad())
    assert backend.counts == {"clears": 1, "draws": 1}, backend.summary()
    executor.present(1, 64, 32, [gpuvk.window_image(ADDRESS, 64, 32)])
    black = bytes((0, 0, 0, 255))
    row = black * 16 + colours[layer] * 32 + black * 16
    rows = [black * 64] * 8 + [row] * 16 + [black * 64] * 8
    assert (tmp_path / "frame-0001.png").read_bytes() == png.encode(64, 32, b"".join(rows))


def test_a_rendered_surface_is_sampled_and_noted_only_when_its_size_or_format_differs(drawer, tmp_path):
    """The texture header names a colour target that a clear has filled. A target format and the
    texture format of the same texels have different names, which is no difference."""
    source = ADDRESS + 0x100_0000
    memory, read = texture_memory()
    swizzle = (s.SOURCE_R, s.SOURCE_G, s.SOURCE_B, s.SOURCE_A)
    green_clear = [
        write(THREE_D, gpu.SET_COLOR_TARGET_A, source >> 32, source & 0xFFFFFFFF, 64, 32, A8B8G8R8, 0),
        write(THREE_D, gpu.SET_COLOR_CLEAR_VALUE, *_floats(0.0, 1.0, 0.0, 1.0)),
        write(THREE_D, gpu.CLEAR_SURFACE, 0x3C),
    ]
    note = "a rendered surface sampled with another size or format: its image is used as it is"
    for width, noted in ((64, False), (32, True)):
        header = texture_header(source, width, 32, 0, swizzle)
        memory[TIC + 32 * 3 - MEMORY : TIC + 32 * 4 - MEMORY] = header
        backend = gpuvk.VulkanBackend(drawer, frames_dir=tmp_path / str(width), max_frames=1, read=read)
        executor = run(backend, *green_clear, *black_clear(), *quad_state(), *texture_state(), *indexed_quad())
        assert backend.counts == {"clears": 2, "draws": 1}, backend.summary()
        assert backend.texture_counts == {"rendered surfaces sampled": 1}
        assert (note in backend.notes) == noted
        executor.present(1, 64, 32, [gpuvk.window_image(ADDRESS, 64, 32)])
        black, green = bytes((0, 0, 0, 255)), bytes((0, 255, 0, 255))
        rows = [black * 64] * 8 + [black * 16 + green * 32 + black * 16] * 16 + [black * 64] * 8
        assert (tmp_path / str(width) / "frame-0001.png").read_bytes() == png.encode(64, 32, b"".join(rows))


def stencil_program(lane=0):
    """A pixel program that samples the texture whose handle is at c[2][0x20] and writes the unsigned
    integer in `lane` over 255, and alpha one."""
    one_255 = struct.unpack("<I", struct.pack("<f", 1 / 255))[0]
    return [
        ipa(4, 0x80),
        ipa(5, 0x84),
        tex("TEX", 0, 4, 5, 2, 0x20),
        (f"I2FP.F32.U32 R{lane}, R{lane}", 0x245, {16: lane, 32: lane, 75: 2, 84: 2}),
        (f"FMUL R{lane}, R{lane}, 0.0039215688593685626984", 0x820, {16: lane, 24: lane, 32: one_255, 84: 4}),
        ("I2FP.F32.U32 R3, R3", 0x245, {16: 3, 32: 3, 75: 2, 84: 2}),
        exit_(),
        bra_self(7),
    ]


STENCIL_PROGRAM = stencil_program()


@pytest.mark.parametrize(
    ("lane", "compare", "border"),
    [(0, False, False), (0, True, False), (0, False, True), (1, False, False)],
    ids=["x", "x-compare", "x-border", "y"],
)
def test_the_stencil_of_a_depth_stencil_surface_is_sampled_as_an_unsigned_integer(
    drawer, tmp_path, monkeypatch, lane, compare, border
):
    """A header of the D32 float and S8 layout whose swizzle names its UINT component, in any lane,
    samples the stencil a clear wrote, as an integer the program converts to a colour. A sampler
    that compares changes nothing: the program's sample doesn't compare. The border colour of a
    stencil view is integers, as the sampler's border words are then."""
    renderer = drawer
    if not renderer.gpu.format_features(s.VK_D32_SFLOAT_S8_UINT):
        pytest.skip(f"{renderer.gpu.name} has no D32_SFLOAT_S8_UINT")
    source = ADDRESS + 0x100_0000
    memory, read = texture_memory()
    pixel = pixel_header({0: 0xAA}, 0xF, 0) + program(*stencil_program(lane))
    memory[PIXEL_PROGRAM - MEMORY : PIXEL_PROGRAM - MEMORY + len(pixel)] = pixel
    swizzle = [s.SOURCE_ZERO, s.SOURCE_ZERO, s.SOURCE_ZERO, s.SOURCE_ONE_INT]
    swizzle[lane] = s.SOURCE_G
    types = (s.FLOAT, s.UINT, s.UNORM, s.UNORM)
    if compare:  # a depth comparison that never passes
        memory[TSC + 32 * 5 - MEMORY : TSC + 32 * 5 + 4 - MEMORY] = struct.pack("<I", 2 | 2 << 3 | 2 << 6 | 1 << 9)
    if border:  # clamped to a border of integer opaque white
        memory[TSC + 32 * 5 - MEMORY : TSC + 32 * 5 + 4 - MEMORY] = struct.pack("<I", 3 | 3 << 3 | 3 << 6)
        memory[TSC + 32 * 5 + 16 - MEMORY : TSC + 32 * 5 + 32 - MEMORY] = struct.pack("<4I", 1, 1, 1, 1)
    header = texture_header(source, 64, 32, 0, swizzle, fmt=0x05, types=types)
    memory[TIC + 32 * 3 - MEMORY : TIC + 32 * 4 - MEMORY] = header
    stencil_clear = [
        write(THREE_D, gpu.SET_ZT_A, source >> 32, source & 0xFFFFFFFF, 0x19, 0),  # ZF32_X24S8
        write(THREE_D, surfaces.ZT_SIZE_A, 64, 32, 1 << 16),
        write(THREE_D, gpu.SET_STENCIL_CLEAR_VALUE, 0x80),
        write(THREE_D, gpu.CLEAR_SURFACE, 0x2),
    ]
    backend = gpuvk.VulkanBackend(renderer, frames_dir=tmp_path, max_frames=1, read=read)
    bound, texture_bindings = [], backend.texture_bindings
    monkeypatch.setattr(
        backend, "texture_bindings", lambda *args: bound.append(found := texture_bindings(*args)) or found
    )
    executor = run(backend, *stencil_clear, *black_clear(), *quad_state(), *texture_state(), *indexed_quad())
    assert backend.counts == {"clears": 2, "draws": 1}, backend.summary()
    [(_, how, _, _, stencil)] = bound[0].values()
    assert stencil and how.compare is None
    assert how.border == (vkdraw.BORDER_INT_OPAQUE_WHITE if border else vkdraw.BORDER_INT_TRANSPARENT_BLACK)
    assert backend.texture_counts == {"rendered surfaces sampled": 1}
    assert backend.shader_counts["pixel programs translated, sampling textures, integer texture variant"] == 1
    executor.present(1, 64, 32, [gpuvk.window_image(ADDRESS, 64, 32)])
    black, inside = bytes((0, 0, 0, 255)), bytearray((0, 0, 0, 255))
    inside[lane] = 0x80
    rows = [black * 64] * 8 + [black * 16 + inside * 32 + black * 16] * 16 + [black * 64] * 8
    assert (tmp_path / "frame-0001.png").read_bytes() == png.encode(64, 32, b"".join(rows))


Z24S8_WORD, S8Z24_WORD = 0x3F1234 << 8 | 0x80, 0x80 << 24 | 0x3F1234  # depth 0x3F1234, stencil 0x80


D24_CASES = {  # format, word, types of R and G, swizzle, colour
    "z24s8-stencil": (0x29, Z24S8_WORD, (s.UINT, s.UNORM), (s.SOURCE_R, 0, 0, s.SOURCE_ONE_INT), (0x80, 0, 0)),
    "z24s8-depth": (0x29, Z24S8_WORD, (s.UINT, s.UNORM), (s.SOURCE_G,) * 3 + (s.SOURCE_ONE_FLOAT,), (0x3F,) * 3),
    "s8z24-depth-then-stencil": (0x2B, S8Z24_WORD, (s.UNORM, s.UINT), (s.SOURCE_R, s.SOURCE_G, 0, s.SOURCE_ONE_FLOAT),
                                 (0x3F, 0, 0)),
    "s8z24-stencil-then-depth": (0x2B, S8Z24_WORD, (s.UNORM, s.UINT), (s.SOURCE_G, s.SOURCE_R, 0, s.SOURCE_ONE_FLOAT),
                                 (0, 0x3F, 0)),
}  # fmt: skip


@pytest.mark.parametrize(("fmt", "word", "types", "swizzle", "colour"), D24_CASES.values(), ids=D24_CASES.keys())
def test_a_depth_stencil_texture_in_guest_memory_samples_the_aspect_its_swizzle_names(
    drawer, tmp_path, fmt, word, types, swizzle, colour
):
    """Z24S8 keeps the stencil in the low byte of each word and the depth in the 24 bits above it,
    the other way round from S8Z24 and D24_UNORM_S8_UINT. A header whose swizzle names the stencil
    (the UINT component) and not the depth samples the stencil, as an integer; one that names the
    depth samples it, and reads zero in the lanes that name the stencil."""
    renderer = drawer
    if not renderer.gpu.format_features(s.VK_D24_UNORM_S8_UINT):
        pytest.skip(f"{renderer.gpu.name} has no D24_UNORM_S8_UINT")
    memory, read = texture_memory()
    if swizzle[3] == s.SOURCE_ONE_INT:  # the stencil: texture_memory's program would write its bits
        pixel = pixel_header({0: 0xAA}, 0xF, 0) + program(*stencil_program())
        memory[PIXEL_PROGRAM - MEMORY : PIXEL_PROGRAM - MEMORY + len(pixel)] = pixel
    header = texture_header(TEXEL, 16, 16, 1, swizzle, fmt=fmt, types=(*types, s.UNORM, s.UNORM))
    memory[TIC + 32 * 3 - MEMORY : TIC + 32 * 4 - MEMORY] = header
    texels = s.swizzle(struct.pack("<I", word) * 256, s.TextureHeader.parse(header).desc())
    memory[TEXEL - MEMORY : TEXEL - MEMORY + len(texels)] = texels
    backend = gpuvk.VulkanBackend(renderer, frames_dir=tmp_path, max_frames=1, read=read)
    executor = run(backend, *black_clear(), *quad_state(), *texture_state(), *indexed_quad())
    assert backend.counts == {"clears": 1, "draws": 1}, backend.summary()
    executor.present(1, 64, 32, [gpuvk.window_image(ADDRESS, 64, 32)])
    black, inside = bytes((0, 0, 0, 255)), bytes((*colour, 255))
    rows = [black * 64] * 8 + [black * 16 + inside * 32 + black * 16] * 16 + [black * 64] * 8
    assert (tmp_path / "frame-0001.png").read_bytes() == png.encode(64, 32, b"".join(rows))


def test_a_texture_read_in_the_other_d24_byte_order_is_uploaded_again(renderer):
    """Z24S8 and S8Z24 headers of the same memory give the same image, which holds the bytes of the
    header uploaded last, in its byte order: a bind of the other uploads them again."""
    if not renderer.gpu.format_features(s.VK_D24_UNORM_S8_UINT):
        pytest.skip(f"{renderer.gpu.name} has no D24_UNORM_S8_UINT")
    _, read = texture_memory()
    backend = gpuvk.VulkanBackend(renderer, read=read)
    binding = translate.Binding(1, "texture", bank=2, offset=0x20, dim="2D")
    z24s8 = texture_header(TEXEL, 16, 16, 1, (s.SOURCE_G,) * 3 + (s.SOURCE_ONE_FLOAT,), fmt=0x29,
                           types=(s.UINT, s.UNORM, s.UNORM, s.UNORM))  # fmt: skip
    s8z24 = texture_header(TEXEL, 16, 16, 1, (s.SOURCE_R,) * 3 + (s.SOURCE_ONE_FLOAT,), fmt=0x2B,
                           types=(s.UNORM, s.UINT, s.UNORM, s.UNORM))  # fmt: skip
    for raw in (z24s8, s8z24, z24s8, z24s8):
        assert not isinstance(backend._texture(raw, binding), str)
    assert sum(n for text, n in backend.texture_counts.items() if text.startswith("uploads of ")) == 3


def test_a_texture_over_the_size_limit_skips_its_draws_and_is_named_in_the_summary(drawer, monkeypatch):
    """The limit is on the bytes of all the layers and levels. A texture over it is counted with its
    shape and size, so the log shows which limit would let it through."""
    renderer = drawer
    _, read = texture_memory()
    backend = gpuvk.VulkanBackend(renderer, read=read)
    monkeypatch.setattr(gpuvk, "MAX_TEXTURE_BYTES", 1)
    run(backend, *black_clear(), *quad_state(), *texture_state(), *indexed_quad())
    assert backend.counts == {"clears": 1, "draws skipped: texture too large": 1}, backend.summary()
    [(text, count)] = backend.texture_counts.items()
    assert text == f"too large: {TEXEL:#x} A8B8G8R8_UNORM 16x16x1 layers 1 levels 1 of 1024 bytes" and count == 1
    assert text in backend.summary()
    monkeypatch.undo()
    run(backend, *black_clear(), *quad_state(), *texture_state(), *indexed_quad())
    assert backend.counts["draws"] == 1, backend.summary()

    # The limit itself holds an array of a dozen uncompressed 2048x2048 layers, and not a hundred.
    swizzle = (s.SOURCE_R, s.SOURCE_G, s.SOURCE_B, s.SOURCE_A)
    size = lambda layers: s.surface_size(  # noqa: E731
        s.TextureHeader.parse(texture_header(TEXEL, 2048, 2048, 4, swizzle, s.TEX_2D_ARRAY, layers)).desc()
    )
    assert size(12) >= 12 * 2048 * 2048 * 4
    assert size(12) <= gpuvk.MAX_TEXTURE_BYTES < size(100)


def test_a_draw_whose_texture_pool_is_not_set_is_skipped(renderer):
    memory, read = texture_memory()
    backend = gpuvk.VulkanBackend(renderer, read=read)
    run(backend, *black_clear(), *quad_state(), *texture_state()[2:], *indexed_quad())
    assert backend.counts["draws skipped: texture outside its pool"] == 1


def test_the_trace_gives_the_state_of_a_draw_skipped(renderer, tmp_path, monkeypatch):
    monkeypatch.setenv("SIICL_GPU_TRACE", str(tmp_path))
    memory, read = texture_memory()
    backend = gpuvk.VulkanBackend(renderer, read=read)
    run(backend, *black_clear(), *quad_state(), *texture_state()[2:], *indexed_quad())
    backend.trace.close()
    assert (tmp_path / "trace.log").read_text(encoding="utf-8").splitlines()[1:] == [
        "000002 f1 draws skipped: texture outside its pool count 6 x1",
        f"       colors ['{ADDRESS:#x} A8B8G8R8 64x32 at {ADDRESS:#x}'] depth None "
        "viewport (0.0, 0.0, 64.0, 32.0, 0.0, 1.0) scissor (0, 0, 64, 32) "
        f"programs [('vertex', '{VERTEX_PROGRAM:#x}'), ('pixel', '{PIXEL_PROGRAM:#x}')]",
    ]


def test_lines_before_the_first_present_traced_are_numbered_all_the_same(tmp_path, monkeypatch):
    """The lines before SIICL_GPU_TRACE_FROM's present aren't written but are numbered, copies and
    dispatches as well, so that a line has the same number whichever present the log starts at."""
    monkeypatch.setenv("SIICL_GPU_TRACE", str(tmp_path))
    logs = []
    for start in ("1", "2"):
        monkeypatch.setenv("SIICL_GPU_TRACE_FROM", start)
        backend = gpuvk.VulkanBackend(object(), read=lambda address, size: None)
        backend.copy_launched(0x1000, 0x2000, 4, 1, 0x181)
        backend.dispatch(gpu.Dispatch(0x3000, ()))  # a QMD in memory, not mapped
        backend.trace.presented("1")
        backend.copy_launched(0x1000, 0x2000, 4, 1, 0x181)
        backend.trace.close()
        logs.append((tmp_path / "trace.log").read_text(encoding="utf-8").splitlines())
    assert [line.split(" f")[0] for line in logs[0]] == ["000001", "000002", "000003", "000004"]
    assert logs[1] == logs[0][3:]


def test_a_trace_that_cannot_write_stops_without_stopping_the_gpu(tmp_path, monkeypatch):
    """A full disk under the trace: it stops writing and says why once, and copies and dispatches go
    on as without it."""
    monkeypatch.setenv("SIICL_GPU_TRACE", str(tmp_path))

    class Full:
        def write(self, text):
            raise OSError(28, "No space left on device")

        def flush(self):
            raise OSError(28, "No space left on device")

        def close(self):
            pass

    backend = gpuvk.VulkanBackend(object(), read=lambda address, size: None)
    log, backend.trace.log = backend.trace.log, Full()
    backend.copy_launched(0x1000, 0x2000, 4, 1, 0x181)
    backend.dispatch(gpu.Dispatch(0x3000, ()))
    backend.trace.presented("1")
    backend.copy_launched(0x1000, 0x2000, 4, 1, 0x181)
    backend.trace.close()
    log.close()
    assert backend.counts == {"dispatches not carried out: QMD in memory": 1}
    assert {text: n for text, n in backend.notes.items() if "trace" in text} == {
        "the GPU trace stopped: [Errno 28] No space left on device": 1
    }


def test_the_trace_gives_the_bindings_a_dispatch_read_before_it_wrote(renderer, tmp_path, monkeypatch):
    """A launch whose constant buffer is in the surface it stores to: the trace names the texture
    header the handle named when the launch read it, not the texels stored over the handle."""
    monkeypatch.setenv("SIICL_GPU_TRACE", str(tmp_path))
    memory, read, put = store_texels_memory()
    put(LUT + 0x20, struct.pack("<I", 2))
    words = qmd_words(COMPUTE_PROGRAM, (2, 1, 1), (2, 4, 4), 0, 16, {0: (LUT, 0x100), 3: (CONSTANTS, 0x10)})
    backend = gpuvk.VulkanBackend(renderer, read=read, write=put)
    run(backend, *inline_launch(words))
    assert backend.counts["dispatches carried out"] == 1, backend.counts
    assert memory[LUT + 0x20 - MEMORY : LUT + 0x24 - MEMORY] != struct.pack("<I", 2)  # stored over
    backend.trace.close()
    lines = (tmp_path / "trace.log").read_text(encoding="utf-8").splitlines()
    assert any(line.startswith("       image c[0][0x20] 3D channels 4: tic 2 ") for line in lines), lines


def test_a_dispatch_the_trace_cannot_describe_keeps_its_line(renderer, tmp_path, monkeypatch):
    """Its line says why there is nothing more, so the lines after it keep the numbers they have
    whichever present the log starts at."""
    monkeypatch.setenv("SIICL_GPU_TRACE", str(tmp_path))
    memory, read, put = store_texels_memory()
    backend = gpuvk.VulkanBackend(renderer, read=read, write=put)

    def fail(code):
        raise ValueError("summary failed")

    monkeypatch.setattr(backend, "_program_summary", fail)
    run(backend, *inline_launch(STORE_TEXELS_QMD))
    backend.copy_launched(0x1000, 0x2000, 4, 1, 0x181)
    backend.trace.close()
    assert backend.counts["dispatches carried out"] == 1, backend.counts
    lines = (tmp_path / "trace.log").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "000001 f1 dispatch: dispatches carried out, not described: summary failed", lines
    assert lines[1].startswith("000002 f1 copy "), lines


def test_the_summary_says_when_the_end_of_the_trace_cannot_be_written(tmp_path, monkeypatch):
    monkeypatch.setenv("SIICL_GPU_TRACE", str(tmp_path))

    class Buffered:
        def write(self, text):
            pass

        def flush(self):
            raise OSError(28, "No space left on device")

        def close(self):
            self.flush()

    backend = gpuvk.VulkanBackend(object(), read=lambda address, size: None)
    log, backend.trace.log = backend.trace.log, Buffered()
    backend.copy_launched(0x1000, 0x2000, 4, 1, 0x181)  # a line after the last present
    assert "vulkan note (1x): the GPU trace stopped: [Errno 28] No space left on device" in backend.summary()
    backend.trace.close()
    log.close()


def test_the_trace_says_when_a_texture_handle_is_not_read(tmp_path, monkeypatch):
    """A dispatch whose program samples a texture through a constant buffer the QMD doesn't bind:
    the trace says the handle is not read, rather than naming the texture header at index 0."""
    monkeypatch.setenv("SIICL_GPU_TRACE", str(tmp_path))
    memory, read = guest(0x4000)
    code = upscale_program(SAMPLE, STORE_2D)
    memory[COMPUTE_PROGRAM - MEMORY : COMPUTE_PROGRAM - MEMORY + len(code)] = code
    memory[PARAMS + 0x20 - MEMORY : PARAMS + 0x24 - MEMORY] = struct.pack("<I", 2)
    words = qmd_words(COMPUTE_PROGRAM, (1, 1, 1), (8, 4, 1), 0, 16, {0: (PARAMS, 0x100)})  # no bank 2
    regs = {gpuvk.TIC_POOL: LUT_TIC >> 32, gpuvk.TIC_POOL + 4: LUT_TIC & 0xFFFF_FFFF, gpuvk.TIC_POOL + 8: 7}
    backend = gpuvk.VulkanBackend(object(), read=read)
    backend.dispatch(gpu.Dispatch(PARAMS, tuple(words), inline=True, regs=regs))
    backend.trace.close()
    lines = (tmp_path / "trace.log").read_text(encoding="utf-8").splitlines()
    assert "       texture c[2][0x20] 2D: handle not read: constant buffer 2 not bound" in lines, lines
    assert "       image c[0][0x20] 2D channels 4: tic 2: texture format 0x0/0 unknown" in lines, lines


def test_the_trace_names_the_rendered_surface_a_copy_reads(renderer, tmp_path, monkeypatch):
    """The guest memory of a surface the backend rendered doesn't hold what the GPU drew, so a copy
    from it copies something else: the trace says which rendered surface a copy's ends are in."""
    monkeypatch.setenv("SIICL_GPU_TRACE", str(tmp_path))
    backend = gpuvk.VulkanBackend(renderer)
    source, destination, pitch_copy = ADDRESS + 0x100, ADDRESS + 0x100_0000, 1 | 1 << 7 | 1 << 8
    run(
        backend,
        *black_clear(),
        [header(INCREASING, 2, 0, 1), gpucopy.COPY],
        write(2, gpucopy.OFFSET_IN_UPPER, source >> 32, source & 0xFFFF_FFFF),
        write(2, gpucopy.COPY_OFFSET_OUT_UPPER, destination >> 32, destination & 0xFFFF_FFFF),
        write(2, gpucopy.COPY_LINE_LENGTH_IN, 64),
        write(2, gpucopy.COPY_LAUNCH_DMA, pitch_copy),
    )
    backend.trace.close()
    assert (tmp_path / "trace.log").read_text(encoding="utf-8").splitlines()[1:] == [
        f"000002 f1 copy {source:#x} -> {destination:#x} length 64 lines 1 launch {pitch_copy:#x}: "
        f"from {source:#x} in rendered {ADDRESS:#x} A8B8G8R8 64x32, to {destination:#x}"
    ]


def test_guest_transfers_follow_every_page_between_their_ends():
    """GPU pages 0x10000-0x12fff map to CPU 0x80000, 0x90000 and 0x82000: the ends of a transfer over
    all three look contiguous, and the middle page is somewhere else."""
    pages = {0x10000: 0x80000, 0x11000: 0x90000, 0x12000: 0x82000}
    memory = {cpu + i: (cpu >> 12) + i & 0xFF for cpu in (0x80000, 0x81000, 0x82000, 0x90000) for i in range(0x1000)}

    def resolve(address):
        cpu = pages.get(address & ~0xFFF)
        return None if cpu is None else cpu + (address & 0xFFF)

    def read(address, n):
        return bytes(memory[address + i] for i in range(n))

    def write(address, data):
        for i, b in enumerate(bytes(data)):
            memory[address + i] = b

    backend = gpuvk.VulkanBackend(object(), resolve=resolve, read=read, write=write)
    expected = read(0x80800, 0x800) + read(0x90000, 0x1000) + read(0x82000, 0x800)
    assert backend._read_gpu(0x10800, 0x2000) == expected
    assert backend._write_gpu(0x10FFE, b"abcd")
    assert read(0x80FFE, 2) == b"ab" and read(0x90000, 2) == b"cd" and read(0x81000, 2) != b"cd"

    # By mapping ranges: one read for each piece that is contiguous in CPU memory.
    reads = []
    extents = {0x10000: (0x80000, 0x1000), 0x11000: (0x90000, 0x1000), 0x12000: (0x82000, 0x1000)}

    def extent(address):
        found = extents.get(address & ~0xFFF)
        return None if found is None else (found[0] + (address & 0xFFF), found[1] - (address & 0xFFF))

    backend = gpuvk.VulkanBackend(
        object(), resolve=resolve, extent=extent, read=lambda a, n: reads.append((a, n)) or read(a, n), write=write
    )
    expected = read(0x80800, 0x800) + read(0x90000, 0x1000) + read(0x82000, 0x800)
    reads.clear()
    assert backend._read_gpu(0x10800, 0x2000) == expected
    assert reads == [(0x80800, 0x800), (0x90000, 0x1000), (0x82000, 0x800)]

    del pages[0x11000]  # the middle page unmapped: nothing is read or written
    backend = gpuvk.VulkanBackend(object(), resolve=resolve, read=read, write=write)
    before = dict(memory)
    assert backend._read_gpu(0x10800, 0x2000) is None
    assert not backend._write_gpu(0x10800, bytes(0x2000))
    assert memory == before


def test_a_storage_surface_too_large_is_refused_before_its_bytes_are_read():
    fields = {
        (6, 0): 0x03, (9, 7): s.FLOAT, (12, 10): s.FLOAT, (15, 13): s.FLOAT, (18, 16): s.FLOAT,
        (21, 19): s.SOURCE_R, (24, 22): s.SOURCE_G, (27, 25): s.SOURCE_B, (30, 28): s.SOURCE_A,
        (63, 41): LUT >> 9 & 0x7FFFFF, (79, 64): LUT >> 32, (87, 85): s.HEADER_BLOCKLINEAR,
        (143, 128): 4095, (154, 151): s.TEX_2D, (175, 160): 4095, (189, 176): 0, (191, 191): 1,
    }  # fmt: skip
    header = bits(fields)
    assert s.TextureHeader.parse(header).desc().width == 4096
    reads = []

    def read(address, n):
        reads.append(n)
        return header if address == LUT_TIC else bytes(n)

    backend = gpuvk.VulkanBackend(object(), read=read)
    binding = translate.Binding(1, "surface", handle=(0, 2), dim="2D", channels=4)
    assert backend._storage(LUT_TIC, binding) == "surface too large"
    assert reads == [32]  # the header only

    # 16 texels by 4096 rows is few words, but the pitch makes them 8 GiB of guest memory.
    fields = {
        **fields, (87, 85): s.HEADER_PITCH, (63, 37): LUT >> 5 & 0x7FFFFFF, (111, 96): 0xFFFF, (143, 128): 15,
    }  # fmt: skip
    header = bits(fields)
    assert s.TextureHeader.parse(header).desc().pitch == 0xFFFF << 5
    reads.clear()
    assert backend._storage(LUT_TIC, binding) == "surface too large"
    assert reads == [32]


@pytest.mark.parametrize("dim", ["2D", "2D_ARRAY"])
def test_a_storage_surface_is_read_only_as_far_as_the_program_sees_it(dim):
    """A 16x16 array of 16 layers with 4 levels: an image bound as 2D sees level 0 of layer 0, an
    array image level 0 of every layer. The levels after the last layer's level 0 are not read."""
    fields = {
        (6, 0): 0x03, (9, 7): s.FLOAT, (12, 10): s.FLOAT, (15, 13): s.FLOAT, (18, 16): s.FLOAT,
        (21, 19): s.SOURCE_R, (24, 22): s.SOURCE_G, (27, 25): s.SOURCE_B, (30, 28): s.SOURCE_A,
        (63, 41): LUT >> 9 & 0x7FFFFF, (79, 64): LUT >> 32, (87, 85): s.HEADER_BLOCKLINEAR, (127, 124): 3,
        (143, 128): 15, (154, 151): s.TEX_2D_ARRAY, (175, 160): 15, (189, 176): 15, (191, 191): 1,
    }  # fmt: skip
    header = bits(fields)
    whole = s.TextureHeader.parse(header).desc()
    assert (whole.layers, whole.levels) == (16, 4)
    reads = []

    def read(address, n):
        reads.append(n)
        return header if address == LUT_TIC else bytes(n)

    backend = gpuvk.VulkanBackend(object(), read=read)
    found = backend._storage(LUT_TIC, translate.Binding(1, "surface", handle=(0, 2), dim=dim, channels=4))
    desc, data, linear, surface = found
    level0 = 16 * 16 * 8  # RGBA16F
    expected = s.layer_stride(whole) * 15 + level0 if dim == "2D_ARRAY" else level0
    assert reads == [32, expected] and len(data) == expected < s.surface_size(whole)
    assert desc.layers == (16 if dim == "2D_ARRAY" else 1) and len(linear) == level0 * desc.layers
    assert len(surface.data) == 16 * 16 * 4 * desc.layers


@pytest.mark.parametrize("vk_format", [s.VK_D24_UNORM_S8_UINT, s.VK_D32_SFLOAT_S8_UINT], ids=["D24S8", "D32S8"])
@pytest.mark.parametrize("rect", [None, (1, 1, 2, 2)], ids=["whole", "rect"])
def test_a_depth_or_a_stencil_clear_keeps_the_other_aspect(renderer, vk_format, rect):
    fmt = next(f for f in s.DEPTH_TARGET_FORMATS.values() if f.vk == vk_format)
    if not renderer.gpu.format_features(fmt.vk):
        pytest.skip(f"{renderer.gpu.name} has no {fmt.name}")
    desc = s.SurfaceDesc(0x7_0000_0000 + 0x10_0000 * vk_format + (0x1000 if rect else 0), 4, 4, fmt)
    backend = gpuvk.VulkanBackend(renderer)

    def clear(flags, depth, stencil, rect):
        word = struct.unpack("<I", struct.pack("<f", depth))[0]
        backend.clear(gpu.Clear(flags, (0, 0, 0, 0), word, stencil, 0, desc.address, None, desc, rect))

    def texel(depth, stencil):
        if vk_format == s.VK_D24_UNORM_S8_UINT:
            return struct.pack("<I", stencil << 24 | int(depth * 0xFFFFFF))
        return struct.pack("<fI", depth, stencil)

    clear(3, 0.0, 0x55, None)  # depth and stencil
    clear(1, 1.0, 0xAA, rect)  # the depth only
    clear(2, 0.0, 0x11, rect)  # the stencil only
    assert backend.counts["clears"] == 3
    inside = (1, 1, 2, 2) if rect else (0, 0, 4, 4)
    expected = b"".join(
        texel(1.0, 0x11) if inside[0] <= x < inside[0] + inside[2] and inside[1] <= y < inside[1] + inside[3]
        else texel(0.0, 0x55)
        for y in range(4) for x in range(4)
    )  # fmt: skip
    assert renderer.read_back(desc) == expected


def _words_reference(data, vk_format, channels):  # surface_words as one value at a time
    n, code = gpuvk._STORE_FORMATS[vk_format]
    if code == "e":
        values = array("f", struct.unpack(f"<{len(data) // 2}e", data))
    elif code == "B":
        values = array("f", (b / 255 for b in data))
    else:
        values = array(code, data)
    words = array("I", values.tobytes()) if code != "I" else values
    return [words[i + c] if c < n else 0 for i in range(0, len(words), n) for c in range(channels)]


@pytest.mark.parametrize("vk_format", sorted(gpuvk._STORE_FORMATS))
@pytest.mark.parametrize("channels", [1, 2, 3, 4])
def test_surface_words_and_bytes_keep_the_channels_they_share(vk_format, channels):
    n, code = gpuvk._STORE_FORMATS[vk_format]
    size = {"e": 2, "B": 1}.get(code, 4)
    data = bytes((i * 37 + 11) % 251 for i in range(6 * n * size))
    if code in "ef":  # finite values only: a NaN's bits may change on the way
        data = struct.pack(f"<{6 * n}{code}", *(i / 7 - 2 for i in range(6 * n)))
    words = gpuvk.surface_words(data, vk_format, channels)
    assert words == _words_reference(data, vk_format, channels)
    back = gpuvk.surface_bytes(words, vk_format, channels)
    kept = min(n, channels)
    for t in range(6):  # the shared channels come back; the others are 0
        texel = back[t * n * size : (t + 1) * n * size]
        assert texel[: kept * size] == data[t * n * size : t * n * size + kept * size]
        assert texel[kept * size :] == bytes((n - kept) * size)


def test_surface_words_round_trip_through_half_floats():
    words = [struct.unpack("<I", struct.pack("<f", v))[0] for v in (1.5, -2.0, 1e6, float("inf"))]
    data = gpuvk.surface_bytes(words, s.VK_R16G16B16A16_SFLOAT, 4)
    assert struct.unpack("<4e", data) == (1.5, -2.0, 65504.0, float("inf"))
    assert gpuvk.surface_words(data, s.VK_R16G16B16A16_SFLOAT, 4) == [*words[:2], 0x477FE000, words[3]]


COMPUTE_PROGRAM, PARAMS, CONSTANTS, LUT_TIC, LUT = (
    MEMORY,
    MEMORY + 0x1000,
    MEMORY + 0x1100,
    MEMORY + 0x1200,
    MEMORY + 0x2000,
)


STORE_TEXELS = (
    s2r(8, "SR_CTAID.X"),
    s2r(0, "SR_TID.X"),
    ("IMAD R0, R8, 0x2, R0", 0x824, {16: 0, 24: 8, 32: 2, 64: 0, 73: 1}),
    s2r(1, "SR_TID.Y"),
    s2r(2, "SR_TID.Z"),
    *[(f"I2FP.F32.U32 R{4 + i}, R{i}", 0x245, {16: 4 + i, 32: i, 75: 2, 84: 2}) for i in range(3)],
    ("MOV R7, c[0x3][0x0]", 0xA02, {16: 7, 38: 0, 54: 3, 72: 0xF}),
    ("SUST.P.3D.IGN [R0], R4, 0x0, 0x8", 0xB9B, {24: 0, 32: 4, 40: 8, 61: 5, 72: 15}),
    exit_(),
    bra_self(11),
)  # thread (x, y, z) stores (x, y, z, c[3][0]) at (x, y, z) of the surface whose handle is at c[0][0x20]
STORE_TEXELS_FIELDS = {
    (6, 0): 0x03, (9, 7): s.FLOAT, (12, 10): s.FLOAT, (15, 13): s.FLOAT, (18, 16): s.FLOAT,
    (21, 19): s.SOURCE_R, (24, 22): s.SOURCE_G, (27, 25): s.SOURCE_B, (30, 28): s.SOURCE_A,
    (63, 41): LUT >> 9 & 0x7FFFFF, (79, 64): LUT >> 32, (87, 85): s.HEADER_BLOCKLINEAR,
    (143, 128): 3, (154, 151): s.TEX_3D, (175, 160): 3, (189, 176): 3, (191, 191): 1,
}  # fmt: skip
STORE_TEXELS_QMD = qmd_words(COMPUTE_PROGRAM, (2, 1, 1), (2, 4, 4), 0, 16, {0: (PARAMS, 0x100), 3: (CONSTANTS, 0x10)})


def store_texels_memory(code=STORE_TEXELS):
    """Guest memory for the launch of STORE_TEXELS (or other code at its address), its reader and a writer."""
    memory, read = guest(0x3000)

    def put(address, data):
        memory[address - MEMORY : address - MEMORY + len(data)] = data

    put(COMPUTE_PROGRAM, program(*code))
    put(PARAMS + 0x20, struct.pack("<I", 2))
    put(CONSTANTS, struct.pack("<f", 0.25))
    put(LUT_TIC + 32 * 2, bits(STORE_TEXELS_FIELDS))
    return memory, read, put


def inline_launch(words):
    return [
        write(COMPUTE, gpuvk.TIC_POOL, LUT_TIC >> 32, LUT_TIC & 0xFFFF_FFFF, 7),
        write(COMPUTE, gpu.SET_INLINE_QMD_ADDRESS_A, PARAMS >> 40),
        write(COMPUTE, gpu.SET_INLINE_QMD_ADDRESS_B, PARAMS >> 8 & 0xFFFF_FFFF),
        write(COMPUTE, gpu.LOAD_INLINE_QMD_DATA, *words),
    ]


def stored_texels(memory):
    """The texels STORE_TEXELS's launch left in the surface, and the ones it stores."""
    desc = s.TextureHeader.parse(bits(STORE_TEXELS_FIELDS)).desc()
    linear = s.deswizzle(bytes(memory[LUT - MEMORY :]), desc)
    expected = [v for z in range(4) for y in range(4) for x in range(4) for v in (x, y, z, 0.25)]
    return list(struct.unpack(f"<{4 * 64}e", linear[: 8 * 64])), expected


@pytest.mark.parametrize("traced", [False, True])
def test_an_inline_qmd_launch_writes_a_3d_surface_into_guest_memory(renderer, traced, tmp_path, monkeypatch):
    """A 4x4x4 RGBA16F surface (TIC entry 2) gets (x, y, z, c[3][0]) at each texel from a program
    whose thread (x, y, z) stores there, launched as 2x1x1 blocks of 2x4x4 threads. The trace gives
    the launch, the program and the surface it stores to."""
    if traced:
        monkeypatch.setenv("SIICL_GPU_TRACE", str(tmp_path))
    memory, read, put = store_texels_memory()
    backend = gpuvk.VulkanBackend(renderer, read=read, write=put)
    run(backend, *inline_launch(STORE_TEXELS_QMD))
    assert backend.counts["dispatches carried out"] == 1, backend.counts
    got, expected = stored_texels(memory)
    assert got == expected
    if traced:
        backend.trace.close()
        assert (tmp_path / "trace.log").read_text(encoding="utf-8").splitlines() == [
            f"000001 f1 dispatch: dispatches carried out, QMD at {PARAMS:#x} inline, program {COMPUTE_PROGRAM:#x} "
            f"grid (2, 1, 1) block (2, 4, 4) constant buffers {{0: '256 bytes at {PARAMS:#x}', "
            f"3: '16 bytes at {CONSTANTS:#x}'}}",
            "       12 instructions, 0 not decoded; memory instructions {'SUST': 1}",
            f"       image c[0][0x20] 3D channels 4: tic 2 {LUT:#x} R16_G16_B16_A16_FLOAT 4x4 depth 4 layers 1 "
            "levels 1 type 2, 208/2048 bytes not zero",
        ]


@pytest.mark.parametrize("traced", [False, True])
def test_the_trace_of_a_qmd_in_memory_leaves_later_launches_alone(renderer, traced, tmp_path, monkeypatch):
    """The trace of a launch whose QMD is in memory, which siicl doesn't carry out, reads the program
    the QMD names, a short one. The program at that address then grows and is launched inline: it
    runs whole, as it does without the trace."""
    if traced:
        monkeypatch.setenv("SIICL_GPU_TRACE", str(tmp_path))
    memory, read, put = store_texels_memory((exit_(), bra_self(1)))
    qmd_at = MEMORY + 0x1800
    put(qmd_at, struct.pack(f"<{len(STORE_TEXELS_QMD)}I", *STORE_TEXELS_QMD))
    backend = gpuvk.VulkanBackend(renderer, read=read, write=put)
    backend.dispatch(gpu.Dispatch(qmd_at, ()))
    assert backend.counts["dispatches not carried out: QMD in memory"] == 1, backend.counts
    put(COMPUTE_PROGRAM, program(*STORE_TEXELS))
    run(backend, *inline_launch(STORE_TEXELS_QMD))
    assert backend.counts["dispatches carried out"] == 1, backend.counts
    got, expected = stored_texels(memory)
    assert got == expected


TENSOR = struct.pack("<QQ", *word(0x83B, {}))  # an instruction siicl does not decode
SAMPLE = tex("TEX", 4, 0, 1, 255, 0x20)
STORE_2D = ("SUST.P.2D.IGN [R0], R4, 0x0, 0x8", 0xB9B, {24: 0, 32: 4, 40: 8, 61: 3, 72: 15})
STORE_3D = ("SUST.P.3D.IGN [R0], R4, 0x0, 0x8", 0xB9B, {24: 0, 32: 4, 40: 8, 61: 5, 72: 15})
GLOBAL_STORE = ("STG.E.STRONG.SM [R2], R3", 0x386, {24: 2, 32: 3, 72: 1, 73: 4, 76: 0xA, 84: 1})


def upscale_program(*lines):
    """A compute program with an instruction siicl can't decode, then the lines, EXIT and a loop."""
    return TENSOR + program(s2r(0, "SR_TID.X"), s2r(1, "SR_TID.Y"), *lines, exit_(), bra_self(len(lines) + 3))


def test_the_scaled_copy_shape_is_one_2d_texture_into_one_2d_image_and_no_other_writes():
    assert gpuvk.scaled_copy_shape(upscale_program(SAMPLE, STORE_2D)) == gpuvk.ScaledCopy((2, 0x20, -1), (0, 8))
    other_texture = tex("TEX", 8, 0, 1, 255, 0x24)
    for lines in [
        (STORE_2D,),
        (SAMPLE,),
        (SAMPLE, other_texture, STORE_2D),
        (SAMPLE, STORE_3D),
        (SAMPLE, STORE_2D, GLOBAL_STORE),
        (tex("TEX", 4, 0, 1, 255, 0x20, "3D"), STORE_2D),
    ]:
        assert gpuvk.scaled_copy_shape(upscale_program(*lines)) is None, lines


def test_a_scale_factor_is_one_whole_factor_of_2_or_more_on_both_axes():
    assert gpuvk.scale_factor((1920, 1080), (3840, 2160)) == 2
    assert gpuvk.scale_factor((4, 2), (12, 6)) == 3
    for source, target in [((4, 2), (4, 2)), ((4, 2), (8, 6)), ((4, 2), (6, 3)), ((0, 2), (0, 4)), ((8, 4), (4, 2))]:
        assert gpuvk.scale_factor(source, target) is None


def _half_header(address, width, height):
    fields = {
        (6, 0): 0x03, (9, 7): s.FLOAT, (12, 10): s.FLOAT, (15, 13): s.FLOAT, (18, 16): s.FLOAT,
        (21, 19): s.SOURCE_R, (24, 22): s.SOURCE_G, (27, 25): s.SOURCE_B, (30, 28): s.SOURCE_A,
        (63, 41): address >> 9 & 0x7FFFFF, (79, 64): address >> 32, (87, 85): s.HEADER_BLOCKLINEAR,
        (143, 128): width - 1, (154, 151): s.TEX_2D, (175, 160): height - 1, (191, 191): 1,
    }  # fmt: skip
    return bits(fields)


@pytest.mark.parametrize("srgb", [False, True])
def test_a_program_taken_for_an_upscale_is_carried_out_as_a_filtered_scaled_copy(renderer, srgb, tmp_path, monkeypatch):
    """A 4x2 RGBA16F texture (TIC entry 1) is copied into an 8x4 A8B8G8R8 image (TIC entry 2) with
    bilinear filtering at each texel centre, and an sRGB image gets the values without encoding. With
    the sRGB image the trace is on, and writes the copy's two images."""
    if srgb:
        monkeypatch.setenv("SIICL_GPU_TRACE", str(tmp_path))
    memory, read = guest(0x4000)
    source_at, target_at = LUT, LUT + 0x1000

    def put(address, data):
        memory[address - MEMORY : address - MEMORY + len(data)] = data

    put(COMPUTE_PROGRAM, upscale_program(SAMPLE, STORE_2D))
    put(PARAMS + 0x20, struct.pack("<I", 2))
    put(CONSTANTS + 0x20, struct.pack("<I", 1))
    texels = [(x / 3, y * 0.75, 0.5, 1.0) for y in range(2) for x in range(4)]
    source_header = _half_header(source_at, 4, 2)
    put(LUT_TIC + 32, source_header)
    put(
        source_at,
        s.swizzle(struct.pack("<32e", *[v for t in texels for v in t]), s.TextureHeader.parse(source_header).desc()),
    )
    target_header = texture_header(target_at, 8, 4, 0, (s.SOURCE_R, s.SOURCE_G, s.SOURCE_B, s.SOURCE_A))
    if srgb:
        target_header = (int.from_bytes(target_header, "little") | 1 << 150).to_bytes(32, "little")
    put(LUT_TIC + 64, target_header)
    words = qmd_words(COMPUTE_PROGRAM, (1, 1, 1), (8, 4, 1), 0, 16, {0: (PARAMS, 0x100), 2: (CONSTANTS, 0x100)})
    backend = gpuvk.VulkanBackend(renderer, read=read, write=lambda address, data: put(address, data))
    for _ in range(2):
        run(backend, *inline_launch(words))
    assert backend.counts["dispatches substituted: scaled copy"] == 2, backend.counts
    assert backend.shader_counts["compute programs substituted by a scaled copy"] == 1
    assert sum("substituted: scaled copy" in text for text in backend.notes) == 1
    target = s.TextureHeader.parse(target_header).desc()
    assert target.format.vk == (s.VK_R8G8B8A8_SRGB if srgb else 37)
    assert backend.cache.find(target_at)[1] == target
    got = renderer.read_back(target)

    def bilinear(x, y, c):
        def axis(i, n):
            p = min(max((i + 0.5) / 2 - 0.5, 0), n - 1)
            lo = min(int(p), n - 2)
            return lo, p - lo

        (x0, fx), (y0, fy) = axis(x, 4), axis(y, 2)
        at = lambda i, j: texels[j * 4 + i][c]  # noqa: E731
        top = at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx
        bottom = at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx
        return round((top * (1 - fy) + bottom * fy) * 255)

    expected = [bilinear(x, y, c) for y in range(4) for x in range(8) for c in range(4)]
    assert max(abs(a - b) for a, b in zip(got, expected, strict=True)) <= 1, (list(got), expected)
    if srgb:
        # A trace that can't read an image back changes nothing the dispatch did.
        def fail(desc, what):
            raise vk.VulkanError("read back failed")

        with monkeypatch.context() as patch:
            patch.setattr(backend.trace, "dump", fail)
            backend.cache = gpuvk.SurfaceCache()
            run(backend, *inline_launch(words))
        assert backend.counts["dispatches substituted: scaled copy"] == 3, backend.counts
        assert backend.cache.find(target_at)[1] == target
        assert backend.notes.get("the trace of a dispatch failed: read back failed") == 1, backend.notes
        backend.trace.close()
        log = (tmp_path / "trace.log").read_text(encoding="utf-8")
        assert f"\n       texture c[2][0x20] 2D: tic 1 {source_at:#x} R16_G16_B16_A16_FLOAT 4x2 depth 1 " in log
        assert log.count(f"\n       scaled copy {source_at:#x} R16_G16_B16_A16_FLOAT 4x2 -> {target_at:#x} ") == 3
        # The images of each copy are numbered as the line of its dispatch, which they follow.
        names = sorted(path.name for path in tmp_path.glob("*-copy-*.png"))
        assert [name.split("-f1-")[0] + " " + name.split("-")[3] for name in names] == [
            "000001 source", "000001 target", "000002 source", "000002 target"
        ]  # fmt: skip
        assert log.index("000001 f1 dispatch") < log.index("000001-f1-copy-source") < log.index("000002 f1 dispatch")
