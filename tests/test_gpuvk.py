"""The Vulkan backend of the GPU executor on synthetic pushbuffers. The tests need a Vulkan device
(lavapipe is enough) and skip without one."""

import struct

import pytest

from siicl import drawstate as ds
from siicl import gpu, gpuvk, png, surfaces, vk, vkdraw
from tests.sassasm import program
from tests.test_drawstate import attribute, f
from tests.test_gpu import THREE_D, bind, write
from tests.test_translate_graphics import PASS_THROUGH, VARYING, pixel_header, spirv_ops, vertex_header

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
    assert (tmp_path / "frame-0001.png").read_bytes() == png.encode(64, 16, linear)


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
    expected = b"".join(linear[y * 256 : y * 256 + 128] for y in range(8))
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


def quad_memory():
    memory, read = guest()

    def put(address, data):
        memory[address - MEMORY : address - MEMORY + len(data)] = data

    vertex = vertex_header([0xF, 0xF], [0xF]) + program(*PASS_THROUGH)
    pixel = pixel_header({0: 0xAA}, 0xF, 0) + program(*VARYING)
    put(VERTEX_PROGRAM, vertex)
    put(PIXEL_PROGRAM, pixel)
    green = (0.0, 1.0, 0.0, 1.0)
    corners = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
    data = b"".join(struct.pack("<8f", x, y, 0.0, 1.0, *green) for x, y in corners)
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


def test_an_indexed_quad_is_drawn_from_guest_memory(renderer, tmp_path):
    memory, read = quad_memory()
    backend = gpuvk.VulkanBackend(renderer, frames_dir=tmp_path, max_frames=1, frame_step=1, read=read)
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


def test_a_program_that_cannot_be_translated_skips_its_draws_and_is_noted_once(renderer):
    memory, read = quad_memory()
    memory[PIXEL_PROGRAM - MEMORY : PIXEL_PROGRAM - MEMORY + 4] = bytes(4)  # not a pixel program header
    backend = gpuvk.VulkanBackend(renderer, read=read)
    run(backend, *red_clear(), *quad_state(), *indexed_quad(), *indexed_quad())
    assert backend.counts["draws skipped: untranslated program"] == 2
    assert backend.shader_counts == {"vertex programs translated": 1, "pixel programs not translated": 1}
    assert sum("pixel program at" in text for text in backend.notes) == 1
    assert "pixel program at" in backend.summary()


def test_descriptor_sets_are_moved_to_the_stage_set():
    shader = gpuvk.translate_program(pixel_header({0: 0xAA}, 0xF, 0) + program(*VARYING), "pixel")
    assert not shader.error and shader.targets[0] == 0xF
    sets = [operands[2] for op, operands in spirv_ops(shader.spirv) if op == 71 and operands[1] == 34]
    assert sets and set(sets) == {1}
