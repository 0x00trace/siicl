"""The Vulkan backend of the GPU executor on synthetic pushbuffers. The tests need a Vulkan device
(lavapipe is enough) and skip without one."""

import struct

import pytest

from siicl import gpu, gpuvk, png, surfaces, vk, vkdraw
from tests.test_gpu import THREE_D, bind, write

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
