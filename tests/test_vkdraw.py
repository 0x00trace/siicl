"""Tests of siicl.vkdraw on a Vulkan device (lavapipe is enough). They skip without one."""

import os
import struct

import pytest

from siicl import surfaces, vk, vkdraw
from siicl.surfaces import COLOR_TARGET_FORMATS, DEPTH_TARGET_FORMATS, SurfaceDesc


def _format(table, vk_format):
    return next(f for f in table.values() if f.vk == vk_format)


RGBA8 = _format(COLOR_TARGET_FORMATS, surfaces.VK_R8G8B8A8_UNORM)
RGBA32UI = _format(COLOR_TARGET_FORMATS, surfaces.VK_R32G32B32A32_UINT)
D32 = DEPTH_TARGET_FORMATS[0x0A]
D24S8 = DEPTH_TARGET_FORMATS[0x14]
D32S8 = DEPTH_TARGET_FORMATS[0x19]


@pytest.fixture(scope="module")
def renderer():
    try:
        gpu = vk.Gpu(validation=bool(os.environ.get("SIICL_VK_VALIDATION")))
    except vk.VulkanError as err:
        pytest.skip(f"no Vulkan GPU: {err}")
    r = vkdraw.Renderer(gpu)
    yield r
    r.close()
    gpu.close()


def _desc(fmt, width=13, height=7, address=0x10000, **kw):
    return SurfaceDesc(address, width, height, fmt, **kw)


def _fill(width, height, texel: bytes, rect=None, base=None):
    """Linear texels: base (or zeros) with rect (x, y, w, h) set to texel."""
    out = bytearray(base if base is not None else bytes(width * height * len(texel)))
    x0, y0, w, h = rect or (0, 0, width, height)
    n = len(texel)
    for y in range(y0, y0 + h):
        start = (y * width + x0) * n
        out[start : start + w * n] = texel * w
    return bytes(out)


def _supported(renderer, fmt):
    if not renderer.gpu.format_features(fmt.vk):
        pytest.skip(f"{renderer.gpu.name} has no {fmt.name}")


def test_clear_color_whole_and_rect(renderer):
    desc = _desc(RGBA8)
    renderer.clear_color(desc, (1.0, 0.0, 0.0, 1.0))
    whole = _fill(13, 7, b"\xff\x00\x00\xff")
    assert renderer.read_back(desc) == whole
    renderer.clear_color(desc, (0.0, 1.0, 0.0, 0.0), rect=(2, 3, 5, 4))
    assert renderer.read_back(desc) == _fill(13, 7, b"\x00\xff\x00\x00", (2, 3, 5, 4), whole)


def test_images_persist_per_surface(renderer):
    a, b = _desc(RGBA8, address=0x20000), _desc(RGBA8, address=0x30000)
    renderer.clear_color(a, (0.0, 0.0, 1.0, 1.0))
    renderer.clear_color(b, (1.0, 1.0, 1.0, 1.0))
    assert renderer.image(a) is renderer.image(_desc(RGBA8, address=0x20000))
    assert renderer.image(a) is not renderer.image(b)
    assert renderer.read_back(a) == _fill(13, 7, b"\x00\x00\xff\xff")
    assert renderer.read_back(b) == _fill(13, 7, b"\xff" * 4)


def test_clear_integer_color(renderer):
    desc = _desc(RGBA32UI, address=0x40000)
    renderer.clear_color(desc, (1, 0xFFFFFFFF, 7, 0x12345678), rect=(0, 0, 13, 1))
    texel = struct.pack("<4I", 1, 0xFFFFFFFF, 7, 0x12345678)
    data = renderer.read_back(desc)
    assert data[: 13 * 16] == texel * 13


def test_clear_depth_whole_and_rect(renderer):
    _supported(renderer, D32)
    desc = _desc(D32, address=0x50000)
    renderer.clear_depth_stencil(desc, 1.0, 0)
    whole = _fill(13, 7, struct.pack("<f", 1.0))
    assert renderer.read_back(desc) == whole
    renderer.clear_depth_stencil(desc, 0.25, 0, rect=(4, 1, 3, 6))
    assert renderer.read_back(desc) == _fill(13, 7, struct.pack("<f", 0.25), (4, 1, 3, 6), whole)


@pytest.mark.parametrize("fmt", [D24S8, D32S8], ids=["D24S8", "D32S8"])
def test_clear_depth_stencil(renderer, fmt):
    _supported(renderer, fmt)
    desc = _desc(fmt, address=0x60000 + fmt.vk)
    renderer.clear_depth_stencil(desc, 0.0, 0x5A)
    renderer.clear_depth_stencil(desc, 1.0, 0x0F, rect=(1, 1, 2, 2))
    if fmt is D24S8:
        outside, inside = struct.pack("<I", 0x5A << 24), struct.pack("<I", 0x0F << 24 | 0xFFFFFF)
    else:
        outside, inside = struct.pack("<fI", 0.0, 0x5A), struct.pack("<fI", 1.0, 0x0F)
    assert renderer.read_back(desc) == _fill(13, 7, inside, (1, 1, 2, 2), _fill(13, 7, outside))


@pytest.mark.parametrize("fmt", [RGBA8, D32, D24S8, D32S8], ids=["RGBA8", "D32", "D24S8", "D32S8"])
def test_upload_read_back(renderer, fmt):
    _supported(renderer, fmt)
    desc = _desc(fmt, width=33, height=9, address=0x70000 + fmt.vk, levels=2, layers=2)
    count = desc.width * desc.height
    if fmt is RGBA8:
        data = bytes(i * 7 & 0xFF for i in range(count * 4))
    elif fmt is D32:
        data = struct.pack(f"<{count}f", *(i / count for i in range(count)))
    elif fmt is D24S8:
        data = struct.pack(f"<{count}I", *((i * 4099 & 0xFFFFFF) | (i & 0xFF) << 24 for i in range(count)))
    else:
        data = b"".join(struct.pack("<fI", i / count, i * 3 & 0xFF) for i in range(count))
    renderer.upload(desc, data, layer=1)
    assert renderer.read_back(desc, layer=1) == data
    small = vkdraw.linear_size(desc, 1)
    assert small == 16 * 4 * fmt.bytes
    renderer.upload(desc, data[:small], level=1)
    assert renderer.read_back(desc, level=1) == data[:small]
    assert renderer.read_back(desc, layer=1) == data  # the other subresources keep their contents


def test_bad_arguments(renderer):
    desc = _desc(RGBA8, address=0x80000)
    with pytest.raises(ValueError):
        renderer.clear_color(desc, (0, 0, 0, 0), rect=(10, 0, 4, 1))
    with pytest.raises(ValueError):
        renderer.upload(desc, b"\0" * 3)
    with pytest.raises(ValueError):
        renderer.clear_depth_stencil(desc, 1.0, 0)
    with pytest.raises(ValueError):
        renderer.read_back(desc, layer=1)
