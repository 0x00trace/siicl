"""The debugging trace of the Vulkan backend, on synthetic surfaces and a renderer that is not a GPU."""

import os
import struct

import pytest

from siicl import gputrace, paths, png, surfaces
from siicl.surfaces import Format, SurfaceDesc
from tests.test_png import symlink

RGBA8 = Format("RGBA8", surfaces.VK_R8G8B8A8_UNORM, 4)


def surface(address, width, height, fmt=RGBA8):
    return SurfaceDesc(address, width, height, fmt)


def test_texels_are_decoded_to_channel_values_in_rgba_order():
    bgra = Format("BGRA8", surfaces.VK_B8G8R8A8_UNORM, 4)
    assert gputrace.texels(bytes((255, 0, 51, 255)), surface(0, 1, 1), 1, 1, 1) == [(1.0, 0.0, 0.2, 1.0)]
    assert gputrace.texels(bytes((255, 0, 51, 255)), surface(0, 1, 1, bgra), 1, 1, 1) == [(0.2, 0.0, 1.0, 1.0)]
    floats = Format("RF32", surfaces.VK_R32_SFLOAT, 4)
    data = struct.pack("<4f", 0.25, 1.0, 2.0, -1.0)
    assert gputrace.texels(data, surface(0, 2, 2, floats), 2, 2, 1) == [(0.25,), (1.0,), (2.0,), (-1.0,)]
    packed = Format("A2B10G10R10", surfaces.VK_A2B10G10R10_UNORM_PACK32, 4)
    word = struct.pack("<I", 1023 | 0 << 10 | 1023 << 20 | 3 << 30)
    assert gputrace.texels(word, surface(0, 1, 1, packed), 1, 1, 1) == [(1.0, 0.0, 1.0, 1.0)]
    small = Format("BF10GF11RF11", surfaces.VK_B10G11R11_UFLOAT_PACK32, 4)
    word = struct.pack("<I", 15 << 6 | (16 << 6 | 32) << 11 | 14 << 5 << 22)  # 1.0, 3.0 and 0.5
    assert gputrace.texels(word, surface(0, 1, 1, small), 1, 1, 1) == [(1.0, 3.0, 0.5)]


def test_texels_can_be_thinned_and_a_format_not_decoded_gives_none():
    data = bytes(range(4 * 4 * 4))
    thinned = gputrace.texels(data, surface(0, 4, 4), 4, 4, 2)
    assert [round(t[0] * 255) for t in thinned] == [0, 8, 32, 40]  # texels (0,0), (2,0), (0,2), (2,2)
    compressed = Format("DXT1", surfaces.VK_BC1_RGBA_UNORM, 8, 4, 4)
    assert gputrace.texels(bytes(8), surface(0, 4, 4, compressed), 4, 4, 1) is None
    assert gputrace.texels(bytes(8), surface(0, 4, 4), 4, 4, 1) is None  # fewer bytes than the surface
    signed = Format("RN16_GN16", surfaces.VK_R16G16_SFLOAT + 1000, 4)
    assert gputrace.texels(bytes(4), surface(0, 1, 1, signed), 1, 1, 1) is None


def test_two_channel_16_bit_and_32_bit_depth_with_stencil_texels_are_decoded():
    snorm = Format("RN16_GN16", surfaces.VK_R16G16_SNORM, 4)
    assert gputrace.texels(struct.pack("<2h", 32767, -32767), surface(0, 1, 1, snorm), 1, 1, 1) == [(1.0, -1.0)]
    assert gputrace.texels(struct.pack("<2h", -32768, 0), surface(0, 1, 1, snorm), 1, 1, 1) == [(-1.0, 0.0)]
    unorm = Format("R16_G16", surfaces.VK_R16G16_UNORM, 4)
    assert gputrace.texels(struct.pack("<2H", 0, 65535), surface(0, 1, 1, unorm), 1, 1, 1) == [(0.0, 1.0)]
    # As the renderer reads the image back: the depth, then the stencil in the low byte of a word.
    depth_stencil = Format("ZF32_X24S8", surfaces.VK_D32_SFLOAT_S8_UINT, 8)
    data = struct.pack("<fIfI", 0.5, 51, 1.0, 255)
    assert gputrace.texels(data, surface(0, 2, 1, depth_stencil), 2, 1, 1) == [(0.5, 0.2), (1.0, 1.0)]


class FakeRenderer:
    def __init__(self, images):
        self.images = images

    @staticmethod
    def key(desc):
        return (desc.address, desc.width, desc.height)

    def read_back(self, desc):
        return self.images[desc.address]


def test_the_trace_is_off_without_its_environment_variable(monkeypatch, tmp_path):
    monkeypatch.delenv("SIICL_GPU_TRACE", raising=False)
    assert gputrace.Trace.from_environment(FakeRenderer({})) is None
    monkeypatch.setenv("SIICL_GPU_TRACE", str(tmp_path / "trace"))
    monkeypatch.setenv("SIICL_GPU_TRACE_PRESENTS", "2-3")
    trace = gputrace.Trace.from_environment(FakeRenderer({}))
    assert trace.presents == ((2, 3),) and not trace.images
    trace.close()
    assert (tmp_path / "trace" / "trace.log").exists()


def test_a_trace_folder_inside_the_repository_is_refused(monkeypatch):
    inside = paths.project_root() / "trace-in-repo"
    with pytest.raises(paths.OutputPathError):
        gputrace.Trace(inside, FakeRenderer({}))
    monkeypatch.setenv("SIICL_GPU_TRACE", str(inside))
    with pytest.raises(paths.OutputPathError):
        gputrace.Trace.from_environment(FakeRenderer({}))
    assert not inside.exists()


def test_a_trace_log_that_is_a_link_is_refused_and_a_png_replaces_a_link_of_its_name(tmp_path, monkeypatch):
    elsewhere, folder = tmp_path / "elsewhere", tmp_path / "trace"
    elsewhere.mkdir()
    folder.mkdir()
    (elsewhere / "file").write_bytes(b"not the trace's")
    symlink(folder / "trace.log", elsewhere / "file")
    with pytest.raises(paths.OutputPathError, match="is a link"):
        gputrace.Trace(folder, FakeRenderer({}))
    monkeypatch.setenv("SIICL_GPU_TRACE", str(folder))
    with pytest.raises(paths.OutputPathError, match="is a link"):
        gputrace.Trace.folder_from_environment()
    if hasattr(os, "O_NOFOLLOW"):  # nor is a link made after the check followed
        with monkeypatch.context() as patch:
            patch.setattr(paths, "is_link", lambda path: False)
            with pytest.raises(OSError):
                gputrace.Trace(folder, FakeRenderer({}))
    assert (elsewhere / "file").read_bytes() == b"not the trace's"

    (folder / "trace.log").unlink()
    name = "000000-f1-texture-1000-RGBA8-1x1.png"
    symlink(folder / name, elsewhere / "file")
    trace = gputrace.Trace(folder, FakeRenderer({0x1000: bytes((1, 2, 3, 255))}))
    trace.dump(surface(0x1000, 1, 1), "texture")
    trace.close()
    assert (elsewhere / "file").read_bytes() == b"not the trace's"
    assert not (folder / name).is_symlink()
    assert (folder / name).read_bytes() == png.encode(1, 1, bytes((1, 2, 3)), channels=3)


def test_a_target_is_written_when_a_pass_stops_writing_it_in_the_presents_asked_for(tmp_path):
    red, blue = bytes((255, 0, 0, 255)), bytes((0, 0, 255, 0))
    first, second = surface(0x1000, 2, 2), surface(0x2000, 4, 1)
    trace = gputrace.Trace(tmp_path, FakeRenderer({0x1000: red * 3 + blue, 0x2000: blue * 4}))
    trace.targets([first])
    trace.line("clear")
    trace.targets([first])
    trace.line("draw")
    assert list(tmp_path.glob("*.png")) == []  # the pass still writes the target
    trace.targets([second])
    trace.line("draw")
    name = "000002-f1-target-1000-RGBA8-2x2.png"
    assert (tmp_path / name).read_bytes() == png.encode(2, 2, red[:3] * 3 + blue[:3], channels=3)
    trace.presented("1")
    assert (tmp_path / "000003-f1-target-2000-RGBA8-4x1.png").exists()
    trace.targets([first])  # the second present is not one asked for
    trace.line("draw")
    trace.dump(second, "texture")
    trace.presented("2")
    trace.close()
    assert len(list(tmp_path.glob("*.png"))) == 2
    assert (tmp_path / "trace.log").read_text(encoding="utf-8").splitlines() == [
        "000001 f1 clear",
        "000002 f1 draw",
        f"       {name} min/mean/max 0/0.75/1 0/0/0 0/0.25/1 0/0.75/1 centre 0/0.75/1 0/0/0 0/0.25/1 0/0.75/1",
        "000003 f1 draw",
        "       000003-f1-target-2000-RGBA8-4x1.png min/mean/max 0/0/0 0/0/0 1/1/1 0/0/0 "
        "centre 0/0/0 0/0/0 1/1/1 0/0/0",
        "000004 f1 present 1",
        "000005 f2 draw",
        "000006 f2 present 2",
    ]


def test_a_large_surface_is_written_with_every_nth_pixel(tmp_path):
    side = gputrace.MAX_SIDE * 2
    desc = surface(0x1000, side, 2)
    trace = gputrace.Trace(tmp_path, FakeRenderer({0x1000: bytes((9, 9, 9, 255)) * side * 2}))
    trace.dump(desc, "texture")
    trace.close()
    (path,) = tmp_path.glob("*.png")
    assert path.read_bytes() == png.encode(gputrace.MAX_SIDE, 1, bytes((9, 9, 9)) * gputrace.MAX_SIDE, channels=3)


def test_the_log_gives_the_channels_of_the_centre_of_an_image_too(tmp_path):
    # A 4x4 image, black but for its middle 2x2 texels.
    black, white = bytes((0, 0, 0, 255)), bytes((255, 255, 255, 255))
    rows = [black * 4, black + white * 2 + black, black + white * 2 + black, black * 4]
    trace = gputrace.Trace(tmp_path, FakeRenderer({0x1000: b"".join(rows)}))
    trace.dump(surface(0x1000, 4, 4), "texture")
    trace.close()
    assert (tmp_path / "trace.log").read_text(encoding="utf-8").splitlines() == [
        "       000000-f1-texture-1000-RGBA8-4x4.png min/mean/max 0/0.25/1 0/0.25/1 0/0.25/1 1/1/1 "
        "centre 1/1/1 1/1/1 1/1/1 1/1/1"
    ]


def test_the_presents_with_images_and_the_first_present_with_lines_come_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("SIICL_GPU_TRACE", str(tmp_path))
    monkeypatch.setenv("SIICL_GPU_TRACE_PRESENTS", "1,3-4")
    monkeypatch.setenv("SIICL_GPU_TRACE_FROM", "3")
    trace = gputrace.Trace.from_environment(FakeRenderer({0x1000: bytes((9, 9, 9, 255))}))
    assert trace.presents == ((1, 1), (3, 4)) and trace.start == 3
    seen = []
    for n in range(1, 6):
        seen.append((trace.active, trace.images))
        trace.line("draw")
        trace.dump(surface(0x1000, 1, 1), "texture")
        trace.presented(str(n))
    trace.close()
    # Present 1 is in a window, but before the first present with lines, so it has no images either.
    assert seen == [(False, False), (False, False), (True, True), (True, True), (True, False)]
    assert sorted(path.name for path in tmp_path.glob("*.png")) == [
        "000005-f3-texture-1000-RGBA8-1x1.png",
        "000007-f4-texture-1000-RGBA8-1x1.png",
    ]
    lines = (tmp_path / "trace.log").read_text(encoding="utf-8").splitlines()
    assert [line for line in lines if not line.startswith(" ")] == [
        "000005 f3 draw",
        "000006 f3 present 3",
        "000007 f4 draw",
        "000008 f4 present 4",
        "000009 f5 draw",
        "000010 f5 present 5",
    ]
    assert gputrace.parse_presents("7") == ((7, 7),)
    with pytest.raises(ValueError):
        gputrace.parse_presents("2-x")
