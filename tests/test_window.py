"""The X window that shows presented frames. The pixel layout tests always run; the window itself
skips without an X display."""

import os
import time

import pytest

from siicl import window

RGBA = bytes([0x11, 0x22, 0x33, 0x44, 0xAA, 0xBB, 0xCC, 0xDD])


def test_rgba_becomes_bgrx_by_default():
    assert window.rgba_to_pixels(RGBA) == bytes([0x33, 0x22, 0x11, 0, 0xCC, 0xBB, 0xAA, 0])


def test_rgba_follows_the_channel_offsets():
    assert window.rgba_to_pixels(RGBA, (1, 2, 3)) == bytes([0, 0x11, 0x22, 0x33, 0, 0xAA, 0xBB, 0xCC])


def test_channel_offsets_from_the_visual_masks():
    assert window.channel_offsets(0xFF0000, 0xFF00, 0xFF, lsb_first=True) == (2, 1, 0)
    assert window.channel_offsets(0xFF0000, 0xFF00, 0xFF, lsb_first=False) == (1, 2, 3)
    assert window.channel_offsets(0xFF, 0xFF00, 0xFF0000, lsb_first=True) == (0, 1, 2)
    assert window.channel_offsets(0xF800, 0x7E0, 0x1F, lsb_first=True) is None  # 16-bit colour
    assert window.channel_offsets(0, 0xFF00, 0xFF, lsb_first=True) is None


def test_no_display_no_window(monkeypatch):
    monkeypatch.setattr(window.paths, "WINDOWS", False)
    monkeypatch.delenv("DISPLAY", raising=False)
    assert window.open_window("siicl test", 16, 16) is None


@pytest.fixture
def win():
    if not os.environ.get("DISPLAY"):
        pytest.skip("no X display")
    w = window.open_window("siicl test", 32, 16)
    if w is None:
        pytest.skip("the X display could not be opened")
    yield w
    w.close()


def test_a_window_shows_an_image(win):
    colours = [(0xFF, 0, 0), (0, 0xFF, 0), (0, 0, 0xFF), (0x12, 0x34, 0x56)]
    rgba = b"".join(bytes([*colours[x % 4], 0xFF]) for _ in range(16) for x in range(32))
    assert win.show(32, 16, rgba)
    deadline = time.monotonic() + 5
    expected = [(r << 16) | (g << 8) | b for r, g, b in colours]
    while True:  # the server may map the window after the first blit; Expose draws it again
        win.poll()
        win.sync()
        try:
            got = [win.read_pixel(x, 3) & 0xFFFFFF for x in range(4)]
        except OSError:  # not mapped yet
            got = None
        if got == expected or time.monotonic() > deadline:
            break
        time.sleep(0.05)
    assert got == expected
    assert win.poll() == []
    win.close()
    assert win.closed and not win.show(32, 16, rgba) and win.poll() == []
