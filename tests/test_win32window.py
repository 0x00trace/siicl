"""The Win32 window that shows presented frames on Windows. The description of a frame is checked
everywhere; the window itself needs Windows."""

import time

import pytest

from siicl import paths, win32window, window

WIDTH, HEIGHT = 320, 180  # larger than the smallest window Windows makes, so the frame is not scaled
COLOURS = [(0xFF, 0, 0), (0, 0xFF, 0), (0, 0, 0xFF), (0x12, 0x34, 0x56)]


def test_a_frame_is_described_as_top_down_bgrx():
    h = win32window.bitmap_info(64, 48).bmiHeader
    assert (h.biSize, h.biWidth, h.biHeight, h.biPlanes, h.biBitCount, h.biCompression) == (40, 64, -48, 1, 32, 0)


@pytest.fixture
def win():
    if not paths.WINDOWS:
        pytest.skip("the Win32 window needs Windows")
    w = window.open_window("siicl test", WIDTH, HEIGHT)
    assert isinstance(w, win32window.Window)
    yield w
    w.close()


def test_a_window_shows_an_image(win):
    # Stripes 8 pixels wide in the four colours, read back at the middle of the first four.
    rgba = b"".join(bytes([*COLOURS[x // 8 % 4], 0xFF]) for _ in range(HEIGHT) for x in range(WIDTH))
    assert win.show(WIDTH, HEIGHT, rgba)
    expected = [(r << 16) | (g << 8) | b for r, g, b in COLOURS]
    deadline = time.monotonic() + 5
    while True:  # the window may be drawn only once Windows has shown it
        win.poll()
        try:
            got = [win.read_pixel(8 * i + 4, 10) for i in range(4)]
        except OSError:
            got = None
        if got == expected or time.monotonic() > deadline:
            break
        time.sleep(0.05)
    assert got == expected
    assert win.poll() == []
    win.close()
    assert win.closed and not win.show(WIDTH, HEIGHT, rgba) and win.poll() == []


def test_closing_the_window_is_an_event(win):
    win32window._api.PostMessageW(win.handle, win32window.WM_CLOSE, 0, 0)
    assert win.poll() == [("close", 0)]
    assert win.closed and win.poll() == []


def test_keys_are_events_with_their_virtual_key_codes(win):
    for message in (win32window.WM_KEYDOWN, win32window.WM_KEYUP):
        win32window._api.PostMessageW(win.handle, message, 0x41, 0)  # VK of the A key
    assert win.poll() == [("key down", 0x41), ("key up", 0x41)]
