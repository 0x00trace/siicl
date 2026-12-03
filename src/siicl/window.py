"""A window that shows the frames a game presents, through Xlib on Linux and Win32 on Windows
(siicl.win32window).

siicl calls the system `libX11.so.6` through ctypes and blits each frame with `XPutImage`, which
splits a large image into requests itself. It needs no Vulkan surface: the Vulkan backend reads the
presented image back anyway, for the PNG files. Without `DISPLAY`, or when the library or the
display cannot be opened, `open_window` returns None and the caller runs without a window."""

from __future__ import annotations

import ctypes as C
import os
from ctypes import POINTER, Structure, byref, c_char_p, c_int, c_long, c_uint, c_ulong, c_void_p

from siicl import paths

# Event types and input masks (X.h).
KEY_PRESS, KEY_RELEASE, EXPOSE, DESTROY_NOTIFY, CLIENT_MESSAGE = 2, 3, 12, 17, 33
KEY_PRESS_MASK, KEY_RELEASE_MASK, EXPOSURE_MASK, STRUCTURE_NOTIFY_MASK = 1, 2, 1 << 15, 1 << 17
Z_PIXMAP, LSB_FIRST = 2, 0


class XImage(Structure):
    """The leading fields of Xlib's XImage, up to the colour masks."""

    _fields_ = [
        ("width", c_int),
        ("height", c_int),
        ("xoffset", c_int),
        ("format", c_int),
        ("data", c_void_p),
        ("byte_order", c_int),
        ("bitmap_unit", c_int),
        ("bitmap_bit_order", c_int),
        ("bitmap_pad", c_int),
        ("depth", c_int),
        ("bytes_per_line", c_int),
        ("bits_per_pixel", c_int),
        ("red_mask", c_ulong),
        ("green_mask", c_ulong),
        ("blue_mask", c_ulong),
    ]


class XEvent(C.Union):
    _fields_ = [("type", c_int), ("pad", c_long * 24)]


# Offsets in an XEvent on a 64-bit system: the keycode of a key event, data.l[0] of a client message.
_KEYCODE_OFFSET, _CLIENT_DATA_OFFSET = 84, 56

_ERROR_HANDLER = C.CFUNCTYPE(c_int, c_void_p, c_void_p)
_errors: list[int] = []


@_ERROR_HANDLER
def _on_error(display, event) -> int:
    # Xlib's default handler ends the process; a failed request only loses one frame.
    _errors.append(C.c_ubyte.from_address(event + 32).value if event else 0)  # error_code
    return 0


_lib: C.CDLL | None = None


def _xlib() -> C.CDLL | None:
    global _lib
    if _lib is None:
        try:
            lib = C.CDLL("libX11.so.6")
        except OSError:
            return None
        sig = {
            "XOpenDisplay": (c_void_p, [c_char_p]),
            "XCloseDisplay": (c_int, [c_void_p]),
            "XDefaultScreen": (c_int, [c_void_p]),
            "XRootWindow": (c_ulong, [c_void_p, c_int]),
            "XDefaultVisual": (c_void_p, [c_void_p, c_int]),
            "XDefaultDepth": (c_int, [c_void_p, c_int]),
            "XDefaultGC": (c_void_p, [c_void_p, c_int]),
            "XBlackPixel": (c_ulong, [c_void_p, c_int]),
            "XCreateSimpleWindow": (
                c_ulong,
                [c_void_p, c_ulong, c_int, c_int, c_uint, c_uint, c_uint, c_ulong, c_ulong],
            ),
            "XDestroyWindow": (c_int, [c_void_p, c_ulong]),
            "XStoreName": (c_int, [c_void_p, c_ulong, c_char_p]),
            "XInternAtom": (c_ulong, [c_void_p, c_char_p, c_int]),
            "XSetWMProtocols": (c_int, [c_void_p, c_ulong, POINTER(c_ulong), c_int]),
            "XSelectInput": (c_int, [c_void_p, c_ulong, c_long]),
            "XMapWindow": (c_int, [c_void_p, c_ulong]),
            "XResizeWindow": (c_int, [c_void_p, c_ulong, c_uint, c_uint]),
            "XFlush": (c_int, [c_void_p]),
            "XSync": (c_int, [c_void_p, c_int]),
            "XPending": (c_int, [c_void_p]),
            "XNextEvent": (c_int, [c_void_p, POINTER(XEvent)]),
            "XCreateImage": (
                POINTER(XImage),
                [c_void_p, c_void_p, c_uint, c_int, c_int, c_void_p, c_uint, c_uint, c_int, c_int],
            ),
            "XPutImage": (
                c_int,
                [c_void_p, c_ulong, c_void_p, POINTER(XImage), c_int, c_int, c_int, c_int, c_uint, c_uint],
            ),
            "XGetImage": (POINTER(XImage), [c_void_p, c_ulong, c_int, c_int, c_uint, c_uint, c_ulong, c_int]),
            "XGetPixel": (c_ulong, [POINTER(XImage), c_int, c_int]),
            "XFree": (c_int, [c_void_p]),
            "XSetErrorHandler": (c_void_p, [_ERROR_HANDLER]),
        }
        for name, (res, args) in sig.items():
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = res, args
        lib.XSetErrorHandler(_on_error)
        _lib = lib
    return _lib


def channel_offsets(red_mask: int, green_mask: int, blue_mask: int, lsb_first: bool) -> tuple[int, int, int] | None:
    """The byte of a 32-bit pixel that holds red, green and blue, or None when a mask is not one
    whole byte."""
    out = []
    for mask in (red_mask, green_mask, blue_mask):
        shift = (mask & -mask).bit_length() - 1 if mask else -1
        if shift < 0 or shift % 8 or mask >> shift != 0xFF or shift > 24:
            return None
        out.append(shift // 8 if lsb_first else 3 - shift // 8)
    return out[0], out[1], out[2]


def rgba_to_pixels(rgba: bytes, offsets: tuple[int, int, int] = (2, 1, 0)) -> bytes:
    """RGBA bytes as 32-bit image pixels with red, green and blue at `offsets` in each pixel (the
    default is BGRX, the usual 24-bit TrueColor layout); the fourth byte is zero."""
    out = bytearray(len(rgba))
    for channel, at in enumerate(offsets):
        out[at::4] = rgba[channel::4]
    return bytes(out)


class Window:
    """An open X window. Not thread-safe: call it from one thread."""

    def __init__(self, lib: C.CDLL, display: int, title: str, width: int, height: int) -> None:
        self.lib, self.display = lib, display
        screen = lib.XDefaultScreen(display)
        self.visual, self.depth = lib.XDefaultVisual(display, screen), lib.XDefaultDepth(display, screen)
        self.gc = lib.XDefaultGC(display, screen)
        black = lib.XBlackPixel(display, screen)
        self.width, self.height = width, height
        self.handle = lib.XCreateSimpleWindow(
            display, lib.XRootWindow(display, screen), 0, 0, width, height, 0, black, black
        )
        lib.XStoreName(display, self.handle, title.encode())
        self.delete_atom = lib.XInternAtom(display, b"WM_DELETE_WINDOW", 0)
        atom = c_ulong(self.delete_atom)
        lib.XSetWMProtocols(display, self.handle, byref(atom), 1)
        lib.XSelectInput(
            display, self.handle, EXPOSURE_MASK | KEY_PRESS_MASK | KEY_RELEASE_MASK | STRUCTURE_NOTIFY_MASK
        )
        lib.XMapWindow(display, self.handle)
        lib.XFlush(display)
        self.closed = False
        self.frame: tuple[int, int, C.Array] | None = None  # the last image shown, for Expose
        self.offsets = self._layout()

    def _layout(self) -> tuple[int, int, int] | None:
        """Where the pixel format of this visual puts red, green and blue, or None when siicl cannot
        fill it (not 32 bits per pixel, or channels not whole bytes)."""
        buf = C.create_string_buffer(4)
        image = self.lib.XCreateImage(self.display, self.visual, self.depth, Z_PIXMAP, 0, buf, 1, 1, 32, 0)
        if not image:
            return None
        im = image.contents
        offsets = None
        if im.bits_per_pixel == 32:
            offsets = channel_offsets(im.red_mask, im.green_mask, im.blue_mask, im.byte_order == LSB_FIRST)
        self.lib.XFree(image)  # the struct only: the data is Python's
        return offsets

    def show(self, width: int, height: int, rgba: bytes) -> bool:
        """Show a width x height RGBA image; False when the window is closed or cannot show it."""
        if self.closed or self.offsets is None or len(rgba) < width * height * 4:
            return False
        if (width, height) != (self.width, self.height):
            self.lib.XResizeWindow(self.display, self.handle, width, height)
            self.width, self.height = width, height
        data = rgba_to_pixels(rgba[: width * height * 4], self.offsets)
        self.frame = (width, height, C.create_string_buffer(data, len(data)))
        self._blit()
        return True

    def _blit(self) -> None:
        if self.frame is None or self.closed:
            return
        width, height, buf = self.frame
        image = self.lib.XCreateImage(self.display, self.visual, self.depth, Z_PIXMAP, 0, buf, width, height, 32, 0)
        if not image:
            return
        self.lib.XPutImage(self.display, self.handle, self.gc, image, 0, 0, 0, 0, width, height)
        self.lib.XFree(image)
        self.lib.XFlush(self.display)

    def poll(self) -> list[tuple[str, int]]:
        """Handle the pending events without waiting: redraw on Expose, close when the window manager
        asks. Returns the key events ("key down" or "key up", keycode) and ("close", 0)."""
        events: list[tuple[str, int]] = []
        if self.closed:
            return events
        event = XEvent()
        address = C.addressof(event)
        while not self.closed and self.lib.XPending(self.display) > 0:
            self.lib.XNextEvent(self.display, byref(event))
            kind = event.type
            if kind == EXPOSE:
                self._blit()
            elif kind in (KEY_PRESS, KEY_RELEASE):
                keycode = c_uint.from_address(address + _KEYCODE_OFFSET).value
                events.append(("key down" if kind == KEY_PRESS else "key up", keycode))
            elif kind == CLIENT_MESSAGE and c_ulong.from_address(address + _CLIENT_DATA_OFFSET).value == (
                self.delete_atom
            ):
                events.append(("close", 0))
                self.close()
            elif kind == DESTROY_NOTIFY:
                events.append(("close", 0))
                self.closed = True
        return events

    def read_pixel(self, x: int, y: int) -> int:
        """The pixel value at (x, y) of the window, as the server holds it (for tests)."""
        image = self.lib.XGetImage(self.display, self.handle, x, y, 1, 1, ~0 & 0xFFFFFFFFFFFFFFFF, Z_PIXMAP)
        if not image:
            raise OSError("XGetImage failed")
        value = self.lib.XGetPixel(image, 0, 0)
        self.lib.XFree(image.contents.data)
        self.lib.XFree(image)
        return value

    def sync(self) -> None:
        self.lib.XSync(self.display, 0)

    def close(self) -> None:
        if self.display:
            if not self.closed:
                self.lib.XDestroyWindow(self.display, self.handle)
            self.lib.XCloseDisplay(self.display)
            self.display = None
        self.closed = True


def open_window(title: str, width: int, height: int) -> Window | None:
    """A new window of width x height, or None without DISPLAY or when Xlib or the display cannot be
    opened, or the display's pixel format is not one siicl fills. On Windows, a Win32 window, or None
    when Windows cannot create one."""
    if paths.WINDOWS:
        from siicl import win32window

        return win32window.open_window(title, width, height)
    if not os.environ.get("DISPLAY"):
        return None
    lib = _xlib()
    if lib is None:
        return None
    display = lib.XOpenDisplay(None)
    if not display:
        return None
    window = Window(lib, display, title, width, height)
    if window.offsets is None:
        window.close()
        return None
    return window
