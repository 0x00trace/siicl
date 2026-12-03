"""A window that shows the frames a game presents, through Win32, for siicl on Windows.

siicl calls user32 and gdi32 through ctypes and draws each frame with `StretchDIBits`, as
siicl.window does with Xlib on Linux: the Vulkan backend reads the presented image back anyway, for
the PNG files, so the window needs no Vulkan surface. The window is per-monitor DPI aware, so a
frame takes as many pixels on the screen as it has. `Window` has the interface of
siicl.window.Window, and `open_window` returns None when Windows cannot create the window."""

from __future__ import annotations

import ctypes as C
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_int,
    c_int32,
    c_ssize_t,
    c_uint,
    c_uint16,
    c_uint32,
    c_void_p,
    c_wchar_p,
)
from ctypes import wintypes as W

from siicl.window import rgba_to_pixels

# Messages, styles and other constants (WinUser.h, WinGDI.h).
WM_DESTROY, WM_PAINT, WM_CLOSE, WM_ERASEBKGND = 0x0002, 0x000F, 0x0010, 0x0014
WM_DPICHANGED = 0x02E0
WM_KEYDOWN, WM_KEYUP, WM_SYSKEYDOWN, WM_SYSKEYUP = 0x0100, 0x0101, 0x0104, 0x0105
PM_REMOVE = 1
WS_OVERLAPPEDWINDOW = 0x00CF0000
CW_USEDEFAULT = -0x80000000
SW_SHOW = 5
SWP_NOMOVE, SWP_NOZORDER, SWP_NOACTIVATE = 0x2, 0x4, 0x10
CS_HREDRAW, CS_VREDRAW = 0x2, 0x1
IDC_ARROW = 32512
BLACK_BRUSH = 4
BI_RGB, DIB_RGB_COLORS, SRCCOPY, COLORONCOLOR = 0, 0, 0x00CC0020, 3
DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
CLASS_NAME = "siicl window"

_LRESULT = c_ssize_t
_FUNCTYPE = getattr(C, "WINFUNCTYPE", C.CFUNCTYPE)  # WINFUNCTYPE exists only on Windows
_WNDPROC = _FUNCTYPE(_LRESULT, W.HWND, c_uint, W.WPARAM, W.LPARAM)


class WNDCLASSEXW(Structure):
    _fields_ = [
        ("cbSize", c_uint),
        ("style", c_uint),
        ("lpfnWndProc", _WNDPROC),
        ("cbClsExtra", c_int),
        ("cbWndExtra", c_int),
        ("hInstance", W.HINSTANCE),
        ("hIcon", W.HICON),
        ("hCursor", c_void_p),
        ("hbrBackground", c_void_p),
        ("lpszMenuName", c_wchar_p),
        ("lpszClassName", c_wchar_p),
        ("hIconSm", W.HICON),
    ]


class PAINTSTRUCT(Structure):
    _fields_ = [
        ("hdc", W.HDC),
        ("fErase", W.BOOL),
        ("rcPaint", W.RECT),
        ("fRestore", W.BOOL),
        ("fIncUpdate", W.BOOL),
        ("rgbReserved", C.c_byte * 32),
    ]


class BITMAPINFOHEADER(Structure):
    # Fixed-size types rather than wintypes' LONG and DWORD, which are 64 bits outside Windows, so
    # that the layout is the same wherever the tests check it.
    _fields_ = [
        ("biSize", c_uint32),
        ("biWidth", c_int32),
        ("biHeight", c_int32),
        ("biPlanes", c_uint16),
        ("biBitCount", c_uint16),
        ("biCompression", c_uint32),
        ("biSizeImage", c_uint32),
        ("biXPelsPerMeter", c_int32),
        ("biYPelsPerMeter", c_int32),
        ("biClrUsed", c_uint32),
        ("biClrImportant", c_uint32),
    ]


class BITMAPINFO(Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", c_uint32 * 3)]


def bitmap_info(width: int, height: int) -> BITMAPINFO:
    """The description of a width x height image of 32-bit BGRX pixels, its first row at the top."""
    info = BITMAPINFO()
    h = info.bmiHeader
    h.biSize, h.biWidth, h.biHeight = C.sizeof(BITMAPINFOHEADER), width, -height  # negative: top-down
    h.biPlanes, h.biBitCount, h.biCompression = 1, 32, BI_RGB
    return info


class _Api:
    """The user32, gdi32 and kernel32 functions the window calls, with their argument types."""

    def __init__(self) -> None:
        user32, gdi32, kernel32 = (C.WinDLL(name, use_last_error=True) for name in ("user32", "gdi32", "kernel32"))
        sig = {
            (user32, "RegisterClassExW"): (W.ATOM, [POINTER(WNDCLASSEXW)]),
            (user32, "CreateWindowExW"): (
                W.HWND,
                [
                    W.DWORD,
                    c_wchar_p,
                    c_wchar_p,
                    W.DWORD,
                    c_int,
                    c_int,
                    c_int,
                    c_int,
                    W.HWND,
                    W.HMENU,
                    W.HINSTANCE,
                    c_void_p,
                ],
            ),
            (user32, "DestroyWindow"): (W.BOOL, [W.HWND]),
            (user32, "ShowWindow"): (W.BOOL, [W.HWND, c_int]),
            (user32, "UpdateWindow"): (W.BOOL, [W.HWND]),
            (user32, "DefWindowProcW"): (_LRESULT, [W.HWND, c_uint, W.WPARAM, W.LPARAM]),
            (user32, "PeekMessageW"): (W.BOOL, [POINTER(W.MSG), W.HWND, c_uint, c_uint, c_uint]),
            (user32, "TranslateMessage"): (W.BOOL, [POINTER(W.MSG)]),
            (user32, "DispatchMessageW"): (_LRESULT, [POINTER(W.MSG)]),
            (user32, "PostMessageW"): (W.BOOL, [W.HWND, c_uint, W.WPARAM, W.LPARAM]),
            (user32, "AdjustWindowRectEx"): (W.BOOL, [POINTER(W.RECT), W.DWORD, W.BOOL, W.DWORD]),
            (user32, "SetWindowPos"): (W.BOOL, [W.HWND, W.HWND, c_int, c_int, c_int, c_int, c_uint]),
            (user32, "GetClientRect"): (W.BOOL, [W.HWND, POINTER(W.RECT)]),
            (user32, "BeginPaint"): (W.HDC, [W.HWND, POINTER(PAINTSTRUCT)]),
            (user32, "EndPaint"): (W.BOOL, [W.HWND, POINTER(PAINTSTRUCT)]),
            (user32, "GetDC"): (W.HDC, [W.HWND]),
            (user32, "ReleaseDC"): (c_int, [W.HWND, W.HDC]),
            (user32, "LoadCursorW"): (c_void_p, [W.HINSTANCE, c_void_p]),
            (gdi32, "GetStockObject"): (c_void_p, [c_int]),
            (gdi32, "SetStretchBltMode"): (c_int, [W.HDC, c_int]),
            (gdi32, "StretchDIBits"): (
                c_int,
                [
                    W.HDC,
                    c_int,
                    c_int,
                    c_int,
                    c_int,
                    c_int,
                    c_int,
                    c_int,
                    c_int,
                    c_void_p,
                    POINTER(BITMAPINFO),
                    c_uint,
                    W.DWORD,
                ],
            ),
            (gdi32, "GetPixel"): (W.COLORREF, [W.HDC, c_int, c_int]),
            (kernel32, "GetModuleHandleW"): (W.HMODULE, [c_wchar_p]),
        }
        for (lib, name), (res, args) in sig.items():
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = res, args
            setattr(self, name, fn)
        # Windows 10 1703 and later; on an older system the window is only DPI unaware.
        aware = getattr(user32, "SetProcessDpiAwarenessContext", None)
        if aware is not None:
            aware.restype, aware.argtypes = W.BOOL, [c_ssize_t]
            aware(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
        # Windows 10 1607 and later: a window's frame at its own monitor's DPI.
        self.AdjustWindowRectExForDpi = getattr(user32, "AdjustWindowRectExForDpi", None)
        self.GetDpiForWindow = getattr(user32, "GetDpiForWindow", None)
        if self.AdjustWindowRectExForDpi is not None and self.GetDpiForWindow is not None:
            self.AdjustWindowRectExForDpi.restype = W.BOOL
            self.AdjustWindowRectExForDpi.argtypes = [POINTER(W.RECT), W.DWORD, W.BOOL, W.DWORD, c_uint]
            self.GetDpiForWindow.restype, self.GetDpiForWindow.argtypes = c_uint, [W.HWND]
        else:
            self.AdjustWindowRectExForDpi = self.GetDpiForWindow = None
        self.instance = self.GetModuleHandleW(None)
        self.proc = _WNDPROC(_window_proc)  # kept here, so the callback outlives every window
        wc = WNDCLASSEXW()
        wc.cbSize, wc.style, wc.lpfnWndProc = C.sizeof(WNDCLASSEXW), CS_HREDRAW | CS_VREDRAW, self.proc
        wc.hInstance, wc.lpszClassName = self.instance, CLASS_NAME
        wc.hCursor = self.LoadCursorW(None, C.c_void_p(IDC_ARROW))
        wc.hbrBackground = self.GetStockObject(BLACK_BRUSH)
        if not self.RegisterClassExW(byref(wc)):
            raise OSError(C.get_last_error(), "RegisterClassExW failed")


_api: _Api | None = None
_windows: dict[int, Window] = {}  # by window handle, for the window procedure


def _window_proc(hwnd, message, wparam, lparam):
    window = _windows.get(hwnd or 0)
    if window is not None:
        handled = window.on_message(message, wparam)
        if handled is not None:
            return handled
    return _api.DefWindowProcW(hwnd, message, wparam, lparam)


class Window:
    """An open Win32 window. Not thread-safe: call it from the thread that opened it."""

    def __init__(self, api: _Api, title: str, width: int, height: int) -> None:
        self.api = api
        self.width, self.height = width, height
        self.closed = False
        self.frame: tuple[int, int, C.Array] | None = None  # the last image shown, for WM_PAINT
        self.events: list[tuple[str, int]] = []
        self.handle = None
        outer = self._outer_size(width, height)
        self.handle = api.CreateWindowExW(
            0,
            CLASS_NAME,
            title,
            WS_OVERLAPPEDWINDOW,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            *outer,
            None,
            None,
            api.instance,
            None,
        )
        if not self.handle:
            raise OSError(C.get_last_error(), "CreateWindowExW failed")
        _windows[self.handle] = self
        if api.GetDpiForWindow is not None:  # now that it is on a monitor: its frame at that monitor's DPI
            self._resize(width, height)
        api.ShowWindow(self.handle, SW_SHOW)
        api.UpdateWindow(self.handle)

    def _outer_size(self, width: int, height: int) -> tuple[int, int]:
        """The size of a window whose client area is width x height, at the DPI of the window's monitor
        once it has one."""
        rect = W.RECT(0, 0, width, height)
        if self.handle and self.api.GetDpiForWindow is not None:
            dpi = self.api.GetDpiForWindow(self.handle)
            self.api.AdjustWindowRectExForDpi(byref(rect), WS_OVERLAPPEDWINDOW, False, 0, dpi)
        else:
            self.api.AdjustWindowRectEx(byref(rect), WS_OVERLAPPEDWINDOW, False, 0)
        return rect.right - rect.left, rect.bottom - rect.top

    def _resize(self, width: int, height: int) -> None:
        """Give the window a client area of width x height."""
        flags = SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE
        self.api.SetWindowPos(self.handle, None, 0, 0, *self._outer_size(width, height), flags)

    def on_message(self, message: int, wparam: int) -> int | None:
        """Handle a message the window procedure received; None leaves it to DefWindowProc."""
        if message == WM_PAINT:
            ps = PAINTSTRUCT()
            dc = self.api.BeginPaint(self.handle, byref(ps))
            self._blit(dc)
            self.api.EndPaint(self.handle, byref(ps))
            return 0
        if message == WM_DPICHANGED:  # moved to a monitor of another DPI: the same client area there
            client = W.RECT()
            self.api.GetClientRect(self.handle, byref(client))
            self._resize(client.right, client.bottom)
            return 0
        if message == WM_ERASEBKGND and self.frame is not None:
            return 1  # the frame covers the window: erasing first only flickers
        if message == WM_CLOSE:
            self.events.append(("close", 0))
            self.close()
            return 0
        if message in (WM_KEYDOWN, WM_SYSKEYDOWN, WM_KEYUP, WM_SYSKEYUP):
            down = message in (WM_KEYDOWN, WM_SYSKEYDOWN)
            self.events.append(("key down" if down else "key up", int(wparam)))
            return None if message in (WM_SYSKEYDOWN, WM_SYSKEYUP) else 0  # keep Alt+F4 working
        if message == WM_DESTROY:
            if not self.closed:
                self.events.append(("close", 0))
            self.closed = True
            _windows.pop(self.handle, None)
            return 0
        return None

    def show(self, width: int, height: int, rgba: bytes) -> bool:
        """Show a width x height RGBA image; False when the window is closed or cannot show it."""
        if self.closed or len(rgba) < width * height * 4:
            return False
        if (width, height) != (self.width, self.height):
            self._resize(width, height)
            self.width, self.height = width, height
        data = rgba_to_pixels(rgba[: width * height * 4])
        self.frame = (width, height, C.create_string_buffer(data, len(data)))
        dc = self.api.GetDC(self.handle)
        if dc:
            self._blit(dc)
            self.api.ReleaseDC(self.handle, dc)
        return True

    def _blit(self, dc) -> None:
        """Draw the last frame shown over the whole client area, scaled if the user resized it."""
        if self.frame is None or self.closed:
            return
        width, height, buf = self.frame
        client = W.RECT()
        self.api.GetClientRect(self.handle, byref(client))
        self.api.SetStretchBltMode(dc, COLORONCOLOR)
        self.api.StretchDIBits(
            dc, 0, 0, client.right, client.bottom, 0, 0, width, height, buf, byref(bitmap_info(width, height)),
            DIB_RGB_COLORS, SRCCOPY,
        )  # fmt: skip

    def poll(self) -> list[tuple[str, int]]:
        """Handle the pending messages without waiting: redraw on WM_PAINT, close when asked. Returns
        the key events ("key down" or "key up", virtual-key code) and ("close", 0)."""
        msg = W.MSG()
        while not self.closed and self.api.PeekMessageW(byref(msg), self.handle, 0, 0, PM_REMOVE):
            self.api.TranslateMessage(byref(msg))
            self.api.DispatchMessageW(byref(msg))
        events, self.events = self.events, []
        return events

    def read_pixel(self, x: int, y: int) -> int:
        """The pixel at (x, y) of the window as 0xRRGGBB, as an X window's read_pixel gives it (for
        tests)."""
        dc = self.api.GetDC(self.handle)
        if not dc:
            raise OSError("GetDC failed")
        try:
            colour = self.api.GetPixel(dc, x, y)
        finally:
            self.api.ReleaseDC(self.handle, dc)
        if colour == 0xFFFFFFFF:  # CLR_INVALID: outside the visible part of the window
            raise OSError(f"GetPixel failed at {x}, {y}")
        return (colour & 0xFF) << 16 | (colour & 0xFF00) | (colour >> 16 & 0xFF)

    def sync(self) -> None:
        self.poll()

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            _windows.pop(self.handle, None)
            self.api.DestroyWindow(self.handle)


def open_window(title: str, width: int, height: int) -> Window | None:
    """A new window whose client area is width x height, or None when Windows cannot create it."""
    global _api
    try:
        if _api is None:
            _api = _Api()
        return Window(_api, title, width, height)
    except OSError, AttributeError:
        return None
