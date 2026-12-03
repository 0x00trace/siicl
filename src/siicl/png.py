"""PNG writer for frames read back from the GPU, with only the standard library.

One IHDR, one zlib-compressed IDAT whose rows all use filter 0, and IEND. Eight bits per channel:
RGBA (colour type 6) or RGB (colour type 2). sRGB surfaces are written as stored."""

import struct
import zlib
from pathlib import Path

from siicl import paths

SIGNATURE = b"\x89PNG\r\n\x1a\n"
_COLOUR_TYPES = {3: 2, 4: 6}  # channels -> PNG colour type


def chunk(kind: bytes, data: bytes) -> bytes:
    """One PNG chunk: length, type, data and the CRC-32 of type and data."""
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def encode(width: int, height: int, pixels: bytes, channels: int = 4, level: int = 6) -> bytes:
    """Encode `height` rows of `width` pixels of `channels` bytes (4 RGBA, 3 RGB), top row first."""
    if channels not in _COLOUR_TYPES:
        raise ValueError(f"PNG writer takes 3 or 4 channels, not {channels}")
    if width <= 0 or height <= 0:
        raise ValueError(f"PNG size must be positive, not {width}x{height}")
    stride = width * channels
    if len(pixels) < stride * height:
        raise ValueError(f"{len(pixels)} bytes for {width}x{height}x{channels} needs {stride * height}")
    view = memoryview(pixels)
    raw = bytearray((stride + 1) * height)
    for y in range(height):  # each row starts with its filter type byte, 0 (none)
        start = y * (stride + 1) + 1
        raw[start : start + stride] = view[y * stride : (y + 1) * stride]
    header = struct.pack(">IIBBBBB", width, height, 8, _COLOUR_TYPES[channels], 0, 0, 0)
    return SIGNATURE + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(raw), level)) + chunk(b"IEND", b"")


def write(path: str | Path, width: int, height: int, pixels: bytes, channels: int = 4) -> Path:
    """Write the image to `path`, creating its folder, and return the path. A link at path is
    replaced by the image, not followed (siicl.paths.write_file)."""
    path = Path(path)
    data = encode(width, height, pixels, channels)
    path.parent.mkdir(parents=True, exist_ok=True)
    paths.write_file(path, data)
    return path
