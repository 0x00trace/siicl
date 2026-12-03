"""The PNG writer, checked by decoding its output with zlib."""

import struct
import zlib

import pytest

from siicl import png


def decode(data: bytes) -> tuple[int, int, int, bytes]:
    """Width, height, colour type and pixel bytes of a PNG with filter-0 rows."""
    assert data[:8] == png.SIGNATURE
    pos, chunks = 8, []
    while pos < len(data):
        (length,) = struct.unpack_from(">I", data, pos)
        kind, body = data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack_from(">I", data, pos + 8 + length)
        assert crc == zlib.crc32(kind + body), kind
        chunks.append((kind, body))
        pos += 12 + length
    assert [k for k, _ in chunks][0] == b"IHDR" and chunks[-1] == (b"IEND", b"")
    width, height, depth, ctype, comp, filt, interlace = struct.unpack(">IIBBBBB", chunks[0][1])
    assert (depth, comp, filt, interlace) == (8, 0, 0, 0)
    raw = zlib.decompress(b"".join(body for kind, body in chunks if kind == b"IDAT"))
    stride = width * {2: 3, 6: 4}[ctype]
    rows = [raw[y * (stride + 1) : (y + 1) * (stride + 1)] for y in range(height)]
    assert all(row[0] == 0 for row in rows)
    return width, height, ctype, b"".join(row[1:] for row in rows)


@pytest.mark.parametrize(("channels", "ctype"), [(4, 6), (3, 2)])
def test_round_trip(channels, ctype):
    width, height = 13, 7
    pixels = bytes(
        (x * 31 + y * 17 + c * 5) & 0xFF for y in range(height) for x in range(width) for c in range(channels)
    )
    assert decode(png.encode(width, height, pixels, channels)) == (width, height, ctype, pixels)


def test_write_creates_folder(tmp_path):
    path = png.write(tmp_path / "a" / "b.png", 2, 1, bytes(range(8)))
    assert decode(path.read_bytes())[3] == bytes(range(8))


def symlink(link, target):
    """Make link a symbolic link to target, or skip where the user may not make one (Windows without
    developer mode)."""
    try:
        link.symlink_to(target)
    except OSError as err:
        pytest.skip(f"no symbolic links here: {err}")


def test_write_replaces_a_link_rather_than_following_it(tmp_path):
    elsewhere = tmp_path / "elsewhere.png"
    elsewhere.write_bytes(b"not the writer's")
    link = tmp_path / "frames" / "frame-0001.png"
    link.parent.mkdir()
    symlink(link, elsewhere)
    png.write(link, 2, 1, bytes(range(8)))
    assert elsewhere.read_bytes() == b"not the writer's"
    assert not link.is_symlink() and decode(link.read_bytes())[3] == bytes(range(8))
    assert [f.name for f in link.parent.iterdir()] == ["frame-0001.png"]  # nothing left beside it

    (tmp_path / "frames" / "frame-0002.png").mkdir()  # a folder is not replaced
    with pytest.raises(OSError):
        png.write(tmp_path / "frames" / "frame-0002.png", 2, 1, bytes(range(8)))
    assert sorted(f.name for f in link.parent.iterdir()) == ["frame-0001.png", "frame-0002.png"]


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        png.encode(2, 2, bytes(15))
    with pytest.raises(ValueError):
        png.encode(1, 1, bytes(2), channels=2)
    with pytest.raises(ValueError):
        png.encode(0, 1, b"")
