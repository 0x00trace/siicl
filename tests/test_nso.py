import pytest

from siicl import nso
from tests.builders import build_nso

TEXT = bytes(range(256)) * 64


@pytest.mark.parametrize("compress", [True, False])
def test_reads_segments(compress):
    exe = nso.parse(build_nso(TEXT, b"rodata!", b"data!!", compress=compress))
    assert exe.segment_data("text") == TEXT
    assert exe.segment_data("rodata") == b"rodata!"
    assert exe.segment_data("data") == b"data!!"
    assert exe.segments["text"].compressed is compress
    assert exe.segments["rodata"].memory_offset == 0x4000
    assert exe.module_id == b"\x11" * 32


def test_reads_zbic_segments():
    rodata = b"".join(i.to_bytes(4, "little") for i in range(0, 200_000, 3))
    exe = nso.parse(build_nso(TEXT, rodata, b"data!!" * 100, zbic=True))
    assert exe.raw[exe.segments["text"].file_offset :][:4] == b"ZBIC"
    assert exe.segment_data("text") == TEXT
    assert exe.segment_data("rodata") == rodata
    assert exe.segment_data("data") == b"data!!" * 100


def test_rejects_damaged_zbic_segment():
    raw = bytearray(build_nso(TEXT, zbic=True))
    raw[0x100 + 20] ^= 0xFF
    with pytest.raises(nso.NsoError, match="text"):
        nso.parse(bytes(raw)).segment_data("text")


def test_rejects_zbic_segment_larger_than_its_header_says():
    raw = bytearray(build_nso(bytes(1 << 20), zbic=True))
    raw[0x18:0x1C] = (0x1000).to_bytes(4, "little")  # the text segment's size
    with pytest.raises(nso.NsoError, match="more than 4096 bytes"):
        nso.parse(bytes(raw)).segment_data("text")


def test_rejects_segment_whose_hash_does_not_match():
    raw = bytearray(build_nso(TEXT, compress=False))
    raw[0x100] ^= 0xFF
    with pytest.raises(nso.NsoError, match="SHA-256"):
        nso.parse(bytes(raw)).segment_data("text")


def test_rejects_other_files():
    with pytest.raises(nso.NsoError, match="NSO0"):
        nso.parse(b"NRO0" + bytes(0x100))
