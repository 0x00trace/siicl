import hashlib
import struct
import tracemalloc

import pytest

from siicl import nup
from tests.builders import build_nup

FILES = [
    ("exefs/main", b"main code " * 100, True),
    ("exefs/main.npdm", b"META....", True),
    ("romfs/data.bin", b"\x00\x01\x02" * 50, False),
]


@pytest.fixture
def nup_path(tmp_path):
    p = tmp_path / "sample.nup"
    p.write_bytes(build_nup(FILES, metadata=[(1, b"META"), (5, b"Name")]))
    return p


def test_lists_files_with_directory_paths(nup_path):
    with nup.NupReader(nup_path) as r:
        assert [f.path for f in r.files] == ["exefs/main", "exefs/main.npdm", "romfs/data.bin"]
        assert r.info.title_id == 0x0400_0000_0000_1000
        assert r.info.version == 1
        assert r.find("romfs/data.bin").compression == nup.COMPRESSION_NONE


def test_reads_and_verifies_each_file(nup_path):
    with nup.NupReader(nup_path) as r:
        for path, data, _ in FILES:
            assert r.read(r.find(path)) == data


def test_reads_metadata_records(nup_path):
    with nup.NupReader(nup_path) as r:
        assert [(m.kind, m.data) for m in r.metadata()] == [(1, b"META"), (5, b"Name")]


def test_rejects_damaged_table_of_contents(tmp_path):
    raw = bytearray(build_nup(FILES))
    raw[0x80 + 0x30] ^= 0xFF  # title ID byte; the TOC hash no longer matches
    p = tmp_path / "bad.nup"
    p.write_bytes(raw)
    with pytest.raises(nup.NupError, match="SHA-256"):
        nup.NupReader(p)


def test_rejects_file_whose_hash_does_not_match(tmp_path):
    raw = bytearray(build_nup(FILES))
    p = tmp_path / "bad.nup"
    with nup.NupReader(_write(p, raw)) as r:
        entry = r.find("romfs/data.bin")
    raw[entry.offset] ^= 0xFF
    with nup.NupReader(_write(p, raw)) as r, pytest.raises(nup.NupError, match="SHA-256"):
        r.read(r.find("romfs/data.bin"))


def test_refuses_reads_over_the_limit(nup_path):
    with nup.NupReader(nup_path) as r, pytest.raises(nup.NupError, match="read limit"):
        r.read(r.find("exefs/main"), max_size=10)


def test_rejects_other_files(tmp_path):
    p = tmp_path / "x.nup"
    p.write_bytes(b"PFS0" + bytes(200))
    with pytest.raises(nup.NupError, match="not a NUP"):
        nup.NupReader(p)


BASE = [
    ("stray", b"left by the dumping host", False),
    ("exefs/main", b"old code " * 50, True),
    ("exefs/main.npdm", b"META old", True),
    ("romfs/data.bin", b"old data", False),
    ("romfs/removed.bin", b"only in the game as released", False),
]
UPDATE = [
    ("exefs/main", b"new code " * 60, True),
    ("exefs/main.npdm", b"META new", True),
    ("romfs/data.bin", b"new data", False),
    ("romfs/sub/added.bin", b"only in the update", False),
]


def test_a_container_with_an_update_runs_the_update(tmp_path):
    p = tmp_path / "updated.nup"
    raw = build_nup(
        BASE,
        version=0,
        kind=0,
        metadata=[(1, b"META old")],
        updates=[(0x0400_0000_0000_1800, 0x20000, UPDATE, [(1, b"META new"), (8, b"Name")])],
    )
    p.write_bytes(raw)
    with nup.NupReader(p) as r:
        base, update = r.info.contents
        assert (base.program_id, base.version, base.kind) == (0x0400_0000_0000_1000, 0, 0)
        assert (update.program_id, update.version, update.kind) == (0x0400_0000_0000_1800, 0x20000, 1)
        assert [f.path for f in base.files] == [path for path, _, _ in BASE]
        assert r.info.current is update
        assert r.info.title_id == 0x0400_0000_0000_1000
        assert [f.path for f in r.files] == [path for path, _, _ in UPDATE]
        for path, data, _ in UPDATE:
            assert r.read(r.find(path)) == data
        assert [(m.kind, m.data) for m in r.metadata()] == [(1, b"META new"), (8, b"Name")]


def test_the_newest_content_runs_whatever_its_place(tmp_path):
    p = tmp_path / "updated.nup"
    p.write_bytes(build_nup(UPDATE, version=0x20000, updates=[(0x0400_0000_0000_1000, 0x10000, BASE, [])]))
    with nup.NupReader(p) as r:
        assert r.info.current is r.info.contents[0]
        assert r.read(r.find("exefs/main")) == b"new code " * 60


def test_rejects_a_content_whose_root_does_not_exist(tmp_path):
    raw = bytearray(build_nup(BASE, updates=[(0x0400_0000_0000_1800, 0x20000, UPDATE, [])]))
    struct.pack_into("<I", raw, 0x80 + 0x70 + 0x08, 999)  # the second content's root directory
    raw[0x18:0x38] = hashlib.sha256(raw[0x80 : 0x80 + struct.unpack_from("<Q", raw, 0x10)[0]]).digest()
    p = tmp_path / "bad.nup"
    p.write_bytes(bytes(raw))
    with pytest.raises(nup.NupError, match="directory that does not exist"):
        nup.NupReader(p)


def test_rejects_contents_whose_roots_are_swapped(tmp_path):
    raw = bytearray(build_nup(BASE, version=0, updates=[(0x0400_0000_0000_1800, 0x20000, UPDATE, [])]))
    first, second = struct.unpack_from("<I", raw, 0x80 + 0x38)[0], struct.unpack_from("<I", raw, 0x80 + 0x78)[0]
    struct.pack_into("<I", raw, 0x80 + 0x38, second)  # the game's record names the update's tree
    struct.pack_into("<I", raw, 0x80 + 0x78, first)  # and the update's the game's
    raw[0x18:0x38] = hashlib.sha256(raw[0x80 : 0x80 + struct.unpack_from("<Q", raw, 0x10)[0]]).digest()
    p = _write(tmp_path / "bad.nup", raw)
    with pytest.raises(nup.NupError, match="not in its tree"):
        nup.NupReader(p)


def test_rejects_a_directory_in_two_contents(tmp_path):
    raw = bytearray(build_nup(BASE, updates=[(0x0400_0000_0000_1800, 0x20000, UPDATE, [])]))
    struct.pack_into("<I", raw, 0x80 + 0x70 + 0x08, 0)  # the second content's root is the first's
    raw[0x18:0x38] = hashlib.sha256(raw[0x80 : 0x80 + struct.unpack_from("<Q", raw, 0x10)[0]]).digest()
    p = tmp_path / "bad.nup"
    p.write_bytes(bytes(raw))
    with pytest.raises(nup.NupError, match="two contents"):
        nup.NupReader(p)


def test_rejects_a_file_entry_that_no_directory_holds(tmp_path):
    raw = bytearray(build_nup(FILES))
    struct.pack_into("<I", raw, 0x80 + 0x70 + 2 * 0x18 + 0x0C, 0)  # the romfs directory loses its file
    raw[0x18:0x38] = hashlib.sha256(raw[0x80 : 0x80 + struct.unpack_from("<Q", raw, 0x10)[0]]).digest()
    p = tmp_path / "bad.nup"
    p.write_bytes(bytes(raw))
    with pytest.raises(nup.NupError, match="no content's tree"):
        nup.NupReader(p)


def test_rejects_a_file_entry_in_two_places(tmp_path):
    raw = bytearray(build_nup(FILES))
    nodes_off = 0x80 + 0x70 + 3 * 0x18 + len(FILES) * 0x50
    struct.pack_into("<I", raw, nodes_off + 4 * 4, 4)  # romfs holds main.npdm again, and not data.bin
    raw[0x18:0x38] = hashlib.sha256(raw[0x80 : 0x80 + struct.unpack_from("<Q", raw, 0x10)[0]]).digest()
    p = tmp_path / "bad.nup"
    p.write_bytes(bytes(raw))
    with pytest.raises(nup.NupError, match="two places"):
        nup.NupReader(p)


def test_reads_an_empty_directory_whatever_its_first_child(tmp_path):
    raw = bytearray(build_nup(FILES))
    exefs, romfs = 0x80 + 0x70 + 0x18, 0x80 + 0x70 + 2 * 0x18
    struct.pack_into("<I", raw, exefs + 0x0C, 3)  # exefs takes romfs's file as its third child
    struct.pack_into("<II", raw, romfs + 0x08, 0xFFFF_FFFF, 0)  # romfs is empty, its first child unused
    raw[0x18:0x38] = hashlib.sha256(raw[0x80 : 0x80 + struct.unpack_from("<Q", raw, 0x10)[0]]).digest()
    with nup.NupReader(_write(tmp_path / "empty.nup", raw)) as r:
        assert [f.path for f in r.files] == ["exefs/main", "exefs/main.npdm", "exefs/data.bin"]


def test_rejects_a_gap_after_the_child_list(tmp_path):
    p = _write(tmp_path / "gap.nup", _widen_child_list(build_nup(FILES), 4))
    with pytest.raises(nup.NupError, match="child list does not end"):
        nup.NupReader(p)


def test_refuses_a_repeated_directory_before_building_its_paths(tmp_path):
    many = [(f"romfs/{i}", b"", False) for i in range(400)]
    raw = bytearray(build_nup([*many, ("d" * 100_000 + "/f", b"", False)]))
    toc_size = struct.unpack_from("<Q", raw, 0x10)[0]
    nodes_off = 0x80 + 0x30 + 0x40 + 3 * 0x18 + 401 * 0x50
    for i in range(400):  # every child of romfs is the directory with the long name, record 2
        struct.pack_into("<I", raw, nodes_off + 4 * (2 + i), 2)
    raw[0x18:0x38] = hashlib.sha256(raw[0x80 : 0x80 + toc_size]).digest()
    p = _write(tmp_path / "bad.nup", raw)
    tracemalloc.start()
    try:
        with pytest.raises(nup.NupError, match="directory"):
            nup.NupReader(p)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 8 << 20


def test_builds_a_directory_path_only_when_it_visits_the_directory(tmp_path):
    long = "d" * 100_000
    raw = bytearray(build_nup([(f"{long}/c{i}/f", b"", False) for i in range(400)]))
    for i in range(400):  # records 2 to 401 are the long directory's children: empty them
        struct.pack_into("<I", raw, 0x80 + 0x70 + (2 + i) * 0x18 + 0x0C, 0)
    raw[0x18:0x38] = hashlib.sha256(raw[0x80 : 0x80 + struct.unpack_from("<Q", raw, 0x10)[0]]).digest()
    p = _write(tmp_path / "bad.nup", raw)
    tracemalloc.start()
    try:
        with pytest.raises(nup.NupError, match="no content's tree"):
            nup.NupReader(p)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 8 << 20


def test_declares_its_own_size(tmp_path):
    p = tmp_path / "small.nup"
    p.write_bytes(build_nup([("romfs/one", b"1", False)]))
    with nup.NupReader(p) as r:
        assert r.info.file_size == p.stat().st_size


def _widen_child_list(raw: bytes, extra: int) -> bytes:
    """The container with `extra` zero bytes between the child list and the string table."""
    toc_size = struct.unpack_from("<Q", raw, 0x10)[0]
    toc = bytearray(raw[0x80 : 0x80 + toc_size])
    contents, dirs = struct.unpack_from("<II", toc, 0x04)
    files = struct.unpack_from("<Q", toc, 0x10)[0]
    str_off = struct.unpack_from("<Q", toc, 0x18)[0]
    toc[str_off:str_off] = bytes(extra)
    toc += bytes(-len(toc) % 16)
    delta = len(toc) - toc_size
    struct.pack_into("<Q", toc, 0x18, str_off + extra)
    for i in range(contents):
        o = 0x30 + i * 0x40 + 0x20
        if meta := struct.unpack_from("<Q", toc, o)[0]:
            struct.pack_into("<Q", toc, o, meta + delta)
    files_off = 0x30 + contents * 0x40 + dirs * 0x18
    for i in range(files):
        o = files_off + i * 0x50 + 0x10
        struct.pack_into("<Q", toc, o, struct.unpack_from("<Q", toc, o)[0] + delta)
    header = bytearray(raw[:0x80])
    struct.pack_into("<Q", header, 0x10, len(toc))
    header[0x18:0x38] = hashlib.sha256(toc).digest()
    data_off, total = struct.unpack_from("<QQ", header, 0x38)
    struct.pack_into("<QQ", header, 0x38, data_off + delta, total + delta)
    return bytes(header + toc + raw[0x80 + toc_size :])


def _write(p, raw):
    p.write_bytes(bytes(raw))
    return p
