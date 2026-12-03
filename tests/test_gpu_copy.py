"""Inline-to-memory uploads and the copy engine on synthetic pushbuffers and a synthetic memory."""

import struct

from siicl import gpu, gpucopy
from siicl.gpfifo import INCREASING, NON_INCREASING, header

THREE_D, COMPUTE, INLINE, COPY = 0, 1, 2, 3  # the subchannels the tests bind
BASE, SIZE = 0x1_0000_0000, 0x4000  # the synthetic memory's GPU address and size


class Memory:
    def __init__(self) -> None:
        self.bytes = bytearray(SIZE)

    def read(self, address: int, size: int) -> bytes | None:
        if not BASE <= address <= address + size <= BASE + SIZE:
            return None
        return bytes(self.bytes[address - BASE : address - BASE + size])

    def write(self, address: int, data: bytes) -> bool:
        if not BASE <= address <= address + len(data) <= BASE + SIZE:
            return False
        self.bytes[address - BASE : address - BASE + len(data)] = data
        return True

    def at(self, offset: int, size: int) -> bytes:
        return bytes(self.bytes[offset : offset + size])


def write(subchannel, method, *values):
    return [header(INCREASING, subchannel, method, len(values)), *values]


def run(*parts):
    memory = Memory()
    executor = gpu.Executor(read=memory.read, write=memory.write)
    bind = []
    for subchannel, klass in enumerate((gpu.THREE_D, gpu.COMPUTE, gpucopy.INLINE, gpucopy.COPY)):
        bind += write(subchannel, 0, klass)
    releases = executor.run(bind + [w for part in parts for w in part])
    return executor, memory, releases


def inline(subchannel, offset, data: bytes, lines=1, pitch=0, launch=1):
    """An inline upload of `data` (lines of equal length) to BASE + offset."""
    length = len(data) // lines
    words = struct.unpack(f"<{(len(data) + 3) // 4}I", data.ljust((len(data) + 3) & ~3, b"\0"))
    return [
        *write(subchannel, gpucopy.LINE_LENGTH_IN, length, lines, BASE >> 32, (BASE + offset) & 0xFFFF_FFFF, pitch),
        *write(subchannel, gpucopy.LAUNCH_DMA, launch),
        header(NON_INCREASING, subchannel, gpucopy.LOAD_INLINE_DATA, len(words)), *words,
    ]  # fmt: skip


def copy(source, target, length, launch, lines=1, pitch_in=0, pitch_out=0):
    return [
        *write(COPY, gpucopy.OFFSET_IN_UPPER, BASE >> 32, (BASE + source) & 0xFFFF_FFFF),
        *write(COPY, gpucopy.COPY_OFFSET_OUT_UPPER, BASE >> 32, (BASE + target) & 0xFFFF_FFFF),
        *write(COPY, gpucopy.PITCH_IN, pitch_in, pitch_out, length, lines),
        *write(COPY, gpucopy.COPY_LAUNCH_DMA, launch),
    ]


PITCH_COPY = 1 | 1 << 7 | 1 << 8  # pipelined transfer, pitch source and destination


def test_inline_uploads_reach_memory_from_each_class():
    data = bytes(range(1, 11))  # not a whole number of words
    executor, memory, _ = run(inline(THREE_D, 0x10, data), inline(COMPUTE, 0x40, data), inline(INLINE, 0x80, data))
    for offset in (0x10, 0x40, 0x80):
        assert memory.at(offset, 12) == data + b"\0\0"  # the padding of the last word is not written
    assert executor.counts["inline upload"] == 3
    assert "unknown" not in executor.stats()


def test_an_inline_upload_writes_lines_at_its_pitch():
    data = bytes(range(1, 17))
    _, memory, _ = run(inline(INLINE, 0x100, data, lines=2, pitch=0x20))
    assert memory.at(0x100, 8) == data[:8] and memory.at(0x120, 8) == data[8:]
    assert memory.at(0x108, 0x18) == bytes(0x18)


def test_an_inline_upload_waits_for_its_data_across_runs():
    data = bytes(range(1, 9))
    first, second = struct.unpack("<2I", data)
    executor, memory, _ = run(inline(THREE_D, 0, data)[:-3], write(THREE_D, gpucopy.LOAD_INLINE_DATA, first))
    assert memory.at(0, 8) == bytes(8)
    executor.run(write(THREE_D, gpucopy.LOAD_INLINE_DATA, second))
    assert memory.at(0, 8) == data


def test_an_inline_upload_releases_its_semaphore():
    semaphore = write(INLINE, gpucopy.SET_I2M_SEMAPHORE_A, BASE >> 32, (BASE + 0x200) & 0xFFFF_FFFF, 77)
    launch = 1 | gpucopy.RELEASE_SEMAPHORE << 4 | 1 << 12  # pitch, release one word
    _, _, releases = run(semaphore, inline(INLINE, 0, b"abcd", launch=launch))
    assert [(r.address, r.data, r.source) for r in releases] == [(BASE + 0x200, struct.pack("<I", 77), "I2M")]


def test_a_block_linear_upload_is_counted_and_skipped():
    executor, memory, _ = run(inline(COMPUTE, 0, b"abcdefgh", launch=0))
    assert memory.at(0, 8) == bytes(8)
    assert executor.counts["inline upload block-linear (skipped)"] == 1


def test_the_copy_engine_copies_a_buffer():
    data = bytes(range(100))
    executor, memory, _ = run(inline(INLINE, 0, data), copy(0, 0x1000, len(data), PITCH_COPY))
    assert memory.at(0x1000, 100) == data and memory.at(0x1064, 4) == bytes(4)
    assert executor.counts["copy"] == 1


def test_the_copy_engine_copies_lines_between_pitches():
    data = bytes(range(64))
    multi_line = PITCH_COPY | 1 << 9
    _, memory, _ = run(inline(INLINE, 0, data), copy(0, 0x1000, 8, multi_line, lines=4, pitch_in=16, pitch_out=8))
    assert memory.at(0x1000, 32) == b"".join(data[16 * i : 16 * i + 8] for i in range(4))
    assert memory.at(0x1020, 8) == bytes(8)


def test_the_copy_engine_fills_with_a_remap_constant():
    remap = gpucopy.REMAP_CONST_A | 3 << 16  # x from constant A, four-byte components, one of each
    parts = write(COPY, gpucopy.SET_REMAP_CONST_A, 0xDEADBEEF, 0, remap)
    _, memory, _ = run(parts, copy(0, 0x800, 4, PITCH_COPY | 1 << 10))  # four elements
    assert memory.at(0x800, 20) == struct.pack("<I", 0xDEADBEEF) * 4 + bytes(4)


def test_the_copy_engine_swaps_components_with_the_remap():
    data = bytes(range(8))  # two elements of two two-byte components
    remap = 1 | 0 << 4 | 1 << 16 | 1 << 20 | 1 << 24  # x <- y, y <- x
    parts = write(COPY, gpucopy.SET_REMAP_COMPONENTS, remap)
    _, memory, _ = run(inline(INLINE, 0, data), parts, copy(0, 0x100, 2, PITCH_COPY | 1 << 10))
    assert memory.at(0x100, 8) == bytes([2, 3, 0, 1, 6, 7, 4, 5])


def test_the_copy_engine_counts_what_it_skips():
    executor, memory, releases = run(
        copy(0, 0x100, 16, 1 | 1 << 8),  # block-linear source
        copy(SIZE, 0x100, 16, PITCH_COPY),  # unmapped source
        write(COPY, gpucopy.SET_REMAP_CONST_A + 0x8, gpucopy.REMAP_NO_WRITE),
        copy(0, 0x100, 16, PITCH_COPY | 1 << 10),
        write(COPY, 0x600, 1),  # a method the copy engine does not know
    )
    assert memory.at(0x100, 16) == bytes(16)
    assert executor.counts["copy block-linear source (skipped)"] == 1
    assert executor.counts["copy source not mapped"] == 1
    assert executor.counts["copy remap with unwritten components (skipped)"] == 1
    assert executor.counts["copy"] == 0
    stats = executor.stats()
    assert f"unknown methods {gpucopy.COPY:#x}:0x600" in stats and "not mapped" in stats


def test_the_copy_engine_semaphore_is_still_released_once():
    semaphore = write(COPY, 0x240, BASE >> 32, (BASE + 0x300) & 0xFFFF_FFFF, 5)
    _, memory, releases = run(semaphore, copy(0, 0x100, 4, PITCH_COPY | 1 << 3))  # release one word
    assert [(r.address, r.data) for r in releases] == [(BASE + 0x300, struct.pack("<I", 5))]
