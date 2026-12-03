"""Inline-to-memory uploads and the copy engine on synthetic pushbuffers and a synthetic memory."""

import struct

from siicl import gpu, gpucopy, surfaces
from siicl.gpfifo import INCREASING, NON_INCREASING, header

THREE_D, COMPUTE, INLINE, COPY = 0, 1, 2, 3  # the subchannels the tests bind
BASE, SIZE = 0x1_0000_0000, 0x10000  # the synthetic memory's GPU address and size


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


def run(*parts, backend=None):
    memory = Memory()
    executor = gpu.Executor(read=memory.read, write=memory.write, backend=backend or gpu.NullBackend())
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


BYTE = surfaces.Format("R8", 9, 1)  # one-byte elements for the reference layouts
SURFACE = 0x8000  # where the tests put block-linear surfaces


def noise(n: int, seed: int = 7) -> bytes:
    """Bytes 1..255 (never 0, so untouched memory stays distinguishable)."""
    out, x = bytearray(n), seed
    for i in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out[i] = 1 + (x >> 16) % 255
    return bytes(out)


def bl_offset(width: int, bh: int, x: int, y: int) -> int:
    """The GOB formula: byte offset of byte column `x` of row `y` in a block-linear surface `width`
    bytes wide whose blocks are one GOB wide, `1 << bh` GOBs high and one deep."""
    gobs_x, block_rows = -(-width // 64), 8 << bh
    block = (y // block_rows) * gobs_x + x // 64
    return block * (512 << bh) + (y % block_rows // 8) * 512 + surfaces.gob_offset(x % 64, y % 8)


def block_regs(method, bh, width, height, depth=1, layer=0, origin=0, bd=0, subchannel=COPY):
    return write(subchannel, method, 1 << 12 | bd << 8 | bh << 4, width, height, depth, layer, origin)


BL_TO_PITCH, PITCH_TO_BL = 1 | 1 << 8 | 1 << 9, 1 | 1 << 7 | 1 << 9  # multi-line, one side block-linear


def test_a_pitch_copy_into_a_block_linear_surface_matches_swizzle():
    width, height, bh = 128, 32, 1  # two GOBs wide, blocks two GOBs high
    data = noise(width * height)
    desc = surfaces.SurfaceDesc(BASE + SURFACE, width, height, BYTE, block_height_log2=bh)
    executor, memory, _ = run(
        inline(INLINE, 0, data),
        block_regs(gpucopy.SET_DST_BLOCK_SIZE, bh, width, height),
        copy(0, SURFACE, width, PITCH_TO_BL, lines=height, pitch_in=width),
    )
    assert memory.at(SURFACE, surfaces.surface_size(desc)) == bytes(surfaces.swizzle(data, desc))
    assert executor.counts["copy block-linear destination"] == 1 and executor.counts["copy"] == 1


def test_a_block_linear_surface_copies_out_to_pitch_rows():
    width, height, bh = 64, 64, 2  # blocks four GOBs high
    data = noise(width * height, seed=3)
    desc = surfaces.SurfaceDesc(BASE + SURFACE, width, height, BYTE, block_height_log2=bh)
    executor, memory, _ = run(
        inline(INLINE, SURFACE, bytes(surfaces.swizzle(data, desc))),
        block_regs(gpucopy.SET_SRC_BLOCK_SIZE, bh, width, height),
        copy(SURFACE, 0x100, width, BL_TO_PITCH, lines=height, pitch_out=width),
    )
    assert memory.at(0x100, len(data)) == data
    assert executor.counts["copy block-linear source"] == 1


def test_a_sub_rectangle_lands_at_its_origin():
    width, height, bh = 128, 32, 1
    rect = noise(20 * 5, seed=5)  # 20 bytes by 5 rows at (50, 13): across GOBs and rows of blocks
    for origin in (
        block_regs(gpucopy.SET_DST_BLOCK_SIZE, bh, width, height, origin=13 << 16 | 50),
        block_regs(gpucopy.SET_DST_BLOCK_SIZE, bh, width, height) + write(COPY, gpucopy.DST_ORIGIN_X, 50, 13),
    ):
        _, memory, _ = run(inline(INLINE, 0, rect), origin, copy(0, SURFACE, 20, PITCH_TO_BL, lines=5, pitch_in=20))
        expected = bytearray(width * height)
        for j in range(5):
            for i in range(20):
                expected[bl_offset(width, bh, 50 + i, 13 + j)] = rect[j * 20 + i]
        assert memory.at(SURFACE, len(expected)) == bytes(expected)


def test_a_sub_rectangle_reads_from_its_origin():
    width, height, bh = 128, 48, 1
    surface = noise(width * height, seed=9)
    _, memory, _ = run(
        inline(INLINE, SURFACE, surface),
        block_regs(gpucopy.SET_SRC_BLOCK_SIZE, bh, width, height, origin=30 << 16 | 60),
        copy(SURFACE, 0x100, 8, BL_TO_PITCH, lines=4, pitch_out=8),
    )
    expected = bytes(surface[bl_offset(width, bh, 60 + i, 30 + j)] for j in range(4) for i in range(8))
    assert memory.at(0x100, 32) == expected


def test_layers_select_depth_slices_of_a_3d_surface():
    width, height, depth, bh, bd = 64, 16, 2, 1, 1  # blocks two GOBs high and two slices deep
    data = noise(width * height * depth, seed=11)
    desc = surfaces.SurfaceDesc(BASE + SURFACE, width, height, BYTE, depth, block_height_log2=bh, block_depth_log2=bd)
    slice_bytes = width * height
    parts = []
    for z in range(depth):
        parts += block_regs(gpucopy.SET_DST_BLOCK_SIZE, bh, width, height, depth, layer=z, bd=bd)
        parts += copy(z * slice_bytes, SURFACE, width, PITCH_TO_BL, lines=height, pitch_in=width)
    _, memory, _ = run(inline(INLINE, 0, data), parts)
    assert memory.at(SURFACE, surfaces.surface_size(desc)) == bytes(surfaces.swizzle(data, desc))


def test_a_remapped_copy_counts_the_surface_in_elements():
    remap = 0 | 3 << 16  # x <- x, four-byte components, one source and one destination component
    elements = noise(8 * 4, seed=13)  # eight four-byte elements written at element (3, 9)
    _, memory, _ = run(
        inline(INLINE, 0, elements),
        write(COPY, gpucopy.SET_REMAP_COMPONENTS, remap),
        block_regs(gpucopy.SET_DST_BLOCK_SIZE, 0, 32, 16, origin=9 << 16 | 3),  # 32 elements wide
        copy(0, SURFACE, 8, 1 | 1 << 7 | 1 << 10),
    )
    expected = bytearray(128 * 16)
    for i in range(32):
        expected[bl_offset(128, 0, 12 + i, 9)] = elements[i]
    assert memory.at(SURFACE, len(expected)) == bytes(expected)


def test_an_inline_upload_into_a_block_linear_surface():
    width, height, bh = 64, 16, 1
    data = noise(16 * 3, seed=17)  # 16 bytes by 3 rows at (40, 6)
    regs = write(INLINE, gpucopy.DST_BLOCK_SIZE, bh << 4, width, height, 1, 0, 40, 6)
    executor, memory, _ = run(regs, inline(INLINE, SURFACE, data, lines=3, launch=0))
    expected = bytearray(width * height)
    for j in range(3):
        for i in range(16):
            expected[bl_offset(width, bh, 40 + i, 6 + j)] = data[j * 16 + i]
    assert memory.at(SURFACE, len(expected)) == bytes(expected)
    assert executor.counts["inline upload block-linear"] == 1


def test_the_copy_engine_copies_a_buffer():
    data = bytes(range(100))
    executor, memory, _ = run(inline(INLINE, 0, data), copy(0, 0x1000, len(data), PITCH_COPY))
    assert memory.at(0x1000, 100) == data and memory.at(0x1064, 4) == bytes(4)
    assert executor.counts["copy"] == 1


class CopyWatcher(gpu.NullBackend):
    """A backend that keeps the copies the copy engine launches, as the Vulkan one traces them."""

    def __init__(self) -> None:
        super().__init__()
        self.copies: list[tuple[int, ...]] = []

    def copy_launched(self, source, target, count, lines, launch):
        self.copies.append((source, target, count, lines, launch))


def test_a_backend_that_traces_copies_is_told_of_each_copy_launched():
    watcher, multi_line = CopyWatcher(), PITCH_COPY | 1 << 9
    run(
        copy(0, 0x1000, 100, PITCH_COPY),
        copy(0, 0x2000, 8, multi_line, lines=4, pitch_in=16, pitch_out=8),
        copy(0, 0x3000, 4, 0),  # no data transfer: not a copy
        backend=watcher,
    )
    assert watcher.copies == [(BASE, BASE + 0x1000, 100, 1, PITCH_COPY), (BASE, BASE + 0x2000, 8, 4, multi_line)]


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
        write(COPY, gpucopy.SET_SRC_BLOCK_SIZE, 1, 64, 8, 1),
        copy(0, 0x100, 16, 1 | 1 << 8),  # block-linear source with blocks two GOBs wide
        write(COPY, gpucopy.SET_SRC_BLOCK_SIZE, 0, 64, 8, 1, 0, 64),
        copy(0, 0x100, 16, 1 | 1 << 8),  # wider than the 64-byte surface at origin x 64
        copy(SIZE, 0x100, 16, PITCH_COPY),  # unmapped source
        write(COPY, gpucopy.SET_REMAP_CONST_A + 0x8, gpucopy.REMAP_NO_WRITE),
        copy(0, 0x100, 16, PITCH_COPY | 1 << 10),
        write(COPY, 0x600, 1),  # a method the copy engine does not know
    )
    assert memory.at(0x100, 16) == bytes(16)
    assert executor.counts["copy block-linear source with blocks wider than a GOB (skipped)"] == 1
    assert executor.counts["copy block-linear source wider than the surface (skipped)"] == 1
    assert executor.counts["copy source not mapped"] == 1
    assert executor.counts["copy remap with unwritten components (skipped)"] == 1
    assert executor.counts["copy"] == 0
    stats = executor.stats()
    assert f"unknown methods {gpucopy.COPY:#x}:0x600" in stats and "not mapped" in stats


def test_the_copy_engine_semaphore_is_still_released_once():
    semaphore = write(COPY, 0x240, BASE >> 32, (BASE + 0x300) & 0xFFFF_FFFF, 5)
    _, memory, releases = run(semaphore, copy(0, 0x100, 4, PITCH_COPY | 1 << 3))  # release one word
    assert [(r.address, r.data) for r in releases] == [(BASE + 0x300, struct.pack("<I", 5))]
