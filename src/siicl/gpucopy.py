"""The GPU's memory writers: inline-to-memory uploads and the copy engine.

The inline-to-memory methods (in the 3D and compute classes and in the inline-to-memory class) take
a line length, a line count, a destination and a pitch, then LAUNCH_DMA, then the data as words of
LOAD_INLINE_DATA; the bytes reach memory when the last word arrives. The copy engine copies lines of
bytes from one GPU address to another on LAUNCH_DMA, with the remap unit optionally rearranging or
filling components. Both write guest memory through the engine's executor.

Either side of a copy, and the destination of an inline upload, can be a block-linear surface: a
GPU address, a width in elements (bytes, or remapped elements of the copy), a height, a depth, the
block height and depth in GOBs (log2), a layer (the depth slice copied) and an origin (the element
column and row where the rectangle starts). The rectangle's rows go through the rows of blocks they
touch: read, untiled, changed, tiled and written back (`siicl.surfaces.untile` and `tile`).
A surface with a block depth above one GOB is taken for a 3D texture and uses the older GOB order
(`siicl.surfaces.legacy_gob`); a 3D texture one GOB deep would need it too, but the copy's
registers do not tell it from a 2D surface.
Blocks wider than one GOB are counted and skipped.

Method numbers come from NVIDIA's open class headers (cla140.h, clc797.h, clc7c0.h, clc5b5.h; MIT)."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

from siicl import gpfifo, surfaces

if TYPE_CHECKING:
    from siicl.gpu import Engine

INLINE = 0xA140  # the inline-to-memory class
COPY = gpfifo.DMA  # the copy class

# Inline-to-memory methods, at the same numbers in the 3D, compute and inline-to-memory classes.
LINE_LENGTH_IN, LINE_COUNT, OFFSET_OUT_UPPER, OFFSET_OUT, PITCH_OUT = 0x180, 0x184, 0x188, 0x18C, 0x190
DST_BLOCK_SIZE, DST_ORIGIN_BYTES_X, DST_ORIGIN_SAMPLES_Y = 0x194, 0x1A8, 0x1AC  # then width 0x198 .. layer 0x1A4
LAUNCH_DMA, LOAD_INLINE_DATA = 0x1B0, 0x1B4
SET_I2M_SEMAPHORE_A, SET_I2M_SEMAPHORE_B, SET_I2M_SEMAPHORE_C = 0x1DC, 0x1E0, 0x1E4
INLINE_METHODS = ((0x180, 0x1B8), (0x1DC, 0x1E8))  # byte ranges, end excluded
RELEASE_SEMAPHORE = 2  # LAUNCH_DMA's completion type 5:4

# Copy methods.
COPY_LAUNCH_DMA = 0x300
OFFSET_IN_UPPER, OFFSET_IN_LOWER, COPY_OFFSET_OUT_UPPER, COPY_OFFSET_OUT_LOWER = 0x400, 0x404, 0x408, 0x40C
PITCH_IN, COPY_PITCH_OUT, COPY_LINE_LENGTH_IN, COPY_LINE_COUNT = 0x410, 0x414, 0x418, 0x41C
SET_REMAP_CONST_A, SET_REMAP_CONST_B, SET_REMAP_COMPONENTS = 0x700, 0x704, 0x708
REMAP_CONST_A, REMAP_CONST_B, REMAP_NO_WRITE = 4, 5, 6  # component selects; 0..3 pick a source component
SET_DST_BLOCK_SIZE, SET_SRC_BLOCK_SIZE = 0x70C, 0x728  # then width, height, depth, layer, origin (16-bit x, y)
SRC_ORIGIN_X, DST_ORIGIN_X = 0x744, 0x74C  # 32-bit origins, x then y; used when not zero
KNOWN_INLINE = ((0x100, 0x104), (0x110, 0x114), *INLINE_METHODS)
KNOWN_COPY = (
    (0x100, 0x104),  # no operation
    (0x240, 0x24C),  # semaphore address and payload (released by gpfifo.Semaphores)
    (0x260, 0x268),  # source and destination physical modes (only virtual addresses are used)
    (0x300, 0x304),  # launch
    (0x400, 0x420),  # offsets, pitches, line length and count
    (0x700, 0x754),  # remap, and the block-linear surfaces
)


class InlineUpload:
    """The inline-to-memory uploads of one engine: LAUNCH_DMA starts one, LOAD_INLINE_DATA feeds it."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.pending: int | None = None  # the LAUNCH_DMA word of the upload that waits for data
        self.size = 0
        self.data = bytearray()

    def launch_dma(self, value: int) -> None:
        if self.pending is not None:
            self.engine.executor.counts["inline upload cut short"] += 1
        self.pending, self.data = value, bytearray()
        self.size = self.engine.state(LINE_LENGTH_IN) * self.engine.state(LINE_COUNT)
        if self.size == 0:
            self._finish()

    def load(self, value: int) -> None:
        if self.pending is None:
            self.engine.executor.counts["inline data without launch"] += 1
            return
        self.data += struct.pack("<I", value)
        if len(self.data) >= self.size:
            self._finish()

    def _finish(self) -> None:
        engine, executor, launch = self.engine, self.engine.executor, self.pending
        self.pending = None
        if self.size:
            if launch & 1:  # pitch
                address = address_of(engine, OFFSET_OUT_UPPER)
                length, pitch = engine.state(LINE_LENGTH_IN), engine.state(PITCH_OUT)
                lines = engine.state(LINE_COUNT)
                executor.counts["inline upload"] += 1
                write_lines(engine, address, pitch, bytes(self.data[: self.size]), length, lines, "inline upload")
            else:
                x, y = engine.state(DST_ORIGIN_BYTES_X), engine.state(DST_ORIGIN_SAMPLES_Y)
                target = BlockLinear.from_regs(engine, DST_BLOCK_SIZE, address_of(engine, OFFSET_OUT_UPPER), x, y, 1)
                length, lines = engine.state(LINE_LENGTH_IN), engine.state(LINE_COUNT)
                if target.write(engine, bytes(self.data[: self.size]), length, lines, "inline upload block-linear"):
                    executor.counts["inline upload block-linear"] += 1
        if launch >> 4 & 3 == RELEASE_SEMAPHORE:
            address = (engine.state(SET_I2M_SEMAPHORE_A) & 0xFF) << 32 | engine.state(SET_I2M_SEMAPHORE_B) & ~3
            payload = engine.state(SET_I2M_SEMAPHORE_C)
            if launch >> 12 & 1:  # one word
                data = struct.pack("<I", payload)
            else:
                data = struct.pack("<IIQ", payload, 0, executor.semaphores.timestamp() & (1 << 64) - 1)
            executor.releases.append(gpfifo.Release(address, data, "I2M"))


def address_of(engine: Engine, upper: int) -> int:
    """The GPU address in the register pair at `upper` (bits 48:32) and `upper + 4` (31:0)."""
    return (engine.state(upper) & 0x1FFFF) << 32 | engine.state(upper + 4)


@dataclass(frozen=True)
class BlockLinear:
    """A block-linear side of a copy, in bytes: `width` and `x` are element counts times `bpp`."""

    address: int
    width: int
    height: int
    depth: int
    layer: int
    block_width_log2: int
    block_height_log2: int
    block_depth_log2: int
    x: int
    y: int

    @classmethod
    def from_regs(cls, engine: Engine, block_size: int, address: int, x: int, y: int, bpp: int) -> BlockLinear:
        """The surface whose block size register is at `block_size`; width, height, depth and layer follow it."""
        size, width, height, depth, layer = (engine.state(block_size + 4 * i) for i in range(5))
        return cls(
            address, width * bpp, height, depth, layer, size & 15, size >> 4 & 15, size >> 8 & 15, x * bpp, y
        )  # fmt: skip

    def _span(self, engine: Engine, length: int, lines: int, what: str) -> tuple[int, int, int, int] | None:
        """(address, rows of blocks, first row in the untiled image, GOBs per row) of the rows of
        blocks the rectangle touches, or None (counted) when the copy can't be made."""
        counts = engine.executor.counts
        if self.block_width_log2:
            counts[f"{what} with blocks wider than a GOB (skipped)"] += 1
            return None
        gobs_x = -(-self.width // surfaces.GOB_WIDTH)
        if self.x + length > gobs_x * surfaces.GOB_WIDTH:
            counts[f"{what} wider than the surface (skipped)"] += 1
            return None
        bh, bd = self.block_height_log2, self.block_depth_log2
        block_rows = surfaces.GOB_HEIGHT << bh
        blocks_y = -(-max(self.height, 1) // block_rows)
        row_bytes = gobs_x * (surfaces.GOB_SIZE << (bh + bd))
        first, last = self.y // block_rows, (self.y + lines - 1) // block_rows
        address = self.address + ((self.layer >> bd) * blocks_y + first) * row_bytes
        return address, last - first + 1, self.y - first * block_rows, gobs_x

    def _slice(self, rows: int, gobs_x: int) -> int:
        """Byte offset of the layer's depth slice in the untiled image of `rows` rows per slice."""
        return (self.layer & ((1 << self.block_depth_log2) - 1)) * rows * gobs_x * surfaces.GOB_WIDTH

    def read(self, engine: Engine, length: int, lines: int, what: str) -> bytes | None:
        """The rectangle of `lines` rows of `length` bytes at the origin, packed."""
        span = self._span(engine, length, lines, what)
        if span is None:
            return None
        address, blocks, row, gobs_x = span
        bh, bd = self.block_height_log2, self.block_depth_log2
        size = blocks * gobs_x * (surfaces.GOB_SIZE << (bh + bd))
        tiled = engine.executor.read(address, size)
        if tiled is None or len(tiled) != size:
            engine.executor.counts[f"{what} not mapped"] += 1
            engine.executor.once(f"{what} not mapped", f"{what} of {size} bytes at {address:#x} not mapped")
            return None
        image = surfaces.untile(tiled, gobs_x, blocks, bh, bd, bd > 0)
        pitch = gobs_x * surfaces.GOB_WIDTH
        start = self._slice((blocks * surfaces.GOB_HEIGHT) << bh, gobs_x) + row * pitch + self.x
        out = bytearray(length * lines)
        surfaces.copy_rows(memoryview(image)[start:], pitch, out, length, length, lines)
        return bytes(out)

    def write(self, engine: Engine, data: bytes, length: int, lines: int, what: str) -> bool:
        """Stores `lines` packed rows of `length` bytes from `data` at the origin."""
        span = self._span(engine, length, lines, what)
        if span is None:
            return False
        address, blocks, row, gobs_x = span
        bh, bd = self.block_height_log2, self.block_depth_log2
        size = blocks * gobs_x * (surfaces.GOB_SIZE << (bh + bd))
        executor = engine.executor
        tiled = executor.read(address, size)
        if tiled is None or len(tiled) != size:
            executor.counts[f"{what} not mapped"] += 1
            executor.once(f"{what} not mapped", f"{what} of {size} bytes at {address:#x} not mapped")
            return False
        image = surfaces.untile(tiled, gobs_x, blocks, bh, bd, bd > 0)
        pitch = gobs_x * surfaces.GOB_WIDTH
        start = self._slice((blocks * surfaces.GOB_HEIGHT) << bh, gobs_x) + row * pitch + self.x
        surfaces.copy_rows(data, length, memoryview(image)[start:], pitch, length, lines)
        if not executor.write(address, bytes(surfaces.tile(image, gobs_x, blocks, bh, bd, bd > 0))):
            executor.counts[f"{what} not mapped"] += 1
            return False
        return True


def write_lines(engine: Engine, address: int, pitch: int, data: bytes, length: int, lines: int, what: str) -> bool:
    """Writes `lines` lines of `length` bytes from `data` (packed) to lines `pitch` bytes apart."""
    executor = engine.executor
    if lines <= 1 or pitch == length:
        pieces = [(address, data)]
    else:
        pieces = [(address + i * pitch, data[i * length : (i + 1) * length]) for i in range(lines)]
    for target, piece in pieces:
        if not executor.write(target, piece):
            executor.counts[f"{what} not mapped"] += 1
            executor.once(f"{what} not mapped", f"{what} of {len(data)} bytes at {address:#x} not mapped")
            return False
    return True


def copy(engine: Engine, launch: int) -> None:
    """The copy engine's LAUNCH_DMA: copies or fills when its data transfer type is not NONE."""
    if launch & 3 == 0:
        return
    executor, state = engine.executor, engine.state
    source, target = address_of(engine, OFFSET_IN_UPPER), address_of(engine, COPY_OFFSET_OUT_UPPER)
    count = state(COPY_LINE_LENGTH_IN)
    lines = state(COPY_LINE_COUNT) if launch >> 9 & 1 else 1
    launched = getattr(executor.backend, "copy_launched", None)  # a backend that traces copies
    if launched is not None:
        launched(source, target, count, lines, launch)
    pitch_in, pitch_out = state(PITCH_IN), state(COPY_PITCH_OUT)
    remap = state(SET_REMAP_COMPONENTS) if launch >> 10 & 1 else None
    if remap is None:
        in_line = out_line = count
        bpp_in = bpp_out = 1
        selects: list[int] = []
    else:
        size, sources, targets = (remap >> 16 & 3) + 1, (remap >> 20 & 3) + 1, (remap >> 24 & 3) + 1
        selects = [remap >> 4 * i & 7 for i in range(targets)]
        if REMAP_NO_WRITE in selects:
            executor.counts["copy remap with unwritten components (skipped)"] += 1
            return
        bpp_in, bpp_out = sources * size, targets * size
        in_line, out_line = count * bpp_in, count * bpp_out
    if count == 0 or lines == 0:
        return
    data: bytes | None = b""
    if remap is None or any(s < REMAP_CONST_A for s in selects):
        if launch >> 7 & 1:
            data = read_lines(engine, source, pitch_in, in_line, lines)
        else:
            surface = copy_surface(engine, SET_SRC_BLOCK_SIZE, SRC_ORIGIN_X, source, bpp_in)
            data = surface.read(engine, in_line, lines, "copy block-linear source")
        if data is None:
            return
    if remap is not None:
        constants = [struct.pack("<I", state(m))[:size] for m in (SET_REMAP_CONST_A, SET_REMAP_CONST_B)]
        data = remap_components(data, count * lines, size, sources, selects, constants)
    if launch >> 8 & 1:
        done = write_lines(engine, target, pitch_out, data, out_line, lines, "copy")
    else:
        surface = copy_surface(engine, SET_DST_BLOCK_SIZE, DST_ORIGIN_X, target, bpp_out)
        done = surface.write(engine, data, out_line, lines, "copy block-linear destination")
    if done:
        executor.counts["copy"] += 1
        for bit, side in ((7, "source"), (8, "destination")):
            if not launch >> bit & 1:
                executor.counts[f"copy block-linear {side}"] += 1


def copy_surface(engine: Engine, block_size: int, origin: int, address: int, bpp: int) -> BlockLinear:
    """A block-linear side of the copy: the 32-bit origin registers when set, else the 16-bit ones."""
    packed = engine.state(block_size + 20)
    x, y = engine.state(origin), engine.state(origin + 4)
    if not (x or y):
        x, y = packed & 0xFFFF, packed >> 16
    return BlockLinear.from_regs(engine, block_size, address, x, y, bpp)


def read_lines(engine: Engine, address: int, pitch: int, length: int, lines: int) -> bytes | None:
    executor = engine.executor
    if lines <= 1 or pitch == length:
        data = executor.read(address, length * lines)
    else:
        parts = [executor.read(address + i * pitch, length) for i in range(lines)]
        data = None if any(p is None for p in parts) else b"".join(parts)
    if data is None or len(data) != length * lines:
        executor.counts["copy source not mapped"] += 1
        executor.once("copy source not mapped", f"copy of {length * lines} bytes from {address:#x} not mapped")
        return None
    return data


def remap_components(
    data: bytes, elements: int, size: int, sources: int, selects: list[int], constants: list[bytes]
) -> bytes:
    """The remap unit: each output element takes the selected source components or constants."""
    if all(s >= REMAP_CONST_A for s in selects):  # a fill
        return b"".join(constants[s - REMAP_CONST_A] for s in selects) * elements
    step = sources * size
    columns = []
    for s in selects:
        if s < REMAP_CONST_A:
            columns.append([data[e * step + s * size : e * step + (s + 1) * size] for e in range(elements)])
        else:
            columns.append([constants[s - REMAP_CONST_A]] * elements)
    return b"".join(b"".join(parts) for parts in zip(*columns, strict=True))
