"""The GPU's memory writers: inline-to-memory uploads and the copy engine.

The inline-to-memory methods (in the 3D and compute classes and in the inline-to-memory class) take
a line length, a line count, a destination and a pitch, then LAUNCH_DMA, then the data as words of
LOAD_INLINE_DATA; the bytes reach memory when the last word arrives. The copy engine copies lines of
bytes from one GPU address to another on LAUNCH_DMA, with the remap unit optionally rearranging or
filling components. Both write guest memory through the engine's executor. Block-linear sources and
destinations are counted and skipped for now.

Method numbers come from NVIDIA's open class headers (cla140.h, clc797.h, clc7c0.h, clc5b5.h; MIT)."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

from siicl import gpfifo

if TYPE_CHECKING:
    from siicl.gpu import Engine

INLINE = 0xA140  # the inline-to-memory class
COPY = gpfifo.DMA  # the copy class

# Inline-to-memory methods, at the same numbers in the 3D, compute and inline-to-memory classes.
LINE_LENGTH_IN, LINE_COUNT, OFFSET_OUT_UPPER, OFFSET_OUT, PITCH_OUT = 0x180, 0x184, 0x188, 0x18C, 0x190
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
KNOWN_INLINE = ((0x100, 0x104), (0x110, 0x114), *INLINE_METHODS)
KNOWN_COPY = (
    (0x100, 0x104),  # no operation
    (0x240, 0x24C),  # semaphore address and payload (released by gpfifo.Semaphores)
    (0x260, 0x268),  # source and destination physical modes (only virtual addresses are used)
    (0x300, 0x304),  # launch
    (0x400, 0x420),  # offsets, pitches, line length and count
    (0x700, 0x754),  # remap, and the block-linear surfaces (counted at launch while unsupported)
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
                address = (engine.state(OFFSET_OUT_UPPER) & 0x1FFFF) << 32 | engine.state(OFFSET_OUT)
                length, pitch = engine.state(LINE_LENGTH_IN), engine.state(PITCH_OUT)
                lines = engine.state(LINE_COUNT)
                executor.counts["inline upload"] += 1
                write_lines(engine, address, pitch, bytes(self.data[: self.size]), length, lines, "inline upload")
            else:
                executor.counts["inline upload block-linear (skipped)"] += 1
        if launch >> 4 & 3 == RELEASE_SEMAPHORE:
            address = (engine.state(SET_I2M_SEMAPHORE_A) & 0xFF) << 32 | engine.state(SET_I2M_SEMAPHORE_B) & ~3
            payload = engine.state(SET_I2M_SEMAPHORE_C)
            if launch >> 12 & 1:  # one word
                data = struct.pack("<I", payload)
            else:
                data = struct.pack("<IIQ", payload, 0, executor.semaphores.timestamp() & (1 << 64) - 1)
            executor.releases.append(gpfifo.Release(address, data, "I2M"))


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
    if not (launch >> 7 & 1 and launch >> 8 & 1):  # a block-linear source or destination
        kind = "source" if not launch >> 7 & 1 else "destination"
        executor.counts[f"copy block-linear {kind} (skipped)"] += 1
        return
    source = (state(OFFSET_IN_UPPER) & 0x1FFFF) << 32 | state(OFFSET_IN_LOWER)
    target = (state(COPY_OFFSET_OUT_UPPER) & 0x1FFFF) << 32 | state(COPY_OFFSET_OUT_LOWER)
    count = state(COPY_LINE_LENGTH_IN)
    lines = state(COPY_LINE_COUNT) if launch >> 9 & 1 else 1
    pitch_in, pitch_out = state(PITCH_IN), state(COPY_PITCH_OUT)
    remap = state(SET_REMAP_COMPONENTS) if launch >> 10 & 1 else None
    if remap is None:
        in_line = out_line = count
        selects: list[int] = []
    else:
        size, sources, targets = (remap >> 16 & 3) + 1, (remap >> 20 & 3) + 1, (remap >> 24 & 3) + 1
        selects = [remap >> 4 * i & 7 for i in range(targets)]
        if REMAP_NO_WRITE in selects:
            executor.counts["copy remap with unwritten components (skipped)"] += 1
            return
        in_line, out_line = count * sources * size, count * targets * size
    if count == 0 or lines == 0:
        return
    data = b""
    if remap is None or any(s < REMAP_CONST_A for s in selects):
        data = read_lines(engine, source, pitch_in, in_line, lines)
        if data is None:
            return
    if remap is not None:
        constants = [struct.pack("<I", state(m))[:size] for m in (SET_REMAP_CONST_A, SET_REMAP_CONST_B)]
        data = remap_components(data, count * lines, size, sources, selects, constants)
    executor.counts["copy"] += 1
    write_lines(engine, target, pitch_out, data, out_line, lines, "copy")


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
