"""A reader for the GPU's command stream: GPFIFO entries and the pushbuffers they point to.

A channel's work is a list of GPFIFO entries, 8 bytes each. An entry names a run of 32-bit words in
GPU memory (a pushbuffer segment): the low 40 bits hold its address (word-aligned), bit 41 marks a
subroutine rather than the main buffer, bits 42-62 hold the length in words, and bit 63 asks the GPU
to finish this segment before it fetches the next.

The words are method headers, each followed by the values it writes (the Fermi-and-later format of
NVIDIA's open GPU documentation, used unchanged since Maxwell). A header holds a method address in
bits 0-12 (in words; the byte address in NVIDIA's class headers is four times it), a subchannel in
bits 13-15, a count in bits 16-28 and an opcode in bits 29-31:

- 1, increasing: count values to consecutive methods;
- 3, non-increasing: count values to the same method;
- 5, increase once: the first value to the method, the rest to the next one;
- 4, immediate: no values follow, and bits 16-28 are the value itself;
- 0 and 2 with bits 16-17 clear: the older increasing and non-increasing forms, with the method's
  byte address in bits 2-12 and the count in bits 18-28; 0 with bits 16-17 set changes the subdevice
  mask, and an all-zero word does nothing;
- 7 ends the segment.

Each subchannel addresses one engine object. Methods below 0x100 (bytes) go to the channel itself
(the "host" class), whatever the subchannel; method 0, SET_OBJECT, binds the subchannel to the class
in the low 16 bits of its value, and later methods of that subchannel go to that class's engine.
"""

from __future__ import annotations

import struct
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

HOST_METHODS = 0x100  # byte addresses below this go to the channel's host class
SET_OBJECT = 0x0

INCREASING_OLD, INCREASING, NON_INCREASING_OLD, NON_INCREASING = 0, 1, 2, 3
IMMEDIATE, INCREASE_ONCE, END_SEGMENT = 4, 5, 7

# Short names of the classes the Switch 2's GPU reports (see nv.CHARACTERISTICS).
CLASS_NAMES = {
    0x902D: "2D",
    0xA140: "I2M",
    0xC76F: "GPFIFO",
    0xC797: "3D",
    0xC7B5: "DMA",
    0xC7C0: "compute",
}


def class_name(number: int | None) -> str:
    if number is None:
        return "host"
    name = CLASS_NAMES.get(number)
    return f"{name} {number:#06x}" if name else f"class {number:#06x}"


@dataclass(frozen=True)
class Entry:
    address: int  # GPU address of the segment's first word
    words: int  # its length in 32-bit words
    subroutine: bool  # bit 41: not part of the main pushbuffer
    sync: bool  # bit 63: the GPU finishes this segment before fetching the next

    @classmethod
    def unpack(cls, raw: int) -> Entry:
        return cls(raw & 0xFF_FFFF_FFFC, (raw >> 42) & 0x1F_FFFF, bool(raw >> 41 & 1), bool(raw >> 63))

    def pack(self) -> int:
        return self.address | self.subroutine << 41 | self.words << 42 | self.sync << 63


def parse_entries(data: bytes) -> list[Entry]:
    return [Entry.unpack(raw) for (raw,) in struct.iter_unpack("<Q", data[: len(data) // 8 * 8])]


def header(opcode: int, subchannel: int, method: int, count: int) -> int:
    """A method header in the current format: method is a byte address, count the number of values
    (or the value itself for an immediate)."""
    return opcode << 29 | (count & 0x1FFF) << 16 | (subchannel & 7) << 13 | (method >> 2) & 0x1FFF


@dataclass(frozen=True)
class Write:
    """One value written to one method of a subchannel."""

    subchannel: int
    method: int  # byte address
    value: int


@dataclass
class Decoder:
    """Decodes a channel's pushbuffer words into method writes. It keeps its state between segments
    and submits, as the GPU does: subchannel bindings and a method whose values are still to come."""

    bindings: dict[int, int] = field(default_factory=dict)  # subchannel -> class
    counts: Counter = field(default_factory=Counter)  # (class or None for host, method) -> writes
    errors: list[str] = field(default_factory=list)
    # The method under way: (opcode, subchannel, method, values left, values seen)
    _pending: tuple[int, int, int, int, int] | None = None

    def target(self, subchannel: int, method: int) -> int | None:
        """The class a write goes to: None for the host class, else the subchannel's class (-1 unbound)."""
        if method < HOST_METHODS:
            return None
        return self.bindings.get(subchannel, -1)

    def _emit(self, subchannel: int, method: int, value: int) -> Write:
        if method == SET_OBJECT:
            self.bindings[subchannel] = value & 0xFFFF
        self.counts[(self.target(subchannel, method), method)] += 1
        return Write(subchannel, method, value)

    def decode(self, words: list[int] | tuple[int, ...]) -> Iterator[Write]:
        for word in words:
            if self._pending is not None:
                opcode, subchannel, method, left, seen = self._pending
                if opcode in (INCREASING, INCREASING_OLD):
                    address = method + 4 * seen
                elif opcode == INCREASE_ONCE:
                    address = method + (4 if seen else 0)
                else:
                    address = method
                yield self._emit(subchannel, address, word)
                self._pending = (opcode, subchannel, method, left - 1, seen + 1) if left > 1 else None
                continue
            opcode = word >> 29
            subchannel = (word >> 13) & 7
            if opcode in (INCREASING, NON_INCREASING, INCREASE_ONCE):
                count = (word >> 16) & 0x1FFF
                if count:
                    self._pending = (opcode, subchannel, (word & 0x1FFF) << 2, count, 0)
            elif opcode == IMMEDIATE:
                yield self._emit(subchannel, (word & 0x1FFF) << 2, (word >> 16) & 0x1FFF)
            elif opcode in (INCREASING_OLD, NON_INCREASING_OLD):
                if word == 0 or (word >> 16) & 3:
                    continue  # a no-op, or a subdevice mask operation
                count = (word >> 18) & 0x7FF
                if count:
                    self._pending = (opcode, subchannel, word & 0x1FFC, count, 0)
            elif opcode == END_SEGMENT:
                return
            else:
                self.errors.append(f"reserved opcode in word {word:#010x}")
                return

    def summary(self) -> str:
        """The writes counted so far, by class and method: '3D 0xc797: 0x200 x4, 0x204 x1; ...'."""
        by_class: dict[int | None, list[tuple[int, int]]] = {}
        for (klass, method), n in self.counts.items():
            by_class.setdefault(klass, []).append((method, n))

        def order(klass):
            return (klass is not None, klass or 0)

        parts = []
        for klass in sorted(by_class, key=order):
            name = "unbound" if klass == -1 else class_name(klass)
            methods = ", ".join(f"{m:#x} x{n}" for m, n in sorted(by_class[klass]))
            parts.append(f"{name}: {methods}")
        return "; ".join(parts)


def read_segments(entries: list[Entry], read: Callable[[int, int], bytes | None]) -> Iterator[tuple[Entry, list]]:
    """The words of each entry, read through read(GPU address, size); None for an entry not mapped."""
    for entry in entries:
        data = read(entry.address, entry.words * 4)
        yield entry, None if data is None else list(struct.unpack(f"<{entry.words}I", data))
