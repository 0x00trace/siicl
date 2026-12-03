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


@dataclass(frozen=True)
class Release:
    """Bytes the GPU writes to memory when a semaphore is released: the payload, alone or with a timestamp."""

    address: int  # GPU address
    data: bytes
    source: str  # the class that released it

    def __str__(self) -> str:
        size = "" if len(self.data) == 4 else f" ({len(self.data)} bytes)"
        return f"{self.source} {self.address:#x} <- {int.from_bytes(self.data[:4], 'little'):#x}{size}"


# Semaphore methods, from NVIDIA's open class headers. The host class: SEMAPHOREA-D (the address's
# upper 8 bits, its lower 32 bits, the payload, the operation) and the newer SEM_ADDR_LO..SEM_EXECUTE.
HOST_SEMAPHORE_A, HOST_SEMAPHORE_B, HOST_SEMAPHORE_C, HOST_SEMAPHORE_D = 0x10, 0x14, 0x18, 0x1C
HOST_SEM_ADDR_LO, HOST_SEM_ADDR_HI, HOST_SEM_PAYLOAD_LO, HOST_SEM_PAYLOAD_HI, HOST_SEM_EXECUTE = (
    0x5C, 0x60, 0x64, 0x68, 0x6C,
)  # fmt: skip
# The 3D class's report semaphore and the copy engine's semaphore, released by LAUNCH_DMA.
REPORT_SEMAPHORE_A, REPORT_SEMAPHORE_B, REPORT_SEMAPHORE_C, REPORT_SEMAPHORE_D = 0x1B00, 0x1B04, 0x1B08, 0x1B0C
DMA_SEMAPHORE_A, DMA_SEMAPHORE_B, DMA_SEMAPHORE_PAYLOAD, DMA_LAUNCH = 0x240, 0x244, 0x248, 0x300
THREE_D, DMA = 0xC797, 0xC7B5


@dataclass
class Semaphores:
    """Follows a channel's method writes and returns the semaphore releases among them, so that siicl,
    which draws nothing yet, can still write the values the game waits for. Acquires return nothing:
    siicl's earlier work has always finished. timestamp() gives the GPU time in nanoseconds."""

    decoder: Decoder
    timestamp: Callable[[], int] = lambda: 0
    registers: dict[tuple[int | None, int], int] = field(default_factory=dict)  # (class, method) -> value
    skipped: Counter = field(default_factory=Counter)  # operations siicl does not perform -> times

    def run(self, words: list[int] | tuple[int, ...]) -> Iterator[Release]:
        for write in self.decoder.decode(words):
            release = self.write(self.decoder.target(write.subchannel, write.method), write.method, write.value)
            if release is not None:
                yield release

    def write(self, klass: int | None, method: int, value: int) -> Release | None:
        """One method write that reached its engine (from the pushbuffer or from a macro)."""
        self.registers[(klass, method)] = value
        return self._execute(klass, method, value)

    def _get(self, klass: int | None, method: int) -> int:
        return self.registers.get((klass, method), 0)

    def _address(self, klass: int | None, upper: int, lower: int) -> int:
        return (self._get(klass, upper) & 0xFF) << 32 | self._get(klass, lower) & 0xFFFF_FFFC

    def _four_words(self, payload: int) -> bytes:
        return struct.pack("<IIQ", payload & 0xFFFF_FFFF, 0, self.timestamp() & 0xFFFF_FFFF_FFFF_FFFF)

    def _execute(self, klass: int | None, method: int, value: int) -> Release | None:
        if klass is None and method == HOST_SEMAPHORE_D:
            operation = value & 0x1F
            if operation != 2:  # not RELEASE
                if operation not in (1, 4, 8):  # acquires
                    self.skipped[f"host semaphore operation {operation:#x}"] += 1
                return None
            payload = self._get(None, HOST_SEMAPHORE_C)
            data = struct.pack("<I", payload) if value >> 24 & 1 else self._four_words(payload)
            return Release(self._address(None, HOST_SEMAPHORE_A, HOST_SEMAPHORE_B), data, "host")
        if klass is None and method == HOST_SEM_EXECUTE:
            operation = value & 7
            if operation != 1:  # not RELEASE
                if operation == 6:
                    self.skipped["host semaphore reduction"] += 1
                return None
            payload = self._get(None, HOST_SEM_PAYLOAD_LO) | self._get(None, HOST_SEM_PAYLOAD_HI) << 32
            data = struct.pack("<Q", payload) if value >> 24 & 1 else struct.pack("<I", payload & 0xFFFF_FFFF)
            if value >> 25 & 1:  # with a timestamp, in a 16-byte structure
                data = data.ljust(8, b"\0") + struct.pack("<Q", self.timestamp())
            return Release(self._address(None, HOST_SEM_ADDR_HI, HOST_SEM_ADDR_LO), data, "host")
        if klass == THREE_D and method == REPORT_SEMAPHORE_D:
            operation = value & 3  # 0 RELEASE, 1 ACQUIRE, 2 REPORT_ONLY, 3 TRAP
            if operation in (1, 3):
                return None
            payload = self._get(klass, REPORT_SEMAPHORE_C)
            if operation == 2 and value >> 23 & 0x1F:  # a counter siicl does not keep: it reads zero
                self.skipped[f"3D report {value >> 23 & 0x1F}"] += 1
                payload = 0
            data = struct.pack("<I", payload) if value >> 28 & 1 else self._four_words(payload)
            return Release(self._address(klass, REPORT_SEMAPHORE_A, REPORT_SEMAPHORE_B), data, "3D")
        if klass == DMA and method == DMA_LAUNCH:
            kind = value >> 3 & 3  # 0 none, 1 release one word, 2 release four words
            if kind == 0:
                return None
            payload = self._get(klass, DMA_SEMAPHORE_PAYLOAD)
            data = struct.pack("<I", payload) if kind == 1 else self._four_words(payload)
            return Release(self._address(klass, DMA_SEMAPHORE_A, DMA_SEMAPHORE_B), data, "DMA")
        return None
