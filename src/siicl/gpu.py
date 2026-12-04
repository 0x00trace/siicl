"""The GPU's engines, run on every submit of a channel's pushbuffer.

An `Executor` follows one channel: the gpfifo decoder (subchannel to class), the macro RAM, and one
engine per bound class. The 3D and compute engines keep a register file, apply the shadow RAM
control, run macros through `siicl.mme` (a macro's emits re-enter the engine, its STATE reads the
registers), and turn the methods that do work (clears, draws, dispatches) into events for a backend.
Inline-to-memory uploads and the copy engine (`siicl.gpucopy`) write guest memory directly.
`NullBackend` only counts them, and keeps them when asked to. Semaphore releases still come from
`gpfifo.Semaphores`, which sees every write that reaches an engine, macro emits included.

Method numbers come from NVIDIA's open class headers (clc797.h, clc7c0.h; MIT)."""

from __future__ import annotations

import struct
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from siicl import gpfifo, gpucopy, mme, surfaces

THREE_D, COMPUTE = gpfifo.THREE_D, 0xC7C0

# Methods both engines share.
LOAD_MME_FIRST, LOAD_MME_LAST = 0x114, 0x120  # instruction and start address RAM uploads
SHADOW_RAM_CONTROL = 0x124
TRACK, TRACK_WITH_FILTER, PASSTHROUGH, REPLAY = range(4)

# 3D methods.
SET_MME_MEM_ADDRESS_A, SET_MME_MEM_ADDRESS_B = 0x550, 0x554
MME_DMA_READ_FIFOED = 0x560  # reads words of memory into the running macro's parameters
SET_INSTANCE_COUNT = 0x220
SET_FALCON04 = 0x2310  # a firmware call; it sets SET_MME_SHADOW_SCRATCH to 1 when it is done
SET_MME_SHADOW_SCRATCH = 0x3400
DRAW_INDEX_BUFFER_BEGIN_END_A, DRAW_INDEX_BUFFER_BEGIN_END_B = 0x268, 0x26C
DRAW_VERTEX_ARRAY_BEGIN_END_A, DRAW_VERTEX_ARRAY_BEGIN_END_B = 0x270, 0x274
SET_COLOR_TARGET_A = 0x800  # + 64 per target: A, B (address), width, height, format, ...
COLOR_TARGETS, COLOR_TARGET_STRIDE = 8, 64
SET_VERTEX_ARRAY_START, DRAW_VERTEX_ARRAY = 0xD74, 0xD78
SET_COLOR_CLEAR_VALUE = 0xD80  # four words
SET_Z_CLEAR_VALUE, SET_STENCIL_CLEAR_VALUE = 0xD90, 0xDA0
SET_ZT_A, SET_ZT_B = 0xFE0, 0xFE4
SET_CLEAR_RECT_HORIZONTAL, SET_CLEAR_RECT_VERTICAL = 0xD6C, 0xD70  # min 15:0, max 31:16
SET_SCISSOR_ENABLE, SET_SCISSOR_HORIZONTAL, SET_SCISSOR_VERTICAL = 0xE00, 0xE04, 0xE08  # scissor 0
SET_CLEAR_SURFACE_CONTROL = 0x10F8  # bit 4 clear rect, bit 8 scissor 0, bit 12 viewport clip 0
DRAW_VERTEX_ARRAY_INSTANCE_FIRST, DRAW_VERTEX_ARRAY_INSTANCE_SUBSEQUENT = 0x1214, 0x1218
DRAW_INLINE_INDEX4X8, DRAW_INLINE_INDEX, DRAW_INLINE_INDEX2X16 = 0x1304, 0x15E8, 0x15F0
END, BEGIN = 0x1614, 0x1618
SET_INDEX_BUFFER_A, SET_INDEX_BUFFER_B = 0x17C8, 0x17CC  # address
SET_INDEX_BUFFER_E, SET_INDEX_BUFFER_F = 0x17D8, 0x17DC  # index size, first index
DRAW_INDEX_BUFFER = 0x17E0  # count
DRAW_INDEX_BUFFER_INSTANCE_FIRST = (0x17E4, 0x17E8, 0x17EC)  # 32, 16 and 8 bit indices
DRAW_INDEX_BUFFER_INSTANCE_SUBSEQUENT = (0x17F0, 0x17F4, 0x17F8)
CLEAR_SURFACE = 0x19D0
SET_CONSTANT_BUFFER_SELECTOR_A = 0x2380  # size; B and C hold the address
LOAD_CONSTANT_BUFFER_OFFSET, LOAD_CONSTANT_BUFFER = 0x238C, 0x2390  # 16 load methods
BIND_GROUP_CONSTANT_BUFFER, BIND_GROUPS = 0x2410, 5  # 32 bytes apart: VALID 0, SHADER_SLOT 8:4

# Compute methods.
SEND_PCAS_A = 0x2B4  # QMD address >> 8
SEND_SIGNALING_PCAS_B, SEND_SIGNALING_PCAS2_B = 0x2BC, 0x2C0
SET_INLINE_QMD_ADDRESS_A, SET_INLINE_QMD_ADDRESS_B = 0x318, 0x31C  # where the inline QMD is kept, >> 8
LOAD_INLINE_QMD_DATA, QMD_WORDS = 0x320, 64  # loading the last word launches the inline QMD
PCAS2_SCHEDULES = {2, 3, 9, 10, 11}  # PCAS_ACTION values that launch the grid
# The QMD's three semaphore releases, which the GPU carries out when the grid has finished: the word
# each starts at. It holds the address's low word, then its high byte and the flags (clc6c0qmd.h:
# ENABLE 23, REDUCTION_ENABLE 26, PAYLOAD64B 29, STRUCTURE_SIZE 31:30), then the payload's two words.
QMD_RELEASES = (24, 28, 52)
QMD_RELEASE_FOUR_WORDS, QMD_RELEASE_ONE_WORD, QMD_RELEASE_TWO_WORDS = 0, 1, 2  # the structure sizes
# A QMD in memory runs once it is scheduled and its dependence count (DEPENDENCE_COUNTER, bits 157:142)
# is down to 0; DECREMENT_DEPENDENCE counts it down. When it has run, it can act on one dependent QMD
# (DEPENDENT_QMD0: the pointer >> 8 in word 15, then ENABLE bit 0 and ACTION bits 3:1 of word 16).
PCAS_DECREMENT_DEPENDENCE, PCAS_INCREMENT_DEPENDENCE = 7, 0xC
QMD_DEPENDENCE_WORD, QMD_DEPENDENCE_SHIFT = 4, 14
QMD_DEPENDENT_POINTER, QMD_DEPENDENT_CONTROL = 15, 16
DEPENDENT_SCHEDULE, DEPENDENT_INVALIDATE_COPY_SCHEDULE, DEPENDENT_DECREMENT = 1, 3, 4
DEPENDENT_INCREMENT = -1  # not a dependent action: siicl's name for PCAS_INCREMENT_DEPENDENCE
QMD_LAUNCH_LIMIT = 1024  # launches one method may start, so that QMDs scheduling each other stop

# Methods that only set state: stored, and not reported as unknown. Byte ranges, end excluded.
KNOWN_3D = (
    (0x100, 0x104),  # no operation
    (0x110, 0x114),  # wait for idle
    (0x124, 0x128),  # shadow RAM control
    *gpucopy.INLINE_METHODS,
    (0x200, 0x2E4),  # instance count, root tables, cache invalidations, single-method draws
    (0x300, 0x308),
    (0x500, 0x570),  # MME memory address and DMA
    (0x600, 0x700),  # vertex stream sizes
    (0x800, 0xA00),  # colour targets
    (0xA00, 0xD00),  # viewports and their clips
    (0xD60, 0xDF0),  # clear rectangle and values, vertex array start and count, barriers
    (0xE00, 0xF00),  # scissors
    (0xFE0, 0x1000),  # depth target, surface clip
    (0x10F8, 0x10FC),  # clear surface control
    (0x1140, 0x1148),  # flush pending writes
    (0x1160, 0x11E0),  # vertex attributes
    (0x1214, 0x1240),  # vertex array draws, colour target select, depth target size, draw auto
    (0x1280, 0x1400),  # cache invalidations, depth, stencil and blend state, inline indices
    (0x1420, 0x1430),
    (0x1530, 0x1580),  # depth target select, render enable, sampler and header pools
    (0x15E0, 0x15F4),  # inline indices
    (0x1610, 0x161C),  # end, begin
    (0x17C8, 0x17FC),  # index buffer and its draws
    (0x1900, 0x1960),  # cull, front face
    (0x19D0, 0x19D4),  # clear surface
    (0x1A00, 0x1A20),  # colour target writes
    (0x1B00, 0x1B10),  # report semaphore
    (0x1C00, 0x1D00),  # vertex stream formats
    (0x1E00, 0x1F00),  # per-target blending
    (0x2000, 0x2200),  # pipeline shaders
    (0x2380, 0x2600),  # constant buffer loads, bind groups
)
KNOWN_COMPUTE = (
    (0x100, 0x104),
    (0x110, 0x114),
    (0x124, 0x128),
    *gpucopy.INLINE_METHODS,
    (0x2B4, 0x2C4),  # PCAS
    (0x318, 0x420),  # inline QMD
    (0x1B00, 0x1B10),
)


@dataclass(frozen=True)
class Clear:
    flags: int  # the CLEAR_SURFACE word: depth, stencil, RGBA enables, target, layer
    color: tuple[int, int, int, int]
    depth: int
    stencil: int
    color_address: int  # GPU address of the selected colour target
    depth_address: int
    color_surface: surfaces.SurfaceDesc | None = None  # the selected colour target, if valid
    depth_surface: surfaces.SurfaceDesc | None = None
    rect: tuple[int, int, int, int] | None = None  # (x, y, w, h) when a clear rect or scissor limits it

    @property
    def target(self) -> int:
        return self.flags >> 6 & 0xF


@dataclass(frozen=True)
class Draw:
    topology: int
    first: int
    count: int
    indexed: bool
    instances: int = 1
    index_address: int = 0
    index_size: int = 0
    inline: tuple[int, ...] = ()  # indices sent in the pushbuffer
    # The 3D engine's registers and bound constant buffers (group -> slot -> (address, size)) at
    # the draw, for siicl.drawstate: live, so only good while the event is handled.
    regs: dict[int, int] | None = field(default=None, compare=False, repr=False)
    cbufs: dict[int, dict[int, tuple[int, int]]] | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Qmd:
    """What a compute launch's queue meta data (QMD, version 3) asks for."""

    program: int  # GPU address of the program's first instruction (no program header)
    grid: tuple[int, int, int]  # thread blocks
    block: tuple[int, int, int]  # threads per block
    shared_size: int  # bytes of shared memory per block
    registers: int
    cbufs: dict[int, tuple[int, int]]  # slot -> (GPU address, size)

    @classmethod
    def parse(cls, w: tuple[int, ...]) -> Qmd:
        cbufs = {
            i: ((w[33 + 2 * i] & 0xFF) << 32 | w[32 + 2 * i], (w[33 + 2 * i] >> 15) << 4)
            for i in range(8)
            if w[20] >> i & 1
        }
        return cls(
            program=(w[49] & 0xFF) << 32 | w[48],
            grid=(w[12], w[13] & 0xFFFF, w[14] & 0xFFFF),
            block=(w[18] >> 16, w[19] & 0xFFFF, w[19] >> 16),
            shared_size=w[17] & 0x3FFFF,
            registers=w[20] >> 8 & 0x1FF,
            cbufs=cbufs,
        )


@dataclass(frozen=True)
class Dispatch:
    qmd_address: int  # where the queue meta data was read from, or where the inline QMD is kept
    qmd: tuple[int, ...]  # the inline QMD words the engine holds
    inline: bool = False  # launched by loading the inline QMD: `qmd` is what runs
    # The compute engine's registers at the launch (texture pools): live, so only good while the
    # event is handled.
    regs: dict[int, int] | None = field(default=None, compare=False, repr=False)


class NullBackend:
    """Draws nothing: counts the events by kind, and with `record` also keeps them for whoever wants
    to look at them, such as a test or a trace. A boot does not keep them, as they would grow with
    every frame for the whole boot."""

    def __init__(self, *, record: bool = False) -> None:
        self.record = record
        self.events: list[Clear | Draw | Dispatch] = []
        self.counts: Counter[str] = Counter()

    def _event(self, event: Clear | Draw | Dispatch) -> None:
        self.counts[type(event).__name__.lower()] += 1
        if self.record:
            self.events.append(event)

    def clear(self, event: Clear) -> None:
        self._event(event)

    def draw(self, event: Draw) -> None:
        self._event(event)

    def dispatch(self, event: Dispatch) -> None:
        self._event(event)


class Engine:
    """A class bound on the channel. The base keeps the register file and passes writes to the
    semaphores; the 3D and compute engines add macros, shadow RAM and actions."""

    known: tuple[tuple[int, int], ...] | None = None  # None: report no unknown methods

    def __init__(self, executor: Executor, klass: int) -> None:
        self.executor, self.klass = executor, klass
        self.regs: dict[int, int] = {}
        self.actions: dict[int, Callable[[int], None]] = {}

    def state(self, method: int) -> int:
        return self.regs.get(method, 0)

    def write(self, method: int, value: int) -> None:
        self.regs[method] = value
        self.executor.reached(self.klass, method, value)
        action = self.actions.get(method)
        if action is not None:
            action(value)
        elif self.known is not None and not any(a <= method < b for a, b in self.known):
            self.executor.unknown_method(self.klass, method)


class MacroEngine(Engine):
    """An engine with macro calls and the shadow RAM control."""

    uploads = False

    def __init__(self, executor: Executor, klass: int) -> None:
        super().__init__(executor, klass)
        self.shadow: dict[int, int] = {}
        self.shadow_mode = TRACK
        self.caller = mme.Caller(executor.ram, self.state, self.write, executor.note, uploads=self.uploads)
        self.upload = gpucopy.InlineUpload(self)
        self.actions[gpucopy.LAUNCH_DMA] = self.upload.launch_dma
        self.actions[gpucopy.LOAD_INLINE_DATA] = self.upload.load

    def write(self, method: int, value: int) -> None:
        if self.caller.write(method, value):
            return
        if method == SHADOW_RAM_CONTROL:
            self.shadow_mode = value & 3
        elif self.shadow_mode in (TRACK, TRACK_WITH_FILTER):
            self.shadow[method] = value
        elif self.shadow_mode == REPLAY:
            value = self.shadow.get(method, 0)
        super().write(method, value)


class Engine3D(MacroEngine):
    known = KNOWN_3D
    uploads = True

    def __init__(self, executor: Executor, klass: int) -> None:
        super().__init__(executor, klass)
        self.begin: int | None = None  # the BEGIN word of the draw being built
        self.indexed = False
        self.inline: list[int] = []
        self.cbufs: dict[int, dict[int, tuple[int, int]]] = {}  # bind group -> slot -> (address, size)
        self.actions.update(
            {
                BEGIN: self._begin,
                END: self._end,
                DRAW_INDEX_BUFFER: self._index_count,
                DRAW_INLINE_INDEX: lambda v: self.inline.append(v),
                DRAW_INLINE_INDEX2X16: lambda v: self.inline.extend((v & 0xFFFF, v >> 16)),
                DRAW_INLINE_INDEX4X8: lambda v: self.inline.extend(v >> s & 0xFF for s in (0, 8, 16, 24)),
                DRAW_INDEX_BUFFER_BEGIN_END_B: self._begin_end(True, DRAW_INDEX_BUFFER_BEGIN_END_A),
                DRAW_VERTEX_ARRAY_BEGIN_END_B: self._begin_end(False, DRAW_VERTEX_ARRAY_BEGIN_END_A),
                CLEAR_SURFACE: self._clear,
                MME_DMA_READ_FIFOED: self._read_fifoed,
                # The macro that makes the call loops until the firmware reports it done.
                SET_FALCON04: lambda v: self.regs.__setitem__(SET_MME_SHADOW_SCRATCH, 1),
            }
        )
        for method in (DRAW_VERTEX_ARRAY_INSTANCE_FIRST, DRAW_VERTEX_ARRAY_INSTANCE_SUBSEQUENT):
            self.actions[method] = lambda v: self._draw(False, v & 0xFFFF, v >> 16 & 0xFFF, v >> 28)
        for methods in (DRAW_INDEX_BUFFER_INSTANCE_FIRST, DRAW_INDEX_BUFFER_INSTANCE_SUBSEQUENT):
            for size, method in zip((4, 2, 1), methods, strict=True):
                self.actions[method] = lambda v, size=size: self._draw(True, v & 0xFFFF, v >> 16 & 0xFFF, v >> 28, size)
        for i in range(16):
            self.actions[LOAD_CONSTANT_BUFFER + 4 * i] = self._load_constant
        for group in range(BIND_GROUPS):
            self.actions[BIND_GROUP_CONSTANT_BUFFER + 32 * group] = lambda v, group=group: self._bind_constant(group, v)

    def _selected(self) -> tuple[int, int]:
        """(address, size) of the constant buffer the selector names."""
        a = SET_CONSTANT_BUFFER_SELECTOR_A
        return self._address(a + 4, a + 8), self.state(a) & 0x1FFFF

    def _load_constant(self, value: int) -> None:
        """A word written into the selected constant buffer at the load offset, which moves on."""
        address, size = self._selected()
        offset = self.state(LOAD_CONSTANT_BUFFER_OFFSET)
        if offset + 4 > size or not self.executor.write(address + offset, struct.pack("<I", value)):
            self.executor.once(
                f"constant load {address:#x}",
                f"constant buffer load at {address:#x}+{offset:#x} not written (size {size:#x})",
            )
        self.regs[LOAD_CONSTANT_BUFFER_OFFSET] = offset + 4

    def _bind_constant(self, group: int, value: int) -> None:
        slots = self.cbufs.setdefault(group, {})
        slot = value >> 4 & 0x1F
        if value & 1:
            slots[slot] = self._selected()
        else:
            slots.pop(slot, None)

    def _address(self, upper: int, lower: int) -> int:
        return (self.state(upper) & 0xFF) << 32 | self.state(lower)

    def _begin_end(self, indexed: bool, first: int) -> Callable[[int], None]:
        """A draw in one method: the count, with the first element set before."""
        return lambda count: self._draw(indexed, self.state(first), count)

    def _begin(self, value: int) -> None:
        self.begin, self.indexed, self.inline = value, False, []

    def _index_count(self, value: int) -> None:
        self.indexed = True

    def _end(self, value: int) -> None:
        if self.begin is None:
            return
        if self.inline:
            self._draw(True, 0, len(self.inline), inline=tuple(self.inline))
        elif self.indexed:
            self._draw(True, self.state(SET_INDEX_BUFFER_F), self.state(DRAW_INDEX_BUFFER))
        else:
            self._draw(False, self.state(SET_VERTEX_ARRAY_START), self.state(DRAW_VERTEX_ARRAY))
        self.begin, self.indexed, self.inline = None, False, []

    def _draw(
        self,
        indexed: bool,
        first: int,
        count: int,
        topology: int | None = None,
        size: int | None = None,
        inline: tuple[int, ...] = (),
    ) -> None:
        if topology is None:
            topology = (self.begin if self.begin is not None else self.state(BEGIN)) & 0xFFFF
        if size is None:
            size = 1 << (self.state(SET_INDEX_BUFFER_E) & 3) if indexed else 0
        index = self._address(SET_INDEX_BUFFER_A, SET_INDEX_BUFFER_B) if indexed and not inline else 0
        instances = max(1, self.state(SET_INSTANCE_COUNT))
        self.executor.event(
            Draw(topology, first, count, indexed, instances, index, size, inline, self.regs, self.cbufs)
        )

    def _clear(self, value: int) -> None:
        target = SET_COLOR_TARGET_A + COLOR_TARGET_STRIDE * (value >> 6 & 0xF)
        color = tuple(self.state(SET_COLOR_CLEAR_VALUE + 4 * i) for i in range(4))
        self.executor.event(
            Clear(
                value,
                color,
                self.state(SET_Z_CLEAR_VALUE),
                self.state(SET_STENCIL_CLEAR_VALUE),
                self._address(target, target + 4),
                self._address(SET_ZT_A, SET_ZT_B),
                surfaces.target_desc(self.regs, value >> 6 & 0xF) if value & 0x3C else None,
                surfaces.depth_desc(self.regs) if value & 3 else None,
                self._clear_rect(),
            )
        )

    def _clear_rect(self) -> tuple[int, int, int, int] | None:
        """The rectangle the clear rect and scissor 0 limit a clear to, or None for all of it."""
        control = self.state(SET_CLEAR_SURFACE_CONTROL)
        bounds = []
        if control >> 4 & 1:
            bounds.append((self.state(SET_CLEAR_RECT_HORIZONTAL), self.state(SET_CLEAR_RECT_VERTICAL)))
        if control >> 8 & 1 and self.state(SET_SCISSOR_ENABLE) & 1:
            bounds.append((self.state(SET_SCISSOR_HORIZONTAL), self.state(SET_SCISSOR_VERTICAL)))
        if control >> 12 & 1:
            self.executor.once("clear viewport clip", "clear limited to viewport 0: not applied")
        if not bounds:
            return None
        x0 = max(h & 0xFFFF for h, _ in bounds)
        x1 = min(h >> 16 for h, _ in bounds)
        y0 = max(v & 0xFFFF for _, v in bounds)
        y1 = min(v >> 16 for _, v in bounds)
        return x0, y0, max(0, x1 - x0), max(0, y1 - y0)

    def _read_fifoed(self, length: int) -> None:
        """Memory read into the running macro's parameters, which it loads next."""
        address = (self.state(SET_MME_MEM_ADDRESS_A) & 0x1FFFF) << 32 | self.state(SET_MME_MEM_ADDRESS_B)
        data = self.executor.read(address, 4 * length) if length else b""
        if data is None or len(data) != 4 * length:
            self.executor.note(f"MME read of {length} words at {address:#x} not mapped")
            data = bytes(4 * length)
        call = self.caller.call
        if call is not None:
            call.params.extend(struct.unpack(f"<{length}I", data))


class EngineCompute(MacroEngine):
    known = KNOWN_COMPUTE

    def __init__(self, executor: Executor, klass: int) -> None:
        super().__init__(executor, klass)
        self.actions[SEND_SIGNALING_PCAS_B] = lambda v: self._act(DEPENDENT_SCHEDULE) if v >> 1 & 1 else None
        self.actions[SEND_SIGNALING_PCAS2_B] = self._pcas2
        self.actions[LOAD_INLINE_QMD_DATA + 4 * (QMD_WORDS - 1)] = lambda v: self._launch_inline()
        # The QMDs in memory that an action has named and that haven't run: address -> [the dependence
        # count left, scheduled]. The count is read from the QMD when an action first names it.
        self.waiting: dict[int, list] = {}

    def _pcas2(self, value: int) -> None:
        action = value & 0xF
        if action in PCAS2_SCHEDULES:
            self._act(DEPENDENT_SCHEDULE)
        elif action == PCAS_DECREMENT_DEPENDENCE:
            self._act(DEPENDENT_DECREMENT)
        elif action == PCAS_INCREMENT_DEPENDENCE:
            self._act(DEPENDENT_INCREMENT)
        elif action:  # the invalidate, put, prefetch and reference count actions schedule nothing: count them
            self.executor.counts[f"PCAS action {action:#x}"] += 1

    def _act(self, action: int, address: int | None = None, words: tuple[int, ...] | None = None) -> None:
        """Schedule the QMD at the address SEND_PCAS_A names, or count it down, and run what that makes
        ready, along with what the QMDs that run do to their dependents. `words` launches an inline QMD
        instead, at once."""
        todo = [(action, self.state(SEND_PCAS_A) << 8 if address is None else address)]
        launches = 0
        while todo:
            action, address = todo.pop(0)
            if words is None:
                entry = self.waiting.get(address)
                if entry is None:
                    qmd = self._read_qmd(address)
                    count = qmd[QMD_DEPENDENCE_WORD] >> QMD_DEPENDENCE_SHIFT & 0xFFFF if qmd else 0
                    entry = self.waiting[address] = [count, False]
                if action == DEPENDENT_DECREMENT:
                    entry[0] = max(entry[0] - 1, 0)
                elif action == DEPENDENT_INCREMENT:
                    entry[0] = min(entry[0] + 1, 0xFFFF)
                else:
                    entry[1] = True
                if entry[0] or not entry[1]:
                    continue
                del self.waiting[address]
            if launches == QMD_LAUNCH_LIMIT:
                self.executor.note(f"QMDs launched each other {QMD_LAUNCH_LIMIT} times: siicl stopped them")
                return
            launches += 1
            qmd = self._launch(address, words)
            words = None
            if qmd is not None and qmd[QMD_DEPENDENT_CONTROL] & 1:
                dependent = qmd[QMD_DEPENDENT_CONTROL] >> 1 & 7
                if dependent in (DEPENDENT_SCHEDULE, DEPENDENT_INVALIDATE_COPY_SCHEDULE, DEPENDENT_DECREMENT):
                    todo.append((dependent, qmd[QMD_DEPENDENT_POINTER] << 8))
                else:
                    self.executor.semaphores.skipped[f"QMD dependent action {dependent}"] += 1

    def _read_qmd(self, address: int) -> tuple[int, ...] | None:
        raw = self.executor.read(address, QMD_WORDS * 4)
        return struct.unpack(f"<{QMD_WORDS}I", raw) if raw is not None and len(raw) >= QMD_WORDS * 4 else None

    def _launch(self, address: int, inline: tuple[int, ...] | None) -> tuple[int, ...] | None:
        """Run a QMD: the dispatch, then its releases, read when it runs. Returns its words."""
        regs = tuple(self.state(LOAD_INLINE_QMD_DATA + 4 * i) for i in range(QMD_WORDS))
        self.executor.event(Dispatch(address, regs, inline=inline is not None, regs=self.regs))
        qmd = inline if inline is not None else self._read_qmd(address)
        if qmd is None:
            self.executor.note(f"the QMD at {address:#x} is not mapped: its semaphores are not released")
        else:
            self._release(qmd)
        return qmd

    def _launch_inline(self) -> None:
        qmd = tuple(self.state(LOAD_INLINE_QMD_DATA + 4 * i) for i in range(QMD_WORDS))
        address = (self.state(SET_INLINE_QMD_ADDRESS_A) << 32 | self.state(SET_INLINE_QMD_ADDRESS_B)) << 8
        self._act(DEPENDENT_SCHEDULE, address, qmd)

    def _release(self, qmd: tuple[int, ...]) -> None:
        """The semaphore releases a launch's QMD asks for. siicl's work has finished by now, so they
        are written with the submit's other releases."""
        semaphores = self.executor.semaphores
        for at in QMD_RELEASES:
            low, flags, payload_low, payload_high = qmd[at : at + 4]
            if not flags >> 23 & 1:
                continue
            if flags >> 26 & 1:
                semaphores.skipped["QMD release reduction"] += 1
                continue
            data = (
                struct.pack("<Q", payload_high << 32 | payload_low)
                if flags >> 29 & 1
                else struct.pack("<I", payload_low)
            )
            size = flags >> 30
            if size == QMD_RELEASE_FOUR_WORDS:
                data = data.ljust(8, b"\0") + struct.pack("<Q", semaphores.timestamp() & 0xFFFF_FFFF_FFFF_FFFF)
            elif size == QMD_RELEASE_TWO_WORDS:
                data = data.ljust(8, b"\0")
            elif size != QMD_RELEASE_ONE_WORD:
                semaphores.skipped[f"QMD release structure {size}"] += 1
                continue
            self.executor.releases.append(gpfifo.Release((flags & 0xFF) << 32 | low, data, "compute"))


class EngineInline(Engine):
    """The inline-to-memory class: uploads only."""

    known = gpucopy.KNOWN_INLINE

    def __init__(self, executor: Executor, klass: int) -> None:
        super().__init__(executor, klass)
        self.upload = gpucopy.InlineUpload(self)
        self.actions[gpucopy.LAUNCH_DMA] = self.upload.launch_dma
        self.actions[gpucopy.LOAD_INLINE_DATA] = self.upload.load


class EngineCopy(Engine):
    """The copy class: buffer and pitch-linear copies and fills. Its semaphore is gpfifo.Semaphores'."""

    known = gpucopy.KNOWN_COPY

    def __init__(self, executor: Executor, klass: int) -> None:
        super().__init__(executor, klass)
        self.actions[gpucopy.COPY_LAUNCH_DMA] = lambda value: gpucopy.copy(self, value)


ENGINES: dict[int, type[Engine]] = {
    THREE_D: Engine3D,
    COMPUTE: EngineCompute,
    gpucopy.INLINE: EngineInline,
    gpucopy.COPY: EngineCopy,
}


@dataclass
class Executor:
    """Runs one channel's pushbuffer segments through its engines. `read(address, size)` reads GPU
    memory for the engines (None when unmapped) and `write(address, data)` writes it (False when
    unmapped). Each run returns the semaphore releases to write."""

    decoder: gpfifo.Decoder = field(default_factory=gpfifo.Decoder)
    semaphores: gpfifo.Semaphores | None = None
    backend: NullBackend = field(default_factory=NullBackend)
    read: Callable[[int, int], bytes | None] = lambda address, size: None
    write: Callable[[int, bytes], bool] = lambda address, data: False
    ram: mme.MacroRam = field(default_factory=lambda: mme.MacroRam(dram_offset=True))
    engines: dict[int, Engine] = field(default_factory=dict)
    counts: Counter = field(default_factory=Counter)  # events since the last stats()
    unknown: Counter = field(default_factory=Counter)  # (class, method) -> times
    notes: list[str] = field(default_factory=list)  # messages since the last stats()

    def __post_init__(self) -> None:
        if self.semaphores is None:
            self.semaphores = gpfifo.Semaphores(self.decoder)
        self.releases: list[gpfifo.Release] = []
        self.seen: set[str] = set()  # keys of the messages given once

    def run(self, words: list[int] | tuple[int, ...]) -> list[gpfifo.Release]:
        self.releases = []
        for write in self.decoder.decode(words):
            klass = self.decoder.target(write.subchannel, write.method)
            if klass is None or klass < 0:
                self.reached(klass, write.method, write.value)
            else:
                self.engine(klass).write(write.method, write.value)
        return self.releases

    def use_macros(self, ram: mme.MacroRam) -> None:
        """Run the macros of another RAM from now on, as a channel bound to another group does. The
        engines keep their state, and the channel its own data RAM."""
        ram.dram = self.ram.dram
        self.ram = ram
        for engine in self.engines.values():
            if (caller := getattr(engine, "caller", None)) is not None:
                caller.ram = ram

    def engine(self, klass: int) -> Engine:
        engine = self.engines.get(klass)
        if engine is None:
            engine = self.engines[klass] = ENGINES.get(klass, Engine)(self, klass)
        return engine

    def reached(self, klass: int | None, method: int, value: int) -> None:
        release = self.semaphores.write(klass, method, value)
        if release is not None:
            self.releases.append(release)

    def event(self, event: Clear | Draw | Dispatch) -> None:
        self.counts[type(event).__name__.lower()] += 1
        getattr(self.backend, type(event).__name__.lower())(event)

    def note(self, message: str) -> None:
        self.notes.append(message)

    def once(self, key: str, message: str) -> None:
        """A message given only the first time its key comes up."""
        if key not in self.seen:
            self.seen.add(key)
            self.note(message)

    def unknown_method(self, klass: int, method: int) -> None:
        if not self.unknown[(klass, method)]:
            self.note(f"unknown method {klass:#x}:{method:#x}")
        self.unknown[(klass, method)] += 1

    def present(self, number: int, width: int, height: int, images: list, hint: int = 0) -> str:
        """Show presented frame `number`: the backend writes it out if it can. Returns what it did."""
        present = getattr(self.backend, "present", None)
        return present(number, width, height, images, hint) if present is not None else ""

    def stats(self) -> str:
        """The events and messages since the last call, for the submit's log line."""
        kinds = (("clear", "clears"), ("draw", "draws"), ("dispatch", "dispatches"))
        text = "gpu: " + ", ".join(f"{self.counts[k]} {name}" for k, name in kinds)
        text += "".join(f", {k} x{n}" for k, n in sorted(self.counts.items()) if k not in dict(kinds))
        unknown = [n for n in self.notes if n.startswith("unknown method ")]
        others = [n for n in self.notes if not n.startswith("unknown method ")]
        if unknown:
            shown = " ".join(n.removeprefix("unknown method ") for n in unknown[:8])
            text += f", new unknown methods {shown}" + (f" (+{len(unknown) - 8})" if len(unknown) > 8 else "")
        if others:
            text += ", " + ", ".join(others)
        self.counts.clear()
        self.notes.clear()
        return text
