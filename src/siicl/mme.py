"""The GPU's macro engine (MME64, the kind NVIDIA's GPUs have had since Turing).

A driver uploads small programs (macros) into the macro RAM of the 3D class and calls them through
methods; a macro reads parameters from the command stream, computes, reads engine registers and writes
methods back into the engine. The RAM is shared with the compute class, which calls macros without
uploading any.

Upload and calls (3D class methods, byte addresses):

- 0x114 LOAD_MME_INSTRUCTION_RAM_POINTER: the upload position, counted in instructions;
- 0x118 LOAD_MME_INSTRUCTION_RAM: one word at the position, which then moves on by one word;
- 0x11c LOAD_MME_START_ADDRESS_RAM_POINTER: which macro slot 0x120 sets next;
- 0x120 LOAD_MME_START_ADDRESS_RAM: the slot's first instruction; the slot then moves on by one;
- 0x3800 + 8j CALL_MME_MACRO(j): starts macro j with the value as its first parameter;
- 0x3804 + 8j CALL_MME_DATA(j): one more parameter for macro j.

An instruction is three words, stored last word first: as a 96-bit number b = w2 | w1 << 32 | w0 << 64,

- bit 0 ends the macro after the next instruction (a delay slot); bits 1-4 hold a predicate mode and
  bits 5-9 the register it tests;
- two ALU slots: op 10-14, destination 15-19, sources 20-24 and 25-29, a 16-bit immediate 30-45 for the
  first; op 46-50, destination 51-55, sources 56-60 and 61-65, immediate 66-81 for the second;
- two outputs: a method source 82-84 and an emit source 85-88; and 89-91 and 92-95.

Registers 0-23 are general; 24 reads zero, 25 the slot's own immediate (sign-extended), 26 the other
slot's, 27 both as one 32-bit value (first slot high), and 28 and 29 the parameters this instruction
loads. An instruction that names 28 (or emits it) takes the next parameter; one that names 29 takes the
one after it. The hardware waits for a parameter that hasn't arrived yet, and so does `MacroCall`: it
runs until it needs one it doesn't have and goes on when `feed` gives it.

The predicate mode is four letters, one per ALU slot and output (`PREDICATES`): a slot marked T is
skipped when the register is non-zero, one marked F when it is zero, and U always runs (the letters
name the case that skips, as Mesa's simulator has them). An output sets the method (the low 12 bits of the
value, in words, and an increment in bits 12-15) or emits the value to the current method, which then
moves on by the increment. Branches compare like the set ops and jump when the result equals bit 15 of
the immediate, by the signed 13-bit offset in its low bits; offset -0x1000 stops the macro. LOOP repeats
the next imm - 1 instructions x times, and skips them when x is 0 (the driver's macros pass 0 for an
empty list and no parameters for its body). The data RAM (DREAD, DWRITE) is shared by all macros and
addressed by the first source alone: the immediate is no part of the address in this class (it is from
Blackwell on), so the other slot can use it through register 26.

Both ALU slots read their sources before either writes its destination, so the second slot sees the
value a register had before the instruction even when the first slot writes that register. The driver's
macros rely on it: one instruction reads a table entry into the register that the other slot still uses
as a shift count. Only the carry (and the high word of a product) passes from the first slot to the
second within an instruction.

These semantics follow Mesa's public MME64 simulator (MIT), which siicl only read.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

M32 = 0xFFFF_FFFF

# Registers.
ZERO, IMM, IMMPAIR, IMM32, LOAD0, LOAD1 = 24, 25, 26, 27, 28, 29
GENERAL_REGISTERS = 24

# ALU ops, in encoding order.
ALU_OPS = (
    "ADD ADDC SUB SUBB MUL MULH MULU EXTENDED CLZ SLL SRL SRA AND NAND OR XOR "
    "MERGE SLT SLTU SLE SLEU SEQ STATE LOOP JAL BLT BLTU BLE BLEU BEQ DREAD DWRITE"
).split()
(
    ADD, ADDC, SUB, SUBB, MUL, MULH, MULU, EXTENDED, CLZ, SLL, SRL, SRA, AND, NAND, OR, XOR,
    MERGE, SLT, SLTU, SLE, SLEU, SEQ, STATE, LOOP, JAL, BLT, BLTU, BLE, BLEU, BEQ, DREAD, DWRITE,
) = range(32)  # fmt: skip

# Output sources.
OUT_NONE, OUT_ALU0, OUT_ALU1, OUT_LOAD0, OUT_LOAD1, OUT_IMM0, OUT_IMM1 = range(7)
OUT_IMMHIGH0, OUT_IMMHIGH1, OUT_IMM32 = 8, 9, 10

# Predicate modes: letters for ALU slot 0, ALU slot 1, output 0, output 1.
PREDICATES = ("UUUU TTTT FFFF TTUU FFUU TFUU TUUU FUUU UUTT UUTF UUTU UUFT UUFF UUFU UUUT UUUF").split()

LOAD_INSTRUCTION_RAM_POINTER = 0x114
LOAD_INSTRUCTION_RAM = 0x118
LOAD_START_ADDRESS_RAM_POINTER = 0x11C
LOAD_START_ADDRESS_RAM = 0x120
CALL_MACRO = 0x3800  # + 8 * slot; + 4 for CALL_MME_DATA
CALL_END = 0x4000

SLOTS = 256
INSTRUCTIONS = 0x4000  # size of the instruction RAM modelled here
DATA_WORDS = 0x1000
STEP_LIMIT = 1_000_000


class MacroError(Exception):
    pass


def _bits(b: int, lo: int, hi: int) -> int:
    return (b >> lo) & ((1 << (hi - lo + 1)) - 1)


def _s32(x: int) -> int:
    return x - (1 << 32) if x & 0x8000_0000 else x


def _s16(x: int) -> int:
    return x - 0x10000 if x & 0x8000 else x


@dataclass(frozen=True)
class Alu:
    op: int = ADD
    dst: int = ZERO
    src0: int = ZERO
    src1: int = ZERO
    imm: int = 0


@dataclass(frozen=True)
class Out:
    method: int = OUT_NONE
    emit: int = OUT_NONE


@dataclass(frozen=True)
class Instruction:
    alu0: Alu = Alu()
    alu1: Alu = Alu()
    out0: Out = Out()
    out1: Out = Out()
    pred_mode: int = 0
    pred: int = ZERO
    end_next: bool = False

    @classmethod
    def decode(cls, w0: int, w1: int, w2: int) -> Instruction:
        b = w2 | w1 << 32 | w0 << 64

        def alu(lo: int, imm: int) -> Alu:
            return Alu(_bits(b, lo, lo + 4), _bits(b, lo + 5, lo + 9), _bits(b, lo + 10, lo + 14),
                       _bits(b, lo + 15, lo + 19), _bits(b, imm, imm + 15))  # fmt: skip

        return cls(
            alu(10, 30),
            alu(46, 66),
            Out(_bits(b, 82, 84), _bits(b, 85, 88)),
            Out(_bits(b, 89, 91), _bits(b, 92, 95)),
            _bits(b, 1, 4),
            _bits(b, 5, 9),
            bool(b & 1),
        )

    def encode(self) -> tuple[int, int, int]:
        """The three words in storage order."""
        b = int(self.end_next) | (self.pred_mode & 0xF) << 1 | (self.pred & 0x1F) << 5
        for a, lo, imm in ((self.alu0, 10, 30), (self.alu1, 46, 66)):
            b |= (a.op & 0x1F) << lo | (a.dst & 0x1F) << lo + 5 | (a.src0 & 0x1F) << lo + 10
            b |= (a.src1 & 0x1F) << lo + 15 | (a.imm & 0xFFFF) << imm
        b |= (self.out0.method & 7) << 82 | (self.out0.emit & 0xF) << 85
        b |= (self.out1.method & 7) << 89 | (self.out1.emit & 0xF) << 92
        return b >> 64, b >> 32 & M32, b & M32

    def loads(self) -> tuple[bool, bool]:
        sources = (self.pred, self.alu0.src0, self.alu0.src1, self.alu1.src0, self.alu1.src1)
        outs = (self.out0.method, self.out0.emit, self.out1.method, self.out1.emit)
        return LOAD0 in sources or OUT_LOAD0 in outs, LOAD1 in sources or OUT_LOAD1 in outs


class MacroRam:
    """The instruction RAM, the start address of each slot and the data RAM."""

    def __init__(self, dram_offset: bool = False) -> None:
        # `dram_offset` is ignored: it asked for the immediate to be added to data RAM addresses,
        # which this class doesn't do. Callers should stop passing it.
        self.words = [0] * (INSTRUCTIONS * 3)
        self.starts = [0] * SLOTS
        self.dram = [0] * DATA_WORDS
        self.pointer = 0  # in words
        self.slot = 0
        self._decoded: dict[int, Instruction] = {}

    def sharing_code(self) -> MacroRam:
        """A RAM with this one's instructions and start addresses, which an upload through either
        changes for both, and with a data RAM and upload pointers of its own."""
        ram = MacroRam()
        ram.words, ram.starts, ram._decoded = self.words, self.starts, self._decoded
        return ram

    def load_pointer(self, value: int) -> None:
        self.pointer = value * 3 % len(self.words)

    def load(self, word: int) -> None:
        self.words[self.pointer] = word & M32
        self._decoded.pop(self.pointer // 3, None)
        self.pointer = (self.pointer + 1) % len(self.words)

    def start_pointer(self, value: int) -> None:
        self.slot = value % SLOTS

    def start_address(self, value: int) -> None:
        self.starts[self.slot] = value % INSTRUCTIONS
        self.slot = (self.slot + 1) % SLOTS

    def write(self, method: int, value: int) -> bool:
        """Handle an upload method; False for any other method."""
        handler = {
            LOAD_INSTRUCTION_RAM_POINTER: self.load_pointer,
            LOAD_INSTRUCTION_RAM: self.load,
            LOAD_START_ADDRESS_RAM_POINTER: self.start_pointer,
            LOAD_START_ADDRESS_RAM: self.start_address,
        }.get(method)
        if handler is None:
            return False
        handler(value)
        return True

    def upload(self, slot: int, start: int, words: list[int]) -> None:
        """Put a macro's words at instruction `start` and point `slot` at it, as a driver does."""
        self.load_pointer(start)
        for word in words:
            self.load(word)
        self.start_pointer(slot)
        self.start_address(start)

    def instruction(self, index: int) -> Instruction:
        index %= INSTRUCTIONS
        inst = self._decoded.get(index)
        if inst is None:
            inst = self._decoded[index] = Instruction.decode(*self.words[index * 3 : index * 3 + 3])
        return inst

    def begin(self, slot: int, first: int, state: Callable[[int], int], emit: Callable[[int, int], None]) -> MacroCall:
        call = MacroCall(self, slot, state, emit)
        call.feed(first)
        return call


class MacroCall:
    """One run of a macro. It runs as far as the parameters fed so far let it; `done` once it ends."""

    def __init__(self, ram: MacroRam, slot: int, state: Callable[[int], int], emit: Callable[[int, int], None]) -> None:
        self.ram, self.slot, self.state, self.emit = ram, slot % SLOTS, state, emit
        self.base = ram.starts[self.slot]
        self.params: list[int] = []
        self.used = 0  # parameters taken
        self.extra = 0  # parameters fed after the end
        self.done = False
        self.steps = 0
        self.regs = [0] * GENERAL_REGISTERS
        self.load = [0, 0]
        self.res = [0, 0]
        self.carry = 0
        self.ip = 0
        self.end_next = False
        self.loop_count = self.loop_start = self.loop_end = 0
        self.method = self.inc = 0

    @property
    def waiting(self) -> bool:
        """Started and not finished: it needs more parameters."""
        return not self.done

    def feed(self, value: int) -> None:
        if self.done:
            self.extra += 1
            return
        self.params.append(value & M32)
        self._run()

    def _run(self) -> None:
        while True:
            inst = self.ram.instruction(self.base + self.ip)
            want0, want1 = inst.loads()
            if self.used + want0 + want1 > len(self.params):
                return  # wait for the next parameter
            self.steps += 1
            if self.steps > STEP_LIMIT:
                self.done = True
                raise MacroError(f"macro {self.slot} ran {STEP_LIMIT} instructions")
            for i, want in enumerate((want0, want1)):
                if want:
                    self.load[i] = self.params[self.used]
                    self.used += 1
            self.next_ip = self.ip + 1
            self.stop = False
            mask = self._predicate(inst)
            # Both slots read their sources before either writes its destination.
            x0, y0 = self._reg(inst, inst.alu0.src0, 0), self._reg(inst, inst.alu0.src1, 0)
            x1, y1 = self._reg(inst, inst.alu1.src0, 1), self._reg(inst, inst.alu1.src1, 1)
            if mask & 1:
                self._alu(inst, 0, x0, y0)
            if mask & 2:
                self._alu(inst, 1, x1, y1)
            if mask & 4:
                self._out(inst, inst.out0)
            if mask & 8:
                self._out(inst, inst.out1)
            if self.end_next or self.stop:
                self.done = True
                return
            # The end mark counts only when control falls through: a taken branch carries on, so a loop
            # whose back branch is marked ends after the instruction that follows its last pass.
            self.end_next = inst.end_next and self.next_ip == self.ip + 1
            if self.loop_count > 0 and self.ip == self.loop_end:
                self.loop_count -= 1
                self.next_ip = self.loop_start + 1
            self.ip = self.next_ip & 0xFFFF

    def _reg(self, inst: Instruction, r: int, k: int) -> int:
        if r < GENERAL_REGISTERS:
            return self.regs[r]
        imm = (inst.alu0.imm, inst.alu1.imm)
        if r == IMM:
            return _s16(imm[k]) & M32
        if r == IMMPAIR:
            return _s16(imm[1 - k]) & M32
        if r == IMM32:
            return imm[0] << 16 | imm[1]
        if r == LOAD0:
            return self.load[0]
        if r == LOAD1:
            return self.load[1]
        return 0  # ZERO and the unused numbers

    def _predicate(self, inst: Instruction) -> int:
        if inst.pred_mode == 0:
            return 0xF
        skip = "T" if self._reg(inst, inst.pred, 0) else "F"
        return sum(1 << i for i, c in enumerate(PREDICATES[inst.pred_mode]) if c != skip)

    @staticmethod
    def _cond(op: int, x: int, y: int) -> bool:
        if op in (SLT, BLT):
            return _s32(x) < _s32(y)
        if op in (SLTU, BLTU):
            return x < y
        if op in (SLE, BLE):
            return _s32(x) <= _s32(y)
        if op in (SLEU, BLEU):
            return x <= y
        return x == y

    def _alu(self, inst: Instruction, k: int, x: int, y: int) -> None:
        a = inst.alu1 if k else inst.alu0
        op, imm = a.op, a.imm
        r = 0
        if op == ADD:
            r = (x + y) & M32
            self.carry = int(r < x)
        elif op == ADDC:
            r = (x + y + self.carry) & M32
        elif op == SUB:
            r = (x - y) & M32
            self.carry = int(r > x)
        elif op == SUBB:
            r = (x - y - self.carry) & M32
        elif op == MUL:
            t = (_s32(x) * _s32(y)) & 0xFFFF_FFFF_FFFF_FFFF
            r, self.carry = t & M32, t >> 32
        elif op == MULH:
            r = self.carry
        elif op == MULU:
            t = x * y
            r, self.carry = t & M32, t >> 32
        elif op == EXTENDED:
            pass  # a barrier for FIFO-ordered reads; nothing to wait for here
        elif op == CLZ:
            r = 32 - x.bit_length()
        elif op == SLL:
            r = (x << (y & 31)) & M32
        elif op == SRL:
            r = x >> (y & 31)
        elif op == SRA:
            r = (_s32(x) >> (y & 31)) & M32
        elif op == AND:
            r = x & y
        elif op == NAND:
            r = ~(x & y) & M32
        elif op == OR:
            r = x | y
        elif op == XOR:
            r = x ^ y
        elif op == MERGE:
            dst_pos, n, src_pos = (imm >> 10) & 0x3F, (imm >> 5) & 0x1F, imm & 0x1F
            mask = (1 << n) - 1
            r = ((x & ~(mask << dst_pos)) | (((y >> src_pos) & mask) << dst_pos)) & M32
        elif SLT <= op <= SEQ:
            r = M32 if self._cond(op, x, y) else 0
        elif op == STATE:
            r = self.state(((x + y) & 0xFFFF) * 4) & M32
        elif op == LOOP:
            self.loop_start = self.ip
            self.loop_end = self.ip + imm - 1
            if x == 0:
                self.loop_count = 0
                self.next_ip = self.loop_end + 1  # an empty loop skips its body
            else:
                self.loop_count = x - 1
        elif op == JAL:
            self.next_ip = self.ip + (imm & 0x7FFF)
        elif BLT <= op <= BEQ:
            if self._cond(op, x, y) == bool(imm & 0x8000):
                offset = imm & 0x1FFF
                offset -= 0x2000 if offset & 0x1000 else 0
                if offset == -0x1000:
                    self.stop = True
                else:
                    self.next_ip = self.ip + offset
        elif op in (DREAD, DWRITE):
            address = x % DATA_WORDS
            if op == DREAD:
                r = self.ram.dram[address]
            else:
                self.ram.dram[address] = y
        self.res[k] = r
        if a.dst < GENERAL_REGISTERS:
            self.regs[a.dst] = r

    def _value(self, inst: Instruction, source: int) -> int:
        i0, i1 = inst.alu0.imm, inst.alu1.imm
        values = {
            OUT_ALU0: self.res[0],
            OUT_ALU1: self.res[1],
            OUT_LOAD0: self.load[0],
            OUT_LOAD1: self.load[1],
            OUT_IMM0: i0,
            OUT_IMM1: i1,
            OUT_IMMHIGH0: i0 >> 12,
            OUT_IMMHIGH1: i1 >> 12,
            OUT_IMM32: i0 << 16 | i1,
        }
        return values.get(source, 0)

    def _out(self, inst: Instruction, out: Out) -> None:
        if out.method:
            value = self._value(inst, out.method)
            self.method, self.inc = (value & 0xFFF) << 2, (value >> 12) & 0xF
        if out.emit:
            self.emit(self.method, self._value(inst, out.emit))
            self.method = (self.method + self.inc * 4) & 0xFFFF


class Caller:
    """The macro methods of one engine: uploads (when `uploads`) and calls, with the parameters fed as
    they arrive. Pass every method the engine receives to `write`; it returns False for the others.

    A call still waiting when another method arrives (or when `flush` is called) starved: the method
    it wanted never came. It is dropped, and logged once per slot."""

    def __init__(
        self,
        ram: MacroRam,
        state: Callable[[int], int],
        emit: Callable[[int, int], None],
        log: Callable[[str], None] = lambda message: None,
        uploads: bool = True,
    ) -> None:
        self.ram, self.state, self.emit, self.log, self.uploads = ram, state, emit, log, uploads
        self.call: MacroCall | None = None
        self.running = False
        self.calls: Counter[int] = Counter()
        self.starved: Counter[int] = Counter()
        self.stray: Counter[int] = Counter()  # data for a macro that isn't the current call

    def write(self, method: int, value: int) -> bool:
        if self.running:
            return False  # a method the running macro emits
        if CALL_MACRO <= method < CALL_END:
            slot = (method - CALL_MACRO) // 8
            if method & 4:
                if self.call is not None and self.call.slot == slot:
                    self._run(self.call.feed, value)
                else:
                    if not self.stray[slot]:
                        self.log(f"data for macro {slot} without a call")
                    self.stray[slot] += 1
                return True
            self.flush()
            self.calls[slot] += 1
            self.call = MacroCall(self.ram, slot, self.state, self.emit)
            self._run(self.call.feed, value)
            return True
        self.flush()
        return self.uploads and self.ram.write(method, value)

    def _run(self, feed: Callable[[int], None], value: int) -> None:
        self.running = True
        try:
            feed(value)
        finally:
            self.running = False

    def flush(self) -> None:
        """End the current call: one still waiting starved."""
        call, self.call = self.call, None
        if call is None or call.done:
            return
        if not self.starved[call.slot]:
            self.log(f"macro {call.slot} starved after {call.used} parameters")
        self.starved[call.slot] += 1
