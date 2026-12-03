"""The MME64 macro interpreter, on synthetic macros built by a small encoder."""

import pytest

from siicl import mme
from siicl.mme import (
    IMM,
    IMM32,
    IMMPAIR,
    LOAD0,
    LOAD1,
    OUT_ALU0,
    OUT_ALU1,
    OUT_IMM0,
    OUT_IMM1,
    OUT_IMM32,
    OUT_IMMHIGH0,
    OUT_LOAD0,
    OUT_LOAD1,
    ZERO,
    Alu,
    Instruction,
    MacroRam,
    Out,
)

M32 = 0xFFFF_FFFF
NOP = Instruction()


def alu(op, dst=ZERO, src0=ZERO, src1=ZERO, imm=0):
    return Alu(op, dst, src0, src1, imm & 0xFFFF)


A0, O0 = Alu(), Out()


def inst(alu0=A0, alu1=A0, out0=O0, out1=O0, pred_mode=0, pred=ZERO, end=False):
    return Instruction(alu0, alu1, out0, out1, pred_mode, pred, end)


def emit_method(method, inc=0):
    """An output that sets the method (bytes) from IMM0 of an instruction whose imm0 is `word`."""
    return (method >> 2) | inc << 12


def program(*insts, end=True):
    """Words of a macro: the instructions, with the last two marked so the macro ends after them."""
    insts = list(insts) + [NOP]
    if end:
        last = insts[-2]
        insts[-2] = Instruction(last.alu0, last.alu1, last.out0, last.out1, last.pred_mode, last.pred, True)
    words = []
    for i in insts:
        words += i.encode()
    return words


class Run:
    def __init__(self, *insts, state=None, slot=3, start=17, end=True, ram=None):
        self.ram = ram or MacroRam()
        self.ram.upload(slot, start, program(*insts, end=end))
        self.slot = slot
        self.emits = []
        self.reads = []
        self.state = state or {}

    def _state(self, method):
        self.reads.append(method)
        return self.state.get(method, 0)

    def call(self, *params):
        c = self.ram.begin(self.slot, params[0], self._state, lambda m, v: self.emits.append((m, v)))
        for p in params[1:]:
            c.feed(p)
        return c


def emit_reg(r, method=0x400):
    """Emit register r to `method`: ALU0 = r + 0, method from imm1."""
    return inst(alu(mme.ADD, ZERO, r, ZERO), alu(mme.ADD, imm=emit_method(method)), Out(OUT_IMM1, OUT_ALU0))


def binop(op, x, y, imm=0):
    """Emit op(x, y) with x and y passed as parameters."""
    r = Run(
        inst(alu(op, 0, LOAD0, LOAD1, imm)),
        emit_reg(0),
    )
    c = r.call(x, y)
    assert c.done
    return r.emits[0][1]


def test_encode_decode_round_trip():
    i = inst(
        alu(mme.MERGE, 5, 6, 7, 0xBEEF),
        alu(mme.DWRITE, 23, LOAD0, LOAD1, 0x1234),
        Out(OUT_IMM1, OUT_IMM32),  # the method field holds 3 bits, the emit field 4
        Out(OUT_ALU1, OUT_IMMHIGH0),
        pred_mode=9,
        pred=4,
        end=True,
    )
    assert Instruction.decode(*i.encode()) == i
    # bit layout: end_next is bit 0 of the third (last stored) word, out1 emit the top of the first
    blank = Alu(0, 0, 0, 0, 0)
    w0, _, w2 = Instruction(blank, blank, Out(0, 0), Out(0, 0xF), 0, 0, True).encode()
    assert w2 == 1 and w0 == 0xF0000000


@pytest.mark.parametrize(
    "op, x, y, imm, want",
    [
        (mme.ADD, 5, 7, 0, 12),
        (mme.ADD, M32, 2, 0, 1),
        (mme.SUB, 5, 7, 0, (5 - 7) & M32),
        (mme.MUL, (-3) & M32, 7, 0, (-21) & M32),
        (mme.MULU, 0x10000, 0x10000, 0, 0),
        (mme.CLZ, 0x00F0_0000, 0, 0, 8),
        (mme.CLZ, 0, 0, 0, 32),
        (mme.SLL, 0x8000_0001, 33, 0, 2),
        (mme.SRL, 0x8000_0000, 4, 0, 0x0800_0000),
        (mme.SRA, 0x8000_0000, 4, 0, 0xF800_0000),
        (mme.AND, 0xF0F0, 0xFF00, 0, 0xF000),
        (mme.NAND, 0xF0F0, 0xFF00, 0, 0xFFFF_0FFF),
        (mme.OR, 0xF0F0, 0xFF00, 0, 0xFFF0),
        (mme.XOR, 0xF0F0, 0xFF00, 0, 0x0FF0),
        # MERGE: 4 bits of y from bit 8 into x at bit 12 (imm = dst_pos << 10 | bits << 5 | src_pos)
        (mme.MERGE, 0xFFFF_FFFF, 0x0000_0A00, 12 << 10 | 4 << 5 | 8, 0xFFFF_AFFF),
        (mme.SLT, (-1) & M32, 1, 0, M32),
        (mme.SLT, 1, (-1) & M32, 0, 0),
        (mme.SLTU, (-1) & M32, 1, 0, 0),
        (mme.SLTU, 1, 2, 0, M32),
        (mme.SLE, 2, 2, 0, M32),
        (mme.SLE, (-2) & M32, (-3) & M32, 0, 0),
        (mme.SLEU, 3, 2, 0, 0),
        (mme.SLEU, 2, 2, 0, M32),
        (mme.SEQ, 9, 9, 0, M32),
        (mme.SEQ, 9, 8, 0, 0),
        (mme.EXTENDED, 0x1000, 1, 0, 0),
    ],
)
def test_alu_ops(op, x, y, imm, want):
    assert binop(op, x, y, imm) == want


def test_carry_ops_add_and_subtract_64_bit_values():
    # (hi:lo) a + b and a - b, with ALU1 using the carry ALU0 sets in the same instruction
    def run(op0, op1, a, b):
        r = Run(
            inst(alu(mme.ADD, 0, LOAD0), alu(mme.ADD, 1, LOAD1)),  # a lo, a hi
            inst(alu(op0, 2, 0, LOAD0), alu(op1, 3, 1, LOAD1)),  # with b lo, b hi
            emit_reg(2),
            emit_reg(3),
        )
        assert r.call(a & M32, a >> 32, b & M32, b >> 32).done
        return r.emits[1][1] << 32 | r.emits[0][1]

    a, b = 0x1_FFFF_FFFF, 0x2_0000_0001
    assert run(mme.ADD, mme.ADDC, a, b) == a + b
    assert run(mme.SUB, mme.SUBB, b, a) == b - a
    assert run(mme.SUB, mme.SUBB, a, b) == (a - b) & (1 << 64) - 1


def test_mul_high_word():
    for op, x, y in ((mme.MUL, (-5) & M32, 0x7000_0000), (mme.MULU, 0xFFFF_FFFF, 0xFFFF_FFFF)):
        r = Run(inst(alu(op, 0, LOAD0, LOAD1), alu(mme.MULH, 1)), emit_reg(0), emit_reg(1))
        r.call(x, y)
        signed = op == mme.MUL
        product = (mme._s32(x) * mme._s32(y) if signed else x * y) & (1 << 64) - 1
        assert r.emits[0][1] == product & M32
        assert r.emits[1][1] == product >> 32


def test_immediates_and_outputs():
    r = Run(
        inst(alu(mme.ADD, 0, IMM, ZERO, -2), alu(mme.ADD, 1, IMMPAIR, ZERO, 0x7FFF)),
        inst(alu(mme.ADD, 2, IMM32, ZERO, 0x1234), alu(mme.ADD, imm=0x5678)),
        emit_reg(0),
        emit_reg(1),
        emit_reg(2),
    )
    r.call(0)
    assert [v for _, v in r.emits] == [(-2) & M32, (-2) & M32, 0x1234_5678]
    # IMM0 high nibble, IMM1, IMM32, ALU1, LOAD1 outputs, with the method moving by its increment
    r = Run(
        inst(alu(mme.ADD, imm=0x3000), alu(mme.ADD, imm=emit_method(0x500, inc=1)), Out(OUT_IMM1, OUT_IMMHIGH0)),
        inst(alu(mme.ADD, imm=0xAAAA), alu(mme.ADD, 0, LOAD0, LOAD1, 0xBBBB), Out(0, OUT_IMM1), Out(0, OUT_IMM32)),
        inst(alu(mme.ADD), alu(mme.ADD, 5, LOAD0, IMM, 1), Out(0, OUT_ALU1), Out(0, OUT_LOAD1)),
        inst(alu(mme.ADD), out0=Out(0, OUT_IMM0)),
    )
    r.call(10, 20, 30, 40)
    assert r.emits == [(0x500, 3), (0x504, 0xBBBB), (0x508, 0xAAAA_BBBB), (0x50C, 31), (0x510, 40), (0x514, 0)]


def test_predicates_follow_the_letters():
    # mode TFUU: ALU0 skipped when the register is non-zero, ALU1 when it is zero
    def run(value):
        r = Run(
            inst(alu(mme.ADD, 0, LOAD0)),
            inst(alu(mme.ADD, 1, IMM, imm=11), alu(mme.ADD, 2, IMM, imm=22), pred_mode=5, pred=0),
            emit_reg(1),
            emit_reg(2),
        )
        r.call(value)
        return [v for _, v in r.emits]

    assert run(0) == [11, 0]
    assert run(7) == [0, 22]
    # mode UUUF: output 1 is skipped when the register is zero
    for value, emits in ((0, 1), (1, 2)):
        r = Run(
            inst(
                alu(mme.ADD, imm=emit_method(0x400, 1)), out0=Out(OUT_ALU0, OUT_LOAD0), out1=Out(0, OUT_LOAD0),
                pred_mode=15, pred=LOAD0,
            ),
        )  # fmt: skip
        r.call(value)
        assert len(r.emits) == emits


def test_branches():
    def taken(op, x, y, expect):
        # if taken, skip the instruction that sets r0 = 1
        r = Run(
            inst(alu(op, ZERO, LOAD0, LOAD1, (0x8000 if expect else 0) | 2)),
            inst(alu(mme.ADD, 0, IMM, imm=1)),
            emit_reg(0),
        )
        assert r.call(x, y).done
        return r.emits[0][1] == 0

    neg = (-1) & M32
    assert taken(mme.BLT, neg, 0, True) and not taken(mme.BLT, 0, neg, True)
    assert taken(mme.BLT, 0, neg, False)
    assert taken(mme.BLTU, 0, neg, True) and not taken(mme.BLTU, neg, 0, True)
    assert taken(mme.BLE, 3, 3, True) and not taken(mme.BLE, 4, 3, True)
    assert taken(mme.BLEU, 3, 3, True) and not taken(mme.BLEU, neg, 3, True)
    assert taken(mme.BEQ, 5, 5, True) and taken(mme.BEQ, 5, 6, False) and not taken(mme.BEQ, 5, 6, True)


def test_backward_branch_counts_down():
    r = Run(
        inst(alu(mme.ADD, 0, LOAD0)),
        inst(alu(mme.ADD, 0, 0, IMM, -1), alu(mme.ADD, imm=emit_method(0x600)), Out(OUT_IMM1, OUT_ALU0)),
        inst(alu(mme.BEQ, ZERO, 0, ZERO, -1 & 0x1FFF)),  # branch back while r0 != 0 (expect false)
        NOP,
    )
    r.call(3)
    assert [v for _, v in r.emits] == [2, 1, 0]


def test_an_end_mark_on_a_taken_branch_waits_for_the_fall_through():
    r = Run(
        inst(alu(mme.ADD, 0, LOAD0)),
        inst(alu(mme.ADD, 0, 0, IMM, -1), alu(mme.ADD, imm=emit_method(0x600)), Out(OUT_IMM1, OUT_ALU0)),
        inst(alu(mme.BEQ, ZERO, 0, ZERO, -1 & 0x1FFF), end=True),  # branch back while r0 != 0
        emit_reg(0, 0x700),  # runs once, after the last pass, and ends the macro
        emit_reg(0, 0x800),
        end=False,
    )
    assert r.call(3).done
    assert r.emits == [(0x600, 2), (0x600, 1), (0x600, 0), (0x700, 0)]


def test_branch_stop_offset_ends_the_macro():
    r = Run(
        inst(alu(mme.BEQ, ZERO, ZERO, ZERO, 0x9000), alu(mme.ADD, imm=emit_method(0x400)), Out(OUT_IMM1, OUT_IMM1)),
        emit_reg(ZERO),
    )  # fmt: skip
    assert r.call(0).done
    assert len(r.emits) == 1  # the stopping instruction's own outputs still run


def test_jal_jumps_forward():
    r = Run(inst(alu(mme.JAL, imm=0x8000 | 2)), inst(alu(mme.ADD, 0, IMM, imm=9)), emit_reg(0))
    r.call(0)
    assert r.emits == [(0x400, 0)]


def test_loop_repeats_the_body():
    def run(count):
        r = Run(
            inst(alu(mme.LOOP, ZERO, LOAD0, ZERO, 3)),  # repeat the next 2 instructions
            inst(alu(mme.ADD, 0, 0, IMM, 1)),
            inst(alu(mme.ADD, 1, 1, IMM, 10)),
            emit_reg(0),
            emit_reg(1),
        )
        r.call(count)
        return [v for _, v in r.emits]

    assert run(4) == [4, 40]
    assert run(1) == [1, 10]
    assert run(0) == [0, 0]  # an empty loop skips its body


def test_loop_with_loads_emits_each_parameter():
    r = Run(
        inst(alu(mme.LOOP, ZERO, LOAD0, ZERO, 2), alu(mme.ADD, imm=emit_method(0x700, 1)), Out(OUT_IMM1)),
        inst(out0=Out(0, OUT_LOAD0)),
        NOP,
    )
    r.call(3, 7, 8, 9)
    assert r.emits == [(0x700, 7), (0x704, 8), (0x708, 9)]


def test_end_next_runs_the_delay_slot():
    r = Run(
        inst(alu(mme.ADD, imm=emit_method(0x400)), out0=Out(OUT_ALU0, OUT_IMM0), end=True),
        inst(out0=Out(0, OUT_IMM0)),
        inst(out0=Out(0, OUT_IMM0)),
        end=False,
    )
    r.call(0)
    assert len(r.emits) == 2


def test_state_reads_registers_through_the_callback():
    r = Run(inst(alu(mme.STATE, 0, LOAD0, IMM, 2)), emit_reg(0), state={0x40C: 0xCAFE})
    r.call(0x101)
    assert r.reads == [0x40C] and r.emits[0][1] == 0xCAFE
    r = Run(inst(alu(mme.STATE, 0, LOAD0, LOAD1)), emit_reg(0))
    r.call(0xFFFF, 2)
    assert r.reads == [4]  # the index wraps at 16 bits before it becomes a byte address


def test_data_ram_is_shared_and_ignores_the_immediate():
    ram = MacroRam()
    Run(inst(alu(mme.DWRITE, ZERO, LOAD0, LOAD1, 4)), slot=1, start=0, ram=ram).call(10, 0x77)
    assert ram.dram[10] == 0x77 and ram.dram[14] == 0
    r = Run(inst(alu(mme.DREAD, 0, LOAD0, ZERO, 4)), emit_reg(0), slot=2, start=40, ram=ram)
    r.call(10)
    assert r.emits[0][1] == 0x77
    # the address can be the immediate itself, which then counts once
    ram.dram[0x123] = 0x55
    r = Run(inst(alu(mme.DREAD, 0, IMM, ZERO, 0x123)), emit_reg(0), slot=3, start=80, ram=ram)
    r.call(0)
    assert r.emits[0][1] == 0x55
    # a caller that still asks for the offset gets the same addressing
    old = MacroRam(dram_offset=True)
    Run(inst(alu(mme.DWRITE, ZERO, LOAD0, LOAD1, 4)), ram=old).call(10, 0x77)
    assert old.dram[10] == 0x77


def test_both_alu_slots_read_before_either_writes():
    # slot 0 overwrites r0 while slot 1 shifts by the r0 of before the instruction
    r = Run(
        inst(alu(mme.ADD, 0, LOAD0), alu(mme.ADD, 5, LOAD1)),  # r0 = 3, r5 = 20
        inst(alu(mme.DREAD, 0, 5, ZERO, 1), alu(mme.SLL, 1, IMMPAIR, 0)),  # r0 = [20], r1 = 1 << 3
        emit_reg(0),
        emit_reg(1),
    )
    r.ram.dram[20] = 9
    assert r.call(3, 20).done
    assert [value for _, value in r.emits] == [9, 8]
    # slot 0 replaces the address register that slot 1's write still uses
    r = Run(
        inst(alu(mme.ADD, 5, LOAD0), alu(mme.ADD, 8, LOAD1)),  # r5 = 30, r8 = 0x61
        inst(alu(mme.ADD, 5, LOAD0), alu(mme.DWRITE, ZERO, 5, 8)),  # r5 = 700, [30] = 0x61
        emit_reg(5),
    )
    assert r.call(30, 0x61, 700).done
    assert r.ram.dram[30] == 0x61 and r.ram.dram[700] == 0 and r.emits[0][1] == 700
    # a swap needs no third register
    r = Run(
        inst(alu(mme.ADD, 0, LOAD0), alu(mme.ADD, 1, LOAD1)),
        inst(alu(mme.ADD, 0, 1), alu(mme.ADD, 1, 0)),
        emit_reg(0),
        emit_reg(1),
    )
    assert r.call(1, 2).done
    assert [value for _, value in r.emits] == [2, 1]


def test_call_waits_for_parameters_and_resumes():
    r = Run(
        inst(alu(mme.ADD, 0, LOAD0)),
        inst(alu(mme.ADD, 1, LOAD0, LOAD1)),
        inst(alu(mme.ADD, 0, 0, 1), alu(mme.ADD, imm=emit_method(0x400)), Out(OUT_IMM1, OUT_ALU0)),
    )
    c = r.call(1)
    assert not c.done and c.used == 1
    c.feed(2)
    assert not c.done and c.used == 1  # the second instruction needs two at once
    c.feed(3)
    assert c.done and r.emits == [(0x400, 6)]
    c.feed(4)
    assert c.extra == 1


def test_upload_methods_count_in_instructions():
    ram = MacroRam()
    words = program(emit_reg(LOAD0, 0x480))
    ram.write(mme.LOAD_INSTRUCTION_RAM_POINTER, 5)
    for w in words:
        assert ram.write(mme.LOAD_INSTRUCTION_RAM, w)
    ram.write(mme.LOAD_START_ADDRESS_RAM_POINTER, 6)
    ram.write(mme.LOAD_START_ADDRESS_RAM, 99)  # slot 6
    ram.write(mme.LOAD_START_ADDRESS_RAM, 5)  # slot 7: the pointer moved on
    assert not ram.write(0x200, 1)
    assert ram.words[15:18] == words[:3] and ram.starts[6:8] == [99, 5]
    emits = []
    ram.begin(7, 0x55, lambda m: 0, lambda m, v: emits.append((m, v)))
    assert emits == [(0x480, 0x55)]


def test_caller_runs_calls_and_reports_starvation():
    ram = MacroRam()
    emits, logs = [], []

    def emit(method, value):  # like an engine: emitted methods go back through its write
        assert not caller.write(method, value)
        emits.append((method, value))

    caller = mme.Caller(ram, lambda m: 0, emit, logs.append)

    def up(slot, start, *insts):
        caller.write(mme.LOAD_INSTRUCTION_RAM_POINTER, start)
        for w in program(*insts):
            caller.write(mme.LOAD_INSTRUCTION_RAM, w)
        caller.write(mme.LOAD_START_ADDRESS_RAM_POINTER, slot)
        caller.write(mme.LOAD_START_ADDRESS_RAM, start)

    # slot 2 emits two parameters; slot 4 emits one and re-enters the caller through the emit
    up(2, 0, inst(alu(mme.ADD, imm=emit_method(0x400, 1)), out0=Out(OUT_IMM0, OUT_LOAD0)), inst(out0=Out(0, OUT_LOAD0)))
    up(4, 10, emit_reg(LOAD0, 0x3810))  # emits CALL_MME_MACRO(2) from inside a macro: not a new call
    call2, data2 = mme.CALL_MACRO + 16, mme.CALL_MACRO + 16 + 4
    assert caller.write(call2, 1) and caller.write(data2, 2)
    assert emits == [(0x400, 1), (0x404, 2)] and caller.call.done
    caller.write(call2, 5)  # one parameter, then another method: starved
    assert not caller.write(0x1234, 0)
    caller.write(call2, 6)
    caller.write(call2, 7)  # a new call also ends the waiting one
    caller.write(call2 + 8 * 3 + 4, 1)  # data for macro 5, which isn't running
    caller.write(mme.CALL_MACRO + 32, 9)  # ends the waiting call of macro 2 too
    caller.flush()
    assert caller.starved[2] == 3 and caller.stray[5] == 1 and caller.calls[2] == 4
    assert logs == ["macro 2 starved after 1 parameters", "data for macro 5 without a call"]
    assert emits[-1] == (0x3810, 9)


def test_runaway_macro_raises(monkeypatch):
    monkeypatch.setattr(mme, "STEP_LIMIT", 1000)
    r = Run(inst(alu(mme.JAL, imm=0x8000)), end=False)
    with pytest.raises(mme.MacroError):
        r.call(0)
