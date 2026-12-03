"""The GPU engines on synthetic pushbuffers: shadow RAM, macros, and the clear, draw and dispatch events."""

import struct

from siicl import gpu, gpucopy, mme
from siicl.gpfifo import INCREASING, NON_INCREASING, header
from siicl.mme import IMM, IMMPAIR, LOAD0, OUT_ALU0, OUT_IMM0, OUT_IMM1, ZERO, Out
from tests.test_mme import alu, emit_method, emit_reg, inst, program

THREE_D, COMPUTE = 0, 1  # the subchannels the tests bind


def bind():
    return [header(INCREASING, THREE_D, 0, 1), gpu.THREE_D, header(INCREASING, COMPUTE, 0, 1), gpu.COMPUTE]


def write(subchannel, method, *values):
    return [header(INCREASING, subchannel, method, len(values)), *values]


def upload(slot, words, start=0):
    """Load a macro through the instruction and start address RAM methods."""
    return [
        *write(THREE_D, 0x114, start),
        header(NON_INCREASING, THREE_D, 0x118, len(words)), *words,
        *write(THREE_D, 0x11C, slot),
        *write(THREE_D, 0x120, start),
    ]  # fmt: skip


def call(slot, *params):
    words = write(THREE_D, mme.CALL_MACRO + 8 * slot, params[0])
    if len(params) > 1:
        words += [header(NON_INCREASING, THREE_D, mme.CALL_MACRO + 8 * slot + 4, len(params) - 1), *params[1:]]
    return words


def run(*words, **options):
    options.setdefault("backend", gpu.NullBackend(record=True))
    executor = gpu.Executor(**options)
    releases = executor.run(bind() + [w for part in words for w in part])
    return executor, releases


def three_d(executor):
    return executor.engine(gpu.THREE_D)


def test_the_shadow_ram_tracks_passes_and_replays_writes():
    executor, _ = run(
        write(THREE_D, 0x124, gpu.TRACK),
        write(THREE_D, 0xD90, 5),
        write(THREE_D, 0x124, gpu.PASSTHROUGH),
        write(THREE_D, 0xD90, 9),  # reaches the register, not the shadow
    )
    engine = three_d(executor)
    assert engine.state(0xD90) == 9 and engine.shadow[0xD90] == 5
    executor.run(write(THREE_D, 0x124, gpu.REPLAY) + write(THREE_D, 0xD90, 123))
    assert engine.state(0xD90) == 5  # the shadow value replaces the written one
    assert "unknown" not in executor.stats()


def test_an_uploaded_macro_reads_registers_and_its_emits_reach_the_engine():
    # R1 = state(0xD90); emit R1 + the parameter to 0x1A08.
    macro = program(
        inst(alu(mme.STATE, 1, ZERO, IMM, imm=0xD90 >> 2)),
        inst(alu(mme.ADD, ZERO, 1, LOAD0), alu(mme.ADD, imm=emit_method(0x1A08)), Out(OUT_IMM1, OUT_ALU0)),
    )
    executor, _ = run(upload(5, macro), write(THREE_D, 0xD90, 100), call(5, 7))
    assert three_d(executor).state(0x1A08) == 107
    assert three_d(executor).caller.calls[5] == 1


def test_an_empty_loop_takes_no_parameters_and_the_macro_does_not_starve():
    # Emit as many parameters to 0x1A00 as the first one says, then 7 to 0x1A04.
    macro = program(
        inst(alu(mme.LOOP, ZERO, LOAD0, imm=2)),
        emit_reg(LOAD0, 0x1A00),
        inst(alu(mme.ADD, imm=7), alu(mme.ADD, imm=emit_method(0x1A04)), Out(OUT_IMM1, OUT_IMM0)),
    )
    executor, _ = run(upload(2, macro), call(2, 0), write(THREE_D, 0x1A0C, 1))
    engine = three_d(executor)
    assert 0x1A00 not in engine.regs and engine.state(0x1A04) == 7
    assert not engine.caller.starved
    executor.run(call(2, 2, 11, 12) + write(THREE_D, 0x1A0C, 1))
    assert engine.state(0x1A00) == 12 and not engine.caller.starved


def test_a_macro_releases_the_report_semaphore():
    first = inst(alu(mme.ADD, ZERO, LOAD0), alu(mme.ADD, imm=emit_method(0x1B00, inc=1)), Out(OUT_IMM1, OUT_ALU0))
    rest = inst(alu(mme.ADD, ZERO, LOAD0), out0=Out(0, OUT_ALU0))
    executor, releases = run(
        upload(9, program(first, rest, rest, rest)), call(9, 0x10, 0x800, 2, 1 << 28)
    )  # a one-word release
    assert [(r.address, r.data, r.source) for r in releases] == [(0x10_0000_0800, struct.pack("<I", 2), "3D")]


def test_a_macro_reads_its_parameters_from_memory():
    # Emit the two parameters to the MME memory address, read two words, and emit them to 0x1A00 and 0x1A04.
    macro = program(
        emit_reg(LOAD0, gpu.SET_MME_MEM_ADDRESS_A),
        emit_reg(LOAD0, gpu.SET_MME_MEM_ADDRESS_B),
        inst(alu(mme.ADD, imm=emit_method(gpu.MME_DMA_READ_FIFOED)), alu(mme.ADD, imm=2), Out(OUT_IMM0, OUT_IMM1)),
        emit_reg(LOAD0, 0x1A00),
        emit_reg(LOAD0, 0x1A04),
    )
    memory = {0x1_2345_6000: struct.pack("<II", 21, 22)}
    executor, _ = run(upload(4, macro), call(4, 1, 0x2345_6000), read=lambda address, size: memory.get(address))
    engine = three_d(executor)
    assert (engine.state(0x1A00), engine.state(0x1A04)) == (21, 22) and not engine.caller.starved
    executor.run(call(4, 1, 0x1000))
    assert "MME read of 2 words at 0x100001000 not mapped" in executor.stats()


def test_a_macro_waits_for_the_firmware_call_it_made():
    # Clear the scratch register, make the call, then loop until the register reads 1.
    scratch = gpu.SET_MME_SHADOW_SCRATCH
    macro = program(
        inst(alu(mme.ADD, imm=emit_method(scratch)), out0=Out(OUT_IMM0, OUT_ALU0)),
        inst(alu(mme.ADD, imm=emit_method(gpu.SET_FALCON04)), out0=Out(OUT_IMM0, OUT_ALU0)),
        inst(alu(mme.STATE, 1, ZERO, IMM, imm=scratch >> 2), alu(mme.ADD, 2, 2, IMM, 1)),
        inst(alu(mme.BEQ, ZERO, 1, IMMPAIR, -1 & 0x1FFF), alu(mme.ADD, imm=1)),  # branch back while r1 != 1
        inst(alu(mme.ADD, ZERO, 2, ZERO), alu(mme.ADD, imm=emit_method(0x1A08)), Out(OUT_IMM1, OUT_ALU0)),
    )  # fmt: skip
    executor, _ = run(upload(6, macro), call(6, 0))
    assert three_d(executor).state(0x1A08) == 1  # one pass of the loop


def test_a_macro_loop_feeds_a_whole_inline_upload():
    # LINE_LENGTH_IN = 4 * count, one line, to 0x5000; then `count` passes that emit a data word each.
    # The loop's back branch carries the end mark, as the last instruction but one.
    macro = program(
        inst(alu(mme.ADD, 0, LOAD0), alu(mme.ADD, imm=emit_method(gpucopy.LINE_LENGTH_IN, 1)), Out(OUT_IMM1)),
        inst(alu(mme.SLL, 1, 0, IMM, 2), alu(mme.ADD, imm=1), Out(0, OUT_ALU0), Out(0, OUT_IMM1)),
        inst(alu(mme.ADD, imm=0), alu(mme.ADD, imm=0x5000), Out(0, OUT_IMM0), Out(0, OUT_IMM1)),
        inst(alu(mme.ADD, imm=emit_method(gpucopy.LAUNCH_DMA)), alu(mme.ADD, imm=1), Out(OUT_IMM0, OUT_IMM1)),
        inst(alu(mme.ADD, imm=emit_method(gpucopy.LOAD_INLINE_DATA)), out0=Out(OUT_IMM0)),
        inst(alu(mme.ADD, 0, 0, IMM, -1), out0=Out(0, OUT_ALU0)),
        inst(alu(mme.BEQ, ZERO, 0, ZERO, -1 & 0x1FFF)),  # branch back while r0 != 0
    )  # fmt: skip
    written = {}
    executor, _ = run(upload(7, macro), call(7, 3), write=lambda address, data: written.update({address: data}) or True)
    assert written == {0x5000: struct.pack("<3I", 2, 1, 0)}
    assert "cut short" not in executor.stats()


def test_a_clear_reports_its_values_and_targets():
    executor, _ = run(
        write(THREE_D, gpu.SET_COLOR_TARGET_A + 2 * 64, 0x12, 0x3400_0000),
        write(THREE_D, gpu.SET_COLOR_CLEAR_VALUE, 1, 2, 3, 4),
        write(THREE_D, gpu.SET_Z_CLEAR_VALUE, 0x3F80_0000),
        write(THREE_D, gpu.SET_STENCIL_CLEAR_VALUE, 0x80),
        write(THREE_D, gpu.SET_ZT_A, 0x13, 0x5600_0000),
        write(THREE_D, gpu.CLEAR_SURFACE, 2 << 6 | 0x3D),
    )
    (event,) = executor.backend.events
    assert event == gpu.Clear(2 << 6 | 0x3D, (1, 2, 3, 4), 0x3F80_0000, 0x80, 0x12_3400_0000, 0x13_5600_0000)
    assert event.target == 2
    assert executor.stats() == "gpu: 1 clears, 0 draws, 0 dispatches"


def test_the_null_backend_of_a_boot_counts_its_events_without_keeping_them():
    clear = write(THREE_D, gpu.CLEAR_SURFACE, 0x3C)
    executor = gpu.Executor()
    executor.run(bind() + clear * 3)
    assert executor.backend.events == [] and executor.backend.counts == {"clear": 3}
    executor, _ = run(clear)  # a test asks for them
    assert len(executor.backend.events) == 1 and executor.backend.counts == {"clear": 1}


def test_draws_between_begin_and_end():
    executor, _ = run(
        write(THREE_D, gpu.BEGIN, 4),
        write(THREE_D, gpu.SET_VERTEX_ARRAY_START, 10, 30),
        write(THREE_D, gpu.END, 0),
        write(THREE_D, gpu.SET_INSTANCE_COUNT, 3),
        write(THREE_D, gpu.SET_INDEX_BUFFER_A, 1, 0x2000),
        write(THREE_D, gpu.SET_INDEX_BUFFER_E, 2, 6),
        write(THREE_D, gpu.BEGIN, 5),
        write(THREE_D, gpu.DRAW_INDEX_BUFFER, 12),
        write(THREE_D, gpu.END, 0),
        write(THREE_D, gpu.BEGIN, 1),
        write(THREE_D, gpu.DRAW_INLINE_INDEX2X16, 0x0002_0001),
        write(THREE_D, gpu.DRAW_INLINE_INDEX, 3),
        write(THREE_D, gpu.END, 0),
    )
    vertices, indexed, inline = executor.backend.events
    assert vertices == gpu.Draw(4, 10, 30, False)
    assert indexed == gpu.Draw(5, 6, 12, True, 3, 0x1_0000_2000, 4)
    assert (inline.topology, inline.count, inline.inline, inline.index_address) == (1, 3, (1, 2, 3), 0)


def test_single_method_draws():
    executor, _ = run(
        write(THREE_D, gpu.DRAW_VERTEX_ARRAY_INSTANCE_FIRST, 8 | 20 << 16 | 4 << 28),
        write(THREE_D, gpu.SET_INDEX_BUFFER_A, 0, 0x4000),
        write(THREE_D, gpu.DRAW_INDEX_BUFFER_INSTANCE_FIRST[1], 2 | 9 << 16 | 5 << 28),
        write(THREE_D, gpu.BEGIN, 6),
        write(THREE_D, gpu.DRAW_VERTEX_ARRAY_BEGIN_END_A, 3, 15),
    )
    assert executor.backend.events == [
        gpu.Draw(4, 8, 20, False),
        gpu.Draw(5, 2, 9, True, 1, 0x4000, 2),
        gpu.Draw(6, 3, 15, False),
    ]


def test_compute_schedules_dispatch_and_dependence_actions_are_counted():
    executor, _ = run(
        write(COMPUTE, gpu.LOAD_INLINE_QMD_DATA, 0xA, 0xB, 0xC),
        write(COMPUTE, gpu.SEND_PCAS_A, 0x1234),
        write(COMPUTE, gpu.SEND_SIGNALING_PCAS2_B, 3),
        write(COMPUTE, gpu.SEND_SIGNALING_PCAS2_B, 0xC),
    )
    (event,) = executor.backend.events
    assert event.qmd_address == 0x12_3400 and event.qmd[:4] == (0xA, 0xB, 0xC, 0)
    assert len(event.qmd) == gpu.QMD_WORDS
    assert executor.stats() == "gpu: 0 clears, 0 draws, 1 dispatches, PCAS action 0xc x1"


def qmd_words(program, grid, block, shared, registers, cbufs):
    """Version-3 QMD words for a launch: `cbufs` maps slot -> (address, size)."""
    words = [0] * gpu.QMD_WORDS
    words[12], words[13], words[14] = grid
    words[17] = shared
    words[18] = block[0] << 16 | 0xFF30
    words[19] = block[2] << 16 | block[1]
    words[20] = registers << 8 | sum(1 << slot for slot in cbufs)
    for slot, (address, size) in cbufs.items():
        words[32 + 2 * slot] = address & 0xFFFF_FFFF
        words[33 + 2 * slot] = (size >> 4) << 15 | address >> 32
    words[48], words[49] = program & 0xFFFF_FFFF, program >> 32
    return words


def test_loading_the_last_inline_qmd_word_launches_it():
    words = qmd_words(
        0x12_3456_7800, (8, 4, 2), (16, 2, 1), 0x400, 32, {0: (0x10_0000_0100, 0x30), 3: (0x11_0000, 0x1000)}
    )
    executor, _ = run(
        write(COMPUTE, gpu.SET_INLINE_QMD_ADDRESS_A, 0x1),
        write(COMPUTE, gpu.SET_INLINE_QMD_ADDRESS_B, 0x1063_D0D0),
        write(COMPUTE, gpu.LOAD_INLINE_QMD_DATA, *words[:40]),
        write(COMPUTE, gpu.LOAD_INLINE_QMD_DATA + 4 * 40, *words[40:]),
    )
    (event,) = executor.backend.events
    assert event.inline and event.qmd_address == 0x110_63D0_D000 and event.qmd == tuple(words)
    assert gpu.Qmd.parse(event.qmd) == gpu.Qmd(
        program=0x12_3456_7800,
        grid=(8, 4, 2),
        block=(16, 2, 1),
        shared_size=0x400,
        registers=32,
        cbufs={0: (0x10_0000_0100, 0x30), 3: (0x11_0000, 0x1000)},
    )
    assert executor.stats() == "gpu: 0 clears, 0 draws, 1 dispatches"


def test_unknown_methods_are_logged_once():
    executor, _ = run(write(THREE_D, 0x3000, 1), write(THREE_D, 0x3000, 2), write(COMPUTE, 0x3004, 3))
    assert executor.stats() == "gpu: 0 clears, 0 draws, 0 dispatches, new unknown methods 0xc797:0x3000 0xc7c0:0x3004"
    assert executor.unknown[(gpu.THREE_D, 0x3000)] == 2
    executor.run(write(THREE_D, 0x3000, 3))
    assert executor.stats() == "gpu: 0 clears, 0 draws, 0 dispatches"
