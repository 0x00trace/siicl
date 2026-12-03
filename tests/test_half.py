"""Packed half precision (HADD2, HSETP2): decoder guards, interpreter values, translator refusals,
and the translation against the interpreter on a Vulkan GPU (skipped without one).

A register holds two f16 lanes: lane 0 in bits 0-15, lane 1 in bits 16-31.
"""

import copy
import struct

import pytest

from siicl import interp, sass, translate, vk
from tests.sassasm import bra_self, exit_, program, word
from tests.sassasm import store as sust
from tests.test_translate import INFO, LOAD_PAIR, launch_for, pairs
from tests.test_translate_graphics import raw


def hadd2(d, a, b, fields=None):
    return raw(0x230, {16: d, 24: a, 32: b, 78: 1, **(fields or {})})


def hsetp2(p0, p1, a, b, cmp, bop, pin, fields=None):
    return raw(0x234, {24: a, 32: b, 76: cmp, 69: bop, 81: p0, 84: p1, 87: pin, **(fields or {})})


GT, EQ, LTU, NEU = 4, 2, 9, 13
AND, OR, XOR = 0, 1, 2
H0_H0, H1_H1 = 2, 3

HALF_PROGRAM = [
    *LOAD_PAIR,  # R2, R3
    hadd2(4, 255, 2, {72: 1, 60: H0_H0}),  # HADD2.F32 R4, -RZ, R2.H0_H0
    hadd2(5, 255, 2, {72: 1, 60: H1_H1}),  # HADD2.F32 R5, -RZ, R2.H1_H1
    hadd2(6, 2, 3, {62: 1, 63: 1, 77: 1}),  # HADD2.F32.SAT R6, R2, -|R3|
    hadd2(7, 2, 3, {72: 1, 74: H1_H1, 60: H0_H0}),  # HADD2.F32 R7, -R2.H1_H1, R3.H0_H0
    hsetp2(0, 1, 2, 3, GT, AND, 7),  # HSETP2.GT.AND P0, P1, R2, R3, PT
    hsetp2(2, 3, 2, 3, LTU, OR, 0, {74: H1_H1, 62: 1, 90: 1}),  # .LTU.OR P2, P3, R2.H1_H1, |R3|, !P0
    hsetp2(4, 5, 2, 3, EQ, XOR, 1, {72: 1, 60: H1_H1}),  # .EQ.XOR P4, P5, -R2, R3.H1_H1, P1
    raw(0x434, {24: 2, 74: H0_H0, 32: 0x3800, 48: 0x3800, 76: NEU, 81: 6, 84: 7, 87: 7}),  # P6 = R2.H0_H0 != 0.5
    raw(0x803, {16: 8, 24: 255, 32: 0x7F}),  # P2R R8, PR, RZ, 0x7f
    raw(0x630, {16: 9, 24: 255, 72: 1, 38: 4, 54: 3, 60: H0_H0, 78: 1}),  # HADD2.F32 R9, -RZ, c[0x3][0x4].H0_H0
    *(sust(0, r, r - 3) for r in range(4, 10)),
    exit_(),
    bra_self(20),
]
HSETP2_LINES = [7, 8, 9, 10]

HALVES = [0x3C00, 0xC000, 0x3800, 0x8000, 0x0000, 0x0001, 0x83FF, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0x3E00]
HALVES += [0xB800, 0x3C01, 0x0400, 0xFFFF]
HALF_WORDS = [HALVES[i] | HALVES[(i * 5 + 3) % 16] << 16 for i in range(16)]
HALF_WORDS += [0x3C003C00, 0x38003800, 0x80000000, 0x00008000, 0xC4003800]


def fbits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def run_interp(lines, w2: int, w3: int, h_and: bool = False) -> list[int]:
    """Thread 0's stores, with R2 = w2 and R3 = w3."""
    prog = interp.Program(program(*lines), INFO)
    if h_and:
        for i in HSETP2_LINES:
            prog.instructions[i].mods.append("H_AND")
    launch = launch_for(prog, {3: pairs([w2, w3])})
    interp.run(prog, launch)
    return [launch.surfaces[(0, i)].data[0] for i in range(1, 7)]


def test_lanes_and_operand_modifiers():
    # R2: lane 0 = 1.0, lane 1 = -2.0. R3: lane 0 = 0.5, lane 1 = -4.0.
    r4, r5, r6, r7, preds, r9 = run_interp(HALF_PROGRAM, 0xC0003C00, 0xC4003800)
    assert (r4, r5, r9) == (fbits(1.0), fbits(-2.0), fbits(0.5))  # c[0x3][0x4] is R3 of thread 0
    assert r6 == fbits(0.5)  # saturate(1.0 - |0.5|)
    assert r7 == fbits(2.5)  # -(-2.0) + 0.5
    p = [bool(preds >> i & 1) for i in range(7)]
    assert p[0] and p[1]  # 1 > 0.5 and -2 > -4: each lane's comparison, not FSETP's !c
    assert p[2] and p[3]  # -2 < 0.5 and -2 < 4
    assert p[4] and p[5]  # -1 == -4 and 2 == -4 are false, xor P1 (true)
    assert p[6]  # 1.0 != 0.5


def test_h_and_combines_both_lanes():
    # lane 0: 1 > 0.5 is true, lane 1: -2 > 4 is false.
    preds = run_interp(HALF_PROGRAM, 0xC0003C00, 0x44003800, h_and=True)[4]
    assert preds & 3 == 0b10  # P0 = (c0 && c1) = false, P1 = !(c0 && c1) = true
    preds = run_interp(HALF_PROGRAM, 0xC0003C00, 0x44003800)[4]
    assert preds & 3 == 0b01


def test_special_values_widen_exactly():
    r4, r5, *_ = run_interp(HALF_PROGRAM, 0x83FF0001, 0)
    assert r4 == fbits(2.0**-24)  # the smallest subnormal
    assert r5 == fbits(-(1023 * 2.0**-24))
    r4, r5, *_ = run_interp(HALF_PROGRAM, 0xFC007BFF, 0)
    assert (r4, r5) == (fbits(65504.0), 0xFF800000)
    r4, *_ = run_interp(HALF_PROGRAM, 0x8000, 0)
    assert r4 == 0x80000000  # -RZ + -0 keeps the sign


@pytest.mark.parametrize(
    "line, reason",
    [
        (raw(0x230, {16: 4, 24: 2, 32: 3}), "packed half result"),
        (raw(0x230, {16: 4, 24: 2, 32: 3, 78: 1, 80: 1}), "modifier FTZ"),
        (raw(0x230, {16: 4, 24: 2, 32: 3, 78: 1, 60: 1}), "swizzle .F32"),
        (raw(0x430, {16: 4, 24: 2, 32: 0x3800, 48: 0x3C00, 78: 1}), "different halves"),
    ],
)
def test_unsupported_forms_are_refused(line, reason):
    prog = interp.Program(program(line, exit_(), bra_self(2)), INFO)
    with pytest.raises(translate.Unsupported, match=reason):
        translate.translate(prog.instructions, INFO)
    assert any(reason in why for _, why in prog.unsupported())


@pytest.mark.parametrize("fields", [{64: 1}, {68: 1}, {71: 1}])
def test_decoder_refuses_unknown_hsetp2_bits(fields):
    with pytest.raises(sass.UnknownInstruction):
        sass.decode(*word(0x234, {24: 2, 32: 3, 81: 0, 84: 1, 87: 7, **fields}), 0)


@pytest.fixture(scope="module")
def gpu():
    try:
        g = vk.Gpu()
    except vk.VulkanError as err:
        pytest.skip(f"no Vulkan GPU: {err}")
    yield g
    g.close()


def is_nan(bits):
    return bits & 0x7F800000 == 0x7F800000 and bits & 0x7FFFFF != 0


@pytest.mark.parametrize("h_and", [False, True])
def test_gpu_matches_the_interpreter(gpu, h_and):
    prog = interp.Program(program(*HALF_PROGRAM), INFO)
    if h_and:
        for i in HSETP2_LINES:
            prog.instructions[i].mods.append("H_AND")
    tr = translate.translate(prog.instructions, INFO)
    cpu = launch_for(prog, {3: pairs(HALF_WORDS)})
    on_gpu = copy.deepcopy(cpu)
    interp.run(prog, cpu)
    assert gpu.run(tr, on_gpu).status == 0
    # A NaN may differ in its bits: SPIR-V leaves them to the driver, and NVIDIA's driver on the host
    # does not give the console's 0x7fffffff either. The console's NaNs are milestone 6 stage 3.
    for handle, surf in cpu.surfaces.items():
        got = on_gpu.surfaces[handle].data
        bad = [
            (t, f"{surf.data[4 * t]:#010x}", f"{got[4 * t]:#010x}")
            for t in range(32)
            if surf.data[4 * t] != got[4 * t] and not (is_nan(surf.data[4 * t]) and is_nan(got[4 * t]))
        ]
        assert not bad, f"surface {handle}: thread, cpu, gpu = {bad[:6]}"
