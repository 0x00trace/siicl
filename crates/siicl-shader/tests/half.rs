//! Ports of the refusal tests of `tests/test_half.py`: the half-precision forms the translator
//! refuses, and the HSETP2 bits the decoder refuses.

mod common;

use common::{INFO, assert_err, instructions, raw, with};
use siicl_shader::sass;
use siicl_shader::sassasm::{self, Line, bra_self, exit};
use siicl_shader::translate::{self, DEFAULT_STEP_LIMIT};

/// The fields of `HADD2 R4, R2, R3`, with `more` added.
fn hadd2(more: &[(u32, u64)]) -> Line {
    raw(0x230, &with(&[(16, 4), (24, 2), (32, 3)], more), 7)
}

/// Translating a program of `line` refuses it with `message` (`test_unsupported_forms_are_refused`).
#[track_caller]
fn unsupported_forms_are_refused(line: Line, message: &str) {
    let program = instructions(&[line, exit(), bra_self(2)]);
    assert_err(
        translate::translate(&program, &INFO, DEFAULT_STEP_LIMIT, false),
        "Unsupported",
        message,
    );
}

#[test]
fn unsupported_forms_are_refused_packed_half_result() {
    unsupported_forms_are_refused(
        hadd2(&[]),
        "0x0000 HADD2 R4, R2, R3: HADD2 with a packed half result",
    );
}

#[test]
fn unsupported_forms_are_refused_modifier_ftz() {
    unsupported_forms_are_refused(
        hadd2(&[(78, 1), (80, 1)]),
        "0x0000 HADD2.F32.FTZ R4, R2, R3: modifier FTZ",
    );
}

#[test]
fn unsupported_forms_are_refused_swizzle_f32() {
    unsupported_forms_are_refused(
        hadd2(&[(78, 1), (60, 1)]),
        "0x0000 HADD2.F32 R4, R2, R3.F32: half operand swizzle .F32",
    );
}

#[test]
fn unsupported_forms_are_refused_different_halves() {
    unsupported_forms_are_refused(
        raw(
            0x430,
            &[(16, 4), (24, 2), (32, 0x3800), (48, 0x3C00), (78, 1)],
            7,
        ),
        "0x0000 HADD2.F32 R4, R2, 1, 0.5: half immediate pair with different halves",
    );
}

#[test]
fn decoder_refuses_unknown_hsetp2_bits() {
    for field in [64, 68, 71] {
        let fields = with(
            &[(24, 2), (32, 3), (81, 0), (84, 1), (87, 7)],
            &[(field, 1)],
        );
        let (lo, hi) = sassasm::word(0x234, &fields, 7);
        assert_err(
            sass::decode(lo, hi, 0),
            "UnknownInstruction",
            "unknown HSETP2 bits",
        );
    }
}
