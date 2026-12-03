//! Builds synthetic instruction words from named bit fields, for tests (a port of the Python
//! tests' `tests/sassasm.py`).
//!
//! A test writes a program as [`Line`]s: the text the decoder must print, the opcode, and the
//! bit fields to set. [`program`] checks that [`crate::sass::decode`] prints exactly that text
//! for each instruction at its address, so a test reads as assembly and a wrong field fails
//! loudly. Every word is made up by the test from its fields, never taken from a game.
//!
//! This module is public so that the crate's integration tests can use it, and hidden from the
//! documentation: it isn't part of the crate's API.

use crate::sass;

/// The scheduling bits (bits 105 and up) of an independent instruction.
pub const CTRL: u128 = 0x7E0;

/// The special registers that [`s2r`] can read, with the number S2R gives each.
pub const SREG: [(&str, u64); 5] = [
    ("SR_LANEID", 0x00),
    ("SR_TID.X", 0x21),
    ("SR_TID.Y", 0x22),
    ("SR_TID.Z", 0x23),
    ("SR_CTAID.X", 0x25),
];

/// One instruction of a synthetic program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    /// The text the decoder must print for the instruction.
    pub text: String,
    /// The 12-bit opcode.
    pub opcode: u16,
    /// `(bit, value)` pairs: each value is ORed into the word at its bit.
    pub fields: Vec<(u32, u64)>,
    /// The guard predicate field (bits 12 to 15): 7 (PT) runs the instruction always.
    pub guard: u8,
}

impl Line {
    /// An unguarded line.
    pub fn new(text: impl Into<String>, opcode: u16, fields: &[(u32, u64)]) -> Self {
        Line {
            text: text.into(),
            opcode,
            fields: fields.to_vec(),
            guard: 7,
        }
    }

    /// The same line with the guard field set to `guard`. The text must print the guard too.
    pub fn guarded(mut self, guard: u8) -> Self {
        self.guard = guard;
        self
    }
}

/// The instruction word for `opcode` with `fields` set, as its low and high 64 bits.
///
/// Panics when a field doesn't fit in the 128-bit word.
pub fn word(opcode: u16, fields: &[(u32, u64)], guard: u8) -> (u64, u64) {
    let mut w = u128::from(opcode) | u128::from(guard) << 12 | CTRL << 105;
    for &(bit, value) in fields {
        let value = u128::from(value);
        assert!(
            bit < 128 && (bit == 0 || value >> (128 - bit) == 0),
            "the field at bit {bit} ({value:#x}) doesn't fit in the word"
        );
        w |= value << bit;
    }
    (w as u64, (w >> 64) as u64)
}

/// The program's code: each line's word, low half first, both little-endian.
///
/// Panics unless the decoder prints each line's text for its word at address `16 * line`.
pub fn program(lines: &[Line]) -> Vec<u8> {
    let mut out = Vec::with_capacity(lines.len() * 16);
    for (i, line) in lines.iter().enumerate() {
        let (lo, hi) = word(line.opcode, &line.fields, line.guard);
        let got = match sass::decode(lo, hi, i as u32 * 16) {
            Ok(ins) => ins.text(),
            Err(err) => panic!("line {i}: {}", err.described()),
        };
        assert!(
            got == line.text,
            "line {i}: the fields give '{got}', not '{}'",
            line.text
        );
        out.extend_from_slice(&lo.to_le_bytes());
        out.extend_from_slice(&hi.to_le_bytes());
    }
    out
}

/// The branch offset field (50 bits) from the instruction at `line` to the one at `target`.
pub const fn rel(line: i64, target: i64) -> u64 {
    ((target - line - 1) * 16) as u64 & ((1 << 50) - 1)
}

/// `S2R R{d}, {sr}`, where `sr` names one of [`SREG`]. Panics on another name.
pub fn s2r(d: u32, sr: &str) -> Line {
    let Some(&(_, number)) = SREG.iter().find(|(name, _)| *name == sr) else {
        panic!("no special register {sr} in SREG");
    };
    Line::new(
        format!("S2R R{d}, {sr}"),
        0x919,
        &[(16, d.into()), (72, number)],
    )
}

/// `MOV R{d}, {value:#x}`: a 32-bit immediate.
pub fn mov_imm(d: u32, value: u64) -> Line {
    Line::new(
        format!("MOV R{d}, {value:#x}"),
        0x802,
        &[(16, d.into()), (32, value)],
    )
}

/// `SUST.P.1D.R`: writes register `value` to element `R{coord}` of the 1D surface with the
/// handle (0, `index`). The Python helper's `index` defaults to 1.
pub fn store(coord: u32, value: u32, index: u32) -> Line {
    Line::new(
        format!("SUST.P.1D.R.IGN [R{coord}], R{value}, 0x0, {index:#x}"),
        0xB9B,
        &[
            (24, coord.into()),
            (32, value.into()),
            (40, index.into()),
            (72, 1),
        ],
    )
}

/// `EXIT`, unguarded: the Python helper `exit_()` with its defaults.
pub fn exit() -> Line {
    exit_guarded(7, "")
}

/// `EXIT` under the guard field `guard`, which the decoder prints as `guard_text`, such as
/// `"@P0 "`.
pub fn exit_guarded(guard: u8, guard_text: &str) -> Line {
    Line::new(format!("{guard_text}EXIT"), 0x94D, &[(87, 7)]).guarded(guard)
}

/// `BRA` to itself, at instruction `line`: the loop that ends a program.
pub fn bra_self(line: u32) -> Line {
    let rel = rel(line.into(), line.into());
    Line::new(
        format!("BRA {:#x}", line * 16),
        0x947,
        &[(32, rel), (87, 7)],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_is_its_words_in_order() {
        let code = program(&[
            s2r(0, "SR_TID.X"),
            mov_imm(1, 0x3F80_0000),
            store(0, 1, 1),
            exit_guarded(0, "@P0 "),
            exit(),
            bra_self(5),
        ]);
        assert_eq!(code.len(), 6 * 16);
        let (lo, hi) = word(0x919, &[(16, 0), (72, 0x21)], 7);
        assert_eq!(code[..16], [lo.to_le_bytes(), hi.to_le_bytes()].concat());
        assert_eq!(lo, 0x7919);
        assert_eq!(hi, 0x21 << 8 | 0x7E0 << 41);
    }

    #[test]
    fn rel_counts_from_the_next_instruction() {
        assert_eq!(rel(2, 2), (1 << 50) - 16);
        assert_eq!(rel(0, 3), 0x20);
    }

    #[test]
    #[should_panic(expected = "line 1: the fields give 'NOP', not 'EXIT'")]
    fn a_wrong_field_fails_loudly() {
        program(&[exit(), Line::new("EXIT", 0x918, &[])]);
    }

    #[test]
    #[should_panic(expected = "line 0: UnknownInstruction: opcode 0xfff at 0x0")]
    fn an_unknown_opcode_fails_loudly() {
        program(&[Line::new("", 0xFFF, &[])]);
    }
}
