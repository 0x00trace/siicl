//! Builders for tests of the macro engine and the engines: instructions and macro programs.

use crate::mme::{ADD, Alu, Instruction, OUT_ALU0, OUT_IMM1, Out, ZERO};

pub const A0: Alu = Alu {
    op: ADD,
    dst: ZERO,
    src0: ZERO,
    src1: ZERO,
    imm: 0,
};
pub const O0: Out = Out { method: 0, emit: 0 };

pub fn alu(op: u8, dst: u8, src0: u8, src1: u8, imm: i64) -> Alu {
    Alu {
        op,
        dst,
        src0,
        src1,
        imm: (imm & 0xFFFF) as u16,
    }
}

/// `alu(ADD, imm=...)`: an ALU that only puts its immediate in front of the outputs.
pub fn put(imm: i64) -> Alu {
    alu(ADD, ZERO, ZERO, ZERO, imm)
}

pub fn out(method: u8, emit: u8) -> Out {
    Out { method, emit }
}

pub fn inst(alu0: Alu, alu1: Alu, out0: Out, out1: Out) -> Instruction {
    Instruction {
        alu0,
        alu1,
        out0,
        out1,
        ..Instruction::default()
    }
}

/// An instruction with ALU 0 only.
pub fn one(alu0: Alu) -> Instruction {
    inst(alu0, A0, O0, O0)
}

pub fn ended(i: Instruction) -> Instruction {
    Instruction {
        end_next: true,
        ..i
    }
}

pub fn emit_method(method: u32, inc: u32) -> i64 {
    i64::from(method >> 2 | inc << 12)
}

/// Words of a macro: the instructions and a NOP, with the last instruction marked so the macro
/// ends after the NOP.
pub fn program(insts: &[Instruction], end: bool) -> Vec<u32> {
    let mut insts = insts.to_vec();
    if end {
        let last = insts.len() - 1;
        insts[last].end_next = true;
    }
    insts.push(Instruction::default());
    insts.iter().flat_map(|i| i.encode()).collect()
}

/// Emits register r to `method`: ALU0 = r + 0, method from imm1.
pub fn emit_reg(r: u8, method: u32) -> Instruction {
    inst(
        alu(ADD, ZERO, r, ZERO, 0),
        put(emit_method(method, 0)),
        out(OUT_IMM1, OUT_ALU0),
        O0,
    )
}
