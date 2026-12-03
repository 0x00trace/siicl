//! The SASS decoder: NVIDIA's native instructions for the SM86 generation, 16 bytes each.
//!
//! (Module documentation to come with the decoders: the instruction word, its fields, and the text
//! nvdisasm prints, which this module reproduces exactly.)

use crate::{Error, Result};

/// What an operand is. `name()` gives the Python module's string for it, which error messages print.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Reg,
    Ureg,
    Pred,
    Upred,
    Breg,
    Cbuf,
    Imm,
    Fimm,
    Attr,
    Label,
    Sreg,
    Text,
    Addr,
    Himm,
    Brx,
    Ret,
}

impl Kind {
    pub const fn name(self) -> &'static str {
        match self {
            Kind::Reg => "reg",
            Kind::Ureg => "ureg",
            Kind::Pred => "pred",
            Kind::Upred => "upred",
            Kind::Breg => "breg",
            Kind::Cbuf => "cbuf",
            Kind::Imm => "imm",
            Kind::Fimm => "fimm",
            Kind::Attr => "attr",
            Kind::Label => "label",
            Kind::Sreg => "sreg",
            Kind::Text => "text",
            Kind::Addr => "addr",
            Kind::Himm => "himm",
            Kind::Brx => "brx",
            Kind::Ret => "ret",
        }
    }
}

/// A plain register that another operand names: the index of a cbuf, attr, brx or ret operand,
/// or the base and the added uniform register of an addr. `kind` is `Reg` or `Ureg`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Reg {
    pub kind: Kind,
    pub value: u8,
}

impl Reg {
    pub const fn gpr(value: u8) -> Self {
        Self {
            kind: Kind::Reg,
            value,
        }
    }

    pub const fn ureg(value: u8) -> Self {
        Self {
            kind: Kind::Ureg,
            value,
        }
    }

    /// RZ or URZ, which read as zero.
    pub const fn is_zero(self) -> bool {
        matches!((self.kind, self.value), (Kind::Reg, 255) | (Kind::Ureg, 63))
    }

    /// The same register as a whole operand.
    pub const fn operand(self) -> Operand {
        Operand::new(self.kind, self.value as i64)
    }
}

/// One operand. Plain data, copied freely.
///
/// `value` holds the number of every kind but `Text` and `Sreg`, whose value is `text`
/// (the Python module keeps both in `value`). A float immediate keeps its bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Operand {
    pub kind: Kind,
    pub value: i64,
    /// The value of a `Text` or `Sreg` operand, such as `"PR"` or `"SR_TID.X"`.
    pub text: &'static str,
    /// cbuf: the bank number.
    pub bank: u8,
    /// cbuf and attr: the index register; addr: the base register; brx and ret: the target register.
    pub index: Option<Reg>,
    /// addr: the uniform register added to the address.
    pub extra: Option<Reg>,
    /// addr: the base register is multiplied by this.
    pub scale: u8,
    pub neg: bool,
    pub abs: bool,
    /// Predicates: negated (`not_` in Python).
    pub not: bool,
    pub reuse: bool,
    /// Kept for its meaning, but nvdisasm doesn't print it (such as a PT predicate).
    pub hidden: bool,
    /// Such as `".H0_H0"` or `".X4"`.
    pub suffix: &'static str,
}

impl Operand {
    pub const fn new(kind: Kind, value: i64) -> Self {
        Self {
            kind,
            value,
            text: "",
            bank: 0,
            index: None,
            extra: None,
            scale: 1,
            neg: false,
            abs: false,
            not: false,
            reuse: false,
            hidden: false,
            suffix: "",
        }
    }

    /// A `Text` or `Sreg` operand.
    pub const fn named(kind: Kind, text: &'static str) -> Self {
        let mut op = Self::new(kind, 0);
        op.text = text;
        op
    }

    /// The register this operand names, for a `Reg` or `Ureg` operand.
    pub const fn as_reg(&self) -> Option<Reg> {
        match self.kind {
            Kind::Reg | Kind::Ureg => Some(Reg {
                kind: self.kind,
                value: self.value as u8,
            }),
            _ => None,
        }
    }

    /// The operand without its modifiers, as nvdisasm prints it (`Operand.core`).
    pub fn core(&self) -> String {
        todo!("sass decoder")
    }

    /// The operand as nvdisasm prints it (`Operand.text`).
    pub fn text(&self) -> String {
        todo!("sass decoder")
    }
}

/// RZ or URZ (`sass._is_zero_reg`).
pub const fn is_zero_reg(op: &Operand) -> bool {
    matches!((op.kind, op.value), (Kind::Reg, 255) | (Kind::Ureg, 63))
}

/// The most modifiers an instruction has.
pub const MAX_MODS: usize = 8;
/// The most operands an instruction has.
pub const MAX_OPERANDS: usize = 8;

/// One decoded instruction. Its modifiers keep their positions, empty ones included, as in
/// the Python module, since the translator reads some by position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Instruction {
    pub address: u32,
    pub opcode: u16,
    pub name: &'static str,
    mods: [&'static str; MAX_MODS],
    mod_count: u8,
    pub guard: Option<Operand>,
    operands: [Operand; MAX_OPERANDS],
    operand_count: u8,
    pub separator: &'static str,
    pub uniform_guard: bool,
    /// nvdisasm prints "c[0x6] [0x398]" for some packed-half operands.
    pub cbuf_space: bool,
}

impl Instruction {
    /// An instruction with these modifiers and operands; `address`, `opcode` and `guard` are
    /// filled in by `decode`. Panics past `MAX_MODS` or `MAX_OPERANDS`.
    pub fn new(name: &'static str, mods: &[&'static str], operands: &[Operand]) -> Self {
        let mut ins = Self {
            address: 0,
            opcode: 0,
            name,
            mods: [""; MAX_MODS],
            mod_count: mods.len() as u8,
            guard: None,
            operands: [Operand::new(Kind::Text, 0); MAX_OPERANDS],
            operand_count: operands.len() as u8,
            separator: ", ",
            uniform_guard: false,
            cbuf_space: false,
        };
        ins.mods[..mods.len()].copy_from_slice(mods);
        ins.operands[..operands.len()].copy_from_slice(operands);
        ins
    }

    pub fn mods(&self) -> &[&'static str] {
        &self.mods[..self.mod_count as usize]
    }

    pub fn operands(&self) -> &[Operand] {
        &self.operands[..self.operand_count as usize]
    }

    pub fn operands_mut(&mut self) -> &mut [Operand] {
        &mut self.operands[..self.operand_count as usize]
    }

    /// The instruction as nvdisasm prints it (`Instruction.text`).
    pub fn text(&self) -> String {
        todo!("sass decoder")
    }
}

/// Decode one instruction from its two little-endian 64-bit words. Fails with
/// `UnknownInstruction` for opcodes and forms without a layout.
pub fn decode(lo: u64, hi: u64, address: u32) -> Result<Instruction> {
    let _ = (lo, hi);
    Err(Error::unknown_instruction(format!(
        "opcode {:#05x} at {address:#x}",
        lo & 0xFFF
    )))
}
