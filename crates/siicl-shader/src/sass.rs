//! Decoder for NVIDIA's 128-bit GPU instruction encoding (Volta and later), as used by
//! SM 8.6-class Ampere GPUs such as the Switch 2's.
//!
//! [`decode`] turns one instruction, given as its two little-endian 64-bit halves, into an
//! [`Instruction`]: its mnemonic, modifiers, predicate guard and structured operands.
//! [`Instruction::text`] prints it the way `nvdisasm --binary SM86` does, so the decoder can be
//! checked against NVIDIA's disassembler; a shader translator works from the structured form.
//! Opcodes the decoder does not know fail with `UnknownInstruction`.
//!
//! This is a port of the Python module `siicl.sass`, which stays the reference: every text and
//! every error message matches it. The field layouts were worked out by comparing encodings
//! with nvdisasm output, and `docs/sass-decoder.md` describes them.
//!
//! # Operands
//!
//! Each opcode has a fixed list of operands, so a consumer can find an operand by its position:
//!
//! - Operands that nvdisasm leaves out stay in the list with `hidden` set, such as the `PT`
//!   carry predicate of `IADD3`, the `PT` predicate of an unconditional `BRA`, and a full
//!   texture write mask.
//! - Memory and surface addresses are [`Kind::Addr`] operands: a base register (`index`), its
//!   `scale`, an optional uniform register (`extra`) and a byte offset (`value`).
//! - Packed-half immediates are [`Kind::Himm`] operands holding the 16-bit value. `BRX` and
//!   `RET` targets are [`Kind::Brx`] and [`Kind::Ret`] operands with the register in `index`.
//!
//! # Common fields
//!
//! | Bits | Field |
//! |---|---|
//! | 0-11 | Opcode. For arithmetic opcodes, bits 0-8 name the operation and bits 9-11 the operand form. |
//! | 12-14, 15 | Predicate guard and its negation (7 means always) |
//! | 16-23 | Destination register (255 is RZ) |
//! | 24-31 | Source A register |
//! | 32-63 | Source B: register (32-39), 32-bit immediate, uniform register (32-37), or constant buffer |
//! | 38-53, 54-58 | Constant buffer byte offset and bank |
//! | 64-71 | Source C register (also the first destination of texture instructions) |
//! | 81-83, 84-86 | Destination predicates |
//! | 87-89, 90 | Source predicate and its negation |
//! | 91 | Set when an operand is a uniform register |
//! | 105-121 | Scheduling: stall count, yield, barriers, wait mask |
//! | 122-125 | Operand reuse flags for sources A, B and C |
//!
//! The operand form in bits 9-11 says where sources B and C come from: 1 is two registers,
//! 2 and 3 a register with an immediate or a constant buffer for C, 4, 5 and 6 an immediate,
//! a constant buffer or a uniform register for B, and 7 a uniform register for C.
//!
//! # Printing rules that nvdisasm follows
//!
//! - Float immediates print with `%.20g`, except values of 1e10 and up, which print with
//!   `%.20e`. Infinities print as `+INF ` with a trailing space.
//! - `.reuse` is never printed on RZ.
//! - IMAD prints aliases: `IMAD.MOV` when A and B are RZ, `IMAD.IADD` for a multiplier of 1,
//!   and `IMAD.SHL` for unsigned multiplies by a power of two, except 0x10000.
//! - A packed-half operand in a constant buffer prints as `c[0x6] [0x398]`, with a space.
//! - Negative memory offsets print as `+-0x20`.
//!
//! # Performance
//!
//! Decoding allocates nothing: an [`Instruction`] holds its modifiers and operands in fixed
//! arrays ([`MAX_MODS`] and [`MAX_OPERANDS`]), and every string it holds comes from a static
//! table. A 4096-entry table built at compile time maps each opcode to its decoder.

use core::fmt::Write;

use crate::{Error, Result};

/// What an operand is. `name()` gives the Python module's string for it, which error messages print.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// A general register, R0 to R254, or RZ (255).
    Reg,
    /// A uniform register, UR0 to UR62, or URZ (63).
    Ureg,
    /// A predicate, P0 to P6, or PT (7).
    Pred,
    /// A uniform predicate, UP0 to UP6, or UPT (7).
    Upred,
    /// A convergence barrier register, B0 to B15.
    Breg,
    /// A constant buffer slot: `bank`, the byte offset in `value`, and an optional index register.
    Cbuf,
    /// An integer immediate.
    Imm,
    /// A 32-bit float immediate, kept as its bits.
    Fimm,
    /// An attribute slot: the byte offset in `value`, and an optional index register.
    Attr,
    /// A branch target: an absolute address.
    Label,
    /// A special register, such as SR_TID.X, named in `text`.
    Sreg,
    /// Text printed as it is, such as "PR" or a texture dimension.
    Text,
    /// A memory address: the base register in `index`, `scale`, `extra` and the offset in `value`.
    Addr,
    /// A 16-bit float immediate, kept as its bits.
    Himm,
    /// An indirect branch: the register in `index` and an offset in `value`.
    Brx,
    /// A return: the register in `index` and the target in `value`.
    Ret,
}

impl Kind {
    /// The Python module's name for this kind, such as `"reg"`.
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
    /// The general register R`value`.
    pub const fn gpr(value: u8) -> Self {
        Self {
            kind: Kind::Reg,
            value,
        }
    }

    /// The uniform register UR`value`.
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
    /// An operand of this kind and value, with no modifiers (scale 1).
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
        let mut out = String::with_capacity(16);
        self.write_core(&mut out);
        out
    }

    /// The operand as nvdisasm prints it (`Operand.text`): `core()` with its sign, absolute
    /// value bars, `.reuse` (never on RZ or URZ) and suffix.
    pub fn text(&self) -> String {
        let mut out = String::with_capacity(16);
        self.write_text(&mut out);
        out
    }

    /// Append `core()` to `out`.
    ///
    /// The Python module fails on a brx, ret or addr operand without its register; decoded
    /// operands always have one, and here a missing register prints as nothing (addr: as RZ).
    pub fn write_core(&self, out: &mut String) {
        let v = self.value;
        // Writing to a String can't fail, so the results of write! are ignored.
        match self.kind {
            Kind::Reg if v == 255 => out.push_str("RZ"),
            Kind::Reg => _ = write!(out, "R{v}"),
            Kind::Ureg if v == 63 => out.push_str("URZ"),
            Kind::Ureg => _ = write!(out, "UR{v}"),
            Kind::Pred | Kind::Upred => {
                if self.not {
                    out.push('!');
                }
                let prefix = if self.kind == Kind::Pred { "" } else { "U" };
                if v == 7 {
                    _ = write!(out, "{prefix}PT");
                } else {
                    _ = write!(out, "{prefix}P{v}");
                }
            }
            Kind::Breg => _ = write!(out, "B{v}"),
            Kind::Cbuf => {
                _ = write!(out, "c[{:#x}][", self.bank);
                match self.index {
                    Some(index) if !index.is_zero() => {
                        index.operand().write_core(out);
                        if v != 0 {
                            out.push('+');
                            write_hex(out, v);
                        }
                    }
                    _ => write_hex(out, v),
                }
                out.push(']');
            }
            Kind::Attr => {
                out.push_str("a[");
                if let Some(index) = self.index.filter(|r| !r.is_zero()) {
                    index.operand().write_core(out);
                    out.push('+');
                }
                write_hex(out, v);
                out.push(']');
            }
            Kind::Addr => self.write_addr(out),
            Kind::Himm => write_f16(out, v as u16),
            Kind::Brx | Kind::Ret => {
                if let Some(index) = self.index {
                    index.operand().write_core(out);
                }
                out.push(' ');
                write_hex(out, v);
            }
            Kind::Imm | Kind::Label => write_hex(out, v),
            Kind::Fimm => write_f32(out, v as u32),
            Kind::Sreg | Kind::Text => out.push_str(self.text),
        }
    }

    /// Append `text()` to `out`.
    pub fn write_text(&self, out: &mut String) {
        if self.neg {
            out.push('-');
        }
        if self.abs {
            out.push('|');
        }
        self.write_core(out);
        if self.abs {
            out.push('|');
        }
        if self.reuse && !is_zero_reg(self) {
            out.push_str(".reuse");
        }
        out.push_str(self.suffix);
    }

    /// An addr operand (`sass._addr_text`): the base register with its scale, the uniform
    /// register added to it, and the offset, joined by "+", such as "[R2.X4+0x10]".
    fn write_addr(&self, out: &mut String) {
        out.push('[');
        let start = out.len();
        let base = self.index.filter(|r| !r.is_zero());
        if let Some(base) = base {
            base.operand().write_core(out);
            if self.scale > 1 {
                _ = write!(out, ".X{}", self.scale);
            }
        }
        if let Some(extra) = self.extra.filter(|r| !r.is_zero()) {
            if base.is_some() {
                out.push_str(".U32+");
            }
            extra.operand().write_core(out);
        }
        if self.value != 0 {
            if out.len() > start {
                out.push('+');
            }
            write_hex(out, self.value);
        } else if out.len() == start {
            match self.index {
                Some(base) if base.kind != Kind::Reg => base.operand().write_core(out),
                _ => out.push_str("RZ"),
            }
        }
        out.push(']');
    }
}

/// RZ or URZ (`sass._is_zero_reg`).
pub const fn is_zero_reg(op: &Operand) -> bool {
    matches!((op.kind, op.value), (Kind::Reg, 255) | (Kind::Ureg, 63))
}

/// PT or UPT, not negated: the always-true predicate (`sass._is_pt`).
pub const fn is_pt(op: &Operand) -> bool {
    matches!(op.kind, Kind::Pred | Kind::Upred) && op.value == 7 && !op.not
}

/// The most modifiers an instruction has.
pub const MAX_MODS: usize = 8;
/// The most operands an instruction has.
pub const MAX_OPERANDS: usize = 8;

/// One decoded instruction. Its modifiers keep their positions, empty ones included, as in
/// the Python module, since the translator reads some by position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Instruction {
    /// The byte address of the instruction in its program.
    pub address: u32,
    /// The 12-bit opcode, bits 0 to 11.
    pub opcode: u16,
    /// The mnemonic, such as "FFMA".
    pub name: &'static str,
    mods: [&'static str; MAX_MODS],
    mod_count: u8,
    /// The predicate the instruction runs under, `None` when it always runs.
    pub guard: Option<Operand>,
    operands: [Operand; MAX_OPERANDS],
    operand_count: u8,
    /// What goes between operands: always ", ".
    pub separator: &'static str,
    /// The guard is a uniform predicate (UP0 rather than P0), for uniform-datapath instructions.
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

    /// The modifiers in their fixed positions, empty ones included; `text()` skips the empty ones.
    pub fn mods(&self) -> &[&'static str] {
        &self.mods[..self.mod_count as usize]
    }

    /// The operands in their fixed positions, hidden ones included.
    pub fn operands(&self) -> &[Operand] {
        &self.operands[..self.operand_count as usize]
    }

    /// The operands, to change in place.
    pub fn operands_mut(&mut self) -> &mut [Operand] {
        &mut self.operands[..self.operand_count as usize]
    }

    /// The instruction as nvdisasm prints it (`Instruction.text`), such as
    /// "@!P0 FFMA.FTZ R1, R2, R3, R4".
    pub fn text(&self) -> String {
        let mut out = String::with_capacity(64);
        self.write_text(&mut out);
        out
    }

    /// Append `text()` to `out`.
    pub fn write_text(&self, out: &mut String) {
        let start = out.len();
        if let Some(guard) = &self.guard {
            out.push('@');
            guard.write_core(out);
            out.push(' ');
        }
        out.push_str(self.name);
        for m in self.mods().iter().filter(|m| !m.is_empty()) {
            out.push('.');
            out.push_str(m);
        }
        let mut shown = self.operands().iter().filter(|op| !op.hidden);
        let Some(first) = shown.next() else {
            return;
        };
        out.push(' ');
        let body = out.len();
        first.write_text(out);
        for op in shown {
            out.push_str(self.separator);
            op.write_text(out);
        }
        if self.cbuf_space {
            let mut i = body;
            while let Some(at) = out[i..].find("][") {
                out.insert(i + at + 1, ' ');
                i += at + 3;
            }
        }
        let end = start + out[start..].trim_end().len();
        out.truncate(end);
    }
}

/// An integer as Python's `_hex` and `{v:#x}` print it: "0x1f", or "-0x1f" below zero.
fn write_hex(out: &mut String, v: i64) {
    if v < 0 {
        out.push('-');
    }
    _ = write!(out, "{:#x}", v.unsigned_abs());
}

/// A small buffer for the digits of a float, so formatting one allocates nothing.
struct Digits {
    buf: [u8; 48],
    len: usize,
}

impl Digits {
    /// The value as Rust's `{:.N$e}` prints it, such as "-1.50e-7".
    fn exp(value: f64, precision: usize) -> Self {
        let mut d = Self {
            buf: [0; 48],
            len: 0,
        };
        _ = write!(d, "{value:.precision$e}");
        d
    }

    fn as_str(&self) -> &str {
        // Only whole &str values are written, so the bytes are UTF-8.
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

impl Write for Digits {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let end = self.len + s.len();
        let dst = self.buf.get_mut(self.len..end).ok_or(core::fmt::Error)?;
        dst.copy_from_slice(s.as_bytes());
        self.len = end;
        Ok(())
    }
}

/// Append an exponent as C's printf writes it: "e+10", "e-07".
fn write_exponent(out: &mut String, exp: &str) {
    let (sign, digits) = match exp.strip_prefix('-') {
        Some(digits) => ('-', digits),
        None => ('+', exp),
    };
    out.push('e');
    out.push(sign);
    if digits.len() < 2 {
        out.push('0');
    }
    out.push_str(digits);
}

/// A 32-bit float, given by its bits, as nvdisasm prints it (`sass._f32`): Python's `%.20g`,
/// or `%.20e` from 1e10 up; infinities and NaNs as "+INF ", "-QNAN " and such, with the
/// trailing space nvdisasm prints (`Instruction.text` strips it at the end of a line).
fn write_f32(out: &mut String, bits: u32) {
    let f = f32::from_bits(bits);
    let negative = bits >> 31 != 0;
    if f.is_infinite() {
        out.push_str(if negative { "-INF " } else { "+INF " });
        return;
    }
    if f.is_nan() {
        out.push(if negative { '-' } else { '+' });
        out.push_str(if bits & 0x40_0000 != 0 {
            "QNAN "
        } else {
            "SNAN "
        });
        return;
    }
    let v = f64::from(f);
    if v.abs() >= 1e10 {
        // %.20e: Rust prints "1.00000000000000000000e10", Python "...e+10".
        let d = Digits::exp(v, 20);
        let (mantissa, exp) = d.as_str().split_once('e').unwrap_or((d.as_str(), "0"));
        out.push_str(mantissa);
        write_exponent(out, exp);
    } else {
        write_g20(out, v);
    }
}

/// Python's `%.20g`: 20 significant digits, in fixed notation for exponents -4 to 19 and in
/// exponent notation otherwise, with trailing zeros and a trailing point removed.
fn write_g20(out: &mut String, v: f64) {
    // Round to 20 significant digits once (ties to even, as Python does), then lay them out.
    let d = Digits::exp(v, 19);
    let (mantissa, exp) = d.as_str().split_once('e').unwrap_or((d.as_str(), "0"));
    let x: i32 = exp.parse().unwrap_or(0);
    let mantissa = match mantissa.strip_prefix('-') {
        Some(m) => {
            out.push('-');
            m
        }
        None => mantissa,
    };
    // "d.ddd...": the first digit, and the 19 after the point.
    let (lead, rest) = mantissa.split_at(1);
    let rest = rest.strip_prefix('.').unwrap_or(rest);
    if (-4..20).contains(&x) {
        if x >= 0 {
            let x = x as usize;
            out.push_str(lead);
            out.push_str(&rest[..x]);
            let frac = rest[x..].trim_end_matches('0');
            if !frac.is_empty() {
                out.push('.');
                out.push_str(frac);
            }
        } else {
            out.push_str("0.");
            for _ in 0..(-x - 1) {
                out.push('0');
            }
            out.push_str(lead);
            out.push_str(rest.trim_end_matches('0'));
        }
    } else {
        out.push_str(lead);
        let frac = rest.trim_end_matches('0');
        if !frac.is_empty() {
            out.push('.');
            out.push_str(frac);
        }
        write_exponent(out, exp);
    }
}

/// A 16-bit float, given by its bits, as nvdisasm prints it (`sass._f16`): widened to 32 bits
/// and printed by `write_f32`. NaNs keep their sign and their quiet bit.
fn write_f16(out: &mut String, h: u16) {
    write_f32(out, f16_to_f32_bits(h));
}

/// The bits of the 32-bit float equal to a 16-bit one, as Python's struct module converts it.
const fn f16_to_f32_bits(h: u16) -> u32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    match (exp, man) {
        (0, 0) => sign,
        (0, _) => {
            // A subnormal half: normalize the mantissa into a 32-bit float's exponent.
            let shift = man.leading_zeros() - 21;
            let man = (man << shift) & 0x3FF;
            sign | ((127 - 15 + 1 - shift) << 23) | (man << 13)
        }
        (0x1F, _) => sign | 0x7F80_0000 | (man << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (man << 13),
    }
}

// ---------------------------------------------------------------------------
// Field access

/// The bit number given for a flag an encoding doesn't have: `Bits::flag` reads it as clear.
const NO: u32 = 255;

/// A 128-bit instruction word with field accessors, and the address it was read at.
#[derive(Clone, Copy)]
struct Bits {
    w: u128,
    address: u32,
}

impl Bits {
    /// The unsigned field of `width` bits from bit `start`.
    #[inline]
    const fn f(&self, start: u32, width: u32) -> u64 {
        ((self.w >> start) & ((1 << width) - 1)) as u64
    }

    /// Bit `bit`.
    #[inline]
    const fn b(&self, bit: u32) -> bool {
        (self.w >> bit) & 1 != 0
    }

    /// The two's complement field of `width` bits from bit `start`.
    #[inline]
    const fn s(&self, start: u32, width: u32) -> i64 {
        let v = self.f(start, width) as i64;
        if v >> (width - 1) != 0 {
            v - (1 << width)
        } else {
            v
        }
    }

    /// The flag at bit `bit`, clear for `NO`.
    #[inline]
    const fn flag(&self, bit: u32) -> bool {
        bit != NO && self.b(bit)
    }

    /// The 12-bit opcode.
    #[inline]
    const fn opcode(&self) -> u16 {
        self.f(0, 12) as u16
    }

    /// The encoding form, bits 9 to 11: where the second and third sources come from.
    #[inline]
    const fn form(&self) -> u64 {
        self.f(9, 3)
    }

    /// The general register at bit `start`, with no flags.
    #[inline]
    const fn reg(&self, start: u32) -> Operand {
        Operand::new(Kind::Reg, self.f(start, 8) as i64)
    }

    /// The general register at bit `start` with its negate, absolute-value and reuse flags at
    /// these bits (`NO` for one it doesn't have).
    #[inline]
    const fn reg_with(&self, start: u32, neg: u32, abs: u32, reuse: u32) -> Operand {
        let mut op = self.reg(start);
        op.neg = self.flag(neg);
        op.abs = self.flag(abs);
        op.reuse = self.flag(reuse);
        op
    }

    /// The uniform register at bit `start` (6 bits), with no flags.
    #[inline]
    const fn ureg(&self, start: u32) -> Operand {
        Operand::new(Kind::Ureg, self.f(start, 6) as i64)
    }

    /// The uniform register at bit `start` with its negate and absolute-value flags.
    #[inline]
    const fn ureg_with(&self, start: u32, neg: u32, abs: u32) -> Operand {
        let mut op = self.ureg(start);
        op.neg = self.flag(neg);
        op.abs = self.flag(abs);
        op
    }

    /// The predicate at bit `start`, negated when bit `not_bit` is set.
    #[inline]
    const fn pred(&self, start: u32, not_bit: u32) -> Operand {
        self.pred_of(Kind::Pred, start, not_bit)
    }

    /// The uniform predicate at bit `start`, negated when bit `not_bit` is set.
    #[inline]
    const fn upred(&self, start: u32, not_bit: u32) -> Operand {
        self.pred_of(Kind::Upred, start, not_bit)
    }

    /// A uniform predicate when `uniform`, else a predicate.
    #[inline]
    const fn pr(&self, uniform: bool, start: u32, not_bit: u32) -> Operand {
        self.pred_of(
            if uniform { Kind::Upred } else { Kind::Pred },
            start,
            not_bit,
        )
    }

    #[inline]
    const fn pred_of(&self, kind: Kind, start: u32, not_bit: u32) -> Operand {
        let mut op = Operand::new(kind, self.f(start, 3) as i64);
        op.not = self.flag(not_bit);
        op
    }

    /// The constant buffer operand: offset at bits 38 to 53, bank at 54 to 58.
    #[inline]
    const fn cbuf(&self, neg: u32, abs: u32) -> Operand {
        let mut op = Operand::new(Kind::Cbuf, self.f(38, 16) as i64);
        op.bank = self.f(54, 5) as u8;
        op.neg = self.flag(neg);
        op.abs = self.flag(abs);
        op
    }

    /// The 32-bit integer immediate at bit 32.
    #[inline]
    const fn imm(&self, signed: bool) -> Operand {
        Operand::new(
            Kind::Imm,
            if signed {
                self.s(32, 32)
            } else {
                self.f(32, 32) as i64
            },
        )
    }

    /// The 32-bit float immediate at bit 32, kept as its bits.
    #[inline]
    const fn fimm(&self) -> Operand {
        Operand::new(Kind::Fimm, self.f(32, 32) as i64)
    }

    /// The float immediate when `is_float`, else the unsigned integer one.
    #[inline]
    const fn fimm_or_imm(&self, is_float: bool) -> Operand {
        if is_float {
            self.fimm()
        } else {
            self.imm(false)
        }
    }

    /// The guard predicate, bits 12 to 15, or `None` for an unconditional PT.
    #[inline]
    const fn guard(&self) -> Option<Operand> {
        let (idx, neg) = (self.f(12, 3), self.b(15));
        if idx == 7 && !neg {
            return None;
        }
        let mut op = Operand::new(Kind::Pred, idx as i64);
        op.not = neg;
        Some(op)
    }
}

/// `text` when `set`, else the empty modifier.
#[inline]
const fn when(set: bool, text: &'static str) -> &'static str {
    if set { text } else { "" }
}

/// `op` with its `hidden` flag set to `hide`.
#[inline]
const fn hidden_if(mut op: Operand, hide: bool) -> Operand {
    op.hidden = hide;
    op
}

/// The error for an encoding form a decoder has no layout for.
#[cold]
fn form_error(form: u64) -> Error {
    Error::unknown_instruction(format!("form {form}"))
}

/// Whether a uniform-datapath instruction, whose guard is a uniform predicate.
const fn is_uniform(name: &str) -> bool {
    matches!(
        name.as_bytes(),
        b"UIADD3"
            | b"UIMAD"
            | b"ULEA"
            | b"ULOP3"
            | b"USHF"
            | b"UISETP"
            | b"UMOV"
            | b"UFLO"
            | b"UPOPC"
            | b"UBREV"
            | b"USEL"
            | b"UPRMT"
    )
}

/// An instruction as a decoder returns it, before `decode` fills in its address, opcode and guard.
#[inline]
fn ins(name: &'static str, mods: &[&'static str], operands: &[Operand]) -> Instruction {
    let mut ins = Instruction::new(name, mods, operands);
    ins.uniform_guard = is_uniform(name);
    ins
}

impl Instruction {
    /// Appends an operand. Panics past `MAX_OPERANDS`.
    #[inline]
    fn push(&mut self, op: Operand) {
        self.operands[self.operand_count as usize] = op;
        self.operand_count += 1;
    }
}

// ---------------------------------------------------------------------------
// Modifier tables

const ROUND: [&str; 4] = ["", "RM", "RP", "RZ"];
const MEM_SIZE: [&str; 8] = ["U8", "S8", "U16", "S16", "", "64", "128", "U.128"];
const FCMP: [&str; 16] = [
    "F", "LT", "EQ", "LE", "GT", "NE", "GE", "NUM", "NAN", "LTU", "EQU", "LEU", "GTU", "NEU",
    "GEU", "T",
];
const ICMP: [&str; 8] = ["F", "LT", "EQ", "LE", "GT", "NE", "GE", "T"];
const BOOL: [&str; 4] = ["AND", "OR", "XOR", "?"];
const FMUL_SCALE: [&str; 8] = ["?", "D8", "D4", "D2", "", "M2", "M4", "M8"];
const MUFU: [&str; 16] = [
    "COS", "SIN", "EX2", "LG2", "RCP", "RSQ", "RCP64H", "RSQ64H", "SQRT", "TANH", "?", "?", "?",
    "?", "?", "?",
];
const FRND: [&str; 4] = ["", "FLOOR", "CEIL", "TRUNC"];
/// An integer type by signedness and size code, with the default S32 printed as nothing.
const INT_TYPE: [[&str; 4]; 2] = [["U8", "U16", "U32", "U64"], ["S8", "S16", "", "S64"]];
/// An integer type by signedness and size code, S32 included.
const INT_NAME: [[&str; 4]; 2] = [["U8", "U16", "U32", "U64"], ["S8", "S16", "S32", "S64"]];
/// The source type of F2I by size code, with the default F32 printed as nothing.
const F2I_SOURCE: [&str; 4] = ["?", "F16", "", "F64"];
/// The destination type of I2FP by size code.
const I2FP_DEST: [&str; 4] = ["???0", "F16", "F32", "F64"];
const IPA_MODE: [&str; 4] = ["PASS", "CONSTANT", "STATE", "?"];
const IPA_LOC: [&str; 4] = ["", "CENTROID", "OFFSET", "?"];
const ATTR_SIZE: [&str; 4] = ["", "64", "96", "128"];
const SHF_TYPE: [&str; 4] = ["S64", "U64", "S32", "U32"];
const PRMT: [&str; 8] = ["", "F4E", "B4E", "RC8", "ECL", "ECR", "RC16", "?"];
const VOTE: [&str; 4] = ["ALL", "ANY", "EQ", "?"];

// ---------------------------------------------------------------------------
// Sources shared by the ALU decoders

/// The first source, bits 24 to 31, with its flags.
#[inline]
const fn src_a(b: &Bits) -> Operand {
    b.reg_with(24, 72, 73, 122)
}

/// The destination register, bits 16 to 23.
#[inline]
const fn dst(b: &Bits) -> Operand {
    b.reg(16)
}

/// The second source of a two-source operation, in forms 1, 4, 5 and 6.
#[inline]
fn src_b2(b: &Bits, is_float: bool, reuse: u32) -> Result<Operand> {
    Ok(match b.form() {
        1 => b.reg_with(32, 63, 62, reuse),
        4 => b.fimm_or_imm(is_float),
        5 => b.cbuf(63, 62),
        6 => b.ureg_with(32, 63, 62),
        f => return Err(form_error(f)),
    })
}

/// The second and third sources of a three-source operation, by form.
#[inline]
fn src_bc(b: &Bits, is_float: bool) -> Result<(Operand, Operand)> {
    Ok(match b.form() {
        1 => (b.reg_with(32, 63, 62, 123), b.reg_with(64, 75, 74, 124)),
        2 => (b.reg_with(64, 75, 74, 123), b.fimm_or_imm(is_float)),
        3 => (b.reg_with(64, 75, 74, 123), b.cbuf(63, 62)),
        4 => (b.fimm_or_imm(is_float), b.reg_with(64, 75, 74, 124)),
        5 => (b.cbuf(63, 62), b.reg_with(64, 75, 74, 124)),
        6 => (b.ureg_with(32, 63, 62), b.reg_with(64, 75, 74, 124)),
        7 => (b.reg_with(64, 75, 74, 123), b.ureg_with(32, 63, 62)),
        f => return Err(form_error(f)),
    })
}

/// The source of a one-source operation, in forms 1, 4, 5 and 6.
#[inline]
fn src_unary(b: &Bits, is_float: bool) -> Result<Operand> {
    Ok(match b.form() {
        1 => b.reg_with(32, 63, 62, 123),
        4 => b.fimm_or_imm(is_float),
        5 => b.cbuf(63, 62),
        6 => b.ureg_with(32, 63, 62),
        f => return Err(form_error(f)),
    })
}

/// The second source of a two-source integer operation, in forms 1, 4, 5 and 6.
#[inline]
fn src_b2i(b: &Bits, signed: bool, uniform: bool) -> Result<Operand> {
    Ok(match b.form() {
        1 if uniform => b.ureg(32),
        1 => b.reg_with(32, 63, NO, 123),
        4 => b.imm(signed),
        5 => b.cbuf(63, NO),
        6 => b.ureg_with(32, 63, NO),
        f => return Err(form_error(f)),
    })
}

/// The second and third sources of a three-source integer operation, by form.
#[inline]
fn src_bci(b: &Bits, signed: bool, uniform: bool) -> Result<(Operand, Operand)> {
    let reg = |start, neg, reuse| {
        if uniform {
            b.ureg_with(start, neg, NO)
        } else {
            b.reg_with(start, neg, NO, reuse)
        }
    };
    Ok(match b.form() {
        1 => (reg(32, 63, 123), reg(64, 75, 124)),
        2 => (reg(64, 75, 123), b.imm(signed)),
        3 => (reg(64, 75, 123), b.cbuf(63, NO)),
        4 => (b.imm(signed), reg(64, 75, 124)),
        5 => (b.cbuf(63, NO), reg(64, 75, 124)),
        6 => (b.ureg_with(32, 63, NO), reg(64, 75, 124)),
        7 => (reg(64, 75, 123), b.ureg_with(32, 63, NO)),
        f => return Err(form_error(f)),
    })
}

/// The predicate at `start` (no negation), hidden when it is PT.
#[inline]
const fn pred_hidden_pt(b: &Bits, uniform: bool, start: u32) -> Operand {
    let p = b.pr(uniform, start, NO);
    hidden_if(p, is_pt(&p))
}

// ---------------------------------------------------------------------------
// Float arithmetic

fn ffma(b: &Bits) -> Result<Instruction> {
    let (src_b, src_c) = src_bc(b, true)?;
    let mods = [
        when(b.b(80), "FTZ"),
        ROUND[b.f(78, 2) as usize],
        when(b.b(77), "SAT"),
    ];
    Ok(ins("FFMA", &mods, &[dst(b), src_a(b), src_b, src_c]))
}

fn fmul(b: &Bits) -> Result<Instruction> {
    let mods = [
        when(b.b(80), "FTZ"),
        FMUL_SCALE[b.f(84, 3) as usize],
        ROUND[b.f(78, 2) as usize],
        when(b.b(77), "SAT"),
    ];
    Ok(ins(
        "FMUL",
        &mods,
        &[dst(b), src_a(b), src_b2(b, true, 123)?],
    ))
}

fn fadd(b: &Bits) -> Result<Instruction> {
    let src = match b.form() {
        1 => b.reg_with(32, 63, 62, 124),
        2 => b.fimm(),
        3 => b.cbuf(63, 62),
        _ => b.ureg_with(32, 63, 62),
    };
    let mods = [
        when(b.b(80), "FTZ"),
        ROUND[b.f(78, 2) as usize],
        when(b.b(77), "SAT"),
    ];
    Ok(ins("FADD", &mods, &[dst(b), src_a(b), src]))
}

fn fmnmx(b: &Bits) -> Result<Instruction> {
    let ops = [dst(b), src_a(b), src_b2(b, true, 123)?, b.pred(87, 90)];
    Ok(ins("FMNMX", &[when(b.b(80), "FTZ")], &ops))
}

fn fsel(b: &Bits) -> Result<Instruction> {
    Ok(ins(
        "FSEL",
        &[],
        &[dst(b), src_a(b), src_b2(b, true, 123)?, b.pred(87, 90)],
    ))
}

fn fsetp(b: &Bits) -> Result<Instruction> {
    let mods = [
        FCMP[b.f(76, 4) as usize],
        when(b.b(80), "FTZ"),
        BOOL[b.f(74, 2) as usize],
    ];
    let ops = [
        b.pred(81, NO),
        b.pred(84, NO),
        src_a(b),
        src_b2(b, true, 123)?,
        b.pred(87, 90),
    ];
    Ok(ins("FSETP", &mods, &ops))
}

fn fset(b: &Bits) -> Result<Instruction> {
    let mods = [
        "BF",
        FCMP[b.f(76, 4) as usize],
        when(b.b(80), "FTZ"),
        BOOL[b.f(74, 2) as usize],
    ];
    Ok(ins(
        "FSET",
        &mods,
        &[dst(b), src_a(b), src_b2(b, true, 123)?, b.pred(87, 90)],
    ))
}

fn mufu(b: &Bits) -> Result<Instruction> {
    let mut src = src_unary(b, true)?;
    if b.b(73) && b.b(60) {
        src.suffix = ".H1";
    }
    Ok(ins(
        "MUFU",
        &[MUFU[b.f(74, 4) as usize], when(b.b(73), "F16")],
        &[dst(b), src],
    ))
}

fn frnd(b: &Bits) -> Result<Instruction> {
    let mods = [FRND[b.f(78, 2) as usize], when(b.b(80), "FTZ")];
    Ok(ins("FRND", &mods, &[dst(b), src_unary(b, true)?]))
}

fn f2i(b: &Bits) -> Result<Instruction> {
    let mods = [
        F2I_SOURCE[b.f(84, 2) as usize],
        when(b.b(80), "FTZ"),
        INT_TYPE[b.b(72) as usize][b.f(75, 2) as usize],
        FRND[b.f(78, 2) as usize],
        when(b.b(77), "NTZ"),
    ];
    Ok(ins("F2I", &mods, &[dst(b), src_unary(b, true)?]))
}

fn i2fp(b: &Bits) -> Result<Instruction> {
    let mods = [
        I2FP_DEST[b.f(75, 2) as usize],
        INT_NAME[b.b(74) as usize][b.f(84, 2) as usize],
        ROUND[b.f(78, 2) as usize],
    ];
    Ok(ins("I2FP", &mods, &[dst(b), src_unary(b, false)?]))
}

// ---------------------------------------------------------------------------
// Moves, constants and attributes

fn mov(b: &Bits) -> Result<Instruction> {
    Ok(ins("MOV", &[], &[dst(b), src_unary(b, false)?]))
}

fn ldc(b: &Bits) -> Result<Instruction> {
    let mut c = Operand::new(Kind::Cbuf, b.f(38, 16) as i64);
    c.bank = b.f(54, 5) as u8;
    c.index = Some(Reg::gpr(b.f(24, 8) as u8));
    Ok(ins("LDC", &[MEM_SIZE[b.f(73, 3) as usize]], &[dst(b), c]))
}

fn uldc(b: &Bits) -> Result<Instruction> {
    let mut c = Operand::new(Kind::Cbuf, b.f(38, 16) as i64);
    c.bank = b.f(54, 5) as u8;
    if b.opcode() == 0xABB {
        c.index = Some(Reg::ureg(b.f(24, 6) as u8));
    }
    Ok(ins(
        "ULDC",
        &[MEM_SIZE[b.f(73, 3) as usize]],
        &[b.ureg(16), c],
    ))
}

fn ipa(b: &Bits) -> Result<Instruction> {
    let mods = [IPA_MODE[b.f(78, 2) as usize], IPA_LOC[b.f(76, 2) as usize]];
    let mut out = ins(
        "IPA",
        &mods,
        &[dst(b), Operand::new(Kind::Attr, b.f(62, 11) as i64)],
    );
    if b.f(32, 8) != 0xFF {
        out.push(b.reg(32));
    }
    if b.f(81, 3) != 7 {
        out.push(b.pred(81, NO));
    }
    Ok(out)
}

/// The attribute operand of ALD and AST: address at bit 40, register index at 24 unless RZ.
#[inline]
const fn attr(b: &Bits) -> Operand {
    let mut op = Operand::new(Kind::Attr, b.f(40, 11) as i64);
    let index = b.f(24, 8);
    if index != 255 {
        op.index = Some(Reg::gpr(index as u8));
    }
    op
}

fn ald(b: &Bits) -> Result<Instruction> {
    let ops = [dst(b), attr(b), hidden_if(b.reg(32), b.f(32, 8) == 255)];
    Ok(ins("ALD", &[ATTR_SIZE[b.f(74, 2) as usize]], &ops))
}

fn ast(b: &Bits) -> Result<Instruction> {
    let ops = [attr(b), b.reg(32), hidden_if(b.reg(64), b.f(64, 8) == 255)];
    Ok(ins("AST", &[ATTR_SIZE[b.f(74, 2) as usize]], &ops))
}

// ---------------------------------------------------------------------------
// Control flow

/// The branch target: the next instruction's address plus the signed offset at bit 32.
#[inline]
const fn target(b: &Bits) -> Operand {
    Operand::new(Kind::Label, b.address as i64 + 16 + b.s(32, 50))
}

/// The source predicate at bit 87, hidden when it is PT.
#[inline]
const fn branch_pred(b: &Bits) -> Operand {
    let p = b.pred(87, 90);
    hidden_if(p, is_pt(&p))
}

/// The convergence barrier register, bits 16 to 19.
#[inline]
const fn breg(b: &Bits) -> Operand {
    Operand::new(Kind::Breg, b.f(16, 4) as i64)
}

fn bra(b: &Bits) -> Result<Instruction> {
    Ok(ins("BRA", &[], &[branch_pred(b), target(b)]))
}

fn bssy(b: &Bits) -> Result<Instruction> {
    Ok(ins("BSSY", &[], &[branch_pred(b), breg(b), target(b)]))
}

fn bsync(b: &Bits) -> Result<Instruction> {
    Ok(ins("BSYNC", &[], &[branch_pred(b), breg(b)]))
}

fn exit(b: &Bits) -> Result<Instruction> {
    Ok(ins("EXIT", &[], &[branch_pred(b)]))
}

fn nop(_: &Bits) -> Result<Instruction> {
    Ok(ins("NOP", &[], &[]))
}

fn kill(_: &Bits) -> Result<Instruction> {
    Ok(ins("KILL", &[], &[]))
}

// ---------------------------------------------------------------------------
// Integer arithmetic and logic

fn iadd3(b: &Bits) -> Result<Instruction> {
    let uniform = matches!(b.opcode(), 0x290 | 0x890);
    let (src_b, src_c) = src_bci(b, true, uniform)?;
    let a = if uniform {
        b.ureg_with(24, 72, NO)
    } else {
        b.reg_with(24, 72, NO, 122)
    };
    let d = if uniform { b.ureg(16) } else { dst(b) };
    let x = b.b(74);
    let ops = [
        d,
        pred_hidden_pt(b, uniform, 81),
        pred_hidden_pt(b, uniform, 84),
        a,
        src_b,
        src_c,
    ];
    let mut out = ins(
        if uniform { "UIADD3" } else { "IADD3" },
        &[when(x, "X")],
        &ops,
    );
    if x {
        out.push(b.pr(uniform, 87, 90));
        out.push(b.pr(uniform, 77, 80));
    }
    Ok(out)
}

/// The modifiers of IMAD, which nvdisasm prints as MOV, IADD or SHL for some operands.
fn imad_mods(b: &Bits, a: &Operand, src_b: &Operand, src_c: &Operand) -> &'static [&'static str] {
    let unsigned = !b.b(73);
    let form = b.form();
    if b.b(74) {
        return &["X"];
    }
    if is_zero_reg(a) && is_zero_reg(src_b) && matches!(form, 1..=3) {
        return if unsigned {
            &["MOV", "U32"]
        } else {
            &["MOV", ""]
        };
    }
    if matches!(src_b.kind, Kind::Imm) && src_b.value == 1 && form == 4 {
        return if unsigned {
            &["IADD", "U32"]
        } else {
            &["IADD", ""]
        };
    }
    let v = if matches!(src_b.kind, Kind::Imm) {
        src_b.value
    } else {
        0
    };
    if unsigned
        && matches!(src_c.kind, Kind::Reg)
        && src_c.value == 255
        && 0 < v
        && v < 0x8000_0000
        && v & (v - 1) == 0
        && v != 0x10000
    {
        return &["SHL", "U32"];
    }
    if unsigned { &["U32"] } else { &[""] }
}

fn imad(b: &Bits) -> Result<Instruction> {
    let (src_b, src_c) = src_bci(b, true, false)?;
    let a = b.reg_with(24, 72, NO, 122);
    let mut out = ins(
        "IMAD",
        imad_mods(b, &a, &src_b, &src_c),
        &[dst(b), a, src_b, src_c],
    );
    if b.b(74) {
        out.push(b.pred(87, 90));
    }
    Ok(out)
}

fn imad_hi(b: &Bits) -> Result<Instruction> {
    let (src_b, src_c) = src_bci(b, true, false)?;
    let ops = [dst(b), b.reg_with(24, 72, NO, 122), src_b, src_c];
    Ok(ins("IMAD", &["HI", when(!b.b(73), "U32")], &ops))
}

fn uimad(b: &Bits) -> Result<Instruction> {
    let (src_b, src_c) = src_bci(b, true, true)?;
    Ok(ins(
        "UIMAD",
        &[when(!b.b(73), "U32")],
        &[b.ureg(16), b.ureg(24), src_b, src_c],
    ))
}

fn lea(b: &Bits) -> Result<Instruction> {
    let uniform = matches!(b.opcode(), 0x291 | 0x891);
    let hi = b.b(80);
    let x = b.b(74);
    let src_b = src_b2i(b, false, uniform)?;
    let a = if uniform {
        b.ureg(24)
    } else {
        b.reg_with(24, 72, NO, 122)
    };
    let d = if uniform { b.ureg(16) } else { dst(b) };
    let mods = [when(hi, "HI"), when(x, "X")];
    let mut out = ins(
        if uniform { "ULEA" } else { "LEA" },
        &mods,
        &[d, pred_hidden_pt(b, uniform, 81), a, src_b],
    );
    if hi {
        out.push(if uniform { b.ureg(64) } else { b.reg(64) });
    }
    out.push(Operand::new(Kind::Imm, b.f(75, 5) as i64));
    if x {
        out.push(b.pr(uniform, 87, 90));
    }
    Ok(out)
}

/// The lookup table of LOP3, bits 72 to 79.
#[inline]
const fn lut(b: &Bits) -> Operand {
    Operand::new(Kind::Imm, b.f(72, 8) as i64)
}

fn lop3(b: &Bits) -> Result<Instruction> {
    let uniform = matches!(b.opcode(), 0x292 | 0x892);
    let (mut src_b, mut src_c) = src_bci(b, false, uniform)?;
    src_b.neg = false;
    src_c.neg = false;
    let d = if uniform { b.ureg(16) } else { dst(b) };
    let a = if uniform {
        b.ureg(24)
    } else {
        b.reg_with(24, NO, NO, 122)
    };
    let ops = [
        pred_hidden_pt(b, uniform, 81),
        d,
        a,
        src_b,
        src_c,
        lut(b),
        b.pr(uniform, 87, 90),
    ];
    Ok(ins(if uniform { "ULOP3" } else { "LOP3" }, &["LUT"], &ops))
}

fn plop3(b: &Bits) -> Result<Instruction> {
    let lut = (b.f(72, 5) << 3) | b.f(64, 3);
    let pc = if b.b(67) {
        b.upred(68, 71)
    } else {
        b.pred(68, 71)
    };
    let ops = [
        b.pred(81, NO),
        b.pred(84, NO),
        b.pred(87, 90),
        b.pred(77, 80),
        pc,
        Operand::new(Kind::Imm, lut as i64),
        Operand::new(Kind::Imm, b.f(16, 8) as i64),
    ];
    Ok(ins("PLOP3", &["LUT"], &ops))
}

fn shf(b: &Bits) -> Result<Instruction> {
    let uniform = matches!(b.opcode(), 0x299 | 0x899);
    let (mut src_b, mut src_c) = src_bci(b, false, uniform)?;
    src_b.neg = false;
    src_c.neg = false;
    let mods = [
        if b.b(76) { "R" } else { "L" },
        when(b.b(75), "W"),
        SHF_TYPE[(b.f(73, 2) | 2) as usize],
        when(b.b(80), "HI"),
    ];
    let d = if uniform { b.ureg(16) } else { dst(b) };
    let a = if uniform {
        b.ureg(24)
    } else {
        b.reg_with(24, NO, NO, 122)
    };
    Ok(ins(
        if uniform { "USHF" } else { "SHF" },
        &mods,
        &[d, a, src_b, src_c],
    ))
}

fn sgxt(b: &Bits) -> Result<Instruction> {
    let mods = [when(b.b(75), "W"), when(!b.b(73), "U32")];
    Ok(ins(
        "SGXT",
        &mods,
        &[
            dst(b),
            b.reg_with(24, NO, NO, 122),
            src_b2i(b, false, false)?,
        ],
    ))
}

fn bmsk(b: &Bits) -> Result<Instruction> {
    let ops = [
        dst(b),
        b.reg_with(24, NO, NO, 122),
        src_b2i(b, false, false)?,
    ];
    Ok(ins("BMSK", &[when(b.b(75), "W")], &ops))
}

fn sel(b: &Bits) -> Result<Instruction> {
    let ops = [
        dst(b),
        b.reg_with(24, NO, NO, 122),
        src_b2i(b, false, false)?,
        b.pred(87, 90),
    ];
    Ok(ins("SEL", &[], &ops))
}

fn imnmx(b: &Bits) -> Result<Instruction> {
    let ops = [
        dst(b),
        b.reg_with(24, NO, NO, 122),
        src_b2i(b, false, false)?,
        b.pred(87, 90),
    ];
    Ok(ins("IMNMX", &[when(!b.b(73), "U32")], &ops))
}

fn prmt(b: &Bits) -> Result<Instruction> {
    let (mut src_b, mut src_c) = src_bci(b, false, false)?;
    src_b.neg = false;
    src_c.neg = false;
    let ops = [dst(b), b.reg_with(24, NO, NO, 122), src_b, src_c];
    Ok(ins("PRMT", &[PRMT[b.f(72, 3) as usize]], &ops))
}

fn isetp(b: &Bits) -> Result<Instruction> {
    let uniform = matches!(b.opcode(), 0x28C | 0x88C);
    let ex = b.b(72);
    let mods = [
        ICMP[b.f(76, 3) as usize],
        when(!b.b(73), "U32"),
        BOOL[b.f(74, 2) as usize],
        when(ex, "EX"),
    ];
    let a = if uniform {
        b.ureg(24)
    } else {
        b.reg_with(24, NO, NO, 122)
    };
    let ops = [
        b.pr(uniform, 81, NO),
        b.pr(uniform, 84, NO),
        a,
        src_b2i(b, true, uniform)?,
        b.pr(uniform, 87, 90),
    ];
    let mut out = ins(if uniform { "UISETP" } else { "ISETP" }, &mods, &ops);
    if ex {
        out.push(b.pr(uniform, 68, 71));
    }
    Ok(out)
}

fn iabs(b: &Bits) -> Result<Instruction> {
    Ok(ins("IABS", &[], &[dst(b), src_unary(b, false)?]))
}

fn popc(b: &Bits) -> Result<Instruction> {
    Ok(ins("POPC", &[], &[dst(b), src_unary(b, false)?]))
}

fn flo(b: &Bits) -> Result<Instruction> {
    let uniform = b.opcode() == 0x2BD;
    let mods = [when(!b.b(73), "U32"), when(b.b(74), "SH")];
    let (d, src) = if uniform {
        (b.ureg(16), b.ureg(32))
    } else {
        (dst(b), src_unary(b, false)?)
    };
    Ok(ins(if uniform { "UFLO" } else { "FLO" }, &mods, &[d, src]))
}

fn brev(b: &Bits) -> Result<Instruction> {
    Ok(ins("BREV", &[], &[dst(b), src_unary(b, false)?]))
}

fn umov(b: &Bits) -> Result<Instruction> {
    let src = if b.form() == 4 {
        b.imm(false)
    } else {
        b.ureg(32)
    };
    Ok(ins("UMOV", &[], &[b.ureg(16), src]))
}

fn vote(b: &Bits) -> Result<Instruction> {
    Ok(ins(
        "VOTE",
        &[VOTE[b.f(72, 2) as usize]],
        &[dst(b), b.pred(81, NO), b.pred(87, 90)],
    ))
}

fn voteu(b: &Bits) -> Result<Instruction> {
    let ops = [
        hidden_if(b.ureg(16), b.f(16, 6) == 63),
        b.upred(81, NO),
        b.pred(87, 90),
    ];
    Ok(ins("VOTEU", &[VOTE[b.f(72, 2) as usize]], &ops))
}

// ---------------------------------------------------------------------------
// Special registers and predicates

/// Special register names by number; the ones without a name print as SR and the decimal number.
#[rustfmt::skip]
static SR: [&str; 256] = [
    "SR_LANEID", "SR1", "SR2", "SR3", "SR4", "SR5", "SR6", "SR7",
    "SR8", "SR9", "SR10", "SR11", "SR12", "SR13", "SR14", "SR15",
    "SR16", "SR17", "SR18", "SR19", "SR20", "SR21", "SR22", "SR23",
    "SR24", "SR25", "SR26", "SR27", "SR28", "SR29", "SR30", "SR31",
    "SR32", "SR_TID.X", "SR_TID.Y", "SR_TID.Z", "SR36", "SR_CTAID.X", "SR_CTAID.Y", "SR_CTAID.Z",
    "SR40", "SR41", "SR42", "SR43", "SR44", "SR45", "SR46", "SR47",
    "SR48", "SR49", "SR50", "SR51", "SR52", "SR53", "SR54", "SR55",
    "SR_EQMASK", "SR_LTMASK", "SR_LEMASK", "SR_GTMASK", "SR_GEMASK", "SR61", "SR62", "SR63",
    "SR64", "SR65", "SR66", "SR67", "SR68", "SR69", "SR70", "SR71",
    "SR72", "SR73", "SR74", "SR75", "SR76", "SR77", "SR78", "SR79",
    "SR_CLOCKLO", "SR_CLOCKHI", "SR82", "SR83", "SR84", "SR85", "SR86", "SR87",
    "SR88", "SR89", "SR90", "SR91", "SR92", "SR93", "SR94", "SR95",
    "SR96", "SR97", "SR98", "SR99", "SR100", "SR101", "SR102", "SR103",
    "SR104", "SR105", "SR106", "SR107", "SR108", "SR109", "SR110", "SR111",
    "SR112", "SR113", "SR114", "SR115", "SR116", "SR117", "SR118", "SR119",
    "SR120", "SR121", "SR122", "SR123", "SR124", "SR125", "SR126", "SR127",
    "SR128", "SR129", "SR130", "SR131", "SR132", "SR133", "SR134", "SR135",
    "SR136", "SR137", "SR138", "SR139", "SR140", "SR141", "SR142", "SR143",
    "SR144", "SR145", "SR146", "SR147", "SR148", "SR149", "SR150", "SR151",
    "SR152", "SR153", "SR154", "SR155", "SR156", "SR157", "SR158", "SR159",
    "SR160", "SR161", "SR162", "SR163", "SR164", "SR165", "SR166", "SR167",
    "SR168", "SR169", "SR170", "SR171", "SR172", "SR173", "SR174", "SR175",
    "SR176", "SR177", "SR178", "SR179", "SR180", "SR181", "SR182", "SR183",
    "SR184", "SR185", "SR186", "SR187", "SR188", "SR189", "SR190", "SR191",
    "SR192", "SR193", "SR194", "SR195", "SR196", "SR197", "SR198", "SR199",
    "SR200", "SR201", "SR202", "SR203", "SR204", "SR205", "SR206", "SR207",
    "SR208", "SR209", "SR210", "SR211", "SR212", "SR213", "SR214", "SR215",
    "SR216", "SR217", "SR218", "SR219", "SR220", "SR221", "SR222", "SR223",
    "SR224", "SR225", "SR226", "SR227", "SR228", "SR229", "SR230", "SR231",
    "SR232", "SR233", "SR234", "SR235", "SR236", "SR237", "SR238", "SR239",
    "SR240", "SR241", "SR242", "SR243", "SR244", "SR245", "SR246", "SR247",
    "SR248", "SR249", "SR250", "SR251", "SR252", "SR253", "SR254", "SRZ",
];

/// The special register at bits 72 to 79.
#[inline]
const fn sreg(b: &Bits) -> Operand {
    Operand::named(Kind::Sreg, SR[b.f(72, 8) as usize])
}

fn s2r(b: &Bits) -> Result<Instruction> {
    Ok(ins("S2R", &[], &[dst(b), sreg(b)]))
}

fn cs2r(b: &Bits) -> Result<Instruction> {
    Ok(ins("CS2R", &[when(!b.b(80), "32")], &[dst(b), sreg(b)]))
}

fn p2r(b: &Bits) -> Result<Instruction> {
    Ok(ins(
        "P2R",
        &[],
        &[
            dst(b),
            Operand::named(Kind::Text, "PR"),
            b.reg(24),
            b.imm(false),
        ],
    ))
}

fn r2p(b: &Bits) -> Result<Instruction> {
    Ok(ins(
        "R2P",
        &[],
        &[Operand::named(Kind::Text, "PR"), b.reg(24), b.imm(false)],
    ))
}

// ---------------------------------------------------------------------------
// More control flow

/// Scoreboard names for DEPBAR.
const SB: [&str; 8] = ["SB0", "SB1", "SB2", "SB3", "SB4", "SB5", "SB6", "SB7"];

fn depbar(b: &Bits) -> Result<Instruction> {
    let ops = [
        Operand::named(Kind::Text, SB[b.f(44, 3) as usize]),
        Operand::new(Kind::Imm, b.f(38, 6) as i64),
    ];
    Ok(ins("DEPBAR", &[when(b.b(47), "LE")], &ops))
}

fn bar(b: &Bits) -> Result<Instruction> {
    Ok(ins(
        "BAR",
        &["SYNC"],
        &[Operand::new(Kind::Imm, b.f(54, 4) as i64)],
    ))
}

fn brx(b: &Bits) -> Result<Instruction> {
    let mut target = Operand::new(Kind::Brx, b.s(32, 50));
    target.index = b.reg(24).as_reg();
    Ok(ins("BRX", &[], &[branch_pred(b), target]))
}

fn ret(b: &Bits) -> Result<Instruction> {
    let mut op = Operand::new(Kind::Ret, target(b).value);
    op.index = b.reg(24).as_reg();
    Ok(ins(
        "RET",
        &["REL", when(b.b(86), "NODEC")],
        &[branch_pred(b), op],
    ))
}

fn call(b: &Bits) -> Result<Instruction> {
    Ok(ins(
        "CALL",
        &["REL", when(b.b(86), "NOINC")],
        &[branch_pred(b), target(b)],
    ))
}

fn break_(b: &Bits) -> Result<Instruction> {
    Ok(ins("BREAK", &[], &[branch_pred(b), breg(b)]))
}

fn warpsync(b: &Bits) -> Result<Instruction> {
    Ok(ins("WARPSYNC", &[], &[branch_pred(b), b.imm(false)]))
}

// ---------------------------------------------------------------------------
// Half-precision (packed f16) arithmetic

/// The half swizzle of a packed f16 source.
const HSWZ: [&str; 4] = ["", ".F32", ".H0_H0", ".H1_H1"];

/// A register source of a packed f16 operation, with its swizzle at bit `swz`.
#[inline]
const fn hreg(b: &Bits, start: u32, swz: u32, neg: u32, abs: u32, reuse: u32) -> Operand {
    let mut op = b.reg_with(start, neg, abs, reuse);
    op.suffix = HSWZ[b.f(swz, 2) as usize];
    op
}

/// The two f16 immediates of a packed f16 operation: the high half at bit 48, then the low half.
#[inline]
const fn himm(b: &Bits) -> [Operand; 2] {
    [
        Operand::new(Kind::Himm, b.f(48, 16) as i64),
        Operand::new(Kind::Himm, b.f(32, 16) as i64),
    ]
}

/// The constant buffer source of a packed f16 operation, with its swizzle at bit 60.
#[inline]
const fn hcbuf(b: &Bits) -> Operand {
    let mut op = b.cbuf(63, 62);
    op.suffix = HSWZ[b.f(60, 2) as usize];
    op
}

/// The modifiers HADD2, HMUL2 and HFMA2 share.
#[inline]
const fn half_mods(b: &Bits) -> [&'static str; 3] {
    [
        when(b.b(78), "F32"),
        when(b.b(80), "FTZ"),
        when(b.b(77), "SAT"),
    ]
}

fn hadd2(b: &Bits) -> Result<Instruction> {
    let f = b.form();
    let a = hreg(b, 24, 74, 72, 73, 122);
    let mut out = ins("HADD2", &half_mods(b), &[dst(b), a]);
    match f {
        1 => out.push(hreg(b, 32, 60, 63, 62, 124)),
        2 => {
            let [hi, lo] = himm(b);
            out.push(hi);
            out.push(lo);
        }
        3 => {
            out.push(hcbuf(b));
            out.cbuf_space = true;
        }
        _ => return Err(form_error(f)),
    }
    Ok(out)
}

fn hmul2(b: &Bits) -> Result<Instruction> {
    let a = hreg(b, 24, 74, 72, 73, 122);
    let mut out = ins("HMUL2", &half_mods(b), &[dst(b), a]);
    match b.form() {
        1 => out.push(hreg(b, 32, 60, 63, 62, 123)),
        4 => {
            let [hi, lo] = himm(b);
            out.push(hi);
            out.push(lo);
        }
        // Every other form reads a constant buffer, without setting cbuf_space as HADD2 does.
        _ => out.push(hcbuf(b)),
    }
    Ok(out)
}

fn hfma2(b: &Bits) -> Result<Instruction> {
    let f = b.form();
    let a = hreg(b, 24, 74, 72, 73, 122);
    if f != 1 {
        return Err(form_error(f));
    }
    let mut src_b = hreg(b, 32, 60, 63, 62, 123);
    let src_c = hreg(b, 64, 81, NO, NO, 124);
    if b.b(86) && src_b.suffix.is_empty() {
        src_b.suffix = ".H0_NH1"; // seen on two instructions only
    }
    Ok(ins("HFMA2", &half_mods(b), &[dst(b), a, src_b, src_c]))
}

fn hsetp2(b: &Bits) -> Result<Instruction> {
    let f = b.form();
    if f != 1 && f != 2 {
        return Err(form_error(f));
    }
    if b.f(64, 5) != 0 || b.b(71) {
        // Bits no sample sets; the H_AND form's bit is likely among them, so refuse rather than guess.
        return Err(Error::unknown_instruction("unknown HSETP2 bits"));
    }
    let a = hreg(b, 24, 74, 72, 73, 122);
    let mods = [
        FCMP[b.f(76, 4) as usize],
        when(b.b(80), "FTZ"),
        BOOL[b.f(69, 2) as usize],
    ];
    let mut out = ins("HSETP2", &mods, &[b.pred(81, NO), b.pred(84, NO), a]);
    if f == 1 {
        out.push(hreg(b, 32, 60, 63, 62, 123));
    } else {
        let [hi, lo] = himm(b);
        out.push(hi);
        out.push(lo);
    }
    out.push(b.pred(87, 90));
    Ok(out)
}

fn f2fp(b: &Bits) -> Result<Instruction> {
    let ops = [dst(b), b.reg_with(24, NO, NO, 122), src_b2(b, true, 123)?];
    Ok(ins("F2FP", &["PACK_AB"], &ops))
}

/// The byte (for an 8-bit source) or half selected by bits 60 and 61 of an I2F source.
const I2F_SEL: [[&str; 4]; 2] = [["", ".B1", ".B2", ".B3"], ["", ".H1", ".H2", ".H3"]];

fn i2f(b: &Bits) -> Result<Instruction> {
    let size = b.f(84, 2) as usize;
    let mut src = if b.form() == 1 {
        b.reg_with(32, 63, 62, NO)
    } else {
        b.ureg(32)
    };
    let sel = b.f(60, 2) as usize;
    if sel != 0 {
        src.suffix = I2F_SEL[(size != 0) as usize][sel];
    }
    Ok(ins(
        "I2F",
        &[INT_NAME[b.b(74) as usize][size]],
        &[dst(b), src],
    ))
}

// ---------------------------------------------------------------------------
// Warp-level operations

const SHFL: [&str; 4] = ["IDX", "UP", "DOWN", "BFLY"];

fn shfl(b: &Bits) -> Result<Instruction> {
    let f = b.form();
    let lane = if f == 1 || f == 2 {
        b.reg(32)
    } else {
        Operand::new(Kind::Imm, b.f(53, 5) as i64)
    };
    let clamp = if f == 1 || f == 4 {
        b.reg(64)
    } else {
        Operand::new(Kind::Imm, b.f(40, 13) as i64)
    };
    let ops = [b.pred(81, NO), dst(b), b.reg(24), lane, clamp];
    Ok(ins("SHFL", &[SHFL[b.f(58, 2) as usize]], &ops))
}

/// The FSWZADD lane patterns: character i is N when bit i of the field is set, else P.
#[rustfmt::skip]
static FSWZADD: [&str; 256] = [
    "PPPPPPPP", "NPPPPPPP", "PNPPPPPP", "NNPPPPPP", "PPNPPPPP", "NPNPPPPP", "PNNPPPPP", "NNNPPPPP",
    "PPPNPPPP", "NPPNPPPP", "PNPNPPPP", "NNPNPPPP", "PPNNPPPP", "NPNNPPPP", "PNNNPPPP", "NNNNPPPP",
    "PPPPNPPP", "NPPPNPPP", "PNPPNPPP", "NNPPNPPP", "PPNPNPPP", "NPNPNPPP", "PNNPNPPP", "NNNPNPPP",
    "PPPNNPPP", "NPPNNPPP", "PNPNNPPP", "NNPNNPPP", "PPNNNPPP", "NPNNNPPP", "PNNNNPPP", "NNNNNPPP",
    "PPPPPNPP", "NPPPPNPP", "PNPPPNPP", "NNPPPNPP", "PPNPPNPP", "NPNPPNPP", "PNNPPNPP", "NNNPPNPP",
    "PPPNPNPP", "NPPNPNPP", "PNPNPNPP", "NNPNPNPP", "PPNNPNPP", "NPNNPNPP", "PNNNPNPP", "NNNNPNPP",
    "PPPPNNPP", "NPPPNNPP", "PNPPNNPP", "NNPPNNPP", "PPNPNNPP", "NPNPNNPP", "PNNPNNPP", "NNNPNNPP",
    "PPPNNNPP", "NPPNNNPP", "PNPNNNPP", "NNPNNNPP", "PPNNNNPP", "NPNNNNPP", "PNNNNNPP", "NNNNNNPP",
    "PPPPPPNP", "NPPPPPNP", "PNPPPPNP", "NNPPPPNP", "PPNPPPNP", "NPNPPPNP", "PNNPPPNP", "NNNPPPNP",
    "PPPNPPNP", "NPPNPPNP", "PNPNPPNP", "NNPNPPNP", "PPNNPPNP", "NPNNPPNP", "PNNNPPNP", "NNNNPPNP",
    "PPPPNPNP", "NPPPNPNP", "PNPPNPNP", "NNPPNPNP", "PPNPNPNP", "NPNPNPNP", "PNNPNPNP", "NNNPNPNP",
    "PPPNNPNP", "NPPNNPNP", "PNPNNPNP", "NNPNNPNP", "PPNNNPNP", "NPNNNPNP", "PNNNNPNP", "NNNNNPNP",
    "PPPPPNNP", "NPPPPNNP", "PNPPPNNP", "NNPPPNNP", "PPNPPNNP", "NPNPPNNP", "PNNPPNNP", "NNNPPNNP",
    "PPPNPNNP", "NPPNPNNP", "PNPNPNNP", "NNPNPNNP", "PPNNPNNP", "NPNNPNNP", "PNNNPNNP", "NNNNPNNP",
    "PPPPNNNP", "NPPPNNNP", "PNPPNNNP", "NNPPNNNP", "PPNPNNNP", "NPNPNNNP", "PNNPNNNP", "NNNPNNNP",
    "PPPNNNNP", "NPPNNNNP", "PNPNNNNP", "NNPNNNNP", "PPNNNNNP", "NPNNNNNP", "PNNNNNNP", "NNNNNNNP",
    "PPPPPPPN", "NPPPPPPN", "PNPPPPPN", "NNPPPPPN", "PPNPPPPN", "NPNPPPPN", "PNNPPPPN", "NNNPPPPN",
    "PPPNPPPN", "NPPNPPPN", "PNPNPPPN", "NNPNPPPN", "PPNNPPPN", "NPNNPPPN", "PNNNPPPN", "NNNNPPPN",
    "PPPPNPPN", "NPPPNPPN", "PNPPNPPN", "NNPPNPPN", "PPNPNPPN", "NPNPNPPN", "PNNPNPPN", "NNNPNPPN",
    "PPPNNPPN", "NPPNNPPN", "PNPNNPPN", "NNPNNPPN", "PPNNNPPN", "NPNNNPPN", "PNNNNPPN", "NNNNNPPN",
    "PPPPPNPN", "NPPPPNPN", "PNPPPNPN", "NNPPPNPN", "PPNPPNPN", "NPNPPNPN", "PNNPPNPN", "NNNPPNPN",
    "PPPNPNPN", "NPPNPNPN", "PNPNPNPN", "NNPNPNPN", "PPNNPNPN", "NPNNPNPN", "PNNNPNPN", "NNNNPNPN",
    "PPPPNNPN", "NPPPNNPN", "PNPPNNPN", "NNPPNNPN", "PPNPNNPN", "NPNPNNPN", "PNNPNNPN", "NNNPNNPN",
    "PPPNNNPN", "NPPNNNPN", "PNPNNNPN", "NNPNNNPN", "PPNNNNPN", "NPNNNNPN", "PNNNNNPN", "NNNNNNPN",
    "PPPPPPNN", "NPPPPPNN", "PNPPPPNN", "NNPPPPNN", "PPNPPPNN", "NPNPPPNN", "PNNPPPNN", "NNNPPPNN",
    "PPPNPPNN", "NPPNPPNN", "PNPNPPNN", "NNPNPPNN", "PPNNPPNN", "NPNNPPNN", "PNNNPPNN", "NNNNPPNN",
    "PPPPNPNN", "NPPPNPNN", "PNPPNPNN", "NNPPNPNN", "PPNPNPNN", "NPNPNPNN", "PNNPNPNN", "NNNPNPNN",
    "PPPNNPNN", "NPPNNPNN", "PNPNNPNN", "NNPNNPNN", "PPNNNPNN", "NPNNNPNN", "PNNNNPNN", "NNNNNPNN",
    "PPPPPNNN", "NPPPPNNN", "PNPPPNNN", "NNPPPNNN", "PPNPPNNN", "NPNPPNNN", "PNNPPNNN", "NNNPPNNN",
    "PPPNPNNN", "NPPNPNNN", "PNPNPNNN", "NNPNPNNN", "PPNNPNNN", "NPNNPNNN", "PNNNPNNN", "NNNNPNNN",
    "PPPPNNNN", "NPPPNNNN", "PNPPNNNN", "NNPPNNNN", "PPNPNNNN", "NPNPNNNN", "PNNPNNNN", "NNNPNNNN",
    "PPPNNNNN", "NPPNNNNN", "PNPNNNNN", "NNPNNNNN", "PPNNNNNN", "NPNNNNNN", "PNNNNNNN", "NNNNNNNN",
];

fn fswzadd(b: &Bits) -> Result<Instruction> {
    let mods = [when(b.b(80), "FTZ"), when(b.b(77), "NDV")];
    let ops = [
        dst(b),
        b.reg_with(24, NO, NO, 122),
        b.reg_with(64, NO, NO, 124),
        Operand::named(Kind::Text, FSWZADD[b.f(32, 8) as usize]),
    ];
    Ok(ins("FSWZADD", &mods, &ops))
}

fn pixld(b: &Bits) -> Result<Instruction> {
    Ok(ins("PIXLD", &["COVMASK"], &[dst(b)]))
}

fn match_(b: &Bits) -> Result<Instruction> {
    let mods = [if b.b(79) { "ANY" } else { "ALL" }, when(b.b(73), "U64")];
    Ok(ins("MATCH", &mods, &[b.pred(81, NO), dst(b), b.reg(24)]))
}

const REDUX: [&str; 8] = ["AND", "OR", "XOR", "SUM", "MIN", "MAX", "?", "?"];

fn redux(b: &Bits) -> Result<Instruction> {
    Ok(ins(
        "REDUX",
        &[REDUX[b.f(78, 3) as usize]],
        &[b.ureg(16), b.reg(24)],
    ))
}

// ---------------------------------------------------------------------------
// Texture sampling

const TEX_DIM: [&str; 8] = [
    "1D",
    "2D",
    "3D",
    "CUBE",
    "ARRAY_1D",
    "ARRAY_2D",
    "?6",
    "ARRAY_CUBE",
];
const LOD: [&str; 8] = ["", "LZ", "LB", "LL", "?4", "?5", "LBA", "LLA"];
const TEX_CACHE: [&str; 8] = ["?0", "", "?2", "?3", "?4", "?5", "INVALID6", "INVALID7"];
const TLD4_COMP: [&str; 4] = ["R", "G", "B", "A"];
const TXQ: [&str; 4] = [
    "TEX_HEADER_DIMENSION",
    "TEX_HEADER_TEXTURE_TYPE",
    "TEX_HEADER_SAMPLER_POS",
    "?",
];

/// Where a texture instruction finds its texture.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Handle {
    /// A slot of the bound texture constant buffer (bits 8 to 11 are 0xB).
    Cbuf,
    /// A uniform register (0xF).
    Ureg,
    /// A handle in the coordinate registers (0x3).
    Bindless,
}

/// The texture handle form, from bits 8 to 11 of the opcode. The registered texture opcodes
/// all have 0xB, 0xF or 0x3 there; the Python module raises KeyError for any other value,
/// which no registered opcode reaches.
#[inline]
const fn tex_handle(b: &Bits) -> Handle {
    match b.f(8, 4) {
        0xB => Handle::Cbuf,
        0xF => Handle::Ureg,
        _ => Handle::Bindless,
    }
}

#[inline]
const fn tex_cache(b: &Bits) -> &'static str {
    TEX_CACHE[b.f(84, 3) as usize]
}

/// Append the handle operands: a constant buffer slot or a uniform register; none when bindless.
fn push_handle(out: &mut Instruction, b: &Bits, h: Handle) {
    match h {
        Handle::Cbuf => {
            out.push(Operand::new(Kind::Imm, b.f(54, 5) as i64));
            out.push(Operand::new(Kind::Imm, b.f(40, 14) as i64));
        }
        Handle::Ureg => {
            out.push(b.ureg(40));
            out.push(Operand::new(Kind::Imm, b.f(54, 5) as i64));
        }
        Handle::Bindless => {}
    }
}

/// Append the component mask at bits 72 to 75, hidden when it is 0xF (all four).
fn push_mask(out: &mut Instruction, b: &Bits) {
    let mask = b.f(72, 4);
    out.push(hidden_if(Operand::new(Kind::Imm, mask as i64), mask == 0xF));
}

/// The texture instruction `name` with `mods` and the operands TEX, TLD, TLD4 and TXD share.
fn tex_ins(b: &Bits, name: &'static str, mods: &[&'static str], h: Handle) -> Instruction {
    let mut out = ins(name, mods, &[b.reg(64), dst(b), b.reg(24), b.reg(32)]);
    push_handle(&mut out, b, h);
    out.push(Operand::named(Kind::Text, TEX_DIM[b.f(61, 3) as usize]));
    push_mask(&mut out, b);
    out
}

fn tex(b: &Bits) -> Result<Instruction> {
    let h = tex_handle(b);
    let mods = [
        when(b.b(60), "SCR"),
        when(h == Handle::Bindless, "B"),
        LOD[b.f(87, 3) as usize],
        when(b.b(76), "AOFFI"),
        when(b.b(78), "DC"),
        tex_cache(b),
        when(b.b(90), "NODEP"),
    ];
    Ok(tex_ins(b, "TEX", &mods, h))
}

fn tld(b: &Bits) -> Result<Instruction> {
    let h = tex_handle(b);
    let mods = [
        when(b.b(60), "SCR"),
        when(h == Handle::Bindless, "B"),
        LOD[b.f(87, 3) as usize],
        when(b.b(76), "AOFFI"),
        tex_cache(b),
        when(b.b(90), "NODEP"),
    ];
    Ok(tex_ins(b, "TLD", &mods, h))
}

fn tld4(b: &Bits) -> Result<Instruction> {
    // Unlike TEX and TLD, the Python module gives TLD4 no B modifier when bindless.
    let mods = [
        when(b.b(60), "SCR"),
        TLD4_COMP[b.f(87, 2) as usize],
        when(b.b(76), "AOFFI"),
        when(b.b(78), "DC"),
        tex_cache(b),
        when(b.b(90), "NODEP"),
    ];
    Ok(tex_ins(b, "TLD4", &mods, tex_handle(b)))
}

fn txd(b: &Bits) -> Result<Instruction> {
    let mods = [when(b.b(76), "AOFFI"), tex_cache(b), when(b.b(90), "NODEP")];
    Ok(tex_ins(b, "TXD", &mods, tex_handle(b)))
}

fn txq(b: &Bits) -> Result<Instruction> {
    let query = Operand::named(Kind::Text, TXQ[b.f(62, 2) as usize]);
    let mut out = ins(
        "TXQ",
        &[when(b.b(90), "NODEP")],
        &[b.reg(64), dst(b), b.reg(24), query],
    );
    push_handle(&mut out, b, tex_handle(b));
    push_mask(&mut out, b);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Memory

const SCALE: [u8; 4] = [1, 4, 8, 16];
const LDL_CACHE: [&str; 8] = ["EF", "", "EL", "LU", "EU", "NA", "?", "?"];
/// Memory ordering and scope, bits 76 to 79.
const SEM: [&str; 16] = [
    "",
    "?",
    "?2",
    "?",
    "?",
    "?",
    "?",
    "?",
    "CONSTANT",
    "?",
    "STRONG.SM",
    "?",
    "STRONG.CTA?",
    "?",
    "STRONG.GPU",
    "?",
];
const ATOM_OP: [&str; 8] = ["ADD", "MIN", "MAX", "INC", "DEC", "AND", "OR", "XOR"];
const ATOM_TYPE: [&str; 8] = ["", "?", "?", "?", "F16x2.RN", "?", "?", "?"];

/// A memory address: `base` plus `offset`, with an optional uniform register added.
#[inline]
const fn addr(base: Operand, offset: i64, extra: Option<Operand>, scale: u8) -> Operand {
    let mut op = Operand::new(Kind::Addr, offset);
    op.index = base.as_reg();
    op.extra = match extra {
        Some(e) => e.as_reg(),
        None => None,
    };
    op.scale = scale;
    op
}

/// The address most memory instructions use: R at bit 24 plus the signed offset at bit 40.
#[inline]
const fn mem_addr(b: &Bits, extra: Option<Operand>, scale: u8) -> Operand {
    addr(b.reg(24), b.s(40, 24), extra, scale)
}

#[inline]
const fn sem(b: &Bits) -> &'static str {
    SEM[b.f(76, 4) as usize]
}

#[inline]
const fn mem_size(b: &Bits) -> &'static str {
    MEM_SIZE[b.f(73, 3) as usize]
}

fn lds(b: &Bits) -> Result<Instruction> {
    let a = mem_addr(b, None, SCALE[b.f(78, 2) as usize]);
    Ok(ins("LDS", &[mem_size(b)], &[dst(b), a]))
}

fn sts(b: &Bits) -> Result<Instruction> {
    let a = mem_addr(b, None, SCALE[b.f(78, 2) as usize]);
    Ok(ins("STS", &[mem_size(b)], &[a, b.reg(32)]))
}

fn ldl(b: &Bits) -> Result<Instruction> {
    let a = mem_addr(b, None, 1);
    Ok(ins(
        "LDL",
        &[LDL_CACHE[b.f(84, 3) as usize], mem_size(b)],
        &[dst(b), a],
    ))
}

fn stl(b: &Bits) -> Result<Instruction> {
    let a = mem_addr(b, None, 1);
    Ok(ins(
        "STL",
        &[LDL_CACHE[b.f(84, 3) as usize], mem_size(b)],
        &[a, b.reg(32)],
    ))
}

fn ldg(b: &Bits) -> Result<Instruction> {
    let ur = if b.opcode() == 0x981 && b.b(91) {
        Some(b.ureg(32))
    } else {
        None
    };
    let a = mem_addr(b, ur, 1);
    Ok(ins(
        "LDG",
        &[when(b.b(72), "E"), mem_size(b), sem(b)],
        &[dst(b), a],
    ))
}

fn stg(b: &Bits) -> Result<Instruction> {
    let ur = if b.opcode() == 0x986 && b.b(91) {
        Some(b.ureg(64))
    } else {
        None
    };
    let a = mem_addr(b, ur, 1);
    Ok(ins(
        "STG",
        &[when(b.b(72), "E"), mem_size(b), sem(b)],
        &[a, b.reg(32)],
    ))
}

#[inline]
const fn atom_op(b: &Bits) -> &'static str {
    ATOM_OP[b.f(87, 3) as usize]
}

fn atoms(b: &Bits) -> Result<Instruction> {
    Ok(ins(
        "ATOMS",
        &[atom_op(b)],
        &[dst(b), mem_addr(b, None, 1), b.reg(32)],
    ))
}

fn atomg(b: &Bits) -> Result<Instruction> {
    let mods = [when(b.b(72), "E"), atom_op(b), sem(b)];
    Ok(ins(
        "ATOMG",
        &mods,
        &[b.pred(81, NO), dst(b), mem_addr(b, None, 1), b.reg(32)],
    ))
}

fn red(b: &Bits) -> Result<Instruction> {
    let a = mem_addr(b, if b.b(91) { Some(b.ureg(64)) } else { None }, 1);
    let mods = [
        when(b.b(72), "E"),
        atom_op(b),
        ATOM_TYPE[b.f(73, 3) as usize],
        sem(b),
    ];
    Ok(ins("RED", &mods, &[a, b.reg(32)]))
}

// ---------------------------------------------------------------------------
// Surfaces

const SU_DIM: [&str; 8] = [
    "1D",
    "1D_BUFFER",
    "1D_ARRAY",
    "2D",
    "2D_ARRAY",
    "3D",
    "?6",
    "?7",
];
/// Surface component masks; the ones without a name print as M and the mask in hex.
const SU_MASK: [&str; 16] = [
    "M0", "R", "M2", "RG", "M4", "M5", "M6", "RGB", "M8", "M9", "Ma", "Mb", "Mc", "Md", "Me", "",
];

/// The address of a surface access: the coordinate register at bit 24.
#[inline]
const fn su_addr(b: &Bits) -> Operand {
    let mut op = Operand::new(Kind::Addr, 0);
    op.index = b.reg(24).as_reg();
    op
}

/// The surface instruction `name`: its modifiers (with the atomic operation and memory ordering
/// when `op`), the operands `ops` and then the surface slot.
fn su_ins(b: &Bits, name: &'static str, op: bool, ops: &[Operand]) -> Instruction {
    let mask = b.f(72, 4);
    let typed = mask == 0;
    let (format, dim) = (if typed { "D" } else { "P" }, SU_DIM[b.f(61, 3) as usize]);
    let comps = if typed { "" } else { SU_MASK[mask as usize] };
    let mut out = if op {
        ins(name, &[format, dim, comps, atom_op(b), sem(b), "IGN"], ops)
    } else {
        ins(name, &[format, dim, comps, "IGN"], ops)
    };
    out.push(Operand::new(Kind::Imm, b.f(54, 5) as i64));
    out.push(Operand::new(Kind::Imm, b.f(40, 14) as i64));
    out
}

fn sust(b: &Bits) -> Result<Instruction> {
    Ok(su_ins(b, "SUST", false, &[su_addr(b), b.reg(32)]))
}

fn suld(b: &Bits) -> Result<Instruction> {
    Ok(su_ins(b, "SULD", false, &[dst(b), su_addr(b)]))
}

fn sured(b: &Bits) -> Result<Instruction> {
    Ok(su_ins(b, "SURED", true, &[su_addr(b), b.reg(32)]))
}

fn suatom(b: &Bits) -> Result<Instruction> {
    Ok(su_ins(b, "SUATOM", true, &[dst(b), su_addr(b), b.reg(32)]))
}

// ---------------------------------------------------------------------------
// The opcode table

/// A decoder for the instructions of one layout.
type Decoder = fn(&Bits) -> Result<Instruction>;

/// Each decoder with the opcodes it reads, in the order the Python module registers them:
/// when two lists name an opcode, the later one wins, as with the Python decorators.
const DECODERS: &[(Decoder, &[u16])] = &[
    (ffma, &[0x223, 0x423, 0x623, 0x823, 0xA23, 0xC23, 0xE23]),
    (fmul, &[0x220, 0x820, 0xA20, 0xC20]),
    (fadd, &[0x221, 0x421, 0x621, 0xE21]),
    (fmnmx, &[0x209, 0x809, 0xA09, 0xC09]),
    (fsel, &[0x208, 0x808, 0xA08, 0xC08]),
    (fsetp, &[0x20B, 0x80B, 0xA0B, 0xC0B]),
    (mufu, &[0x308, 0x908, 0xB08, 0xD08]),
    (frnd, &[0x307, 0x907, 0xB07, 0xD07]),
    (f2i, &[0x305, 0x905, 0xB05, 0xD05]),
    (i2fp, &[0x245, 0x845, 0xA45, 0xC45]),
    (mov, &[0x202, 0x802, 0xA02, 0xC02]),
    (ldc, &[0xB82]),
    (uldc, &[0xAB9, 0xABB]),
    (ipa, &[0x326]),
    (ald, &[0x321]),
    (ast, &[0x322]),
    (bra, &[0x947]),
    (bssy, &[0x945]),
    (bsync, &[0x941]),
    (exit, &[0x94D]),
    (nop, &[0x918]),
    (kill, &[0x95B]),
    (
        iadd3,
        &[
            0x210, 0x410, 0x610, 0x810, 0xA10, 0xC10, 0xE10, 0x290, 0x890,
        ],
    ),
    (imad, &[0x224, 0x424, 0x624, 0x824, 0xA24, 0xC24, 0xE24]),
    (imad_hi, &[0x227, 0x427, 0x627, 0x827, 0xA27, 0xC27, 0xE27]),
    (uimad, &[0x2A4, 0x4A4, 0x8A4]),
    (lea, &[0x211, 0x811, 0xA11, 0xC11, 0x291, 0x891]),
    (
        lop3,
        &[
            0x212, 0x412, 0x612, 0x812, 0xA12, 0xC12, 0xE12, 0x292, 0x892,
        ],
    ),
    (plop3, &[0x81C]),
    (shf, &[0x219, 0x619, 0x819, 0xA19, 0xC19, 0x299, 0x899]),
    (sgxt, &[0x21A, 0x81A, 0xA1A, 0xC1A]),
    (bmsk, &[0x21B, 0x81B, 0xA1B, 0xC1B]),
    (sel, &[0x207, 0x807, 0xA07, 0xC07]),
    (imnmx, &[0x217, 0x817, 0xA17, 0xC17]),
    (prmt, &[0x216, 0x416, 0x616, 0x816, 0xA16, 0xC16, 0xE16]),
    (isetp, &[0x20C, 0x80C, 0xA0C, 0xC0C, 0x28C, 0x88C]),
    (iabs, &[0x213, 0x813, 0xA13, 0xC13]),
    (popc, &[0x309, 0x909, 0xB09, 0xD09]),
    (flo, &[0x300, 0x900, 0xB00, 0xD00, 0x2BD]),
    (brev, &[0x301, 0x901, 0xB01, 0xD01]),
    (umov, &[0x882, 0xC82]),
    (vote, &[0x806]),
    (voteu, &[0x886]),
    (fset, &[0x20A, 0x80A, 0xA0A, 0xC0A]),
    (s2r, &[0x919]),
    (cs2r, &[0x805]),
    (p2r, &[0x803]),
    (r2p, &[0x804]),
    (depbar, &[0x91A]),
    (bar, &[0xB1D]),
    (brx, &[0x949]),
    (ret, &[0x950]),
    (call, &[0x944]),
    (break_, &[0x942]),
    (warpsync, &[0x948]),
    (hadd2, &[0x230, 0x430, 0x630, 0x830, 0xA30, 0xC30]),
    (hmul2, &[0x232, 0x832, 0xA32]),
    (hfma2, &[0x231, 0x431, 0x631, 0x831, 0xA31]),
    (hsetp2, &[0x234, 0x434, 0x634]),
    (f2fp, &[0x23E, 0xA3E]),
    (i2f, &[0x306, 0xD06]),
    (shfl, &[0x389, 0x589, 0x989, 0xF89]),
    (fswzadd, &[0x822]),
    (pixld, &[0x925]),
    (match_, &[0x3A1]),
    (redux, &[0x3C4]),
    (tex, &[0x361, 0xB60, 0xF60]),
    (tld, &[0x366, 0xB66, 0xF66]),
    (tld4, &[0x364, 0xB63, 0xF63]),
    (txd, &[0x36D, 0xB6C, 0xF6C]),
    (txq, &[0x370, 0xB6F, 0xF6F]),
    (lds, &[0x984]),
    (sts, &[0x388]),
    (ldl, &[0x983]),
    (stl, &[0x387]),
    (ldg, &[0x381, 0x981]),
    (stg, &[0x386, 0x986]),
    (atoms, &[0x38C]),
    (atomg, &[0x3A8]),
    (red, &[0x98E]),
    (sust, &[0xB9B]),
    (suld, &[0xB97]),
    (sured, &[0x59F]),
    (suatom, &[0x593]),
];

/// The decoder of each 12-bit opcode.
static TABLE: [Option<Decoder>; 4096] = {
    let mut table: [Option<Decoder>; 4096] = [None; 4096];
    let mut i = 0;
    while i < DECODERS.len() {
        let (decoder, opcodes) = DECODERS[i];
        let mut j = 0;
        while j < opcodes.len() {
            table[opcodes[j] as usize] = Some(decoder);
            j += 1;
        }
        i += 1;
    }
    table
};

/// The opcodes `decode` knows, in increasing order (`sass.known_opcodes`).
pub fn known_opcodes() -> impl Iterator<Item = u16> {
    (0..4096u16).filter(|&op| TABLE[op as usize].is_some())
}

/// Decode one instruction from its two 64-bit halves, read at `address`.
///
/// Fails with `UnknownInstruction` for an opcode without a layout, or a form or bits the
/// layout doesn't read. Allocates only for the message of an error.
pub fn decode(lo: u64, hi: u64, address: u32) -> Result<Instruction> {
    let bits = Bits {
        w: (hi as u128) << 64 | lo as u128,
        address,
    };
    let opcode = bits.opcode();
    let Some(decoder) = TABLE[opcode as usize] else {
        return Err(Error::unknown_instruction(format!(
            "opcode {opcode:#05x} at {address:#x}"
        )));
    };
    let mut ins = decoder(&bits)?;
    ins.address = address;
    ins.opcode = opcode;
    ins.guard = bits.guard();
    if ins.uniform_guard
        && let Some(guard) = ins.guard.as_mut()
    {
        guard.kind = Kind::Upred;
    }
    Ok(ins)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_text(bits: u32) -> String {
        let mut out = String::new();
        write_f32(&mut out, bits);
        out
    }

    #[test]
    fn float_immediates() {
        for (bits, text) in [
            (0x3F00_0000, "0.5"),
            (0x5015_02F9, "1.00000000000000000000e+10"),
            (0x3586_37BD, "9.9999999747524270788e-07"),
            (0x7F80_0000, "+INF "),
            (0xFF80_0000, "-INF "),
        ] {
            assert_eq!(f32_text(bits), text, "{bits:#x}");
        }
    }
}
