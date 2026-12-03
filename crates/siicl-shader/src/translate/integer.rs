//! The integer and data movement rules (`translate.py` lines 1478-1832): moves, attribute and
//! constant loads, special registers, integer arithmetic, logic, shifts and comparisons.
//!
//! Each rule emits its SPIR-V in the order the Python rule does, so the ids come out the same:
//! Python evaluates a call's arguments left to right, inner calls first, and the rules below keep
//! that order with one `let` per value.

use super::{
    ATTR_COUNT, ATTR_FRONT_FACE, ATTR_GENERIC, ATTR_GENERIC_COUNT, ATTR_POSITION, RegFile,
    Translator, combine, lookup, mods, py_hex, str_repr, text_value, value_str,
};
use crate::sass::{self, Instruction};
use crate::spirv::{Op, glsl, storage};
use crate::{Error, Result};

/// Python's unpacking of a list into N names (`a, b = items`), with its `ValueError` when the
/// list has another length.
fn unpack<const N: usize, T>(items: &[T]) -> Result<&[T; N]> {
    items.try_into().map_err(|_| {
        let which = if items.len() > N {
            "too many"
        } else {
            "not enough"
        };
        Error::new(
            "ValueError",
            format!(
                "{which} values to unpack (expected {N}, got {})",
                items.len()
            ),
        )
    })
}

/// Python's unpacking with a starred name last (`a, b, *rest = items`): the first N items and
/// the rest, or its `ValueError` when the list is shorter.
fn unpack_rest<const N: usize, T>(items: &[T]) -> Result<(&[T; N], &[T])> {
    items.split_first_chunk().ok_or_else(|| {
        Error::new(
            "ValueError",
            format!(
                "not enough values to unpack (expected at least {N}, got {})",
                items.len()
            ),
        )
    })
}

/// Python's `list.pop(0)`: the first item of a list, taken off it, or Python's `IndexError`.
fn pop_front<'a, T>(items: &mut &'a [T]) -> Result<&'a T> {
    let (first, rest) = items
        .split_first()
        .ok_or_else(|| Error::new("IndexError", "pop from empty list"))?;
    *items = rest;
    Ok(first)
}

/// The number of words an attribute access moves, from its size modifier (`_ATTR_COUNT`).
fn attr_count(mods: &super::Mods) -> Result<u32> {
    let size: String = mods.iter().collect();
    lookup(&ATTR_COUNT, &size).ok_or_else(|| Error::new("KeyError", str_repr(&size)))
}

// -- moves, constants and special registers

/// MOV and UMOV: copy a source to a register.
pub(super) fn mov(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    mods(ins, &[])?;
    let [d, a] = unpack(ins.operands())?;
    let x = t.src(a)?;
    t.dst(d, x)
}

// -- attributes

/// ALD: load one to four words of a vertex program's input attributes.
pub(super) fn ald(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(ins, &["64", "96", "128"])?;
    let ops = ins.operands();
    let [d, a] = unpack(ops.get(..2).unwrap_or(ops))?;
    if t.stage != "vertex" {
        return Err(Error::unsupported(format!("ALD in a {} program", t.stage)));
    }
    let rest = ops.get(2..).unwrap_or_default();
    if a.index.is_some() || rest.iter().any(|op| !sass::is_zero_reg(op)) {
        return Err(Error::unsupported("ALD with an index or vertex register"));
    }
    for k in 0..attr_count(&mods)? {
        let (ptr, ty) = t.attr_pointer(storage::Input, a.value + 4 * i64::from(k))?;
        let value = t.v(Op::Load, ty, &[ptr]);
        let word = t.v(Op::Bitcast, t.u32, &[value]);
        t.dst_at(d, word, i64::from(k))?;
    }
    Ok(())
}

/// AST: store one to four words to a vertex program's output attributes.
pub(super) fn ast(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(ins, &["64", "96", "128"])?;
    let [a, data, vtx] = unpack(ins.operands())?;
    if t.stage != "vertex" {
        return Err(Error::unsupported(format!("AST in a {} program", t.stage)));
    }
    if a.index.is_some() || !sass::is_zero_reg(vtx) {
        return Err(Error::unsupported("AST with an index or vertex register"));
    }
    for k in 0..attr_count(&mods)? {
        let (ptr, ty) = t.attr_pointer(storage::Output, a.value + 4 * i64::from(k))?;
        let value = if sass::is_zero_reg(data) {
            t.u(0)
        } else {
            t.load(RegFile::R, (data.value + i64::from(k)) as u32)
        };
        let value = t.v(Op::Bitcast, ty, &[value]);
        t.m.op(Op::Store, &[ptr, value]);
    }
    Ok(())
}

/// IPA: read a pixel program's input attribute, as the header's interpolation kinds allow.
pub(super) fn ipa(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let &[freq, loc] = unpack(ins.mods())?;
    if t.stage != "fragment" {
        return Err(Error::unsupported(format!("IPA in a {} program", t.stage)));
    }
    if !matches!(freq, "PASS" | "CONSTANT") || !loc.is_empty() {
        let named: Vec<&str> = ins
            .mods()
            .iter()
            .copied()
            .filter(|m| !m.is_empty())
            .collect();
        return Err(Error::unsupported(format!("IPA.{}", named.join("."))));
    }
    if ins.operands().len() != 2 {
        return Err(Error::unsupported(
            "IPA with an offset register or a predicate output",
        ));
    }
    let [d, a] = unpack(ins.operands())?;
    let generic = i64::from(ATTR_GENERIC);
    let position = i64::from(ATTR_POSITION);
    if (generic..generic + 16 * i64::from(ATTR_GENERIC_COUNT)).contains(&a.value) {
        let (i, k) = (
            (a.value - generic).div_euclid(16),
            a.value.rem_euclid(16) / 4,
        );
        let Some(header) = t.header else {
            return Err(Error::new(
                "AttributeError",
                "'NoneType' object has no attribute 'interpolation'",
            ));
        };
        let components = header
            .interpolation()
            .get(i as usize)
            .ok_or_else(|| Error::new("IndexError", "tuple index out of range"))?;
        let kind = components[k as usize];
        if kind.is_empty() {
            return Err(Error::unsupported(format!(
                "pixel input {i} component {k} is not in the header's input map"
            )));
        }
        if freq == "CONSTANT" && kind != "constant" {
            return Err(Error::unsupported(format!(
                "IPA.CONSTANT of a {kind} input"
            )));
        }
        if freq == "PASS" && kind == "perspective" {
            // PASS leaves the perspective division's second half to the program: it gives the
            // varying divided by the clip w, and the program multiplies by the reciprocal of the
            // position's w.
            let (ptr, ty) = t.attr_pointer(storage::Input, a.value)?;
            let (w, _) = t.attr_pointer(storage::Input, position + 12)?;
            let value = t.v(Op::Load, ty, &[ptr]);
            let w = t.v(Op::Load, t.f32, &[w]);
            let over_w = t.v(Op::FMul, t.f32, &[value, w]);
            let word = t.v(Op::Bitcast, t.u32, &[over_w]);
            return t.dst(d, word);
        }
    } else if a.value == i64::from(ATTR_FRONT_FACE) && freq == "CONSTANT" {
        // The hardware reads all ones for a front face and zero for a back one.
        let var = t.input_builtin("FrontFacing", t.bool)?;
        let facing = t.v(Op::Load, t.bool, &[var]);
        let ones = t.u(0xFFFF_FFFF);
        let zero = t.u(0);
        let word = t.sel(facing, ones, zero);
        return t.dst(d, word);
    } else if !((position..generic).contains(&a.value) && freq == "PASS") {
        return Err(Error::unsupported(format!(
            "IPA.{freq} of attribute {}",
            py_hex(a.value)
        )));
    }
    let (ptr, ty) = t.attr_pointer(storage::Input, a.value)?;
    let value = t.v(Op::Load, ty, &[ptr]);
    let word = t.v(Op::Bitcast, t.u32, &[value]);
    t.dst(d, word)
}

/// Bytes and signedness of each LDC size modifier (`_LDC_SIZE`).
const LDC_SIZE: [(&str, (u32, bool)); 6] = [
    ("U8", (1, false)),
    ("S8", (1, true)),
    ("U16", (2, false)),
    ("S16", (2, true)),
    ("", (4, false)),
    ("64", (8, false)),
];

/// LDC and ULDC: load one or two words of a constant buffer, at an offset plus an optional
/// register.
pub(super) fn ldc(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let &[size_name] = unpack(ins.mods())?;
    let Some((size, is_signed)) = lookup(&LDC_SIZE, size_name) else {
        return Err(Error::unsupported(format!("{}.{size_name}", ins.name)));
    };
    let [d, c] = unpack(ins.operands())?;
    let mut off = t.u(c.value as u32);
    if let Some(index) = c.index
        && !index.is_zero()
    {
        let base = t.src(&index.operand())?;
        off = t.v(Op::IAdd, t.u32, &[base, off]);
    }
    let mut words = t.cbuf_bytes(i64::from(c.bank), off, size)?;
    if is_signed {
        let zero = t.u(0);
        let bits = t.u(8 * size);
        words[0] = t.v(Op::BitFieldSExtract, t.u32, &[words[0], zero, bits]);
    }
    for (k, &w) in words.iter().take(size.div_ceil(4) as usize).enumerate() {
        t.dst_at(d, w, k as i64)?;
    }
    Ok(())
}

/// The component of a special register's X, Y or Z suffix (`_SREG_COMPONENT`).
const SREG_COMPONENT: [(&str, u32); 3] = [("X", 0), ("Y", 1), ("Z", 2)];

/// S2R: read a thread or workgroup id component, or SRZ (zero).
pub(super) fn s2r(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    mods(ins, &[])?;
    let [d, s] = unpack(ins.operands())?;
    let Some(name) = text_value(s) else {
        return Err(Error::new(
            "AttributeError",
            "'int' object has no attribute 'startswith'",
        ));
    };
    if name.starts_with("SR_TID.") || name.starts_with("SR_CTAID.") {
        let builtin = if name.starts_with("SR_TID") {
            "LocalInvocationId"
        } else {
            "WorkgroupId"
        };
        let var = t.builtin(builtin)?;
        let vec = t.v(Op::Load, t.uvec3, &[var]);
        let last = &name[name.len() - 1..];
        let component =
            lookup(&SREG_COMPONENT, last).ok_or_else(|| Error::new("KeyError", str_repr(last)))?;
        let value = t.v(Op::CompositeExtract, t.u32, &[vec, component]);
        t.dst(d, value)
    } else if name == "SRZ" {
        let zero = t.u(0);
        t.dst(d, zero)
    } else {
        Err(Error::unsupported(format!("special register {name}")))
    }
}

/// CS2R: zero one register (CS2R.32) or a pair, from SRZ.
pub(super) fn cs2r(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(ins, &["32"])?;
    let [d, s] = unpack(ins.operands())?;
    if text_value(s) != Some("SRZ") {
        return Err(Error::unsupported(format!("CS2R from {}", value_str(s))));
    }
    for k in 0..if mods.has("32") { 1 } else { 2 } {
        let zero = t.u(0);
        t.dst_at(d, zero, k)?;
    }
    Ok(())
}

/// P2R: pack the predicates of a mask into the bits of a register, keeping its other bits.
pub(super) fn p2r(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    mods(ins, &[])?;
    let [d, _, a, m] = unpack(ins.operands())?;
    let mask = m.value & 0x7F;
    let mut pr = t.u(0);
    for i in 0..7 {
        if mask >> i & 1 != 0 {
            let p = t.load(RegFile::P, i);
            let bit = t.u(1 << i);
            let zero = t.u(0);
            let value = t.sel(p, bit, zero);
            pr = t.v(Op::BitwiseOr, t.u32, &[pr, value]);
        }
    }
    let x = t.src(a)?;
    let keep = t.u(!mask as u32);
    let kept = t.v(Op::BitwiseAnd, t.u32, &[x, keep]);
    let value = t.v(Op::BitwiseOr, t.u32, &[kept, pr]);
    t.dst(d, value)
}

/// R2P: set the predicates of a mask from the bits of a register.
pub(super) fn r2p(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    mods(ins, &[])?;
    let [_, a, m] = unpack(ins.operands())?;
    let x = t.src(a)?;
    for i in 0..7 {
        if m.value >> i & 1 != 0 {
            let bit = t.u(1 << i);
            let masked = t.v(Op::BitwiseAnd, t.u32, &[x, bit]);
            let zero = t.u(0);
            let set = t.b(Op::INotEqual, &[masked, zero]);
            t.store(RegFile::P, i, set);
        }
    }
    Ok(())
}

// -- integer arithmetic and logic

/// IADD3 and UIADD3: the sum of three sources and the carry-in predicates, in 64 bits so the two
/// carry-out predicates are exact. A negated source adds its bitwise not and one.
pub(super) fn iadd3(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(ins, &["X"])?;
    let x = mods.has("X");
    let ([d, p0, p1, a, b, c], carry_in) = unpack_rest(ins.operands())?;
    let negated = [a, b, c].iter().filter(|s| s.neg).count() as u64;
    let mut total = t.m.u64(if x { 0 } else { negated });
    for s in [a, b, c] {
        let value = t.src_with(s, false, true)?;
        let wide = t.to64(value);
        total = t.v(Op::IAdd, t.u64, &[total, wide]);
    }
    for p in carry_in {
        let p = t.psrc(p)?;
        let bit = t.bit(p);
        let wide = t.to64(bit);
        total = t.v(Op::IAdd, t.u64, &[total, wide]);
    }
    let low = t.lo32(total);
    t.dst(d, low)?;
    let k = t.m.u64(1 << 32);
    let carry = t.b(Op::UGreaterThanEqual, &[total, k]);
    t.pdst(p0, carry)?;
    let k = t.m.u64(2 << 32);
    let carry = t.b(Op::UGreaterThanEqual, &[total, k]);
    t.pdst(p1, carry)
}

/// IMAD and UIMAD: a * b + c, with a carry-in predicate; IMAD.HI gives the high word of the
/// product.
pub(super) fn imad(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(ins, &["X", "MOV", "IADD", "SHL", "U32", "HI"])?;
    let ([d, a, b, c], carry_in) = unpack_rest(ins.operands())?;
    let x = mods.has("X");
    if mods.has("HI") {
        if !(c.kind == sass::Kind::Reg && c.value == 255) {
            return Err(Error::unsupported("IMAD.HI with an addend"));
        }
        let op = if mods.has("U32") {
            Op::UMulExtended
        } else {
            Op::SMulExtended
        };
        let pair = t.m.struct_(&[t.u32, t.u32], "mulext");
        let x = t.src(a)?;
        let y = t.src(b)?;
        let product = t.v(op, pair, &[x, y]);
        let high = t.v(Op::CompositeExtract, t.u32, &[product, 1]);
        return t.dst(d, high);
    }
    let x_value = t.src(a)?;
    let y_value = t.src(b)?;
    let product = t.v(Op::IMul, t.u32, &[x_value, y_value]);
    let addend = t.src_with(c, false, x)?;
    let mut r = t.v(Op::IAdd, t.u32, &[product, addend]);
    if let Some(p) = carry_in.first() {
        let p = t.psrc(p)?;
        let bit = t.bit(p);
        r = t.v(Op::IAdd, t.u32, &[r, bit]);
    }
    t.dst(d, r)
}

/// LEA and ULEA: (a << shift) + b, with a carry-out predicate; LEA.HI shifts the pair (c, a) and
/// takes its high word, and LEA.X adds a carry-in predicate.
pub(super) fn lea(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(ins, &["HI", "X"])?;
    let ops = ins.operands();
    let [d, p, a, b] = unpack(ops.get(..4).unwrap_or(ops))?;
    let mut rest = ops.get(4..).unwrap_or_default();
    let c = if mods.has("HI") {
        Some(pop_front(&mut rest)?)
    } else {
        None
    };
    let shift = pop_front(&mut rest)?.value;
    let cin = if mods.has("X") {
        Some(pop_front(&mut rest)?)
    } else {
        None
    };
    if a.neg {
        return Err(Error::unsupported("LEA with a negated operand"));
    }
    let v = if let Some(c) = c {
        let high = t.src(c)?;
        let high = t.to64(high);
        let k32 = t.m.u64(32);
        let high = t.v(Op::ShiftLeftLogical, t.u64, &[high, k32]);
        let low = t.src(a)?;
        let low = t.to64(low);
        let wide = t.v(Op::BitwiseOr, t.u64, &[high, low]);
        let k = t.m.u64(shift as u64);
        let shifted = t.v(Op::ShiftLeftLogical, t.u64, &[wide, k]);
        let k32 = t.m.u64(32);
        let v = t.v(Op::ShiftRightLogical, t.u64, &[shifted, k32]);
        let v = t.lo32(v);
        t.to64(v)
    } else {
        let x = t.src(a)?;
        let k = t.u(shift as u32);
        let v = t.v(Op::ShiftLeftLogical, t.u32, &[x, k]);
        t.to64(v)
    };
    let y = t.src(b)?;
    let y = t.to64(y);
    let mut total = t.v(Op::IAdd, t.u64, &[v, y]);
    if let Some(cin) = cin {
        let p = t.psrc(cin)?;
        let bit = t.bit(p);
        let wide = t.to64(bit);
        total = t.v(Op::IAdd, t.u64, &[total, wide]);
    }
    let low = t.lo32(total);
    t.dst(d, low)?;
    let k = t.m.u64(1 << 32);
    let carry = t.b(Op::UGreaterThanEqual, &[total, k]);
    t.pdst(p, carry)
}

/// The function of three words that an 8-bit lookup table gives (`_lut3`): the OR of a term for
/// each bit set, bit i selecting a when i & 4, b when i & 2 and c when i & 1, their nots when not.
fn lut3(t: &mut Translator<'_>, lut: i64, a: u32, b: u32, c: u32) -> Result<u32> {
    if lut == 0 {
        return Ok(t.u(0));
    }
    if lut == 0xFF {
        return Ok(t.u(0xFFFF_FFFF));
    }
    let na = t.v(Op::Not, t.u32, &[a]);
    let nb = t.v(Op::Not, t.u32, &[b]);
    let nc = t.v(Op::Not, t.u32, &[c]);
    let mut r = None;
    for i in 0..8 {
        if lut >> i & 1 != 0 {
            let x = if i & 4 != 0 { a } else { na };
            let y = if i & 2 != 0 { b } else { nb };
            let term = t.v(Op::BitwiseAnd, t.u32, &[x, y]);
            let z = if i & 1 != 0 { c } else { nc };
            let term = t.v(Op::BitwiseAnd, t.u32, &[term, z]);
            r = Some(match r {
                None => term,
                Some(r) => t.v(Op::BitwiseOr, t.u32, &[r, term]),
            });
        }
    }
    // The decoder reads the table from 8 bits, so a table that isn't 0 has a bit set below 8.
    r.ok_or_else(|| Error::unsupported(format!("lookup table {}", py_hex(lut))))
}

/// LOP3 and ULOP3: a function of three words from a lookup table, and a predicate that the result
/// isn't zero or a predicate input is true.
pub(super) fn lop3(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    mods(ins, &["LUT"])?;
    let [p, d, a, b, c, lut, pin] = unpack(ins.operands())?;
    let x = t.src(a)?;
    let y = t.src(b)?;
    let z = t.src(c)?;
    let r = lut3(t, lut.value, x, y, z)?;
    t.dst(d, r)?;
    if !sass::is_pt(p) {
        let zero = t.u(0);
        let nonzero = t.b(Op::INotEqual, &[r, zero]);
        let q = t.psrc(pin)?;
        let value = t.b(Op::LogicalOr, &[nonzero, q]);
        t.pdst(p, value)?;
    }
    Ok(())
}

/// PLOP3: two predicates, each a function of three predicates from a lookup table.
pub(super) fn plop3(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    mods(ins, &["LUT"])?;
    let [p0, p1, a, b, c, lut0, lut1] = unpack(ins.operands())?;
    let pa = t.psrc(a)?;
    let four = t.u(4);
    let zero = t.u(0);
    let sa = t.sel(pa, four, zero);
    let pb = t.psrc(b)?;
    let two = t.u(2);
    let zero = t.u(0);
    let sb = t.sel(pb, two, zero);
    let idx = t.v(Op::BitwiseOr, t.u32, &[sa, sb]);
    let pc = t.psrc(c)?;
    let one = t.u(1);
    let zero = t.u(0);
    let sc = t.sel(pc, one, zero);
    let idx = t.v(Op::BitwiseOr, t.u32, &[idx, sc]);
    for (p, lut) in [(p0, lut0), (p1, lut1)] {
        if !sass::is_pt(p) {
            let table = t.u(lut.value as u32);
            let shifted = t.v(Op::ShiftRightLogical, t.u32, &[table, idx]);
            let one = t.u(1);
            let bit = t.v(Op::BitwiseAnd, t.u32, &[shifted, one]);
            let zero = t.u(0);
            let value = t.b(Op::INotEqual, &[bit, zero]);
            t.pdst(p, value)?;
        }
    }
    Ok(())
}

/// SHF and USHF: a funnel shift of the pair (c, a) by b, left or right, giving the low or (HI)
/// the high word. W wraps the shift to 5 bits; without it the shift stops at 32.
pub(super) fn shf(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let &[direction, wrap, dtype, hi] = unpack(ins.mods())?;
    mods(ins, &[direction, wrap, dtype, hi])?;
    if !matches!(dtype, "U32" | "S32") {
        return Err(Error::unsupported(format!("SHF.{dtype}")));
    }
    let [d, a, b, c] = unpack(ins.operands())?;
    let s = t.src(b)?;
    let s = if wrap.is_empty() {
        let k = t.u(32);
        t.m.ext(t.u32, glsl::UMin, &[s, k])
    } else {
        let k = t.u(31);
        t.v(Op::BitwiseAnd, t.u32, &[s, k])
    };
    let s = t.to64(s);
    let high = t.src(c)?;
    let high = t.to64(high);
    let k32 = t.m.u64(32);
    let high = t.v(Op::ShiftLeftLogical, t.u64, &[high, k32]);
    let low = t.src(a)?;
    let low = t.to64(low);
    let mut x = t.v(Op::BitwiseOr, t.u64, &[high, low]);
    x = if direction == "R" {
        let op = if dtype == "S32" {
            Op::ShiftRightArithmetic
        } else {
            Op::ShiftRightLogical
        };
        t.v(op, t.u64, &[x, s])
    } else {
        t.v(Op::ShiftLeftLogical, t.u64, &[x, s])
    };
    if !hi.is_empty() {
        let k32 = t.m.u64(32);
        x = t.v(Op::ShiftRightLogical, t.u64, &[x, k32]);
    }
    let low = t.lo32(x);
    t.dst(d, low)
}

/// SGXT: sign-extend (or with U32 zero-extend) the low b bits of a.
pub(super) fn sgxt(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(ins, &["W", "U32"])?;
    let [d, a, b] = unpack(ins.operands())?;
    let n = t.src(b)?;
    let n = if mods.has("W") {
        let k = t.u(31);
        t.v(Op::BitwiseAnd, t.u32, &[n, k])
    } else {
        let k = t.u(32);
        t.m.ext(t.u32, glsl::UMin, &[n, k])
    };
    let op = if mods.has("U32") {
        Op::BitFieldUExtract
    } else {
        Op::BitFieldSExtract
    };
    let x = t.src(a)?;
    let zero = t.u(0);
    let value = t.v(op, t.u32, &[x, zero, n]);
    t.dst(d, value)
}

/// IMNMX: the minimum of a and b when the predicate is true, else the maximum.
pub(super) fn imnmx(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(ins, &["U32"])?;
    let [d, a, b, p] = unpack(ins.operands())?;
    let x = t.src(a)?;
    let y = t.src(b)?;
    let (lo, hi) = if mods.has("U32") {
        (glsl::UMin, glsl::UMax)
    } else {
        (glsl::SMin, glsl::SMax)
    };
    let p = t.psrc(p)?;
    let low = t.m.ext(t.u32, lo, &[x, y]);
    let high = t.m.ext(t.u32, hi, &[x, y]);
    let value = t.sel(p, low, high);
    t.dst(d, value)
}

/// PRMT: four bytes picked from the pair (b, a) by the nibbles of a selector; a nibble with bit 3
/// set gives the byte's sign bit replicated.
pub(super) fn prmt(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    mods(ins, &[])?;
    let [d, a, sel, b] = unpack(ins.operands())?;
    let high = t.src(b)?;
    let high = t.to64(high);
    let k32 = t.m.u64(32);
    let high = t.v(Op::ShiftLeftLogical, t.u64, &[high, k32]);
    let low = t.src(a)?;
    let low = t.to64(low);
    let x = t.v(Op::BitwiseOr, t.u64, &[high, low]);
    let s = t.src(sel)?;
    let mut r = t.u(0);
    for i in 0..4 {
        let offset = t.u(4 * i);
        let four = t.u(4);
        let n = t.v(Op::BitFieldUExtract, t.u32, &[s, offset, four]);
        let seven = t.u(7);
        let index = t.v(Op::BitwiseAnd, t.u32, &[n, seven]);
        let three = t.u(3);
        let pos = t.v(Op::ShiftLeftLogical, t.u32, &[index, three]);
        let pos = t.to64(pos);
        let shifted = t.v(Op::ShiftRightLogical, t.u64, &[x, pos]);
        let shifted = t.lo32(shifted);
        let ff = t.u(0xFF);
        let byte = t.v(Op::BitwiseAnd, t.u32, &[shifted, ff]);
        let k = t.u(0x80);
        let top = t.v(Op::BitwiseAnd, t.u32, &[byte, k]);
        let zero = t.u(0);
        let sign = t.b(Op::INotEqual, &[top, zero]);
        let eight = t.u(8);
        let flag = t.v(Op::BitwiseAnd, t.u32, &[n, eight]);
        let zero = t.u(0);
        let replicate = t.b(Op::INotEqual, &[flag, zero]);
        let ff = t.u(0xFF);
        let zero = t.u(0);
        let filled = t.sel(sign, ff, zero);
        let byte = t.sel(replicate, filled, byte);
        let k = t.u(8 * i);
        let placed = t.v(Op::ShiftLeftLogical, t.u32, &[byte, k]);
        r = t.v(Op::BitwiseOr, t.u32, &[r, placed]);
    }
    t.dst(d, r)
}

/// The signed comparisons of ISETP (`_ICMP_S`).
const ICMP_S: [(&str, Op); 6] = [
    ("LT", Op::SLessThan),
    ("EQ", Op::IEqual),
    ("LE", Op::SLessThanEqual),
    ("GT", Op::SGreaterThan),
    ("NE", Op::INotEqual),
    ("GE", Op::SGreaterThanEqual),
];
/// The unsigned comparisons of ISETP.U32 (`_ICMP_U`).
const ICMP_U: [(&str, Op); 6] = [
    ("LT", Op::ULessThan),
    ("EQ", Op::IEqual),
    ("LE", Op::ULessThanEqual),
    ("GT", Op::UGreaterThan),
    ("NE", Op::INotEqual),
    ("GE", Op::UGreaterThanEqual),
];

/// ISETP and UISETP: compare two words, and combine the result and its negation with a predicate
/// input.
pub(super) fn isetp(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let &[cmp_name, _, bop, ex] = unpack(ins.mods())?;
    if !ex.is_empty() {
        return Err(Error::unsupported("ISETP.EX"));
    }
    let mods = mods(ins, &[cmp_name, bop, "U32"])?;
    let [p0, p1, a, b, pin] = unpack(ins.operands())?;
    let x = t.src(a)?;
    let y = t.src(b)?;
    let c = if matches!(cmp_name, "F" | "T") {
        t.m.boolean(cmp_name == "T")
    } else {
        let table = if mods.has("U32") { &ICMP_U } else { &ICMP_S };
        let op =
            lookup(table, cmp_name).ok_or_else(|| Error::new("KeyError", str_repr(cmp_name)))?;
        t.b(op, &[x, y])
    };
    let q = t.psrc(pin)?;
    let value = combine(t, bop, c, q)?;
    t.pdst(p0, value)?;
    let not_c = t.b(Op::LogicalNot, &[c]);
    let value = combine(t, bop, not_c, q)?;
    t.pdst(p1, value)
}

/// IABS: the absolute value of a signed word.
pub(super) fn iabs(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    mods(ins, &[])?;
    let [d, a] = unpack(ins.operands())?;
    let x = t.src(a)?;
    let value = t.m.ext(t.u32, glsl::SAbs, &[x]);
    t.dst(d, value)
}

/// POPC and UPOPC: the number of bits set.
pub(super) fn popc(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    mods(ins, &[])?;
    let [d, a] = unpack(ins.operands())?;
    let x = t.src(a)?;
    let value = t.v(Op::BitCount, t.u32, &[x]);
    t.dst(d, value)
}

/// BREV and UBREV: the bits in reverse order.
pub(super) fn brev(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    mods(ins, &[])?;
    let [d, a] = unpack(ins.operands())?;
    let x = t.src(a)?;
    let value = t.v(Op::BitReverse, t.u32, &[x]);
    t.dst(d, value)
}

/// FLO and UFLO: the position of the highest bit set (of a signed word: the highest bit that
/// differs from the sign), or 0xFFFFFFFF for none; SH counts from the top instead.
pub(super) fn flo(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(ins, &["U32", "SH"])?;
    let [d, a] = unpack(ins.operands())?;
    let find = if mods.has("U32") {
        glsl::FindUMsb
    } else {
        glsl::FindSMsb
    };
    let x = t.src(a)?;
    let mut pos = t.m.ext(t.u32, find, &[x]);
    if mods.has("SH") {
        let ones = t.u(0xFFFF_FFFF);
        let none = t.b(Op::IEqual, &[pos, ones]);
        let k = t.u(31);
        let from_top = t.v(Op::ISub, t.u32, &[k, pos]);
        pos = t.sel(none, pos, from_top);
    }
    t.dst(d, pos)
}
