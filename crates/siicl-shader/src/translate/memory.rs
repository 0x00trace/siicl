//! The memory, surface, texture and warp rules (`translate.py` lines 1833-2293).

use super::{
    RegFile, STATUS_TRACED, SU_CHANNELS, SU_COORDS, SurfaceImage, TEX_COORDS, TextureHandle,
    Traced, Translator, at, finish, int_field, lookup, mods, pair_repr, stop_iteration, str_repr,
    tex_source_count, text_value, texture_handle, trace, value_str,
};
use crate::sass::{self, Instruction, Kind, Operand};
use crate::spirv::{Op, capability, image_operands, scope, storage};
use crate::{Error, Result};

/// The operation of each quad lane of an FSWZADD mode: 0 a + b, 1 b - a, 2 a - b.
///
/// `pattern` is the mode as the disassembler prints it: eight letters, N or P.
pub fn fswzadd_lanes(pattern: &str) -> Result<[u8; 4]> {
    if pattern.chars().count() != 8 || pattern.chars().any(|c| c != 'N' && c != 'P') {
        return Err(Error::unsupported(format!("FSWZADD pattern {pattern}")));
    }
    let mode = pattern
        .chars()
        .enumerate()
        .fold(0u32, |mode, (k, c)| mode | (u32::from(c == 'N') << k));
    let low: [u8; 4] = std::array::from_fn(|i| ((mode >> (2 * i)) & 3) as u8);
    let high: [u8; 4] = std::array::from_fn(|i| [0, 2, 1, 3][((mode >> (6 - 2 * i)) & 3) as usize]);
    if low != high || low.contains(&3) {
        return Err(Error::unsupported(format!(
            "FSWZADD mode {mode:#04x}, read differently by hardware generations"
        )));
    }
    Ok(low)
}

/// Bytes and signedness of each size modifier of LDS and STS (`_MEM_SIZE`).
const MEM_SIZE: [(&str, (u32, bool)); 7] = [
    ("U8", (1, false)),
    ("S8", (1, true)),
    ("U16", (2, false)),
    ("S16", (2, true)),
    ("", (4, false)),
    ("64", (8, false)),
    ("128", (16, false)),
];

/// The atomic instruction of each operation modifier of ATOMS, SURED and SUATOM (`_ATOMIC`).
const ATOMIC: [(&str, Op); 4] = [
    ("ADD", Op::AtomicIAdd),
    ("AND", Op::AtomicAnd),
    ("OR", Op::AtomicOr),
    ("XOR", Op::AtomicXor),
];

/// The items of a slice as an array of `N`, or Python's ValueError of an unpacking that doesn't
/// fit.
fn unpack<const N: usize, T: Copy>(items: &[T]) -> Result<[T; N]> {
    <[T; N]>::try_from(items).map_err(|_| {
        let got = items.len();
        let what = if got > N { "too many" } else { "not enough" };
        Error::new(
            "ValueError",
            format!("{what} values to unpack (expected {N}, got {got})"),
        )
    })
}

/// Python's AttributeError for an operand's register that is None.
fn no_register() -> Error {
    Error::new(
        "AttributeError",
        "'NoneType' object has no attribute 'kind'",
    )
}

/// Python's repr of an operand's value: a quoted string for text, the number otherwise.
fn value_repr(op: &Operand) -> String {
    text_value(op).map_or_else(|| op.value.to_string(), str_repr)
}

/// Python's KeyError for a missing string key.
fn key_error(key: &str) -> Error {
    Error::new("KeyError", str_repr(key))
}

// -- shared memory

impl Translator<'_> {
    /// The byte address of a shared memory operand (`_shared_addr`): its register times its
    /// scale, plus its offset.
    fn shared_addr(&mut self, op: &Operand) -> Result<u32> {
        if op.extra.is_some() {
            return Err(Error::unsupported("shared address with a uniform register"));
        }
        let index = op.index.ok_or_else(no_register)?;
        let reg = self.src(&index.operand())?;
        let scale = self.u(u32::from(op.scale));
        let base = self.v(Op::IMul, self.u32, &[reg, scale]);
        let offset = self.u(op.value as u32);
        Ok(self.v(Op::IAdd, self.u32, &[base, offset]))
    }

    /// A pointer to a word of shared memory (`_shared_ptr`).
    fn shared_ptr(&mut self, word: u32) -> u32 {
        let ptr = self.m.pointer(storage::Workgroup, self.u32);
        self.v(Op::AccessChain, ptr, &[self.shared, word])
    }

    /// Whether `size` bytes at the byte address `addr` are inside shared memory
    /// (`_shared_inside`).
    fn shared_inside(&mut self, addr: u32, size: u32) -> u32 {
        let wide = self.to64(addr);
        let size = self.m.u64(u64::from(size));
        let end = self.v(Op::IAdd, self.u64, &[wide, size]);
        let bytes = self.m.u64(u64::from(self.shared_words) * 4);
        self.b(Op::ULessThanEqual, &[end, bytes])
    }
}

/// LDS: a load from shared memory; an access outside it reads 0.
pub(super) fn lds(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let [size_name] = unpack(ins.mods())?;
    let Some((size, is_signed)) = lookup(&MEM_SIZE, size_name).filter(|_| t.shared_words != 0)
    else {
        return Err(Error::unsupported(if t.shared_words == 0 {
            format!("LDS.{size_name} without shared memory")
        } else {
            format!("LDS.{size_name}")
        }));
    };
    let [d, addr] = unpack(ins.operands())?;
    let a = t.shared_addr(&addr)?;
    let inside = t.shared_inside(a, size);
    let two = t.u(2);
    let word = t.v(Op::ShiftRightLogical, t.u32, &[a, two]);
    let zero = t.u(0);
    let first = t.sel(inside, word, zero);
    for k in 0..(size / 4).max(1) {
        let offset = t.u(k);
        let index = t.v(Op::IAdd, t.u32, &[first, offset]);
        let ptr = t.shared_ptr(index);
        let mut w = t.v(Op::Load, t.u32, &[ptr]);
        if size < 4 {
            let three = t.u(3);
            let low = t.v(Op::BitwiseAnd, t.u32, &[a, three]);
            let three = t.u(3);
            let shift = t.v(Op::ShiftLeftLogical, t.u32, &[low, three]);
            let shifted = t.v(Op::ShiftRightLogical, t.u32, &[w, shift]);
            w = int_field(t, shifted, 0, 8 * size, is_signed);
        }
        let zero = t.u(0);
        let value = t.sel(inside, w, zero);
        t.dst_at(&d, value, i64::from(k))?;
    }
    Ok(())
}

/// STS: a store to shared memory; a store outside it is dropped. A store of fewer than four bytes
/// changes its bytes of the word with two atomic operations.
pub(super) fn sts(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let [size_name] = unpack(ins.mods())?;
    let Some((size, _)) = lookup(&MEM_SIZE, size_name).filter(|_| t.shared_words != 0) else {
        return Err(Error::unsupported(format!("STS.{size_name}")));
    };
    let [addr, s] = unpack(ins.operands())?;
    if s.kind != Kind::Reg {
        return Err(Error::unsupported(format!(
            "store of a {} operand",
            s.kind.name()
        )));
    }
    let a = t.shared_addr(&addr)?;
    let inside = t.shared_inside(a, size);
    let after = t.if_(inside);
    let two = t.u(2);
    let first = t.v(Op::ShiftRightLogical, t.u32, &[a, two]);
    if size >= 4 {
        for k in 0..size / 4 {
            let n = s.value + i64::from(k);
            let value = if s.value == 255 || n >= 255 {
                t.u(0)
            } else {
                t.load(RegFile::R, n as u32)
            };
            let offset = t.u(k);
            let index = t.v(Op::IAdd, t.u32, &[first, offset]);
            let ptr = t.shared_ptr(index);
            t.m.op(Op::Store, &[ptr, value]);
        }
    } else {
        let three = t.u(3);
        let low = t.v(Op::BitwiseAnd, t.u32, &[a, three]);
        let three = t.u(3);
        let shift = t.v(Op::ShiftLeftLogical, t.u32, &[low, three]);
        let ones = t.u((1 << (8 * size)) - 1);
        let mask = t.v(Op::ShiftLeftLogical, t.u32, &[ones, shift]);
        let x = t.src(&s)?;
        let moved = t.v(Op::ShiftLeftLogical, t.u32, &[x, shift]);
        let value = t.v(Op::BitwiseAnd, t.u32, &[moved, mask]);
        let ptr = t.shared_ptr(first);
        let wg = t.u(scope::Workgroup);
        let relaxed = t.u(0);
        let keep = t.v(Op::Not, t.u32, &[mask]);
        t.v(Op::AtomicAnd, t.u32, &[ptr, wg, relaxed, keep]);
        t.v(Op::AtomicOr, t.u32, &[ptr, wg, relaxed, value]);
    }
    t.end_if(after);
    Ok(())
}

/// ATOMS: an atomic operation on a word of shared memory, giving the old value; outside shared
/// memory it does nothing and leaves the destination as it was.
pub(super) fn atoms(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let [op_name] = unpack(ins.mods())?;
    let Some(op) = lookup(&ATOMIC, op_name).filter(|_| t.shared_words != 0) else {
        return Err(Error::unsupported(format!("ATOMS.{op_name}")));
    };
    let [d, addr, s] = unpack(ins.operands())?;
    let a = t.shared_addr(&addr)?;
    let inside = t.shared_inside(a, 4);
    let after = t.if_(inside);
    let two = t.u(2);
    let word = t.v(Op::ShiftRightLogical, t.u32, &[a, two]);
    let ptr = t.shared_ptr(word);
    let wg = t.u(scope::Workgroup);
    let relaxed = t.u(0);
    let value = t.src(&s)?;
    let old = t.v(op, t.u32, &[ptr, wg, relaxed, value]);
    t.dst(&d, old)?;
    t.end_if(after);
    Ok(())
}

// -- surfaces

impl Translator<'_> {
    /// The variable, type and dimension of a surface handle (Python's `t.images[handle]`).
    fn image_of(&self, handle: (i64, i64)) -> Result<SurfaceImage> {
        self.images
            .iter()
            .find(|(h, _)| *h == handle)
            .map(|&(_, image)| image)
            .ok_or_else(|| Error::new("KeyError", pair_repr(handle)))
    }

    /// The (image, coordinates, inside) of a surface instruction (`_surface`): the loaded image,
    /// its integer coordinates, and whether they are inside the image.
    fn surface(&mut self, ins: &Instruction) -> Result<(u32, u32, u32)> {
        let ops = ins.operands();
        let handle = (at(ops, -2)?.value, at(ops, -1)?.value);
        let (var, ty, dim) = self.image_of(handle)?;
        let addr = ops
            .iter()
            .find(|op| op.kind == Kind::Addr)
            .ok_or_else(stop_iteration)?;
        let index = addr.index.ok_or_else(no_register)?;
        if index.kind != Kind::Reg || index.value == 255 {
            return Err(Error::unsupported("surface coordinates without a register"));
        }
        let n = lookup(&SU_COORDS, dim).ok_or_else(|| key_error(dim))?;
        let mut regs = Vec::with_capacity(n as usize);
        for k in 0..n {
            regs.push(self.load(RegFile::R, u32::from(index.value) + k));
        }
        if dim.ends_with("ARRAY") {
            let last = regs.len() - 1;
            let mask = self.u(0xFFFF);
            regs[last] = self.v(Op::BitwiseAnd, self.u32, &[regs[last], mask]);
        }
        let image = self.v(Op::Load, ty, &[var]);
        if n == 1 {
            let coords = self.v(Op::Bitcast, self.i32, &[regs[0]]);
            let size = self.v(Op::ImageQuerySize, self.i32, &[image]);
            let size = self.as_u(size);
            let inside = self.b(Op::ULessThan, &[regs[0], size]);
            return Ok((image, coords, inside));
        }
        let ivec = self.m.vector(self.i32, n);
        let uvec = self.m.vector(self.u32, n);
        let words = self.v(Op::CompositeConstruct, uvec, &regs);
        let coords = self.v(Op::Bitcast, ivec, &[words]);
        let size = self.v(Op::ImageQuerySize, ivec, &[image]);
        let size = self.v(Op::Bitcast, uvec, &[size]);
        let mut inside = 0;
        for (k, &reg) in (0..n).zip(&regs) {
            let limit = self.v(Op::CompositeExtract, self.u32, &[size, k]);
            let ok = self.b(Op::ULessThan, &[reg, limit]);
            inside = if k == 0 {
                ok
            } else {
                self.b(Op::LogicalAnd, &[inside, ok])
            };
        }
        Ok((image, coords, inside))
    }
}

/// The components of a surface instruction's component mask, its third modifier.
fn su_channels(ins: &Instruction) -> Result<u32> {
    let mask = *at(ins.mods(), 2)?;
    lookup(&SU_CHANNELS, mask).ok_or_else(|| key_error(mask))
}

/// SUST: a store of the components its mask selects to a surface (the others 0); a store
/// outside the image is dropped.
pub(super) fn sust(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let count = su_channels(ins)?;
    let (image, coords, inside) = t.surface(ins)?;
    let s = at(ins.operands(), 1)?.value;
    let mut parts = [0; 4];
    for (k, part) in (0..).zip(parts.iter_mut()) {
        *part = if k < i64::from(count) && s + k < 255 {
            t.load(RegFile::R, (s + k) as u32)
        } else {
            t.u(0)
        };
    }
    let texel = t.v(Op::CompositeConstruct, t.uvec4, &parts);
    let after = t.if_(inside);
    t.m.op(Op::ImageWrite, &[image, coords, texel]);
    t.end_if(after);
    Ok(())
}

/// SULD: a load of the components its mask selects from a surface; outside the image they are 0.
pub(super) fn suld(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let count = su_channels(ins)?;
    let (image, coords, inside) = t.surface(ins)?;
    let d = *at(ins.operands(), 0)?;
    let then = t.m.id();
    let other = t.m.id();
    let after = t.m.id();
    t.m.op(Op::SelectionMerge, &[after, 0]);
    t.m.op(Op::BranchConditional, &[inside, then, other]);
    t.m.label(then);
    let texel = t.v(Op::ImageRead, t.uvec4, &[image, coords]);
    for k in 0..count {
        let word = t.v(Op::CompositeExtract, t.u32, &[texel, k]);
        t.dst_at(&d, word, i64::from(k))?;
    }
    t.m.op(Op::Branch, &[after]);
    t.m.label(other);
    for k in 0..count {
        let zero = t.u(0);
        t.dst_at(&d, zero, i64::from(k))?;
    }
    t.m.op(Op::Branch, &[after]);
    t.m.label(after);
    Ok(())
}

/// An atomic operation on a texel of a surface (`_su_atomic`), giving the old value with
/// `with_result` (SUATOM) and nothing without (SURED); outside the image the result is 0.
fn su_atomic(t: &mut Translator<'_>, ins: &Instruction, with_result: bool) -> Result<()> {
    let mods = ins.mods();
    let [_, _, _, op_name, sem] = unpack(&mods[..mods.len().min(5)])?;
    let Some(op) = lookup(&ATOMIC, op_name) else {
        return Err(Error::unsupported(format!("surface atomic {op_name}")));
    };
    if !matches!(sem, "" | "STRONG.GPU" | "STRONG.SM") {
        return Err(Error::unsupported(format!("memory semantics {sem}")));
    }
    let (_, coords, inside) = t.surface(ins)?;
    let ops = ins.operands();
    let handle = (at(ops, -2)?.value, at(ops, -1)?.value);
    let (var, _, _) = t.image_of(handle)?;
    let d = if with_result {
        Some(*at(ops, 0)?)
    } else {
        None
    };
    let s = if with_result {
        at(ops, 2)?
    } else {
        at(ops, 1)?
    };
    let value = t.src(s)?;
    let then = t.m.id();
    let other = t.m.id();
    let after = t.m.id();
    t.m.op(Op::SelectionMerge, &[after, 0]);
    t.m.op(Op::BranchConditional, &[inside, then, other]);
    t.m.label(then);
    let ptr_ty = t.m.pointer(storage::Image, t.u32);
    let sample = t.u(0);
    let ptr = t.v(Op::ImageTexelPointer, ptr_ty, &[var, coords, sample]);
    let device = t.u(scope::Device);
    let relaxed = t.u(0);
    let old = t.v(op, t.u32, &[ptr, device, relaxed, value]);
    if let Some(d) = &d {
        t.dst(d, old)?;
    }
    t.m.op(Op::Branch, &[after]);
    t.m.label(other);
    if let Some(d) = &d {
        let zero = t.u(0);
        t.dst(d, zero)?;
    }
    t.m.op(Op::Branch, &[after]);
    t.m.label(after);
    Ok(())
}

/// SURED: an atomic reduction on a surface texel.
pub(super) fn sured(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    su_atomic(t, ins, false)
}

/// SUATOM: an atomic operation on a surface texel that gives the old value.
pub(super) fn suatom(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    su_atomic(t, ins, true)
}

// -- textures
//
// A texture instruction reads its n source values from two registers fields a and b: one value is
// a, two are a and b, three are a, a+1 and b, and four are a, a+1, b and b+1. The values are the
// layer of an array texture, the coordinates, then the LOD or bias (LL, LB), then the reference of
// a compare (DC). The layer is an unsigned integer in the low 16 bits of its register (programs
// make it with F2I.U16); TXD, whose b holds the derivatives, takes it from a after the coordinates
// instead. It writes the components its mask selects, packed in RGBA order: the first two to the
// destination and the one after it, the rest to the second destination and the one after that. A
// compare gives its result in the first three components and 1.0 in the fourth.

impl Translator<'_> {
    /// Register `n` of a texture instruction's source, or 0 from RZ (`_tex_reg`).
    fn tex_reg(&mut self, n: i64) -> u32 {
        if n >= 255 {
            self.u(0)
        } else {
            self.load(RegFile::R, n as u32)
        }
    }

    /// The `count` source values of a texture instruction from its fields a and b
    /// (`_tex_sources`).
    fn tex_sources(&mut self, ins: &Instruction, count: i64) -> Result<Vec<u32>> {
        let ops = ins.operands();
        let (a, b) = (at(ops, 2)?.value, at(ops, 3)?.value);
        match count {
            1 => return Ok(vec![self.tex_reg(a)]),
            2 => return Ok(vec![self.tex_reg(a), self.tex_reg(b)]),
            3 => {
                let next = if a < 255 { a + 1 } else { a };
                return Ok(vec![self.tex_reg(a), self.tex_reg(next), self.tex_reg(b)]);
            }
            _ => {}
        }
        // A handle or a layer.
        let measured = ins.mods().contains(&"B") || value_str(at(ops, -2)?).starts_with("ARRAY");
        // Seen with a bindless handle, and an array's LOD.
        if count == 4 && measured && a < 255 && b < 255 {
            return Ok(vec![
                self.tex_reg(a),
                self.tex_reg(a + 1),
                self.tex_reg(b),
                self.tex_reg(b + 1),
            ]);
        }
        Err(Error::unsupported(format!(
            "{} with {count} source values",
            ins.name
        )))
    }

    /// Write the components (u32 values) the mask selects, packed (`_tex_write`).
    fn tex_write(&mut self, ins: &Instruction, components: &[u32]) -> Result<()> {
        let ops = ins.operands();
        let mask = at(ops, -1)?.value;
        let picked = components
            .iter()
            .enumerate()
            .filter(|&(k, _)| (mask >> k) & 1 != 0)
            .map(|(_, &value)| value);
        for (k, value) in picked.enumerate() {
            let d = if k < 2 { at(ops, 1)? } else { at(ops, 0)? };
            self.dst_at(d, value, (k % 2) as i64)?;
        }
        Ok(())
    }

    /// The single value, or a vector of the values of type `ty` (`_tex_vector`).
    fn tex_vector(&mut self, ty: u32, values: &[u32]) -> u32 {
        if let [value] = values {
            return *value;
        }
        let vec = self.m.vector(ty, values.len() as u32);
        self.v(Op::CompositeConstruct, vec, values)
    }

    /// Set [`STATUS_TRACED`] if a value traced at translation differs at run time
    /// (`_check_traced`).
    fn check_traced(&mut self, actual: u32, expected: u32) {
        let differs = self.b(Op::INotEqual, &[actual, expected]);
        let after = self.if_(differs);
        self.status_or(STATUS_TRACED);
        self.end_if(after);
    }

    /// The handle of the current texture instruction; a traced one is checked at run time
    /// (`_tex_handle`).
    fn tex_handle(&mut self) -> Result<TextureHandle> {
        let h = texture_handle(self.ins, self.index)?;
        if let Some(traced) = h.traced {
            let word = self.u(h.offset.div_euclid(4) as u32);
            let mut expected = self.cbuf_word(h.bank, word)?;
            if h.offset2 >= 0 {
                let word = self.u(h.offset2.div_euclid(4) as u32);
                let second = self.cbuf_word(h.bank, word)?;
                expected = self.v(Op::BitwiseOr, self.u32, &[expected, second]);
            }
            let actual = self.src(&traced)?;
            self.check_traced(actual, expected);
        }
        Ok(h)
    }

    /// The (dimension, sampled image, image type) of a texture instruction (`_tex_lookup`), with
    /// the sampled image loaded.
    fn tex_lookup(&mut self, ins: &Instruction) -> Result<(&'static str, u32, u32)> {
        let h = self.tex_handle()?;
        let dim = at(ins.operands(), -2)?;
        let shadow = ins.mods().contains(&"DC");
        let found = text_value(dim).and_then(|name| {
            self.textures
                .iter()
                .find(|(key, _)| *key == (h.bank, h.offset, h.offset2, name, shadow))
        });
        let Some(&((_, _, _, name, _), (var, ty, image))) = found else {
            return Err(Error::new(
                "KeyError",
                format!(
                    "({}, {}, {}, {}, {})",
                    h.bank,
                    h.offset,
                    h.offset2,
                    value_repr(dim),
                    if shadow { "True" } else { "False" }
                ),
            ));
        };
        let sampled = self.v(Op::Load, ty, &[var]);
        Ok((name, sampled, image))
    }

    /// The ConstOffset of a TEX.AOFFI: its last source value (b), four signed bits per
    /// coordinate (`_tex_offset`).
    ///
    /// The register must be traced to an immediate; the value is checked at run time.
    fn tex_offset(&mut self, ins: &Instruction, n: u32) -> Result<u32> {
        let reg = *at(ins.operands(), 3)?;
        let mut value = 0u32;
        if !sass::is_zero_reg(&reg) {
            let Traced::Imm(traced) = trace(self.ins, self.index, &reg, self.index, 0)? else {
                return Err(Error::unsupported(format!(
                    "{}.AOFFI with an offset computed at run time",
                    ins.name
                )));
            };
            value = traced.value as u32;
            let actual = self.load(RegFile::R, reg.value as u32);
            let expected = self.u(value);
            self.check_traced(actual, expected);
        }
        let mut parts = Vec::with_capacity(n as usize);
        for k in 0..n {
            let nibble = ((value >> (4 * k)) & 0xF) ^ 8;
            parts.push(self.m.const_(self.i32, u64::from(nibble.wrapping_sub(8))));
        }
        if let [part] = parts[..] {
            return Ok(part);
        }
        let vec = self.m.vector(self.i32, n);
        Ok(self.m.composite(vec, &parts))
    }

    /// The words as floats (`_f32s`).
    fn f32s(&mut self, values: &[u32]) -> Vec<u32> {
        values.iter().map(|&x| self.as_f(x)).collect()
    }

    /// The layer of an array texture from its register (`_tex_layer`): the low 16 bits, an
    /// unsigned integer (as a float for sampling with `fp`, an i32 for a fetch).
    fn tex_layer(&mut self, value: u32, fp: bool) -> u32 {
        let mask = self.u(0xFFFF);
        let layer = self.v(Op::BitwiseAnd, self.u32, &[value, mask]);
        if fp {
            self.v(Op::ConvertUToF, self.f32, &[layer])
        } else {
            self.v(Op::Bitcast, self.i32, &[layer])
        }
    }

    /// The four components of a float texel, as words.
    fn texel_words(&mut self, texel: u32) -> [u32; 4] {
        let mut out = [0; 4];
        for (k, slot) in (0..).zip(out.iter_mut()) {
            let x = self.v(Op::CompositeExtract, self.f32, &[texel, k]);
            *slot = self.as_u(x);
        }
        out
    }
}

/// The first source value of a texture instruction, taken off the list (`sources.pop(0)`).
fn pop_first(sources: &mut Vec<u32>) -> Result<u32> {
    if sources.is_empty() {
        return Err(Error::new("IndexError", "pop from empty list"));
    }
    Ok(sources.remove(0))
}

/// The coordinates of a texture dimension (`TEX_COORDS[dim]`).
fn tex_coords(dim: &str) -> Result<u32> {
    lookup(&TEX_COORDS, dim).ok_or_else(|| key_error(dim))
}

/// TEX: a sample of a texture, with an implicit LOD (pixel programs only), a zero LOD (LZ), an
/// explicit one (LL) or a bias (LB), a compare (DC) and a constant offset (AOFFI).
pub(super) fn tex(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(ins, &["SCR", "LZ", "LB", "LL", "DC", "NODEP", "AOFFI", "B"])?;
    let (dim, sampled, _) = t.tex_lookup(ins)?;
    let lod = ["LZ", "LB", "LL"]
        .into_iter()
        .find(|x| mods.has(x))
        .unwrap_or("");
    let shadow = mods.has("DC");
    let implicit = matches!(lod, "" | "LB");
    if implicit && t.stage != "fragment" {
        return Err(Error::unsupported(format!(
            "TEX with an implicit LOD in a {} program",
            t.stage
        )));
    }
    let n = tex_coords(dim)?;
    let aoffi = mods.has("AOFFI");
    if aoffi && (matches!(lod, "LB" | "LL") || shadow || dim == "CUBE") {
        return Err(Error::unsupported(if dim == "CUBE" {
            "TEX.AOFFI of a cube".to_owned()
        } else {
            let lod = if lod.is_empty() { "DC" } else { lod };
            format!("TEX.AOFFI.{lod} of a {dim} texture")
        }));
    }
    let count = tex_source_count(ins)?;
    let mut sources = t.tex_sources(ins, count)?;
    let layer = if dim.starts_with("ARRAY") {
        let first = pop_first(&mut sources)?;
        Some(t.tex_layer(first, true))
    } else {
        None
    };
    let keep = sources
        .len()
        .saturating_sub(usize::from(aoffi || mods.has("B")));
    let values = t.f32s(&sources[..keep]);
    let mut parts: Vec<u32> = values.iter().take(n as usize).copied().collect();
    parts.extend(layer);
    let coords = t.tex_vector(t.f32, &parts);
    let mut mask = 0;
    let mut operands = Vec::with_capacity(3);
    match lod {
        "LZ" => {
            mask = image_operands::Lod;
            operands.push(t.m.f32(0));
        }
        "LL" => {
            mask = image_operands::Lod;
            operands.push(*at(&values, n as isize)?);
        }
        "LB" => {
            mask = image_operands::Bias;
            operands.push(*at(&values, n as isize)?);
        }
        _ => {}
    }
    if aoffi {
        mask |= image_operands::ConstOffset;
        let offset = t.tex_offset(ins, n)?;
        operands.push(offset);
    }
    if mask == 0 {
        operands.clear();
    } else {
        operands.insert(0, mask);
    }
    let components = if shadow {
        let op = if implicit {
            Op::ImageSampleDrefImplicitLod
        } else {
            Op::ImageSampleDrefExplicitLod
        };
        let mut args = vec![sampled, coords, *at(&values, -1)?];
        args.extend(&operands);
        let r = t.v(op, t.f32, &args);
        let result = t.as_u(r);
        let one = t.u(0x3F80_0000);
        [result, result, result, one]
    } else {
        let op = if implicit {
            Op::ImageSampleImplicitLod
        } else {
            Op::ImageSampleExplicitLod
        };
        let mut args = vec![sampled, coords];
        args.extend(&operands);
        let texel = t.v(op, t.vec4f, &args);
        t.texel_words(texel)
    };
    t.tex_write(ins, &components)
}

/// TLD: a fetch of a texel by integer coordinates, at LOD 0 (LZ) or an explicit one (LL).
pub(super) fn tld(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(ins, &["SCR", "LZ", "LL", "NODEP"])?;
    if !mods.has("LZ") && !mods.has("LL") {
        return Err(Error::unsupported("TLD without LZ or LL"));
    }
    let (dim, sampled, image_ty) = t.tex_lookup(ins)?;
    if dim == "CUBE" {
        return Err(Error::unsupported("TLD of a cube texture"));
    }
    let n = tex_coords(dim)?;
    let array = dim.starts_with("ARRAY");
    let ll = mods.has("LL");
    let count = i64::from(array) + i64::from(n) + i64::from(ll);
    let mut sources = t.tex_sources(ins, count)?;
    let layer = if array {
        let first = pop_first(&mut sources)?;
        Some(t.tex_layer(first, false))
    } else {
        None
    };
    let mut values = Vec::with_capacity(sources.len());
    for x in sources {
        values.push(t.v(Op::Bitcast, t.i32, &[x]));
    }
    let lod = if ll {
        *at(&values, n as isize)?
    } else {
        t.m.const_(t.i32, 0)
    };
    let image = t.v(Op::Image, image_ty, &[sampled]);
    let mut parts: Vec<u32> = values.iter().take(n as usize).copied().collect();
    parts.extend(layer);
    let coords = t.tex_vector(t.i32, &parts);
    let texel = t.v(
        Op::ImageFetch,
        t.vec4f,
        &[image, coords, image_operands::Lod, lod],
    );
    let components = t.texel_words(texel);
    t.tex_write(ins, &components)
}

/// TXD: a sample of a 1D or 2D texture, or an array of them, with explicit derivatives.
pub(super) fn txd(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    mods(ins, &["NODEP"])?;
    let (dim, sampled, _) = t.tex_lookup(ins)?;
    if !matches!(dim, "1D" | "2D" | "ARRAY_1D" | "ARRAY_2D") {
        return Err(Error::unsupported(format!("TXD of a {dim} texture")));
    }
    let n = i64::from(tex_coords(dim)?);
    let ops = ins.operands();
    let (a, b) = (at(ops, 2)?.value, at(ops, 3)?.value);
    let regs: Vec<u32> = (0..n)
        .map(|k| t.tex_reg(if a < 255 { a + k } else { a }))
        .collect();
    let mut coords = t.f32s(&regs);
    if dim.starts_with("ARRAY") {
        // The layer after the coordinates.
        let reg = t.tex_reg(if a < 255 { a + n } else { a });
        coords.push(t.tex_layer(reg, true));
    }
    // Derivatives from b on: x by x, x by y, then y by x and y by y (the layout yuzu uses; not yet
    // measured).
    let regs: Vec<u32> = (0..2 * n)
        .map(|k| t.tex_reg(if b < 255 { b + k } else { b }))
        .collect();
    let derivs = t.f32s(&regs);
    let by_x: Vec<u32> = derivs.iter().step_by(2).copied().collect();
    let by_y: Vec<u32> = derivs.iter().skip(1).step_by(2).copied().collect();
    let dx = t.tex_vector(t.f32, &by_x);
    let dy = t.tex_vector(t.f32, &by_y);
    let coords = t.tex_vector(t.f32, &coords);
    let texel = t.v(
        Op::ImageSampleExplicitLod,
        t.vec4f,
        &[sampled, coords, image_operands::Grad, dx, dy],
    );
    let components = t.texel_words(texel);
    t.tex_write(ins, &components)
}

/// TXQ: the size of a texture at a LOD and its number of levels (TEX_HEADER_DIMENSION).
pub(super) fn txq(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    mods(ins, &["NODEP"])?;
    let query = at(ins.operands(), 3)?;
    if text_value(query) != Some("TEX_HEADER_DIMENSION") {
        return Err(Error::unsupported(format!("TXQ {}", value_str(query))));
    }
    let h = t.tex_handle()?;
    let &(key, (var, ty, image_ty)) = t
        .textures
        .iter()
        .find(|(k, _)| (k.0, k.1, k.2) == (h.bank, h.offset, h.offset2))
        .ok_or_else(stop_iteration)?;
    let sampled = t.v(Op::Load, ty, &[var]);
    let image = t.v(Op::Image, image_ty, &[sampled]);
    let reg = t.tex_reg(at(ins.operands(), 2)?.value);
    let lod = t.v(Op::Bitcast, t.i32, &[reg]);
    let n = match key.3 {
        "1D" => 1,
        "2D" | "CUBE" => 2,
        "3D" | "ARRAY_2D" => 3,
        other => {
            return Err(Error::unsupported(format!("TXQ of a {other} texture")));
        }
    };
    let size_ty = if n == 1 { t.i32 } else { t.m.vector(t.i32, n) };
    let size = t.v(Op::ImageQuerySizeLod, size_ty, &[image, lod]);
    let sizes: Vec<u32> = if n == 1 {
        vec![size]
    } else {
        (0..n)
            .map(|k| t.v(Op::CompositeExtract, t.i32, &[size, k]))
            .collect()
    };
    let mut components: Vec<u32> = sizes.into_iter().map(|x| t.as_u(x)).collect();
    // Python builds `[t.u(0)] * (3 - n)`, which makes the constant even when n is 3.
    let zero = t.u(0);
    components.extend(std::iter::repeat_n(zero, 3 - n as usize));
    let levels = t.v(Op::ImageQueryLevels, t.i32, &[image]);
    components.push(t.as_u(levels));
    t.tex_write(ins, &components)
}

// -- quad operations of pixel programs
//
// A pixel program's 32 lanes hold eight 2x2 quads, lane 4q + i holding quad pixel i (0 top left,
// 1 top right, 2 bottom left, 3 bottom right), which is the quad index of Vulkan's quad
// operations. Two patterns map to them exactly:
//
// - SHFL.BFLY PT, Rd, Ra, 1 or 2, 0x1c03 swaps a value with the horizontal (1) or vertical (2)
//   neighbour inside the quad: OpGroupNonUniformQuadSwap.
// - FSWZADD applies a per-lane add or subtract chosen by the lane's quad index. Its 8-bit mode
//   holds a 2-bit field per lane, read from the low end by one generation of the hardware and
//   from the high end, with the subtractions swapped, by another; only the modes both readings
//   agree on are translated, which include the ones that form the horizontal and vertical
//   differences of a coarse derivative.

impl Translator<'_> {
    /// The lane's index in its quad, 0 to 3 (`_quad_lane`).
    fn quad_lane(&mut self) -> Result<u32> {
        self.m.capability(capability::GroupNonUniform);
        let var = self.input_builtin("SubgroupLocalInvocationId", self.u32)?;
        let lane = self.v(Op::Load, self.u32, &[var]);
        let three = self.u(3);
        Ok(self.v(Op::BitwiseAnd, self.u32, &[lane, three]))
    }
}

/// VOTE and VOTEU: a vote of the active threads in the subgroup; the ballot mask of the warp is
/// not translated.
pub(super) fn vote(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let [d, p, a] = unpack(ins.operands())?;
    let mode = *at(ins.mods(), 0)?;
    let op = match mode {
        "ALL" => Some(Op::GroupNonUniformAll),
        "ANY" => Some(Op::GroupNonUniformAny),
        "EQ" => Some(Op::GroupNonUniformAllEqual),
        _ => None,
    };
    let Some(op) = op.filter(|_| sass::is_zero_reg(&d)) else {
        return Err(Error::unsupported(format!(
            "{}.{mode} writing {} {}",
            ins.name,
            d.kind.name(),
            value_str(&d)
        )));
    };
    t.m.capability(capability::GroupNonUniform);
    t.m.capability(capability::GroupNonUniformVote);
    let subgroup = t.u(scope::Subgroup);
    let x = t.psrc(&a)?;
    let r = t.b(op, &[subgroup, x]);
    t.pdst(&p, r)
}

/// SHFL: only the quad swap of a pixel program.
pub(super) fn shfl(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let [p, d, a, lane, clamp] = unpack(ins.operands())?;
    let quad = t.stage == "fragment"
        && ins.mods() == ["BFLY"]
        && p.kind == Kind::Pred
        && p.value == 7
        && lane.kind == Kind::Imm
        && matches!(lane.value, 1 | 2)
        && clamp.kind == Kind::Imm
        && clamp.value == 0x1C03;
    if !quad {
        return Err(Error::unsupported(format!(
            "SHFL.{} other than a quad swap in a pixel program",
            ins.mods().join(".")
        )));
    }
    t.m.capability(capability::GroupNonUniform);
    t.m.capability(capability::GroupNonUniformQuad);
    let subgroup = t.u(scope::Subgroup);
    let x = t.src(&a)?;
    let direction = t.u((lane.value - 1) as u32);
    let r = t.v(
        Op::GroupNonUniformQuadSwap,
        t.u32,
        &[subgroup, x, direction],
    );
    t.dst(&d, r)
}

/// FSWZADD: per quad lane, a + b, b - a or a - b, as its mode chooses ([`fswzadd_lanes`]).
pub(super) fn fswzadd(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(ins, &["FTZ", "NDV"])?;
    if t.stage != "fragment" {
        return Err(Error::unsupported(format!(
            "FSWZADD in a {} program",
            t.stage
        )));
    }
    let [d, a, b, pattern] = unpack(ins.operands())?;
    let Some(pattern) = text_value(&pattern) else {
        return Err(Error::new("TypeError", "'int' object is not iterable"));
    };
    let ops = fswzadd_lanes(pattern)?;
    let mut x = t.src_fp(&a)?;
    let mut y = t.src_fp(&b)?;
    if mods.has("FTZ") {
        x = t.ftz(x);
        y = t.ftz(y);
    }
    let xf = t.as_f(x);
    let yf = t.as_f(y);
    // The result of each operation the lanes use, made in the order of the operations.
    let mut results = [0u32; 3];
    let mut used = 0;
    for op in 0..3u8 {
        if !ops.contains(&op) {
            continue;
        }
        let r = match op {
            0 => t.fop(Op::FAdd, &[xf, yf]),
            1 => t.fop(Op::FSub, &[yf, xf]),
            _ => t.fop(Op::FSub, &[xf, yf]),
        };
        results[usize::from(op)] = t.as_u(r);
        used += 1;
    }
    let mut r = results[usize::from(ops[3])];
    if used > 1 {
        let lane = t.quad_lane()?;
        for i in [2, 1, 0] {
            let k = t.u(i as u32);
            let here = t.b(Op::IEqual, &[lane, k]);
            r = t.sel(here, results[usize::from(ops[i])], r);
        }
    }
    let r = finish(t, r, &mods);
    t.dst(&d, r)
}
