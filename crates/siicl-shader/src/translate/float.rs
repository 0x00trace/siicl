//! The float rules (`translate.py` lines 1051-1477): float arithmetic, comparisons and
//! conversions, half-precision pairs and the multi-function unit.

use super::{
    Mods, NAN, STATUS_WORDS, Translator, at, combine, finish, int_field, lookup, mods, str_repr,
};
use crate::sass::{Instruction, Kind, Operand};
use crate::spirv::{Op, glsl, scope, storage};
use crate::{Error, Result};

// -- Python's unpacking -------------------------------------------------------------------------

/// Python's `a, b, ... = items` into exactly `N` names, with its ValueError when the count
/// differs.
fn unpack<T: Copy, const N: usize>(items: &[T]) -> Result<[T; N]> {
    <[T; N]>::try_from(items).map_err(|_| {
        let got = items.len();
        let message = if got > N {
            format!("too many values to unpack (expected {N}, got {got})")
        } else {
            format!("not enough values to unpack (expected {N}, got {got})")
        };
        Error::new("ValueError", message)
    })
}

/// Python's ValueError when a starred unpacking such as `a, *rest = items` gets fewer than
/// `least` items.
fn unpack_at_least(got: usize, least: usize) -> Result<()> {
    if got < least {
        return Err(Error::new(
            "ValueError",
            format!("not enough values to unpack (expected at least {least}, got {got})"),
        ));
    }
    Ok(())
}

// -- floating point -----------------------------------------------------------------------------

/// The rounding modes other than to nearest (`_ROUND`).
const ROUND: [&str; 3] = ["RM", "RP", "RZ"];

/// The rounding mode among the modifiers, or "" for to nearest (`_rounding`).
fn rounding(mods: &Mods) -> &'static str {
    mods.iter().find(|m| ROUND.contains(m)).unwrap_or("")
}

/// Two float sources with their modifiers, flushed when the modifiers have FTZ.
fn float_pair(t: &mut Translator<'_>, a: &Operand, b: &Operand, mods: &Mods) -> Result<(u32, u32)> {
    let x = t.src_fp(a)?;
    let y = t.src_fp(b)?;
    if mods.has("FTZ") {
        let x = t.ftz(x);
        let y = t.ftz(y);
        return Ok((x, y));
    }
    Ok((x, y))
}

/// A round-to-nearest result `r` and its exact error `err` -> the result rounded toward zero
/// (`_toward_zero`). A result that overflows to infinity from finite sources `a` and `b` becomes
/// the largest finite float of its sign.
fn toward_zero(t: &mut Translator<'_>, r: u32, err: u32, a: u32, b: u32) -> u32 {
    let rf = t.as_f(r);
    let zero = t.m.f32(0);
    let above = t.b(Op::FOrdGreaterThan, &[rf, zero]);
    let short = t.b(Op::FOrdLessThan, &[err, zero]);
    let pos = t.b(Op::LogicalAnd, &[above, short]);
    let below = t.b(Op::FOrdLessThan, &[rf, zero]);
    let over = t.b(Op::FOrdGreaterThan, &[err, zero]);
    let neg = t.b(Op::LogicalAnd, &[below, over]);
    let away = t.b(Op::LogicalOr, &[pos, neg]);
    let one = t.u(1);
    let less = t.v(Op::ISub, t.u32, &[r, one]);
    let r = t.sel(away, less, r);
    let af = t.as_f(a);
    let a_inf = t.b(Op::IsInf, &[af]);
    let bf = t.as_f(b);
    let b_inf = t.b(Op::IsInf, &[bf]);
    let any_inf = t.b(Op::LogicalOr, &[a_inf, b_inf]);
    let finite_in = t.b(Op::LogicalNot, &[any_inf]);
    let rf = t.as_f(r);
    let r_inf = t.b(Op::IsInf, &[rf]);
    let overflow = t.b(Op::LogicalAnd, &[r_inf, finite_in]);
    let k = t.u(0x8000_0000);
    let sign = t.v(Op::BitwiseAnd, t.u32, &[r, k]);
    let k = t.u(0x7F7F_FFFF);
    let largest = t.v(Op::BitwiseOr, t.u32, &[sign, k]);
    t.sel(overflow, largest, r)
}

/// FFMA: a fused multiply-add.
pub(super) fn ffma(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(ins, &["FTZ", "SAT"])?;
    let [d, a, b, c] = unpack(ins.operands())?;
    let mut xs = [0; 3];
    for (x, op) in xs.iter_mut().zip([a, b, c]) {
        *x = t.src_fp(&op)?;
    }
    if mods.has("FTZ") {
        xs = xs.map(|x| t.ftz(x));
    }
    let fs = xs.map(|x| t.as_f(x));
    let fma = t.m.ext(t.f32, glsl::Fma, &fs);
    let r = t.as_u(fma);
    let r = finish(t, r, &mods);
    t.dst(&d, r)
}

/// FADD. With RZ, the exact error of the sum (Knuth's two-sum) rounds it toward zero.
pub(super) fn fadd(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(ins, &["FTZ", "SAT", "RZ"])?;
    let [d, a, b] = unpack(ins.operands())?;
    let (x, y) = float_pair(t, &a, &b, &mods)?;
    let xf = t.as_f(x);
    let yf = t.as_f(y);
    let s = t.fop(Op::FAdd, &[xf, yf]);
    let mut r = t.as_u(s);
    if rounding(&mods) == "RZ" {
        let bb = t.fop(Op::FSub, &[s, xf]);
        let s_bb = t.fop(Op::FSub, &[s, bb]);
        let ex = t.fop(Op::FSub, &[xf, s_bb]);
        let ey = t.fop(Op::FSub, &[yf, bb]);
        let err = t.fop(Op::FAdd, &[ex, ey]);
        r = toward_zero(t, r, err, x, y);
    }
    let r = finish(t, r, &mods);
    t.dst(&d, r)
}

/// The float bits of the factor of each FMUL scale modifier (`_FMUL_SCALE`).
const FMUL_SCALE: [(&str, u32); 6] = [
    ("D8", 0x3E00_0000),
    ("D4", 0x3E80_0000),
    ("D2", 0x3F00_0000),
    ("M2", 0x4000_0000),
    ("M4", 0x4080_0000),
    ("M8", 0x4100_0000),
];

/// FMUL, with its scale factor. With RZ, the exact error of the product (from `Fma`) rounds it
/// toward zero.
pub(super) fn fmul(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(
        ins,
        &["FTZ", "SAT", "RZ", "D8", "D4", "D2", "M2", "M4", "M8"],
    )?;
    let [d, a, b] = unpack(ins.operands())?;
    let (x, y) = float_pair(t, &a, &b, &mods)?;
    let xf = t.as_f(x);
    let yf = t.as_f(y);
    let mut p = t.fop(Op::FMul, &[xf, yf]);
    let scale = mods.iter().find_map(|m| lookup(&FMUL_SCALE, m));
    if let Some(scale) = scale {
        if !rounding(&mods).is_empty() {
            return Err(Error::unsupported("FMUL with a scale and a rounding mode"));
        }
        let k = t.m.f32(scale);
        p = t.fop(Op::FMul, &[p, k]);
    }
    let mut r = t.as_u(p);
    if rounding(&mods) == "RZ" {
        let minus = t.v(Op::FNegate, t.f32, &[p]);
        let err = t.m.ext(t.f32, glsl::Fma, &[xf, yf, minus]);
        r = toward_zero(t, r, err, x, y);
    }
    let r = finish(t, r, &mods);
    t.dst(&d, r)
}

/// An unsigned integer that orders floats as their values do, with -0 just below +0
/// (`_order_key`).
///
/// Comparing floats as integers keeps the GPU's handling of subnormal numbers out of the result:
/// some GPUs flush them in float comparisons even without FTZ.
fn order_key(t: &mut Translator<'_>, x: u32) -> u32 {
    let k = t.u(0x8000_0000);
    let sign = t.v(Op::BitwiseAnd, t.u32, &[x, k]);
    let zero = t.u(0);
    let negative = t.b(Op::INotEqual, &[sign, zero]);
    let flipped = t.v(Op::Not, t.u32, &[x]);
    let k = t.u(0x8000_0000);
    let raised = t.v(Op::BitwiseOr, t.u32, &[x, k]);
    t.sel(negative, flipped, raised)
}

/// The minimum (`is_min` true) or maximum of two float words, on their order keys; a NaN gives
/// the other source, two give the canonical NaN (`_fminmax`).
fn fminmax(t: &mut Translator<'_>, x: u32, y: u32, is_min: u32) -> u32 {
    let xn = t.is_nan(x);
    let yn = t.is_nan(y);
    let kx = order_key(t, x);
    let ky = order_key(t, y);
    let below = t.b(Op::ULessThan, &[kx, ky]);
    let min = t.sel(below, x, y);
    let max = t.sel(below, y, x);
    let r = t.sel(is_min, min, max);
    let r = t.sel(yn, x, r);
    let nan = t.u(NAN);
    let other = t.sel(yn, nan, y);
    t.sel(xn, other, r)
}

/// FMNMX: the minimum when its predicate is true, else the maximum.
pub(super) fn fmnmx(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(ins, &["FTZ"])?;
    let [d, a, b, p] = unpack(ins.operands())?;
    let (x, y) = float_pair(t, &a, &b, &mods)?;
    let is_min = t.psrc(&p)?;
    let r = fminmax(t, x, y, is_min);
    t.dst(&d, r)
}

/// FSEL and SEL: one source or the other by a predicate.
pub(super) fn sel(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    mods(ins, &[])?;
    let [d, a, b, p] = unpack(ins.operands())?;
    let fp = ins.name == "FSEL";
    let c = t.psrc(&p)?;
    let x = t.src_with(&a, fp, false)?;
    let y = t.src_with(&b, fp, false)?;
    let r = t.sel(c, x, y);
    t.dst(&d, r)
}

/// The ordered and unordered float comparisons (`_FCMP`).
const FCMP: [&str; 12] = [
    "LT", "EQ", "LE", "GT", "NE", "GE", "LTU", "EQU", "LEU", "GTU", "NEU", "GEU",
];

/// The float comparison `name` of two float words, as a bool (`_fcompare`).
fn fcompare(t: &mut Translator<'_>, name: &str, x: u32, y: u32) -> Result<u32> {
    if FCMP.contains(&name) {
        // On the bits, as for FMNMX: +0 and -0 are equal, NaN is unordered.
        let kx = order_key(t, x);
        let ky = order_key(t, y);
        let either = t.v(Op::BitwiseOr, t.u32, &[x, y]);
        let k = t.u(0x7FFF_FFFF);
        let mag = t.v(Op::BitwiseAnd, t.u32, &[either, k]);
        let zero = t.u(0);
        let zeros = t.b(Op::IEqual, &[mag, zero]);
        let same = t.b(Op::IEqual, &[x, y]);
        let eq = t.b(Op::LogicalOr, &[same, zeros]);
        let below = t.b(Op::ULessThan, &[kx, ky]);
        let not_eq = t.b(Op::LogicalNot, &[eq]);
        let lt = t.b(Op::LogicalAnd, &[below, not_eq]);
        let above = t.b(Op::UGreaterThan, &[kx, ky]);
        let not_eq = t.b(Op::LogicalNot, &[eq]);
        let gt = t.b(Op::LogicalAnd, &[above, not_eq]);
        // Python builds every entry of its table before it picks one.
        let le = t.b(Op::LogicalOr, &[lt, eq]);
        let ne = t.b(Op::LogicalNot, &[eq]);
        let ge = t.b(Op::LogicalOr, &[gt, eq]);
        let r = match &name[..2] {
            "LT" => lt,
            "EQ" => eq,
            "LE" => le,
            "GT" => gt,
            "NE" => ne,
            _ => ge,
        };
        let x_nan = t.is_nan(x);
        let y_nan = t.is_nan(y);
        let unordered = t.b(Op::LogicalOr, &[x_nan, y_nan]);
        if name.ends_with('U') {
            return Ok(t.b(Op::LogicalOr, &[unordered, r]));
        }
        let ordered = t.b(Op::LogicalNot, &[unordered]);
        return Ok(t.b(Op::LogicalAnd, &[ordered, r]));
    }
    match name {
        "NUM" | "NAN" => {
            let x_nan = t.is_nan(x);
            let y_nan = t.is_nan(y);
            let unordered = t.b(Op::LogicalOr, &[x_nan, y_nan]);
            Ok(if name == "NUM" {
                t.b(Op::LogicalNot, &[unordered])
            } else {
                unordered
            })
        }
        "F" | "T" => Ok(t.m.boolean(name == "T")),
        _ => Err(Error::unsupported(format!("float comparison {name}"))),
    }
}

/// FSETP: a float comparison combined with a predicate, and its negation combined the same way.
pub(super) fn fsetp(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let [cmp_name, _, bop] = unpack(ins.mods())?;
    let mods = mods(ins, &[cmp_name, bop, "FTZ"])?;
    let [p0, p1, a, b, pin] = unpack(ins.operands())?;
    let (x, y) = float_pair(t, &a, &b, &mods)?;
    let c = fcompare(t, cmp_name, x, y)?;
    let q = t.psrc(&pin)?;
    let r = combine(t, bop, c, q)?;
    t.pdst(&p0, r)?;
    let not_c = t.b(Op::LogicalNot, &[c]);
    let r = combine(t, bop, not_c, q)?;
    t.pdst(&p1, r)
}

/// FSET.BF: a float comparison combined with a predicate, as 1.0 or 0.0.
pub(super) fn fset(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let [_, cmp_name, _, bop] = unpack(ins.mods())?;
    let mods = mods(ins, &["BF", cmp_name, bop, "FTZ"])?;
    let [d, a, b, pin] = unpack(ins.operands())?;
    let (x, y) = float_pair(t, &a, &b, &mods)?;
    let c = fcompare(t, cmp_name, x, y)?;
    let q = t.psrc(&pin)?;
    let r = combine(t, bop, c, q)?;
    let one = t.u(0x3F80_0000);
    let zero = t.u(0);
    let value = t.sel(r, one, zero);
    t.dst(&d, value)
}

// -- packed half precision ----------------------------------------------------------------------
//
// A register holds two f16 lanes: lane 0 in bits 0-15, lane 1 in bits 16-31. A source swizzle
// H0_H0 or H1_H1 feeds one half to both lanes. The lanes are widened to f32 exactly, so comparing
// and adding them in f32 gives the f16 result.

/// The two f16 lanes of a source as 16-bit values in u32, with negation and absolute value
/// applied (`_half_lanes`). `imm` is the second half of an immediate pair.
fn half_lanes(t: &mut Translator<'_>, op: &Operand, imm: Option<&Operand>) -> Result<[u32; 2]> {
    if op.kind == Kind::Himm {
        if imm.is_none_or(|imm| imm.value != op.value) {
            // The lane order of an immediate pair is unverified: no sample has different halves.
            return Err(Error::unsupported(
                "half immediate pair with different halves",
            ));
        }
        let h = t.u((op.value & 0xFFFF) as u32);
        return Ok([h, h]);
    }
    if !matches!(op.suffix, "" | ".H0_H0" | ".H1_H1") {
        return Err(Error::unsupported(format!(
            "half operand swizzle {}",
            op.suffix
        )));
    }
    let mut word = *op;
    word.suffix = "";
    word.neg = false;
    word.abs = false;
    let w = t.src(&word)?;
    let k = t.u(0xFFFF);
    let lo = t.v(Op::BitwiseAnd, t.u32, &[w, k]);
    let k = t.u(16);
    let hi = t.v(Op::ShiftRightLogical, t.u32, &[w, k]);
    let lanes = match op.suffix {
        "" => [lo, hi],
        ".H0_H0" => [lo, lo],
        _ => [hi, hi],
    };
    Ok(lanes.map(|mut h| {
        if op.abs {
            let k = t.u(0x7FFF);
            h = t.v(Op::BitwiseAnd, t.u32, &[h, k]);
        }
        if op.neg {
            let k = t.u(0x8000);
            h = t.v(Op::BitwiseXor, t.u32, &[h, k]);
        }
        h
    }))
}

/// f16 bits -> the f32 bits of the same value, exactly, subnormals, infinities and NaN included
/// (`_half_to_f32`).
fn half_to_f32(t: &mut Translator<'_>, h: u32) -> u32 {
    let k = t.u(0x8000);
    let s = t.v(Op::BitwiseAnd, t.u32, &[h, k]);
    let k = t.u(16);
    let sign = t.v(Op::ShiftLeftLogical, t.u32, &[s, k]);
    let k = t.u(10);
    let shifted = t.v(Op::ShiftRightLogical, t.u32, &[h, k]);
    let k = t.u(0x1F);
    let e = t.v(Op::BitwiseAnd, t.u32, &[shifted, k]);
    let k = t.u(0x3FF);
    let m = t.v(Op::BitwiseAnd, t.u32, &[h, k]);
    let k = t.u(13);
    let m13 = t.v(Op::ShiftLeftLogical, t.u32, &[m, k]);
    let k = t.u(112);
    let biased = t.v(Op::IAdd, t.u32, &[e, k]);
    let k = t.u(23);
    let exp = t.v(Op::ShiftLeftLogical, t.u32, &[biased, k]);
    let normal = t.v(Op::BitwiseOr, t.u32, &[exp, m13]);
    let k = t.u(0x7F80_0000);
    let special = t.v(Op::BitwiseOr, t.u32, &[k, m13]);
    let mf = t.v(Op::ConvertUToF, t.f32, &[m]);
    let k = t.m.f32(0x3380_0000); // m * 2^-24
    let scaled = t.fop(Op::FMul, &[mf, k]);
    let sub = t.as_u(scaled);
    let k = t.u(0);
    let e_zero = t.b(Op::IEqual, &[e, k]);
    let k = t.u(31);
    let e_max = t.b(Op::IEqual, &[e, k]);
    let big = t.sel(e_max, special, normal);
    let mag = t.sel(e_zero, sub, big);
    t.v(Op::BitwiseOr, t.u32, &[sign, mag])
}

/// Operands a, b (b may be an immediate pair) -> the f32 bits of lanes 0 and 1 of each
/// (`_half_sources`).
fn half_sources(t: &mut Translator<'_>, ops: &[Operand]) -> Result<([u32; 2], [u32; 2])> {
    let a = at(ops, 0)?;
    let b = at(ops, 1)?;
    let la = half_lanes(t, a, None)?;
    let lb = half_lanes(t, b, ops.get(2))?;
    let xa = la.map(|h| half_to_f32(t, h));
    let xb = lb.map(|h| half_to_f32(t, h));
    Ok((xa, xb))
}

/// HADD2.F32: the sum of lane 0 of two packed f16 sources, as an f32.
pub(super) fn hadd2(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mods = mods(ins, &["F32", "SAT"])?;
    if !mods.has("F32") {
        // A packed f16 result: the destination merge bits are not decoded yet.
        return Err(Error::unsupported("HADD2 with a packed half result"));
    }
    let ops = ins.operands();
    unpack_at_least(ops.len(), 1)?;
    let (d, srcs) = (&ops[0], &ops[1..]);
    let ([x, _], [y, _]) = half_sources(t, srcs)?;
    let xf = t.as_f(x);
    let yf = t.as_f(y);
    let s = t.fop(Op::FAdd, &[xf, yf]);
    let r = t.as_u(s);
    let r = if mods.has("SAT") { t.sat(r) } else { r };
    t.dst(d, r)
}

/// HSETP2: a float comparison of each lane of two packed f16 sources, combined with a predicate;
/// with H_AND, both lanes' results and together.
pub(super) fn hsetp2(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let all = ins.mods();
    let [cmp_name, _, bop] = unpack(&all[..all.len().min(3)])?;
    let mods = mods(ins, &[cmp_name, bop, "H_AND"])?;
    let ops = ins.operands();
    unpack_at_least(ops.len(), 3)?;
    let (p0, p1, srcs, pin) = (
        &ops[0],
        &ops[1],
        &ops[2..ops.len() - 1],
        &ops[ops.len() - 1],
    );
    let (xs, ys) = half_sources(t, srcs)?;
    let mut c0 = fcompare(t, cmp_name, xs[0], ys[0])?;
    let mut c1 = fcompare(t, cmp_name, xs[1], ys[1])?;
    let q = t.psrc(pin)?;
    if mods.has("H_AND") {
        let r = t.b(Op::LogicalAnd, &[c0, c1]);
        c0 = r;
        c1 = t.b(Op::LogicalNot, &[r]);
    }
    let r = combine(t, bop, c0, q)?;
    t.pdst(p0, r)?;
    let r = combine(t, bop, c1, q)?;
    t.pdst(p1, r)
}

// -- the multi-function unit, rounding and conversions --------------------------------------------

/// The GLSL.std.450 instruction of each MUFU function but RCP (`_MUFU`).
const MUFU: [(&str, u32); 6] = [
    ("RSQ", glsl::InverseSqrt),
    ("SQRT", glsl::Sqrt),
    ("EX2", glsl::Exp2),
    ("LG2", glsl::Log2),
    ("SIN", glsl::Sin),
    ("COS", glsl::Cos),
];

/// The float bits of 2 pi (`TWO_PI`).
const TWO_PI: u32 = 0x40C9_0FDB;

/// MUFU: the multi-function unit's reciprocal, square root, exponent, logarithm, sine and cosine,
/// on a flushed source with a flushed result. With logging on, each result goes to the status
/// buffer.
pub(super) fn mufu(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let func = *at(ins.mods(), 0)?;
    mods(ins, &[func])?;
    let ext = lookup(&MUFU, func);
    if ext.is_none() && func != "RCP" {
        return Err(Error::unsupported(format!("MUFU.{func}")));
    }
    let [d, a] = unpack(ins.operands())?;
    let raw = t.src_fp(&a)?;
    let flushed = t.ftz(raw);
    let x = t.as_f(flushed);
    let r = match ext {
        None => {
            let one = t.m.f32(0x3F80_0000);
            t.fop(Op::FDiv, &[one, x])
        }
        Some(ext) if func == "SIN" || func == "COS" => {
            // MUFU takes turns. Taking away whole turns first is exact, and keeps the angle within pi.
            let whole = t.m.ext(t.f32, glsl::RoundEven, &[x]);
            let turns = t.fop(Op::FSub, &[x, whole]);
            let k = t.m.f32(TWO_PI);
            let angle = t.fop(Op::FMul, &[turns, k]);
            t.m.ext(t.f32, ext, &[angle])
        }
        Some(ext) => t.m.ext(t.f32, ext, &[x]),
    };
    let bits = t.as_u(r);
    let out = t.ftz(bits);
    if t.log {
        log_mufu(t, ins.address, raw, out);
    }
    t.dst(&d, out)
}

/// Append the address, source and result of a MUFU to the status buffer's log, when it has room
/// (`_log_mufu`).
fn log_mufu(t: &mut Translator<'_>, address: u32, raw: u32, out: u32) {
    let word = t.status_word(1);
    let device = t.u(scope::Device);
    let sem = t.u(0);
    let one = t.u(1);
    let slot = t.v(Op::AtomicIAdd, t.u32, &[word, device, sem, one]);
    let length = t.v(Op::ArrayLength, t.u32, &[t.status, 0]);
    let k = t.u(3);
    let scaled = t.v(Op::IMul, t.u32, &[slot, k]);
    let k = t.u(STATUS_WORDS);
    let first = t.v(Op::IAdd, t.u32, &[scaled, k]);
    let k = t.u(2);
    let last = t.v(Op::IAdd, t.u32, &[first, k]);
    let fits = t.b(Op::ULessThan, &[last, length]);
    let after = t.if_(fits);
    let values = [t.u(address), raw, out];
    for (k, value) in (0..).zip(values) {
        let ptr = t.m.pointer(storage::StorageBuffer, t.u32);
        let zero = t.u(0);
        let k = t.u(k);
        let index = t.v(Op::IAdd, t.u32, &[first, k]);
        let at = t.v(Op::AccessChain, ptr, &[t.status, zero, index]);
        t.m.op(Op::Store, &[at, value]);
    }
    t.end_if(after);
}

/// The GLSL.std.450 instruction of each FRND mode (`_FRND`).
const FRND: [(&str, u32); 4] = [
    ("", glsl::RoundEven),
    ("FLOOR", glsl::Floor),
    ("CEIL", glsl::Ceil),
    ("TRUNC", glsl::Trunc),
];

/// `x` rounded to an integral value with `mode`, as float bits (`_round_integral`). Subnormal
/// inputs are handled on the bits, because some GPUs flush them even without FTZ.
fn round_integral(t: &mut Translator<'_>, x: u32, mode: &str) -> Result<u32> {
    let func = lookup(&FRND, mode).ok_or_else(|| Error::new("KeyError", str_repr(mode)))?;
    let xf = t.as_f(x);
    let rounded = t.m.ext(t.f32, func, &[xf]);
    let r = t.as_u(rounded);
    let k = t.u(0x8000_0000);
    let sign = t.v(Op::BitwiseAnd, t.u32, &[x, k]);
    let k = t.u(0x7F80_0000);
    let exp = t.v(Op::BitwiseAnd, t.u32, &[x, k]);
    let zero = t.u(0);
    let exp_zero = t.b(Op::IEqual, &[exp, zero]);
    let k = t.u(0x7F_FFFF);
    let mantissa = t.v(Op::BitwiseAnd, t.u32, &[x, k]);
    let zero = t.u(0);
    let has_mantissa = t.b(Op::INotEqual, &[mantissa, zero]);
    let subnormal = t.b(Op::LogicalAnd, &[exp_zero, has_mantissa]);
    let zero = t.u(0);
    let negative = t.b(Op::INotEqual, &[sign, zero]);
    let tiny = match mode {
        "FLOOR" => {
            let minus_one = t.u(0xBF80_0000);
            let zero = t.u(0);
            t.sel(negative, minus_one, zero)
        }
        "CEIL" => {
            let minus_zero = t.u(0x8000_0000);
            let one = t.u(0x3F80_0000);
            t.sel(negative, minus_zero, one)
        }
        _ => sign,
    };
    Ok(t.sel(subnormal, tiny, r))
}

/// FRND: a float rounded to an integral value, a NaN giving the canonical NaN.
pub(super) fn frnd(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let mode = *at(ins.mods(), 0)?;
    let mods = mods(ins, &[mode, "FTZ"])?;
    let [d, a] = unpack(ins.operands())?;
    let mut x = t.src_fp(&a)?;
    if mods.has("FTZ") {
        x = t.ftz(x);
    }
    let nan = t.is_nan(x);
    let k = t.u(NAN);
    let r = round_integral(t, x, mode)?;
    let value = t.sel(nan, k, r);
    t.dst(&d, value)
}

/// The range of each F2I result type, "" for S32 (`_INT_RANGE`).
const INT_RANGE: [(&str, (i64, i64)); 6] = [
    ("U8", (0, 0xFF)),
    ("S8", (-0x80, 0x7F)),
    ("U16", (0, 0xFFFF)),
    ("S16", (-0x8000, 0x7FFF)),
    ("U32", (0, 0xFFFF_FFFF)),
    ("", (-0x8000_0000, 0x7FFF_FFFF)),
];

/// The f32 bits of the integer `x` (`_f32_bits(float(x))`).
fn f32_bits(x: i64) -> u32 {
    (x as f64 as f32).to_bits()
}

/// F2I.NTZ: a float rounded with the instruction's mode, then converted to an integer, saturating
/// at the type's range; a NaN gives 0.
pub(super) fn f2i(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let [src_type, _, int_type, mode, _] = unpack(ins.mods())?;
    let Some((lo, hi)) = lookup(&INT_RANGE, int_type).filter(|_| src_type.is_empty()) else {
        let from = if src_type.is_empty() { "F32" } else { src_type };
        let to = if int_type.is_empty() { "S32" } else { int_type };
        return Err(Error::unsupported(format!("F2I from {from} to {to}")));
    };
    let mods = mods(ins, &["FTZ", int_type, mode, "NTZ"])?;
    if !mods.has("NTZ") {
        return Err(Error::unsupported("F2I without NTZ"));
    }
    let [d, a] = unpack(ins.operands())?;
    let mut x = t.src_fp(&a)?;
    if mods.has("FTZ") {
        x = t.ftz(x);
    }
    let rounded = round_integral(t, x, mode)?;
    let r = t.as_f(rounded);
    let is_signed = lo < 0;
    // Compare against powers of two, which are exact floats, then convert values that fit.
    let k = t.m.f32(f32_bits(hi + 1));
    let too_big = t.b(Op::FOrdGreaterThanEqual, &[r, k]);
    let k = t.m.f32(f32_bits(lo));
    let too_small = t.b(Op::FOrdLessThan, &[r, k]);
    let outside = t.b(Op::LogicalOr, &[too_big, too_small]);
    let zero = t.m.f32(0);
    let fits = t.sel_as(t.f32, outside, zero, r);
    let conv = if is_signed {
        let s = t.v(Op::ConvertFToS, t.i32, &[fits]);
        t.as_u(s)
    } else {
        t.v(Op::ConvertFToU, t.u32, &[fits])
    };
    let high = t.u(hi as u32);
    let low = t.u((lo & 0xFFFF_FFFF) as u32);
    let clamped = t.sel(too_small, low, conv);
    let out = t.sel(too_big, high, clamped);
    let nan = t.is_nan(x);
    let zero = t.u(0);
    let value = t.sel(nan, zero, out);
    t.dst(&d, value)
}

/// The size in bits and signedness of each integer source type (`_INT_SRC`).
const INT_SRC: [(&str, (u32, bool)); 6] = [
    ("U8", (8, false)),
    ("S8", (8, true)),
    ("U16", (16, false)),
    ("S16", (16, true)),
    ("U32", (32, false)),
    ("S32", (32, true)),
];

/// The integer word `x` converted to a float, signed or unsigned.
fn int_to_float(t: &mut Translator<'_>, x: u32, is_signed: bool) -> u32 {
    if is_signed {
        let s = t.v(Op::Bitcast, t.i32, &[x]);
        t.v(Op::ConvertSToF, t.f32, &[s])
    } else {
        t.v(Op::ConvertUToF, t.f32, &[x])
    }
}

/// I2FP.F32: an integer, of the low bits of the source, converted to a float.
pub(super) fn i2fp(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let [dst_type, src_type, rnd] = unpack(ins.mods())?;
    let Some((size, is_signed)) =
        lookup(&INT_SRC, src_type).filter(|_| dst_type == "F32" && rnd.is_empty())
    else {
        let rnd = if rnd.is_empty() {
            String::new()
        } else {
            format!(".{rnd}")
        };
        return Err(Error::unsupported(format!(
            "I2FP.{dst_type}.{src_type}{rnd}"
        )));
    };
    let [d, a] = unpack(ins.operands())?;
    let x = t.src(&a)?;
    let x = int_field(t, x, 0, size, is_signed);
    let f = int_to_float(t, x, is_signed);
    let bits = t.as_u(f);
    t.dst(&d, bits)
}

/// Python's `int(s)` of a decimal string, with its ValueError.
fn py_int(s: &str) -> Result<i64> {
    s.trim().parse().map_err(|_| {
        Error::new(
            "ValueError",
            format!("invalid literal for int() with base 10: {}", str_repr(s)),
        )
    })
}

/// I2F: an integer, of the byte or half of the source its suffix selects, converted to a float.
pub(super) fn i2f(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let [src_type] = unpack(ins.mods())?;
    let Some((size, is_signed)) = lookup(&INT_SRC, src_type) else {
        return Err(Error::unsupported(format!("I2F.{src_type}")));
    };
    let [d, a] = unpack(ins.operands())?;
    let sel = if a.suffix.is_empty() {
        0
    } else {
        py_int(a.suffix.get(2..).unwrap_or(""))?
    };
    // `sass.Operand(a.kind, a.value, a.bank, a.index, a.neg, a.abs)`: the source without its suffix.
    let mut plain = Operand::new(a.kind, a.value);
    plain.text = a.text;
    plain.bank = a.bank;
    plain.index = a.index;
    plain.neg = a.neg;
    plain.abs = a.abs;
    let x = t.src(&plain)?;
    let x = int_field(t, x, (sel * i64::from(size)) as u32, size, is_signed);
    let f = int_to_float(t, x, is_signed);
    let bits = t.as_u(f);
    t.dst(&d, bits)
}
