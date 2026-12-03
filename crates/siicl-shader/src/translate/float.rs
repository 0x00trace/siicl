//! The float rules (`translate.py` lines 1051-1477): float arithmetic, comparisons and
//! conversions, half-precision pairs and the multi-function unit.

use super::Translator;
use crate::sass::Instruction;
use crate::{Error, Result};

/// FFMA.
pub(super) fn ffma(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// FADD.
pub(super) fn fadd(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// FMUL.
pub(super) fn fmul(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// FMNMX.
pub(super) fn fmnmx(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// FSEL and SEL.
pub(super) fn sel(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// FSETP.
pub(super) fn fsetp(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// FSET.
pub(super) fn fset(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// HADD2.
pub(super) fn hadd2(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// HSETP2.
pub(super) fn hsetp2(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// MUFU.
pub(super) fn mufu(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// FRND.
pub(super) fn frnd(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// F2I.
pub(super) fn f2i(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// I2FP.
pub(super) fn i2fp(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// I2F.
pub(super) fn i2f(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}
