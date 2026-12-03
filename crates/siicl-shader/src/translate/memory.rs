//! The memory, surface, texture and warp rules (`translate.py` lines 1833-2293).

use super::Translator;
use crate::sass::Instruction;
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

/// LDS.
pub(super) fn lds(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// STS.
pub(super) fn sts(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// ATOMS.
pub(super) fn atoms(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// SUST.
pub(super) fn sust(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// SULD.
pub(super) fn suld(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// SURED.
pub(super) fn sured(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// SUATOM.
pub(super) fn suatom(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// TEX.
pub(super) fn tex(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// TLD.
pub(super) fn tld(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// TXD.
pub(super) fn txd(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// TXQ.
pub(super) fn txq(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// VOTE and VOTEU.
pub(super) fn vote(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// SHFL.
pub(super) fn shfl(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// FSWZADD.
pub(super) fn fswzadd(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}
