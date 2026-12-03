//! The integer and data movement rules (`translate.py` lines 1478-1832): moves, attribute and
//! constant loads, special registers, integer arithmetic, logic, shifts and comparisons.

use super::Translator;
use crate::sass::Instruction;
use crate::{Error, Result};

/// MOV and UMOV.
pub(super) fn mov(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// ALD.
pub(super) fn ald(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// AST.
pub(super) fn ast(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// IPA.
pub(super) fn ipa(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// LDC and ULDC.
pub(super) fn ldc(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// S2R.
pub(super) fn s2r(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// CS2R.
pub(super) fn cs2r(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// P2R.
pub(super) fn p2r(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// R2P.
pub(super) fn r2p(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// IADD3 and UIADD3.
pub(super) fn iadd3(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// IMAD and UIMAD.
pub(super) fn imad(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// LEA and ULEA.
pub(super) fn lea(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// LOP3 and ULOP3.
pub(super) fn lop3(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// PLOP3.
pub(super) fn plop3(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// SHF and USHF.
pub(super) fn shf(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// SGXT.
pub(super) fn sgxt(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// IMNMX.
pub(super) fn imnmx(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// PRMT.
pub(super) fn prmt(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// ISETP and UISETP.
pub(super) fn isetp(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// IABS.
pub(super) fn iabs(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// POPC and UPOPC.
pub(super) fn popc(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// BREV and UBREV.
pub(super) fn brev(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}

/// FLO and UFLO.
pub(super) fn flo(t: &mut Translator<'_>, ins: &Instruction) -> Result<()> {
    let _ = t;
    Err(Error::unsupported(format!("not ported yet: {}", ins.name)))
}
