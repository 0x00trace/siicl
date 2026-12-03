//! Tests for the instruction decoder, with synthetic instruction words (a port of
//! `tests/test_sass.py`).
//!
//! Each case builds an instruction from named bit fields (no game data) and gives the text that
//! `nvdisasm --binary SM86` prints for it. When nvdisasm is installed, a further test checks that
//! it still prints exactly that text.

use std::path::{Path, PathBuf};
use std::process::Command;

use siicl_shader::sass::{self, Kind};

/// Scheduling bits for an independent instruction, as NVIDIA's compiler writes them.
const CTRL: u128 = 0x7E0;
/// Scheduling bits that nvdisasm accepts together with an operand-reuse flag.
const CTRL_REUSE: u128 = 0x00FF1;

/// One instruction: its fields and the text nvdisasm prints for it at `addr`.
struct Case {
    name: &'static str,
    opcode: u16,
    fields: &'static [(u32, u64)],
    text: &'static str,
    guard: u8,
    addr: u32,
    ctrl: u128,
}

impl Case {
    const fn new(
        name: &'static str,
        opcode: u16,
        fields: &'static [(u32, u64)],
        text: &'static str,
    ) -> Self {
        Case {
            name,
            opcode,
            fields,
            text,
            guard: 7,
            addr: 0,
            ctrl: CTRL,
        }
    }

    /// The instruction word, as its low and high 64 bits.
    fn words(&self) -> (u64, u64) {
        let mut w = u128::from(self.opcode) | u128::from(self.guard) << 12 | self.ctrl << 105;
        for &(bit, value) in self.fields {
            w |= u128::from(value) << bit;
        }
        (w as u64, (w >> 64) as u64)
    }
}

/// The words of an instruction with `fields` and no text to check.
fn words(opcode: u16, fields: &'static [(u32, u64)]) -> (u64, u64) {
    Case::new("x", opcode, fields, "").words()
}

#[rustfmt::skip]
const CASES: &[Case] = &[
    Case::new("FFMA registers", 0x223, &[(16, 1), (24, 2), (32, 3), (64, 4)], "FFMA R1, R2, R3, R4"),
    Case::new("FFMA modifiers", 0x223, &[(16, 1), (24, 2), (32, 3), (64, 4), (72, 1), (73, 1), (75, 1), (77, 1), (80, 1)], "FFMA.FTZ.SAT R1, -|R2|, R3, -R4"),
    Case { ctrl: CTRL_REUSE, ..Case::new("FFMA reuse", 0x223, &[(16, 1), (24, 2), (32, 3), (64, 4), (80, 1), (122, 1)], "FFMA.FTZ R1, R2.reuse, R3, R4") },
    Case::new("FFMA immediate C", 0x423, &[(16, 5), (24, 6), (32, 0x3F000000), (64, 7), (78, 3)], "FFMA.RZ R5, R6, R7, 0.5"),
    Case::new("FFMA cbuf C", 0x623, &[(16, 5), (24, 6), (38, 0x40), (54, 3), (63, 1), (64, 7)], "FFMA R5, R6, R7, -c[0x3][0x40]"),
    Case::new("FFMA immediate B", 0x823, &[(16, 1), (24, 2), (32, 0xC0200000), (64, 4), (74, 1), (80, 1)], "FFMA.FTZ R1, R2, -2.5, |R4|"),
    Case { ctrl: CTRL_REUSE, ..Case::new("FFMA reuse C", 0x823, &[(16, 1), (24, 2), (32, 0x40000000), (64, 4), (80, 1), (124, 1)], "FFMA.FTZ R1, R2, 2, R4.reuse") },
    Case::new("FFMA cbuf B", 0xA23, &[(16, 1), (24, 2), (38, 0x6C0), (54, 7), (64, 0xC), (75, 1)], "FFMA R1, R2, c[0x7][0x6c0], -R12"),
    Case::new("FFMA ureg B", 0xC23, &[(16, 1), (24, 2), (32, 5), (64, 3), (91, 1)], "FFMA R1, R2, UR5, R3"),
    Case::new("FMUL scale", 0x220, &[(16, 1), (24, 2), (32, 3), (80, 1), (84, 5)], "FMUL.FTZ.M2 R1, R2, R3"),
    Case::new("FMUL large immediate", 0x820, &[(16, 1), (24, 2), (32, 0x501502F9), (84, 4)], "FMUL R1, R2, 1.00000000000000000000e+10"),
    Case::new("FMUL small immediate", 0x820, &[(16, 1), (24, 2), (32, 0x358637BD), (84, 4)], "FMUL R1, R2, 9.9999999747524270788e-07"),
    Case::new("FMUL infinity", 0x820, &[(16, 1), (24, 2), (32, 0x7F800000), (84, 4)], "FMUL R1, R2, +INF"),
    Case::new("FADD register", 0x221, &[(16, 1), (24, 2), (32, 3), (63, 1), (73, 1)], "FADD R1, |R2|, -R3"),
    Case::new("FADD immediate", 0x421, &[(16, 1), (24, 2), (32, 0xC0C00000), (80, 1)], "FADD.FTZ R1, R2, -6"),
    Case::new("FADD cbuf", 0x621, &[(16, 1), (24, 2), (38, 0x604), (54, 7), (77, 1)], "FADD.SAT R1, R2, c[0x7][0x604]"),
    Case::new("FMNMX", 0x209, &[(16, 1), (24, 2), (32, 3), (80, 1), (87, 7), (90, 1)], "FMNMX.FTZ R1, R2, R3, !PT"),
    Case::new("FSEL", 0x208, &[(16, 1), (24, 2), (32, 0xFF), (87, 2)], "FSEL R1, R2, RZ, P2"),
    Case::new("FSETP", 0x80B, &[(24, 2), (32, 0x3F000000), (74, 1), (76, 0xE), (80, 1), (81, 1), (84, 7), (87, 3), (90, 1)], "FSETP.GEU.FTZ.OR P1, PT, R2, 0.5, !P3"),
    Case::new("MUFU", 0x308, &[(16, 1), (32, 2), (62, 1), (74, 5)], "MUFU.RSQ R1, |R2|"),
    Case::new("FRND", 0x307, &[(16, 1), (32, 2), (75, 2), (78, 2), (84, 2)], "FRND.CEIL R1, R2"),
    Case::new("F2I unsigned", 0x305, &[(16, 1), (32, 2), (72, 0), (75, 2), (77, 1), (78, 3), (80, 1), (84, 2)], "F2I.FTZ.U32.TRUNC.NTZ R1, R2"),
    Case::new("F2I byte", 0x305, &[(16, 1), (32, 2), (72, 0), (78, 3), (80, 1), (84, 2)], "F2I.FTZ.U8.TRUNC R1, R2"),
    Case::new("F2I signed", 0x305, &[(16, 1), (32, 2), (72, 1), (84, 2)], "F2I.S8 R1, R2"),
    Case::new("I2FP", 0x245, &[(16, 1), (32, 2), (74, 1), (76, 1), (84, 2)], "I2FP.F32.S32 R1, R2"),
    Case::new("MOV register", 0x202, &[(16, 1), (32, 2), (72, 0xF)], "MOV R1, R2"),
    Case::new("MOV immediate", 0x802, &[(16, 1), (32, 0x3F800000), (72, 0xF)], "MOV R1, 0x3f800000"),
    Case::new("MOV cbuf", 0xA02, &[(16, 1), (38, 0x208), (54, 2), (72, 0xF)], "MOV R1, c[0x2][0x208]"),
    Case::new("LDC indexed", 0xB82, &[(16, 2), (24, 4), (38, 0x30), (54, 1), (73, 5)], "LDC.64 R2, c[0x1][R4+0x30]"),
    Case::new("ULDC", 0xAB9, &[(16, 4), (24, 0x3F), (38, 0x14C), (54, 6), (73, 4)], "ULDC UR4, c[0x6][0x14c]"),
    Case::new("IPA", 0x326, &[(16, 1), (32, 0xFF), (64, 0x1F), (81, 7), (87, 7)], "IPA.PASS R1, a[0x7c]"),
    Case::new("IPA offset", 0x326, &[(16, 1), (32, 2), (64, 0x20), (76, 2), (78, 1), (81, 1), (87, 7)], "IPA.CONSTANT.OFFSET R1, a[0x80], R2, P1"),
    Case::new("ALD", 0x321, &[(16, 4), (24, 0xFF), (32, 0xFF), (40, 0x80), (74, 1)], "ALD.64 R4, a[0x80]"),
    Case::new("AST", 0x322, &[(24, 0xFF), (32, 0x10), (40, 0xC8), (64, 0xFF)], "AST a[0xc8], R16"),
    Case::new("AST vertex", 0x322, &[(24, 0xFF), (32, 0x10), (40, 0xC8), (64, 3)], "AST a[0xc8], R16, R3"),
    Case { addr: 0x10, ..Case::new("BRA", 0x947, &[(32, 0x20), (87, 7)], "BRA 0x40") },
    Case { guard: 1, addr: 0x100, ..Case::new("BRA predicate", 0x947, &[(32, 0x40), (87, 2), (90, 1)], "@P1 BRA !P2, 0x150") },
    Case { addr: 0x20, ..Case::new("BSSY", 0x945, &[(16, 0), (32, 0x60), (87, 7)], "BSSY B0, 0x90") },
    Case::new("BSYNC", 0x941, &[(16, 1), (87, 7)], "BSYNC B1"),
    Case::new("EXIT", 0x94D, &[(87, 7)], "EXIT"),
    Case::new("NOP", 0x918, &[], "NOP"),
    Case { guard: 1, ..Case::new("KILL", 0x95B, &[(87, 7)], "@P1 KILL") },
    Case::new("IADD3", 0x210, &[(16, 1), (24, 2), (32, 3), (64, 4), (72, 1), (75, 1), (77, 7), (80, 1), (81, 7), (84, 7), (87, 7), (90, 1)], "IADD3 R1, -R2, R3, -R4"),
    Case::new("IADD3 carry", 0xA10, &[(16, 1), (24, 2), (38, 0x60), (54, 0), (64, 0xFF), (77, 7), (80, 1), (81, 1), (84, 7), (87, 7), (90, 1)], "IADD3 R1, P1, R2, c[0x0][0x60], RZ"),
    Case::new("IADD3.X", 0xA10, &[(16, 1), (24, 0xFF), (38, 0x64), (54, 0), (64, 0xFF), (74, 1), (77, 7), (80, 1), (81, 7), (84, 7), (87, 1)], "IADD3.X R1, RZ, c[0x0][0x64], RZ, P1, !PT"),
    Case::new("IMAD", 0x224, &[(16, 1), (24, 2), (32, 3), (64, 4), (73, 1), (81, 7), (87, 7), (90, 1)], "IMAD R1, R2, R3, R4"),
    Case::new("IMAD.MOV", 0x224, &[(16, 1), (24, 0xFF), (32, 0xFF), (64, 5), (81, 7), (87, 7), (90, 1)], "IMAD.MOV.U32 R1, RZ, RZ, R5"),
    Case::new("IMAD.SHL", 0x824, &[(16, 1), (24, 2), (32, 0x10), (64, 0xFF), (81, 7), (87, 7), (90, 1)], "IMAD.SHL.U32 R1, R2, 0x10, RZ"),
    Case::new("IMAD.IADD", 0x824, &[(16, 1), (24, 2), (32, 1), (64, 3), (73, 1), (81, 7), (87, 7), (90, 1)], "IMAD.IADD R1, R2, 0x1, R3"),
    Case::new("IMAD signed immediate", 0x824, &[(16, 1), (24, 2), (32, 0xFFFFFFEF), (64, 3), (73, 1), (81, 7), (87, 7), (90, 1)], "IMAD R1, R2, -0x11, R3"),
    Case::new("IMAD.HI", 0x827, &[(16, 1), (24, 2), (32, 0xCCCCCCCD), (64, 0xFF), (81, 7), (87, 7), (90, 1)], "IMAD.HI.U32 R1, R2, -0x33333333, RZ"),
    Case::new("LEA", 0x211, &[(16, 1), (24, 2), (32, 3), (64, 0xFF), (75, 3), (81, 7), (87, 7), (90, 1)], "LEA R1, R2, R3, 0x3"),
    Case::new("LEA.HI", 0x811, &[(16, 1), (24, 2), (32, 4), (64, 0xFF), (75, 4), (80, 1), (81, 7), (87, 7), (90, 1)], "LEA.HI R1, R2, 0x4, RZ, 0x4"),
    Case::new("LOP3", 0x812, &[(16, 1), (24, 2), (32, 0x10000), (64, 3), (72, 0xE2), (81, 7), (87, 7), (90, 1)], "LOP3.LUT R1, R2, 0x10000, R3, 0xe2, !PT"),
    Case::new("LOP3 predicate out", 0x212, &[(16, 0xFF), (24, 2), (32, 3), (64, 0xFF), (72, 0xC0), (81, 1), (87, 7), (90, 1)], "LOP3.LUT P1, RZ, R2, R3, RZ, 0xc0, !PT"),
    Case::new("PLOP3", 0x81C, &[(64, 0), (68, 7), (72, 0x15), (77, 1), (81, 0), (84, 7), (87, 0)], "PLOP3.LUT P0, PT, P0, P1, PT, 0xa8, 0x0"),
    Case::new("SHF.R", 0x819, &[(16, 1), (24, 0xFF), (32, 0x10), (64, 2), (73, 1), (74, 1), (76, 1), (80, 1)], "SHF.R.U32.HI R1, RZ, 0x10, R2"),
    Case::new("SHF.L.W", 0x219, &[(16, 1), (24, 2), (32, 3), (64, 0xFF), (73, 1), (74, 1), (75, 1)], "SHF.L.W.U32 R1, R2, R3, RZ"),
    Case::new("SGXT", 0x81A, &[(16, 1), (24, 2), (32, 3)], "SGXT.U32 R1, R2, 0x3"),
    Case::new("SEL", 0x807, &[(16, 1), (24, 0xFF), (32, 1), (87, 1)], "SEL R1, RZ, 0x1, P1"),
    Case::new("IMNMX", 0x817, &[(16, 1), (24, 2), (32, 3), (87, 7)], "IMNMX.U32 R1, R2, 0x3, PT"),
    Case::new("PRMT", 0x816, &[(16, 1), (24, 2), (32, 0x7610), (64, 0xFF)], "PRMT R1, R2, 0x7610, RZ"),
    Case::new("ISETP unsigned", 0x20C, &[(24, 2), (32, 0xFF), (76, 5), (81, 0), (84, 7), (87, 7)], "ISETP.NE.U32.AND P0, PT, R2, RZ, PT"),
    Case::new("ISETP signed immediate", 0x80C, &[(24, 5), (32, 0xFFFFFFFE), (73, 1), (76, 6), (81, 0), (84, 7), (87, 7)], "ISETP.GE.AND P0, PT, R5, -0x2, PT"),
    Case::new("UISETP", 0x88C, &[(24, 4), (32, 7), (73, 1), (76, 6), (81, 0), (84, 7), (87, 7), (91, 1)], "UISETP.GE.AND UP0, UPT, UR4, 0x7, UPT"),
    Case::new("IABS", 0x213, &[(16, 1), (32, 2)], "IABS R1, R2"),
    Case::new("POPC", 0x309, &[(16, 1), (32, 2)], "POPC R1, R2"),
    Case::new("FLO", 0x300, &[(16, 1), (32, 2), (81, 7)], "FLO.U32 R1, R2"),
    Case::new("BREV", 0x301, &[(16, 1), (32, 2)], "BREV R1, R2"),
    Case::new("UMOV", 0x882, &[(16, 4), (32, 1)], "UMOV UR4, 0x1"),
    Case::new("UIADD3", 0x890, &[(16, 4), (24, 4), (32, 0xFFFFFFFD), (64, 0x3F), (77, 7), (80, 1), (81, 7), (84, 7), (87, 7), (90, 1), (91, 1)], "UIADD3 UR4, UR4, -0x3, URZ"),
    Case::new("UIMAD", 0x8A4, &[(16, 4), (24, 6), (32, 3), (64, 7), (73, 1), (91, 1)], "UIMAD UR4, UR6, 0x3, UR7"),
    Case::new("S2R", 0x919, &[(16, 3), (72, 0x21)], "S2R R3, SR_TID.X"),
    Case::new("CS2R", 0x805, &[(16, 4), (72, 0xFF), (80, 1)], "CS2R R4, SRZ"),
    Case::new("P2R", 0x803, &[(16, 1), (24, 0xFF), (32, 0x40)], "P2R R1, PR, RZ, 0x40"),
    Case::new("R2P", 0x804, &[(24, 0x11), (32, 3)], "R2P PR, R17, 0x3"),
    Case::new("DEPBAR", 0x91A, &[(38, 3), (44, 5), (47, 1)], "DEPBAR.LE SB5, 0x3"),
    Case::new("BAR", 0xB1D, &[], "BAR.SYNC 0x0"),
    Case::new("BRX", 0x949, &[(24, 0), (32, 0xFFFFFA00), (64, 0x3FFFF), (87, 7)], "BRX R0 -0x600"),
    Case::new("BRX predicate", 0x949, &[(24, 0), (32, 0xFFFFFA00), (64, 0x3FFFF), (87, 0)], "BRX P0, R0 -0x600"),
    Case { addr: 0x1F30, ..Case::new("CALL", 0x944, &[(32, 0x10), (86, 1), (87, 7)], "CALL.REL.NOINC 0x1f50") },
    Case { addr: 0xDC0, ..Case::new("RET", 0x950, &[(24, 0xC), (32, 0xFFFFF230), (64, 0x3FFFF), (86, 1), (87, 7)], "RET.REL.NODEC R12 0x0") },
    Case { guard: 0, ..Case::new("BREAK", 0x942, &[(16, 5), (87, 7)], "@P0 BREAK B5") },
    Case::new("WARPSYNC", 0x948, &[(32, 0xFFFFFFFF), (87, 7)], "WARPSYNC 0xffffffff"),
    Case::new("HADD2 to F32", 0x230, &[(16, 1), (24, 0xFF), (32, 2), (60, 3), (72, 1), (78, 1)], "HADD2.F32 R1, -RZ, R2.H1_H1"),
    Case::new("HMUL2", 0x232, &[(16, 1), (24, 2), (32, 3), (74, 2)], "HMUL2 R1, R2.H0_H0, R3"),
    Case::new("HFMA2", 0x231, &[(16, 1), (24, 2), (32, 3), (60, 2), (64, 4), (72, 1)], "HFMA2 R1, -R2, R3.H0_H0, R4"),
    Case::new("F2FP", 0x23E, &[(16, 1), (24, 0xFF), (32, 3)], "F2FP.PACK_AB R1, RZ, R3"),
    Case::new("I2F byte", 0x306, &[(16, 1), (32, 2), (60, 2), (76, 1)], "I2F.U8 R1, R2.B2"),
    Case::new("SHFL immediates", 0xF89, &[(16, 1), (24, 2), (40, 0x1F), (53, 1), (58, 3), (81, 7)], "SHFL.BFLY PT, R1, R2, 0x1, 0x1f"),
    Case::new("SHFL register lane", 0x589, &[(16, 1), (24, 2), (32, 3), (40, 0x1F), (81, 7)], "SHFL.IDX PT, R1, R2, R3, 0x1f"),
    Case::new("FSWZADD", 0x822, &[(16, 1), (24, 2), (32, 0x66), (64, 3)], "FSWZADD R1, R2, R3, PNNPPNNP"),
    Case::new("TEX", 0xB60, &[(16, 6), (24, 4), (32, 5), (40, 8), (54, 2), (60, 1), (61, 1), (64, 4), (72, 0xF), (81, 7), (84, 1)], "TEX.SCR R4, R6, R4, R5, 0x2, 0x8, 2D"),
    Case::new("TEX level zero", 0xB60, &[(16, 2), (24, 0xB), (32, 0xC), (40, 8), (54, 2), (60, 1), (61, 1), (64, 0xFF), (72, 1), (81, 7), (84, 1), (87, 1), (90, 1)], "TEX.SCR.LZ.NODEP RZ, R2, R11, R12, 0x2, 0x8, 2D, 0x1"),
    Case::new("TLD", 0xB66, &[(16, 7), (24, 8), (32, 0xF), (40, 0xA), (54, 0), (60, 1), (61, 5), (64, 0xFF), (72, 1), (81, 7), (84, 1), (87, 1)], "TLD.SCR.LZ RZ, R7, R8, R15, 0x0, 0xa, ARRAY_2D, 0x1"),
    Case::new("TLD4", 0xB63, &[(16, 0x24), (24, 0), (32, 1), (40, 8), (54, 0), (60, 1), (61, 1), (64, 0x22), (72, 0xF), (76, 1), (81, 7), (84, 1), (87, 1)], "TLD4.SCR.G.AOFFI R34, R36, R0, R1, 0x0, 0x8, 2D"),
    Case::new("TXQ", 0xB6F, &[(16, 0), (24, 4), (40, 0x1C), (54, 2), (64, 0xFF), (72, 3), (81, 7), (84, 1)], "TXQ RZ, R0, R4, TEX_HEADER_DIMENSION, 0x2, 0x1c, 0x3"),
    Case::new("LDS", 0x984, &[(16, 8), (24, 0), (40, 0x1400), (73, 6), (78, 3)], "LDS.128 R8, [R0.X16+0x1400]"),
    Case::new("STS", 0x388, &[(24, 1), (32, 2), (40, 4), (73, 4)], "STS [R1+0x4], R2"),
    Case::new("LDG", 0x381, &[(16, 4), (24, 6), (40, 0x10), (72, 1), (73, 4), (76, 8), (81, 7), (84, 1)], "LDG.E.CONSTANT R4, [R6+0x10]"),
    Case::new("STG", 0x386, &[(24, 2), (32, 3), (72, 1), (73, 4), (76, 0xA), (84, 1)], "STG.E.STRONG.SM [R2], R3"),
    Case::new("LDL", 0x983, &[(16, 1), (24, 0xFF), (40, 0xC), (73, 4), (84, 3)], "LDL.LU R1, [0xc]"),
    Case::new("STL", 0x387, &[(24, 0xFF), (32, 5), (73, 4), (84, 1)], "STL [RZ], R5"),
    Case::new("ATOMS", 0x38C, &[(16, 1), (24, 2), (32, 3)], "ATOMS.ADD R1, [R2], R3"),
    Case::new("RED", 0x98E, &[(24, 2), (32, 1), (64, 0x3F), (72, 1), (73, 0), (76, 0xE), (84, 1), (87, 0)], "RED.E.ADD.STRONG.GPU [R2], R1"),
    Case::new("RED F16x2", 0x98E, &[(24, 2), (32, 1), (64, 0x3F), (72, 1), (73, 4), (76, 0xE), (84, 1), (87, 0)], "RED.E.ADD.F16x2.RN.STRONG.GPU [R2], R1"),
];

#[test]
fn decodes_like_nvdisasm() {
    let mut failures = Vec::new();
    for case in CASES {
        let (lo, hi) = case.words();
        let got = match sass::decode(lo, hi, case.addr) {
            Ok(ins) => ins.text(),
            Err(err) => err.described(),
        };
        if got != case.text {
            failures.push(format!("{}: {got:?}, not {:?}", case.name, case.text));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} cases:\n{}",
        failures.len(),
        CASES.len(),
        failures.join("\n")
    );
}

/// The nvdisasm to check against: `$SIICL_NVDISASM`, or the first of `nvdisasm` on the PATH and
/// `/opt/cuda/bin/nvdisasm`, as `siicl.nvshader.find_nvdisasm` looks.
fn find_nvdisasm() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("SIICL_NVDISASM").filter(|p| !p.is_empty()) {
        return Some(path.into());
    }
    let on_path = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .flat_map(|dir| [dir.join("nvdisasm"), dir.join("nvdisasm.exe")])
            .find(|p| p.is_file())
    });
    on_path
        .or_else(|| Some(Path::new("/opt/cuda/bin/nvdisasm").to_path_buf()).filter(|p| p.is_file()))
}

#[test]
fn expected_text_is_what_nvdisasm_prints() {
    let Some(nvdisasm) = find_nvdisasm() else {
        eprintln!("skipped: nvdisasm (cuda) is not installed");
        return;
    };
    let (nop_lo, nop_hi) = words(0x918, &[]);
    let path = std::env::temp_dir().join(format!("siicl-sass-test-{}.bin", std::process::id()));
    let mut failures = Vec::new();
    for case in CASES {
        let mut code = Vec::new();
        for _ in 0..case.addr / 16 {
            code.extend_from_slice(&nop_lo.to_le_bytes());
            code.extend_from_slice(&nop_hi.to_le_bytes());
        }
        let (lo, hi) = case.words();
        code.extend_from_slice(&lo.to_le_bytes());
        code.extend_from_slice(&hi.to_le_bytes());
        std::fs::write(&path, &code).unwrap();
        let out = Command::new(&nvdisasm)
            .args(["--binary", "SM86"])
            .arg(&path)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let marker = format!("/*{:04x}*/", case.addr);
        let line = stdout.lines().find(|ln| ln.contains(&marker));
        let got = line
            .and_then(|ln| ln.split_once("*/"))
            .map(|(_, rest)| rest.trim().trim_end_matches(';').trim_end());
        if got != Some(case.text) {
            failures.push(format!("{}: {got:?}, not {:?}", case.name, case.text));
        }
    }
    let _ = std::fs::remove_file(&path);
    assert!(
        failures.is_empty(),
        "{} of {} cases:\n{}",
        failures.len(),
        CASES.len(),
        failures.join("\n")
    );
}

#[test]
fn unknown_opcode_is_an_error() {
    let err = sass::decode(0xFFF, 0, 0).unwrap_err();
    assert_eq!(err.type_name, "UnknownInstruction");
}

#[test]
fn operands_are_structured() {
    let (lo, hi) = words(
        0x223,
        &[(16, 1), (24, 2), (32, 3), (64, 4), (72, 1), (80, 1)],
    );
    let ins = sass::decode(lo, hi, 0).unwrap();
    assert!(ins.name == "FFMA" && ins.mods().contains(&"FTZ"));
    let [dst, a, b, c] = ins.operands() else {
        panic!("{:?}", ins.operands())
    };
    assert_eq!((dst.kind, dst.value), (Kind::Reg, 1));
    assert!(a.neg && a.value == 2);
    assert_eq!((b.value, c.value), (3, 4));
}

#[test]
fn unprinted_operands_keep_their_place() {
    // IADD3 with both carry predicates PT: nvdisasm prints neither, but they keep their slots
    let (lo, hi) = words(
        0x210,
        &[
            (16, 1),
            (24, 2),
            (32, 3),
            (64, 4),
            (81, 7),
            (84, 1),
            (87, 7),
        ],
    );
    let ins = sass::decode(lo, hi, 0).unwrap();
    assert_eq!(ins.text(), "IADD3 R1, P1, R2, R3, R4");
    let [_dst, p0, p1, _a, _b, _c] = ins.operands() else {
        panic!("{:?}", ins.operands())
    };
    assert!(p0.hidden && (p0.kind, p0.value) == (Kind::Pred, 7));
    assert!(!p1.hidden && p1.value == 1);
    // BRA without a predicate still has one, hidden
    let (lo, hi) = words(0x947, &[(32, 0x20), (87, 7)]);
    let ins = sass::decode(lo, hi, 0).unwrap();
    let [p, target] = ins.operands() else {
        panic!("{:?}", ins.operands())
    };
    assert!(p.hidden && (target.kind, target.value) == (Kind::Label, 0x30));
}

#[test]
fn addresses_are_structured() {
    let (lo, hi) = words(0x984, &[(16, 8), (24, 3), (40, 0x1400), (73, 6), (78, 3)]);
    let ins = sass::decode(lo, hi, 0).unwrap();
    assert_eq!(ins.text(), "LDS.128 R8, [R3.X16+0x1400]");
    let addr = ins.operands()[1];
    assert_eq!(
        (
            addr.kind,
            addr.value,
            addr.scale,
            addr.index.map(|r| r.value)
        ),
        (Kind::Addr, 0x1400, 16, Some(3))
    );
    let (lo, hi) = words(0x430, &[(16, 1), (24, 2), (32, 0x3C00), (48, 0xC000)]);
    let ins = sass::decode(lo, hi, 0).unwrap();
    let kinds: Vec<_> = ins.operands()[2..]
        .iter()
        .map(|op| (op.kind, op.value))
        .collect();
    assert_eq!(kinds, [(Kind::Himm, 0xC000), (Kind::Himm, 0x3C00)]);
    assert_eq!(ins.text(), "HADD2 R1, R2, -2, 1");
}
