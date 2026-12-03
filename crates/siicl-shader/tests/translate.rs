//! Tests of the compute translation to SPIR-V (`tests/test_translate.py`), with synthetic programs.
//!
//! Every translation must pass spirv-val. `test_brx_goes_to_its_jump_table_targets` is not
//! ported: it runs the program on Python's interpreter, which this crate doesn't have.

mod common;

use std::collections::{BTreeMap, BTreeSet};

use common::{INFO, PT_NOT, assert_err, instructions, surface_atomics, validate, with};
use siicl_shader::nvshader::ComputeInfo;
use siicl_shader::sassasm::{Line, bra_self, exit, mov_imm, rel, s2r, store};
use siicl_shader::translate::{self, Binding, DEFAULT_STEP_LIMIT};

/// The 32-bit pattern of a float (`fbits`).
fn fbits(x: f64) -> u32 {
    (x as f32).to_bits()
}

const FLOATS: [f64; 22] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    2.5,
    -2.5,
    3.5,
    1e-40,
    -1e-40,
    3.4e38,
    -3.4e38,
    1e10,
    2147483648.0,
    -2147483648.0,
    4294967296.0,
    65535.5,
    70000.0,
    1.0 + 1.0 / 8388608.0, // 1 + 2**-23
    0.1,
    -0.3,
    7.9999995,
];

fn float_bits() -> Vec<u32> {
    let mut bits: Vec<u32> = FLOATS.iter().map(|&x| fbits(x)).collect();
    bits.extend([0x7F800000, 0xFF800000, 0x7FC00000, 0xFFFFFFFF, 0x00000001]);
    bits
}

const INTS: [u32; 16] = [
    0, 1, 2, 31, 32, 33, 64, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0xFFFFFFE0, 0x12345678,
    0x87654321, 5, 16, 40,
];

/// 32 pairs of words for c[0x3]: thread t reads words 2t and 2t + 1 (`pairs`).
fn pairs(values: &[u32]) -> Vec<u8> {
    let n = values.len();
    (0..32)
        .flat_map(|t| [values[t % n], values[(t * 7 + 3) % n]])
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// Each thread loads its pair of words from c[0x3] to R2 and R3 (`LOAD_PAIR`).
fn load_pair() -> Vec<Line> {
    vec![
        s2r(0, "SR_TID.X"),
        Line::new(
            "SHF.L.U32 R1, R0, 0x3, RZ",
            0x819,
            &[(16, 1), (24, 0), (32, 3), (64, 255), (73, 3)],
        ),
        Line::new(
            "LDC.64 R2, c[0x3][R1]",
            0xB82,
            &[(16, 2), (24, 1), (54, 3), (73, 5)],
        ),
    ]
}

/// Stores R4 to R16 to surfaces 1 to 13, then ends at line 31.
fn store_results(lines: &mut Vec<Line>) {
    lines.extend((4..17).map(|r| store(0, r, r - 3)));
    lines.push(exit());
    lines.push(bra_self(31));
}

fn float_program() -> Vec<Line> {
    let mut lines = load_pair();
    lines.extend([
        Line::new(
            "FADD.FTZ R4, R2, R3",
            0x221,
            &[(16, 4), (24, 2), (32, 3), (80, 1)],
        ),
        Line::new(
            "FMUL.FTZ.RZ R5, R2, R3",
            0x220,
            &[(16, 5), (24, 2), (32, 3), (78, 3), (80, 1), (84, 4)],
        ),
        Line::new(
            "FFMA.FTZ.SAT R6, R2, R3, R2",
            0x223,
            &[(16, 6), (24, 2), (32, 3), (64, 2), (77, 1), (80, 1)],
        ),
        Line::new(
            "FMNMX R7, R2, R3, PT",
            0x209,
            &[(16, 7), (24, 2), (32, 3), (87, 7)],
        ),
        Line::new(
            "FMNMX R8, R2, R3, !PT",
            0x209,
            &with(&[(16, 8), (24, 2), (32, 3)], &PT_NOT),
        ),
        Line::new(
            "FSETP.GTU.AND P0, PT, R2, R3, PT",
            0x20B,
            &[(24, 2), (32, 3), (76, 12), (81, 0), (84, 7), (87, 7)],
        ),
        Line::new(
            "FSEL R9, R2, R3, P0",
            0x208,
            &[(16, 9), (24, 2), (32, 3), (87, 0)],
        ),
        Line::new(
            "F2I.U32.TRUNC.NTZ R10, R2",
            0x305,
            &[(16, 10), (32, 2), (75, 2), (77, 1), (78, 3), (84, 2)],
        ),
        Line::new(
            "F2I.NTZ R11, R2",
            0x305,
            &[(16, 11), (32, 2), (72, 1), (75, 2), (77, 1), (84, 2)],
        ),
        Line::new("FRND.FLOOR R12, R2", 0x307, &[(16, 12), (32, 2), (78, 1)]),
        Line::new(
            "FADD.FTZ.RZ R13, R2, R3",
            0x221,
            &[(16, 13), (24, 2), (32, 3), (78, 3), (80, 1)],
        ),
        Line::new(
            "F2I.U16.TRUNC.NTZ R14, R3",
            0x305,
            &[(16, 14), (32, 3), (75, 1), (77, 1), (78, 3), (84, 2)],
        ),
        Line::new(
            "FMUL R15, R2, R3",
            0x220,
            &[(16, 15), (24, 2), (32, 3), (84, 4)],
        ),
        Line::new(
            "FFMA R16, R2, R3, -R3",
            0x223,
            &[(16, 16), (24, 2), (32, 3), (64, 3), (75, 1)],
        ),
    ]);
    store_results(&mut lines);
    lines
}

fn int_program() -> Vec<Line> {
    let mut lines = load_pair();
    lines.extend([
        Line::new(
            "IADD3 R4, P0, P1, R2, -R3, R2",
            0x210,
            &[
                (16, 4),
                (24, 2),
                (32, 3),
                (63, 1),
                (64, 2),
                (81, 0),
                (84, 1),
            ],
        ),
        Line::new("P2R R5, PR, RZ, 0x3", 0x803, &[(16, 5), (24, 255), (32, 3)]),
        Line::new(
            "SHF.R.S32.HI R6, RZ, R3, R2",
            0x219,
            &[
                (16, 6),
                (24, 255),
                (32, 3),
                (64, 2),
                (73, 2),
                (76, 1),
                (80, 1),
            ],
        ),
        Line::new(
            "SHF.L.W.U32.HI R7, R2, R3, R2",
            0x219,
            &[
                (16, 7),
                (24, 2),
                (32, 3),
                (64, 2),
                (73, 3),
                (75, 1),
                (80, 1),
            ],
        ),
        Line::new(
            "SGXT R8, R2, R3",
            0x21A,
            &[(16, 8), (24, 2), (32, 3), (73, 1)],
        ),
        Line::new(
            "PRMT R9, R2, 0x8b19, R3",
            0x816,
            &[(16, 9), (24, 2), (32, 0x8B19), (64, 3)],
        ),
        Line::new(
            "LEA.HI R10, R2, R3, R2, 0x5",
            0x211,
            &[
                (16, 10),
                (24, 2),
                (32, 3),
                (64, 2),
                (75, 5),
                (80, 1),
                (81, 7),
            ],
        ),
        Line::new(
            "IMNMX R11, R2, R3, PT",
            0x217,
            &[(16, 11), (24, 2), (32, 3), (73, 1), (87, 7)],
        ),
        Line::new(
            "ISETP.LT.AND P2, PT, R2, R3, PT",
            0x20C,
            &[
                (24, 2),
                (32, 3),
                (73, 1),
                (76, 1),
                (81, 2),
                (84, 7),
                (87, 7),
            ],
        ),
        Line::new(
            "P2R R12, PR, RZ, 0x4",
            0x803,
            &[(16, 12), (24, 255), (32, 4)],
        ),
        Line::new(
            "LOP3.LUT R13, R2, R3, R0, 0x96, !PT",
            0x212,
            &with(
                &[(16, 13), (24, 2), (32, 3), (64, 0), (72, 0x96), (81, 7)],
                &PT_NOT,
            ),
        ),
        Line::new(
            "IMAD.HI.U32 R14, R2, R3, RZ",
            0x227,
            &[(16, 14), (24, 2), (32, 3), (64, 255)],
        ),
        Line::new("FLO.U32 R15, R2", 0x300, &[(16, 15), (32, 2)]),
        Line::new(
            "IMAD R16, R2, R3, -R2",
            0x224,
            &[(16, 16), (24, 2), (32, 3), (64, 2), (73, 1), (75, 1)],
        ),
    ]);
    store_results(&mut lines);
    lines
}

fn shared_program() -> Vec<Line> {
    vec![
        s2r(0, "SR_TID.X"),
        Line::new(
            "STS [R0.X4], R0",
            0x388,
            &[(24, 0), (32, 0), (73, 4), (78, 1)],
        ),
        Line::new("BAR.SYNC 0x0", 0xB1D, &[]),
        Line::new(
            "IADD3 R1, -R0, 0x3f, RZ",
            0x810,
            &[
                (16, 1),
                (24, 0),
                (32, 0x3F),
                (64, 255),
                (72, 1),
                (81, 7),
                (84, 7),
            ],
        ),
        Line::new(
            "LDS R2, [R1.X4]",
            0x984,
            &[(16, 2), (24, 1), (73, 4), (78, 1)],
        ),
        store(0, 2, 1),
        exit(),
        bra_self(7),
    ]
}

const SHARED_INFO: ComputeInfo<'static> = ComputeInfo {
    local_size: [64, 1, 1],
    ..INFO
};

/// `test_translation_is_valid_spirv[name]`: translates with the MUFU log, as Python does.
fn translation_is_valid_spirv(lines: &[Line], info: &ComputeInfo) {
    let tr = translate::translate(&instructions(lines), info, DEFAULT_STEP_LIMIT, true).unwrap();
    validate(&tr.spirv);
}

#[test]
fn translation_is_valid_spirv_float() {
    // The constant buffer data (PROGRAMS' second item) only feeds Python's interpreter.
    assert_eq!(pairs(&float_bits()).len(), 256);
    translation_is_valid_spirv(&float_program(), &INFO);
}

#[test]
fn translation_is_valid_spirv_int() {
    assert_eq!(pairs(&INTS).len(), 256);
    translation_is_valid_spirv(&int_program(), &INFO);
}

#[test]
fn translation_is_valid_spirv_atomics() {
    translation_is_valid_spirv(&surface_atomics(), &INFO);
}

#[test]
fn translation_is_valid_spirv_shared() {
    translation_is_valid_spirv(&shared_program(), &SHARED_INFO);
}

#[test]
fn bindings() {
    let tr = translate::translate(
        &instructions(&float_program()),
        &INFO,
        DEFAULT_STEP_LIMIT,
        false,
    )
    .unwrap();
    assert_eq!(tr.bindings[0], Binding::new(0, "status"));
    assert_eq!(
        tr.bindings[1],
        Binding {
            bank: 3,
            ..Binding::new(1, "cbuf")
        }
    );
    let surfaces: Vec<&Binding> = tr.bindings.iter().filter(|b| b.kind == "surface").collect();
    let handles: Vec<(i64, i64)> = surfaces.iter().map(|b| b.handle).collect();
    assert_eq!(handles, (1..14).map(|k| (0, k)).collect::<Vec<_>>());
    let forms: BTreeSet<(&str, u32)> = surfaces.iter().map(|b| (b.dim, b.channels)).collect();
    assert_eq!(forms, BTreeSet::from([("1D", 4)]));
    let atomics: BTreeMap<_, _> = translate::surfaces(&instructions(&surface_atomics()))
        .unwrap()
        .into_iter()
        .collect();
    assert_eq!(
        atomics,
        BTreeMap::from([
            ((0, 1), ("1D", 4)),
            ((0, 2), ("1D", 1)),
            ((0, 3), ("1D", 1)),
        ])
    );
}

#[test]
fn untranslatable_instruction() {
    let lines = [
        Line::new(
            "LDG.E R4, [R2+0x10]",
            0x381,
            &[
                (16, 4),
                (24, 2),
                (40, 0x10),
                (72, 1),
                (73, 4),
                (81, 7),
                (84, 1),
            ],
        ),
        exit(),
        bra_self(2),
    ];
    assert_err(
        translate::translate(&instructions(&lines), &INFO, DEFAULT_STEP_LIMIT, false),
        "Unsupported",
        "0x0000 LDG.E R4, [R2+0x10]: no translation for LDG",
    );
}

#[test]
fn blocks_up_to_the_switch_limit() {
    // Each EXIT but the last ends a basic block. SPIR-V allows an OpSwitch 16,383 cases.
    let lines = vec![exit(); 16383];
    let tr = translate::translate(&instructions(&lines), &INFO, DEFAULT_STEP_LIMIT, false).unwrap();
    validate(&tr.spirv);
}

#[test]
fn too_many_blocks_for_one_switch() {
    let lines = vec![exit(); 16384];
    assert_err(
        translate::translate(&instructions(&lines), &INFO, DEFAULT_STEP_LIMIT, false),
        "Unsupported",
        "16384 basic blocks, more than one SPIR-V switch holds (16383)",
    );
}

/// A jump table as the compiler builds one: lanes take case tid % 4, whose address BRX reads from
/// constant buffer 1, the program's own constant data. Case 3 shares case 1's code, and the word
/// after the table is not an instruction's address. Each case leaves a different value.
fn brx_table() -> Vec<u8> {
    [0x50u32, 0x70, 0x90, 0x70, 0x1234567]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
}

fn brx_program() -> Vec<Line> {
    vec![
        s2r(0, "SR_TID.X"),
        Line::new(
            "LOP3.LUT R1, R0, 0x3, RZ, 0xc0, !PT",
            0x812,
            &with(
                &[(16, 1), (24, 0), (32, 3), (64, 255), (72, 0xC0), (81, 7)],
                &PT_NOT,
            ),
        ),
        Line::new(
            "SHF.L.U32 R1, R1, 0x2, RZ",
            0x819,
            &[(16, 1), (24, 1), (32, 2), (64, 255), (73, 3)],
        ),
        Line::new(
            "LDC R2, c[0x1][R1]",
            0xB82,
            &[(16, 2), (24, 1), (54, 1), (73, 4)],
        ),
        Line::new(
            "BRX R2 -0x50",
            0x949,
            &[(24, 2), (32, (-0x50i64 as u64) & ((1 << 50) - 1)), (87, 7)],
        ),
        mov_imm(4, 0x11),
        Line::new("BRA 0xa0", 0x947, &[(32, rel(6, 10)), (87, 7)]),
        mov_imm(4, 0x22),
        Line::new("BRA 0xa0", 0x947, &[(32, rel(8, 10)), (87, 7)]),
        mov_imm(4, 0x33),
        store(0, 4, 1),
        exit(),
        bra_self(12),
    ]
}

#[test]
fn brx_translation_is_valid_spirv() {
    let table = brx_table();
    let info = ComputeInfo {
        constants: &table,
        ..INFO
    };
    let tr = translate::translate(
        &instructions(&brx_program()),
        &info,
        DEFAULT_STEP_LIMIT,
        false,
    )
    .unwrap();
    validate(&tr.spirv);
}

#[test]
fn brx_needs_its_jump_table() {
    assert_err(
        translate::translate(
            &instructions(&brx_program()),
            &INFO,
            DEFAULT_STEP_LIMIT,
            false,
        ),
        "Unsupported",
        "BRX at 0x40: its jump table, constant buffer 1, is not known",
    );
}
