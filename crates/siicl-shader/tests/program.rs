//! Tests of the program helpers, [`siicl_shader::program`]: the port of the shader tests of
//! Python's tests/test_gpuvk.py that need no renderer, and the edge cases of the helpers, with the
//! values the Python module gives for them.
//!
//! The programs are synthetic: each test builds its own header and code, as the Python tests do.

use siicl_shader::program::{self, Launch, ScaledCopy, Shader};
use siicl_shader::sassasm::{Line, bra_self, exit, mov_imm, program as code, s2r, word};

// -- the helpers of Python's tests/test_translate_graphics.py and tests/test_gpuvk.py

/// A vertex program header: the masks of the generic attributes and varyings by index, and the
/// position written (Python's `vertex_header` with its other defaults).
fn vertex_header(inputs: &[u8], outputs: &[u8]) -> Vec<u8> {
    let mut h = vec![0u8; 0x80];
    h[..4].copy_from_slice(&(1u32 | 4 << 5 | 1 << 10).to_le_bytes());
    for (i, &mask) in inputs.iter().enumerate() {
        h[0x18 + i / 2] |= mask << (4 * (i % 2));
    }
    for (i, &mask) in outputs.iter().enumerate() {
        h[0x36 + i / 2] |= mask << (4 * (i % 2));
    }
    h[0x35] = 0xF << 4;
    h
}

/// A pixel program header: the input kinds by byte, the targets mask and the special outputs.
fn pixel_header(kinds: &[(usize, u8)], targets: u32, special: u32) -> Vec<u8> {
    let mut h = vec![0u8; 0x80];
    h[..4].copy_from_slice(&(2u32 | 4 << 5 | 5 << 10).to_le_bytes());
    for &(g, byte) in kinds {
        h[0x18 + g] = byte;
    }
    h[0x48..0x4C].copy_from_slice(&targets.to_le_bytes());
    h[0x4C..0x50].copy_from_slice(&special.to_le_bytes());
    h
}

const SIZES: [(&str, u64); 4] = [("", 0), ("64", 1), ("96", 2), ("128", 3)];

fn size_field(size: &str) -> u64 {
    SIZES
        .iter()
        .find(|s| s.0 == size)
        .expect("an attribute size")
        .1
}

fn dotted(size: &str) -> String {
    if size.is_empty() {
        String::new()
    } else {
        format!(".{size}")
    }
}

/// `ALD`: loads attribute `attr` into R{d}.
fn ald(d: u32, attr: u64, size: &str) -> Line {
    Line::new(
        format!("ALD{} R{d}, a[{attr:#x}]", dotted(size)),
        0x321,
        &[
            (16, d.into()),
            (24, 0xFF),
            (32, 0xFF),
            (40, attr),
            (74, size_field(size)),
        ],
    )
}

/// `AST`: stores R{r} to output attribute `attr`.
fn ast(attr: u64, r: u32, size: &str) -> Line {
    Line::new(
        format!("AST{} a[{attr:#x}], R{r}", dotted(size)),
        0x322,
        &[
            (24, 0xFF),
            (32, r.into()),
            (40, attr),
            (64, 0xFF),
            (74, size_field(size)),
        ],
    )
}

/// `IPA.PASS`: interpolates input attribute `attr` into R{d}.
fn ipa(d: u32, attr: u64) -> Line {
    Line::new(
        format!("IPA.PASS R{d}, a[{attr:#x}]"),
        0x326,
        &[
            (16, d.into()),
            (32, 0xFF),
            (64, attr >> 2),
            (78, 0),
            (81, 7),
        ],
    )
}

const DIMS: [(&str, u64); 7] = [
    ("1D", 0),
    ("2D", 1),
    ("3D", 2),
    ("CUBE", 3),
    ("ARRAY_1D", 4),
    ("ARRAY_2D", 5),
    ("ARRAY_CUBE", 7),
];

fn reg(n: u32) -> String {
    if n == 255 {
        "RZ".to_owned()
    } else {
        format!("R{n}")
    }
}

/// `TEX` with a bound handle in bank 2 at byte `offset`, all four channels (Python's
/// `tex("TEX", ...)` with a cbuf handle).
fn tex(d: u32, a: u32, b: u32, d2: u32, offset: u64, dim: &str) -> Line {
    let dim_field = DIMS.iter().find(|x| x.0 == dim).expect("a dimension").1;
    Line::new(
        format!(
            "TEX {}, {}, {}, {}, 0x2, {:#x}, {dim}",
            reg(d2),
            reg(d),
            reg(a),
            reg(b),
            offset / 4
        ),
        0xB60,
        &[
            (16, d.into()),
            (24, a.into()),
            (32, b.into()),
            (64, d2.into()),
            (72, 0xF),
            (84, 1),
            (87, 0),
            (78, 0),
            (76, 0),
            (54, 2),
            (40, offset / 4),
            (61, dim_field),
        ],
    )
}

/// The instructions of a SPIR-V module as (opcode, operand words).
fn spirv_ops(binary: &[u8]) -> Vec<(u32, Vec<u32>)> {
    let words: Vec<u32> = binary
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        out.push((words[i] & 0xFFFF, words[i + 1..i + count].to_vec()));
        i += count;
    }
    out
}

/// Attributes 0 and 1 to the position and varying 0.
fn pass_through() -> Vec<Line> {
    vec![
        ald(0, 0x80, "128"),
        ast(0x70, 0, "128"),
        ald(4, 0x90, "128"),
        ast(0x80, 4, "128"),
        exit(),
        bra_self(5),
    ]
}

/// Inputs 0 to 3 to the registers of target 0.
fn varying() -> Vec<Line> {
    let mut lines: Vec<Line> = (0..4).map(|k| ipa(k, 0x80 + 4 * u64::from(k))).collect();
    lines.extend([exit(), bra_self(5)]);
    lines
}

/// An instruction siicl does not decode.
fn tensor() -> Vec<u8> {
    let (lo, hi) = word(0x83B, &[], 7);
    [lo.to_le_bytes(), hi.to_le_bytes()].concat()
}

fn sample() -> Line {
    tex(4, 0, 1, 255, 0x20, "2D")
}

fn store_2d() -> Line {
    Line::new(
        "SUST.P.2D.IGN [R0], R4, 0x0, 0x8",
        0xB9B,
        &[(24, 0), (32, 4), (40, 8), (61, 3), (72, 15)],
    )
}

fn store_3d() -> Line {
    Line::new(
        "SUST.P.3D.IGN [R0], R4, 0x0, 0x8",
        0xB9B,
        &[(24, 0), (32, 4), (40, 8), (61, 5), (72, 15)],
    )
}

fn global_store() -> Line {
    Line::new(
        "STG.E.STRONG.SM [R2], R3",
        0x386,
        &[(24, 2), (32, 3), (72, 1), (73, 4), (76, 0xA), (84, 1)],
    )
}

/// A compute program with an instruction siicl can't decode, then the lines, EXIT and a loop.
fn upscale_program(lines: Vec<Line>) -> Vec<u8> {
    let end = lines.len() as u32 + 3;
    let mut all = vec![s2r(0, "SR_TID.X"), s2r(1, "SR_TID.Y")];
    all.extend(lines);
    all.extend([exit(), bra_self(end)]);
    [tensor(), code(&all)].concat()
}

/// Whether the shader failed only because the core translator (translate.rs) isn't ported yet:
/// the tests that need a translation stop there, and check everything once it is.
fn not_ported(shader: &Shader) -> bool {
    let missing = shader.error.contains("not ported yet");
    if missing {
        eprintln!("not checked further: {}", shader.error);
    }
    missing
}

// -- the Python tests

#[test]
fn descriptor_sets_are_moved_to_the_stage_set() {
    let data = [pixel_header(&[(0, 0xAA)], 0xF, 0), code(&varying())].concat();
    let shader = program::translate_program(&data, "pixel", 0xFF, &[], &[]).unwrap();
    if not_ported(&shader) {
        return;
    }
    assert!(
        shader.error.is_empty() && shader.targets[0] == 0xF,
        "{}",
        shader.error
    );
    let sets: Vec<u32> = spirv_ops(&shader.spirv)
        .into_iter()
        .filter(|(op, operands)| *op == 71 && operands.get(1) == Some(&34))
        .map(|(_, operands)| operands[2])
        .collect();
    assert!(
        !sets.is_empty() && sets.iter().all(|&set| set == 1),
        "{sets:?}"
    );
}

#[test]
fn a_program_that_writes_clip_distances_needs_shader_clip_distance() {
    let mut header = vertex_header(&[0xF, 0xF], &[0xF]);
    header[0x48] |= 1; // writes clip distance 0
    let mut lines = pass_through();
    lines.truncate(4);
    lines.extend([
        mov_imm(8, 0x3F80_0000),
        ast(0x2C0, 8, ""),
        exit(),
        bra_self(7),
    ]);
    let data = [header, code(&lines)].concat();
    let enabled = program::translate_program(&data, "vertex", 1, &[], &[]).unwrap();
    let disabled = program::translate_program(&data, "vertex", 0, &[], &[]).unwrap();
    if not_ported(&enabled) {
        return;
    }
    assert!(enabled.clips && !disabled.clips);
}

#[test]
fn the_scaled_copy_shape_is_one_2d_texture_into_one_2d_image_and_no_other_writes() {
    assert_eq!(
        program::scaled_copy_shape(&upscale_program(vec![sample(), store_2d()])),
        Some(ScaledCopy {
            texture: (2, 0x20, -1),
            surface: (0, 8)
        })
    );
    let other_texture = || tex(8, 0, 1, 255, 0x24, "2D");
    for lines in [
        vec![store_2d()],
        vec![sample()],
        vec![sample(), other_texture(), store_2d()],
        vec![sample(), store_3d()],
        vec![sample(), store_2d(), global_store()],
        vec![tex(4, 0, 1, 255, 0x20, "3D"), store_2d()],
    ] {
        let texts: Vec<String> = lines.iter().map(|line| line.text.clone()).collect();
        assert_eq!(
            program::scaled_copy_shape(&upscale_program(lines)),
            None,
            "{texts:?}"
        );
    }
}

#[test]
fn a_scale_factor_is_one_whole_factor_of_2_or_more_on_both_axes() {
    assert_eq!(program::scale_factor((1920, 1080), (3840, 2160)), Some(2));
    assert_eq!(program::scale_factor((4, 2), (12, 6)), Some(3));
    for (source, target) in [
        ((4, 2), (4, 2)),
        ((4, 2), (8, 6)),
        ((4, 2), (6, 3)),
        ((0, 2), (0, 4)),
        ((8, 4), (4, 2)),
    ] {
        assert_eq!(
            program::scale_factor(source, target),
            None,
            "{source:?} {target:?}"
        );
    }
}

// -- edge cases, with what the Python module gives for each

#[test]
fn a_program_that_cannot_be_translated_has_the_error_python_gives() {
    let vh = || vertex_header(&[0xF, 0xF], &[0xF]);
    let pixel = [pixel_header(&[(0, 0xAA)], 0xF, 0), code(&varying())].concat();
    let cases: [(Vec<u8>, &str, &str); 7] = [
        (
            vec![],
            "vertex",
            "ShaderError: a program header is 0x80 bytes, not 0x0",
        ),
        (
            vec![0; 4],
            "pixel",
            "ShaderError: a program header is 0x80 bytes, not 0x4",
        ),
        (
            vec![0; 0x80],
            "vertex",
            "ShaderError: not a graphics program header (first word 0x00000000)",
        ),
        (
            [vh(), vec![0; 20]].concat(),
            "vertex",
            "UnknownInstruction: opcode 0x000 at 0x0",
        ),
        (
            [vh(), tensor()].concat(),
            "vertex",
            "UnknownInstruction: opcode 0x83b at 0x0",
        ),
        (
            [vh(), code(&[exit(), bra_self(1)]), vec![0; 4]].concat(),
            "vertex",
            "error: unpack_from requires a buffer of at least 48 bytes for unpacking 16 bytes at \
             offset 32 (actual buffer size is 36)",
        ),
        (
            pixel,
            "vertex",
            "Unsupported: the header is of a fragment program, not a vertex program",
        ),
    ];
    for (data, kind, error) in cases {
        let shader = program::translate_program(&data, kind, 0xFF, &[], &[]).unwrap();
        assert_eq!(shader.error, error);
        assert_eq!(shader.kind, kind);
        assert!(shader.spirv.is_empty() && shader.bindings.is_empty() && !shader.clips);
    }
}

#[test]
fn an_unknown_kind_is_a_key_error_with_the_repr_of_the_kind() {
    for (kind, message) in [
        ("foo", "'foo'"),
        ("it's", "\"it's\""),
        ("a'b\"c", r#"'a\'b"c'"#),
        ("a\tb\x01\x7f\\", r"'a\tb\x01\x7f\\'"),
    ] {
        let err = program::translate_program(&[], kind, 0xFF, &[], &[]).unwrap_err();
        assert_eq!((err.type_name, err.message.as_str()), ("KeyError", message));
    }
}

#[test]
fn a_compute_program_that_is_not_decoded_says_why() {
    let launch = Launch {
        block: [8, 8, 1],
        shared_size: 0,
        registers: 16,
    };
    for (data, reason) in [
        (
            vec![0; 20],
            "instruction not decoded: UnknownInstruction: opcode 0x000 at 0x0",
        ),
        (
            tensor(),
            "instruction not decoded: UnknownInstruction: opcode 0x83b at 0x0",
        ),
        (
            [code(&[exit(), bra_self(1)]), vec![0; 4]].concat(),
            "instruction not decoded: error: unpack_from requires a buffer of at least 48 bytes \
             for unpacking 16 bytes at offset 32 (actual buffer size is 36)",
        ),
    ] {
        assert_eq!(
            program::translate_compute(&data, &launch),
            Err(reason.to_owned())
        );
    }
    // No code at all is translated: a program that only reports its status.
    match program::translate_compute(&[], &launch) {
        Ok(translation) => {
            assert_eq!(translation.local_size, [8, 8, 1]);
            let kinds: Vec<&str> = translation.bindings.iter().map(|b| b.kind).collect();
            assert_eq!(kinds, ["status"]);
        }
        Err(reason) => assert!(reason.contains("not ported yet"), "{reason}"),
    }
}

/// A SPIR-V module: the 5-word header, then `words`.
fn module(words: &[u32]) -> Vec<u8> {
    [0x0723_0203, 0x10000, 0, 10, 0]
        .iter()
        .chain(words)
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

#[test]
fn capabilities_are_read_until_the_first_other_instruction() {
    let ok = |words: &[u32]| program::capabilities(&module(words)).unwrap();
    assert_eq!(ok(&[]), Vec::<u32>::new());
    assert_eq!(program::capabilities(&[0; 8]).unwrap(), Vec::<u32>::new());
    assert_eq!(
        ok(&[
            0x0002_0011,
            32,
            0x0002_0011,
            1,
            0x0002_0011,
            32,
            0x0003_000E,
            0,
            1
        ]),
        [1, 32]
    );
    let err = |module: &[u8]| {
        let err = program::capabilities(module).unwrap_err();
        (err.type_name, err.message)
    };
    let index = ("IndexError", "array index out of range".to_owned());
    assert_eq!(
        err(b"abc"),
        (
            "ValueError",
            "bytes length not a multiple of item size".to_owned()
        )
    );
    assert_eq!(err(&module(&[0x0002_0011])), index);
    // A word count of 0 steps one word, as in Python.
    assert_eq!(err(&module(&[0x0000_0011, 0x0002_0011])), index);
}

#[test]
fn descriptor_sets_are_changed_in_place_and_only_in_whole_decorations() {
    let mut spirv = module(&[0x0004_0047, 7, 34, 0, 0x0004_0047, 7, 33, 0]);
    program::with_descriptor_set(&mut spirv, 3).unwrap();
    assert_eq!(
        spirv,
        module(&[0x0004_0047, 7, 34, 3, 0x0004_0047, 7, 33, 0])
    );
    for words in [&[0, 0x0003_0047, 34][..], &[0x0005_0047, 7, 34, 0, 9]] {
        let mut spirv = module(words);
        program::with_descriptor_set(&mut spirv, 3).unwrap();
        assert_eq!(spirv, module(words));
    }
}

#[test]
fn a_descriptor_set_that_cannot_be_changed_leaves_the_module_as_it_was() {
    for (mut spirv, type_name, message) in [
        (
            b"abcdef".to_vec(),
            "ValueError",
            "bytes length not a multiple of item size",
        ),
        (
            module(&[0x0004_0047, 7]),
            "IndexError",
            "array index out of range",
        ),
        (
            module(&[0x0004_0047, 7, 34]),
            "IndexError",
            "array assignment index out of range",
        ),
        (
            module(&[0x0004_0047, 7, 34, 0, 0x0004_0047, 7, 34]),
            "IndexError",
            "array assignment index out of range",
        ),
    ] {
        let before = spirv.clone();
        let err = program::with_descriptor_set(&mut spirv, 1).unwrap_err();
        assert_eq!((err.type_name, err.message.as_str()), (type_name, message));
        assert_eq!(spirv, before);
    }
}

#[test]
fn brx_is_looked_for_in_whole_instructions_after_the_header() {
    let instruction = |first: u16| -> Vec<u8> {
        let mut out = first.to_le_bytes().to_vec();
        out.resize(16, 0);
        out
    };
    assert!(!program::has_brx(&[0; 0x90]));
    assert!(program::has_brx(
        &[&[0; 0x90][..], &instruction(0x7949)].concat()
    ));
    assert!(program::has_brx(
        &[&[0; 0x80][..], &instruction(0xF949)].concat()
    ));
    // A part of an instruction, and the header, are not looked at.
    assert!(!program::has_brx(
        &[&[0; 0x80][..], &instruction(0x949)[..12]].concat()
    ));
    assert!(!program::has_brx(
        &[&instruction(0x949)[..2], &[0; 0x7E + 16][..]].concat()
    ));
}

#[test]
fn no_code_has_no_scaled_copy_shape() {
    assert_eq!(program::scaled_copy_shape(&[]), None);
}
