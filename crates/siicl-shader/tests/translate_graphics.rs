//! Tests of the graphics translation to SPIR-V (`tests/test_translate_graphics.py`), with synthetic
//! programs and headers.
//!
//! `test_vertex_header`, `test_pixel_header` and `test_header_errors` are in `tests/nvshader.rs`.

mod common;

use std::collections::{BTreeMap, BTreeSet};

use common::{assert_err, instructions, raw, validate};
use siicl_shader::Result;
use siicl_shader::nvshader::GraphicsHeader;
use siicl_shader::sass::Instruction;
use siicl_shader::sassasm::{Line, bra_self, exit, mov_imm};
use siicl_shader::spirv::{self, Op};
use siicl_shader::translate::{self, DEFAULT_STEP_LIMIT, Translation};

/// A byte of a header, refused as Python's bytearray refuses it when it doesn't fit.
fn byte(value: u32) -> u8 {
    u8::try_from(value).expect("byte must be in range(0, 256)")
}

/// The header of a vertex program that reads the given input masks and writes the given output
/// masks, one 4-bit mask per attribute (`vertex_header`).
fn vertex_header(
    inputs: &[u32],
    outputs: &[u32],
    position: u32,
    extra_in: u16,
    output_system: Option<u32>,
) -> Vec<u8> {
    let mut h = vec![0u8; 0x80];
    h[..4].copy_from_slice(&(1u32 | 4 << 5 | 1 << 10).to_le_bytes());
    for (i, mask) in inputs.iter().enumerate() {
        h[0x18 + i / 2] = byte(u32::from(h[0x18 + i / 2]) | mask << (4 * (i % 2)));
    }
    for (i, mask) in outputs.iter().enumerate() {
        h[0x36 + i / 2] = byte(u32::from(h[0x36 + i / 2]) | mask << (4 * (i % 2)));
    }
    h[0x2A..0x2C].copy_from_slice(&extra_in.to_le_bytes());
    h[0x35] = byte(output_system.unwrap_or(position << 4));
    h
}

/// The header of a pixel program: the interpolation kinds of each input attribute (a byte per
/// group of attributes), the render target components and the special outputs (`pixel_header`).
fn pixel_header(kinds: &[(usize, u8)], targets: u32, special: u32) -> Vec<u8> {
    let mut h = vec![0u8; 0x80];
    h[..4].copy_from_slice(&(2u32 | 4 << 5 | 5 << 10).to_le_bytes());
    for &(g, kind) in kinds {
        h[0x18 + g] = kind;
    }
    h[0x48..0x4C].copy_from_slice(&targets.to_le_bytes());
    h[0x4C..0x50].copy_from_slice(&special.to_le_bytes());
    h
}

/// A parsed header.
fn parse(header: &[u8]) -> GraphicsHeader {
    GraphicsHeader::parse(header).unwrap()
}

/// The vertex header most tests use (`HEADER`): two inputs, one output and the vertex id.
fn header() -> Vec<u8> {
    vertex_header(&[0xF, 0xF], &[0xF], 0xF, 1 << 15, None)
}

/// The header of a pixel program with no inputs that writes all four components of target 0.
fn fragment_header() -> GraphicsHeader {
    parse(&pixel_header(&[], 0xF, 0))
}

/// `translate.translate_graphics` with its default step limit, clip enables and constants.
fn graphics(
    instructions: &[Instruction],
    header: &GraphicsHeader,
    stage: &str,
) -> Result<Translation> {
    translate::translate_graphics(
        instructions,
        header,
        stage,
        DEFAULT_STEP_LIMIT,
        0xFF,
        &[],
        &[],
    )
}

/// The code of an attribute size (`ALD.64` and so on).
fn attribute_size(size: &str) -> u64 {
    match size {
        "" => 0,
        "64" => 1,
        "96" => 2,
        "128" => 3,
        _ => panic!("attribute size {size}"),
    }
}

/// The suffix of an attribute size, empty for one word.
fn size_suffix(size: &str) -> String {
    if size.is_empty() {
        String::new()
    } else {
        format!(".{size}")
    }
}

/// `ALD R{d}, a[attr]`: loads an input attribute.
fn ald(d: u32, attr: u32, size: &str) -> Line {
    Line::new(
        format!("ALD{} R{d}, a[{attr:#x}]", size_suffix(size)),
        0x321,
        &[
            (16, d.into()),
            (24, 0xFF),
            (32, 0xFF),
            (40, attr.into()),
            (74, attribute_size(size)),
        ],
    )
}

/// `AST a[attr], R{r}`: stores an output attribute, with a vertex register unless it is 0xFF.
fn ast(attr: u32, r: u32, size: &str, vertex: u32) -> Line {
    let shown = if vertex != 0xFF {
        format!(", R{vertex}")
    } else {
        String::new()
    };
    Line::new(
        format!("AST{} a[{attr:#x}], R{r}{shown}", size_suffix(size)),
        0x322,
        &[
            (24, 0xFF),
            (32, r.into()),
            (40, attr.into()),
            (64, vertex.into()),
            (74, attribute_size(size)),
        ],
    )
}

/// `IPA.{freq} R{d}, a[attr]` under a guard, which `guard_text` shows.
fn ipa_guarded(d: u32, attr: u32, freq: &str, guard: u8, guard_text: &str) -> Line {
    let f = match freq {
        "PASS" => 0,
        "CONSTANT" => 1,
        _ => panic!("IPA frequency {freq}"),
    };
    Line::new(
        format!("{guard_text}IPA.{freq} R{d}, a[{attr:#x}]"),
        0x326,
        &[
            (16, d.into()),
            (32, 0xFF),
            (64, (attr >> 2).into()),
            (78, f),
            (81, 7),
        ],
    )
    .guarded(guard)
}

/// `IPA.{freq} R{d}, a[attr]` (`ipa`).
fn ipa(d: u32, attr: u32, freq: &str) -> Line {
    ipa_guarded(d, attr, freq, 7, "")
}

/// `KILL` under a guard, which `guard_text` shows (`kill`).
fn kill(guard: u8, guard_text: &str) -> Line {
    Line::new(format!("{guard_text}KILL"), 0x95B, &[(87, 7)]).guarded(guard)
}

/// `FMUL R{d}, R{a}, c[0x0][offset]`.
fn fmul_cbuf(d: u32, a: u32, offset: u32) -> Line {
    Line::new(
        format!("FMUL R{d}, R{a}, c[0x0][{offset:#x}]"),
        0xA20,
        &[
            (16, d.into()),
            (24, a.into()),
            (38, offset.into()),
            (54, 0),
            (84, 4),
        ],
    )
}

/// `FFMA R{d}, R{a}, c[0x0][offset], R{c}`.
fn fma_cbuf(d: u32, a: u32, offset: u32, c: u32) -> Line {
    Line::new(
        format!("FFMA R{d}, R{a}, c[0x0][{offset:#x}], R{c}"),
        0xA23,
        &[
            (16, d.into()),
            (24, a.into()),
            (38, offset.into()),
            (54, 0),
            (64, c.into()),
        ],
    )
}

/// Copies the position and attribute 1 (`PASS_THROUGH`).
fn pass_through() -> Vec<Line> {
    vec![
        ald(0, 0x80, "128"),
        ast(0x70, 0, "128", 0xFF),
        ald(4, 0x90, "128"),
        ast(0x80, 4, "128", 0xFF),
        exit(),
        bra_self(5),
    ]
}

/// Transforms the position by a matrix in bank 0 and writes the vertex id to attribute 0
/// (`TRANSFORMED`).
fn transformed() -> Vec<Line> {
    let mut lines = vec![ald(0, 0x80, "128"), ald(8, 0x90, "")];
    lines.extend((0..4).map(|k| fmul_cbuf(4 + k, k, 4 * k)));
    lines.extend([
        fma_cbuf(4, 8, 0x10, 4),
        ast(0x70, 4, "128", 0xFF),
        ald(9, 0x2FC, ""),
        ast(0x80, 9, "", 0xFF),
        exit(),
        bra_self(11),
    ]);
    lines
}

/// Interpolates the four components of input 0 (`VARYING`).
fn varying() -> Vec<Line> {
    let mut lines: Vec<Line> = (0..4).map(|k| ipa(k, 0x80 + 4 * k, "PASS")).collect();
    lines.extend([exit(), bra_self(5)]);
    lines
}

/// Reads inputs of each interpolation kind and the position's w (`KINDS`).
fn kinds() -> Vec<Line> {
    vec![
        ipa(0, 0x80, "PASS"),
        ipa(1, 0x94, "CONSTANT"),
        ipa(2, 0xA4, "PASS"),
        ipa(3, 0x7C, "PASS"),
        exit(),
        bra_self(5),
    ]
}

/// The interpolation kinds of the inputs `kinds` reads (`KINDS_HEADER`).
const KINDS_HEADER: [(usize, u8); 3] = [(0, 0xAA), (1, 0x55), (2, 0x0F)];

/// Reads the fragment's coordinates (`FRAG_COORD`).
fn frag_coord() -> Vec<Line> {
    vec![
        ipa(0, 0x70, "PASS"),
        ipa(1, 0x74, "PASS"),
        ipa(3, 0x7C, "PASS"),
        ipa(5, 0x78, "PASS"),
        exit(),
        bra_self(5),
    ]
}

/// Discards the fragment under P0 or else (`DISCARD`).
fn discard() -> Vec<Line> {
    let mut lines = vec![
        kill(0x8, "@!P0 "),
        Line::new("@P0 BRA 0x30", 0x947, &[(32, 0x10), (87, 7)]).guarded(0),
        kill(7, ""),
    ];
    lines.extend((0..4).map(|k| ipa(k, 0x80 + 4 * k, "PASS")));
    lines.extend([exit(), bra_self(8)]);
    lines
}

/// The code of a texture dimension (`_DIMS`).
fn dim_code(dim: &str) -> u64 {
    match dim {
        "1D" => 0,
        "2D" => 1,
        "3D" => 2,
        "CUBE" => 3,
        "ARRAY_1D" => 4,
        "ARRAY_2D" => 5,
        "ARRAY_CUBE" => 7,
        _ => panic!("texture dimension {dim}"),
    }
}

/// The code of a LOD modifier, or None for another modifier (`_LODS`).
fn lod_code(lod: &str) -> Option<u64> {
    match lod {
        "" => Some(0),
        "LZ" => Some(1),
        "LB" => Some(2),
        "LL" => Some(3),
        _ => None,
    }
}

/// A texture instruction (`tex`), built with the defaults of Python's keyword arguments.
///
/// With the handle "ureg", `offset` is the number of the uniform register that holds the handle.
#[derive(Clone)]
struct Tex {
    name: &'static str,
    d: u32,
    a: u32,
    b: u32,
    d2: u32,
    offset: u32,
    dim: &'static str,
    mask: u32,
    mods: Vec<&'static str>,
    handle: &'static str,
    field: u32,
}

fn tex(name: &'static str, d: u32, a: u32, b: u32, d2: u32, offset: u32) -> Tex {
    Tex {
        name,
        d,
        a,
        b,
        d2,
        offset,
        dim: "2D",
        mask: 0xF,
        mods: Vec::new(),
        handle: "cbuf",
        field: 0,
    }
}

impl Tex {
    fn dim(mut self, dim: &'static str) -> Self {
        self.dim = dim;
        self
    }

    fn mask(mut self, mask: u32) -> Self {
        self.mask = mask;
        self
    }

    fn mods(mut self, mods: &[&'static str]) -> Self {
        self.mods = mods.to_vec();
        self
    }

    fn handle(mut self, handle: &'static str) -> Self {
        self.handle = handle;
        self
    }

    fn field(mut self, field: u32) -> Self {
        self.field = field;
        self
    }

    /// The text, the opcode and the fields of the instruction.
    fn parts(&self) -> (String, u16, Vec<(u32, u64)>) {
        let opcode: u16 = match self.name {
            "TEX" => 0xB60,
            "TLD" => 0xB66,
            "TXD" => 0xB6C,
            "TXQ" => 0xB6F,
            name => panic!("texture instruction {name}"),
        };
        // The opcode of each with its handle in a register (`_BINDLESS`).
        let bindless_opcode = match self.name {
            "TEX" => 0x361,
            "TLD" => 0x366,
            "TXD" => 0x36D,
            _ => 0x370,
        };
        let opcode = match self.handle {
            "cbuf" => opcode,
            "bindless" => bindless_opcode,
            "ureg" => opcode | 0xF00,
            handle => panic!("texture handle {handle}"),
        };
        let lod = self
            .mods
            .iter()
            .copied()
            .find(|m| lod_code(m).is_some())
            .unwrap_or("");
        let mut f: Vec<(u32, u64)> = vec![
            (16, self.d.into()),
            (24, self.a.into()),
            (32, self.b.into()),
            (64, self.d2.into()),
            (72, self.mask.into()),
            (84, 1),
            (87, lod_code(lod).unwrap()),
            (78, self.mods.contains(&"DC").into()),
            (76, self.mods.contains(&"AOFFI").into()),
        ];
        match self.handle {
            "cbuf" => f.extend([(54, 2), (40, (self.offset / 4).into())]),
            "ureg" => f.extend([(54, self.field.into()), (40, self.offset.into())]),
            _ => {}
        }
        if self.name == "TXQ" {
            f.push((62, 0));
        } else {
            f.push((61, dim_code(self.dim)));
        }
        let r = |n: u32| {
            if n == 255 {
                "RZ".to_string()
            } else {
                format!("R{n}")
            }
        };
        // TXD and TXQ have no B.
        let bindless = if self.handle == "bindless" && matches!(self.name, "TEX" | "TLD") {
            "B"
        } else {
            ""
        };
        let mut shown: Vec<&str> = Vec::new();
        for m in [bindless, lod].into_iter().chain(self.mods.iter().copied()) {
            let keep = (!m.is_empty() && lod_code(m).is_none()) || (m == lod && !m.is_empty());
            if keep && !shown.contains(&m) {
                shown.push(m);
            }
        }
        let text = [self.name]
            .into_iter()
            .chain(shown)
            .collect::<Vec<_>>()
            .join(".");
        let mut ops = vec![r(self.d2), r(self.d), r(self.a)];
        if self.name != "TXQ" {
            ops.push(r(self.b));
        }
        if self.name == "TXQ" {
            ops.push("TEX_HEADER_DIMENSION".to_string());
        }
        match self.handle {
            "cbuf" => ops.extend(["0x2".to_string(), format!("{:#x}", self.offset / 4)]),
            "ureg" => ops.extend([format!("UR{}", self.offset), format!("{:#x}", self.field)]),
            _ => {}
        }
        if self.name != "TXQ" {
            ops.push(self.dim.to_string());
        }
        if self.mask != 0xF {
            ops.push(format!("{:#x}", self.mask));
        }
        (format!("{text} {}", ops.join(", ")), opcode, f)
    }

    /// The instruction as a line of a program.
    fn line(&self) -> Line {
        let (text, opcode, fields) = self.parts();
        Line::new(text, opcode, &fields)
    }

    /// The instruction under another guard, with the text the decoder prints
    /// (`raw(*sample[1:], guard)`).
    fn raw(&self, guard: u8) -> Line {
        let (_, opcode, fields) = self.parts();
        raw(opcode, &fields, guard)
    }
}

/// A pixel program that sets R4 to R9 to coordinates, then runs `lines` (`texture_program`).
fn texture_program(lines: Vec<Line>) -> Vec<Instruction> {
    let mut all: Vec<Line> = (4..10)
        .map(|k| mov_imm(k, 0x3F000000 + u64::from(k)))
        .collect();
    let count = (all.len() + lines.len()) as u32;
    all.extend(lines);
    all.extend([exit(), bra_self(count + 1)]);
    instructions(&all)
}

/// The number of an opcode.
fn op(op: Op) -> u32 {
    u32::from(op as u16)
}

/// Each instruction of a module: its opcode and its operand words (`spirv_ops`).
fn spirv_ops(binary: &[u8]) -> Vec<(u32, Vec<u32>)> {
    let (chunks, rest) = binary.as_chunks::<4>();
    assert!(rest.is_empty(), "the module is not whole words");
    let words: Vec<u32> = chunks.iter().map(|c| u32::from_le_bytes(*c)).collect();
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        assert!(count > 0, "an instruction of no words at word {i}");
        out.push((
            words[i] & 0xFFFF,
            words[i + 1..(i + count).min(words.len())].to_vec(),
        ));
        i += count;
    }
    out
}

/// The name of each value of an enumerant list; the last name wins, as in Python's
/// `{v: k for k, v in ...}`.
fn names_of(all: &[(&'static str, u32)]) -> BTreeMap<u32, &'static str> {
    all.iter().map(|&(name, value)| (value, name)).collect()
}

/// The decorations of each input and output by its location, without the location
/// (`interface`).
fn interface(binary: &[u8]) -> BTreeMap<(&'static str, u32), BTreeSet<&'static str>> {
    let ops = spirv_ops(binary);
    let storage: BTreeMap<u32, Option<&str>> = ops
        .iter()
        .filter(|(op, _)| *op == 59)
        .map(|(_, w)| {
            let class = match w[2] {
                1 => Some("Input"),
                3 => Some("Output"),
                _ => None,
            };
            (w[1], class)
        })
        .collect();
    let names = names_of(spirv::decoration::ALL);
    let mut decorations: Vec<(u32, BTreeMap<&str, Vec<u32>>)> = Vec::new();
    for (_, w) in ops.iter().filter(|(op, _)| *op == 71) {
        let at = match decorations.iter().position(|(target, _)| *target == w[0]) {
            Some(at) => at,
            None => {
                decorations.push((w[0], BTreeMap::new()));
                decorations.len() - 1
            }
        };
        decorations[at].1.insert(names[&w[1]], w[2..].to_vec());
    }
    let mut out = BTreeMap::new();
    for (var, d) in &decorations {
        if let (Some(location), Some(Some(class))) = (d.get("Location"), storage.get(var)) {
            let rest = d.keys().copied().filter(|&k| k != "Location").collect();
            out.insert((*class, location[0]), rest);
        }
    }
    out
}

/// The names of the module's execution modes (`execution_modes`).
fn execution_modes(binary: &[u8]) -> BTreeSet<&'static str> {
    let names = names_of(spirv::execution_mode::ALL);
    spirv_ops(binary)
        .iter()
        .filter(|(op, _)| *op == 16)
        .map(|(_, w)| names[&w[1]])
        .collect()
}

/// The names the module gives with OpName (`names`).
fn names(binary: &[u8]) -> BTreeSet<String> {
    spirv_ops(binary)
        .iter()
        .filter(|(op, _)| *op == 5)
        .map(|(_, words)| {
            let bytes: Vec<u8> = words[1..].iter().flat_map(|w| w.to_le_bytes()).collect();
            let name = bytes.split(|&b| b == 0).next().unwrap();
            String::from_utf8(name.to_vec()).expect("a name that isn't UTF-8")
        })
        .collect()
}

/// The bank, offset, dimension and compare of each texture (`texture_bindings`).
fn texture_bindings(tr: &Translation) -> Vec<(i64, i64, &'static str, bool)> {
    tr.bindings
        .iter()
        .filter(|b| b.kind == "texture")
        .map(|b| (b.bank, b.offset, b.dim, b.shadow))
        .collect()
}

/// The bank, the offsets of the two words and the dimension of each texture (`handles`).
fn handles(tr: &Translation) -> Vec<(i64, i64, i64, &'static str)> {
    tr.bindings
        .iter()
        .filter(|b| b.kind == "texture")
        .map(|b| (b.bank, b.offset, b.offset2, b.dim))
        .collect()
}

/// Whether the module compares a traced handle with the one it was traced to
/// (`has_traced_check`: an OpINotEqual).
fn has_traced_check(tr: &Translation) -> bool {
    spirv_ops(&tr.spirv)
        .iter()
        .any(|&(opcode, _)| opcode == op(Op::INotEqual))
}

/// The image operands of each instruction `opcode` that has some (`image_operands`).
fn image_operands(binary: &[u8], opcode: Op) -> Vec<u32> {
    spirv_ops(binary)
        .iter()
        .filter(|(o, words)| *o == op(opcode) && words.len() > 4)
        .map(|(_, words)| words[4])
        .collect()
}

// Vertex programs.

#[test]
fn vertex_program_is_valid_spirv_pass_through() {
    vertex_program_is_valid_spirv(pass_through());
}

#[test]
fn vertex_program_is_valid_spirv_transformed() {
    vertex_program_is_valid_spirv(transformed());
}

fn vertex_program_is_valid_spirv(lines: Vec<Line>) {
    let tr = graphics(&instructions(&lines), &parse(&header()), "vertex").unwrap();
    assert_eq!(tr.stage, "vertex");
    validate(&tr.spirv);
}

#[test]
fn vertex_bindings() {
    let tr = graphics(&instructions(&transformed()), &parse(&header()), "vertex").unwrap();
    let bindings: Vec<_> = tr
        .bindings
        .iter()
        .map(|b| (b.binding, b.kind, b.bank))
        .collect();
    assert_eq!(bindings, [(0, "status", 0), (1, "cbuf", 0)]);
}

#[test]
fn unsupported_attributes_position_input() {
    unsupported_attributes(
        ald(0, 0x70, "128"),
        "0x0000 ALD.128 R0, a[0x70]: input attribute 0x70",
    );
}

#[test]
fn unsupported_attributes_vertex_register() {
    unsupported_attributes(
        ast(0x80, 0, "128", 3),
        "0x0000 AST.128 a[0x80], R0, R3: AST with an index or vertex register",
    );
}

#[test]
fn unsupported_attributes_vertex_id_output() {
    unsupported_attributes(
        ast(0x2FC, 0, "", 0xFF),
        "0x0000 AST a[0x2fc], R0: output attribute 0x2fc",
    );
}

fn unsupported_attributes(line: Line, message: &str) {
    let program = instructions(&[line, exit(), bra_self(2)]);
    assert_err(
        graphics(&program, &parse(&header()), "vertex"),
        "Unsupported",
        message,
    );
}

// Pixel programs.

#[test]
fn pixel_program_is_valid_spirv_varying() {
    pixel_program_is_valid_spirv(varying(), &[(0, 0xAA)], 0);
}

#[test]
fn pixel_program_is_valid_spirv_flat_and_linear() {
    pixel_program_is_valid_spirv(kinds(), &KINDS_HEADER, 0);
}

#[test]
fn pixel_program_is_valid_spirv_frag_coord_and_depth() {
    pixel_program_is_valid_spirv(frag_coord(), &[], 0b10);
}

#[test]
fn pixel_program_is_valid_spirv_discard() {
    pixel_program_is_valid_spirv(discard(), &[(0, 0xAA)], 0);
}

fn pixel_program_is_valid_spirv(lines: Vec<Line>, kinds: &[(usize, u8)], special: u32) {
    let header = parse(&pixel_header(kinds, 0xF, special));
    let tr = graphics(&instructions(&lines), &header, "fragment").unwrap();
    assert_eq!(tr.stage, "fragment");
    validate(&tr.spirv);
    let modes = execution_modes(&tr.spirv);
    assert!(modes.contains("OriginUpperLeft"), "{modes:?}");
    assert_eq!(modes.contains("DepthReplacing"), special != 0, "{modes:?}");
}

#[test]
fn pixel_interface() {
    let header = parse(&pixel_header(&KINDS_HEADER, 0xF, 0));
    let tr = graphics(&instructions(&kinds()), &header, "fragment").unwrap();
    let expected = BTreeMap::from([
        (("Input", 0), BTreeSet::new()),
        (("Input", 1), BTreeSet::from(["Flat"])),
        (("Input", 2), BTreeSet::from(["NoPerspective"])),
        (("Output", 0), BTreeSet::new()),
    ]);
    assert_eq!(interface(&tr.spirv), expected);
}

#[test]
fn unsupported_pixel_forms_constant_of_perspective() {
    unsupported_pixel_forms(
        vec![ipa(0, 0x80, "CONSTANT"), exit(), bra_self(2)],
        &[(0, 0xAA)],
        0,
        "0x0000 IPA.CONSTANT R0, a[0x80]: IPA.CONSTANT of a perspective input",
    );
}

#[test]
fn unsupported_pixel_forms_unmapped_component() {
    unsupported_pixel_forms(
        vec![ipa(0, 0x84, "PASS"), exit(), bra_self(2)],
        &[(0, 0x03)],
        0,
        "0x0000 IPA.PASS R0, a[0x84]: pixel input 0 component 1 is not in the header's input map",
    );
}

#[test]
fn unsupported_pixel_forms_mixed_kinds() {
    unsupported_pixel_forms(
        vec![ipa(0, 0x80, "PASS"), exit(), bra_self(2)],
        &[(0, 0x9A)],
        0,
        "pixel input 0 has the interpolation kinds ['constant', 'perspective']",
    );
}

#[test]
fn unsupported_pixel_forms_front_face() {
    unsupported_pixel_forms(
        vec![ipa(0, 0x3FC, "PASS"), exit(), bra_self(2)],
        &[],
        0,
        "0x0000 IPA.PASS R0, a[0x3fc]: IPA.PASS of attribute 0x3fc",
    );
}

#[test]
fn unsupported_pixel_forms_ald() {
    unsupported_pixel_forms(
        vec![ald(0, 0x80, "128"), exit(), bra_self(2)],
        &[],
        0,
        "0x0000 ALD.128 R0, a[0x80]: ALD in a fragment program",
    );
}

#[test]
fn unsupported_pixel_forms_sample_mask() {
    unsupported_pixel_forms(
        vec![exit(), bra_self(1)],
        &[],
        0b01,
        "a pixel program that writes the sample mask",
    );
}

fn unsupported_pixel_forms(lines: Vec<Line>, kinds: &[(usize, u8)], special: u32, message: &str) {
    let header = parse(&pixel_header(kinds, 0xF, special));
    assert_err(
        graphics(&instructions(&lines), &header, "fragment"),
        "Unsupported",
        message,
    );
}

#[test]
fn stage_must_match_header() {
    let pixel = parse(&pixel_header(&[(0, 0xAA)], 0xF, 0));
    assert_err(
        graphics(&instructions(&[exit(), bra_self(1)]), &pixel, "vertex"),
        "Unsupported",
        "the header is of a fragment program, not a vertex program",
    );
    let vertex = parse(&header());
    let program = instructions(&[ipa(0, 0x80, "PASS"), exit(), bra_self(2)]);
    assert_err(
        graphics(&program, &vertex, "vertex"),
        "Unsupported",
        "0x0000 IPA.PASS R0, a[0x80]: IPA in a vertex program",
    );
    let program = instructions(&[kill(7, ""), exit(), bra_self(2)]);
    assert_err(
        graphics(&program, &vertex, "vertex"),
        "Unsupported",
        "0x0000 KILL: KILL in a vertex program",
    );
}

// Textures.

/// The forms of texture instruction a pixel program may use, each with the binding it gives:
/// bank, offset, dimension and compare (`PIXEL_TEXTURE_FORMS` and `PIXEL_TEXTURE_BINDINGS`).
///
/// Arrays: the layer comes first (a), then the coordinates and the LOD (a+1, b, b+1). TXD has it
/// after them in a.
fn pixel_texture_form(form: &str) -> (Tex, (i64, i64, &'static str, bool)) {
    match form {
        "implicit-2d" => (tex("TEX", 0, 4, 5, 255, 0x20), (2, 0x20, "2D", false)),
        "lod-zero" => (
            tex("TEX", 0, 4, 6, 2, 0x20).mask(0x7).mods(&["LZ"]),
            (2, 0x20, "2D", false),
        ),
        "bias" => (
            tex("TEX", 0, 4, 6, 2, 0x28).mask(0x3).mods(&["LB"]),
            (2, 0x28, "2D", false),
        ),
        "lod-zero-3d" => (
            tex("TEX", 0, 4, 6, 2, 0x28).dim("3D").mods(&["LZ"]),
            (2, 0x28, "3D", false),
        ),
        "explicit-lod" => (
            tex("TEX", 0, 4, 6, 2, 0x20).mods(&["LL"]),
            (2, 0x20, "2D", false),
        ),
        "shadow" => (
            tex("TEX", 0, 4, 6, 255, 0x24).mask(0x1).mods(&["DC"]),
            (2, 0x24, "2D", true),
        ),
        "shadow-lod-zero-1d" => (
            tex("TEX", 0, 4, 6, 2, 0x24).dim("1D").mods(&["LZ", "DC"]),
            (2, 0x24, "1D", true),
        ),
        "cube" => (
            tex("TEX", 0, 4, 6, 2, 0x28).dim("CUBE").mods(&["LZ"]),
            (2, 0x28, "CUBE", false),
        ),
        "fetch" => (
            tex("TLD", 0, 4, 5, 255, 0x30).mask(0x5).mods(&["LZ"]),
            (2, 0x30, "2D", false),
        ),
        "fetch-lod" => (
            tex("TLD", 0, 4, 6, 2, 0x30).mods(&["LL"]),
            (2, 0x30, "2D", false),
        ),
        "gradient" => (tex("TXD", 0, 4, 6, 2, 0x30), (2, 0x30, "2D", false)),
        "query" => (tex("TXQ", 0, 4, 255, 2, 0x34), (2, 0x34, "2D", false)),
        "array-implicit" => (
            tex("TEX", 0, 4, 6, 255, 0x20).dim("ARRAY_2D"),
            (2, 0x20, "ARRAY_2D", false),
        ),
        "array-explicit-lod" => (
            tex("TEX", 0, 4, 6, 2, 0x20).dim("ARRAY_2D").mods(&["LL"]),
            (2, 0x20, "ARRAY_2D", false),
        ),
        "array-lod-zero-1d" => (
            tex("TEX", 0, 4, 6, 255, 0x20)
                .dim("ARRAY_1D")
                .mask(0x1)
                .mods(&["LZ"]),
            (2, 0x20, "ARRAY_1D", false),
        ),
        "array-fetch" => (
            tex("TLD", 0, 4, 6, 255, 0x30).dim("ARRAY_2D").mods(&["LZ"]),
            (2, 0x30, "ARRAY_2D", false),
        ),
        "array-fetch-lod" => (
            tex("TLD", 0, 4, 6, 2, 0x30).dim("ARRAY_2D").mods(&["LL"]),
            (2, 0x30, "ARRAY_2D", false),
        ),
        "array-gradient" => (
            tex("TXD", 0, 4, 6, 2, 0x30).dim("ARRAY_2D"),
            (2, 0x30, "ARRAY_2D", false),
        ),
        _ => panic!("texture form {form}"),
    }
}

const PIXEL_TEXTURE_FORMS: [&str; 18] = [
    "implicit-2d",
    "lod-zero",
    "bias",
    "lod-zero-3d",
    "explicit-lod",
    "shadow",
    "shadow-lod-zero-1d",
    "cube",
    "fetch",
    "fetch-lod",
    "gradient",
    "query",
    "array-implicit",
    "array-explicit-lod",
    "array-lod-zero-1d",
    "array-fetch",
    "array-fetch-lod",
    "array-gradient",
];

/// Each form of `PIXEL_TEXTURE_FORMS` in turn, named in the failure (`test_texture_program_is_valid_spirv`).
#[test]
fn texture_program_is_valid_spirv() {
    for form in PIXEL_TEXTURE_FORMS {
        let (line, binding) = pixel_texture_form(form);
        let tr = graphics(
            &texture_program(vec![line.line()]),
            &fragment_header(),
            "fragment",
        )
        .unwrap_or_else(|err| panic!("{form}: {err:?}"));
        validate(&tr.spirv);
        assert_eq!(texture_bindings(&tr), [binding], "{form}");
    }
}

#[test]
fn array_texture_is_an_arrayed_image_array_implicit() {
    array_texture_is_an_arrayed_image("array-implicit", 1);
}

#[test]
fn array_texture_is_an_arrayed_image_array_fetch() {
    array_texture_is_an_arrayed_image("array-fetch", 1);
}

#[test]
fn array_texture_is_an_arrayed_image_array_lod_zero_1d() {
    array_texture_is_an_arrayed_image("array-lod-zero-1d", 0);
}

fn array_texture_is_an_arrayed_image(form: &str, dim: u32) {
    let (line, _) = pixel_texture_form(form);
    let tr = graphics(
        &texture_program(vec![line.line()]),
        &fragment_header(),
        "fragment",
    )
    .unwrap();
    // OpTypeImage: the dimension (1D or 2D), arrayed.
    let images: Vec<(u32, u32)> = spirv_ops(&tr.spirv)
        .iter()
        .filter(|(opcode, _)| *opcode == 25)
        .map(|(_, w)| (w[2], w[4]))
        .collect();
    assert_eq!(images, [(dim, 1)]);
    let arrayed: Vec<bool> = tr
        .bindings
        .iter()
        .filter(|b| b.kind == "texture")
        .map(|b| b.arrayed)
        .collect();
    assert_eq!(arrayed, [true]);
}

/// A binding named unsigned is an image of u32, whose texels the registers take as they are
/// (`test_unsigned_texture_is_an_image_of_unsigned_integers`).
#[test]
fn unsigned_texture_is_an_image_of_unsigned_integers() {
    let forms = [
        "implicit-2d",
        "explicit-lod",
        "fetch",
        "gradient",
        "array-fetch",
        "query",
    ];
    for form in forms {
        let (line, binding) = pixel_texture_form(form);
        let program = texture_program(vec![line.line()]);
        let header = fragment_header();
        let plain = graphics(&program, &header, "fragment").unwrap();
        let numbers: Vec<u32> = plain
            .bindings
            .iter()
            .filter(|b| b.kind == "texture")
            .map(|b| b.binding)
            .collect();
        let tr = translate::translate_graphics(
            &program,
            &header,
            "fragment",
            DEFAULT_STEP_LIMIT,
            0xFF,
            &[],
            &numbers,
        )
        .unwrap_or_else(|err| panic!("{form}: {err:?}"));
        validate(&tr.spirv);
        let ops = spirv_ops(&tr.spirv);
        // OpTypeInt 32, unsigned.
        let u32 = ops
            .iter()
            .find(|(opcode, w)| *opcode == 21 && w[1..] == [32, 0])
            .map(|(_, w)| w[0])
            .unwrap();
        // OpTypeImage's sampled type.
        let sampled: Vec<bool> = ops
            .iter()
            .filter(|(opcode, _)| *opcode == 25)
            .map(|(_, w)| w[1] == u32)
            .collect();
        assert_eq!(sampled, [true], "{form}");
        assert_eq!(texture_bindings(&tr), [binding], "{form}");
    }
}

#[test]
fn texture_binding_numbers() {
    let program = texture_program(vec![
        tex("TXQ", 0, 255, 255, 2, 0x24).line(),
        tex("TEX", 0, 4, 5, 255, 0x24)
            .dim("3D")
            .mask(0x1)
            .mods(&["LZ"])
            .line(),
        tex("TEX", 0, 4, 5, 255, 0x20).mask(0x1).line(),
        tex("TEX", 0, 4, 6, 2, 0x20).dim("3D").line(),
    ]);
    let tr = graphics(&program, &fragment_header(), "fragment").unwrap();
    let bindings: Vec<_> = tr.bindings.iter().map(|b| (b.binding, b.kind)).collect();
    assert_eq!(
        bindings,
        [
            (0, "status"),
            (1, "texture"),
            (2, "texture"),
            (3, "texture")
        ]
    );
    assert_eq!(
        texture_bindings(&tr),
        [
            (2, 0x20, "2D", false),
            (2, 0x20, "3D", false),
            (2, 0x24, "3D", false)
        ]
    );
}

#[test]
fn texture_write_mask_two() {
    texture_write_mask(10, 255, 0x5, &[10, 11]);
}

#[test]
fn texture_write_mask_three() {
    texture_write_mask(10, 12, 0xD, &[10, 11, 12]);
}

#[test]
fn texture_write_mask_four() {
    texture_write_mask(10, 12, 0xF, &[10, 11, 12, 13]);
}

#[test]
fn texture_write_mask_discard_first_two() {
    texture_write_mask(255, 12, 0x7, &[12]);
}

fn texture_write_mask(d: u32, d2: u32, mask: u32, written: &[u32]) {
    let header = parse(&pixel_header(&[], 0, 0));
    let program = texture_program(vec![tex("TEX", d, 4, 5, d2, 0x20).mask(mask).line()]);
    let tr = graphics(&program, &header, "fragment").unwrap();
    // Python indexes the first character, which fails on an empty name.
    let regs: BTreeSet<u32> = names(&tr.spirv)
        .iter()
        .filter(|n| {
            let rest = n.get(1..).expect("IndexError: string index out of range");
            n.starts_with('R') && !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit())
        })
        .map(|n| n[1..].parse().unwrap())
        .filter(|r| !(4..10).contains(r))
        .collect();
    assert_eq!(regs, written.iter().copied().collect());
}

#[test]
fn unsupported_texture_forms_offset_with_compare() {
    unsupported_texture_forms(
        tex("TEX", 0, 4, 6, 255, 0x20)
            .mask(0x1)
            .mods(&["LZ", "AOFFI", "DC"]),
        "fragment",
        "0x0060 TEX.LZ.AOFFI.DC RZ, R0, R4, R6, 0x2, 0x8, 2D, 0x1: TEX.AOFFI.LZ of a 2D texture",
    );
}

/// The message holds the repr of Python's Operand dataclass, as Python gives it.
#[test]
fn unsupported_texture_forms_bindless_immediate() {
    unsupported_texture_forms(
        tex("TEX", 0, 4, 5, 255, 0).mods(&["LZ"]).handle("bindless"),
        "fragment",
        "TEX with a handle traced to Operand(kind='imm', value=1056964613, bank=0, index=None, \
         neg=False, abs=False, not_=False, reuse=False, suffix='', extra=None, scale=1, \
         hidden=False)",
    );
}

#[test]
fn unsupported_texture_forms_bindless_bias() {
    unsupported_texture_forms(
        tex("TEX", 0, 4, 5, 255, 0).mods(&["LB"]).handle("bindless"),
        "fragment",
        "bindless TEX.B.LB",
    );
}

#[test]
fn unsupported_texture_forms_bindless_gradient() {
    unsupported_texture_forms(
        tex("TXD", 0, 4, 6, 255, 0).handle("bindless"),
        "fragment",
        "bindless TXD",
    );
}

#[test]
fn unsupported_texture_forms_uniform_register_field() {
    unsupported_texture_forms(
        tex("TEX", 0, 4, 5, 255, 4)
            .mods(&["LZ"])
            .handle("ureg")
            .field(2),
        "fragment",
        "TEX with its handle in a uniform register and 0x2",
    );
}

#[test]
fn unsupported_texture_forms_uniform_register_unwritten() {
    unsupported_texture_forms(
        tex("TEX", 0, 4, 5, 255, 4).mods(&["LZ"]).handle("ureg"),
        "fragment",
        "no instruction writes ureg 4 before 0x60",
    );
}

#[test]
fn unsupported_texture_forms_cube_array() {
    unsupported_texture_forms(
        tex("TEX", 0, 4, 5, 255, 0x20)
            .dim("ARRAY_CUBE")
            .mask(0x1)
            .mods(&["LZ"]),
        "fragment",
        "TEX of a ARRAY_CUBE texture",
    );
}

#[test]
fn unsupported_texture_forms_four_sources() {
    unsupported_texture_forms(
        tex("TEX", 0, 4, 6, 2, 0x20).mods(&["LB", "DC"]),
        "fragment",
        "0x0060 TEX.LB.DC R2, R0, R4, R6, 0x2, 0x8, 2D: TEX with 4 source values",
    );
}

#[test]
fn unsupported_texture_forms_implicit_in_vertex() {
    unsupported_texture_forms(
        tex("TEX", 0, 4, 5, 255, 0x20).mask(0x1),
        "vertex",
        "0x0060 TEX RZ, R0, R4, R5, 0x2, 0x8, 2D, 0x1: TEX with an implicit LOD in a vertex program",
    );
}

fn unsupported_texture_forms(line: Tex, stage: &str, message: &str) {
    let header = if stage == "vertex" {
        parse(&header())
    } else {
        fragment_header()
    };
    assert_err(
        graphics(&texture_program(vec![line.line()]), &header, stage),
        "Unsupported",
        message,
    );
}

#[test]
fn vertex_texture_with_lod_zero() {
    let program = texture_program(vec![
        tex("TEX", 0, 4, 5, 255, 0x20)
            .mask(0x3)
            .mods(&["LZ"])
            .line(),
        tex("TXQ", 2, 255, 255, 255, 0x20).mask(0x3).line(),
    ]);
    let tr = graphics(&program, &parse(&header()), "vertex").unwrap();
    validate(&tr.spirv);
    assert_eq!(texture_bindings(&tr), [(2, 0x20, "2D", false)]);
}

// Quad operations.

/// `SHFL.BFLY PT, R{d}, R{a}, lane, clamp`.
fn shfl_bfly(d: u64, a: u64, lane: u64, clamp: u64) -> Line {
    raw(
        0xF89,
        &[(16, d), (24, a), (40, clamp), (53, lane), (58, 3), (81, 7)],
        7,
    )
}

/// `FSWZADD R{d}, R{a}, R{b}, mode`.
fn fswzadd(d: u64, a: u64, b: u64, mode: u64) -> Line {
    raw(0x822, &[(16, d), (24, a), (32, mode), (64, b)], 7)
}

/// Reads the front face and the fragment's x, and takes its differences across the quad
/// (`QUAD`).
fn quad() -> Vec<Line> {
    vec![
        ipa(0, 0x3FC, "CONSTANT"),
        ipa(1, 0x70, "PASS"),
        shfl_bfly(2, 1, 1, 0x1C03),
        fswzadd(2, 2, 1, 0x66),
        shfl_bfly(3, 1, 2, 0x1C03),
        fswzadd(3, 3, 1, 0x5A),
        exit(),
        bra_self(7),
    ]
}

#[test]
fn front_face_and_quad_ops_are_valid_spirv() {
    let tr = graphics(&instructions(&quad()), &fragment_header(), "fragment").unwrap();
    validate(&tr.spirv);
    assert!(
        spirv_ops(&tr.spirv)
            .iter()
            .any(|&(opcode, _)| opcode == op(Op::GroupNonUniformQuadSwap))
    );
}

/// The pattern of an FSWZADD mode: N or P for each of its 8 bits.
fn fswzadd_pattern(mode: u32) -> String {
    (0..8)
        .map(|i| if mode >> i & 1 != 0 { 'N' } else { 'P' })
        .collect()
}

#[test]
fn fswzadd_lanes() {
    for (mode, lanes) in [
        (0x66, [2, 1, 2, 1]),
        (0x5A, [2, 2, 1, 1]),
        (0x00, [0, 0, 0, 0]),
    ] {
        assert_eq!(
            translate::fswzadd_lanes(&fswzadd_pattern(mode)).unwrap(),
            lanes,
            "mode {mode:#x}"
        );
    }
    for mode in [0x01, 0xFF] {
        assert_err(
            translate::fswzadd_lanes(&fswzadd_pattern(mode)),
            "Unsupported",
            &format!("FSWZADD mode {mode:#04x}, read differently by hardware generations"),
        );
    }
}

#[test]
fn unsupported_quad_forms_lane_4() {
    unsupported_quad_forms(
        shfl_bfly(2, 1, 4, 0x1C03),
        "0x0000 SHFL.BFLY PT, R2, R1, 0x4, 0x1c03: SHFL.BFLY other than a quad swap in a pixel program",
    );
}

#[test]
fn unsupported_quad_forms_whole_warp_clamp() {
    unsupported_quad_forms(
        shfl_bfly(2, 1, 1, 0x1F),
        "0x0000 SHFL.BFLY PT, R2, R1, 0x1, 0x1f: SHFL.BFLY other than a quad swap in a pixel program",
    );
}

#[test]
fn unsupported_quad_forms_front_face_pass() {
    unsupported_quad_forms(
        ipa(0, 0x3FC, "PASS"),
        "0x0000 IPA.PASS R0, a[0x3fc]: IPA.PASS of attribute 0x3fc",
    );
}

fn unsupported_quad_forms(line: Line, message: &str) {
    let program = instructions(&[line, exit(), bra_self(2)]);
    assert_err(
        graphics(&program, &fragment_header(), "fragment"),
        "Unsupported",
        message,
    );
}

// Clip distances.

/// The vertex header with clip distances 0 and 2 among its outputs.
fn clip_header() -> GraphicsHeader {
    let mut header = parse(&header());
    header.output_extra |= 0b101;
    header
}

/// Writes 1.0 to clip distances 0 and 2.
fn clip_lines() -> Vec<Line> {
    vec![
        mov_imm(0, 0x3F800000),
        ast(0x2C0, 0, "", 0xFF),
        ast(0x2C8, 0, "", 0xFF),
        exit(),
        bra_self(4),
    ]
}

#[test]
fn clip_distances() {
    let header = clip_header();
    let tr = graphics(&instructions(&clip_lines()), &header, "vertex").unwrap();
    validate(&tr.spirv);
    let bad = [mov_imm(0, 0), ast(0x2C4, 0, "", 0xFF), exit(), bra_self(3)];
    assert_err(
        graphics(&instructions(&bad), &header, "vertex"),
        "Unsupported",
        "0x0010 AST a[0x2c4], R0: clip distance 1 is not enabled in the header",
    );
}

#[test]
fn clip_distances_the_user_clip_enables_leave_out_are_dropped() {
    let header = clip_header();
    let program = instructions(&clip_lines());
    // OpDecorate BuiltIn ClipDistance.
    let clip_distance = |tr: &Translation| {
        spirv_ops(&tr.spirv)
            .iter()
            .any(|(opcode, w)| *opcode == 71 && w.len() >= 3 && w[1..3] == [11, 3])
    };
    let enabled = |clip_enable| {
        translate::translate_graphics(
            &program,
            &header,
            "vertex",
            DEFAULT_STEP_LIMIT,
            clip_enable,
            &[],
            &[],
        )
        .unwrap()
    };
    let tr = enabled(0b100);
    validate(&tr.spirv);
    assert!(clip_distance(&tr));
    let tr = enabled(0);
    validate(&tr.spirv);
    assert!(!clip_distance(&tr));
}

// Texture handles traced to the constant buffer words they are made of.

/// `ULDC UR{u}, c[0x2][offset]`.
fn uldc(u: u64, offset: u64) -> Line {
    raw(0xAB9, &[(16, u), (38, offset), (54, 2), (73, 4)], 7)
}

/// `LDC R{d}, c[0x2][offset]` under a guard.
fn ldc(d: u64, offset: u64, guard: u8) -> Line {
    raw(
        0xB82,
        &[(16, d), (24, 255), (38, offset), (54, 2), (73, 4)],
        guard,
    )
}

/// `LOP3.LUT R{d}, R{a}, c[0x2][offset], RZ, 0xfc, !PT` under a guard: R{a} OR the word.
fn lop3_or_cbuf(d: u64, a: u64, offset: u64, guard: u8) -> Line {
    raw(
        0xA12,
        &[
            (16, d),
            (24, a),
            (38, offset),
            (54, 2),
            (64, 255),
            (72, 0xFC),
            (81, 7),
            (87, 7),
        ],
        guard,
    )
}

#[test]
fn uniform_register_handle_is_traced_to_its_words_1() {
    uniform_register_handle_is_traced_to_its_words(1);
}

#[test]
fn uniform_register_handle_is_traced_to_its_words_2() {
    uniform_register_handle_is_traced_to_its_words(2);
}

fn uniform_register_handle_is_traced_to_its_words(words: u32) {
    let ulop3 = raw(
        0x292,
        &[
            (16, 6),
            (24, 4),
            (32, 5),
            (64, 63),
            (72, 0xFC),
            (81, 7),
            (87, 7),
        ],
        7,
    );
    let mut lines = if words == 2 {
        vec![uldc(4, 0x30), uldc(5, 0x34), ulop3]
    } else {
        vec![uldc(6, 0x30)]
    };
    lines.extend([
        tex("TEX", 0, 4, 5, 255, 6).handle("ureg").line(),
        tex("TXQ", 2, 255, 255, 255, 6).handle("ureg").line(),
    ]);
    let tr = graphics(&texture_program(lines), &fragment_header(), "fragment").unwrap();
    validate(&tr.spirv);
    let offset2 = if words == 2 { 0x34 } else { -1 };
    assert_eq!(handles(&tr), [(2, 0x30, offset2, "2D")]);
    assert!(has_traced_check(&tr));
}

/// The bindless sample of the bindless tests: `TEX.B.LZ` of a 3D texture whose handle is in R3.
fn bindless_sample() -> Tex {
    tex("TEX", 0, 12, 2, 255, 0)
        .dim("3D")
        .mods(&["LZ"])
        .handle("bindless")
}

#[test]
fn bindless_handle_is_traced_to_its_words_7() {
    bindless_handle_is_traced_to_its_words(7);
}

#[test]
fn bindless_handle_is_traced_to_its_words_0() {
    bindless_handle_is_traced_to_its_words(0);
}

fn bindless_handle_is_traced_to_its_words(guard: u8) {
    let sample = bindless_sample();
    let sample = if guard == 7 {
        sample.line()
    } else {
        sample.raw(guard)
    };
    let program = texture_program(vec![
        mov_imm(12, 0x3F000000),
        mov_imm(13, 0x3F000000),
        mov_imm(2, 0x3F000000),
        ldc(3, 0x40, guard),
        lop3_or_cbuf(3, 3, 0x44, guard),
        sample,
    ]);
    let tr = graphics(&program, &fragment_header(), "fragment").unwrap();
    validate(&tr.spirv);
    assert_eq!(handles(&tr), [(2, 0x40, 0x44, "3D")]);
    assert!(has_traced_check(&tr));
}

#[test]
fn bindless_handle_loaded_under_another_guard_is_unsupported() {
    let program = texture_program(vec![
        mov_imm(12, 0),
        mov_imm(13, 0),
        mov_imm(2, 0),
        ldc(3, 0x40, 0),
        bindless_sample().line(),
    ]);
    assert_err(
        graphics(&program, &fragment_header(), "fragment"),
        "Unsupported",
        "a traced value written under another guard at 0x90",
    );
}

// Votes.

/// `VOTEU.{mode} UPT, UP{up}, P{p}`, of !P{p} with `not_`.
fn voteu(mode: u64, up: u64, p: u64, not_: u64) -> Line {
    raw(
        0x886,
        &[(16, 63), (72, mode), (81, up), (87, p), (90, not_)],
        7,
    )
}

/// `ISETP` that sets P0 from R4 and a word of bank 2 (`ISETP_P0`).
fn isetp_p0() -> Line {
    raw(
        0xA0C,
        &[
            (24, 4),
            (38, 0x20),
            (54, 2),
            (76, 6),
            (81, 0),
            (84, 7),
            (87, 7),
        ],
        7,
    )
}

/// A uniform register handle made under `writer_guard` after a vote of P0 into UP0, and used
/// by a sample under `use_guard` (`voted_handle`).
fn voted_handle(
    mode: u64,
    writer_guard: u8,
    use_guard: u8,
    between: Vec<Line>,
    not_: u64,
) -> Vec<Instruction> {
    let ulop3 = raw(
        0x292,
        &[
            (16, 6),
            (24, 4),
            (32, 5),
            (64, 63),
            (72, 0xFC),
            (81, 7),
            (87, 7),
        ],
        writer_guard,
    );
    let sample = tex("TEX", 0, 4, 5, 255, 6).handle("ureg");
    let mut lines = vec![
        isetp_p0(),
        uldc(4, 0x30),
        uldc(5, 0x34),
        voteu(mode, 0, 0, not_),
        ulop3,
    ];
    lines.extend(between);
    lines.push(sample.raw(use_guard));
    texture_program(lines)
}

#[test]
fn handle_written_under_a_voted_guard_is_traced_all() {
    handle_written_under_a_voted_guard_is_traced(0, 8, 8, 0);
}

#[test]
fn handle_written_under_a_voted_guard_is_traced_any() {
    handle_written_under_a_voted_guard_is_traced(1, 0, 0, 0);
}

#[test]
fn handle_written_under_a_voted_guard_is_traced_all_of_not() {
    handle_written_under_a_voted_guard_is_traced(0, 8, 0, 1);
}

#[test]
fn handle_written_under_a_voted_guard_is_traced_any_of_not() {
    handle_written_under_a_voted_guard_is_traced(1, 0, 8, 1);
}

fn handle_written_under_a_voted_guard_is_traced(
    mode: u64,
    writer_guard: u8,
    use_guard: u8,
    not_: u64,
) {
    let program = voted_handle(mode, writer_guard, use_guard, vec![], not_);
    let tr = graphics(&program, &fragment_header(), "fragment").unwrap();
    validate(&tr.spirv);
    assert_eq!(handles(&tr), [(2, 0x30, 0x34, "2D")]);
    assert!(has_traced_check(&tr));
}

#[test]
fn handle_written_under_a_vote_that_does_not_imply_the_use_is_unsupported_all_use_p() {
    handle_written_under_a_vote_that_does_not_imply_the_use_is_unsupported(0, 8, 0, vec![]);
}

#[test]
fn handle_written_under_a_vote_that_does_not_imply_the_use_is_unsupported_all_writer_up() {
    handle_written_under_a_vote_that_does_not_imply_the_use_is_unsupported(0, 0, 8, vec![]);
}

#[test]
fn handle_written_under_a_vote_that_does_not_imply_the_use_is_unsupported_any_writer_not() {
    handle_written_under_a_vote_that_does_not_imply_the_use_is_unsupported(1, 8, 8, vec![]);
}

#[test]
fn handle_written_under_a_vote_that_does_not_imply_the_use_is_unsupported_any_use_not() {
    handle_written_under_a_vote_that_does_not_imply_the_use_is_unsupported(1, 0, 8, vec![]);
}

#[test]
fn handle_written_under_a_vote_that_does_not_imply_the_use_is_unsupported_eq() {
    handle_written_under_a_vote_that_does_not_imply_the_use_is_unsupported(2, 8, 8, vec![]);
}

#[test]
fn handle_written_under_a_vote_that_does_not_imply_the_use_is_unsupported_p_written_between() {
    handle_written_under_a_vote_that_does_not_imply_the_use_is_unsupported(
        0,
        8,
        8,
        vec![isetp_p0()],
    );
}

fn handle_written_under_a_vote_that_does_not_imply_the_use_is_unsupported(
    mode: u64,
    writer_guard: u8,
    use_guard: u8,
    between: Vec<Line>,
) {
    let program = voted_handle(mode, writer_guard, use_guard, between, 0);
    assert_err(
        graphics(&program, &fragment_header(), "fragment"),
        "Unsupported",
        "a traced value written under another guard at 0xa0",
    );
}

#[test]
fn votes_translate_to_subgroup_votes_0() {
    votes_translate_to_subgroup_votes(0);
}

#[test]
fn votes_translate_to_subgroup_votes_1() {
    votes_translate_to_subgroup_votes(1);
}

#[test]
fn votes_translate_to_subgroup_votes_2() {
    votes_translate_to_subgroup_votes(2);
}

fn votes_translate_to_subgroup_votes(mode: u64) {
    let program = texture_program(vec![
        isetp_p0(),
        raw(0x806, &[(16, 255), (72, mode), (81, 1), (87, 0)], 7),
        voteu(mode, 2, 1, 1),
    ]);
    let tr = graphics(&program, &fragment_header(), "fragment").unwrap();
    validate(&tr.spirv);
    let vote = [
        Op::GroupNonUniformAll,
        Op::GroupNonUniformAny,
        Op::GroupNonUniformAllEqual,
    ][mode as usize];
    let count = spirv_ops(&tr.spirv)
        .iter()
        .filter(|&&(opcode, _)| opcode == op(vote))
        .count();
    assert_eq!(count, 2);
}

#[test]
fn vote_with_a_ballot_is_unsupported() {
    let program = texture_program(vec![raw(0x806, &[(16, 3), (72, 0), (81, 1), (87, 0)], 7)]);
    assert_err(
        graphics(&program, &fragment_header(), "fragment"),
        "Unsupported",
        "0x0060 VOTE.ALL R3, P1, P0: VOTE.ALL writing reg 3",
    );
}

// Texture offsets.

#[test]
fn constant_texture_offset_implicit() {
    constant_texture_offset(&[], 0x8);
}

#[test]
fn constant_texture_offset_lod_zero() {
    constant_texture_offset(&["LZ"], 0xA);
}

fn constant_texture_offset(lod: &[&'static str], mask: u32) {
    let mods = [lod, &["AOFFI"]].concat();
    let program = texture_program(vec![
        mov_imm(10, 0xF1),
        tex("TEX", 0, 4, 10, 255, 0x20).mask(0x1).mods(&mods).line(),
    ]);
    let tr = graphics(&program, &fragment_header(), "fragment").unwrap();
    validate(&tr.spirv);
    let sample = if lod.is_empty() {
        Op::ImageSampleImplicitLod
    } else {
        Op::ImageSampleExplicitLod
    };
    assert_eq!(image_operands(&tr.spirv, sample), [mask]);
    let constants: Vec<Vec<u32>> = spirv_ops(&tr.spirv)
        .iter()
        .filter(|(opcode, _)| *opcode == op(Op::Constant))
        .map(|(_, w)| w[2..].to_vec())
        .collect();
    assert!(constants.contains(&vec![1]), "{constants:?}");
    assert!(constants.contains(&vec![0xFFFFFFFF]), "{constants:?}");
    assert!(has_traced_check(&tr));
}

#[test]
fn texture_offset_computed_at_run_time_is_unsupported() {
    let program = texture_program(vec![
        ldc(10, 0x50, 7),
        tex("TEX", 0, 4, 10, 255, 0x20)
            .mask(0x1)
            .mods(&["LZ", "AOFFI"])
            .line(),
    ]);
    assert_err(
        graphics(&program, &fragment_header(), "fragment"),
        "Unsupported",
        "0x0070 TEX.LZ.AOFFI RZ, R0, R4, R10, 0x2, 0x8, 2D, 0x1: TEX.AOFFI with an offset computed \
         at run time",
    );
}

/// A pixel program of `n` texture uses of distinct handles and dimensions; with its two other
/// variables its interface lists `n + 2`.
fn many_textures(n: u32) -> Vec<Instruction> {
    let dims = ["1D", "2D", "3D", "CUBE"];
    texture_program(
        (0..n)
            .map(|k| {
                tex("TEX", 0, 4, 5, 255, k / 4 * 4)
                    .dim(dims[k as usize % 4])
                    .mask(0x1)
                    .line()
            })
            .collect(),
    )
}

#[test]
fn interface_up_to_the_entry_point_limit() {
    let tr = graphics(&many_textures(65528), &fragment_header(), "fragment").unwrap();
    validate(&tr.spirv);
}

#[test]
fn too_many_interface_variables_for_one_entry_point() {
    assert_err(
        graphics(&many_textures(65529), &fragment_header(), "fragment"),
        "Unsupported",
        "65531 interface variables, more than one entry point holds (65530)",
    );
}
