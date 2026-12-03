//! Compiled NVIDIA GPU shader binaries (magic 0x19866891), as a VZIP archive stores them, and
//! the program header (SPH) of a graphics stage. A port of \`nvshader.py\`.
//!
//! Each binary holds one GPU program in the 128-bit instruction encoding that NVIDIA has used
//! since Volta; the sample's programs are Ampere (SM 8.6-class) code. The layout was worked out
//! from one sample and is described in \`docs/shader-format.md\`. All integers are little-endian:
//!
//! | Offset | Size | Field |
//! |---|---|---|
//! | 0x00 | 4 | [\`MAGIC\`] |
//! | 0x04 | 4 | Code size: program header, instructions and padding |
//! | 0x08 | 4 | Control section size |
//! | 0x0C | 4 | Zero |
//! | 0x10 | 8 | Hash |
//! | 0x18 | code size | Code |
//! | 0x18 + code size | control size | Control section, starting with [\`CONTROL_MAGIC\`] |
//!
//! Vertex and fragment programs start their code with a 0x80-byte program header
//! ([\`GraphicsHeader\`]). Compute programs have none, and [\`parse\`] tells the two apart by
//! whether the first word is a plausible header ([\`ProgramHeader::plausible\`]). A compute
//! program keeps its launch parameters in the control section instead
//! ([\`ShaderBinary::compute_info\`]).
//!
//! Each instruction is 16 bytes, read as two 64-bit halves, low and high. Bits 0-11 of the low
//! half are the opcode ([\`opcode\`]); for arithmetic opcodes bits 0-8 name the operation and
//! bits 9-11 the operand form. A program ends with \`EXIT\` ([\`OP_EXIT\`]), then a \`BRA\` to its
//! own address ([\`is_branch_to_self\`]), then \`NOP\` padding.
//!
//! The readers don't copy: a [\`ShaderBinary\`] holds slices of the bytes given to [\`parse\`],
//! and the program bytes and a compute program's constant data are slices of those.
//!
//! Left out of the port: the Python module's helpers that run NVIDIA's \`nvdisasm\`
//! (\`find_nvdisasm\`, \`Disassembly\`, \`disassemble\` and \`disassembly_lines\`). They serve the
//! \`siicl vzip\` research commands, which stay in Python.

use std::borrow::Cow;

use crate::{Error, Result};

/// The first word of a shader binary.
pub const MAGIC: u32 = 0x1986_6891;
/// [\`MAGIC\`] as the file stores it.
pub const MAGIC_BYTES: [u8; 4] = MAGIC.to_le_bytes();
/// The first word of the control section.
pub const CONTROL_MAGIC: u32 = 0x9876_1234;
/// Bytes of the binary's header, before the code.
pub const HEADER_SIZE: usize = 0x18;
/// Bytes of the shader program header (SPH) that starts the code of a graphics stage.
pub const SPH_SIZE: usize = 0x80;
/// Bytes of one instruction.
pub const INSTRUCTION_SIZE: usize = 16;
/// The program header version of the sample's programs.
pub const SPH_VERSION: u32 = 4;
/// The bytes of the control section that a compute program's launch parameters take.
pub const CONTROL_COMPUTE_END: usize = 0x68;

/// The stages by a program header's shader type.
pub const STAGES: [(u32, &str); 5] = [
    (1, "vertex"),
    (2, "tessellation control"),
    (3, "tessellation evaluation"),
    (4, "geometry"),
    (5, "fragment"),
];

/// The stage a shader type names in [\`STAGES\`], or \`"unknown"\`.
pub fn stage_name(shader_type: u32) -> &'static str {
    STAGES
        .iter()
        .find(|&&(t, _)| t == shader_type)
        .map_or("unknown", |&(_, name)| name)
}

/// \`NOP\`, the padding after a program.
pub const OP_NOP: u32 = 0x918;
/// \`EXIT\`, which ends a thread.
pub const OP_EXIT: u32 = 0x94D;
/// \`BRA\`, the relative branch.
pub const OP_BRA: u32 = 0x947;
/// \`KILL\`, which discards a pixel.
pub const OP_KILL: u32 = 0x95B;
/// \`ULDC\`, which loads a constant into a uniform register (Turing and later).
pub const OP_ULDC: u32 = 0xAB9;

/// Names of opcodes in the 128-bit encoding (bits 0-11 of an instruction). Only opcodes this
/// project has checked are named; [\`opcode_name\`] prints others as hex.
pub const FIXED_NAMES: [(u32, &str); 18] = [
    (0x918, "NOP"),
    (0x94D, "EXIT"),
    (0x947, "BRA"),
    (0x945, "BSSY"),
    (0x941, "BSYNC"),
    (0x919, "S2R"),
    (0xB82, "LDC"),
    (0xAB9, "ULDC"),
    (0x308, "MUFU"),
    (0x326, "IPA"),
    (0x321, "ALD"),
    (0x322, "AST"),
    (0x95B, "KILL"),
    (0xB1D, "BAR"),
    (0x981, "LDG"),
    (0x986, "STG"),
    (0x984, "LDS"),
    (0x988, "STS"),
];

/// Names of ALU opcodes by their low 9 bits, which they keep across operand forms (register,
/// immediate, constant buffer, uniform register); bits 9-11 select the form.
pub const ALU_NAMES: [(u32, &str); 10] = [
    (0x002, "MOV"),
    (0x00B, "FSETP"),
    (0x00C, "ISETP"),
    (0x010, "IADD3"),
    (0x012, "LOP3"),
    (0x019, "SHF"),
    (0x020, "FMUL"),
    (0x021, "FADD"),
    (0x023, "FFMA"),
    (0x024, "IMAD"),
];

/// The 2-bit input kinds of a pixel program's attribute components: unused, constant (flat),
/// perspective and screen linear.
pub const PIXEL_INTERPOLATION: [&str; 4] = ["", "constant", "perspective", "linear"];

/// The opcode of an instruction: bits 0-11 of its low half.
pub fn opcode(word_lo: u64) -> u32 {
    (word_lo & 0xFFF) as u32
}

/// The name of an opcode, or \`0x\` and three hex digits for one this project hasn't named.
pub fn opcode_name(op: u32) -> Cow<'static, str> {
    let find = |table: &[(u32, &'static str)], op| {
        table.iter().find(|&&(o, _)| o == op).map(|&(_, name)| name)
    };
    if let Some(name) = find(&FIXED_NAMES, op) {
        return Cow::Borrowed(name);
    }
    if (1..=6).contains(&(op >> 9))
        && let Some(name) = find(&ALU_NAMES, op & 0x1FF)
    {
        return Cow::Borrowed(name);
    }
    Cow::Owned(format!("0x{op:03x}"))
}

/// Whether an instruction is a \`BRA\` with a relative target of -16 bytes, the loop that ends
/// every program.
pub fn is_branch_to_self(word_lo: u64) -> bool {
    opcode(word_lo) == OP_BRA && word_lo >> 32 == 0xFFFF_FFF0
}

fn u16_at(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([data[offset], data[offset + 1]])
}

fn u32_at(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().expect("4 bytes"))
}

fn u64_at(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(data[offset..offset + 8].try_into().expect("8 bytes"))
}

/// The fields of the first word of a shader program header (SPH).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramHeader {
    /// 1 for vertex, tessellation and geometry programs; 2 for pixel programs.
    pub sph_type: u32,
    pub version: u32,
    /// The stage, as [\`STAGES\`] numbers it.
    pub shader_type: u32,
    /// Multiple render targets are enabled.
    pub mrt_enable: bool,
    /// The program may discard pixels.
    pub kills_pixels: bool,
}

impl ProgramHeader {
    /// Splits the first word of a program header into its fields.
    pub fn from_word(w: u32) -> Self {
        Self {
            sph_type: w & 0x1F,
            version: (w >> 5) & 0x1F,
            shader_type: (w >> 10) & 0xF,
            mrt_enable: (w >> 14) & 1 != 0,
            kills_pixels: (w >> 15) & 1 != 0,
        }
    }

    /// Whether the word can start a program header: a known header type, version
    /// [\`SPH_VERSION\`] and a stage in [\`STAGES\`]. The first instruction of a compute program
    /// can look like a header type, but not like this.
    pub fn plausible(&self) -> bool {
        matches!(self.sph_type, 1 | 2)
            && self.version == SPH_VERSION
            && STAGES.iter().any(|&(t, _)| t == self.shader_type)
    }
}

/// The whole program header (SPH) of a graphics stage: 0x80 bytes before the instructions.
///
/// The layout is public (NVIDIA's shader program header description; Mesa's nak and yuzu read
/// it the same way). Five common words come first:
///
/// - word 0: bits 0-4 header type (1 vertex, tessellation and geometry; 2 pixel), 5-9
///   version, 10-13 stage, 14 multiple render targets, 15 the program kills pixels, 16 global
///   stores, 26 loads or stores, 27 64-bit floats, 28-31 stream output mask.
/// - words 1-3: bits 0-23 local memory sizes (low, high, call/return stack); word 1 bits 24-31
///   per-patch attribute count, word 2 bits 24-31 threads per input primitive, word 3 bits
///   24-27 output topology.
/// - word 4: bits 0-11 maximum output vertices, 12-19 and 24-31 the first and last stored
///   attribute (store requests).
///
/// Then the input map at 0x14 and, for vertex-type programs, the output map at 0x32. An
/// attribute map has the same parts in both:
///
/// - 3 bytes of system values A (tessellation factors; not decoded here) and 1 byte of system
///   values B: bit 0 primitive id, 1 layer, 2 viewport index, 3 point size, 4-7 the position's
///   x, y, z and w.
/// - the 32 generic attributes, 4 components each. A vertex-type map gives one bit per
///   component: 16 bytes, two attributes per byte, low nibble first, bit 0 = x. A pixel input
///   map gives each component a 2-bit interpolation kind: 32 bytes, bits 0-1 x to 6-7 w, kinds
///   0 unused, 1 constant (flat), 2 perspective, 3 screen linear.
/// - 2 bytes of fixed-function colours, then 2 bytes of system values C: bits 0-7 clip
///   distances, 8-9 point sprite s and t, 10 fog coordinate, 12-13 tessellation u and v, 14
///   instance id, 15 vertex id.
/// - fixed-function texture coordinates and padding: 6 bytes in a vertex-type map, 12 in a
///   pixel input map.
///
/// A pixel program's output map at 0x48 is a word with 4 component bits per colour target
/// (target 0 in bits 0-3), then a word with bit 0 sample mask and bit 1 depth.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphicsHeader {
    pub program: ProgramHeader,
    /// Bytes of local memory per thread (the low and high sizes).
    pub local_memory: u32,
    /// System values B of the input map.
    pub input_system: u8,
    /// Component masks of the 32 generic attributes read.
    pub inputs: [u8; 32],
    /// System values C of the input map.
    pub input_extra: u16,
    /// Vertex types: system values B of the output map; 0 for a pixel program.
    pub output_system: u8,
    /// Vertex types: component masks of the 32 generic attributes written; all 0 for a pixel
    /// program.
    pub outputs: [u8; 32],
    /// Vertex types: system values C of the output map; 0 for a pixel program.
    pub output_extra: u16,
    /// Pixel: the program writes the sample mask.
    pub sample_mask: bool,
    /// Pixel: the program writes depth.
    pub depth: bool,
    pixel: bool,
    interpolation: [[&'static str; 4]; 32],
    targets: [u8; 8],
}

impl GraphicsHeader {
    /// Reads the program header at the start of \`data\`, which may go on past it.
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < SPH_SIZE {
            return Err(Error::shader(format!(
                "a program header is {SPH_SIZE:#x} bytes, not {:#x}",
                data.len()
            )));
        }
        let word0 = u32_at(data, 0);
        let program = ProgramHeader::from_word(word0);
        if !program.plausible() {
            return Err(Error::shader(format!(
                "not a graphics program header (first word {word0:#010x})"
            )));
        }
        let local_memory = (u32_at(data, 4) & 0xFF_FFFF) + (u32_at(data, 8) & 0xFF_FFFF);
        let mut header = Self {
            program,
            local_memory,
            input_system: data[0x17],
            inputs: [0; 32],
            input_extra: 0,
            output_system: 0,
            outputs: [0; 32],
            output_extra: 0,
            sample_mask: false,
            depth: false,
            pixel: program.sph_type == 2,
            interpolation: [[""; 4]; 32],
            targets: [0; 8],
        };
        if header.pixel {
            let attributes = header.interpolation.iter_mut().zip(&mut header.inputs);
            for ((kinds, mask), &byte) in attributes.zip(&data[0x18..0x38]) {
                for (c, kind) in kinds.iter_mut().enumerate() {
                    *kind = PIXEL_INTERPOLATION[usize::from((byte >> (2 * c)) & 3)];
                    if !kind.is_empty() {
                        *mask |= 1 << c;
                    }
                }
            }
            header.input_extra = u16_at(data, 0x3A);
            let colour_bits = u32_at(data, 0x48);
            for (t, mask) in header.targets.iter_mut().enumerate() {
                *mask = ((colour_bits >> (4 * t)) & 0xF) as u8;
            }
            let special = u32_at(data, 0x4C);
            header.sample_mask = special & 1 != 0;
            header.depth = special & 2 != 0;
        } else {
            nibbles(&data[0x18..0x28], &mut header.inputs);
            header.input_extra = u16_at(data, 0x2A);
            header.output_system = data[0x35];
            nibbles(&data[0x36..0x46], &mut header.outputs);
            header.output_extra = u16_at(data, 0x48);
        }
        Ok(header)
    }

    /// Pixel: the interpolation kind of each component of the 32 generic attributes, from
    /// [\`PIXEL_INTERPOLATION\`]. Empty for vertex types.
    pub fn interpolation(&self) -> &[[&'static str; 4]] {
        if self.pixel { &self.interpolation } else { &[] }
    }

    /// Pixel: component masks of the 8 colour targets written. Empty for vertex types.
    pub fn targets(&self) -> &[u8] {
        if self.pixel { &self.targets } else { &[] }
    }

    /// The stage that the header names, or \`"unknown"\`.
    pub fn stage(&self) -> &'static str {
        stage_name(self.program.shader_type)
    }

    /// Component mask of the position read (a pixel program's fragment coordinates).
    pub fn input_position(&self) -> u8 {
        self.input_system >> 4
    }

    /// Vertex types: component mask of the position written.
    pub fn output_position(&self) -> u8 {
        self.output_system >> 4
    }

    /// The program reads the vertex id.
    pub fn vertex_id(&self) -> bool {
        (self.input_extra >> 15) & 1 != 0
    }

    /// The program reads the instance id.
    pub fn instance_id(&self) -> bool {
        (self.input_extra >> 14) & 1 != 0
    }

    /// Bit i: the program writes clip distance i (vertex types).
    pub fn clip_distances(&self) -> u8 {
        (self.output_extra & 0xFF) as u8
    }

    /// The program writes the point size.
    pub fn point_size(&self) -> bool {
        (self.output_system >> 3) & 1 != 0
    }
}

/// Fills \`masks\` with the 4-bit masks of \`data\`, two per byte, low nibble first.
fn nibbles(data: &[u8], masks: &mut [u8; 32]) {
    for (i, mask) in masks.iter_mut().enumerate() {
        *mask = (data[i / 2] >> (4 * (i % 2))) & 0xF;
    }
}

/// A shader binary, borrowing the bytes it was read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderBinary<'a> {
    pub code_size: u32,
    pub control_size: u32,
    pub hash: u64,
    /// The first word of the program header of a graphics stage; \`None\` for a compute program.
    pub header: Option<ProgramHeader>,
    /// The instruction words, after the program header if there is one.
    pub code: &'a [u8],
    pub control: &'a [u8],
}

impl<'a> ShaderBinary<'a> {
    /// The stage that the program header names, \`"unknown"\`, or \`"compute"\` without a header.
    pub fn stage(&self) -> &'static str {
        self.header
            .map_or("compute", |header| stage_name(header.shader_type))
    }

    /// Whether the control section starts with [\`CONTROL_MAGIC\`].
    pub fn control_magic_ok(&self) -> bool {
        self.control.starts_with(&CONTROL_MAGIC.to_le_bytes())
    }

    /// The (low, high) 64-bit halves of each instruction, up to the \`BRA\` that ends the
    /// program.
    ///
    /// Fails with a \`ShaderError\` if the program has no \`EXIT\` followed by a \`BRA\` to itself.
    pub fn instructions(&self) -> Result<Vec<(u64, u64)>> {
        Ok(self
            .program_bytes()?
            .as_chunks::<INSTRUCTION_SIZE>()
            .0
            .iter()
            .map(|insn| (u64_at(insn, 0), u64_at(insn, 8)))
            .collect())
    }

    /// The program's instructions, up to the \`BRA\` that ends it: the code without the padding
    /// after it. Fails like [\`Self::instructions\`].
    pub fn program_bytes(&self) -> Result<&'a [u8]> {
        let mut seen_exit = false;
        for (i, insn) in self
            .code
            .as_chunks::<INSTRUCTION_SIZE>()
            .0
            .iter()
            .enumerate()
        {
            let lo = u64_at(insn, 0);
            if opcode(lo) == OP_EXIT {
                seen_exit = true;
            } else if seen_exit && is_branch_to_self(lo) {
                return Ok(&self.code[..(i + 1) * INSTRUCTION_SIZE]);
            }
        }
        Err(Error::shader(
            "program has no EXIT followed by a BRA to itself",
        ))
    }

    /// The launch parameters that a compute program's control section holds
    /// (\`docs/shader-format.md\`).
    pub fn compute_info(&self) -> Result<ComputeInfo<'a>> {
        if self.header.is_some() {
            return Err(Error::shader(format!(
                "a {} program has no compute parameters",
                self.stage()
            )));
        }
        let control = self.control;
        if control.len() < CONTROL_COMPUTE_END {
            return Err(Error::shader(format!(
                "control section is {} bytes, too short for compute parameters",
                control.len()
            )));
        }
        let (const_offset, const_size) = (u32_at(control, 0x38), u32_at(control, 0x3C));
        let registers = u32_at(control, 0x4C);
        let local = [
            u32_at(control, 0x58),
            u32_at(control, 0x5C),
            u32_at(control, 0x60),
        ];
        let shared = u32_at(control, 0x64);
        if u64::from(const_offset) + u64::from(const_size) > self.code.len() as u64 {
            return Err(Error::shader(format!(
                "constant data {const_offset:#x}+{const_size:#x} is outside the code"
            )));
        }
        if local.contains(&0) {
            let [x, y, z] = local;
            return Err(Error::shader(format!(
                "workgroup size ({x}, {y}, {z}) has a zero dimension"
            )));
        }
        let start = const_offset as usize;
        Ok(ComputeInfo {
            local_size: local,
            shared_size: shared,
            registers,
            constants: &self.code[start..start + const_size as usize],
        })
    }
}

/// Launch parameters of a compute program (\`docs/shader-format.md\`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeInfo<'a> {
    /// Threads per workgroup in x, y and z.
    pub local_size: [u32; 3],
    /// Bytes of shared memory per workgroup.
    pub shared_size: u32,
    /// General registers per thread.
    pub registers: u32,
    /// Constant data that the program reads as constant buffer 1.
    pub constants: &'a [u8],
}

/// Reads a shader binary, borrowing \`data\`.
///
/// Fails with a \`ShaderError\` when the magic is wrong or the sizes in the header don't add up
/// to the length of \`data\`.
pub fn parse(data: &[u8]) -> Result<ShaderBinary<'_>> {
    if data.len() < HEADER_SIZE || data[..4] != MAGIC_BYTES {
        return Err(Error::shader(
            "not a shader binary (magic is not 0x19866891)",
        ));
    }
    let code_size = u32_at(data, 4);
    let control_size = u32_at(data, 8);
    if HEADER_SIZE as u64 + u64::from(code_size) + u64::from(control_size) != data.len() as u64 {
        return Err(Error::shader(format!(
            "sizes in the header ({code_size:#x} + {control_size:#x}) do not match the file"
        )));
    }
    let code_end = HEADER_SIZE + code_size as usize;
    let mut code = &data[HEADER_SIZE..code_end];
    let header = (code.len() >= 4)
        .then(|| ProgramHeader::from_word(u32_at(code, 0)))
        .filter(|header| header.plausible() && code.len() >= SPH_SIZE);
    if header.is_some() {
        code = &code[SPH_SIZE..];
    }
    Ok(ShaderBinary {
        code_size,
        control_size,
        hash: u64_at(data, 0x10),
        header,
        code,
        control: &data[code_end..],
    })
}
