//! The program helpers of the executor's Vulkan backend: the translation of the programs of
//! draws and dispatches to SPIR-V, and the stopgap that carries out an image upscale as a copy.
//!
//! A port of the shader helpers of siicl's Python module `gpuvk`, the executor's Vulkan backend,
//! which carries out the 3D engine's clears and draws on images of a Vulkan device. A draw's
//! vertex and pixel programs are translated to SPIR-V ([`translate_program`]) once per program
//! address and code, with the descriptors of their buffers moved to the set of their stage
//! ([`STAGES`], [`with_descriptor_set`]). A compute dispatch launched by an inline QMD runs its
//! translated program ([`translate_compute`]); one siicl can't translate that has the bindings of
//! an image upscale is carried out as a filtered scaled copy of its texture into its image
//! ([`scaled_copy_shape`], [`scale_factor`]). Devices, images and pipelines stay in the runtime.
//!
//! Errors have the text the Python module gives, so that `boot.log` reads the same.

use crate::nvshader::{ComputeInfo, GraphicsHeader, INSTRUCTION_SIZE, SPH_SIZE};
use crate::sass::{self, Instruction};
use crate::spirv::capability;
use crate::translate::{self, Binding, DEFAULT_STEP_LIMIT, Translation};
use crate::{Error, Result};

/// Each program kind: its name, the translator's stage and the descriptor set of its buffers.
///
/// Python's table also holds the Vulkan stage bit, which belongs to the runtime.
pub const STAGES: [(&str, &str, u32); 2] = [("vertex", "vertex", 0), ("pixel", "fragment", 1)];

/// Bytes of code read before a program without an end is given up.
pub const MAX_PROGRAM: usize = 0x40000;

/// A graphics program translated for draws, or why it is not.
///
/// The SPIR-V's buffers are in the descriptor set of its stage ([`STAGES`]), at the bindings
/// `bindings` lists.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shader {
    /// "vertex" or "pixel".
    pub kind: &'static str,
    /// The module's binary encoding; empty when the program is not translated.
    pub spirv: Vec<u8>,
    /// The descriptors the module expects, in binding order.
    pub bindings: Vec<Binding>,
    /// Vertex programs: the attribute locations they read.
    pub inputs: Vec<u32>,
    /// Pixel programs: the component mask of each colour target they write.
    pub targets: Vec<u8>,
    /// It samples textures.
    pub textures: bool,
    /// It writes clip distances, which need the device's shaderClipDistance.
    pub clips: bool,
    /// Why the program is not translated, as `"{type}: {message}"`; empty when it is.
    pub error: String,
}

impl Shader {
    /// A shader of `kind` with the Python dataclass's defaults for every other field.
    pub const fn new(kind: &'static str) -> Self {
        Self {
            kind,
            spirv: Vec::new(),
            bindings: Vec::new(),
            inputs: Vec::new(),
            targets: Vec::new(),
            textures: false,
            clips: false,
            error: String::new(),
        }
    }
}

/// The two little-endian words of an instruction of exactly 16 bytes.
fn instruction_words(bytes: &[u8; INSTRUCTION_SIZE]) -> (u64, u64) {
    let (lo, hi) = bytes.split_at(8);
    (
        u64::from_le_bytes(lo.try_into().expect("8 bytes")),
        u64::from_le_bytes(hi.try_into().expect("8 bytes")),
    )
}

/// Decodes every instruction of `code`, a program without its header, as Python's list of
/// `sass.decode(*struct.unpack_from("<QQ", code, i), i)` over `range(0, len(code), 16)` does (in
/// `translate_compute`, and `decode` of `scripts/shader_check.py`): a partial last instruction is
/// `struct.error`, whose class name is `error`.
pub fn decode_all(code: &[u8]) -> Result<Vec<Instruction>> {
    let (whole, rest) = code.as_chunks::<INSTRUCTION_SIZE>();
    let mut instructions = Vec::with_capacity(whole.len());
    for (n, bytes) in whole.iter().enumerate() {
        let (lo, hi) = instruction_words(bytes);
        instructions.push(sass::decode(lo, hi, (n * INSTRUCTION_SIZE) as u32)?);
    }
    if !rest.is_empty() {
        let offset = code.len() - rest.len();
        return Err(Error::new(
            "error",
            format!(
                "unpack_from requires a buffer of at least {} bytes for unpacking 16 bytes at \
                 offset {offset} (actual buffer size is {})",
                offset + INSTRUCTION_SIZE,
                code.len()
            ),
        ));
    }
    Ok(instructions)
}

/// Whether a program, its header followed by its code, has a BRX (opcode 0x949).
///
/// Python's `_has_brx`. It looks at each whole instruction after the header.
pub fn has_brx(data: &[u8]) -> bool {
    data.get(SPH_SIZE..).is_some_and(|code| {
        code.as_chunks::<INSTRUCTION_SIZE>()
            .0
            .iter()
            .any(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]) & 0xFFF == 0x949)
    })
}

/// Python's `repr` of a string: in single quotes, or in double quotes when it holds a single
/// quote and no double quote, with backslashes, the quote and the characters below U+00AE that
/// Python doesn't print escaped. Characters from U+00AE on are kept as they are: Python escapes the
/// ones it doesn't print, which would need Unicode's tables (a kind is always an ASCII name).
fn py_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || (0x7F..=0xA0).contains(&(c as u32)) || c == '\u{AD}' => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// The header and translation of a graphics program, or why it is not translated.
fn translate_graphics_program(
    data: &[u8],
    stage: &str,
    clip_enable: u32,
    constants: &[u8],
    unsigned: &[u32],
) -> Result<(GraphicsHeader, Translation)> {
    let header = GraphicsHeader::parse(&data[..data.len().min(SPH_SIZE)])?;
    let instructions = decode_all(data.get(SPH_SIZE..).unwrap_or_default())?;
    let tr = translate::translate_graphics(
        &instructions,
        &header,
        stage,
        DEFAULT_STEP_LIMIT,
        clip_enable,
        constants,
        unsigned,
    )?;
    Ok((header, tr))
}

/// Translate a vertex or pixel program, its header followed by its code, for draws, with the user
/// clip distances `clip_enable` enables.
///
/// `kind` is "vertex" or "pixel". `constants` is its constant buffer 1, where the compiler puts
/// the program's own constant data, such as BRX's jump tables. The texture bindings numbered in
/// `unsigned` sample views of unsigned integers, such as the stencil of a depth-stencil surface.
/// Python's defaults are a clip_enable of 0xFF, no constants and no unsigned textures.
///
/// A program the translator fails on is a [`Shader`] with an error, not an [`Err`]. As in Python,
/// an [`Err`] is a `KeyError` for a kind not in [`STAGES`], or an error of
/// [`with_descriptor_set`] or [`capabilities`] on the module, which a translation never gives.
pub fn translate_program(
    data: &[u8],
    kind: &str,
    clip_enable: u32,
    constants: &[u8],
    unsigned: &[u32],
) -> Result<Shader> {
    let Some(&(kind, stage, number)) = STAGES.iter().find(|stage| stage.0 == kind) else {
        return Err(Error::new("KeyError", py_repr(kind)));
    };
    let (header, mut tr) =
        match translate_graphics_program(data, stage, clip_enable, constants, unsigned) {
            Ok(translated) => translated,
            Err(err) => {
                return Ok(Shader {
                    error: err.described(),
                    ..Shader::new(kind)
                });
            }
        };
    // Python reads the capabilities of the unchanged module. The change can't reach them: it only
    // rewrites operands of OpDecorate instructions, which come after the OpCapability ones.
    with_descriptor_set(&mut tr.spirv, number)?;
    let mut clips = false;
    each_capability(&tr.spirv, |found| {
        clips |= found == capability::ClipDistance
    })?;
    Ok(Shader {
        kind,
        textures: tr.bindings.iter().any(|b| b.kind == "texture"),
        spirv: tr.spirv,
        bindings: tr.bindings,
        inputs: (0u32..)
            .zip(header.inputs)
            .filter_map(|(location, mask)| (mask != 0).then_some(location))
            .collect(),
        targets: header.targets().to_vec(),
        clips,
        error: String::new(),
    })
}

/// The fields of a QMD (Python's `gpu.Qmd`) that [`translate_compute`] reads: the launch shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Launch {
    /// Threads per workgroup in x, y and z (`qmd.block`).
    pub block: [u32; 3],
    /// Bytes of shared memory per workgroup (`qmd.shared_size`).
    pub shared_size: u32,
    /// General registers per thread (`qmd.registers`).
    pub registers: u32,
}

/// Translate a compute program, its code without a header, for a QMD's launch shape, or say
/// why it is not run.
///
/// `launch` holds the QMD's block, shared_size and registers; the program gets no constant
/// data. The [`Err`] is the reason, as Python's function returns it.
pub fn translate_compute(code: &[u8], launch: &Launch) -> Result<Translation, String> {
    let instructions =
        decode_all(code).map_err(|err| format!("instruction not decoded: {}", err.described()))?;
    let info = ComputeInfo {
        local_size: launch.block,
        shared_size: launch.shared_size,
        registers: launch.registers,
        constants: &[],
    };
    let tr = translate::translate(&instructions, &info, DEFAULT_STEP_LIMIT, false)
        .map_err(|err| format!("program not translated: {}", err.described()))?;
    if tr.bindings.iter().any(|b| b.kind == "texture") {
        return Err("program samples textures: not bound for dispatches yet".to_owned());
    }
    Ok(tr)
}

// A STOPGAP until siicl translates every compute program: one it can't translate whose only
// resources are one 2D colour texture it samples and one 2D image it stores, larger than the
// texture by the same whole factor on both axes, is taken for an image upscale (such as one written
// with tensor instructions) and carried out as a filtered scaled copy of the texture into the image.

/// The instructions that write to memory other than through an image (Python's `_GLOBAL_WRITES`).
const GLOBAL_WRITES: [&str; 7] = ["ST", "STG", "ATOM", "ATOMG", "RED", "SURED", "SUATOM"];

/// A compute program carried out as a scaled copy: where its texture and image handles are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScaledCopy {
    /// Constant buffer bank, byte offset and offset2 of the texture handle.
    pub texture: (i64, i64, i64),
    /// The image's handle: constant buffer bank and word.
    pub surface: (i64, i64),
}

/// The handles of a compute program, its code without a header, that has the bindings of an
/// image upscale: one 2D texture without a compare, one 2D image with plain stores, and no other
/// writes to memory. Instructions siicl can't decode are passed over.
pub fn scaled_copy_shape(code: &[u8]) -> Option<ScaledCopy> {
    let instructions: Vec<Instruction> = code
        .as_chunks::<INSTRUCTION_SIZE>()
        .0
        .iter()
        .enumerate()
        .filter_map(|(n, bytes)| {
            let (lo, hi) = instruction_words(bytes);
            sass::decode(lo, hi, (n * INSTRUCTION_SIZE) as u32).ok()
        })
        .collect();
    if instructions
        .iter()
        .any(|ins| GLOBAL_WRITES.contains(&ins.name))
    {
        return None;
    }
    let textures = translate::textures(&instructions).ok()?;
    let stores = translate::surfaces(&instructions).ok()?;
    let ([(bank, offset, offset2, dim, shadow)], [(handle, (surface_dim, _))]) =
        (textures.as_slice(), stores.as_slice())
    else {
        return None;
    };
    if *dim != "2D" || *shadow || *surface_dim != "2D" {
        return None;
    }
    Some(ScaledCopy {
        texture: (*bank, *offset, *offset2),
        surface: *handle,
    })
}

/// The whole factor, 2 or more, a target (width, height) is larger than a source by on both
/// axes, or None.
pub fn scale_factor(source: (u32, u32), target: (u32, u32)) -> Option<u32> {
    let ((sw, sh), (tw, th)) = (source, target);
    if sw == 0 || sh == 0 || tw % sw != 0 || th % sh != 0 || tw / sw != th / sh || tw / sw < 2 {
        return None;
    }
    Some(tw / sw)
}

const OP_CAPABILITY: u32 = 17;
const OP_DECORATE: u32 = 71;
const DESCRIPTOR_SET: u32 = 34;

/// The number of 32-bit words of a module, or Python's error for `array("I", module)`.
fn word_count(module: &[u8]) -> Result<usize> {
    if !module.len().is_multiple_of(4) {
        return Err(Error::new(
            "ValueError",
            "bytes length not a multiple of item size",
        ));
    }
    Ok(module.len() / 4)
}

/// The word at index `i` of a module, which must be in it.
fn word(module: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(module[4 * i..4 * i + 4].try_into().expect("4 bytes"))
}

fn index_error() -> Error {
    Error::new("IndexError", "array index out of range")
}

/// Calls `found` with each capability of a module's OpCapability instructions, which come first.
fn each_capability(module: &[u8], mut found: impl FnMut(u32)) -> Result<()> {
    let n = word_count(module)?;
    let mut i = 5;
    while i < n && word(module, i) & 0xFFFF == OP_CAPABILITY {
        if i + 1 >= n {
            return Err(index_error());
        }
        found(word(module, i + 1));
        i += (word(module, i) >> 16).max(1) as usize;
    }
    Ok(())
}

/// The capabilities a SPIR-V module declares (its OpCapability instructions, which come first),
/// sorted, each once.
///
/// As in Python, a module whose length is not a whole number of words is a `ValueError`, and an
/// OpCapability cut off by the end an `IndexError`.
pub fn capabilities(module: &[u8]) -> Result<Vec<u32>> {
    let mut found = Vec::new();
    each_capability(module, |capability| found.push(capability))?;
    found.sort_unstable();
    found.dedup();
    Ok(found)
}

/// Walks a module's instructions from the end of its header as Python's `with_descriptor_set`
/// does, and sets each DescriptorSet decoration to `number` when it is given; without it the walk
/// only gives the error Python's walk would.
fn set_descriptor_sets(module: &mut [u8], n: usize, number: Option<u32>) -> Result<()> {
    let mut i = 5;
    while i < n {
        let head = word(module, i);
        let (count, op) = ((head >> 16) as usize, head & 0xFFFF);
        if op == OP_DECORATE && count == 4 {
            if i + 2 >= n {
                return Err(index_error());
            }
            if word(module, i + 2) == DESCRIPTOR_SET {
                if i + 3 >= n {
                    return Err(Error::new(
                        "IndexError",
                        "array assignment index out of range",
                    ));
                }
                if let Some(number) = number {
                    module[4 * (i + 3)..4 * (i + 4)].copy_from_slice(&number.to_le_bytes());
                }
            }
        }
        i += count.max(1);
    }
    Ok(())
}

/// Changes every DescriptorSet decoration of a SPIR-V module to `number`, in place.
///
/// Python returns a changed copy. Its errors are kept: a module whose length is not a whole number
/// of words is a `ValueError`, and an OpDecorate cut off by the end an `IndexError`. The module
/// is walked once to find an error before it is changed, so on an error it is left as it was, as
/// Python leaves its input.
pub fn with_descriptor_set(spirv: &mut [u8], number: u32) -> Result<()> {
    let n = word_count(spirv)?;
    set_descriptor_sets(spirv, n, None)?;
    set_descriptor_sets(spirv, n, Some(number))
}
