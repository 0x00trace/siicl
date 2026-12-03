//! Translate compute programs to SPIR-V for Vulkan.
//!
//! `translate(instructions, info)` returns a Translation: a SPIR-V module and the
//! resource bindings it expects. SPIR-V requires structured control flow, so the
//! program's branches become a loop around a switch on a block number: each case
//! runs one basic block of the original program and stores the number of the
//! next one. That works for any branch pattern, and it gives a place to count
//! steps, so a program that loops on its inputs stops after a limit.
//!
//! What each instruction computes follows siicl.interp (docs/interpreter.md), the
//! reference that translations are checked against. Instructions, modifiers and
//! operands without a translation raise Unsupported.
//!
//! # SPIR-V translation
//!
//! `siicl.translate` turns a compute program into a SPIR-V 1.5 module for Vulkan 1.2. `translate(instructions, info)` takes the decoded instructions ([sass-decoder.md](sass-decoder.md)) and the launch parameters from the control section ([shader-format.md](shader-format.md)). It returns a `Translation`: the module, the descriptor bindings the module expects, and the workgroup size. `siicl.spirv` builds the module's binary encoding, with no packages outside the standard library.
//!
//! The translation is checked against the reference interpreter on a GPU; see [gpu-check.md](gpu-check.md).
//! ## Program structure
//!
//! SPIR-V requires structured control flow, and a compiled program's branches can form any pattern. So the translation splits the program into basic blocks and runs them from a loop around a switch on a block number:
//!
//! - Each case runs one basic block and stores the number of the next one. A branch stores its target, or the next block when it isn't taken. `EXIT` stores a number that ends the loop.
//! - The loop counts the blocks each thread runs. At the step limit (a million by default) the thread stops and sets a bit in the status buffer, so a program that loops on its inputs can't hang the GPU.
//! - Registers, predicates and uniform registers become function variables, initialised to zero as the interpreter does. The driver's compiler keeps them in registers.
//!
//! ## Resources
//!
//! All descriptors are in set 0:
//!
//! | Binding | Resource |
//! |---|---|
//! | 0 | Status buffer: a word of flags (bit 0: a thread reached the step limit), the number of logged `MUFU` results, then the log |
//! | 1 and up | One storage buffer of 32-bit words for each constant buffer bank the program reads, in bank order. Bank 1 holds the program's constant data. |
//! | after those | One storage image for each surface handle, in handle order: R32ui for a surface with atomic operations, Rgba32ui for the others |
//!
//! Shared memory becomes a workgroup array of 32-bit words, with the size from the control section. `Translation.bindings` lists the bindings with their bank or handle, so a runner can fill them.
//!
//! ## Rules
//!
//! Each instruction computes what the interpreter computes. Some cases need care:
//!
//! - Floating-point results must not be fused or reordered. Every `OpFAdd`, `OpFSub` and `OpFMul` has the `NoContraction` decoration, and the module asks for `SignedZeroInfNanPreserve`.
//! - `FTZ`, `SAT`, `FMNMX` and the float comparisons of `FSETP` and `FSET` work on the bits with integer instructions, so their handling of subnormal numbers, NaN and -0 doesn't depend on the driver. `FRND` and `F2I` round a subnormal input on its bits too.
//! - `FMUL.RZ` and `FADD.RZ` compute the result rounded to nearest and its exact error (with a fused multiply-add for `FMUL`, and the TwoSum sequence for `FADD`), and step one unit toward zero when the error points that way.
//! - `F2I` compares the rounded value with the limits of the integer type before converting, because SPIR-V leaves out-of-range conversions undefined.
//! - `IADD3`, `LEA`, `SHF` and `PRMT` compute with 64-bit integers, so their carries and funnel shifts are exact.
//! - `MUFU` uses the GLSL.std.450 functions. `MUFU.SIN` and `MUFU.COS` take turns, so the translation takes away whole turns (which is exact) and multiplies by 2*pi. The GPU computes approximations, so the translation can log each input and result for the check.
//! - Constant buffer reads check the buffer's length, and surface instructions check the image's size, so a read outside returns 0 and a store outside is dropped, as in the interpreter.
//! - `BAR.SYNC` becomes `OpControlBarrier` with workgroup scope. `BSSY`, `BSYNC`, `BREAK`, `WARPSYNC`, `DEPBAR` and `NOP` have no effect: they only change which threads run together.
//!
//! ## Not translated yet
//!
//! These raise `Unsupported`: texture instructions, global memory (`LDG`, `STG`, `ATOMG`, `RED`), warp-wide instructions (`VOTE`, `SHFL`, `MATCH`, `REDUX`), packed half-precision arithmetic, `BRX`, local memory, special registers other than thread and workgroup ids, and `FFMA` or `I2FP` with a rounding mode.
//!
//! ## Limits
//!
//! - Threads of a warp don't wait for each other at `BSYNC`, so stores that two threads make to the same word can land in a different order than on the original GPU. The programming model leaves that order open.
//! - A thread reaches `BAR.SYNC` in whichever loop iteration its path leads to. Vulkan requires all threads of a workgroup to execute the same barrier; programs that reach a barrier on paths of different lengths rely on the driver.
//! - The RTX 5080 flushes 32-bit subnormal numbers in shader arithmetic and comparisons, and Vulkan can't ask it not to (`shaderDenormPreserveFloat32` is false). The comparisons and rounding above avoid it, but on such a GPU `FADD`, `FMUL` and `FFMA` without `.FTZ` flush too. Every such instruction in the sample's compute programs has `.FTZ`.
//! - The translation of `FFMA` relies on the driver fusing `Fma`, which Vulkan doesn't require.
//! - The loop costs speed. The aim of this first translation is correct results that can be checked, not performance.

use std::fmt::Write as _;

use crate::nvshader::{ComputeInfo, GraphicsHeader};
use crate::sass::{self, Instruction, Kind, Operand};
use crate::spirv::dim;
use crate::{Error, Result};

mod memory;

pub use memory::fswzadd_lanes;

/// The block number that ends a thread.
pub const EXIT_BLOCK: u32 = 0xFFFF_FFFF;
/// Basic blocks per thread.
pub const DEFAULT_STEP_LIMIT: u32 = 1_000_000;
/// Status bit: a thread stopped at the step limit.
pub const STATUS_STEP_LIMIT: u32 = 1;
/// Status bit: a value traced at translation (texture handle, offset) differed.
pub const STATUS_TRACED: u32 = 2;
/// Status bit: a BRX went to an address that is not one of its jump table's targets.
pub const STATUS_BRX: u32 = 4;
/// Attribute address of the clip distances: eight words.
pub const ATTR_CLIP_DISTANCE: u32 = 0x2C0;
/// Attribute address of the front face flag.
pub const ATTR_FRONT_FACE: u32 = 0x3FC;
/// Words at the start of the status buffer: status flags, then the number of MUFU log entries.
pub const STATUS_WORDS: u32 = 2;
/// The NaN the translation writes for an undefined float result.
pub const NAN: u32 = 0x7FFF_FFFF;

/// Coordinates of each surface dimension.
pub const SU_COORDS: [(&str, u32); 5] = [
    ("1D", 1),
    ("1D_ARRAY", 2),
    ("2D", 2),
    ("2D_ARRAY", 3),
    ("3D", 3),
];
/// The SPIR-V dimension (`spirv::dim`) of each surface dimension, and whether it is arrayed.
pub const SU_IMAGE: [(&str, (u32, bool)); 5] = [
    ("1D", (dim::Dim1D, false)),
    ("1D_ARRAY", (dim::Dim1D, true)),
    ("2D", (dim::Dim2D, false)),
    ("2D_ARRAY", (dim::Dim2D, true)),
    ("3D", (dim::Dim3D, false)),
];
/// Components of each surface component mask.
pub const SU_CHANNELS: [(&str, u32); 4] = [("R", 1), ("RG", 2), ("RGB", 3), ("", 4)];
/// Coordinates of each texture dimension (without the layer of an array).
pub const TEX_COORDS: [(&str, u32); 6] = [
    ("1D", 1),
    ("2D", 2),
    ("3D", 3),
    ("CUBE", 3),
    ("ARRAY_1D", 1),
    ("ARRAY_2D", 2),
];
/// The SPIR-V dimension (`spirv::dim`) of each texture dimension, and whether it is arrayed.
pub const TEX_IMAGE: [(&str, (u32, bool)); 6] = [
    ("1D", (dim::Dim1D, false)),
    ("2D", (dim::Dim2D, false)),
    ("3D", (dim::Dim3D, false)),
    ("CUBE", (dim::Cube, false)),
    ("ARRAY_1D", (dim::Dim1D, true)),
    ("ARRAY_2D", (dim::Dim2D, true)),
];
/// The texture instructions.
pub const TEX_NAMES: [&str; 4] = ["TEX", "TLD", "TXD", "TXQ"];

// Attribute byte addresses of the graphics stages: ALD, AST and IPA name an attribute by its address.
/// Attribute address of the point size.
pub const ATTR_POINT_SIZE: u32 = 0x6C;
/// Attribute address of the position: x, y, z and w.
pub const ATTR_POSITION: u32 = 0x70;
/// Generic attribute i is at `0x80 + 16 * i`, four 32-bit components.
pub const ATTR_GENERIC: u32 = 0x80;
/// Generic attributes.
pub const ATTR_GENERIC_COUNT: u32 = 32;
/// Attribute address of the instance id.
pub const ATTR_INSTANCE_ID: u32 = 0x2F8;
/// Attribute address of the vertex id.
pub const ATTR_VERTEX_ID: u32 = 0x2FC;
/// Words an attribute access moves for each size modifier (`_ATTR_COUNT`).
#[allow(dead_code, reason = "the ALD and AST rules (integer.rs) use it")]
pub(crate) const ATTR_COUNT: [(&str, u32); 4] = [("", 1), ("64", 2), ("96", 3), ("128", 4)];

/// The value of a static table's key, as a Python dict lookup gives it.
pub(crate) fn lookup<V: Copy>(table: &[(&str, V)], key: &str) -> Option<V> {
    table.iter().find(|(k, _)| *k == key).map(|&(_, v)| v)
}

/// One descriptor of set 0.
///
/// The translator numbers the descriptors of set 0 in this order: 0 is the status buffer, then one
/// storage buffer per constant buffer bank the program reads (by bank), one storage image per
/// surface handle (by handle), and one combined image sampler per texture use (by bank, offset,
/// dimension and shadow).
///
/// A texture instruction names its handle by a constant buffer bank and a byte offset in it (bound
/// textures). The draw side reads the 32-bit handle there, ORs in the word at offset2 when that is
/// not -1, takes the texture and sampler the handle names, and binds them at the texture's binding.
/// A handle in a register is traced back to the constant buffer words it is loaded from (see
/// [`TextureHandle`]). A handle the program uses with two dimensions, or with and without a
/// compare, has a binding for each.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Binding {
    /// The binding number in set 0.
    pub binding: u32,
    /// "status", "cbuf", "surface" or "texture".
    pub kind: &'static str,
    /// cbuf: constant buffer bank; texture: the bank that holds the handle.
    pub bank: i64,
    /// surface: the two numbers of the instruction's handle.
    pub handle: (i64, i64),
    /// surface: 1D, 1D_ARRAY, 2D, 2D_ARRAY or 3D; texture: 1D, 2D, 3D, CUBE, ARRAY_1D or ARRAY_2D.
    pub dim: &'static str,
    /// surface: 32-bit words per texel, 1 (R32ui) or 4 (Rgba32ui).
    pub channels: u32,
    /// texture: byte offset of the handle in the bank.
    pub offset: i64,
    /// texture: byte offset of a second word the handle is the OR with, or -1.
    pub offset2: i64,
    /// texture: an array texture (ARRAY_1D or ARRAY_2D).
    pub arrayed: bool,
    /// texture: sampled with a compare to a reference (a depth image).
    pub shadow: bool,
}

impl Binding {
    /// A binding with the Python dataclass's defaults for every other field.
    pub const fn new(binding: u32, kind: &'static str) -> Self {
        Self {
            binding,
            kind,
            bank: 0,
            handle: (0, 0),
            dim: "",
            channels: 0,
            offset: 0,
            offset2: -1,
            arrayed: false,
            shadow: false,
        }
    }
}

/// A translated program: the SPIR-V module and what running it needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Translation {
    /// The module's binary encoding.
    pub spirv: Vec<u8>,
    /// The descriptors of set 0 the module expects, in binding order.
    pub bindings: Vec<Binding>,
    /// The workgroup size of a compute program; (1, 1, 1) for the graphics stages.
    pub local_size: [u32; 3],
    /// Basic blocks a thread runs before it stops with [`STATUS_STEP_LIMIT`].
    pub step_limit: u32,
    /// Whether the shader records each MUFU input and result.
    pub mufu_log: bool,
    /// "compute", "vertex" or "fragment".
    pub stage: &'static str,
}

/// Where a texture instruction's handle comes from.
///
/// The handle is the OR of the 32-bit words at byte offsets offset and offset2 (-1: none) of a
/// constant buffer bank. A bound handle names the word itself. A handle in a uniform register (from
/// bank 2 after `ULDC`) or in a regular register (bindless) is traced back through the loads that
/// give it, and traced names the register; the translation compares it at run time with the words
/// and sets [`STATUS_TRACED`] if they differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureHandle {
    /// The constant buffer bank of the words.
    pub bank: i64,
    /// The byte offset of the handle's word.
    pub offset: i64,
    /// The byte offset of the second word, or -1.
    pub offset2: i64,
    /// The register the handle is in, for a traced handle.
    pub traced: Option<Operand>,
}

/// A surface handle and its (dimension, channels), as [`surfaces`] gives them.
pub type SurfaceUse = ((i64, i64), (&'static str, u32));

/// A texture use: (bank, offset, offset2, dimension, shadow), as [`textures`] gives them.
pub type TextureUse = (i64, i64, i64, &'static str, bool);

/// The dimension and channel count of each surface handle the program uses, in the order the
/// program first uses them.
///
/// A surface with atomic operations has one channel (R32ui); others have four (Rgba32ui).
pub fn surfaces(instructions: &[Instruction]) -> Result<Vec<SurfaceUse>> {
    // (handle, (dim, atomic, mask)), in insertion order.
    type Found = ((i64, i64), (&'static str, bool, u32));
    let mut found: Vec<Found> = Vec::new();
    for ins in instructions {
        if !matches!(ins.name, "SUST" | "SULD" | "SURED" | "SUATOM") {
            continue;
        }
        let ops = ins.operands();
        let handle = (at(ops, -2)?.value, at(ops, -1)?.value);
        let mods = ins.mods();
        let dim = *at(mods, 1)?;
        let atomic = matches!(ins.name, "SURED" | "SUATOM");
        let form = *at(mods, 0)?;
        if atomic && form != "D" || !atomic && form != "P" {
            return Err(Error::unsupported(format!("{}.{form}", ins.name)));
        }
        let mask = if atomic {
            1
        } else {
            let channels = *at(mods, 2)?;
            lookup(&SU_CHANNELS, channels)
                .ok_or_else(|| Error::unsupported(format!("surface component mask {channels}")))?
        };
        let slot = found.iter().position(|(h, _)| *h == handle);
        let (old_dim, old_atomic, old_mask) = slot.map_or((dim, atomic, mask), |i| found[i].1);
        if old_dim != dim {
            return Err(Error::unsupported(format!(
                "surface {} is used as {old_dim} and {dim}",
                pair_repr(handle)
            )));
        }
        let entry = (dim, old_atomic || atomic, old_mask.max(mask));
        match slot {
            Some(i) => found[i].1 = entry,
            None => found.push((handle, entry)),
        }
    }
    let mut out = Vec::with_capacity(found.len());
    for (handle, (dim, atomic, mask)) in found {
        if atomic && mask > 1 {
            return Err(Error::unsupported(format!(
                "surface {} has atomics and stores of {mask} components",
                pair_repr(handle)
            )));
        }
        out.push((handle, (dim, if atomic { 1 } else { 4 })));
    }
    Ok(out)
}

/// Source values of a TEX (`_tex_source_count`): the coordinates and the layer of an array, then
/// one each for a LOD or bias, a compare reference, an offset and a handle.
fn tex_source_count(ins: &Instruction) -> Result<i64> {
    let mods = ins.mods();
    let dim = at(ins.operands(), -2)?;
    let coords = text_value(dim).and_then(|d| lookup(&TEX_COORDS, d));
    let layer = coords.is_some() && dim.text.starts_with("ARRAY");
    let has = |m: &str| i64::from(mods.contains(&m));
    Ok(i64::from(coords.unwrap_or(0))
        + i64::from(layer)
        + (has("LB") | has("LL"))
        + has("DC")
        + has("AOFFI")
        + has("B"))
}

/// Whether two operands name the same register (`_same_reg`): the same kind and value.
pub(crate) fn same_reg(a: &Operand, b: &Operand) -> bool {
    a.kind == b.kind && a.value == b.value && a.text == b.text
}

/// The last instruction before index whose destination is the register op, in program order
/// (`_writer`).
///
/// The destination is taken as the first register operand of the file, so this can miss a write of
/// a register pair or of a second destination; a traced value is therefore checked at run time.
pub(crate) fn writer(instructions: &[Instruction], index: usize, op: &Operand) -> Result<usize> {
    for j in (0..index).rev() {
        let dst = instructions[j]
            .operands()
            .iter()
            .find(|o| matches!(o.kind, Kind::Reg | Kind::Ureg));
        if dst.is_some_and(|d| same_reg(d, op)) {
            return Ok(j);
        }
    }
    Err(Error::unsupported(format!(
        "no instruction writes {} {} before {}",
        op.kind.name(),
        value_str(op),
        py_hex(index as i64 * 16)
    )))
}

/// Whether the writer's guard is the use's, or the writer has none (`_guards_agree`).
pub(crate) fn guards_agree(writer: &Instruction, use_: &Instruction) -> bool {
    match (&writer.guard, &use_.guard) {
        (None, _) => true,
        (Some(g), Some(u)) => g.kind == u.kind && g.value == u.value && g.not == u.not,
        (Some(_), None) => false,
    }
}

/// Whether an operand of ins has p's kind and value (`_mentions`).
fn mentions(ins: &Instruction, p: &Operand) -> bool {
    ins.operands()
        .iter()
        .any(|o| o.kind == p.kind && o.value == p.value && o.text == p.text)
}

/// Whether the writer at j runs in every thread that runs the instruction at use, because a vote
/// sets the writer's guard from the use's (`_vote_implies`).
///
/// VOTEU.ALL UPd, Ps clears UPd in each thread when Ps is false in any of them, so a thread that
/// runs a use guarded by !Ps also runs a writer guarded by !UPd. VOTEU.ANY sets UPd when Ps is true
/// in any, so a use guarded by Ps implies a writer guarded by UPd. Neither predicate may change in
/// between: no other instruction names UPd between the vote and the writer, or Ps between the vote
/// and the use.
fn vote_implies(instructions: &[Instruction], j: usize, use_: usize) -> Result<bool> {
    let (Some(g), Some(u)) = (instructions[j].guard, instructions[use_].guard) else {
        return Ok(false);
    };
    if g.kind != Kind::Upred || g.value == 7 || u.kind != Kind::Pred || u.value == 7 {
        return Ok(false);
    }
    let Some(k) = (0..j).rev().find(|&k| mentions(&instructions[k], &g)) else {
        return Ok(false);
    };
    let vote = &instructions[k];
    if vote.name != "VOTEU" || vote.guard.is_some() || !same_reg(at(vote.operands(), 1)?, &g) {
        return Ok(false);
    }
    let p = at(vote.operands(), 2)?;
    let implied = match vote.mods() {
        ["ALL"] => g.not && u.not != p.not,
        ["ANY"] => !g.not && u.not == p.not,
        _ => return Ok(false),
    };
    let between = instructions.get(k + 1..use_).unwrap_or(&[]);
    Ok(implied && p.value == u.value && !between.iter().any(|i| mentions(i, p)))
}

/// What [`trace`] finds: an immediate operand, or the cbuf words (bank, byte offset) whose OR the
/// value is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Traced {
    /// An immediate operand.
    Imm(Operand),
    /// The (bank, byte offset) of each word, in the order the loads give them.
    Words(Vec<(i64, i64)>),
}

impl Traced {
    /// Python's repr of the value: the operand, or the list of (bank, offset) tuples.
    fn repr(&self) -> String {
        match self {
            Traced::Imm(op) => operand_repr(op),
            Traced::Words(words) => words_repr(words),
        }
    }
}

/// The value of op before instruction index (`_trace`): an immediate operand, or the cbuf words
/// (bank, byte offset) whose OR it is. use_ is the index of the instruction the value is traced for
/// (its guard must hold where the loads are guarded).
pub(crate) fn trace(
    instructions: &[Instruction],
    index: usize,
    op: &Operand,
    use_: usize,
    depth: u32,
) -> Result<Traced> {
    match op.kind {
        Kind::Imm => return Ok(Traced::Imm(*op)),
        Kind::Cbuf => {
            if op.index.is_some_and(|r| !r.is_zero()) {
                return Err(Error::unsupported(
                    "a traced value loaded at a register offset",
                ));
            }
            return Ok(Traced::Words(vec![(i64::from(op.bank), op.value)]));
        }
        _ => {}
    }
    if !matches!(op.kind, Kind::Reg | Kind::Ureg) || sass::is_zero_reg(op) || depth > 4 {
        return Err(Error::unsupported(format!(
            "a traced {} operand",
            op.kind.name()
        )));
    }
    let j = writer(instructions, index, op)?;
    let w = &instructions[j];
    if !guards_agree(w, &instructions[use_]) && !vote_implies(instructions, j, use_)? {
        return Err(Error::unsupported(format!(
            "a traced value written under another guard at {}",
            py_hex(j as i64 * 16)
        )));
    }
    let plain = w.mods().iter().all(|m| m.is_empty());
    let ops = w.operands();
    if matches!(w.name, "MOV" | "UMOV" | "LDC" | "ULDC") && plain {
        return trace(instructions, j, at(ops, 1)?, use_, depth + 1);
    }
    if matches!(w.name, "LOP3" | "ULOP3") && at(ops, 5)?.value == 0xFC && sass::is_pt(at(ops, 0)?) {
        let a = trace(instructions, j, at(ops, 2)?, use_, depth + 1)?;
        let b = trace(instructions, j, at(ops, 3)?, use_, depth + 1)?;
        if let (Traced::Words(mut a), Traced::Words(b)) = (a, b) {
            a.extend(b);
            return Ok(Traced::Words(a));
        }
    }
    Err(Error::unsupported(format!(
        "a traced value from {}",
        w.text()
    )))
}

/// The register of a bindless TEX's handle (`_tex_handle_reg`): its last source value (a, b, then
/// a+1 and b+1 in use).
fn tex_handle_reg(ins: &Instruction) -> Result<Operand> {
    let count = tex_source_count(ins)?;
    let b = at(ins.operands(), 3)?;
    if !(2..=4).contains(&count) || sass::is_zero_reg(b) {
        return Err(Error::unsupported(format!(
            "bindless {} with {count} source values",
            ins.name
        )));
    }
    Ok(Operand::new(Kind::Reg, b.value + i64::from(count == 4)))
}

/// The handle of the texture instruction at index.
pub fn texture_handle(instructions: &[Instruction], index: usize) -> Result<TextureHandle> {
    let ins = instructions.get(index).ok_or_else(index_error)?;
    let ops = ins.operands();
    let mods = ins.mods();
    let traced = if mods.contains(&"B") {
        if ins.name != "TEX"
            || mods
                .iter()
                .any(|m| matches!(*m, "LB" | "LL" | "DC" | "AOFFI"))
        {
            return Err(Error::unsupported(format!("bindless {}", dotted(ins))));
        }
        tex_handle_reg(ins)?
    } else if at(ops, 4)?.kind == Kind::Ureg {
        let second = at(ops, 5)?;
        if second.value != 0 {
            return Err(Error::unsupported(format!(
                "{} with its handle in a uniform register and {}",
                ins.name,
                py_hex(second.value)
            )));
        }
        ops[4]
    } else {
        return Ok(TextureHandle {
            bank: ops[4].value,
            offset: at(ops, 5)?.value * 4,
            offset2: -1,
            traced: None,
        });
    };
    let words = match trace(instructions, index, &traced, index, 0)? {
        Traced::Words(words)
            if words.len() <= 2 && words.iter().all(|&(bank, _)| bank == words[0].0) =>
        {
            words
        }
        other => {
            return Err(Error::unsupported(format!(
                "{} with a handle traced to {}",
                ins.name,
                other.repr()
            )));
        }
    };
    let mut offsets: Vec<i64> = words.iter().map(|&(_, offset)| offset).collect();
    offsets.sort_unstable();
    offsets.dedup();
    if offsets.iter().any(|offset| offset % 4 != 0) {
        return Err(Error::unsupported(format!(
            "{} with a handle traced to unaligned words {}",
            ins.name,
            words_repr(&words)
        )));
    }
    Ok(TextureHandle {
        bank: words[0].0,
        offset: offsets[0],
        offset2: if offsets.len() == 2 { offsets[1] } else { -1 },
        traced: Some(traced),
    })
}

/// The (bank, offset, offset2, dimension, shadow) of each texture use, sorted.
///
/// TXQ has no dimension: it takes the one the program samples the handle with, or 2D.
pub fn textures(instructions: &[Instruction]) -> Result<Vec<TextureUse>> {
    let mut found = Vec::new();
    let mut queries = Vec::new();
    for (i, ins) in instructions.iter().enumerate() {
        if !TEX_NAMES.contains(&ins.name) {
            continue;
        }
        let h = texture_handle(instructions, i)?;
        let handle = (h.bank, h.offset, h.offset2);
        if ins.name == "TXQ" {
            queries.push(handle);
            continue;
        }
        let dim = at(ins.operands(), -2)?;
        let Some(name) = text_value(dim).filter(|d| lookup(&TEX_COORDS, d).is_some()) else {
            return Err(Error::unsupported(format!(
                "{} of a {} texture",
                ins.name,
                value_str(dim)
            )));
        };
        found.push((
            handle.0,
            handle.1,
            handle.2,
            name,
            ins.mods().contains(&"DC"),
        ));
    }
    for (bank, offset, offset2) in queries {
        if !found
            .iter()
            .any(|u| (u.0, u.1, u.2) == (bank, offset, offset2))
        {
            found.push((bank, offset, offset2, "2D", false));
        }
    }
    found.sort_unstable();
    found.dedup();
    Ok(found)
}

/// Translate a compute program. With mufu_log, the shader records each MUFU input and result.
///
/// Python's defaults are a step_limit of [`DEFAULT_STEP_LIMIT`] and no MUFU log.
pub fn translate(
    instructions: &[Instruction],
    info: &ComputeInfo,
    step_limit: u32,
    mufu_log: bool,
) -> Result<Translation> {
    let _ = (instructions, info, step_limit, mufu_log);
    Err(Error::unsupported("not ported yet: translate"))
}

/// Translate a vertex or pixel program to a SPIR-V module of its stage.
///
/// A vertex program reads generic attribute i as an Input vec4 of floats at Location i, and the vertex
/// and instance id as the VertexIndex and InstanceIndex built-ins. It writes the position to the Position
/// built-in, the point size to PointSize, and generic varying i to an Output vec4 of floats at Location i.
/// Every varying the header's output map names is declared, written or not. The components of the
/// position and of a varying that the program does not write are (0, 0, 0, 1), as on the hardware, so a
/// program that writes only x and y of the position still draws. Constant buffers and the
/// status buffer are storage buffers as in compute programs, so the device needs
/// vertexPipelineStoresAndAtomics.
///
/// A pixel program reads generic varying i as an Input vec4 of floats at Location i, declared for every
/// varying the header's input map names and decorated Flat or NoPerspective by the header's
/// interpolation kinds (constant or linear; perspective is SPIR-V's default). It reads the position as
/// FragCoord, whose w is 1/w as IPA gives it. IPA.PASS of a perspective varying gives the varying over
/// w, which a program multiplies by the reciprocal of the position's w, so the shader multiplies the
/// interpolated varying by FragCoord's w. At exit, as the hardware does, registers R0 onwards hold
/// the components of the colour targets the header's output map names, target by target, and the depth
/// follows one register after them: the shader stores them to an Output vec4 at Location t for target t
/// and to FragDepth. KILL is OpKill. Its storage buffers need fragmentStoresAndAtomics.
///
/// A vertex program writes the clip distances that both its header and `clip_enable` (the 3D class's
/// user clip enable mask) enable to the ClipDistance built-in; the writes to the others are dropped.
///
/// `constants` is the program's constant buffer 1, the constant data that ships with the program. A
/// BRX's possible targets are the words of its jump tables there (see `Translator::brx_targets`).
///
/// Python's defaults are a step_limit of [`DEFAULT_STEP_LIMIT`], a clip_enable of 0xFF and no
/// constants.
pub fn translate_graphics(
    instructions: &[Instruction],
    header: &GraphicsHeader,
    stage: &str,
    step_limit: u32,
    clip_enable: u32,
    constants: &[u8],
) -> Result<Translation> {
    if !matches!(stage, "vertex" | "fragment") {
        return Err(Error::unsupported(format!(
            "{stage} programs are not translated"
        )));
    }
    if header.stage() != stage {
        return Err(Error::unsupported(format!(
            "the header is of a {} program, not a {stage} program",
            header.stage()
        )));
    }
    if stage == "fragment" && header.sample_mask {
        return Err(Error::unsupported(
            "a pixel program that writes the sample mask",
        ));
    }
    let _ = (instructions, step_limit, clip_enable, constants);
    Err(Error::unsupported("not ported yet: translate_graphics"))
}

/// Python's IndexError for a list index out of range.
pub(crate) fn index_error() -> Error {
    Error::new("IndexError", "list index out of range")
}

/// Item i of a list, counting from the end when i is negative, as Python indexes it.
pub(crate) fn at<T>(items: &[T], i: isize) -> Result<&T> {
    let k = if i < 0 {
        items.len().checked_sub(i.unsigned_abs())
    } else {
        Some(i.unsigned_abs())
    };
    k.and_then(|k| items.get(k)).ok_or_else(index_error)
}

/// The string value of a Text or Sreg operand (Python keeps it in `value`).
pub(crate) fn text_value(op: &Operand) -> Option<&'static str> {
    matches!(op.kind, Kind::Text | Kind::Sreg).then_some(op.text)
}

/// `str(op.value)`: the text of a Text or Sreg operand, the number of any other.
pub(crate) fn value_str(op: &Operand) -> String {
    match text_value(op) {
        Some(text) => text.to_owned(),
        None => op.value.to_string(),
    }
}

/// Python's `f"{v:#x}"`: a sign, then 0x and the magnitude in hex.
pub(crate) fn py_hex(v: i64) -> String {
    if v < 0 {
        format!("-{:#x}", v.unsigned_abs())
    } else {
        format!("{v:#x}")
    }
}

/// The name and modifiers joined by dots, skipping empty modifiers.
pub(crate) fn dotted(ins: &Instruction) -> String {
    let mut out = String::from(ins.name);
    for m in ins.mods().iter().filter(|m| !m.is_empty()) {
        out.push('.');
        out.push_str(m);
    }
    out
}

/// Python's repr of a tuple of two ints.
pub(crate) fn pair_repr((a, b): (i64, i64)) -> String {
    format!("({a}, {b})")
}

/// Python's repr of a list of (bank, offset) tuples.
fn words_repr(words: &[(i64, i64)]) -> String {
    let mut out = String::from("[");
    for (i, &w) in words.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&pair_repr(w));
    }
    out.push(']');
    out
}

/// Python's repr of a str: in single quotes, or double quotes when it holds a single quote and no
/// double quote.
pub(crate) fn str_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python's repr of a `sass.Operand` dataclass.
pub(crate) fn operand_repr(op: &Operand) -> String {
    let py = |b: bool| if b { "True" } else { "False" };
    let reg =
        |r: Option<sass::Reg>| r.map_or_else(|| "None".to_owned(), |r| operand_repr(&r.operand()));
    let value = match text_value(op) {
        Some(text) => str_repr(text),
        None => op.value.to_string(),
    };
    let mut out = String::with_capacity(160);
    let _ = write!(
        out,
        "Operand(kind={}, value={value}, bank={}, index={}, neg={}, abs={}, not_={}, reuse={}, \
         suffix={}, extra={}, scale={}, hidden={})",
        str_repr(op.kind.name()),
        op.bank,
        reg(op.index),
        py(op.neg),
        py(op.abs),
        py(op.not),
        py(op.reuse),
        str_repr(op.suffix),
        reg(op.extra),
        op.scale,
        py(op.hidden)
    );
    out
}
