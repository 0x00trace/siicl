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
//! - SPIR-V allows an `OpSwitch` at most 16,383 cases, so a program of more basic blocks raises `Unsupported`.
//! - An `OpEntryPoint` lists at most 65,530 interface variables, so a program with more textures, inputs and outputs raises `Unsupported`.

use std::collections::HashMap;
use std::fmt::Write as _;

use crate::nvshader::{ComputeInfo, GraphicsHeader};
use crate::sass::{self, Instruction, Kind, Operand};
use crate::spirv::{
    self, Module, Op, builtin, capability, decoration, dim, execution_mode, execution_model, glsl,
    image_format, scope, semantics, storage,
};
use crate::{Error, Result};

mod float;
mod integer;
mod memory;

pub use memory::fswzadd_lanes;

/// The block number that ends a thread.
pub const EXIT_BLOCK: u32 = 0xFFFF_FFFF;
/// Basic blocks per thread.
pub const DEFAULT_STEP_LIMIT: u32 = 1_000_000;
/// The most basic blocks the dispatch switch can hold: SPIR-V's universal limits allow an
/// `OpSwitch` 16,383 (literal, label) pairs.
pub const MAX_BLOCKS: usize = 16_383;

/// The most variables the entry point can list: an `OpEntryPoint` has a word for its first, its
/// execution model, its function and two for "main", and at most 0xFFFF words.
pub const MAX_INTERFACE: usize = 0xFFFF - 5;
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
    } else if ops[4].kind != Kind::Imm {
        // A bindless TXD has no B modifier, and no operand of it names its handle.
        return Err(Error::unsupported(format!("bindless {}", dotted(ins))));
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
    Translator::new(
        instructions,
        Some(info),
        step_limit,
        mufu_log,
        None,
        "compute",
        b"",
    )
    .run()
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
/// The texture bindings numbered in `unsigned_textures` are images of unsigned integers, whose texels
/// the program's registers receive as they are, not as floats: the runner binds such a view when the
/// texture is an integer one, such as the stencil of a depth-stencil surface.
///
/// Python's defaults are a step_limit of [`DEFAULT_STEP_LIMIT`], a clip_enable of 0xFF, no
/// constants and no unsigned textures.
pub fn translate_graphics(
    instructions: &[Instruction],
    header: &GraphicsHeader,
    stage: &str,
    step_limit: u32,
    clip_enable: u32,
    constants: &[u8],
    unsigned_textures: &[u32],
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
    let stage = if stage == "vertex" {
        "vertex"
    } else {
        "fragment"
    };
    let mut tr = Translator::new(
        instructions,
        None,
        step_limit,
        false,
        Some(header),
        stage,
        constants,
    );
    tr.unsigned_textures = unsigned_textures;
    tr.clips = (u32::from(header.clip_distances()) & clip_enable) as u8;
    tr.run()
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

// -- the translator's state ---------------------------------------------------------------

/// The register file of a Function variable (the `kind` of Python's `var`): the general,
/// predicate, uniform and uniform predicate registers, and the internal program counter and
/// step counter of the dispatch loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RegFile {
    R = 0,
    P = 1,
    Ur = 2,
    Up = 3,
    Pc = 4,
    Steps = 5,
}

impl RegFile {
    /// The prefix of the variable's debug name.
    const fn prefix(self) -> &'static str {
        match self {
            Self::R => "R",
            Self::P => "P",
            Self::Ur => "UR",
            Self::Up => "UP",
            Self::Pc => "pc",
            Self::Steps => "steps",
        }
    }

    /// Whether the registers of the file hold a bool rather than a 32-bit word.
    const fn is_pred(self) -> bool {
        matches!(self, Self::P | Self::Up)
    }
}

/// The attribute of an Input or Output variable (the second half of Python's `attrs` keys):
/// a generic attribute index, or a built-in's name such as `"position"` or `"FrontFacing"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Attr {
    Generic(u32),
    Named(&'static str),
}

/// The image variable of a surface: (variable, image type, dim).
type SurfaceImage = (u32, u32, &'static str);

/// The state of one translation (Python's `_Translator`): the module being built, the
/// resources and interface variables, and the Function variable of each register used.
struct Translator<'a> {
    ins: &'a [Instruction],
    info: Option<&'a ComputeInfo<'a>>,
    /// Constant buffer 1, which graphics programs read through their bindings.
    constants: &'a [u8],
    /// The texture binding numbers sampled as unsigned integers.
    unsigned_textures: &'a [u32],
    /// Their image types.
    unsigned_images: Vec<u32>,
    header: Option<&'a GraphicsHeader>,
    stage: &'static str,
    /// The clip distances written to ClipDistance (a mask).
    clips: u8,
    /// (storage class, attribute) -> Input or Output variable, in creation order.
    attrs: Vec<(u32, Attr, u32)>,
    step_limit: u32,
    log: bool,
    m: Module,
    u32: u32,
    u64: u32,
    i32: u32,
    f32: u32,
    bool: u32,
    uvec3: u32,
    uvec4: u32,
    vec4f: u32,
    /// OpVariable words for the entry block.
    vars: Vec<u32>,
    /// The variable of each register below 256 of R, P, UR and UP, 0 when not created yet.
    regs: [[u32; 256]; 4],
    /// The variables of pc and steps.
    internal: [u32; 2],
    /// The variables of registers the arrays above don't hold: (file, n, variable).
    more_regs: Vec<(RegFile, u32, u32)>,
    /// The variable that writes to a clip distance that is not enabled go to, 0 when not created.
    clip_sink: u32,
    interface: Vec<u32>,
    bindings: Vec<Binding>,
    /// The storage buffer of each constant bank, 0 for a bank without one.
    cbuf_vars: [u32; 256],
    /// Surface handle -> (variable, type, dim), in creation order.
    images: Vec<((i64, i64), SurfaceImage)>,
    /// Compute built-in name -> Input variable, in creation order.
    builtins: Vec<(&'static str, u32)>,
    /// The storage buffer block types already decorated (Python's `_blocks`).
    blocks: Vec<u32>,
    /// The status buffer.
    status: u32,
    /// (bank, offset, offset2, dim, shadow) -> (variable, sampled image type, image type), in the
    /// order Python's dict keeps them.
    textures: Vec<(TextureUse, (u32, u32, u32))>,
    /// The index of each key of `textures`, which a texture instruction looks up as Python's dict.
    texture_index: HashMap<TextureUse, usize>,
    shared_words: u32,
    /// The Workgroup array of shared memory, 0 when the program has none.
    shared: u32,
    /// The index of the instruction being translated.
    index: usize,
}

impl<'a> Translator<'a> {
    /// A translator of `instructions`, with the capabilities and types every module declares.
    fn new(
        instructions: &'a [Instruction],
        info: Option<&'a ComputeInfo<'a>>,
        step_limit: u32,
        log: bool,
        header: Option<&'a GraphicsHeader>,
        stage: &'static str,
        constants: &'a [u8],
    ) -> Self {
        let mut m = Module::new();
        for cap in [
            capability::Shader,
            capability::Int64,
            capability::ImageQuery,
            capability::SignedZeroInfNanPreserve,
        ] {
            m.capability(cap);
        }
        let u32 = m.uint();
        let u64 = m.int(64, false);
        let i32 = m.int(32, true);
        let f32 = m.float(32);
        let bool = m.bool();
        let uvec3 = m.vector(u32, 3);
        let uvec4 = m.vector(u32, 4);
        let vec4f = m.vector(f32, 4);
        Self {
            ins: instructions,
            info,
            constants: info.map_or(constants, |info| info.constants),
            unsigned_textures: &[],
            unsigned_images: Vec::new(),
            header,
            stage,
            clips: header.map_or(0, GraphicsHeader::clip_distances),
            attrs: Vec::new(),
            step_limit,
            log,
            m,
            u32,
            u64,
            i32,
            f32,
            bool,
            uvec3,
            uvec4,
            vec4f,
            vars: Vec::new(),
            regs: [[0; 256]; 4],
            internal: [0; 2],
            more_regs: Vec::new(),
            clip_sink: 0,
            interface: Vec::new(),
            bindings: Vec::new(),
            cbuf_vars: [0; 256],
            images: Vec::new(),
            builtins: Vec::new(),
            blocks: Vec::new(),
            status: 0,
            textures: Vec::new(),
            texture_index: HashMap::new(),
            shared_words: 0,
            shared: 0,
            index: 0,
        }
    }
}

impl Translator<'_> {
    /// The variable of register `n` of a file in the arrays, or 0 when it is kept in
    /// `more_regs` or not created yet.
    fn reg_slot(&self, file: RegFile, n: u32) -> u32 {
        match file {
            RegFile::R | RegFile::P | RegFile::Ur | RegFile::Up if n < 256 => {
                self.regs[file as usize][n as usize]
            }
            RegFile::Pc | RegFile::Steps if n == 0 => self.internal[file as usize - 4],
            _ => self
                .more_regs
                .iter()
                .find(|&&(f, k, _)| f == file && k == n)
                .map_or(0, |&(_, _, vid)| vid),
        }
    }

    /// The Function variable for register `n` of a file: R, P, UR, UP, or an internal one
    /// (Python's `var`).
    fn var(&mut self, file: RegFile, n: u32) -> u32 {
        let found = self.reg_slot(file, n);
        if found != 0 {
            return found;
        }
        let m = &mut self.m;
        let ty = if file.is_pred() { self.bool } else { self.u32 };
        let init = if file.is_pred() {
            m.boolean(false)
        } else {
            m.u32(0)
        };
        let vid = m.id();
        let ptr = m.pointer(storage::Function, ty);
        spirv::encode(
            &mut self.vars,
            Op::Variable,
            &[ptr, vid, storage::Function, init],
        );
        let mut name = String::with_capacity(8);
        let _ = write!(name, "{}{n}", file.prefix());
        m.name(vid, &name);
        match file {
            RegFile::R | RegFile::P | RegFile::Ur | RegFile::Up if n < 256 => {
                self.regs[file as usize][n as usize] = vid;
            }
            RegFile::Pc | RegFile::Steps if n == 0 => self.internal[file as usize - 4] = vid,
            _ => self.more_regs.push((file, n, vid)),
        }
        vid
    }

    /// The value of register `n` of a file.
    fn load(&mut self, file: RegFile, n: u32) -> u32 {
        let ty = if file.is_pred() { self.bool } else { self.u32 };
        let var = self.var(file, n);
        self.m.val(Op::Load, ty, &[var])
    }

    /// Store `value` to register `n` of a file.
    fn store(&mut self, file: RegFile, n: u32, value: u32) {
        let var = self.var(file, n);
        self.m.op(Op::Store, &[var, value]);
    }
}

// -- small helpers -------------------------------------------------------------------------

impl Translator<'_> {
    /// A result of type `ty`.
    fn v(&mut self, op: Op, ty: u32, args: &[u32]) -> u32 {
        self.m.val(op, ty, args)
    }

    /// The 32-bit unsigned constant `value`.
    fn u(&mut self, value: u32) -> u32 {
        self.m.u32(value)
    }

    /// A bool result.
    fn b(&mut self, op: Op, args: &[u32]) -> u32 {
        self.m.val(op, self.bool, args)
    }

    /// `cond ? a : b` on 32-bit words.
    fn sel(&mut self, cond: u32, a: u32, b: u32) -> u32 {
        self.m.val(Op::Select, self.u32, &[cond, a, b])
    }

    /// `cond ? a : b` on values of type `ty`.
    fn sel_as(&mut self, ty: u32, cond: u32, a: u32, b: u32) -> u32 {
        self.m.val(Op::Select, ty, &[cond, a, b])
    }

    /// The word `x` as a float.
    fn as_f(&mut self, x: u32) -> u32 {
        self.v(Op::Bitcast, self.f32, &[x])
    }

    /// The float `x` as a word.
    fn as_u(&mut self, x: u32) -> u32 {
        self.v(Op::Bitcast, self.u32, &[x])
    }

    /// A float operation that must not be contracted with another (no fused multiply-add).
    fn fop(&mut self, op: Op, args: &[u32]) -> u32 {
        let r = self.v(op, self.f32, args);
        self.m.decorate(r, decoration::NoContraction, &[]);
        r
    }

    /// Start a selection: code until `end_if` runs only when `cond` is true. Returns the
    /// merge label.
    fn if_(&mut self, cond: u32) -> u32 {
        let m = &mut self.m;
        let then = m.id();
        let after = m.id();
        m.op(Op::SelectionMerge, &[after, 0]);
        m.op(Op::BranchConditional, &[cond, then, after]);
        m.label(then);
        after
    }

    /// End the selection that `if_` started.
    fn end_if(&mut self, after: u32) {
        self.m.op(Op::Branch, &[after]);
        self.m.label(after);
    }

    /// The float word `x` with a denormal flushed to a zero of the same sign.
    fn ftz(&mut self, x: u32) -> u32 {
        let k = self.u(0x7F80_0000);
        let exp = self.v(Op::BitwiseAnd, self.u32, &[x, k]);
        let zero = self.u(0);
        let sub = self.b(Op::IEqual, &[exp, zero]);
        let k = self.u(0x8000_0000);
        let sign = self.v(Op::BitwiseAnd, self.u32, &[x, k]);
        self.sel(sub, sign, x)
    }

    /// Whether the float word `x` is a NaN.
    fn is_nan(&mut self, x: u32) -> u32 {
        let k = self.u(0x7FFF_FFFF);
        let mag = self.v(Op::BitwiseAnd, self.u32, &[x, k]);
        let inf = self.u(0x7F80_0000);
        self.b(Op::UGreaterThan, &[mag, inf])
    }

    /// The float word `x` clamped to [0, 1], with a NaN giving 0.
    fn sat(&mut self, x: u32) -> u32 {
        let k = self.u(0x8000_0000);
        let sign = self.v(Op::BitwiseAnd, self.u32, &[x, k]);
        let zero = self.u(0);
        let neg = self.b(Op::INotEqual, &[sign, zero]);
        let nan = self.is_nan(x);
        let to_zero = self.b(Op::LogicalOr, &[nan, neg]);
        let zero = self.u(0);
        let one = self.u(0x3F80_0000);
        let low = self.m.ext(self.u32, glsl::UMin, &[x, one]);
        self.sel(to_zero, zero, low)
    }

    /// The word `x` widened to 64 bits.
    fn to64(&mut self, x: u32) -> u32 {
        self.v(Op::UConvert, self.u64, &[x])
    }

    /// The low word of the 64-bit `x`.
    fn lo32(&mut self, x: u32) -> u32 {
        self.v(Op::UConvert, self.u32, &[x])
    }

    /// 1 when the bool `p` is true, else 0.
    fn bit(&mut self, p: u32) -> u32 {
        let one = self.u(1);
        let zero = self.u(0);
        self.sel(p, one, zero)
    }
}

// -- operands -----------------------------------------------------------------------------

impl Translator<'_> {
    /// The 32-bit value of a source operand, with its integer negation applied.
    fn src(&mut self, op: &Operand) -> Result<u32> {
        self.src_with(op, false, false)
    }

    /// The 32-bit value of a float source operand, with its absolute value and negation applied
    /// to the sign bit.
    fn src_fp(&mut self, op: &Operand) -> Result<u32> {
        self.src_with(op, true, false)
    }

    /// The 32-bit value of a source operand (Python's `src` with its `fp` and `not_neg`
    /// flags): a float operand's modifiers act on the sign bit, an integer operand's negation is
    /// a bitwise not when `not_neg` is set and a two's complement negation otherwise.
    fn src_with(&mut self, op: &Operand, fp: bool, not_neg: bool) -> Result<u32> {
        let n = op.value;
        if !op.suffix.is_empty() {
            return Err(Error::unsupported(format!("operand suffix {}", op.suffix)));
        }
        let mut x = match op.kind {
            Kind::Reg if n == 255 => self.u(0),
            Kind::Reg => self.load(RegFile::R, n as u32),
            Kind::Ureg if n == 63 => self.u(0),
            Kind::Ureg => self.load(RegFile::Ur, n as u32),
            Kind::Imm | Kind::Fimm => self.u(n as u32),
            Kind::Cbuf => {
                let bank = i64::from(op.bank);
                match op.index {
                    Some(index) if !index.is_zero() => {
                        let base = self.src(&index.operand())?;
                        let k = self.u(n as u32);
                        let off = self.v(Op::IAdd, self.u32, &[base, k]);
                        self.cbuf_bytes(bank, off, 4)?[0]
                    }
                    _ if n % 4 == 0 => {
                        let index = self.u((n >> 2) as u32);
                        self.cbuf_word(bank, index)?
                    }
                    _ => {
                        let off = self.u(n as u32);
                        self.cbuf_bytes(bank, off, 4)?[0]
                    }
                }
            }
            kind => return Err(Error::unsupported(format!("{} operand", kind.name()))),
        };
        if fp {
            if op.abs {
                let k = self.u(0x7FFF_FFFF);
                x = self.v(Op::BitwiseAnd, self.u32, &[x, k]);
            }
            if op.neg {
                let k = self.u(0x8000_0000);
                x = self.v(Op::BitwiseXor, self.u32, &[x, k]);
            }
            return Ok(x);
        }
        if op.abs {
            return Err(Error::unsupported("absolute value of an integer operand"));
        }
        if op.neg {
            let negate = if not_neg { Op::Not } else { Op::SNegate };
            x = self.v(negate, self.u32, &[x]);
        }
        Ok(x)
    }

    /// The bool value of a predicate operand, with its negation applied.
    fn psrc(&mut self, op: &Operand) -> Result<u32> {
        let file = match op.kind {
            Kind::Pred => RegFile::P,
            Kind::Upred => RegFile::Up,
            kind => {
                return Err(Error::unsupported(format!(
                    "{} operand as a predicate",
                    kind.name()
                )));
            }
        };
        let x = if op.value == 7 {
            self.m.boolean(true)
        } else {
            self.load(file, op.value as u32)
        };
        Ok(if op.not {
            self.b(Op::LogicalNot, &[x])
        } else {
            x
        })
    }

    /// Store `value` to a destination register; writes to the zero register are dropped.
    fn dst(&mut self, op: &Operand, value: u32) -> Result<()> {
        self.dst_at(op, value, 0)
    }

    /// Store `value` to the register `index` after a destination register, as the later
    /// words of a wide result go; registers past the last one are dropped.
    fn dst_at(&mut self, op: &Operand, value: u32, index: i64) -> Result<()> {
        let n = op.value + index;
        match op.kind {
            Kind::Reg => {
                if op.value != 255 && n < 255 {
                    self.store(RegFile::R, n as u32, value);
                }
            }
            Kind::Ureg => {
                if op.value != 63 && n < 63 {
                    self.store(RegFile::Ur, n as u32, value);
                }
            }
            kind => {
                return Err(Error::unsupported(format!(
                    "{} operand as a destination",
                    kind.name()
                )));
            }
        }
        Ok(())
    }

    /// Store the bool `value` to a destination predicate; writes to PT are dropped.
    fn pdst(&mut self, op: &Operand, value: u32) -> Result<()> {
        let file = match op.kind {
            Kind::Pred => RegFile::P,
            Kind::Upred => RegFile::Up,
            kind => {
                return Err(Error::unsupported(format!(
                    "{} operand as a predicate destination",
                    kind.name()
                )));
            }
        };
        if op.value != 7 {
            self.store(file, op.value as u32, value);
        }
        Ok(())
    }
}

// -- constant buffers ---------------------------------------------------------------------

impl Translator<'_> {
    /// The storage buffer of a constant bank, or Python's `KeyError` when it has none.
    fn cbuf_var(&self, bank: i64) -> Result<u32> {
        match usize::try_from(bank)
            .ok()
            .and_then(|b| self.cbuf_vars.get(b))
        {
            Some(&buf) if buf != 0 => Ok(buf),
            _ => Err(Error::new("KeyError", bank.to_string())),
        }
    }

    /// Word `index` of a bank, or 0 outside it.
    fn cbuf_word(&mut self, bank: i64, index: u32) -> Result<u32> {
        let buf = self.cbuf_var(bank)?;
        let length = self.v(Op::ArrayLength, self.u32, &[buf, 0]);
        let inside = self.b(Op::ULessThan, &[index, length]);
        let zero = self.u(0);
        let safe = self.sel(inside, index, zero);
        let ptr_ty = self.m.pointer(storage::StorageBuffer, self.u32);
        let zero = self.u(0);
        let ptr = self.v(Op::AccessChain, ptr_ty, &[buf, zero, safe]);
        let word = self.v(Op::Load, self.u32, &[ptr]);
        let zero = self.u(0);
        Ok(self.sel(inside, word, zero))
    }

    /// `size` bytes (at most 8) at a byte offset of a bank, as 32-bit words; all zero unless
    /// every byte is inside the bank. The words past `(size + 3) / 4` are 0.
    fn cbuf_bytes(&mut self, bank: i64, offset: u32, size: u32) -> Result<[u32; 2]> {
        debug_assert!((1..=8).contains(&size));
        let buf = self.cbuf_var(bank)?;
        let words = self.v(Op::ArrayLength, self.u32, &[buf, 0]);
        let length = self.to64(words);
        let start = self.to64(offset);
        let len = self.m.u64(u64::from(size));
        let end = self.v(Op::IAdd, self.u64, &[start, len]);
        let two = self.m.u64(2);
        let bytes = self.v(Op::ShiftLeftLogical, self.u64, &[length, two]);
        let inside = self.b(Op::ULessThanEqual, &[end, bytes]);
        let three = self.u(3);
        let low = self.v(Op::BitwiseAnd, self.u32, &[offset, three]);
        let three = self.u(3);
        let bits = self.v(Op::ShiftLeftLogical, self.u32, &[low, three]);
        let shift = self.to64(bits);
        let two = self.u(2);
        let first = self.v(Op::ShiftRightLogical, self.u32, &[offset, two]);
        let mut out = [0; 2];
        for (k, slot) in out.iter_mut().enumerate().take(size.div_ceil(4) as usize) {
            let k = self.u(k as u32);
            let i = self.v(Op::IAdd, self.u32, &[first, k]);
            let lo = self.cbuf_word(bank, i)?;
            let one = self.u(1);
            let next = self.v(Op::IAdd, self.u32, &[i, one]);
            let hi = self.cbuf_word(bank, next)?;
            let hi = self.to64(hi);
            let k32 = self.m.u64(32);
            let high = self.v(Op::ShiftLeftLogical, self.u64, &[hi, k32]);
            let lo = self.to64(lo);
            let pair = self.v(Op::BitwiseOr, self.u64, &[high, lo]);
            let shifted = self.v(Op::ShiftRightLogical, self.u64, &[pair, shift]);
            let word = self.lo32(shifted);
            let zero = self.u(0);
            *slot = self.sel(inside, word, zero);
        }
        if size < 4 {
            let mask = self.u((1 << (8 * size)) - 1);
            out[0] = self.v(Op::BitwiseAnd, self.u32, &[out[0], mask]);
        }
        Ok(out)
    }
}

// -- resources (translate.py lines 388-481)

impl Translator<'_> {
    /// A storage buffer of 32-bit words at a binding of set 0.
    fn ssbo(&mut self, binding: Binding) -> u32 {
        let words = self.m.runtime_array(self.u32, 4);
        let block = self.m.struct_(&[words], "words");
        if !self.blocks.contains(&block) {
            self.m.decorate(block, decoration::Block, &[]);
            self.m.member_decorate(block, 0, decoration::Offset, &[0]);
            self.blocks.push(block);
        }
        let ptr = self.m.pointer(storage::StorageBuffer, block);
        let var = self.m.variable(ptr, storage::StorageBuffer, None, false);
        self.m.decorate(var, decoration::DescriptorSet, &[0]);
        self.m
            .decorate(var, decoration::Binding, &[binding.binding]);
        self.interface.push(var);
        self.bindings.push(binding);
        var
    }

    /// The descriptors (status, constant banks, surfaces, textures), the attribute variables of
    /// a graphics stage and the shared memory.
    fn setup_resources(&mut self) -> Result<()> {
        self.status = self.ssbo(Binding::new(0, "status"));
        self.m.name(self.status, "status");
        let mut banks = [false; 256];
        for ins in self.ins {
            // An index register is never a constant operand, so the operands are enough.
            for op in ins.operands().iter().filter(|op| op.kind == Kind::Cbuf) {
                banks[usize::from(op.bank)] = true;
            }
        }
        for bank in (0..256).filter(|&b| banks[b]) {
            let binding = Binding {
                bank: bank as i64,
                ..Binding::new(self.bindings.len() as u32, "cbuf")
            };
            let var = self.ssbo(binding);
            self.cbuf_vars[bank] = var;
            self.m.name(var, &format!("cbuf{bank}"));
        }
        let mut used = surfaces(self.ins)?;
        used.sort_by_key(|&(handle, _)| handle);
        for (handle, (dim, channels)) in used {
            let (image_dim, arrayed) =
                lookup(&SU_IMAGE, dim).ok_or_else(|| Error::new("KeyError", format!("'{dim}'")))?;
            if image_dim == dim::Dim1D {
                self.m.capability(capability::Image1D);
            }
            let fmt = if channels == 1 {
                image_format::R32ui
            } else {
                image_format::Rgba32ui
            };
            let ty = self
                .m
                .image(self.u32, image_dim, arrayed, fmt, false, false);
            let ptr = self.m.pointer(storage::UniformConstant, ty);
            let var = self.m.variable(ptr, storage::UniformConstant, None, false);
            let b = Binding {
                handle,
                dim,
                channels,
                ..Binding::new(self.bindings.len() as u32, "surface")
            };
            self.m.decorate(var, decoration::DescriptorSet, &[0]);
            self.m.decorate(var, decoration::Binding, &[b.binding]);
            let name = format!("surface_{}_{}", py_x(handle.0), py_x(handle.1));
            self.m.name(var, &name);
            self.interface.push(var);
            self.bindings.push(b);
            self.images.push((handle, (var, ty, dim)));
        }
        self.textures.clear();
        self.texture_index.clear();
        for key in textures(self.ins)? {
            let (bank, offset, offset2, dim, shadow) = key;
            let (image_dim, arrayed) = lookup(&TEX_IMAGE, dim)
                .ok_or_else(|| Error::new("KeyError", format!("'{dim}'")))?;
            if image_dim == dim::Dim1D {
                self.m.capability(capability::Sampled1D);
            }
            let unsigned = !shadow
                && self
                    .unsigned_textures
                    .contains(&(self.bindings.len() as u32));
            let image = self.m.image(
                if unsigned { self.u32 } else { self.f32 },
                image_dim,
                arrayed,
                image_format::Unknown,
                shadow,
                true,
            );
            if unsigned {
                self.unsigned_images.push(image);
            }
            let ty = self.m.sampled_image(image);
            let ptr = self.m.pointer(storage::UniformConstant, ty);
            let var = self.m.variable(ptr, storage::UniformConstant, None, false);
            let b = Binding {
                bank,
                dim,
                offset,
                offset2,
                arrayed,
                shadow,
                ..Binding::new(self.bindings.len() as u32, "texture")
            };
            self.m.decorate(var, decoration::DescriptorSet, &[0]);
            self.m.decorate(var, decoration::Binding, &[b.binding]);
            let second = if offset2 >= 0 {
                format!("_{}", py_x(offset2))
            } else {
                String::new()
            };
            let shadow_name = if shadow { "_shadow" } else { "" };
            let name = format!("texture_{bank}_{}{second}_{dim}{shadow_name}", py_x(offset));
            self.m.name(var, &name);
            self.interface.push(var);
            self.bindings.push(b);
            match self.texture_index.get(&key) {
                Some(&i) => self.textures[i].1 = (var, ty, image),
                None => {
                    self.texture_index.insert(key, self.textures.len());
                    self.textures.push((key, (var, ty, image)));
                }
            }
        }
        self.shared_words = self.info.map_or(0, |i| i.shared_size / 4);
        if let (Some(h), "vertex") = (self.header, self.stage) {
            if h.output_position() != 0 {
                self.attr_var(storage::Output, Attr::Named("position"))?;
            }
            for (i, &mask) in h.outputs.iter().enumerate() {
                if mask != 0 {
                    self.attr_var(storage::Output, Attr::Generic(i as u32))?;
                }
            }
            if self.clips != 0 {
                self.clip_var();
            }
        } else if let (Some(h), "fragment") = (self.header, self.stage) {
            for (i, &mask) in h.inputs.iter().enumerate() {
                if mask != 0 {
                    self.attr_var(storage::Input, Attr::Generic(i as u32))?;
                }
            }
            for (t, &mask) in h.targets().iter().enumerate() {
                if mask != 0 {
                    self.attr_var(storage::Output, Attr::Generic(t as u32))?;
                }
            }
            if h.depth {
                self.attr_var(storage::Output, Attr::Named("frag_depth"))?;
            }
        }
        if self.shared_words != 0 {
            let arr = self.m.array(self.u32, self.shared_words);
            let ptr = self.m.pointer(storage::Workgroup, arr);
            self.shared = self.m.variable(ptr, storage::Workgroup, None, false);
            self.m.name(self.shared, "shared");
            self.interface.push(self.shared);
        }
        Ok(())
    }
}

/// Python's `f"{v:x}"`: a sign, then the magnitude in hex.
fn py_x(v: i64) -> String {
    if v < 0 {
        format!("-{:x}", v.unsigned_abs())
    } else {
        format!("{v:x}")
    }
}

// -- interface variables (translate.py lines 482-592)

impl Translator<'_> {
    /// The value of a built-in's name, or Python's `KeyError`.
    fn builtin_value(name: &str) -> Result<u32> {
        lookup(builtin::ALL, name).ok_or_else(|| Error::new("KeyError", format!("'{name}'")))
    }

    /// The Input variable of a compute built-in (a uvec3, such as `LocalInvocationId`).
    fn builtin(&mut self, name: &'static str) -> Result<u32> {
        if self.stage != "compute" {
            return Err(Error::unsupported(format!(
                "{name} in a {} program",
                self.stage
            )));
        }
        if let Some(&(_, var)) = self.builtins.iter().find(|(n, _)| *n == name) {
            return Ok(var);
        }
        let ptr = self.m.pointer(storage::Input, self.uvec3);
        let var = self.m.variable(ptr, storage::Input, None, false);
        let value = Self::builtin_value(name)?;
        self.m.decorate(var, decoration::BuiltIn, &[value]);
        self.interface.push(var);
        self.builtins.push((name, var));
        Ok(var)
    }

    /// The variable of an attrs key, if it was created.
    fn attr_get(&self, storage: u32, attr: Attr) -> Option<u32> {
        self.attrs
            .iter()
            .find(|&&(s, a, _)| s == storage && a == attr)
            .map(|&(_, _, var)| var)
    }

    /// The Input or Output variable of an attribute: a generic index, or a built-in's name.
    fn attr_var(&mut self, storage: u32, attr: Attr) -> Result<u32> {
        if let Some(var) = self.attr_get(storage, attr) {
            return Ok(var);
        }
        let ty = match attr {
            Attr::Named("vertex_id" | "instance_id") => self.i32,
            Attr::Named("point_size" | "frag_depth") => self.f32,
            _ => self.vec4f,
        };
        let ptr = self.m.pointer(storage, ty);
        let var = self.m.variable(ptr, storage, None, false);
        match attr {
            Attr::Generic(n) => {
                self.m.decorate(var, decoration::Location, &[n]);
                let dir = if storage == storage::Input {
                    "in"
                } else {
                    "out"
                };
                self.m.name(var, &format!("{dir}{n}"));
                if storage == storage::Input
                    && self.stage == "fragment"
                    && let Some(dec) = self.interpolation(n)?
                {
                    self.m.decorate(var, dec, &[]);
                }
            }
            Attr::Named(name) => {
                let builtin = match name {
                    "position" => "Position",
                    "point_size" => "PointSize",
                    "vertex_id" => "VertexIndex",
                    "instance_id" => "InstanceIndex",
                    "frag_coord" => "FragCoord",
                    "frag_depth" => "FragDepth",
                    _ => return Err(Error::new("KeyError", format!("'{name}'"))),
                };
                let value = Self::builtin_value(builtin)?;
                self.m.decorate(var, decoration::BuiltIn, &[value]);
            }
        }
        self.interface.push(var);
        self.attrs.push((storage, attr, var));
        Ok(var)
    }

    /// The ClipDistance output array, sized to the highest distance enabled.
    fn clip_var(&mut self) -> u32 {
        let attr = Attr::Named("clip_distance");
        if let Some(var) = self.attr_get(storage::Output, attr) {
            return var;
        }
        let n = u32::from(u8::BITS as u8 - self.clips.leading_zeros() as u8);
        self.m.capability(capability::ClipDistance);
        let arr = self.m.array(self.f32, n);
        let ptr = self.m.pointer(storage::Output, arr);
        let var = self.m.variable(ptr, storage::Output, None, false);
        self.m
            .decorate(var, decoration::BuiltIn, &[builtin::ClipDistance]);
        self.interface.push(var);
        self.attrs.push((storage::Output, attr, var));
        var
    }

    /// A scalar Input built-in of a graphics program (FrontFacing, SubgroupLocalInvocationId).
    fn input_builtin(&mut self, name: &'static str, ty: u32) -> Result<u32> {
        let attr = Attr::Named(name);
        if let Some(var) = self.attr_get(storage::Input, attr) {
            return Ok(var);
        }
        let ptr = self.m.pointer(storage::Input, ty);
        let var = self.m.variable(ptr, storage::Input, None, false);
        let value = Self::builtin_value(name)?;
        self.m.decorate(var, decoration::BuiltIn, &[value]);
        if self.stage == "fragment" && ty != self.m.bool() {
            self.m.decorate(var, decoration::Flat, &[]);
        }
        self.interface.push(var);
        self.attrs.push((storage::Input, attr, var));
        Ok(var)
    }

    /// The decoration of pixel input i from the header's interpolation kinds of its components
    /// (None for perspective, which needs none).
    fn interpolation(&self, i: u32) -> Result<Option<u32>> {
        let table = self.header.map_or(&[][..], GraphicsHeader::interpolation);
        let Some(components) = table.get(i as usize) else {
            return Err(Error::new("IndexError", "tuple index out of range"));
        };
        let mut kinds: Vec<&str> = components
            .iter()
            .copied()
            .filter(|k| !k.is_empty())
            .collect();
        kinds.sort_unstable();
        kinds.dedup();
        if kinds.len() != 1 {
            let list: Vec<String> = kinds.iter().map(|k| format!("'{k}'")).collect();
            return Err(Error::unsupported(format!(
                "pixel input {i} has the interpolation kinds [{}]",
                list.join(", ")
            )));
        }
        match kinds[0] {
            "constant" => Ok(Some(decoration::Flat)),
            "linear" => Ok(Some(decoration::NoPerspective)),
            "perspective" => Ok(None),
            kind => Err(Error::new("KeyError", format!("'{kind}'"))),
        }
    }
}

// -- attributes, status and the program structure (translate.py lines 554-928)

impl Translator<'_> {
    /// A pointer to the 32-bit attribute at a byte address, and the type it points to.
    fn attr_pointer(&mut self, storage: u32, address: i64) -> Result<(u32, u32)> {
        if address % 4 != 0 {
            return Err(Error::unsupported(format!(
                "attribute address {} is not word-aligned",
                py_hex(address)
            )));
        }
        let generic = i64::from(ATTR_GENERIC);
        let position = i64::from(ATTR_POSITION);
        let clip = i64::from(ATTR_CLIP_DISTANCE);
        let output = storage == storage::Output;
        let input = storage == storage::Input;
        let (var, k) = if (generic..generic + 16 * i64::from(ATTR_GENERIC_COUNT)).contains(&address)
        {
            let var = self.attr_var(storage, Attr::Generic(((address - generic) / 16) as u32))?;
            (var, address % 16 / 4)
        } else if output && (position..generic).contains(&address) {
            let var = self.attr_var(storage, Attr::Named("position"))?;
            (var, (address - position) / 4)
        } else if input && self.stage == "fragment" && (position..generic).contains(&address) {
            let var = self.attr_var(storage, Attr::Named("frag_coord"))?;
            (var, (address - position) / 4)
        } else if output && self.stage == "vertex" && (clip..clip + 32).contains(&address) {
            let k = (address - clip) / 4;
            let declared = self.header.map_or(0, GraphicsHeader::clip_distances);
            if (declared >> k) & 1 == 0 {
                return Err(Error::unsupported(format!(
                    "clip distance {k} is not enabled in the header"
                )));
            }
            if (self.clips >> k) & 1 == 0 {
                return Ok((self.clip_sink(), self.f32));
            }
            (self.clip_var(), k)
        } else if output && address == i64::from(ATTR_POINT_SIZE) {
            return Ok((self.attr_var(storage, Attr::Named("point_size"))?, self.f32));
        } else if input
            && (address == i64::from(ATTR_VERTEX_ID) || address == i64::from(ATTR_INSTANCE_ID))
        {
            let name = if address == i64::from(ATTR_VERTEX_ID) {
                "vertex_id"
            } else {
                "instance_id"
            };
            return Ok((self.attr_var(storage, Attr::Named(name))?, self.i32));
        } else {
            let dir = if input { "input" } else { "output" };
            return Err(Error::unsupported(format!(
                "{dir} attribute {}",
                py_hex(address)
            )));
        };
        let ptr = self.m.pointer(storage, self.f32);
        let k = self.u(k as u32);
        Ok((self.v(Op::AccessChain, ptr, &[var, k]), self.f32))
    }

    /// A Function float variable that the writes to a clip distance that is not enabled go to.
    fn clip_sink(&mut self) -> u32 {
        if self.clip_sink != 0 {
            return self.clip_sink;
        }
        let m = &mut self.m;
        let vid = m.id();
        let ptr = m.pointer(storage::Function, self.f32);
        let init = m.f32(0);
        spirv::encode(
            &mut self.vars,
            Op::Variable,
            &[ptr, vid, storage::Function, init],
        );
        m.name(vid, "clip_sink");
        self.clip_sink = vid;
        vid
    }

    /// A pointer to word `index` of the status buffer.
    fn status_word(&mut self, index: u32) -> u32 {
        let ptr = self.m.pointer(storage::StorageBuffer, self.u32);
        let zero = self.u(0);
        let index = self.u(index);
        self.v(Op::AccessChain, ptr, &[self.status, zero, index])
    }

    /// Set `bits` in the status word.
    fn status_or(&mut self, bits: u32) {
        let word = self.status_word(0);
        let scope = self.u(scope::Device);
        let sem = self.u(0);
        let bits = self.u(bits);
        self.v(Op::AtomicOr, self.u32, &[word, scope, sem, bits]);
    }

    /// The instructions the BRX at `index` can go to.
    ///
    /// A BRX goes to its register plus the address after it plus its offset. The compiler loads the
    /// register from a jump table in the program's constant data, constant buffer 1, which ships
    /// with the program and holds addresses in the program, so the targets are known at
    /// translation: each word of the constant data that gives an instruction of the program is one.
    /// A word that is not a table entry but happens to give an instruction only adds a target the
    /// BRX never takes.
    fn brx_targets(&self, index: usize) -> Result<Vec<usize>> {
        let op = self.ins[index]
            .operands()
            .iter()
            .find(|o| o.kind == Kind::Brx)
            .ok_or_else(stop_iteration)?;
        let base = (index as i64 + 1) * 16 + op.value;
        let mut targets = Vec::new();
        for chunk in self.constants.as_chunks::<4>().0 {
            let word = i64::from(u32::from_le_bytes(*chunk));
            let at = (word + base) & 0xFFFF_FFFF;
            let (n, rest) = (at / 16, at % 16);
            if rest == 0 && (n as usize) < self.ins.len() && !targets.contains(&(n as usize)) {
                targets.push(n as usize);
            }
        }
        if targets.is_empty() {
            let why = if self.constants.is_empty() {
                "is not known"
            } else {
                "has no word that gives an instruction"
            };
            return Err(Error::unsupported(format!(
                "BRX at {:#x}: its jump table, constant buffer 1, {why}",
                index * 16
            )));
        }
        Ok(targets)
    }

    /// Build the module: the resources, then a loop around a switch on the block number.
    fn run(mut self) -> Result<Translation> {
        self.setup_resources()?;
        let n = self.ins.len();
        let mut leaders = vec![0usize];
        for (i, ins) in self.ins.iter().enumerate() {
            if ins.name == "BRX" {
                leaders.extend(self.brx_targets(i)?);
            }
            if matches!(ins.name, "BRA" | "CALL") {
                let target = label(ins)?;
                if !(0..n as i64).contains(&target) {
                    return Err(Error::unsupported(format!(
                        "branch target {} is outside the program",
                        py_hex(target * 16)
                    )));
                }
                leaders.push(target as usize);
            }
            if matches!(ins.name, "BRA" | "CALL" | "EXIT" | "BRX" | "RET") && i + 1 < n {
                leaders.push(i + 1);
            }
        }
        leaders.sort_unstable();
        leaders.dedup();
        let blocks: Vec<(usize, usize)> = leaders
            .iter()
            .enumerate()
            .map(|(k, &start)| (start, leaders.get(k + 1).copied().unwrap_or(n)))
            .collect();
        if blocks.len() > MAX_BLOCKS {
            return Err(Error::unsupported(format!(
                "{} basic blocks, more than one SPIR-V switch holds ({MAX_BLOCKS})",
                blocks.len()
            )));
        }
        drop(std::mem::take(&mut self.m.code));
        if self.stage == "vertex" {
            // The hardware gives (0, 0, 0, 1) to the components a vertex program does not write.
            let zero = self.m.f32(0);
            let one = self.m.f32(0x3F80_0000);
            let unwritten = self.m.composite(self.vec4f, &[zero, zero, zero, one]);
            let outputs: Vec<u32> = self
                .attrs
                .iter()
                .filter(|&&(s, a, _)| {
                    s == storage::Output && matches!(a, Attr::Named("position") | Attr::Generic(_))
                })
                .map(|&(_, _, var)| var)
                .collect();
            for var in outputs {
                self.m.op(Op::Store, &[var, unwritten]);
            }
        }
        if self.stage == "vertex" && self.clips != 0 {
            let var = self.clip_var();
            for k in 0..u8::BITS - self.clips.leading_zeros() {
                let ptr = self.m.pointer(storage::Output, self.f32);
                let k = self.u(k);
                let at = self.v(Op::AccessChain, ptr, &[var, k]);
                let zero = self.m.f32(0);
                self.m.op(Op::Store, &[at, zero]);
            }
        }
        let [header, dispatch, smerge, cont, merge, default] = std::array::from_fn(|_| self.m.id());
        let labels: Vec<u32> = blocks.iter().map(|_| self.m.id()).collect();
        let pc = self.var(RegFile::Pc, 0);
        let steps = self.var(RegFile::Steps, 0);
        self.m.op(Op::Branch, &[header]);
        self.m.label(header);
        self.m.op(Op::LoopMerge, &[merge, cont, 0]);
        self.m.op(Op::Branch, &[dispatch]);
        self.m.label(dispatch);
        let pcv = self.v(Op::Load, self.u32, &[pc]);
        self.m.op(Op::SelectionMerge, &[smerge, 0]);
        let mut switch = vec![pcv, default];
        for (&(start, _), &label) in blocks.iter().zip(&labels) {
            switch.extend([start as u32, label]);
        }
        self.m.op(Op::Switch, &switch);
        for (&(start, end), &label) in blocks.iter().zip(&labels) {
            self.m.label(label);
            let mut ended = false;
            for i in start..end {
                let ins = &self.ins[i];
                ended = self.emit(ins, i).map_err(|err| {
                    if err.type_name == "Unsupported" {
                        Error::unsupported(format!(
                            "{:#06x} {}: {}",
                            i * 16,
                            ins.text(),
                            err.message
                        ))
                    } else {
                        err
                    }
                })?;
            }
            if !ended {
                let next = self.u(if end < n { end as u32 } else { EXIT_BLOCK });
                self.m.op(Op::Store, &[pc, next]);
            }
            self.m.op(Op::Branch, &[smerge]);
        }
        self.m.label(default);
        let exit = self.u(EXIT_BLOCK);
        self.m.op(Op::Store, &[pc, exit]);
        self.m.op(Op::Branch, &[smerge]);
        self.m.label(smerge);
        let old = self.v(Op::Load, self.u32, &[steps]);
        let one = self.u(1);
        let count = self.v(Op::IAdd, self.u32, &[old, one]);
        self.m.op(Op::Store, &[steps, count]);
        let limit = self.u(self.step_limit);
        let stop = self.b(Op::UGreaterThanEqual, &[count, limit]);
        let after = self.if_(stop);
        self.status_or(STATUS_STEP_LIMIT);
        let exit = self.u(EXIT_BLOCK);
        self.m.op(Op::Store, &[pc, exit]);
        self.end_if(after);
        self.m.op(Op::Branch, &[cont]);
        self.m.label(cont);
        let pcv = self.v(Op::Load, self.u32, &[pc]);
        let exit = self.u(EXIT_BLOCK);
        let done = self.b(Op::IEqual, &[pcv, exit]);
        self.m.op(Op::BranchConditional, &[done, merge, header]);
        self.m.label(merge);
        if self.stage == "fragment" {
            self.fragment_outputs()?;
        }
        self.m.op(Op::Return, &[]);
        self.m.op(Op::FunctionEnd, &[]);
        let body = std::mem::take(&mut self.m.code);
        let function = self.m.id();
        let entry = self.m.id();
        let void = self.m.void();
        let fn_type = self.m.function_type(void, &[]);
        let mut code = Vec::with_capacity(7 + self.vars.len() + body.len());
        spirv::encode(&mut code, Op::Function, &[void, function, 0, fn_type]);
        spirv::encode(&mut code, Op::Label, &[entry]);
        code.extend_from_slice(&self.vars);
        code.extend_from_slice(&body);
        self.m.code = code;
        self.m.name(function, "main");
        if self.interface.len() > MAX_INTERFACE {
            return Err(Error::unsupported(format!(
                "{} interface variables, more than one entry point holds ({MAX_INTERFACE})",
                self.interface.len()
            )));
        }
        let local_size = match (self.stage, self.info) {
            ("compute", Some(info)) => {
                self.m.entry_point(
                    function,
                    "main",
                    &self.interface,
                    execution_model::GLCompute,
                );
                self.m
                    .execution_mode(function, execution_mode::LocalSize, &info.local_size);
                info.local_size
            }
            ("compute", None) => {
                return Err(Error::new(
                    "AttributeError",
                    "'NoneType' object has no attribute 'local_size'",
                ));
            }
            (stage, _) => {
                let model = if stage == "vertex" {
                    execution_model::Vertex
                } else {
                    execution_model::Fragment
                };
                self.m.entry_point(function, "main", &self.interface, model);
                [1, 1, 1]
            }
        };
        if self.stage == "fragment" {
            self.m
                .execution_mode(function, execution_mode::OriginUpperLeft, &[]);
            if self.header.is_some_and(|h| h.depth) {
                self.m
                    .execution_mode(function, execution_mode::DepthReplacing, &[]);
            }
        }
        self.m
            .execution_mode(function, execution_mode::SignedZeroInfNanPreserve, &[32]);
        Ok(Translation {
            spirv: self.m.binary(),
            bindings: self.bindings,
            local_size,
            step_limit: self.step_limit,
            mufu_log: self.log,
            stage: self.stage,
        })
    }

    /// Store the colour targets and depth from the registers that hold them at exit.
    fn fragment_outputs(&mut self) -> Result<()> {
        let Some(header) = self.header else {
            return Ok(());
        };
        let mut reg = 0;
        for (t, &mask) in header.targets().iter().enumerate() {
            for c in 0..4 {
                if (mask >> c) & 1 != 0 {
                    let ptr_ty = self.m.pointer(storage::Output, self.f32);
                    let var = self.attr_var(storage::Output, Attr::Generic(t as u32))?;
                    let c = self.u(c);
                    let ptr = self.v(Op::AccessChain, ptr_ty, &[var, c]);
                    let word = self.load(RegFile::R, reg);
                    let value = self.v(Op::Bitcast, self.f32, &[word]);
                    self.m.op(Op::Store, &[ptr, value]);
                    reg += 1;
                }
            }
        }
        if header.depth {
            // The sample mask, when written, is in the register after the colours; depth is in the
            // next one.
            let word = self.load(RegFile::R, reg + 1);
            let depth = self.v(Op::Bitcast, self.f32, &[word]);
            let var = self.attr_var(storage::Output, Attr::Named("frag_depth"))?;
            self.m.op(Op::Store, &[var, depth]);
        }
        Ok(())
    }

    /// Translate one instruction. Returns true if it stored the next block number.
    fn emit(&mut self, ins: &Instruction, index: usize) -> Result<bool> {
        if let Some(control) = control_rule(ins.name) {
            return control(self, ins, index);
        }
        let Some(rule) = rule(ins.name) else {
            return Err(Error::unsupported(format!(
                "no translation for {}",
                ins.name
            )));
        };
        let after = match &ins.guard {
            Some(guard) => {
                let cond = self.psrc(guard)?;
                Some(self.if_(cond))
            }
            None => None,
        };
        self.index = index;
        rule(self, ins)?;
        if let Some(after) = after {
            self.end_if(after);
        }
        Ok(false)
    }

    /// The guard and the predicate operand (bit 87) together.
    fn cond(&mut self, ins: &Instruction) -> Result<u32> {
        let mut c = self.m.boolean(true);
        if let Some(guard) = &ins.guard {
            c = self.psrc(guard)?;
        }
        if let Some(pred) = ins.operands().first().filter(|op| op.kind == Kind::Pred)
            && !sass::is_pt(pred)
        {
            let p = self.psrc(pred)?;
            c = self.b(Op::LogicalAnd, &[c, p]);
        }
        Ok(c)
    }

    /// The pc variable's next block after instruction `index`.
    fn next_block(&mut self, index: usize) -> u32 {
        self.u(if index + 1 < self.ins.len() {
            index as u32 + 1
        } else {
            EXIT_BLOCK
        })
    }
}

/// Python's StopIteration from `next()` on an empty generator.
pub(crate) fn stop_iteration() -> Error {
    Error::new("StopIteration", "")
}

/// The set of an instruction's modifiers (`_mods`), refusing any outside `allowed`.
#[derive(Clone, Debug, Default)]
pub(crate) struct Mods(Vec<&'static str>);

impl Mods {
    /// Whether the set holds `name`.
    pub(crate) fn has(&self, name: &str) -> bool {
        self.0.contains(&name)
    }

    /// The modifiers, each once.
    pub(crate) fn iter(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.0.iter().copied()
    }
}

/// The non-empty modifiers of `ins`; `Unsupported` naming those outside `allowed`, sorted.
pub(crate) fn mods(ins: &Instruction, allowed: &[&str]) -> Result<Mods> {
    let mut set: Vec<&'static str> = Vec::new();
    for &m in ins.mods() {
        if !m.is_empty() && !set.contains(&m) {
            set.push(m);
        }
    }
    let mut extra: Vec<&str> = set
        .iter()
        .copied()
        .filter(|m| !allowed.contains(m))
        .collect();
    if !extra.is_empty() {
        extra.sort_unstable();
        return Err(Error::unsupported(format!("modifier {}", extra.join("."))));
    }
    Ok(Mods(set))
}

/// Python's unpacking of a list into N names (`a, b = items`): the items as an array, or Python's
/// `ValueError` when the list has another length.
fn unpack<const N: usize, T: Copy>(items: &[T]) -> Result<[T; N]> {
    <[T; N]>::try_from(items).map_err(|_| {
        let got = items.len();
        let what = if got > N { "too many" } else { "not enough" };
        Error::new(
            "ValueError",
            format!("{what} values to unpack (expected {N}, got {got})"),
        )
    })
}

/// Python's unpacking with a starred name last (`a, b, *rest = items`): the first N items and the
/// rest, or Python's `ValueError` when the list is shorter.
fn unpack_rest<const N: usize, T>(items: &[T]) -> Result<(&[T; N], &[T])> {
    items.split_first_chunk().ok_or_else(|| {
        Error::new(
            "ValueError",
            format!(
                "not enough values to unpack (expected at least {N}, got {})",
                items.len()
            ),
        )
    })
}

/// FTZ, then SAT, as the modifiers ask (`_finish`).
fn finish(t: &mut Translator<'_>, r: u32, mods: &Mods) -> u32 {
    let r = if mods.has("FTZ") { t.ftz(r) } else { r };
    if mods.has("SAT") { t.sat(r) } else { r }
}

/// The boolean operation of a predicate combination, `AND`, `OR` or `XOR` (`_combine`).
fn combine(t: &mut Translator<'_>, op: &str, c: u32, q: u32) -> Result<u32> {
    let op = match op {
        "AND" => Op::LogicalAnd,
        "OR" => Op::LogicalOr,
        "XOR" => Op::LogicalNotEqual,
        _ => return Err(Error::unsupported(format!("boolean operation {op}"))),
    };
    Ok(t.b(op, &[c, q]))
}

/// The bit field of `size` bits at `offset` of `x`, sign- or zero-extended (`_int_field`).
fn int_field(t: &mut Translator<'_>, x: u32, offset: u32, size: u32, is_signed: bool) -> u32 {
    if size == 32 {
        return x;
    }
    let op = if is_signed {
        Op::BitFieldSExtract
    } else {
        Op::BitFieldUExtract
    };
    let offset = t.u(offset);
    let size = t.u(size);
    t.v(op, t.u32, &[x, offset, size])
}

/// The block of a branch's label operand (`_label`).
pub(crate) fn label(ins: &Instruction) -> Result<i64> {
    ins.operands()
        .iter()
        .find(|op| op.kind == Kind::Label)
        .map(|op| op.value.div_euclid(16))
        .ok_or_else(stop_iteration)
}

/// A rule of an instruction that runs under its guard.
type Rule = fn(&mut Translator<'_>, &Instruction) -> Result<()>;
/// A control flow rule: it handles its guard itself, and returns whether it stored the next block.
type Control = fn(&mut Translator<'_>, &Instruction, usize) -> Result<bool>;

/// The rule of an instruction (`_RULES`).
fn rule(name: &str) -> Option<Rule> {
    Some(match name {
        "FFMA" => float::ffma,
        "FADD" => float::fadd,
        "FMUL" => float::fmul,
        "FMNMX" => float::fmnmx,
        "FSEL" | "SEL" => float::sel,
        "FSETP" => float::fsetp,
        "FSET" => float::fset,
        "HADD2" => float::hadd2,
        "HSETP2" => float::hsetp2,
        "MUFU" => float::mufu,
        "FRND" => float::frnd,
        "F2I" => float::f2i,
        "I2FP" => float::i2fp,
        "I2F" => float::i2f,
        "MOV" | "UMOV" => integer::mov,
        "ALD" => integer::ald,
        "AST" => integer::ast,
        "IPA" => integer::ipa,
        "LDC" | "ULDC" => integer::ldc,
        "S2R" => integer::s2r,
        "CS2R" => integer::cs2r,
        "P2R" => integer::p2r,
        "R2P" => integer::r2p,
        "IADD3" | "UIADD3" => integer::iadd3,
        "IMAD" | "UIMAD" => integer::imad,
        "LEA" | "ULEA" => integer::lea,
        "LOP3" | "ULOP3" => integer::lop3,
        "PLOP3" => integer::plop3,
        "SHF" | "USHF" => integer::shf,
        "SGXT" => integer::sgxt,
        "IMNMX" => integer::imnmx,
        "PRMT" => integer::prmt,
        "ISETP" | "UISETP" => integer::isetp,
        "IABS" => integer::iabs,
        "POPC" | "UPOPC" => integer::popc,
        "BREV" | "UBREV" => integer::brev,
        "FLO" | "UFLO" => integer::flo,
        "LDS" => memory::lds,
        "STS" => memory::sts,
        "ATOMS" => memory::atoms,
        "SUST" => memory::sust,
        "SULD" => memory::suld,
        "SURED" => memory::sured,
        "SUATOM" => memory::suatom,
        "TEX" => memory::tex,
        "TLD" => memory::tld,
        "TXD" => memory::txd,
        "TXQ" => memory::txq,
        "VOTE" | "VOTEU" => memory::vote,
        "SHFL" => memory::shfl,
        "FSWZADD" => memory::fswzadd,
        _ => return None,
    })
}

/// The control flow rule of an instruction (`_CONTROL`).
fn control_rule(name: &str) -> Option<Control> {
    Some(match name {
        "BRX" => brx,
        "BRA" => bra,
        "CALL" => call,
        "EXIT" => exit,
        "KILL" => kill,
        "BSSY" | "BSYNC" | "BREAK" | "WARPSYNC" | "NOP" | "DEPBAR" => no_effect,
        "BAR" => bar,
        _ => return None,
    })
}

// -- control flow (translate.py lines 966-1050)

/// An indirect branch: its address, compared with each target of its jump tables, selects the
/// next block. One that is none of them ends the thread and sets [`STATUS_BRX`].
fn brx(t: &mut Translator<'_>, ins: &Instruction, index: usize) -> Result<bool> {
    mods(ins, &[])?;
    let op = *ins
        .operands()
        .iter()
        .find(|o| o.kind == Kind::Brx)
        .ok_or_else(stop_iteration)?;
    let Some(reg) = op.index else {
        return Err(Error::new(
            "AttributeError",
            "'NoneType' object has no attribute 'kind'",
        ));
    };
    let base = t.src(&reg.operand())?;
    let offset = t.u((((index as i64 + 1) * 16 + op.value) & 0xFFFF_FFFF) as u32);
    let at = t.v(Op::IAdd, t.u32, &[base, offset]);
    let mut pc = t.u(EXIT_BLOCK);
    for target in t.brx_targets(index)? {
        let address = t.u(target as u32 * 16);
        let hit = t.b(Op::IEqual, &[at, address]);
        let block = t.u(target as u32);
        pc = t.sel(hit, block, pc);
    }
    let cond = t.cond(ins)?;
    let exit = t.u(EXIT_BLOCK);
    let missed = t.b(Op::IEqual, &[pc, exit]);
    let bad = t.b(Op::LogicalAnd, &[cond, missed]);
    let after = t.if_(bad);
    t.status_or(STATUS_BRX);
    t.end_if(after);
    let next = t.next_block(index);
    let var = t.var(RegFile::Pc, 0);
    let value = t.sel(cond, pc, next);
    t.m.op(Op::Store, &[var, value]);
    Ok(true)
}

fn bra(t: &mut Translator<'_>, ins: &Instruction, index: usize) -> Result<bool> {
    mods(ins, &[])?;
    let target = t.u(label(ins)? as u32);
    let next = t.next_block(index);
    let var = t.var(RegFile::Pc, 0);
    let cond = t.cond(ins)?;
    let value = t.sel(cond, target, next);
    t.m.op(Op::Store, &[var, value]);
    Ok(true)
}

fn call(t: &mut Translator<'_>, ins: &Instruction, index: usize) -> Result<bool> {
    mods(ins, &["REL", "NOINC"])?;
    if !ins.mods().contains(&"NOINC") {
        return Err(Error::unsupported("CALL that returns"));
    }
    let mut branch = Instruction::new("BRA", &[], ins.operands());
    branch.address = ins.address;
    branch.opcode = ins.opcode;
    branch.guard = ins.guard;
    bra(t, &branch, index)
}

fn exit(t: &mut Translator<'_>, ins: &Instruction, index: usize) -> Result<bool> {
    mods(ins, &[])?;
    let next = t.next_block(index);
    let var = t.var(RegFile::Pc, 0);
    let cond = t.cond(ins)?;
    let exit = t.u(EXIT_BLOCK);
    let value = t.sel(cond, exit, next);
    t.m.op(Op::Store, &[var, value]);
    Ok(true)
}

fn kill(t: &mut Translator<'_>, ins: &Instruction, _index: usize) -> Result<bool> {
    mods(ins, &[])?;
    if t.stage != "fragment" {
        return Err(Error::unsupported(format!("KILL in a {} program", t.stage)));
    }
    let cond = t.cond(ins)?;
    let then = t.m.id();
    let after = t.m.id();
    t.m.op(Op::SelectionMerge, &[after, 0]);
    t.m.op(Op::BranchConditional, &[cond, then, after]);
    t.m.label(then);
    t.m.op(Op::Kill, &[]);
    t.m.label(after);
    Ok(false)
}

/// Convergence barriers only change which threads run together, which the loop doesn't model.
fn no_effect(_t: &mut Translator<'_>, _ins: &Instruction, _index: usize) -> Result<bool> {
    Ok(false)
}

fn bar(t: &mut Translator<'_>, ins: &Instruction, _index: usize) -> Result<bool> {
    mods(ins, &["SYNC"])?;
    let first = at(ins.operands(), 0)?;
    if ins.guard.is_some() || first.value != 0 {
        return Err(Error::unsupported(
            "BAR.SYNC with a guard or another barrier than 0",
        ));
    }
    let sem = semantics::AcquireRelease | semantics::WorkgroupMemory | semantics::ImageMemory;
    let wg = t.u(scope::Workgroup);
    let sem = t.u(sem);
    t.m.op(Op::ControlBarrier, &[wg, wg, sem]);
    Ok(false)
}
