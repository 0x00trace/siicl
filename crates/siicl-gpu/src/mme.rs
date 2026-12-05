//! The GPU's macro engine (MME64, the kind NVIDIA's GPUs have had since Turing).
//!
//! A driver uploads macros into the 3D class's macro RAM and calls them through methods. A macro
//! reads parameters from the command stream, computes, reads engine registers and writes methods
//! back into the engine. The RAM is shared with the compute class, which calls macros without
//! uploading any.
//!
//! The methods that upload and call macros:
//!
//! - `0x114` LOAD_MME_INSTRUCTION_RAM_POINTER: where the next instruction word goes, counted in
//!   instructions.
//! - `0x118` LOAD_MME_INSTRUCTION_RAM: one instruction word; the position moves on by one word.
//! - `0x11c` LOAD_MME_START_ADDRESS_RAM_POINTER: the slot the next start address goes to.
//! - `0x120` LOAD_MME_START_ADDRESS_RAM: where a slot's macro starts, in instructions; the slot
//!   moves on by one.
//! - `0x3800 + 8j` CALL_MME_MACRO(j): calls macro j; the value is its first parameter.
//! - `0x3804 + 8j` CALL_MME_DATA(j): the next parameter of macro j.
//!
//! An instruction is three words, stored last word first: `b = w2 | w1 << 32 | w0 << 64`.
//!
//! | bits | field |
//! |---|---|
//! | 0 | end mark: the macro ends after the next instruction (a delay slot) |
//! | 1-4 | predicate mode, an index into [`PREDICATES`] |
//! | 5-9 | predicate register |
//! | 10-14, 15-19, 20-24, 25-29 | ALU 0: op, destination, source 0, source 1 |
//! | 30-45 | ALU 0 immediate |
//! | 46-50, 51-55, 56-60, 61-65 | ALU 1: op, destination, source 0, source 1 |
//! | 66-81 | ALU 1 immediate |
//! | 82-84, 85-88 | output 0: method source, emit source |
//! | 89-91, 92-95 | output 1: method source, emit source |
//!
//! Registers 0-23 are general. 24 reads zero, 25 the slot's own immediate (sign-extended), 26 the
//! other slot's, and 27 both as one 32-bit value, the first slot's high. 28 and 29 are the
//! parameters the instruction loads: an instruction that names 28 (as a source, its predicate or an
//! output) takes the next parameter, and one that names 29 the one after it. The hardware waits for
//! a parameter that hasn't arrived, and so does [`MacroCall`], which goes on when
//! [`MacroCall::feed`] gives it.
//!
//! The predicate mode picks four letters, one per ALU slot and output: `T` skips it when the
//! predicate register is non-zero, `F` when it is zero, and `U` always runs it. The letters name
//! the case that skips, as in Mesa's simulator.
//!
//! An output either sets the method (the low 12 bits of its value, in words, and an increment in
//! bits 12-15) or emits its value to the current method, which then moves on by the increment.
//!
//! Branches compare like the set ops and jump when the result equals bit 15 of the immediate, by a
//! signed 13-bit offset; the offset -0x1000 stops the macro. LOOP repeats the next imm-1
//! instructions x times, and skips them when x is 0 (the driver passes 0 for an empty list and no
//! parameters for its body).
//!
//! DREAD and DWRITE share one data RAM across all macros. It is addressed by the first source
//! alone: the immediate is no part of the address in this class (it is from Blackwell on), so the
//! other slot can use it through register 26.
//!
//! Both ALU slots read their sources before either writes its destination; the driver's macros
//! rely on this (a table read into a register the other slot uses as a shift count). Only the
//! carry, and the high word of a product, passes from the first slot to the second.
//!
//! [`MacroRam`] decodes each instruction once, when one of its words is loaded, into a plan
//! that [`MacroCall`] runs without looking at the bit fields again: every source becomes a slot of
//! one register file or a constant, and the predicate becomes two masks.
//!
//! These semantics follow Mesa's public MME64 simulator (MIT), which siicl only read.

use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// The register that reads zero; registers below it are general.
pub const ZERO: u8 = 24;
/// The slot's own immediate, sign-extended.
pub const IMM: u8 = 25;
/// The other slot's immediate, sign-extended.
pub const IMMPAIR: u8 = 26;
/// Both immediates as one value, the first slot's high.
pub const IMM32: u8 = 27;
/// The first parameter the instruction loads.
pub const LOAD0: u8 = 28;
/// The second parameter the instruction loads.
pub const LOAD1: u8 = 29;
/// The number of general registers.
pub const GENERAL_REGISTERS: u8 = 24;

pub const ADD: u8 = 0;
pub const ADDC: u8 = 1;
pub const SUB: u8 = 2;
pub const SUBB: u8 = 3;
pub const MUL: u8 = 4;
pub const MULH: u8 = 5;
pub const MULU: u8 = 6;
pub const EXTENDED: u8 = 7;
pub const CLZ: u8 = 8;
pub const SLL: u8 = 9;
pub const SRL: u8 = 10;
pub const SRA: u8 = 11;
pub const AND: u8 = 12;
pub const NAND: u8 = 13;
pub const OR: u8 = 14;
pub const XOR: u8 = 15;
pub const MERGE: u8 = 16;
pub const SLT: u8 = 17;
pub const SLTU: u8 = 18;
pub const SLE: u8 = 19;
pub const SLEU: u8 = 20;
pub const SEQ: u8 = 21;
pub const STATE: u8 = 22;
pub const LOOP: u8 = 23;
pub const JAL: u8 = 24;
pub const BLT: u8 = 25;
pub const BLTU: u8 = 26;
pub const BLE: u8 = 27;
pub const BLEU: u8 = 28;
pub const BEQ: u8 = 29;
pub const DREAD: u8 = 30;
pub const DWRITE: u8 = 31;

/// Output sources: what an output sets the method from, or emits.
pub const OUT_NONE: u8 = 0;
pub const OUT_ALU0: u8 = 1;
pub const OUT_ALU1: u8 = 2;
pub const OUT_LOAD0: u8 = 3;
pub const OUT_LOAD1: u8 = 4;
pub const OUT_IMM0: u8 = 5;
pub const OUT_IMM1: u8 = 6;
pub const OUT_IMMHIGH0: u8 = 8;
pub const OUT_IMMHIGH1: u8 = 9;
pub const OUT_IMM32: u8 = 10;

/// The letters of each predicate mode, for ALU 0, ALU 1, output 0 and output 1.
pub const PREDICATES: [&str; 16] = [
    "UUUU", "TTTT", "FFFF", "TTUU", "FFUU", "TFUU", "TUUU", "FUUU", "UUTT", "UUTF", "UUTU", "UUFT",
    "UUFF", "UUFU", "UUUT", "UUUF",
];

pub const LOAD_MME_INSTRUCTION_RAM_POINTER: u32 = 0x114;
pub const LOAD_MME_INSTRUCTION_RAM: u32 = 0x118;
pub const LOAD_MME_START_ADDRESS_RAM_POINTER: u32 = 0x11C;
pub const LOAD_MME_START_ADDRESS_RAM: u32 = 0x120;
/// CALL_MME_MACRO(0); the call methods run up to [`CALL_END`].
pub const CALL_MACRO: u32 = 0x3800;
pub const CALL_END: u32 = 0x4000;

/// Macro slots (start addresses).
pub const SLOTS: usize = 256;
/// Instructions the macro RAM holds.
pub const INSTRUCTIONS: usize = 0x4000;
/// Words of the data RAM.
pub const DATA_WORDS: usize = 0x1000;
/// The instructions one call may run before it counts as runaway.
pub const STEP_LIMIT: u32 = 1_000_000;

const WORDS: usize = INSTRUCTIONS * 3;
const M32: u64 = 0xFFFF_FFFF;

/// One ALU slot of an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Alu {
    pub op: u8,
    pub dst: u8,
    pub src0: u8,
    pub src1: u8,
    pub imm: u16,
}

impl Default for Alu {
    /// An ADD of zeros into the zero register: it does nothing.
    fn default() -> Self {
        Alu {
            op: ADD,
            dst: ZERO,
            src0: ZERO,
            src1: ZERO,
            imm: 0,
        }
    }
}

/// One output of an instruction: the source that sets the method and the source it emits
/// (`OUT_NONE` for neither).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Out {
    pub method: u8,
    pub emit: u8,
}

/// One instruction, its fields as the module doc lays them out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Instruction {
    pub alu0: Alu,
    pub alu1: Alu,
    pub out0: Out,
    pub out1: Out,
    pub pred_mode: u8,
    pub pred: u8,
    pub end_next: bool,
}

impl Default for Instruction {
    /// An instruction that does nothing.
    fn default() -> Self {
        Instruction {
            alu0: Alu::default(),
            alu1: Alu::default(),
            out0: Out::default(),
            out1: Out::default(),
            pred_mode: 0,
            pred: ZERO,
            end_next: false,
        }
    }
}

impl Instruction {
    /// The instruction in three words as the RAM stores them.
    pub fn decode(w0: u32, w1: u32, w2: u32) -> Self {
        let b = u128::from(w2) | u128::from(w1) << 32 | u128::from(w0) << 64;
        // The bits lo..=hi of b.
        let bits = |lo: u32, hi: u32| ((b >> lo) & ((1u128 << (hi - lo + 1)) - 1)) as u32;
        let alu = |lo: u32, imm: u32| Alu {
            op: bits(lo, lo + 4) as u8,
            dst: bits(lo + 5, lo + 9) as u8,
            src0: bits(lo + 10, lo + 14) as u8,
            src1: bits(lo + 15, lo + 19) as u8,
            imm: bits(imm, imm + 15) as u16,
        };
        Instruction {
            alu0: alu(10, 30),
            alu1: alu(46, 66),
            out0: Out {
                method: bits(82, 84) as u8,
                emit: bits(85, 88) as u8,
            },
            out1: Out {
                method: bits(89, 91) as u8,
                emit: bits(92, 95) as u8,
            },
            pred_mode: bits(1, 4) as u8,
            pred: bits(5, 9) as u8,
            end_next: b & 1 != 0,
        }
    }

    /// The three words of the instruction, each field cut to its width.
    pub fn encode(&self) -> [u32; 3] {
        let alu = |a: &Alu, lo: u32, imm: u32| {
            u128::from(a.op & 0x1F) << lo
                | u128::from(a.dst & 0x1F) << (lo + 5)
                | u128::from(a.src0 & 0x1F) << (lo + 10)
                | u128::from(a.src1 & 0x1F) << (lo + 15)
                | u128::from(a.imm) << imm
        };
        let b = u128::from(self.end_next)
            | u128::from(self.pred_mode & 0xF) << 1
            | u128::from(self.pred & 0x1F) << 5
            | alu(&self.alu0, 10, 30)
            | alu(&self.alu1, 46, 66)
            | u128::from(self.out0.method & 7) << 82
            | u128::from(self.out0.emit & 0xF) << 85
            | u128::from(self.out1.method & 7) << 89
            | u128::from(self.out1.emit & 0xF) << 92;
        [(b >> 64) as u32, (b >> 32) as u32, b as u32]
    }

    /// Whether the instruction loads the next parameter (register 28) and the one after it (29).
    pub fn loads(&self) -> (bool, bool) {
        let regs = [
            self.pred,
            self.alu0.src0,
            self.alu0.src1,
            self.alu1.src0,
            self.alu1.src1,
        ];
        let outs = [
            self.out0.method,
            self.out0.emit,
            self.out1.method,
            self.out1.emit,
        ];
        let want = |reg: u8, out: u8| regs.contains(&reg) || outs.contains(&out);
        (want(LOAD0, OUT_LOAD0), want(LOAD1, OUT_LOAD1))
    }
}

/// Where the run loop keeps a call's values: the general registers, zero, a sink for writes to the
/// registers that aren't general, the loaded parameters and the two slots' results.
type File = [u32; 32];
/// The file slot that always holds zero.
const F_ZERO: u8 = ZERO;
/// The file slot ALU results go to when the destination isn't a general register.
const F_SINK: u8 = 25;
/// The file slots of the loaded parameters.
const F_LOAD: u8 = 28;
/// The file slots of the ALU results.
const F_RES: u8 = 30;

/// A value an instruction reads: a file slot or'ed with a constant (one of the two is zero).
#[derive(Clone, Copy, Debug)]
struct Source {
    konst: u32,
    slot: u8,
}

impl Source {
    const fn konst(konst: u32) -> Self {
        Source {
            konst,
            slot: F_ZERO,
        }
    }

    const fn slot(slot: u8) -> Self {
        Source { konst: 0, slot }
    }

    #[inline(always)]
    fn value(self, file: &File) -> u32 {
        file[usize::from(self.slot & 31)] | self.konst
    }
}

/// An instruction decoded for [`MacroCall`]: what it loads, what it reads and how its predicate
/// masks the slots and outputs.
#[derive(Clone, Copy, Debug)]
struct Plan {
    /// x and y of ALU 0, then of ALU 1.
    src: [Source; 4],
    pred: Source,
    /// The method and emit sources of output 0, then of output 1.
    out: [Source; 4],
    imm: [u16; 2],
    op: [u8; 2],
    /// The file slot each ALU writes besides its result.
    dst: [u8; 2],
    /// What runs when the predicate register is non-zero, and when it is zero: bits for ALU 0,
    /// ALU 1, output 0 and output 1.
    mask_t: u8,
    mask_f: u8,
    /// Which out sources are present, a bit per entry of `out`.
    outs: u8,
    want0: bool,
    want1: bool,
    end_next: bool,
}

impl Plan {
    fn new(inst: &Instruction) -> Self {
        let imm = [inst.alu0.imm, inst.alu1.imm];
        let s16 = |v: u16| v as i16 as i32 as u32;
        let source = |r: u8, k: usize| match r {
            r if r < GENERAL_REGISTERS => Source::slot(r),
            IMM => Source::konst(s16(imm[k])),
            IMMPAIR => Source::konst(s16(imm[1 - k])),
            IMM32 => Source::konst(u32::from(imm[0]) << 16 | u32::from(imm[1])),
            LOAD0 | LOAD1 => Source::slot(r),
            _ => Source::konst(0), // ZERO and the unused numbers
        };
        let output = |o: u8| match o {
            OUT_ALU0 => Source::slot(F_RES),
            OUT_ALU1 => Source::slot(F_RES + 1),
            OUT_LOAD0 => Source::slot(F_LOAD),
            OUT_LOAD1 => Source::slot(F_LOAD + 1),
            OUT_IMM0 => Source::konst(imm[0].into()),
            OUT_IMM1 => Source::konst(imm[1].into()),
            OUT_IMMHIGH0 => Source::konst((imm[0] >> 12).into()),
            OUT_IMMHIGH1 => Source::konst((imm[1] >> 12).into()),
            OUT_IMM32 => Source::konst(u32::from(imm[0]) << 16 | u32::from(imm[1])),
            _ => Source::konst(0),
        };
        let letters = PREDICATES[usize::from(inst.pred_mode & 0xF)].as_bytes();
        let mask = |skip: u8| {
            (0..4)
                .filter(|&i| letters[i] != skip)
                .fold(0, |m, i| m | 1 << i)
        };
        let outs = [
            inst.out0.method,
            inst.out0.emit,
            inst.out1.method,
            inst.out1.emit,
        ];
        let (want0, want1) = inst.loads();
        let dst = |d: u8| if d < GENERAL_REGISTERS { d } else { F_SINK };
        Plan {
            src: [
                source(inst.alu0.src0, 0),
                source(inst.alu0.src1, 0),
                source(inst.alu1.src0, 1),
                source(inst.alu1.src1, 1),
            ],
            pred: if inst.pred_mode == 0 {
                Source::konst(0)
            } else {
                source(inst.pred, 0)
            },
            out: outs.map(output),
            imm,
            op: [inst.alu0.op & 0x1F, inst.alu1.op & 0x1F],
            dst: [dst(inst.alu0.dst), dst(inst.alu1.dst)],
            mask_t: mask(b'T'),
            mask_f: mask(b'F'),
            outs: (0..4)
                .filter(|&i| outs[i] != OUT_NONE)
                .fold(0, |m, i| m | 1 << i),
            want0,
            want1,
            end_next: inst.end_next,
        }
    }
}

/// The instructions and each slot's start address: the part of the macro RAM that the channels of
/// a group share.
struct MacroCode {
    words: Box<[u32; WORDS]>,
    plans: Box<[Plan; INSTRUCTIONS]>,
    /// Where each slot's macro starts, in instructions.
    starts: [u32; SLOTS],
}

impl fmt::Debug for MacroCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MacroCode").finish_non_exhaustive()
    }
}

impl MacroCode {
    fn new() -> Self {
        let blank = Plan::new(&Instruction::decode(0, 0, 0));
        MacroCode {
            words: vec![0; WORDS].into_boxed_slice().try_into().unwrap(),
            plans: vec![blank; INSTRUCTIONS]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            starts: [0; SLOTS],
        }
    }

    /// Stores one word, and decodes again the instruction it belongs to.
    fn store(&mut self, pointer: usize, word: u32) {
        let index = pointer / 3;
        self.words[pointer] = word;
        let w = &self.words[index * 3..index * 3 + 3];
        self.plans[index] = Plan::new(&Instruction::decode(w[0], w[1], w[2]));
    }

    /// The instruction at `index` (modulo the RAM's size).
    pub fn instruction(&self, index: usize) -> Instruction {
        let i = index % INSTRUCTIONS * 3;
        Instruction::decode(self.words[i], self.words[i + 1], self.words[i + 2])
    }
}

/// The code, locked. No lock is held while another is taken, so a panic is the only way to poison
/// it, and the code is still whole after one.
fn lock(code: &Mutex<MacroCode>) -> MutexGuard<'_, MacroCode> {
    code.lock().unwrap_or_else(PoisonError::into_inner)
}

fn new_dram() -> Box<[u32; DATA_WORDS]> {
    vec![0; DATA_WORDS].into_boxed_slice().try_into().unwrap()
}

/// A channel's macro RAM: the code (the instructions and each slot's start), which the channels of
/// a group share (see [`MacroRam::sharing_code`]), and a data RAM and upload positions of its own.
/// The 3D class uploads macros and the compute class of the same channel calls them.
#[derive(Debug)]
pub struct MacroRam {
    code: Arc<Mutex<MacroCode>>,
    /// The data RAM that DREAD and DWRITE share across all macros.
    pub dram: Box<[u32; DATA_WORDS]>,
    /// Where the next instruction word goes, in words.
    pub pointer: usize,
    /// The slot the next start address goes to.
    pub slot: usize,
}

impl Default for MacroRam {
    fn default() -> Self {
        Self::new()
    }
}

impl MacroRam {
    pub fn new() -> Self {
        MacroRam {
            code: Arc::new(Mutex::new(MacroCode::new())),
            dram: new_dram(),
            pointer: 0,
            slot: 0,
        }
    }

    /// A RAM with this one's code, which an upload through either changes for both, and with a
    /// data RAM and upload positions of its own.
    pub fn sharing_code(&self) -> MacroRam {
        MacroRam {
            code: Arc::clone(&self.code),
            dram: new_dram(),
            pointer: 0,
            slot: 0,
        }
    }

    /// Whether the two RAMs share their code.
    pub fn shares_code_with(&self, other: &MacroRam) -> bool {
        Arc::ptr_eq(&self.code, &other.code)
    }

    /// The code, locked. Kept private: a caller holding the guard while it locks the code through a
    /// RAM sharing it would wait on itself.
    fn code(&self) -> MutexGuard<'_, MacroCode> {
        lock(&self.code)
    }

    /// The instruction words, copied.
    pub fn words(&self) -> Vec<u32> {
        self.code().words.to_vec()
    }

    /// Where each slot's macro starts, in instructions.
    pub fn starts(&self) -> [u32; SLOTS] {
        self.code().starts
    }

    /// LOAD_MME_INSTRUCTION_RAM_POINTER: `value` counts instructions.
    pub fn load_pointer(&mut self, value: u32) {
        self.pointer = (u64::from(value) * 3 % WORDS as u64) as usize;
    }

    /// LOAD_MME_INSTRUCTION_RAM: one word, and the instruction it belongs to decoded again.
    pub fn load(&mut self, word: u32) {
        lock(&self.code).store(self.pointer, word);
        self.pointer = (self.pointer + 1) % WORDS;
    }

    /// LOAD_MME_START_ADDRESS_RAM_POINTER.
    pub fn start_pointer(&mut self, value: u32) {
        self.slot = value as usize % SLOTS;
    }

    /// LOAD_MME_START_ADDRESS_RAM.
    pub fn start_address(&mut self, value: u32) {
        lock(&self.code).starts[self.slot] = value % INSTRUCTIONS as u32;
        self.slot = (self.slot + 1) % SLOTS;
    }

    /// Runs an upload method; false for any other method.
    pub fn write(&mut self, method: u32, value: u32) -> bool {
        match method {
            LOAD_MME_INSTRUCTION_RAM_POINTER => self.load_pointer(value),
            LOAD_MME_INSTRUCTION_RAM => self.load(value),
            LOAD_MME_START_ADDRESS_RAM_POINTER => self.start_pointer(value),
            LOAD_MME_START_ADDRESS_RAM => self.start_address(value),
            _ => return false,
        }
        true
    }

    /// Uploads a macro's words at instruction `start` and points `slot` at it, as a driver does.
    pub fn upload(&mut self, slot: u32, start: u32, words: &[u32]) {
        self.load_pointer(start);
        for &word in words {
            self.load(word);
        }
        self.start_pointer(slot);
        self.start_address(start);
    }

    /// The instruction at `index` (modulo the RAM's size).
    pub fn instruction(&self, index: usize) -> Instruction {
        lock(&self.code).instruction(index)
    }

    /// Starts a call of `slot` with its first parameter.
    pub fn begin(
        &mut self,
        host: &mut impl MacroHost,
        slot: usize,
        first: u32,
    ) -> Result<MacroCall, MacroError> {
        let mut call = MacroCall::new(self, slot);
        call.feed(self, host, first)?;
        Ok(call)
    }
}

/// What a macro reaches outside the RAM: the engine's registers, the methods it emits, and the log.
pub trait MacroHost {
    /// The engine's register at method address `method` (STATE).
    fn state(&mut self, method: u32) -> u32;
    /// A method the macro writes into the engine. `params` are the call's parameters, so that a
    /// method that reads more of them from memory (MME_DMA_READ_FIFOED) can append them.
    fn emit(&mut self, method: u32, value: u32, params: &mut Vec<u32>);
    /// A line for the boot log.
    fn note(&mut self, _text: &str) {}
}

/// A macro ran [`STEP_LIMIT`] instructions in one call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MacroError {
    pub slot: usize,
}

impl fmt::Display for MacroError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "macro {} ran {STEP_LIMIT} instructions", self.slot)
    }
}

impl std::error::Error for MacroError {}

/// One run of a macro. It runs as far as the parameters fed so far let it; `done` once it ends.
#[derive(Clone, Debug)]
pub struct MacroCall {
    pub slot: usize,
    /// Where the macro starts, read when the call began.
    pub base: u32,
    pub params: Vec<u32>,
    /// The parameters loaded so far.
    pub used: usize,
    /// Parameters fed after the macro ended.
    pub extra: u32,
    pub done: bool,
    pub steps: u32,
    file: File,
    carry: u32,
    ip: u32,
    next_ip: i64,
    end_next: bool,
    stop: bool,
    loop_count: u32,
    loop_start: i64,
    loop_end: i64,
    method: u32,
    inc: u32,
    /// The code the call began with: a channel that moves to another group's macros finishes the
    /// call it is in with the code it started.
    code: Option<Arc<Mutex<MacroCode>>>,
}

impl MacroCall {
    /// A call of `slot` from where the RAM's start address table points, with no parameters yet.
    pub fn new(ram: &MacroRam, slot: usize) -> Self {
        let slot = slot % SLOTS;
        MacroCall {
            code: Some(Arc::clone(&ram.code)),
            ..MacroCall::at(slot, ram.code().starts[slot])
        }
    }

    /// A call of `slot` that starts at instruction `base`.
    fn at(slot: usize, base: u32) -> Self {
        MacroCall {
            slot,
            base,
            params: Vec::new(),
            used: 0,
            extra: 0,
            done: false,
            steps: 0,
            file: [0; 32],
            carry: 0,
            ip: 0,
            next_ip: 0,
            end_next: false,
            stop: false,
            loop_count: 0,
            loop_start: 0,
            loop_end: 0,
            method: 0,
            inc: 0,
            code: None,
        }
    }

    /// Starts the call over as a new call of `slot`, keeping the parameter buffer.
    fn restart(&mut self, ram: &MacroRam, slot: usize) {
        let mut params = std::mem::take(&mut self.params);
        params.clear();
        *self = MacroCall {
            params,
            ..MacroCall::new(ram, slot)
        };
    }

    /// The general registers.
    pub fn regs(&self) -> &[u32] {
        &self.file[..usize::from(GENERAL_REGISTERS)]
    }

    /// Gives the call its next parameter and runs it as far as it can go. The instructions come
    /// from the code the call began with, and DREAD and DWRITE use `ram`'s data RAM.
    pub fn feed(
        &mut self,
        ram: &mut MacroRam,
        host: &mut impl MacroHost,
        value: u32,
    ) -> Result<(), MacroError> {
        if self.done {
            self.extra += 1;
            return Ok(());
        }
        self.params.push(value);
        self.run(ram, host)
    }

    fn run(&mut self, ram: &mut MacroRam, host: &mut impl MacroHost) -> Result<(), MacroError> {
        let code = Arc::clone(self.code.as_ref().unwrap_or(&ram.code));
        let code = lock(&code);
        let (plans, dram) = (&code.plans, &mut ram.dram);
        loop {
            let p = &plans[(self.base + self.ip) as usize % INSTRUCTIONS];
            if self.used + usize::from(p.want0) + usize::from(p.want1) > self.params.len() {
                return Ok(()); // wait for the next parameter
            }
            self.steps += 1;
            if self.steps > STEP_LIMIT {
                self.done = true;
                return Err(MacroError { slot: self.slot });
            }
            if p.want0 {
                self.file[usize::from(F_LOAD)] = self.params[self.used];
                self.used += 1;
            }
            if p.want1 {
                self.file[usize::from(F_LOAD) + 1] = self.params[self.used];
                self.used += 1;
            }
            self.next_ip = i64::from(self.ip) + 1;
            self.stop = false;
            let file = &self.file;
            let mask = if p.pred.value(file) != 0 {
                p.mask_t
            } else {
                p.mask_f
            };
            // Both slots read their sources before either writes its destination.
            let [x0, y0, x1, y1] = p.src.map(|s| s.value(file));
            if mask & 1 != 0 {
                self.alu(0, p, x0, y0, dram, host);
            }
            if mask & 2 != 0 {
                self.alu(1, p, x1, y1, dram, host);
            }
            for o in 0..2 {
                if mask & (4 << o) == 0 {
                    continue;
                }
                if p.outs & (1 << (2 * o)) != 0 {
                    let value = p.out[2 * o].value(&self.file);
                    self.method = (value & 0xFFF) << 2;
                    self.inc = (value >> 12) & 0xF;
                }
                if p.outs & (2 << (2 * o)) != 0 {
                    let value = p.out[2 * o + 1].value(&self.file);
                    host.emit(self.method, value, &mut self.params);
                    self.method = (self.method + self.inc * 4) & 0xFFFF;
                }
            }
            if self.end_next || self.stop {
                self.done = true;
                return Ok(());
            }
            // The end mark counts only when control falls through: a taken branch carries on, so a
            // loop whose back branch is marked ends after the instruction that follows its last pass.
            self.end_next = p.end_next && self.next_ip == i64::from(self.ip) + 1;
            if self.loop_count > 0 && i64::from(self.ip) == self.loop_end {
                self.loop_count -= 1;
                self.next_ip = self.loop_start + 1;
            }
            self.ip = (self.next_ip & 0xFFFF) as u32;
        }
    }

    /// Whether the compare of a set or branch op holds.
    #[inline(always)]
    fn cond(op: u8, x: u32, y: u32) -> bool {
        match op {
            SLT | BLT => (x as i32) < (y as i32),
            SLTU | BLTU => x < y,
            SLE | BLE => (x as i32) <= (y as i32),
            SLEU | BLEU => x <= y,
            _ => x == y,
        }
    }

    /// Runs ALU slot `k` of plan `p` on its sources `x` and `y`.
    #[inline(always)]
    fn alu(
        &mut self,
        k: usize,
        p: &Plan,
        x: u32,
        y: u32,
        dram: &mut [u32; DATA_WORDS],
        host: &mut impl MacroHost,
    ) {
        let imm = p.imm[k];
        let r = match p.op[k] {
            ADD => {
                let r = x.wrapping_add(y);
                self.carry = u32::from(r < x);
                r
            }
            ADDC => x.wrapping_add(y).wrapping_add(self.carry),
            SUB => {
                let r = x.wrapping_sub(y);
                self.carry = u32::from(r > x);
                r
            }
            SUBB => x.wrapping_sub(y).wrapping_sub(self.carry),
            MUL => {
                let t = i64::from(x as i32).wrapping_mul(i64::from(y as i32)) as u64;
                self.carry = (t >> 32) as u32;
                t as u32
            }
            MULH => self.carry,
            MULU => {
                let t = u64::from(x) * u64::from(y);
                self.carry = (t >> 32) as u32;
                t as u32
            }
            EXTENDED => 0, // a barrier for FIFO-ordered reads; nothing to wait for here
            CLZ => x.leading_zeros(),
            SLL => x << (y & 31),
            SRL => x >> (y & 31),
            SRA => ((x as i32) >> (y & 31)) as u32,
            AND => x & y,
            NAND => !(x & y),
            OR => x | y,
            XOR => x ^ y,
            MERGE => {
                let dst_pos = u32::from(imm >> 10) & 0x3F;
                let n = u32::from(imm >> 5) & 0x1F;
                let src_pos = u32::from(imm) & 0x1F;
                if dst_pos >= 32 {
                    x // the field lands above the 32 bits kept
                } else {
                    let mask = (1u64 << n) - 1;
                    let (x, y) = (u64::from(x), u64::from(y));
                    (((x & !(mask << dst_pos)) | (((y >> src_pos) & mask) << dst_pos)) & M32) as u32
                }
            }
            SLT..=SEQ => {
                if Self::cond(p.op[k], x, y) {
                    u32::MAX
                } else {
                    0
                }
            }
            STATE => host.state((x.wrapping_add(y) & 0xFFFF) * 4),
            LOOP => {
                self.loop_start = i64::from(self.ip);
                self.loop_end = i64::from(self.ip) + i64::from(imm) - 1;
                if x == 0 {
                    self.loop_count = 0;
                    self.next_ip = self.loop_end + 1; // an empty loop skips its body
                } else {
                    self.loop_count = x - 1;
                }
                0
            }
            JAL => {
                self.next_ip = i64::from(self.ip) + i64::from(imm & 0x7FFF);
                0
            }
            BLT..=BEQ => {
                if Self::cond(p.op[k], x, y) == (imm & 0x8000 != 0) {
                    // a signed 13-bit offset
                    let offset = i64::from(((imm & 0x1FFF) << 3) as i16 >> 3);
                    if offset == -0x1000 {
                        self.stop = true;
                    } else {
                        self.next_ip = i64::from(self.ip) + offset;
                    }
                }
                0
            }
            DREAD => dram[x as usize % DATA_WORDS],
            _ => {
                // DWRITE
                dram[x as usize % DATA_WORDS] = y;
                0
            }
        };
        self.file[usize::from(F_RES) + k] = r;
        self.file[usize::from(p.dst[k] & 31)] = r;
    }
}

/// The macro methods of one engine: uploads (when `uploads`) and calls, with the parameters fed as
/// they arrive.
///
/// Pass every method the engine receives to [`Caller::write`]; it returns false for the others. A
/// call still waiting when another method arrives (or when [`Caller::flush`] is called) starved: the
/// method it wanted never came. It is dropped, and logged once per slot.
///
/// The methods a macro emits go to [`MacroHost::emit`] and never back through the caller, so a
/// macro can't upload or call macros.
#[derive(Clone, Debug)]
pub struct Caller {
    /// Whether the engine takes the upload methods (the 3D class does, compute doesn't).
    pub uploads: bool,
    /// Calls of each slot.
    pub calls: [u32; SLOTS],
    /// Calls of each slot that starved.
    pub starved: [u32; SLOTS],
    /// Parameters for each slot that came with no call of it running.
    pub stray: [u32; SLOTS],
    call: MacroCall,
    active: bool,
}

impl Caller {
    pub fn new(uploads: bool) -> Self {
        Caller {
            uploads,
            calls: [0; SLOTS],
            starved: [0; SLOTS],
            stray: [0; SLOTS],
            call: MacroCall::at(0, 0),
            active: false,
        }
    }

    /// The current call, if any (it may be done).
    pub fn call(&self) -> Option<&MacroCall> {
        self.active.then_some(&self.call)
    }

    /// Takes a method the engine received: true when it was a macro method that this took.
    pub fn write(
        &mut self,
        ram: &mut MacroRam,
        host: &mut impl MacroHost,
        method: u32,
        value: u32,
    ) -> Result<bool, MacroError> {
        if (CALL_MACRO..CALL_END).contains(&method) {
            let slot = ((method - CALL_MACRO) / 8) as usize;
            if method & 4 != 0 {
                if self.active && self.call.slot == slot {
                    self.call.feed(ram, host, value)?;
                } else {
                    if self.stray[slot] == 0 {
                        host.note(&format!("data for macro {slot} without a call"));
                    }
                    self.stray[slot] += 1;
                }
                return Ok(true);
            }
            self.flush(host);
            self.calls[slot] += 1;
            self.call.restart(ram, slot);
            self.active = true;
            self.call.feed(ram, host, value)?;
            return Ok(true);
        }
        self.flush(host);
        Ok(self.uploads && ram.write(method, value))
    }

    /// Ends the current call: one still waiting for parameters starved.
    pub fn flush(&mut self, host: &mut impl MacroHost) {
        if !std::mem::replace(&mut self.active, false) || self.call.done {
            return;
        }
        let slot = self.call.slot;
        if self.starved[slot] == 0 {
            host.note(&format!(
                "macro {slot} starved after {} parameters",
                self.call.used
            ));
        }
        self.starved[slot] += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::*;
    use std::collections::HashMap;

    const M32: u32 = u32::MAX;
    #[derive(Default)]
    struct Host {
        state: HashMap<u32, u32>,
        reads: Vec<u32>,
        emits: Vec<(u32, u32)>,
        notes: Vec<String>,
    }

    impl MacroHost for Host {
        fn state(&mut self, method: u32) -> u32 {
            self.reads.push(method);
            self.state.get(&method).copied().unwrap_or(0)
        }

        fn emit(&mut self, method: u32, value: u32, _params: &mut Vec<u32>) {
            self.emits.push((method, value));
        }

        fn note(&mut self, text: &str) {
            self.notes.push(text.to_string());
        }
    }

    struct Run {
        ram: MacroRam,
        host: Host,
        slot: usize,
    }

    impl Run {
        fn new(insts: &[Instruction]) -> Self {
            Run::with(MacroRam::new(), 3, 17, insts, true)
        }

        fn with(
            mut ram: MacroRam,
            slot: usize,
            start: u32,
            insts: &[Instruction],
            end: bool,
        ) -> Self {
            ram.upload(slot as u32, start, &program(insts, end));
            Run {
                ram,
                host: Host::default(),
                slot,
            }
        }

        fn call(&mut self, params: &[u32]) -> MacroCall {
            self.try_call(params).unwrap()
        }

        fn try_call(&mut self, params: &[u32]) -> Result<MacroCall, MacroError> {
            let mut c = self.ram.begin(&mut self.host, self.slot, params[0])?;
            for &p in &params[1..] {
                c.feed(&mut self.ram, &mut self.host, p)?;
            }
            Ok(c)
        }

        fn feed(&mut self, c: &mut MacroCall, value: u32) {
            c.feed(&mut self.ram, &mut self.host, value).unwrap();
        }

        fn values(&self) -> Vec<u32> {
            self.host.emits.iter().map(|e| e.1).collect()
        }
    }

    /// op(x, y) with x and y passed as parameters.
    fn binop(op: u8, x: u32, y: u32, imm: i64) -> u32 {
        let mut r = Run::new(&[one(alu(op, 0, LOAD0, LOAD1, imm)), emit_reg(0, 0x400)]);
        let c = r.call(&[x, y]);
        assert!(c.done);
        r.host.emits[0].1
    }

    #[test]
    fn encode_decode_round_trip() {
        let i = Instruction {
            pred_mode: 9,
            pred: 4,
            end_next: true,
            ..inst(
                alu(MERGE, 5, 6, 7, 0xBEEF),
                alu(DWRITE, 23, LOAD0, LOAD1, 0x1234),
                out(OUT_IMM1, OUT_IMM32), // the method field holds 3 bits, the emit field 4
                out(OUT_ALU1, OUT_IMMHIGH0),
            )
        };
        let [w0, w1, w2] = i.encode();
        assert_eq!(Instruction::decode(w0, w1, w2), i);
        let blank = Instruction {
            alu0: Alu {
                op: 0,
                dst: 0,
                src0: 0,
                src1: 0,
                imm: 0,
            },
            alu1: Alu {
                op: 0,
                dst: 0,
                src0: 0,
                src1: 0,
                imm: 0,
            },
            out0: out(0, 0),
            out1: out(0, 0xF),
            pred_mode: 0,
            pred: 0,
            end_next: true,
        };
        let [w0, _, w2] = blank.encode();
        assert_eq!(w2, 1);
        assert_eq!(w0, 0xF000_0000);
    }

    #[test]
    fn alu_ops() {
        let neg = |v: i64| v as u32;
        let cases: &[(u8, u32, u32, i64, u32)] = &[
            (ADD, 5, 7, 0, 12),
            (ADD, M32, 2, 0, 1),
            (SUB, 5, 7, 0, neg(5 - 7)),
            (MUL, neg(-3), 7, 0, neg(-21)),
            (MULU, 0x10000, 0x10000, 0, 0),
            (CLZ, 0x00F0_0000, 0, 0, 8),
            (CLZ, 0, 0, 0, 32),
            (SLL, 0x8000_0001, 33, 0, 2),
            (SRL, 0x8000_0000, 4, 0, 0x0800_0000),
            (SRA, 0x8000_0000, 4, 0, 0xF800_0000),
            (AND, 0xF0F0, 0xFF00, 0, 0xF000),
            (NAND, 0xF0F0, 0xFF00, 0, 0xFFFF_0FFF),
            (OR, 0xF0F0, 0xFF00, 0, 0xFFF0),
            (XOR, 0xF0F0, 0xFF00, 0, 0x0FF0),
            (
                MERGE,
                0xFFFF_FFFF,
                0xA00,
                12 << 10 | 4 << 5 | 8,
                0xFFFF_AFFF,
            ),
            (SLT, M32, 1, 0, M32),
            (SLT, 1, M32, 0, 0),
            (SLTU, M32, 1, 0, 0),
            (SLTU, 1, 2, 0, M32),
            (SLE, 2, 2, 0, M32),
            (SLE, neg(-2), neg(-3), 0, 0),
            (SLEU, 3, 2, 0, 0),
            (SLEU, 2, 2, 0, M32),
            (SEQ, 9, 9, 0, M32),
            (SEQ, 9, 8, 0, 0),
            (EXTENDED, 0x1000, 1, 0, 0),
        ];
        for &(op, x, y, imm, expect) in cases {
            assert_eq!(binop(op, x, y, imm), expect, "op {op} x {x:#x} y {y:#x}");
        }
    }

    #[test]
    fn carry() {
        let run = |op0: u8, op1: u8, a: u64, b: u64| {
            let mut r = Run::new(&[
                inst(
                    alu(ADD, 0, LOAD0, ZERO, 0),
                    alu(ADD, 1, LOAD1, ZERO, 0),
                    O0,
                    O0,
                ),
                inst(alu(op0, 2, 0, LOAD0, 0), alu(op1, 3, 1, LOAD1, 0), O0, O0),
                emit_reg(2, 0x400),
                emit_reg(3, 0x400),
            ]);
            r.call(&[a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]);
            u64::from(r.host.emits[1].1) << 32 | u64::from(r.host.emits[0].1)
        };
        let (a, b) = (0x1_FFFF_FFFFu64, 0x2_0000_0001u64);
        assert_eq!(run(ADD, ADDC, a, b), a + b);
        assert_eq!(run(SUB, SUBB, b, a), b - a);
        assert_eq!(run(SUB, SUBB, a, b), a.wrapping_sub(b));
    }

    #[test]
    fn mul_high() {
        let cases: &[(u8, u32, u32, u64)] = &[
            (
                MUL,
                (-5i32) as u32,
                0x7000_0000,
                (-5i64 * 0x7000_0000) as u64,
            ),
            (MULU, M32, M32, u64::from(M32) * u64::from(M32)),
        ];
        for &(op, x, y, product) in cases {
            let mut r = Run::new(&[
                inst(
                    alu(op, 0, LOAD0, LOAD1, 0),
                    alu(MULH, 1, ZERO, ZERO, 0),
                    O0,
                    O0,
                ),
                emit_reg(0, 0x400),
                emit_reg(1, 0x400),
            ]);
            r.call(&[x, y]);
            assert_eq!(r.values(), [product as u32, (product >> 32) as u32]);
        }
    }

    #[test]
    fn immediates() {
        let mut r = Run::new(&[
            inst(
                alu(ADD, 0, IMM, ZERO, -2),
                alu(ADD, 1, IMMPAIR, ZERO, 0x7FFF),
                O0,
                O0,
            ),
            inst(alu(ADD, 2, IMM32, ZERO, 0x1234), put(0x5678), O0, O0),
            emit_reg(0, 0x400),
            emit_reg(1, 0x400),
            emit_reg(2, 0x400),
        ]);
        r.call(&[0]);
        assert_eq!(r.values(), [(-2i32) as u32, (-2i32) as u32, 0x1234_5678]);

        let mut r = Run::new(&[
            inst(
                put(0x3000),
                put(emit_method(0x500, 1)),
                out(OUT_IMM1, OUT_IMMHIGH0),
                O0,
            ),
            inst(
                put(0xAAAA),
                alu(ADD, 0, LOAD0, LOAD1, 0xBBBB),
                out(0, OUT_IMM1),
                out(0, OUT_IMM32),
            ),
            inst(
                A0,
                alu(ADD, 5, LOAD0, IMM, 1),
                out(0, OUT_ALU1),
                out(0, OUT_LOAD1),
            ),
            inst(A0, A0, out(0, OUT_IMM0), O0),
        ]);
        r.call(&[10, 20, 30, 40]);
        assert_eq!(
            r.host.emits,
            [
                (0x500, 3),
                (0x504, 0xBBBB),
                (0x508, 0xAAAA_BBBB),
                (0x50C, 31),
                (0x510, 40),
                (0x514, 0)
            ]
        );
    }

    #[test]
    fn predicates() {
        let run = |value: u32| {
            let mut r = Run::new(&[
                one(alu(ADD, 0, LOAD0, ZERO, 0)),
                Instruction {
                    pred_mode: 5,
                    pred: 0,
                    ..inst(
                        alu(ADD, 1, IMM, ZERO, 11),
                        alu(ADD, 2, IMM, ZERO, 22),
                        O0,
                        O0,
                    )
                },
                emit_reg(1, 0x400),
                emit_reg(2, 0x400),
            ]);
            r.call(&[value]);
            r.values()
        };
        assert_eq!(run(0), [11, 0]);
        assert_eq!(run(7), [0, 22]);

        // UUUF: output 1 runs only when the predicate is non-zero.
        let count = |value: u32| {
            let mut r = Run::new(&[Instruction {
                pred_mode: 15,
                pred: LOAD0,
                ..inst(
                    put(emit_method(0x400, 1)),
                    A0,
                    out(OUT_ALU0, OUT_LOAD0),
                    out(0, OUT_LOAD0),
                )
            }]);
            r.call(&[value]);
            r.host.emits.len()
        };
        assert_eq!(count(0), 1);
        assert_eq!(count(1), 2);
    }

    #[test]
    fn branches() {
        let taken = |op: u8, x: u32, y: u32, expect: bool| {
            let mut r = Run::new(&[
                one(alu(
                    op,
                    ZERO,
                    LOAD0,
                    LOAD1,
                    if expect { 0x8000 } else { 0 } | 2,
                )),
                one(alu(ADD, 0, IMM, ZERO, 1)),
                emit_reg(0, 0x400),
            ]);
            let c = r.call(&[x, y]);
            assert!(c.done);
            r.host.emits[0].1 == 0
        };
        let neg = M32;
        assert!(taken(BLT, neg, 0, true));
        assert!(!taken(BLT, 0, neg, true));
        assert!(taken(BLT, 0, neg, false));
        assert!(taken(BLTU, 0, neg, true));
        assert!(!taken(BLTU, neg, 0, true));
        assert!(taken(BLE, 3, 3, true));
        assert!(!taken(BLE, 4, 3, true));
        assert!(taken(BLEU, 3, 3, true));
        assert!(!taken(BLEU, neg, 3, true));
        assert!(taken(BEQ, 5, 5, true));
        assert!(taken(BEQ, 5, 6, false));
        assert!(!taken(BEQ, 5, 6, true));
    }

    /// Counts register 0 down from the parameter, emitting each value to 0x600.
    fn countdown() -> [Instruction; 2] {
        [
            one(alu(ADD, 0, LOAD0, ZERO, 0)),
            inst(
                alu(ADD, 0, 0, IMM, -1),
                put(emit_method(0x600, 0)),
                out(OUT_IMM1, OUT_ALU0),
                O0,
            ),
        ]
    }

    #[test]
    fn backward_branch() {
        let [a, b] = countdown();
        let mut r = Run::new(&[
            a,
            b,
            one(alu(BEQ, ZERO, 0, ZERO, 0x1FFF /* -1 */)),
            Instruction::default(),
        ]);
        r.call(&[3]);
        assert_eq!(r.values(), [2, 1, 0]);
    }

    #[test]
    fn end_mark_on_a_taken_branch_waits_for_the_fall_through() {
        let [a, b] = countdown();
        let mut r = Run::with(
            MacroRam::new(),
            3,
            17,
            &[
                a,
                b,
                ended(one(alu(BEQ, ZERO, 0, ZERO, 0x1FFF /* -1 */))),
                emit_reg(0, 0x700),
                emit_reg(0, 0x800),
            ],
            false,
        );
        let c = r.call(&[3]);
        assert!(c.done);
        assert_eq!(
            r.host.emits,
            [(0x600, 2), (0x600, 1), (0x600, 0), (0x700, 0)]
        );
    }

    #[test]
    fn branch_offset_of_minus_0x1000_stops() {
        let mut r = Run::new(&[
            inst(
                alu(BEQ, ZERO, ZERO, ZERO, 0x9000),
                put(emit_method(0x400, 0)),
                out(OUT_IMM1, OUT_IMM1),
                O0,
            ),
            emit_reg(ZERO, 0x400),
        ]);
        let c = r.call(&[0]);
        assert!(c.done);
        assert_eq!(r.host.emits.len(), 1);
    }

    #[test]
    fn jal() {
        let mut r = Run::new(&[
            one(alu(JAL, ZERO, ZERO, ZERO, 0x8000 | 2)),
            one(alu(ADD, 0, IMM, ZERO, 9)),
            emit_reg(0, 0x400),
        ]);
        r.call(&[0]);
        assert_eq!(r.host.emits, [(0x400, 0)]);
    }

    #[test]
    fn loop_runs_its_body() {
        let run = |n: u32| {
            let mut r = Run::new(&[
                one(alu(LOOP, ZERO, LOAD0, ZERO, 3)),
                one(alu(ADD, 0, 0, IMM, 1)),
                one(alu(ADD, 1, 1, IMM, 10)),
                emit_reg(0, 0x400),
                emit_reg(1, 0x400),
            ]);
            r.call(&[n]);
            r.values()
        };
        assert_eq!(run(4), [4, 40]);
        assert_eq!(run(1), [1, 10]);
        assert_eq!(run(0), [0, 0]);
    }

    #[test]
    fn loop_with_loads() {
        let mut r = Run::new(&[
            inst(
                alu(LOOP, ZERO, LOAD0, ZERO, 2),
                put(emit_method(0x700, 1)),
                out(OUT_IMM1, 0),
                O0,
            ),
            inst(A0, A0, out(0, OUT_LOAD0), O0),
            Instruction::default(),
        ]);
        r.call(&[3, 7, 8, 9]);
        assert_eq!(r.host.emits, [(0x700, 7), (0x704, 8), (0x708, 9)]);
    }

    #[test]
    fn end_mark_runs_one_more_instruction() {
        let mut r = Run::with(
            MacroRam::new(),
            3,
            17,
            &[
                ended(inst(
                    put(emit_method(0x400, 0)),
                    A0,
                    out(OUT_ALU0, OUT_IMM0),
                    O0,
                )),
                inst(A0, A0, out(0, OUT_IMM0), O0),
                inst(A0, A0, out(0, OUT_IMM0), O0),
            ],
            false,
        );
        r.call(&[0]);
        assert_eq!(r.host.emits.len(), 2);
    }

    #[test]
    fn state_reads() {
        let mut r = Run::new(&[one(alu(STATE, 0, LOAD0, IMM, 2)), emit_reg(0, 0x400)]);
        r.host.state.insert(0x40C, 0xCAFE);
        r.call(&[0x101]);
        assert_eq!(r.host.reads, [0x40C]);
        assert_eq!(r.host.emits[0].1, 0xCAFE);

        let mut r = Run::new(&[one(alu(STATE, 0, LOAD0, LOAD1, 0)), emit_reg(0, 0x400)]);
        r.call(&[0xFFFF, 2]);
        assert_eq!(r.host.reads, [4]);
    }

    #[test]
    fn data_ram() {
        let mut r = Run::with(
            MacroRam::new(),
            1,
            0,
            &[one(alu(DWRITE, ZERO, LOAD0, LOAD1, 4))],
            true,
        );
        r.call(&[10, 0x77]);
        assert_eq!(r.ram.dram[10], 0x77);
        assert_eq!(r.ram.dram[14], 0);

        let mut r = Run::with(
            r.ram,
            2,
            40,
            &[one(alu(DREAD, 0, LOAD0, ZERO, 4)), emit_reg(0, 0x400)],
            true,
        );
        r.call(&[10]);
        assert_eq!(r.host.emits[0].1, 0x77);

        r.ram.dram[0x123] = 0x55;
        let mut r = Run::with(
            r.ram,
            3,
            80,
            &[one(alu(DREAD, 0, IMM, ZERO, 0x123)), emit_reg(0, 0x400)],
            true,
        );
        r.call(&[0]);
        assert_eq!(r.host.emits[0].1, 0x55);
    }

    #[test]
    fn both_slots_read_before_either_writes() {
        let mut r = Run::new(&[
            inst(
                alu(ADD, 0, LOAD0, ZERO, 0),
                alu(ADD, 5, LOAD1, ZERO, 0),
                O0,
                O0,
            ),
            inst(
                alu(DREAD, 0, 5, ZERO, 1),
                alu(SLL, 1, IMMPAIR, 0, 0),
                O0,
                O0,
            ),
            emit_reg(0, 0x400),
            emit_reg(1, 0x400),
        ]);
        r.ram.dram[20] = 9;
        r.call(&[3, 20]);
        assert_eq!(r.values(), [9, 8]);

        let mut r = Run::new(&[
            inst(
                alu(ADD, 5, LOAD0, ZERO, 0),
                alu(ADD, 8, LOAD1, ZERO, 0),
                O0,
                O0,
            ),
            inst(
                alu(ADD, 5, LOAD0, ZERO, 0),
                alu(DWRITE, ZERO, 5, 8, 0),
                O0,
                O0,
            ),
            emit_reg(5, 0x400),
        ]);
        r.call(&[30, 0x61, 700]);
        assert_eq!(r.ram.dram[30], 0x61);
        assert_eq!(r.ram.dram[700], 0);
        assert_eq!(r.values(), [700]);

        let mut r = Run::new(&[
            inst(
                alu(ADD, 0, LOAD0, ZERO, 0),
                alu(ADD, 1, LOAD1, ZERO, 0),
                O0,
                O0,
            ),
            inst(alu(ADD, 0, 1, ZERO, 0), alu(ADD, 1, 0, ZERO, 0), O0, O0),
            emit_reg(0, 0x400),
            emit_reg(1, 0x400),
        ]);
        r.call(&[1, 2]);
        assert_eq!(r.values(), [2, 1]);
    }

    #[test]
    fn call_waits_for_parameters() {
        let mut r = Run::new(&[
            one(alu(ADD, 0, LOAD0, ZERO, 0)),
            one(alu(ADD, 1, LOAD0, LOAD1, 0)),
            inst(
                alu(ADD, 0, 0, 1, 0),
                put(emit_method(0x400, 0)),
                out(OUT_IMM1, OUT_ALU0),
                O0,
            ),
        ]);
        let mut c = r.call(&[1]);
        assert!(!c.done && c.used == 1);
        r.feed(&mut c, 2);
        assert!(!c.done && c.used == 1);
        r.feed(&mut c, 3);
        assert!(c.done);
        assert_eq!(r.host.emits, [(0x400, 6)]);
        r.feed(&mut c, 4);
        assert_eq!(c.extra, 1);
    }

    #[test]
    fn uploads_through_methods() {
        let mut ram = MacroRam::new();
        let words = program(&[emit_reg(LOAD0, 0x480)], true);
        assert!(ram.write(LOAD_MME_INSTRUCTION_RAM_POINTER, 5));
        for &w in &words {
            assert!(ram.write(LOAD_MME_INSTRUCTION_RAM, w));
        }
        assert!(ram.write(LOAD_MME_START_ADDRESS_RAM_POINTER, 6));
        assert!(ram.write(LOAD_MME_START_ADDRESS_RAM, 99));
        assert!(ram.write(LOAD_MME_START_ADDRESS_RAM, 5));
        assert!(!ram.write(0x200, 1));
        assert_eq!(ram.words()[15..18], words[..3]);
        assert_eq!(ram.starts()[6..8], [99, 5]);
        let mut host = Host::default();
        ram.begin(&mut host, 7, 0x55).unwrap();
        assert_eq!(host.emits, [(0x480, 0x55)]);
    }

    #[test]
    fn caller_runs_calls_and_reports_starvation() {
        struct Engine {
            ram: MacroRam,
            host: Host,
            caller: Caller,
        }
        impl Engine {
            fn write(&mut self, method: u32, value: u32) -> bool {
                self.caller
                    .write(&mut self.ram, &mut self.host, method, value)
                    .unwrap()
            }
            fn up(&mut self, slot: u32, start: u32, insts: &[Instruction]) {
                self.write(LOAD_MME_INSTRUCTION_RAM_POINTER, start);
                for w in program(insts, true) {
                    self.write(LOAD_MME_INSTRUCTION_RAM, w);
                }
                self.write(LOAD_MME_START_ADDRESS_RAM_POINTER, slot);
                self.write(LOAD_MME_START_ADDRESS_RAM, start);
            }
        }
        let mut e = Engine {
            ram: MacroRam::new(),
            host: Host::default(),
            caller: Caller::new(true),
        };
        // slot 2 emits two parameters; slot 4 emits one, a call of macro 2 that isn't a new call
        e.up(
            2,
            0,
            &[
                inst(put(emit_method(0x400, 1)), A0, out(OUT_IMM0, OUT_LOAD0), O0),
                inst(A0, A0, out(0, OUT_LOAD0), O0),
            ],
        );
        e.up(4, 10, &[emit_reg(LOAD0, 0x3810)]);
        let (call2, data2) = (CALL_MACRO + 16, CALL_MACRO + 16 + 4);
        assert!(e.write(call2, 1) && e.write(data2, 2));
        assert_eq!(e.host.emits, [(0x400, 1), (0x404, 2)]);
        assert!(e.caller.call().unwrap().done);
        e.write(call2, 5); // one parameter, then another method: starved
        assert!(!e.write(0x1234, 0));
        e.write(call2, 6);
        e.write(call2, 7); // a new call also ends the waiting one
        e.write(call2 + 8 * 3 + 4, 1); // data for macro 5, which isn't running
        e.write(CALL_MACRO + 32, 9); // ends the waiting call of macro 2 too
        e.caller.flush(&mut e.host);
        assert_eq!(
            (e.caller.starved[2], e.caller.stray[5], e.caller.calls[2]),
            (3, 1, 4)
        );
        assert_eq!(
            e.host.notes,
            [
                "macro 2 starved after 1 parameters",
                "data for macro 5 without a call"
            ]
        );
        assert_eq!(e.host.emits.last(), Some(&(0x3810, 9)));
    }

    #[test]
    fn runaway_macro_fails() {
        let mut r = Run::with(
            MacroRam::new(),
            3,
            17,
            &[one(alu(JAL, ZERO, ZERO, ZERO, 0x8000))],
            false,
        );
        let error = r.try_call(&[0]).unwrap_err();
        assert_eq!(error, MacroError { slot: 3 });
        assert_eq!(error.to_string(), "macro 3 ran 1000000 instructions");
    }
}
