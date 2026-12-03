//! A small builder for SPIR-V modules, the binary shader format that Vulkan consumes (`spirv.py`).
//!
//! Only the parts that siicl's translator needs are here: [`crate::translate`] turns a compute
//! program into a SPIR-V 1.5 module for Vulkan 1.2 and builds it with a [`Module`]. The numbers
//! come from the SPIR-V specification; the tests check them against the grammar files of the
//! spirv-headers package when it is installed.
//!
//! # The format
//!
//! A module is a sequence of 32-bit words, which [`Module::binary`] writes little-endian. Five
//! header words come first: the magic number [`MAGIC`], the version [`VERSION_1_5`], the
//! generator [`GENERATOR`], the bound (one more than the highest id) and a reserved 0.
//!
//! Instructions follow. The first word of an instruction holds its length in words, this word
//! included, in the high 16 bits and the opcode in the low 16 bits; the operands follow, one word
//! each. A literal string takes its UTF-8 bytes and a terminating NUL, padded with zeros to whole
//! words and read little-endian ([`string_words`]).
//!
//! SPIR-V fixes the order of a module's sections. A [`Module`] keeps a buffer for each and joins
//! them in [`Module::words`]:
//!
//! 1. capabilities (`OpCapability`)
//! 2. imports of extended instruction sets (`OpExtInstImport`; only GLSL.std.450 here)
//! 3. the memory model: logical addressing and the GLSL450 model
//! 4. entry points (`OpEntryPoint`)
//! 5. execution modes (`OpExecutionMode`)
//! 6. debug names (`OpName`)
//! 7. decorations (`OpDecorate`, `OpMemberDecorate`)
//! 8. types, constants and global variables
//! 9. the code of the functions
//!
//! # Ids, types and constants
//!
//! [`Module::id`] numbers ids from 1 in the order they are asked for. Types and constants are
//! shared: asking again for a type or a constant returns the id it got the first time, and emits
//! nothing. Structs are the exception: each call of [`Module::struct_`] makes a new type unless
//! its key names one built before.
//!
//! # Numbers instead of names
//!
//! The Python module takes the names of opcodes and enumerants as strings and looks them up in its
//! tables. Here they are numbers, spelled as in the specification: [`Op`] for the opcodes
//! (`Op::FAdd` is `OpFAdd`), and a module of `u32` constants for each table
//! (`storage::StorageBuffer`, `decoration::NoContraction`). Every entry of the Python tables is
//! there, and each table's `ALL` lists the entries with their names.
//!
//! # The same output as Python
//!
//! For the same calls a [`Module`] emits the same words as `siicl.spirv`. That includes the
//! order in which a method takes the ids of what it needs itself: [`Module::array`] takes the
//! `uint` type and the length constant before its own id, [`Module::ext`] imports GLSL.std.450
//! before it takes the result's id, and [`Module::boolean`] takes the constant's id before the
//! id of the `bool` type. The one difference: an instruction longer than 65535 words panics when
//! it is emitted, where Python fails later, when it packs the words in `binary()`.
//!
//! The builder appends to its section buffers and takes operands as slices, so emitting an
//! instruction doesn't allocate. Types and constants are found by keys made of numbers.

use std::collections::HashMap;
use std::mem;

/// The first word of every module.
pub const MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.5, the version Vulkan 1.2 consumes.
pub const VERSION_1_5: u32 = 0x0001_0500;
/// The generator's id in the header: none registered.
pub const GENERATOR: u32 = 0;
/// The `Logical` addressing model of `OpMemoryModel`.
pub const ADDRESSING_LOGICAL: u32 = 0;
/// The `GLSL450` memory model of `OpMemoryModel`.
pub const MEMORY_MODEL_GLSL450: u32 = 1;

macro_rules! ops {
    ($($name:ident = $value:literal,)*) => {
        /// The opcodes the translator emits (`spirv.OPS`), named as in SPIR-V without the `Op`
        /// prefix: `Op::FAdd` is `OpFAdd`.
        #[repr(u16)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Op {
            $($name = $value,)*
        }

        impl Op {
            /// Every opcode with its SPIR-V name (`"OpFAdd"`), in the order of `spirv.OPS`.
            pub const ALL: &[(&str, Op)] = &[$((concat!("Op", stringify!($name)), Op::$name),)*];
        }
    };
}

ops! {
    Name = 5,
    Extension = 10,
    ExtInstImport = 11,
    ExtInst = 12,
    MemoryModel = 14,
    EntryPoint = 15,
    ExecutionMode = 16,
    Capability = 17,
    TypeVoid = 19,
    TypeBool = 20,
    TypeInt = 21,
    TypeFloat = 22,
    TypeVector = 23,
    TypeImage = 25,
    TypeSampledImage = 27,
    TypeArray = 28,
    TypeRuntimeArray = 29,
    TypeStruct = 30,
    TypePointer = 32,
    TypeFunction = 33,
    ConstantTrue = 41,
    ConstantFalse = 42,
    Constant = 43,
    ConstantComposite = 44,
    Function = 54,
    FunctionEnd = 56,
    Variable = 59,
    ImageTexelPointer = 60,
    Load = 61,
    Store = 62,
    AccessChain = 65,
    ArrayLength = 68,
    Decorate = 71,
    MemberDecorate = 72,
    CompositeConstruct = 80,
    CompositeExtract = 81,
    ImageSampleImplicitLod = 87,
    ImageSampleExplicitLod = 88,
    ImageSampleDrefImplicitLod = 89,
    ImageSampleDrefExplicitLod = 90,
    ImageFetch = 95,
    ImageRead = 98,
    ImageWrite = 99,
    Image = 100,
    ImageQuerySizeLod = 103,
    ImageQuerySize = 104,
    ImageQueryLevels = 106,
    ConvertFToU = 109,
    ConvertFToS = 110,
    ConvertSToF = 111,
    ConvertUToF = 112,
    UConvert = 113,
    SConvert = 114,
    Bitcast = 124,
    SNegate = 126,
    FNegate = 127,
    IAdd = 128,
    FAdd = 129,
    ISub = 130,
    FSub = 131,
    IMul = 132,
    FMul = 133,
    FDiv = 136,
    UMulExtended = 151,
    SMulExtended = 152,
    IsNan = 156,
    IsInf = 157,
    LogicalEqual = 164,
    LogicalNotEqual = 165,
    LogicalOr = 166,
    LogicalAnd = 167,
    LogicalNot = 168,
    Select = 169,
    IEqual = 170,
    INotEqual = 171,
    UGreaterThan = 172,
    SGreaterThan = 173,
    UGreaterThanEqual = 174,
    SGreaterThanEqual = 175,
    ULessThan = 176,
    SLessThan = 177,
    ULessThanEqual = 178,
    SLessThanEqual = 179,
    FOrdEqual = 180,
    FUnordEqual = 181,
    FOrdNotEqual = 182,
    FUnordNotEqual = 183,
    FOrdLessThan = 184,
    FUnordLessThan = 185,
    FOrdGreaterThan = 186,
    FUnordGreaterThan = 187,
    FOrdLessThanEqual = 188,
    FUnordLessThanEqual = 189,
    FOrdGreaterThanEqual = 190,
    FUnordGreaterThanEqual = 191,
    ShiftRightLogical = 194,
    ShiftRightArithmetic = 195,
    ShiftLeftLogical = 196,
    BitwiseOr = 197,
    BitwiseXor = 198,
    BitwiseAnd = 199,
    Not = 200,
    BitFieldSExtract = 202,
    BitFieldUExtract = 203,
    BitReverse = 204,
    BitCount = 205,
    ControlBarrier = 224,
    AtomicIAdd = 234,
    AtomicSMin = 236,
    AtomicUMin = 237,
    AtomicSMax = 238,
    AtomicUMax = 239,
    AtomicAnd = 240,
    AtomicOr = 241,
    AtomicXor = 242,
    LoopMerge = 246,
    SelectionMerge = 247,
    Label = 248,
    Branch = 249,
    BranchConditional = 250,
    Switch = 251,
    Kill = 252,
    Return = 253,
    Unreachable = 255,
    GroupNonUniformAll = 334,
    GroupNonUniformAny = 335,
    GroupNonUniformAllEqual = 336,
    GroupNonUniformQuadSwap = 366,
}

impl Op {
    /// The SPIR-V name, such as `"OpFAdd"`.
    pub fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, op)| *op == self)
            .map(|(name, _)| *name)
            .unwrap_or_default()
    }

    /// The opcode named `name` (`"OpFAdd"`), as `spirv.OPS[name]` finds it.
    pub fn from_name(name: &str) -> Option<Op> {
        Self::ALL
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, op)| *op)
    }
}

macro_rules! enumerant_name {
    ($name:ident) => {
        stringify!($name)
    };
    ($name:ident, $text:literal) => {
        $text
    };
}

macro_rules! enumerants {
    ($(#[$meta:meta])* $module:ident ($table:ident) {
        $($name:ident $(as $text:literal)? = $value:literal,)*
    }) => {
        $(#[$meta])*
        #[allow(non_upper_case_globals)]
        pub mod $module {
            $(pub const $name: u32 = $value;)*

            #[doc = concat!("Every entry with its SPIR-V name, in the order of `spirv.", stringify!($table), "`.")]
            pub const ALL: &[(&str, u32)] = &[$((enumerant_name!($name $(, $text)?), $name),)*];
        }
    };
}

enumerants! {
    /// The capabilities a module declares with [`Module::capability`] (`Capability`).
    capability (CAPABILITY) {
        Shader = 1,
        Int64 = 11,
        ImageQuery = 50,
        Image1D = 44,
        ImageBuffer = 47,
        Sampled1D = 43,
        GroupNonUniform = 61,
        GroupNonUniformBallot = 64,
        SignedZeroInfNanPreserve = 4466,
        ClipDistance = 32,
        GroupNonUniformQuad = 68,
        GroupNonUniformVote = 62,
    }
}

enumerants! {
    /// Storage classes, for [`Module::pointer`] and [`Module::variable`] (`StorageClass`).
    storage (STORAGE) {
        UniformConstant = 0,
        Input = 1,
        Output = 3,
        Workgroup = 4,
        Function = 7,
        Private = 6,
        Image = 11,
        StorageBuffer = 12,
    }
}

enumerants! {
    /// Decorations, for [`Module::decorate`] and [`Module::member_decorate`] (`Decoration`).
    decoration (DECORATION) {
        Block = 2,
        ArrayStride = 6,
        BuiltIn = 11,
        NonWritable = 24,
        Binding = 33,
        DescriptorSet = 34,
        Offset = 35,
        NoContraction = 42,
        Location = 30,
        Flat = 14,
        NoPerspective = 13,
    }
}

enumerants! {
    /// Built-in variables, the literal of the `BuiltIn` decoration (`BuiltIn`).
    builtin (BUILTIN) {
        NumWorkgroups = 24,
        WorkgroupId = 26,
        LocalInvocationId = 27,
        SubgroupLocalInvocationId = 41,
        Position = 0,
        PointSize = 1,
        FragCoord = 15,
        FragDepth = 22,
        VertexIndex = 42,
        InstanceIndex = 43,
        ClipDistance = 3,
        FrontFacing = 17,
    }
}

enumerants! {
    /// Execution modes, for [`Module::execution_mode`] (`ExecutionMode`).
    execution_mode (EXECUTION_MODE) {
        LocalSize = 17,
        SignedZeroInfNanPreserve = 4461,
        OriginUpperLeft = 7,
        DepthReplacing = 12,
    }
}

enumerants! {
    /// Execution models, for [`Module::entry_point`] (`ExecutionModel`).
    execution_model (EXECUTION_MODEL) {
        Vertex = 0,
        Fragment = 4,
        GLCompute = 5,
    }
}

enumerants! {
    /// Image dimensions, for [`Module::image`] (`Dim`). The names start with a digit, so the constants are `Dim1D`, `Dim2D` and `Dim3D`; `ALL` has the names of the specification.
    dim (DIM) {
        Dim1D as "1D" = 0,
        Dim2D as "2D" = 1,
        Dim3D as "3D" = 2,
        Cube = 3,
        Buffer = 5,
    }
}

enumerants! {
    /// Image operand bits, the mask of the image sampling and fetch instructions (`ImageOperands`).
    image_operands (IMAGE_OPERANDS) {
        Bias = 0x1,
        Lod = 0x2,
        Grad = 0x4,
        ConstOffset = 0x8,
    }
}

enumerants! {
    /// Image formats, for [`Module::image`] (`ImageFormat`).
    image_format (IMAGE_FORMAT) {
        Unknown = 0,
        Rgba32ui = 30,
        R32ui = 33,
    }
}

enumerants! {
    /// Execution and memory scopes (`Scope`).
    scope (SCOPE) {
        Device = 1,
        Workgroup = 2,
        Subgroup = 3,
    }
}

enumerants! {
    /// Memory semantics bits (`MemorySemantics`).
    semantics (SEMANTICS) {
        Relaxed = 0x0,
        AcquireRelease = 0x8,
        WorkgroupMemory = 0x100,
        ImageMemory = 0x800,
    }
}

enumerants! {
    /// The instructions of the GLSL.std.450 set, for [`Module::ext`].
    glsl (GLSL) {
        RoundEven = 2,
        Trunc = 3,
        Floor = 8,
        Ceil = 9,
        Sin = 13,
        Cos = 14,
        Exp2 = 29,
        Log2 = 30,
        Sqrt = 31,
        InverseSqrt = 32,
        UMin = 38,
        SMin = 39,
        UMax = 41,
        SMax = 42,
        SAbs = 5,
        Fma = 50,
        FindSMsb = 74,
        FindUMsb = 75,
    }
}

/// The first word of an instruction with `operands` operand words.
#[inline]
fn head(op: Op, operands: usize) -> u32 {
    let words = operands + 1;
    assert!(
        words <= 0xFFFF,
        "a SPIR-V instruction has at most 65535 words, not {words}"
    );
    ((words as u32) << 16) | op as u32
}

/// Appends the instruction `op` with its operands to `out` (`spirv._encode`).
#[inline]
pub fn encode(out: &mut Vec<u32>, op: Op, operands: &[u32]) {
    out.push(head(op, operands.len()));
    out.extend_from_slice(operands);
}

/// The number of words [`string_words`] gives for `s`.
#[inline]
fn string_len(s: &str) -> usize {
    s.len() / 4 + 1
}

/// Appends the words of a literal string to `out`, as [`string_words`] gives them.
fn push_string(out: &mut Vec<u32>, s: &str) {
    let (words, rest) = s.as_bytes().as_chunks::<4>();
    out.extend(words.iter().map(|&w| u32::from_le_bytes(w)));
    // The rest is shorter than a word, so the last word always holds the terminating NUL.
    let mut last = [0; 4];
    last[..rest.len()].copy_from_slice(rest);
    out.push(u32::from_le_bytes(last));
}

/// A literal string as words: its UTF-8 bytes and a NUL, padded with zeros to whole words and read
/// little-endian.
pub fn string_words(s: &str) -> Vec<u32> {
    let mut out = Vec::with_capacity(string_len(s));
    push_string(&mut out, s);
    out
}

// The first word of a type's key, which tells the kinds of type apart. The rest of the key holds
// what Python's key tuple holds, with names replaced by their numbers.
const VOID: u32 = 0;
const BOOL: u32 = 1;
const INT: u32 = 2;
const FLOAT: u32 = 3;
const VEC: u32 = 4;
const ARRAY: u32 = 5;
const RTARRAY: u32 = 6;
const STRUCT: u32 = 7;
const PTR: u32 = 8;
const FN: u32 = 9;
const IMAGE: u32 = 10;
const SAMPLED_IMAGE: u32 = 11;

/// A SPIR-V module being built (`spirv.Module`): it collects the sections and numbers the ids.
/// Types and constants are shared.
///
/// The section buffers are public, as in Python, so a caller can emit an instruction the builder
/// has no method for with [`encode`], or put a function's code together from parts.
#[derive(Clone, Debug)]
pub struct Module {
    /// One more than the highest id taken.
    pub bound: u32,
    pub capabilities: Vec<u32>,
    pub imports: Vec<u32>,
    pub entry: Vec<u32>,
    pub modes: Vec<u32>,
    pub names: Vec<u32>,
    pub annotations: Vec<u32>,
    /// Types, constants and global variables.
    pub globals: Vec<u32>,
    /// The code of the functions.
    pub code: Vec<u32>,
    /// The id of the GLSL.std.450 import, or 0 before [`Module::import_glsl`].
    pub glsl: u32,
    /// Types by key: a kind from the list above, then its fields.
    types: HashMap<Box<[u32]>, u32>,
    /// Scalar constants by type and value.
    consts: HashMap<(u32, u64), u32>,
    /// Composite constants by type and parts.
    composites: HashMap<Box<[u32]>, u32>,
    true_const: Option<u32>,
    false_const: Option<u32>,
    /// The capabilities declared.
    caps: Vec<u32>,
    /// The 64-bit scalar types, whose constants take two words.
    wide: Vec<u32>,
    /// A buffer for keys of variable length, kept to avoid allocating one for each lookup.
    scratch: Vec<u32>,
}

impl Default for Module {
    fn default() -> Self {
        Self::new()
    }
}

impl Module {
    /// An empty module.
    pub fn new() -> Self {
        Self {
            bound: 1,
            capabilities: Vec::new(),
            imports: Vec::new(),
            entry: Vec::new(),
            modes: Vec::new(),
            names: Vec::new(),
            annotations: Vec::new(),
            globals: Vec::new(),
            code: Vec::new(),
            glsl: 0,
            types: HashMap::new(),
            consts: HashMap::new(),
            composites: HashMap::new(),
            true_const: None,
            false_const: None,
            caps: Vec::new(),
            wide: Vec::new(),
            scratch: Vec::new(),
        }
    }

    /// A new id.
    #[inline]
    pub fn id(&mut self) -> u32 {
        self.bound += 1;
        self.bound - 1
    }

    // -- sections

    /// Declares a capability ([`capability`]), once.
    pub fn capability(&mut self, capability: u32) {
        if !self.caps.contains(&capability) {
            self.caps.push(capability);
            encode(&mut self.capabilities, Op::Capability, &[capability]);
        }
    }

    /// The id of the GLSL.std.450 instruction set, imported on the first call.
    pub fn import_glsl(&mut self) -> u32 {
        if self.glsl == 0 {
            self.glsl = self.id();
            let name = "GLSL.std.450";
            self.imports
                .push(head(Op::ExtInstImport, 1 + string_len(name)));
            self.imports.push(self.glsl);
            push_string(&mut self.imports, name);
        }
        self.glsl
    }

    /// Names an id for debugging (`OpName`).
    pub fn name(&mut self, target: u32, name: &str) {
        self.names.push(head(Op::Name, 1 + string_len(name)));
        self.names.push(target);
        push_string(&mut self.names, name);
    }

    /// Decorates an id ([`decoration`]) with the decoration's literals.
    pub fn decorate(&mut self, target: u32, decoration: u32, literals: &[u32]) {
        self.annotations
            .push(head(Op::Decorate, 2 + literals.len()));
        self.annotations.extend_from_slice(&[target, decoration]);
        self.annotations.extend_from_slice(literals);
    }

    /// Decorates a member of a struct type ([`decoration`]) with the decoration's literals.
    pub fn member_decorate(
        &mut self,
        struct_id: u32,
        member: u32,
        decoration: u32,
        literals: &[u32],
    ) {
        self.annotations
            .push(head(Op::MemberDecorate, 3 + literals.len()));
        self.annotations
            .extend_from_slice(&[struct_id, member, decoration]);
        self.annotations.extend_from_slice(literals);
    }

    // -- types and constants

    /// The type with this key, emitted as `op` with `operands` after its id when it is new.
    fn ty(&mut self, key: &[u32], op: Op, operands: &[u32]) -> u32 {
        if let Some(&tid) = self.types.get(key) {
            return tid;
        }
        let tid = self.id();
        self.globals.push(head(op, 1 + operands.len()));
        self.globals.push(tid);
        self.globals.extend_from_slice(operands);
        self.types.insert(key.into(), tid);
        tid
    }

    /// The void type.
    pub fn void(&mut self) -> u32 {
        self.ty(&[VOID], Op::TypeVoid, &[])
    }

    /// The boolean type.
    pub fn bool(&mut self) -> u32 {
        self.ty(&[BOOL], Op::TypeBool, &[])
    }

    /// An integer type. Python's defaults are `int(32, false)`.
    pub fn int(&mut self, width: u32, signed: bool) -> u32 {
        let signed = u32::from(signed);
        let tid = self.ty(&[INT, width, signed], Op::TypeInt, &[width, signed]);
        if width == 64 && !self.wide.contains(&tid) {
            self.wide.push(tid);
        }
        tid
    }

    /// The unsigned 32-bit integer type.
    pub fn uint(&mut self) -> u32 {
        self.int(32, false)
    }

    /// A floating-point type. Python's default is `float(32)`.
    pub fn float(&mut self, width: u32) -> u32 {
        let tid = self.ty(&[FLOAT, width], Op::TypeFloat, &[width]);
        if width == 64 && !self.wide.contains(&tid) {
            self.wide.push(tid);
        }
        tid
    }

    /// A vector of `count` components.
    pub fn vector(&mut self, component: u32, count: u32) -> u32 {
        self.ty(
            &[VEC, component, count],
            Op::TypeVector,
            &[component, count],
        )
    }

    /// An array of `length` elements. It takes the `uint` type and the length constant first.
    pub fn array(&mut self, element: u32, length: u32) -> u32 {
        let uint = self.uint();
        let length_id = self.const_(uint, u64::from(length));
        self.ty(
            &[ARRAY, element, length],
            Op::TypeArray,
            &[element, length_id],
        )
    }

    /// An array whose length the buffer decides, decorated with its stride in bytes when it is new.
    pub fn runtime_array(&mut self, element: u32, stride: u32) -> u32 {
        let key = [RTARRAY, element, stride];
        let new = !self.types.contains_key(&key[..]);
        let tid = self.ty(&key, Op::TypeRuntimeArray, &[element]);
        if new {
            self.decorate(tid, decoration::ArrayStride, &[stride]);
        }
        tid
    }

    /// A struct type: a new one on each call, unless `key` is not empty and names one built before
    /// with the same members (`struct(*members, key=key)`).
    pub fn struct_(&mut self, members: &[u32], key: &str) -> u32 {
        if key.is_empty() {
            // Python keys it by the bound, which no other struct has.
            let tid = self.id();
            self.globals.push(head(Op::TypeStruct, 1 + members.len()));
            self.globals.push(tid);
            self.globals.extend_from_slice(members);
            return tid;
        }
        let mut k = mem::take(&mut self.scratch);
        k.clear();
        k.extend_from_slice(&[STRUCT, members.len() as u32]);
        k.extend_from_slice(members);
        k.push(key.len() as u32);
        push_string(&mut k, key);
        let tid = self.ty(&k, Op::TypeStruct, &k[2..2 + members.len()]);
        self.scratch = k;
        tid
    }

    /// A pointer type to `pointee` in a storage class ([`storage`]).
    pub fn pointer(&mut self, storage: u32, pointee: u32) -> u32 {
        self.ty(
            &[PTR, storage, pointee],
            Op::TypePointer,
            &[storage, pointee],
        )
    }

    /// A function type.
    pub fn function_type(&mut self, ret: u32, params: &[u32]) -> u32 {
        let mut k = mem::take(&mut self.scratch);
        k.clear();
        k.extend_from_slice(&[FN, ret]);
        k.extend_from_slice(params);
        let tid = self.ty(&k, Op::TypeFunction, &k[1..]);
        self.scratch = k;
        tid
    }

    /// An image type ([`dim`], [`image_format`]): a storage image, or with `with_sampler` an
    /// image to sample (`depth`: compared to a reference). Python's defaults are `depth=False`
    /// and `with_sampler=False`.
    pub fn image(
        &mut self,
        sampled: u32,
        dim: u32,
        arrayed: bool,
        fmt: u32,
        depth: bool,
        with_sampler: bool,
    ) -> u32 {
        let (arrayed, depth, with_sampler) = (
            u32::from(arrayed),
            u32::from(depth),
            u32::from(with_sampler),
        );
        let usage = if with_sampler != 0 { 1 } else { 2 };
        self.ty(
            &[IMAGE, sampled, dim, arrayed, fmt, depth, with_sampler],
            Op::TypeImage,
            &[sampled, dim, depth, arrayed, 0, usage, fmt],
        )
    }

    /// The type of an image joined with a sampler.
    pub fn sampled_image(&mut self, image: u32) -> u32 {
        self.ty(&[SAMPLED_IMAGE, image], Op::TypeSampledImage, &[image])
    }

    /// A scalar constant (`const`); `value` is the bit pattern. A constant of a 64-bit type takes
    /// two words, the low one first.
    pub fn const_(&mut self, type_id: u32, value: u64) -> u32 {
        if let Some(&cid) = self.consts.get(&(type_id, value)) {
            return cid;
        }
        let cid = self.id();
        let low = value as u32;
        if self.wide.contains(&type_id) {
            encode(
                &mut self.globals,
                Op::Constant,
                &[type_id, cid, low, (value >> 32) as u32],
            );
        } else {
            encode(&mut self.globals, Op::Constant, &[type_id, cid, low]);
        }
        self.consts.insert((type_id, value), cid);
        cid
    }

    /// An unsigned 32-bit constant.
    pub fn u32(&mut self, value: u32) -> u32 {
        let uint = self.uint();
        self.const_(uint, u64::from(value))
    }

    /// A 64-bit constant of the unsigned 64-bit integer type.
    pub fn u64(&mut self, value: u64) -> u32 {
        let ty = self.int(64, false);
        self.const_(ty, value)
    }

    /// A 32-bit float constant from its bits.
    pub fn f32(&mut self, bits: u32) -> u32 {
        let ty = self.float(32);
        self.const_(ty, u64::from(bits))
    }

    /// The constant `true` or `false`. It takes the constant's id before the `bool` type.
    pub fn boolean(&mut self, value: bool) -> u32 {
        let cached = if value {
            self.true_const
        } else {
            self.false_const
        };
        if let Some(cid) = cached {
            return cid;
        }
        let cid = self.id();
        let ty = self.bool();
        let op = if value {
            Op::ConstantTrue
        } else {
            Op::ConstantFalse
        };
        encode(&mut self.globals, op, &[ty, cid]);
        if value {
            self.true_const = Some(cid);
        } else {
            self.false_const = Some(cid);
        }
        cid
    }

    /// A composite constant made of the constants `parts`.
    pub fn composite(&mut self, type_id: u32, parts: &[u32]) -> u32 {
        let mut k = mem::take(&mut self.scratch);
        k.clear();
        k.push(type_id);
        k.extend_from_slice(parts);
        let cid = match self.composites.get(&k[..]) {
            Some(&cid) => cid,
            None => {
                let cid = self.id();
                self.globals
                    .push(head(Op::ConstantComposite, 2 + parts.len()));
                self.globals.extend_from_slice(&[type_id, cid]);
                self.globals.extend_from_slice(parts);
                self.composites.insert(k.as_slice().into(), cid);
                cid
            }
        };
        self.scratch = k;
        cid
    }

    /// A variable of the pointer type `ptr_type` in a storage class ([`storage`]), with an
    /// optional initializer. It goes to the code with `function` (the code must then be at the
    /// start of a function's first block), and to the globals without.
    pub fn variable(
        &mut self,
        ptr_type: u32,
        storage: u32,
        init: Option<u32>,
        function: bool,
    ) -> u32 {
        let vid = self.id();
        let out = if function {
            &mut self.code
        } else {
            &mut self.globals
        };
        match init {
            Some(init) => encode(out, Op::Variable, &[ptr_type, vid, storage, init]),
            None => encode(out, Op::Variable, &[ptr_type, vid, storage]),
        }
        vid
    }

    // -- function code

    /// An instruction without a result.
    #[inline]
    pub fn op(&mut self, op: Op, operands: &[u32]) {
        encode(&mut self.code, op, operands);
    }

    /// An instruction with a result type; returns the result id.
    #[inline]
    pub fn val(&mut self, op: Op, type_id: u32, operands: &[u32]) -> u32 {
        let rid = self.id();
        self.code.push(head(op, 2 + operands.len()));
        self.code.extend_from_slice(&[type_id, rid]);
        self.code.extend_from_slice(operands);
        rid
    }

    /// A GLSL.std.450 instruction ([`glsl`]); returns the result id. It imports the set before it
    /// takes the result's id.
    pub fn ext(&mut self, type_id: u32, instruction: u32, operands: &[u32]) -> u32 {
        let set = self.import_glsl();
        let rid = self.id();
        self.code.push(head(Op::ExtInst, 4 + operands.len()));
        self.code
            .extend_from_slice(&[type_id, rid, set, instruction]);
        self.code.extend_from_slice(operands);
        rid
    }

    /// Starts a block with the label `lid`, or with a new id when `lid` is 0 (Python's
    /// `label()`); returns the label's id.
    pub fn label(&mut self, lid: u32) -> u32 {
        let lid = if lid == 0 { self.id() } else { lid };
        encode(&mut self.code, Op::Label, &[lid]);
        lid
    }

    // -- output

    /// The module's words: the header and the sections in the order SPIR-V requires.
    pub fn words(&self) -> Vec<u32> {
        let header = [MAGIC, VERSION_1_5, GENERATOR, self.bound, 0];
        let mut memory_model = Vec::with_capacity(3);
        encode(
            &mut memory_model,
            Op::MemoryModel,
            &[ADDRESSING_LOGICAL, MEMORY_MODEL_GLSL450],
        );
        let sections: [&[u32]; 10] = [
            &header,
            &self.capabilities,
            &self.imports,
            &memory_model,
            &self.entry,
            &self.modes,
            &self.names,
            &self.annotations,
            &self.globals,
            &self.code,
        ];
        let mut out = Vec::with_capacity(sections.iter().map(|s| s.len()).sum());
        for section in sections {
            out.extend_from_slice(section);
        }
        out
    }

    /// The module as bytes, each word little-endian: the contents of a `.spv` file.
    pub fn binary(&self) -> Vec<u8> {
        self.words().iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// Declares `function` as the entry point `name` of an execution model
    /// ([`execution_model`]), with the global variables it uses. Python's default model is
    /// `GLCompute`.
    pub fn entry_point(&mut self, function: u32, name: &str, interface: &[u32], model: u32) {
        self.entry
            .push(head(Op::EntryPoint, 2 + string_len(name) + interface.len()));
        self.entry.extend_from_slice(&[model, function]);
        push_string(&mut self.entry, name);
        self.entry.extend_from_slice(interface);
    }

    /// Sets an execution mode ([`execution_mode`]) of `function`, with the mode's literals.
    pub fn execution_mode(&mut self, function: u32, mode: u32, literals: &[u32]) {
        self.modes.push(head(Op::ExecutionMode, 2 + literals.len()));
        self.modes.extend_from_slice(&[function, mode]);
        self.modes.extend_from_slice(literals);
    }
}
