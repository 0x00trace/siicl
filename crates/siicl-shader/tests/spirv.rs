//! Tests for the SPIR-V module builder (`tests/test_spirv.py`), and a check that it emits the
//! same words as the Python module for the same calls.

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;

use siicl_shader::spirv::{
    self, Module, Op, builtin, capability, decoration, dim, execution_mode, execution_model, glsl,
    image_format, image_operands, scope, semantics, storage,
};

const GRAMMAR: &str = "/usr/include/spirv/unified1";

#[test]
fn numbers_match_the_grammar() {
    let Ok(text) = std::fs::read_to_string(Path::new(GRAMMAR).join("spirv.core.grammar.json"))
    else {
        eprintln!("skipped: spirv-headers is not installed");
        return;
    };
    let core = json::parse(&text);
    let ops: HashMap<&str, u32> = core["instructions"]
        .items()
        .iter()
        .map(|i| (i["opname"].str(), i["opcode"].int()))
        .collect();
    for &(name, op) in Op::ALL {
        assert_eq!(ops.get(name), Some(&(op as u32)), "{name}");
    }
    let kinds: HashMap<&str, HashMap<&str, u32>> = core["operand_kinds"]
        .items()
        .iter()
        .map(|k| {
            let enumerants = k
                .get("enumerants")
                .map(json::Json::items)
                .unwrap_or_default();
            let table = enumerants
                .iter()
                .map(|e| (e["enumerant"].str(), e["value"].int()));
            (k["kind"].str(), table.collect())
        })
        .collect();
    for (kind, table) in [
        ("Capability", capability::ALL),
        ("StorageClass", storage::ALL),
        ("Decoration", decoration::ALL),
        ("BuiltIn", builtin::ALL),
        ("ExecutionMode", execution_mode::ALL),
        ("ExecutionModel", execution_model::ALL),
        ("Dim", dim::ALL),
        ("ImageOperands", image_operands::ALL),
        ("ImageFormat", image_format::ALL),
        ("Scope", scope::ALL),
        ("MemorySemantics", semantics::ALL),
    ] {
        for &(name, value) in table {
            assert_eq!(kinds[kind].get(name), Some(&value), "{kind} {name}");
        }
    }
    let text =
        std::fs::read_to_string(Path::new(GRAMMAR).join("extinst.glsl.std.450.grammar.json"))
            .unwrap();
    let ext = json::parse(&text);
    let gops: HashMap<&str, u32> = ext["instructions"]
        .items()
        .iter()
        .map(|i| (i["opname"].str(), i["opcode"].int()))
        .collect();
    for &(name, value) in glsl::ALL {
        assert_eq!(gops.get(name), Some(&value), "{name}");
    }
}

#[test]
fn ops_have_their_names() {
    for &(name, op) in Op::ALL {
        assert_eq!(op.name(), name);
        assert_eq!(Op::from_name(name), Some(op));
    }
    assert_eq!(Op::FAdd.name(), "OpFAdd");
    assert_eq!(Op::from_name("FAdd"), None);
    assert_eq!(dim::Dim2D, 1);
    assert!(dim::ALL.contains(&("2D", dim::Dim2D)));
}

#[test]
fn shares_types_and_constants() {
    let mut m = Module::new();
    let u = m.uint();
    assert_eq!(u, m.int(32, false));
    let five = m.u32(5);
    assert_eq!(five, m.u32(5));
    assert_ne!(five, m.u32(6));
    let v = m.vector(u, 3);
    assert_eq!(v, m.vector(u, 3));
    let s = m.struct_(&[u], "");
    assert_ne!(s, m.struct_(&[u], ""));
    let a = m.struct_(&[u], "a");
    assert_eq!(a, m.struct_(&[u], "a"));
}

#[test]
fn strings_are_padded() {
    assert_eq!(spirv::string_words("main"), [0x6E69_616D, 0]);
    assert_eq!(spirv::string_words("abc"), [0x0063_6261]);
    assert_eq!(spirv::string_words(""), [0]);
}

#[test]
#[should_panic(expected = "a SPIR-V instruction has at most 65535 words, not 65536")]
fn refuses_an_instruction_too_long_to_encode() {
    spirv::encode(&mut Vec::new(), Op::ConstantComposite, &[0; 65535]);
}

#[test]
fn builds_a_valid_compute_shader() {
    if Command::new("spirv-val").arg("--version").output().is_err() {
        eprintln!("skipped: spirv-val (spirv-tools) is not installed");
        return;
    }
    let mut m = Module::new();
    m.capability(capability::Shader);
    let u = m.uint();
    let rt = m.runtime_array(u, 4);
    let block = m.struct_(&[rt], "");
    m.decorate(block, decoration::Block, &[]);
    m.member_decorate(block, 0, decoration::Offset, &[0]);
    let ptr = m.pointer(storage::StorageBuffer, block);
    let buf = m.variable(ptr, storage::StorageBuffer, None, false);
    m.decorate(buf, decoration::DescriptorSet, &[0]);
    m.decorate(buf, decoration::Binding, &[0]);
    let uvec3 = m.vector(u, 3);
    let ptr = m.pointer(storage::Input, uvec3);
    let lid = m.variable(ptr, storage::Input, None, false);
    m.decorate(lid, decoration::BuiltIn, &[builtin::LocalInvocationId]);
    let function = m.id();
    let void = m.void();
    let function_type = m.function_type(void, &[]);
    m.code.extend([
        (5 << 16) | Op::Function as u32,
        void,
        function,
        0,
        function_type,
    ]);
    m.label(0);
    let uvec3 = m.vector(u, 3);
    let ids = m.val(Op::Load, uvec3, &[lid]);
    let x = m.val(Op::CompositeExtract, u, &[ids, 0]);
    let ptr = m.pointer(storage::StorageBuffer, u);
    let zero = m.u32(0);
    let element = m.val(Op::AccessChain, ptr, &[buf, zero, x]);
    let three = m.u32(3);
    let product = m.val(Op::IMul, u, &[x, three]);
    m.op(Op::Store, &[element, product]);
    m.op(Op::Return, &[]);
    m.op(Op::FunctionEnd, &[]);
    m.entry_point(function, "main", &[buf, lid], execution_model::GLCompute);
    m.execution_mode(function, execution_mode::LocalSize, &[64, 1, 1]);

    let dir = std::env::temp_dir().join(format!("siicl-spirv-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("module.spv");
    std::fs::write(&path, m.binary()).unwrap();
    let result = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.2"])
        .arg(&path)
        .output()
        .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(
        result.status.success(),
        "{}{}",
        String::from_utf8_lossy(&result.stderr),
        String::from_utf8_lossy(&result.stdout)
    );
}

/// The ids that the calls in `emits_what_python_emits` return, in order, from `siicl.spirv`.
const PYTHON_IDS: [u32; 59] = [
    1, 3, 4, 5, 3, 6, 7, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 18, 19, 20, 21, 22, 23, 22, 24,
    25, 25, 26, 28, 26, 29, 29, 30, 31, 32, 32, 33, 34, 35, 35, 36, 37, 38, 39, 40, 43, 44, 45, 46,
    47, 48, 49, 50, 52, 53, 51, 54, 54,
];

/// The words of the module those calls build, from `siicl.spirv`.
#[rustfmt::skip]
const PYTHON_WORDS: [u32; 304] = [
    0x0723_0203, 0x0001_0500, 0x0000_0000, 0x0000_0037, 0x0000_0000, 0x0002_0011,
    0x0000_0001, 0x0002_0011, 0x0000_000B, 0x0006_000B, 0x0000_0033, 0x4C53_4C47,
    0x6474_732E, 0x3035_342E, 0x0000_0000, 0x0003_000E, 0x0000_0000, 0x0000_0001,
    0x0007_000F, 0x0000_0005, 0x0000_002C, 0x6E69_616D, 0x0000_0000, 0x0000_0028,
    0x0000_002B, 0x0005_000F, 0x0000_0004, 0x0000_002C, 0x6761_7266, 0x0000_0000,
    0x0006_0010, 0x0000_002C, 0x0000_0011, 0x0000_0008, 0x0000_0004, 0x0000_0001,
    0x0004_0010, 0x0000_002C, 0x0000_116D, 0x0000_0020, 0x0004_0005, 0x0000_002C,
    0x6E69_616D, 0x0000_0000, 0x0005_0005, 0x0000_0028, 0x6463_6261, 0x3433_3231,
    0x0000_0078, 0x0003_0005, 0x0000_002B, 0x0000_0000, 0x0004_0047, 0x0000_0006,
    0x0000_0006, 0x0000_0004, 0x0004_0047, 0x0000_0007, 0x0000_0006, 0x0000_0008,
    0x0003_0047, 0x0000_0028, 0x0000_002A, 0x0004_0047, 0x0000_002B, 0x0000_000B,
    0x0000_001B, 0x0005_0048, 0x0000_0012, 0x0000_0001, 0x0000_0023, 0x0000_0004,
    0x0004_0015, 0x0000_0001, 0x0000_0020, 0x0000_0000, 0x0004_002B, 0x0000_0001,
    0x0000_0002, 0x0000_0010, 0x0004_001C, 0x0000_0003, 0x0000_0001, 0x0000_0002,
    0x0003_0016, 0x0000_0004, 0x0000_0020, 0x0004_001C, 0x0000_0005, 0x0000_0004,
    0x0000_0002, 0x0003_001D, 0x0000_0006, 0x0000_0001, 0x0003_001D, 0x0000_0007,
    0x0000_0001, 0x0004_0015, 0x0000_0008, 0x0000_0040, 0x0000_0000, 0x0005_002B,
    0x0000_0008, 0x0000_0009, 0x2345_6789, 0x0000_0001, 0x0003_0016, 0x0000_000A,
    0x0000_0040, 0x0005_002B, 0x0000_000A, 0x0000_000B, 0x0000_0000, 0x3FF0_0000,
    0x0004_0015, 0x0000_000C, 0x0000_0040, 0x0000_0001, 0x0005_002B, 0x0000_000C,
    0x0000_000D, 0xFFFF_FFFF, 0xFFFF_FFFF, 0x0004_002B, 0x0000_0001, 0x0000_000E,
    0x0000_0005, 0x0004_002B, 0x0000_0001, 0x0000_000F, 0x0000_0005, 0x0004_001E,
    0x0000_0010, 0x0000_0001, 0x0000_0006, 0x0004_001E, 0x0000_0011, 0x0000_0001,
    0x0000_0006, 0x0004_001E, 0x0000_0012, 0x0000_0001, 0x0000_0006, 0x0003_001E,
    0x0000_0013, 0x0000_0001, 0x0002_001E, 0x0000_0014, 0x0004_001E, 0x0000_0015,
    0x0000_0001, 0x0000_0006, 0x0009_0019, 0x0000_0016, 0x0000_0001, 0x0000_0001,
    0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0002, 0x0000_0021, 0x0009_0019,
    0x0000_0017, 0x0000_0004, 0x0000_0003, 0x0000_0001, 0x0000_0001, 0x0000_0000,
    0x0000_0001, 0x0000_0000, 0x0009_0019, 0x0000_0018, 0x0000_0001, 0x0000_0005,
    0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0002, 0x0000_001E, 0x0003_001B,
    0x0000_0019, 0x0000_0017, 0x0002_0014, 0x0000_001B, 0x0003_0029, 0x0000_001B,
    0x0000_001A, 0x0003_002A, 0x0000_001B, 0x0000_001C, 0x0004_0017, 0x0000_001D,
    0x0000_0004, 0x0000_0004, 0x0004_002B, 0x0000_0004, 0x0000_001E, 0x3F80_0000,
    0x0004_002B, 0x0000_0004, 0x0000_001F, 0x0000_0000, 0x0007_002C, 0x0000_001D,
    0x0000_0020, 0x0000_001E, 0x0000_001F, 0x0000_001F, 0x0000_001E, 0x0007_002C,
    0x0000_001D, 0x0000_0021, 0x0000_001F, 0x0000_001F, 0x0000_001F, 0x0000_001E,
    0x0002_0013, 0x0000_0022, 0x0005_0021, 0x0000_0023, 0x0000_0022, 0x0000_0001,
    0x0000_0001, 0x0003_0021, 0x0000_0024, 0x0000_0022, 0x0004_0020, 0x0000_0025,
    0x0000_0007, 0x0000_0001, 0x0004_0020, 0x0000_0026, 0x0000_0006, 0x0000_0001,
    0x0004_002B, 0x0000_0001, 0x0000_0027, 0x0000_0007, 0x0005_003B, 0x0000_0026,
    0x0000_0028, 0x0000_0006, 0x0000_0027, 0x0004_0017, 0x0000_0029, 0x0000_0001,
    0x0000_0003, 0x0004_0020, 0x0000_002A, 0x0000_0001, 0x0000_0029, 0x0004_003B,
    0x0000_002A, 0x0000_002B, 0x0000_0001, 0x0004_002B, 0x0000_0001, 0x0000_002F,
    0x0000_0000, 0x0004_002B, 0x0000_0004, 0x0000_0032, 0x4080_0000, 0x0005_0036,
    0x0000_0022, 0x0000_002C, 0x0000_0000, 0x0000_0024, 0x0002_00F8, 0x0000_002D,
    0x0004_003B, 0x0000_0025, 0x0000_002E, 0x0000_0007, 0x0005_003B, 0x0000_0025,
    0x0000_0030, 0x0000_0007, 0x0000_002F, 0x0004_003D, 0x0000_0001, 0x0000_0031,
    0x0000_002E, 0x0006_000C, 0x0000_0004, 0x0000_0034, 0x0000_0033, 0x0000_001F,
    0x0000_0032, 0x0006_000C, 0x0000_0004, 0x0000_0035, 0x0000_0033, 0x0000_0008,
    0x0000_0034, 0x0003_003E, 0x0000_002E, 0x0000_0031, 0x0002_00F9, 0x0000_0036,
    0x0002_00F8, 0x0000_0036, 0x0001_00FD, 0x0001_0038,
];

/// Makes the calls of each kind that change which ids are allocated, and in what order, or what
/// goes into a section: new and shared types and constants, keyed and unkeyed structs, the
/// GLSL import, labels, names, decorations, entry points and execution modes. The same calls on
/// the Python module return `PYTHON_IDS` and build `PYTHON_WORDS`.
#[test]
fn emits_what_python_emits() {
    let mut m = Module::new();
    let mut ids = Vec::new();
    macro_rules! k {
        ($e:expr) => {{
            let id = $e;
            ids.push(id);
            id
        }};
    }
    m.capability(capability::Shader);
    m.capability(capability::Int64);
    m.capability(capability::Shader);
    let u = k!(m.uint());
    k!(m.array(u, 16));
    let fl = k!(m.float(32));
    k!(m.array(fl, 16));
    k!(m.array(u, 16));
    let rt = k!(m.runtime_array(u, 4));
    k!(m.runtime_array(u, 8));
    k!(m.runtime_array(u, 4));
    k!(m.u64(0x1_2345_6789));
    let f64 = k!(m.float(64));
    k!(m.const_(f64, 0x3FF0_0000_0000_0000));
    let i64s = k!(m.int(64, true));
    k!(m.const_(i64s, u64::MAX));
    k!(m.const_(u, (1 << 32) + 5));
    k!(m.u32(5));
    k!(m.struct_(&[u, rt], ""));
    k!(m.struct_(&[u, rt], ""));
    let s3 = k!(m.struct_(&[u, rt], "blk"));
    k!(m.struct_(&[u, rt], "blk"));
    k!(m.struct_(&[u], "blk"));
    k!(m.struct_(&[], ""));
    k!(m.struct_(&[u, rt], "blk\0"));
    k!(m.image(u, dim::Dim2D, false, image_format::R32ui, false, false));
    let img2 = k!(m.image(fl, dim::Cube, true, image_format::Unknown, true, true));
    k!(m.image(u, dim::Dim2D, false, image_format::R32ui, false, false));
    k!(m.image(u, dim::Buffer, false, image_format::Rgba32ui, false, false));
    k!(m.sampled_image(img2));
    k!(m.sampled_image(img2));
    k!(m.boolean(true));
    k!(m.boolean(false));
    k!(m.boolean(true));
    let v4 = k!(m.vector(fl, 4));
    let f32 = m.float(32);
    k!(m.vector(f32, 4));
    let one = k!(m.f32(0x3F80_0000));
    let zero = k!(m.f32(0));
    k!(m.composite(v4, &[one, zero, zero, one]));
    k!(m.composite(v4, &[one, zero, zero, one]));
    k!(m.composite(v4, &[zero, zero, zero, one]));
    let vd = k!(m.void());
    k!(m.function_type(vd, &[u, u]));
    k!(m.function_type(vd, &[u, u]));
    let fnt3 = k!(m.function_type(vd, &[]));
    let p = k!(m.pointer(storage::Function, u));
    let pp = k!(m.pointer(storage::Private, u));
    let seven = k!(m.u32(7));
    let g = k!(m.variable(pp, storage::Private, Some(seven), false));
    let uvec3 = m.vector(u, 3);
    let pi = m.pointer(storage::Input, uvec3);
    let g2 = k!(m.variable(pi, storage::Input, None, false));
    let function = k!(m.id());
    m.code
        .extend([(5 << 16) | Op::Function as u32, vd, function, 0, fnt3]);
    k!(m.label(0));
    let fv = k!(m.variable(p, storage::Function, None, true));
    let z0 = k!(m.u32(0));
    k!(m.variable(p, storage::Function, Some(z0), true));
    let x = k!(m.val(Op::Load, u, &[fv]));
    let four = k!(m.f32(0x4080_0000));
    let y = k!(m.ext(fl, glsl::Sqrt, &[four]));
    k!(m.ext(fl, glsl::Floor, &[y]));
    k!(m.import_glsl());
    m.op(Op::Store, &[fv, x]);
    let l2 = k!(m.id());
    m.op(Op::Branch, &[l2]);
    k!(m.label(l2));
    m.op(Op::Return, &[]);
    m.op(Op::FunctionEnd, &[]);
    m.name(function, "main");
    m.name(g, "abcd1234x");
    m.name(g2, "");
    m.decorate(g, decoration::NoContraction, &[]);
    m.decorate(g2, decoration::BuiltIn, &[builtin::LocalInvocationId]);
    m.member_decorate(s3, 1, decoration::Offset, &[4]);
    m.entry_point(function, "main", &[g, g2], execution_model::GLCompute);
    m.entry_point(function, "frag", &[], execution_model::Fragment);
    m.execution_mode(function, execution_mode::LocalSize, &[8, 4, 1]);
    m.execution_mode(function, execution_mode::SignedZeroInfNanPreserve, &[32]);

    assert_eq!(ids, PYTHON_IDS);
    assert_eq!(m.words(), PYTHON_WORDS);
    let bytes: Vec<u8> = PYTHON_WORDS.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(m.binary(), bytes);
}

/// Just enough of a JSON reader for the grammar files, so the tests need no crate.
mod json {
    use std::ops::Index;

    pub enum Json {
        Null,
        #[allow(dead_code)] // the grammar files are read for names and numbers only
        Bool(bool),
        Number(String),
        String(String),
        Array(Vec<Json>),
        Object(Vec<(String, Json)>),
    }

    impl Json {
        pub fn get(&self, key: &str) -> Option<&Json> {
            match self {
                Json::Object(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
                _ => None,
            }
        }

        pub fn items(&self) -> &[Json] {
            match self {
                Json::Array(items) => items,
                _ => panic!("not an array"),
            }
        }

        pub fn str(&self) -> &str {
            match self {
                Json::String(s) => s,
                _ => panic!("not a string"),
            }
        }

        /// A number, or a string holding one, read as Python's `int(str(value), 0)` reads it.
        pub fn int(&self) -> u32 {
            let text = match self {
                Json::Number(s) | Json::String(s) => s.as_str(),
                _ => panic!("not a number"),
            };
            match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
                Some(hex) => u32::from_str_radix(&hex.replace('_', ""), 16).unwrap(),
                None => text.replace('_', "").parse().unwrap(),
            }
        }
    }

    impl Index<&str> for Json {
        type Output = Json;

        fn index(&self, key: &str) -> &Json {
            self.get(key).unwrap_or_else(|| panic!("no field {key:?}"))
        }
    }

    pub fn parse(text: &str) -> Json {
        let mut parser = Parser {
            s: text.as_bytes(),
            i: 0,
        };
        let value = parser.value();
        parser.skip_space();
        assert_eq!(parser.i, parser.s.len(), "text after the JSON value");
        value
    }

    struct Parser<'a> {
        s: &'a [u8],
        i: usize,
    }

    impl Parser<'_> {
        fn skip_space(&mut self) {
            while self.s.get(self.i).is_some_and(u8::is_ascii_whitespace) {
                self.i += 1;
            }
        }

        fn next(&mut self) -> u8 {
            let c = self.s[self.i];
            self.i += 1;
            c
        }

        fn expect(&mut self, c: u8) {
            self.skip_space();
            assert_eq!(self.next(), c, "at byte {}", self.i - 1);
        }

        /// Reads the items of an array or an object up to `close`, one per call of `item`.
        fn list(&mut self, close: u8, mut item: impl FnMut(&mut Self)) {
            self.skip_space();
            if self.s[self.i] == close {
                self.i += 1;
                return;
            }
            loop {
                item(self);
                self.skip_space();
                match self.next() {
                    b',' => {}
                    c if c == close => return,
                    c => panic!("unexpected {:?} at byte {}", c as char, self.i - 1),
                }
            }
        }

        fn value(&mut self) -> Json {
            self.skip_space();
            match self.s[self.i] {
                b'{' => {
                    self.i += 1;
                    let mut fields = Vec::new();
                    self.list(b'}', |p| {
                        p.skip_space();
                        let key = p.string();
                        p.expect(b':');
                        fields.push((key, p.value()));
                    });
                    Json::Object(fields)
                }
                b'[' => {
                    self.i += 1;
                    let mut items = Vec::new();
                    self.list(b']', |p| items.push(p.value()));
                    Json::Array(items)
                }
                b'"' => Json::String(self.string()),
                _ => {
                    let start = self.i;
                    while self
                        .s
                        .get(self.i)
                        .is_some_and(|c| c.is_ascii_alphanumeric() || b"+-.".contains(c))
                    {
                        self.i += 1;
                    }
                    match &self.s[start..self.i] {
                        b"null" => Json::Null,
                        b"true" => Json::Bool(true),
                        b"false" => Json::Bool(false),
                        word => Json::Number(String::from_utf8(word.to_vec()).unwrap()),
                    }
                }
            }
        }

        fn string(&mut self) -> String {
            assert_eq!(self.next(), b'"', "at byte {}", self.i - 1);
            let mut out = Vec::new();
            loop {
                match self.next() {
                    b'"' => return String::from_utf8(out).unwrap(),
                    b'\\' => {
                        let c = match self.next() {
                            b'b' => '\u{8}',
                            b'f' => '\u{c}',
                            b'n' => '\n',
                            b'r' => '\r',
                            b't' => '\t',
                            b'u' => {
                                let hex = std::str::from_utf8(&self.s[self.i..self.i + 4]).unwrap();
                                self.i += 4;
                                char::from_u32(u32::from_str_radix(hex, 16).unwrap())
                                    .unwrap_or('\u{FFFD}')
                            }
                            c => c as char,
                        };
                        out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
                    }
                    c => out.push(c),
                }
            }
        }
    }
}
