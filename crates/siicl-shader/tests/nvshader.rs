//! Tests for the shader binary reader (`tests/test_nvshader.py` and the header tests of
//! `tests/test_translate_graphics.py`), and a check of its results against Python's.
//!
//! Every program here is built by the test itself. The tests of `test_nvshader.py` that run
//! the CLI, the data archive builder or `nvdisasm` are not ported: this crate has neither.

use siicl_shader::nvshader::{
    self, CONTROL_MAGIC, GraphicsHeader, MAGIC, PIXEL_INTERPOLATION, SPH_SIZE, ShaderBinary,
};

const CTRL: u64 = 0x000F_E200;
const BRA_SELF: (u64, u64) = (0xFFFF_FFF0_0000_7947, 0x000F_C000_0383_FFFF);
const MOV_HALF: (u64, u64) = (0x3F00_0000_0002_7802, 0x000F_E400_0000_0F00);
const REAL_EXIT: (u64, u64) = (0x0000_0000_0000_794D, 0x000F_EA00_0380_0000);
const REAL_NOP: (u64, u64) = (0x0000_0000_0000_7918, 0x000F_C000_0000_0000);

fn words((lo, hi): (u64, u64)) -> Vec<u8> {
    [lo.to_le_bytes(), hi.to_le_bytes()].concat()
}

fn insn(op: u64) -> Vec<u8> {
    words((op | 7 << 12, CTRL << 32))
}

fn put(buf: &mut [u8], at: usize, value: u32) {
    buf[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// A program header word with the generic-attribute masks left zero.
fn sph(shader_type: u32, pixel: bool, kills: bool) -> Vec<u8> {
    let word =
        (if pixel { 2 } else { 1 }) | 4 << 5 | shader_type << 10 | 1 << 14 | u32::from(kills) << 15;
    let mut h = vec![0; SPH_SIZE];
    put(&mut h, 0, word);
    h
}

fn default_control() -> Vec<u8> {
    let mut c = vec![0; 0x20];
    put(&mut c, 0, CONTROL_MAGIC);
    c
}

fn container(code: &[u8], control: &[u8], hash: u64) -> Vec<u8> {
    let mut out = Vec::new();
    for word in [MAGIC, code.len() as u32, control.len() as u32, 0] {
        out.extend(word.to_le_bytes());
    }
    out.extend(hash.to_le_bytes());
    out.extend(code);
    out.extend(control);
    out
}

fn build_shader(body: &[u8], header: &[u8], end: bool, control: &[u8]) -> Vec<u8> {
    let mut code = [header, body].concat();
    if end {
        code.extend(insn(0x94D));
        code.extend(words(BRA_SELF));
    }
    for _ in 0..4 {
        code.extend(words((0x918 | 7 << 12, 0x000F_C000 << 32)));
    }
    container(&code, control, 0xABCD)
}

fn shader(body: &[Vec<u8>], header: &[u8]) -> Vec<u8> {
    build_shader(&body.concat(), header, true, &default_control())
}

fn fragment() -> Vec<u8> {
    shader(
        &[insn(0x326), insn(0x220), insn(0x95B)],
        &sph(5, true, true),
    )
}

fn vertex() -> Vec<u8> {
    shader(
        &[insn(0x321), insn(0xAB9), insn(0x322)],
        &sph(1, false, false),
    )
}

fn compute() -> Vec<u8> {
    shader(&[insn(0x919), insn(0x223)], &[])
}

fn compute_control(local: [u32; 3], constants: [u32; 2]) -> Vec<u8> {
    let mut c = vec![0; 0xE0];
    put(&mut c, 0, CONTROL_MAGIC);
    put(&mut c, 0x38, constants[0]);
    put(&mut c, 0x3C, constants[1]);
    put(&mut c, 0x4C, 24);
    for (i, value) in local.into_iter().chain([0x400]).enumerate() {
        put(&mut c, 0x58 + 4 * i, value);
    }
    c
}

fn compute_with(local: [u32; 3], constants: [u32; 2]) -> Vec<u8> {
    build_shader(&insn(0x919), &[], true, &compute_control(local, constants))
}

fn ops(sh: &ShaderBinary) -> Vec<u32> {
    let instructions = sh.instructions().unwrap();
    instructions
        .iter()
        .map(|&(lo, _)| nvshader::opcode(lo))
        .collect()
}

fn error_of<T: std::fmt::Debug>(result: siicl_shader::Result<T>) -> String {
    let err = result.unwrap_err();
    assert_eq!(err.type_name, "ShaderError");
    err.message
}

#[test]
fn parses_a_fragment_program() {
    let data = fragment();
    let sh = nvshader::parse(&data).unwrap();
    assert_eq!(sh.stage(), "fragment");
    let header = sh.header.unwrap();
    assert!(header.kills_pixels && header.mrt_enable);
    assert_eq!(sh.hash, 0xABCD);
    assert!(sh.control_magic_ok());
    assert_eq!(ops(&sh), [0x326, 0x220, 0x95B, 0x94D, 0x947]);
}

#[test]
fn parses_vertex_and_compute_programs() {
    assert_eq!(nvshader::parse(&vertex()).unwrap().stage(), "vertex");
    let data = compute();
    let sh = nvshader::parse(&data).unwrap();
    assert_eq!(sh.stage(), "compute");
    assert_eq!(sh.header, None);
    assert_eq!(ops(&sh)[0], 0x919);
    let mov_first = shader(&[insn(0x202), insn(0x919)], &[]);
    assert_eq!(nvshader::parse(&mov_first).unwrap().stage(), "compute");
}

#[test]
fn reads_compute_parameters() {
    let data = compute_with([8, 4, 2], [0x40, 8]);
    let mut sh = nvshader::parse(&data).unwrap();
    let mut code = sh.code.to_vec();
    code[0x40..0x44].copy_from_slice(&1.5f32.to_le_bytes());
    code[0x44..0x48].copy_from_slice(&(-2.0f32).to_le_bytes());
    sh.code = &code;
    let info = sh.compute_info().unwrap();
    assert_eq!(info.local_size, [8, 4, 2]);
    assert_eq!(info.shared_size, 0x400);
    assert_eq!(info.registers, 24);
    let floats: Vec<f32> = info
        .constants
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    assert_eq!(floats, [1.5, -2.0]);
}

#[test]
fn rejects_bad_compute_parameters() {
    let cases = [
        (compute(), "too short"),
        (compute_with([8, 4, 2], [0x40, 0x1000]), "outside"),
        (compute_with([8, 0, 1], [0, 0]), "zero"),
        (fragment(), "no compute"),
    ];
    for (data, want) in cases {
        let message = error_of(nvshader::parse(&data).unwrap().compute_info());
        assert!(message.contains(want), "{message:?} lacks {want:?}");
    }
}

#[test]
fn rejects_a_program_without_an_end() {
    let data = build_shader(&insn(0x220), &[], false, &default_control());
    let message = error_of(nvshader::parse(&data).unwrap().instructions());
    assert!(message.contains("EXIT"), "{message}");
    assert!(nvshader::parse(&data).unwrap().program_bytes().is_err());
}

#[test]
fn keeps_what_lies_between_exit_and_the_branch_to_itself() {
    let body = [insn(0x220), insn(0x94D), insn(0x223)];
    let data = build_shader(&body.concat(), &[], true, &default_control());
    let sh = nvshader::parse(&data).unwrap();
    assert_eq!(ops(&sh), [0x220, 0x94D, 0x223, 0x94D, 0x947]);
}

#[test]
fn rejects_wrong_sizes_and_magic() {
    let mut longer = fragment();
    longer.push(0);
    assert!(error_of(nvshader::parse(&longer)).contains("sizes"));
    let mut renamed = fragment();
    renamed[..4].copy_from_slice(b"VIPR");
    assert!(error_of(nvshader::parse(&renamed)).contains("magic"));
}

#[test]
fn opcode_names() {
    let cases = [
        (0x223, "FFMA"),
        (0xA23, "FFMA"),
        (0x823, "FFMA"),
        (0x802, "MOV"),
        (0x94D, "EXIT"),
        (0xAB9, "ULDC"),
        (0x809, "0x809"),
    ];
    for (op, name) in cases {
        assert_eq!(nvshader::opcode_name(op), name, "{op:#x}");
    }
}

#[test]
fn program_bytes_stop_at_the_end() {
    let program = [MOV_HALF, REAL_EXIT, BRA_SELF, REAL_NOP, REAL_NOP];
    let code: Vec<u8> = program.into_iter().flat_map(words).collect();
    let data = container(&code, &default_control(), 1);
    let sh = nvshader::parse(&data).unwrap();
    assert_eq!(sh.program_bytes().unwrap(), &code[..48]);
    assert!(nvshader::is_branch_to_self(BRA_SELF.0));
}

/// A vertex program header: generic attribute and varying masks by index.
fn vertex_header(inputs: &[u8], outputs: &[u8], extra_in: u16, output_system: u8) -> Vec<u8> {
    let mut h = vec![0; 0x80];
    put(&mut h, 0, 1 | 4 << 5 | 1 << 10);
    for (i, &mask) in inputs.iter().enumerate() {
        h[0x18 + i / 2] |= mask << (4 * (i % 2));
    }
    for (i, &mask) in outputs.iter().enumerate() {
        h[0x36 + i / 2] |= mask << (4 * (i % 2));
    }
    h[0x2A..0x2C].copy_from_slice(&extra_in.to_le_bytes());
    h[0x35] = output_system;
    h
}

fn pixel_header(kinds: &[(usize, u8)], targets: u32, special: u32) -> Vec<u8> {
    let mut h = vec![0; 0x80];
    put(&mut h, 0, 2 | 4 << 5 | 5 << 10);
    for &(g, byte) in kinds {
        h[0x18 + g] = byte;
    }
    put(&mut h, 0x48, targets);
    put(&mut h, 0x4C, special);
    h
}

#[test]
fn reads_a_vertex_header() {
    let data = vertex_header(&[0xF, 0, 0, 0x3], &[0, 0xF], 1 << 15, 0xF8);
    let h = GraphicsHeader::parse(&data).unwrap();
    assert_eq!(h.stage(), "vertex");
    assert_eq!(h.inputs[..4], [0xF, 0, 0, 0x3]);
    assert!(h.inputs[4..].iter().all(|&m| m == 0));
    assert_eq!(h.outputs[..2], [0, 0xF]);
    assert!(h.outputs[2..].iter().all(|&m| m == 0));
    assert!(h.output_position() == 0xF && h.point_size() && h.input_position() == 0);
    assert!(h.vertex_id() && !h.instance_id());
    assert!(h.targets().is_empty() && h.interpolation().is_empty() && !h.depth);
}

#[test]
fn reads_a_pixel_header() {
    let data = pixel_header(&[(0, 0b1010_1010), (2, 0b0101), (3, 0b11 << 6)], 0x3F, 0b10);
    let h = GraphicsHeader::parse(&data).unwrap();
    assert_eq!(h.stage(), "fragment");
    let interpolation = h.interpolation();
    assert_eq!(interpolation[0], ["perspective"; 4]);
    assert_eq!(interpolation[2], ["constant", "constant", "", ""]);
    assert_eq!(interpolation[3], ["", "", "", "linear"]);
    assert_eq!(h.inputs[..4], [0xF, 0, 0x3, 0x8]);
    assert!(h.inputs[4..].iter().all(|&m| m == 0));
    assert_eq!(h.targets(), [0xF, 0x3, 0, 0, 0, 0, 0, 0]);
    assert!(h.depth && !h.sample_mask);
}

#[test]
fn rejects_bad_headers() {
    let short = vertex_header(&[], &[], 0, 0xF << 4);
    error_of(GraphicsHeader::parse(&short[..0x40]));
    error_of(GraphicsHeader::parse(&[0; 0x80]));
}

// The check against Python: the same generator in both languages builds binaries and headers
// from seeds, and the reader's results are summarised as text. The expected lines come from
// `nvshader.py`, run on the same seeds.

/// The 64-bit LCG of the Python script, returning the top 31 bits.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

fn fnv(data: &[u8]) -> u64 {
    data.iter().fold(0xCBF2_9CE4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01B3)
    })
}

const CODE_LENS: [usize; 10] = [0, 2, 4, 0x40, 0x7C, 0x80, 0x90, 0xC0, 0x100, 0x130];
const CONTROL_LENS: [usize; 6] = [0, 3, 4, 0x67, 0x68, 0xE0];
const EXIT_LO: u64 = 0x94D | 7 << 12;
const M32: u64 = 0xFFFF_FFFF;

/// A container with random contents, mostly well formed: a plausible header word, an end
/// sequence, the control magic and compute parameters each turn up often, and one in eight
/// has a size, the magic or the length wrong.
fn binary(seed: u64) -> Vec<u8> {
    let mut rng = Rng(seed);
    let n = CODE_LENS[rng.below(CODE_LENS.len() as u64) as usize];
    let mut code = rng.bytes(n);
    let n = CONTROL_LENS[rng.below(CONTROL_LENS.len() as u64) as usize];
    let mut control = rng.bytes(n);
    let kind = rng.below(3);
    if kind == 0 && code.len() >= 4 {
        let word = (1 + rng.below(2)) | 4 << 5 | (1 + rng.below(5)) << 10 | rng.below(4) << 14;
        put(&mut code, 0, word as u32);
    }
    let n = code.len() / 16;
    if rng.below(3) != 0 && n >= 2 {
        let p = rng.below(n as u64 - 1) as usize * 16;
        code[p..p + 8].copy_from_slice(&EXIT_LO.to_le_bytes());
        code[p + 16..p + 24].copy_from_slice(&BRA_SELF.0.to_le_bytes());
    }
    if control.len() >= 4 && rng.below(4) != 0 {
        put(&mut control, 0, CONTROL_MAGIC);
    }
    if control.len() >= 0x68 && rng.below(4) != 0 {
        let offset = rng.below(0x50) & !3;
        let size = rng.below(0x60);
        put(&mut control, 0x38, offset as u32);
        put(&mut control, 0x3C, size as u32);
        for at in [0x58, 0x5C, 0x60] {
            put(&mut control, at, rng.below(9) as u32);
        }
    }
    let (mut cs, mut ct) = (code.len() as u64, control.len() as u64);
    let fudge = rng.below(8);
    match fudge {
        0 => cs += 1,
        1 => ct = M32,
        4 => (cs, ct) = ((cs + 0xFFFF_FF00) & M32, (ct + 0x100) & M32),
        _ => {}
    }
    let mut data = Vec::new();
    for word in [MAGIC, cs as u32, ct as u32] {
        data.extend(word.to_le_bytes());
    }
    data.extend(rng.bytes(12));
    if fudge == 2 {
        data[0] ^= 1;
    }
    data.extend(code);
    data.extend(control);
    if fudge == 3 {
        let n = rng.below(0x18) as usize;
        data.truncate(n);
    }
    data
}

fn summary(data: &[u8]) -> String {
    let sh = match nvshader::parse(data) {
        Ok(sh) => sh,
        Err(e) => return format!("E:{}", e.message),
    };
    let head = match sh.header {
        None => "-".to_string(),
        Some(h) => format!(
            "{},{},{},{},{}",
            h.sph_type,
            h.version,
            h.shader_type,
            u8::from(h.mrt_enable),
            u8::from(h.kills_pixels)
        ),
    };
    let mut out = vec![
        sh.stage().to_string(),
        head,
        format!("{:x},{:x}", sh.code_size, sh.control_size),
        format!("{},{}", sh.code.len(), sh.control.len()),
        format!("{:x}", sh.hash),
        u8::from(sh.control_magic_ok()).to_string(),
    ];
    match sh
        .instructions()
        .and_then(|ins| Ok((ins, sh.program_bytes()?)))
    {
        Ok((ins, bytes)) => {
            let his = ins.iter().fold(0, |x, &(_, hi)| x ^ hi);
            let names: Vec<String> = ins
                .iter()
                .map(|&(lo, _)| format!("{:x}", nvshader::opcode(lo)))
                .collect();
            let n = ins.len();
            out.push(format!("{n}:{}:{his:x}:{:x}", names.join(","), fnv(bytes)));
        }
        Err(e) => out.push(format!("E:{}", e.message)),
    }
    match sh.compute_info() {
        Ok(ci) => {
            let [x, y, z] = ci.local_size;
            out.push(format!(
                "{x},{y},{z}:{:x}:{:x}:{}:{:x}",
                ci.shared_size,
                ci.registers,
                ci.constants.len(),
                fnv(ci.constants)
            ));
        }
        Err(e) => out.push(format!("E:{}", e.message)),
    }
    out.join("|")
}

/// A program header with random contents: most have a valid first word of each stage and
/// both kinds, some an unknown version, and some are cut short.
fn header_bytes(seed: u64) -> Vec<u8> {
    let mut rng = Rng(seed);
    let n = 0x80 + rng.below(3) as usize * 8;
    let mut data = rng.bytes(n);
    let mode = rng.below(6);
    if mode != 0 {
        let version = if mode != 5 { 4 } else { 3 };
        let word = (2 - mode % 2) | version << 5 | (1 + rng.below(5)) << 10 | rng.next() << 14;
        put(&mut data, 0, word as u32);
    }
    if mode == 3 && rng.below(2) == 0 {
        let n = rng.below(0x80) as usize;
        data.truncate(n);
    }
    data
}

fn hex_digits(masks: &[u8]) -> String {
    masks.iter().map(|m| format!("{m:x}")).collect()
}

fn header_summary(data: &[u8]) -> String {
    let g = match GraphicsHeader::parse(data) {
        Ok(g) => g,
        Err(e) => return format!("E:{}", e.message),
    };
    let p = g.program;
    let interpolation: String = g
        .interpolation()
        .iter()
        .flatten()
        .map(|k| {
            PIXEL_INTERPOLATION
                .iter()
                .position(|x| x == k)
                .unwrap()
                .to_string()
        })
        .collect();
    [
        format!(
            "{},{},{},{},{}",
            p.sph_type,
            p.version,
            p.shader_type,
            u8::from(p.mrt_enable),
            u8::from(p.kills_pixels)
        ),
        format!("{:x}", g.local_memory),
        format!("{:x}", g.input_system),
        hex_digits(&g.inputs),
        format!("{:x}", g.input_extra),
        format!("{:x}", g.output_system),
        hex_digits(&g.outputs),
        format!("{:x}", g.output_extra),
        format!("{}{}", u8::from(g.sample_mask), u8::from(g.depth)),
        interpolation,
        hex_digits(g.targets()),
        g.stage().to_string(),
        format!(
            "{:x},{:x},{},{},{:x},{}",
            g.input_position(),
            g.output_position(),
            u8::from(g.vertex_id()),
            u8::from(g.instance_id()),
            g.clip_distances(),
            u8::from(g.point_size())
        ),
    ]
    .join("|")
}

#[test]
fn opcode_names_match_python() {
    for op in 0..0x1000 {
        let name = nvshader::opcode_name(op);
        match NAMES.iter().find(|&&(o, _)| o == op) {
            Some(&(_, want)) => assert_eq!(name, want, "{op:#x}"),
            None => assert_eq!(name, format!("0x{op:03x}"), "{op:#x}"),
        }
    }
}

#[test]
fn binaries_read_as_python_reads_them() {
    for (seed, want) in BINARIES.iter().enumerate() {
        assert_eq!(summary(&binary(seed as u64)), *want, "seed {seed}");
    }
}

#[test]
fn headers_read_as_python_reads_them() {
    for (seed, want) in HEADERS.iter().enumerate() {
        assert_eq!(
            header_summary(&header_bytes(seed as u64)),
            *want,
            "seed {seed}"
        );
    }
}

/// Every opcode `nvshader.opcode_name` names, from Python.
#[rustfmt::skip]
const NAMES: [(u32, &str); 78] = [
    (0x202, "MOV"),
    (0x20B, "FSETP"),
    (0x20C, "ISETP"),
    (0x210, "IADD3"),
    (0x212, "LOP3"),
    (0x219, "SHF"),
    (0x220, "FMUL"),
    (0x221, "FADD"),
    (0x223, "FFMA"),
    (0x224, "IMAD"),
    (0x308, "MUFU"),
    (0x321, "ALD"),
    (0x322, "AST"),
    (0x326, "IPA"),
    (0x402, "MOV"),
    (0x40B, "FSETP"),
    (0x40C, "ISETP"),
    (0x410, "IADD3"),
    (0x412, "LOP3"),
    (0x419, "SHF"),
    (0x420, "FMUL"),
    (0x421, "FADD"),
    (0x423, "FFMA"),
    (0x424, "IMAD"),
    (0x602, "MOV"),
    (0x60B, "FSETP"),
    (0x60C, "ISETP"),
    (0x610, "IADD3"),
    (0x612, "LOP3"),
    (0x619, "SHF"),
    (0x620, "FMUL"),
    (0x621, "FADD"),
    (0x623, "FFMA"),
    (0x624, "IMAD"),
    (0x802, "MOV"),
    (0x80B, "FSETP"),
    (0x80C, "ISETP"),
    (0x810, "IADD3"),
    (0x812, "LOP3"),
    (0x819, "SHF"),
    (0x820, "FMUL"),
    (0x821, "FADD"),
    (0x823, "FFMA"),
    (0x824, "IMAD"),
    (0x918, "NOP"),
    (0x919, "S2R"),
    (0x941, "BSYNC"),
    (0x945, "BSSY"),
    (0x947, "BRA"),
    (0x94D, "EXIT"),
    (0x95B, "KILL"),
    (0x981, "LDG"),
    (0x984, "LDS"),
    (0x986, "STG"),
    (0x988, "STS"),
    (0xA02, "MOV"),
    (0xA0B, "FSETP"),
    (0xA0C, "ISETP"),
    (0xA10, "IADD3"),
    (0xA12, "LOP3"),
    (0xA19, "SHF"),
    (0xA20, "FMUL"),
    (0xA21, "FADD"),
    (0xA23, "FFMA"),
    (0xA24, "IMAD"),
    (0xAB9, "ULDC"),
    (0xB1D, "BAR"),
    (0xB82, "LDC"),
    (0xC02, "MOV"),
    (0xC0B, "FSETP"),
    (0xC0C, "ISETP"),
    (0xC10, "IADD3"),
    (0xC12, "LOP3"),
    (0xC19, "SHF"),
    (0xC20, "FMUL"),
    (0xC21, "FADD"),
    (0xC23, "FFMA"),
    (0xC24, "IMAD"),
];

/// `summary(binary(seed))` for seeds 0 to 63, from Python.
#[rustfmt::skip]
const BINARIES: [&str; 64] = [
    "E:not a shader binary (magic is not 0x19866891)",
    "E:sizes in the header (0x7d + 0x67) do not match the file",
    "compute|-|0,0|0,0|eafa4002f212a7da|0|E:program has no EXIT followed by a BRA to itself|E:control section is 0 bytes, too short for compute parameters",
    "compute|-|130,4|304,4|1c468425e688cd90|1|7:3fb,73b,987,dda,343,94d,947:ddcd3cd7efe9f3e6:78bc2a95b051e32|E:control section is 4 bytes, too short for compute parameters",
    "compute|-|90,67|144,103|d38f62895e484e83|1|8:e4c,49,668,ff6,314,c4d,94d,947:fa581c4ea5b209e2:ba1fc01695ef724e|E:control section is 103 bytes, too short for compute parameters",
    "E:not a shader binary (magic is not 0x19866891)",
    "compute|-|2,67|2,103|bfd0ffccc6263b20|1|E:program has no EXIT followed by a BRA to itself|E:control section is 103 bytes, too short for compute parameters",
    "compute|-|100,0|256,0|9a2ae7bebc3b8201|0|E:program has no EXIT followed by a BRA to itself|E:control section is 0 bytes, too short for compute parameters",
    "E:sizes in the header (0xffffff7c + 0x104) do not match the file",
    "E:sizes in the header (0xffffff40 + 0x100) do not match the file",
    "E:sizes in the header (0x131 + 0x4) do not match the file",
    "E:sizes in the header (0x91 + 0x3) do not match the file",
    "E:not a shader binary (magic is not 0x19866891)",
    "compute|-|2,67|2,103|cee057b66206a853|1|E:program has no EXIT followed by a BRA to itself|E:control section is 103 bytes, too short for compute parameters",
    "vertex|2,4,1,0,0|100,68|128,104|750acfd3b0cc8661|1|E:program has no EXIT followed by a BRA to itself|E:a vertex program has no compute parameters",
    "tessellation evaluation|2,4,3,1,1|c0,e0|64,224|a5f7a7026e402075|1|E:program has no EXIT followed by a BRA to itself|E:a tessellation evaluation program has no compute parameters",
    "compute|-|40,68|64,104|2930174adc36896|1|4:818,f0,94d,947:a9b5d9788effa421:bd1b8498c508817c|5,7,8:86737543:5d4215ec:12:7cdd99b80d1648b3",
    "E:sizes in the header (0x1 + 0x3) do not match the file",
    "E:sizes in the header (0x130 + 0xffffffff) do not match the file",
    "E:sizes in the header (0xffffff80 + 0x104) do not match the file",
    "E:sizes in the header (0xffffff04 + 0x104) do not match the file",
    "E:sizes in the header (0x3 + 0x0) do not match the file",
    "E:not a shader binary (magic is not 0x19866891)",
    "tessellation evaluation|2,4,3,0,1|90,e0|16,224|150a605f1bef8ad9|0|E:program has no EXIT followed by a BRA to itself|E:a tessellation evaluation program has no compute parameters",
    "E:not a shader binary (magic is not 0x19866891)",
    "compute|-|30,167|48,359|3e3a8891e54be09c|0|E:program has no EXIT followed by a BRA to itself|E:constant data 0xf879034+0x978b1417 is outside the code",
    "fragment|1,4,5,0,0|100,0|128,0|8f068af69fc50181|0|2:94d,947:763514af72b53fa4:ce07f18527f01a72|E:a fragment program has no compute parameters",
    "E:sizes in the header (0x80 + 0xffffffff) do not match the file",
    "compute|-|2,4|2,4|8869e4d611df981a|0|E:program has no EXIT followed by a BRA to itself|E:control section is 4 bytes, too short for compute parameters",
    "E:sizes in the header (0x0 + 0xffffffff) do not match the file",
    "tessellation control|2,4,2,1,0|90,67|16,103|8dfc1460f680902b|1|E:program has no EXIT followed by a BRA to itself|E:a tessellation control program has no compute parameters",
    "E:not a shader binary (magic is not 0x19866891)",
    "E:not a shader binary (magic is not 0x19866891)",
    "compute|-|100,68|256,104|23272e075778050a|0|E:program has no EXIT followed by a BRA to itself|6,8,6:10b21fa9:1c529dd5:58:4dead30cf3436f7a",
    "E:sizes in the header (0xffffff80 + 0x104) do not match the file",
    "E:sizes in the header (0xffffff7c + 0x167) do not match the file",
    "E:sizes in the header (0x0 + 0xffffffff) do not match the file",
    "E:not a shader binary (magic is not 0x19866891)",
    "E:sizes in the header (0x91 + 0x3) do not match the file",
    "compute|-|4,68|4,104|cdce54a133d4b89b|0|E:program has no EXIT followed by a BRA to itself|E:constant data 0x10+0x43 is outside the code",
    "compute|-|130,e0|304,224|9482e6c2bea16c61|1|15:cb0,f3f,d,ae7,b8f,1e6,686,480,f8e,f5d,e5b,991,7,94d,947:4e75d938c06cfd97:de7b501f0b8c5c5a|E:constant data 0xe15bff1c+0x3b40480a is outside the code",
    "compute|-|100,e0|256,224|cb642c19c8622a7f|1|8:701,84d,def,c03,b61,81c,94d,947:c41ef102e1d6a5b8:c5d4cb56893aaf66|E:workgroup size (0, 8, 8) has a zero dimension",
    "compute|-|7c,4|124,4|c630261d8ff27be1|1|E:program has no EXIT followed by a BRA to itself|E:control section is 4 bytes, too short for compute parameters",
    "compute|-|2,e0|2,224|7d2ba0317c5263f|1|E:program has no EXIT followed by a BRA to itself|E:constant data 0xeadcbfa4+0x159b0493 is outside the code",
    "E:sizes in the header (0x1 + 0x0) do not match the file",
    "E:sizes in the header (0xffffff90 + 0x103) do not match the file",
    "compute|-|40,3|64,3|2eaa2a26b177e524|0|E:program has no EXIT followed by a BRA to itself|E:control section is 3 bytes, too short for compute parameters",
    "E:not a shader binary (magic is not 0x19866891)",
    "E:sizes in the header (0x100 + 0xffffffff) do not match the file",
    "compute|-|80,67|128,103|4d4618af4773fc12|1|8:389,2bc,6f7,9e3,dee,ecc,94d,947:d0eca20ca273a7a1:f561fcdd624a861c|E:control section is 103 bytes, too short for compute parameters",
    "E:sizes in the header (0x40 + 0xffffffff) do not match the file",
    "compute|-|0,e0|0,224|2fdda2698187539c|1|E:program has no EXIT followed by a BRA to itself|E:constant data 0x7d6c24be+0x9284e790 is outside the code",
    "E:sizes in the header (0x131 + 0x67) do not match the file",
    "E:sizes in the header (0x80 + 0xffffffff) do not match the file",
    "compute|-|4,3|4,3|b7e6e204dbb10249|0|E:program has no EXIT followed by a BRA to itself|E:control section is 3 bytes, too short for compute parameters",
    "compute|-|2,4|2,4|aef53b40edea101a|1|E:program has no EXIT followed by a BRA to itself|E:control section is 4 bytes, too short for compute parameters",
    "compute|-|c0,3|192,3|62cd0ddfd80bcb1a|0|10:3c0,31e,31e,5a7,eaa,e46,f1,e27,94d,947:1064cfe057ddb61b:18379d229b162999|E:control section is 3 bytes, too short for compute parameters",
    "E:sizes in the header (0x7c + 0xffffffff) do not match the file",
    "E:sizes in the header (0x41 + 0xe0) do not match the file",
    "compute|-|130,3|304,3|b72e164791416906|0|4:5b3,f48,94d,947:f80ae36a3f01636a:82f9c368808ac9e|E:control section is 3 bytes, too short for compute parameters",
    "compute|-|90,67|144,103|291e7b8552df5417|0|6:104,855,7a2,c17,94d,947:e4114d70947876b7:387e6aa0a5c4f7c1|E:control section is 103 bytes, too short for compute parameters",
    "compute|-|80,0|128,0|db2794d4902c903f|0|E:program has no EXIT followed by a BRA to itself|E:control section is 0 bytes, too short for compute parameters",
    "E:sizes in the header (0x3 + 0x67) do not match the file",
    "E:sizes in the header (0x100 + 0xffffffff) do not match the file",
];

/// `header_summary(header_bytes(seed))` for seeds 0 to 31, from Python.
#[rustfmt::skip]
const HEADERS: [&str; 32] = [
    "1,4,1,0,0|19a0836|8d|b3177139ef9e05ad4e12bb217103660c|bdd1|93|73a5c024b009e1536592ec203c4de31a|5cf3|00|||vertex|8,9,1,0,f3,0",
    "1,4,3,0,1|1e996ad|3d|0b420a150af921c15ce8a5aca6cdd1ff|cdb8|1d|826d3b77609461ce5376f93b872a722a|87ac|00|||tessellation evaluation|3,1,1,1,ac,1",
    "E:not a graphics program header (first word 0x1c778461)",
    "E:not a graphics program header (first word 0x7b9f8461)",
    "E:a program header is 0x80 bytes, not 0x59",
    "1,4,5,1,1|127ce8b|fd|681f6c94b2a7913294345d9a5bc89fef|c54|46|ae7c15944fd25f6c4bf56e47a4bdfc7a|3391|00|||fragment|f,4,0,0,91,0",
    "E:not a graphics program header (first word 0x4cde0c61)",
    "1,4,4,0,1|c7eb79|5d|07859d5c078ed96ab0d13191b54e86d7|2c22|5a|bc0c0a2bbef95e3347bd984d3b872a9a|8803|00|||geometry|5,5,0,0,3,1",
    "E:not a graphics program header (first word 0x04b65461)",
    "E:not a graphics program header (first word 0x1e1c9061)",
    "E:not a graphics program header (first word 0xa775d461)",
    "1,4,2,0,1|1062556|1e|6462ffcbbf2c5adaf82de88f6a4944c7|6bbe|83|e81be3589d384cd03f3d0d59581b94ea|34e8|00|||tessellation control|1,8,0,1,e8,0",
    "1,4,4,0,0|55b2ce|ce|bb9d98a7d99776fe07f3d20b9f04bfcb|7ba5|d|e7d26e9b4dc3cb3c2d111a5493f733fa|5fa1|00|||geometry|c,0,0,1,a1,1",
    "1,4,2,1,0|a54145|7e|13c821830403921315cacc86c4ce2bcf|8b8c|97|f69ad8ee0d5f4b972bf4375feee4d10b|895a|00|||tessellation control|7,9,1,0,5a,0",
    "E:not a graphics program header (first word 0x65ad5176)",
    "1,4,1,0,1|1455e33|de|b13f524b58d9da4b3178908d1f5412b7|aa5a|ab|052acd757c764a6e17bc616575ae0f3b|dfcd|00|||vertex|d,a,1,0,cd,1",
    "E:not a graphics program header (first word 0x3f91c818)",
    "2,4,3,1,0|1e57b22|3e|3f64b356fdbaffbff76bcfdddaffff5f|d9be|0|00000000000000000000000000000000|0|11|21002211023000303203320010300230111310213101020131121312330222331321121002202203003333323022102320210103313112223211333210302212|f3536473|tessellation evaluation|3,0,1,1,0,0",
    "1,4,5,0,0|35099a|ee|c7d02ceed61c3f976bec6effae9464a3|da0f|4a|22713d5f9b29b8a01158b8664755ea6b|60f8|00|||fragment|e,4,1,1,f8,1",
    "2,4,3,0,0|839812|9e|d9be4effe7af7ffffbffb7fff2b7be5d|4bb5|0|00000000000000000000000000000000|0|01|10331003320103220010023111323232021232300102313213301133133322312333320121332223320212303113311222120200120133202303011320103012|2bb8e500|tessellation evaluation|9,0,0,1,0,0",
    "E:not a graphics program header (first word 0xf458b65c)",
    "1,4,2,0,1|122b500|fe|cd72e582555e93f3a5612c722ed4c69f|ac4|e8|3fb89c39cadb37d20bf30077290cb6ab|e024|00|||tessellation control|f,e,0,0,24,1",
    "E:not a graphics program header (first word 0xce3c2dfe)",
    "E:not a graphics program header (first word 0xee959461)",
    "1,4,4,0,0|1126066|f|c314bf16d390e740dfd5e9f4bd15198b|3979|86|5c000c13e98ea515f49f5778fab282db|6150|00|||geometry|0,8,0,0,50,0",
    "2,4,2,1,1|161eddd|bf|dfa7c88bfb737faeddcbffdf9df865fe|a199|0|00000000000000000000000000000000|0|10|10321133010233100023000300012101231322031330310023201333020102331032102300211201131111223031123220012013333200030220101021320331|90c86ae5|tessellation control|b,0,1,0,0,0",
    "E:not a graphics program header (first word 0xbfd40861)",
    "E:a program header is 0x80 bytes, not 0x23",
    "1,4,4,0,0|1519843|cf|11f012958c4e68b0182191e26210e67b|7915|af|781fe530c8cc93b2ec1fcb8418460d2c|c34|00|||geometry|c,a,0,1,34,1",
    "E:not a graphics program header (first word 0x91128c61)",
    "1,4,4,0,1|f0b632|2f|cf67435dd025a0f834ce75e9cc95cd63|98e3|c3|86aedad638e39289d8d6f59aae103a5c|62a7|00|||geometry|2,c,1,0,a7,0",
    "1,4,3,0,1|14043a9|df|1792db390b80cc0d42956f65f1503967|a8ca|4d|9566551ae77f12e4d6ba1395f9fcd86c|8d60|00|||tessellation evaluation|d,4,1,0,60,1",
];
