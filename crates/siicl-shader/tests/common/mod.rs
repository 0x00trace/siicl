//! Helpers shared by the translator's tests: ports of the helpers of `tests/test_translate.py`,
//! `tests/test_translate_graphics.py` and `tests/test_interp.py`.
//!
//! Every program here is built by the test itself from named bit fields (`siicl_shader::sassasm`).
#![allow(dead_code)]

use std::io::ErrorKind;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

use siicl_shader::Result;
use siicl_shader::nvshader::ComputeInfo;
use siicl_shader::sass::{self, Instruction};
use siicl_shader::sassasm::{self, Line, bra_self, exit, mov_imm, s2r, store};

/// The fields that give a predicate source of `!PT` (`PT_NOT`).
pub const PT_NOT: [(u32, u64); 2] = [(87, 7), (90, 1)];

/// The compute parameters most tests use (`INFO`): 32 threads, 0x100 bytes of shared memory.
pub const INFO: ComputeInfo<'static> = ComputeInfo {
    local_size: [32, 1, 1],
    shared_size: 0x100,
    registers: 32,
    constants: b"",
};

/// `fields` followed by `more`, as Python's `{**fields, **more}`.
pub fn with(fields: &[(u32, u64)], more: &[(u32, u64)]) -> Vec<(u32, u64)> {
    [fields, more].concat()
}

/// A line whose text is whatever the decoder prints for the word (`raw`).
pub fn raw(opcode: u16, fields: &[(u32, u64)], guard: u8) -> Line {
    let (lo, hi) = sassasm::word(opcode, fields, guard);
    let ins = sass::decode(lo, hi, 0).unwrap_or_else(|err| panic!("raw: {}", err.described()));
    Line::new(ins.text(), opcode, fields).guarded(guard)
}

/// The decoded instructions of a program's code, each at its offset (`interp.Program`).
pub fn decode_code(code: &[u8]) -> Vec<Instruction> {
    let (chunks, rest) = code.as_chunks::<16>();
    assert!(rest.is_empty(), "the code is not whole instructions");
    chunks
        .iter()
        .enumerate()
        .map(|(i, chunk)| {
            let lo = u64::from_le_bytes(chunk[..8].try_into().unwrap());
            let hi = u64::from_le_bytes(chunk[8..].try_into().unwrap());
            sass::decode(lo, hi, i as u32 * 16)
                .unwrap_or_else(|err| panic!("instruction {i}: {}", err.described()))
        })
        .collect()
}

/// The decoded instructions of a synthetic program.
pub fn instructions(lines: &[Line]) -> Vec<Instruction> {
    decode_code(&sassasm::program(lines))
}

/// Checks a module with `spirv-val --target-env vulkan1.2`. Does nothing without spirv-val.
#[track_caller]
pub fn validate(spirv: &[u8]) {
    static COUNT: AtomicU32 = AtomicU32::new(0);
    let path = std::env::temp_dir().join(format!(
        "siicl-shader-test-{}-{}.spv",
        std::process::id(),
        COUNT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, spirv).expect("write the module to a temporary file");
    let result = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.2"])
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    match result {
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => panic!("spirv-val: {err}"),
        Ok(out) => assert!(
            out.status.success(),
            "spirv-val: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ),
    }
}

/// Asserts that `result` is the error `type_name` with exactly `message`.
#[track_caller]
pub fn assert_err<T>(result: Result<T>, type_name: &str, message: &str) {
    match result {
        Ok(_) => panic!("expected {type_name}: {message}, but it succeeded"),
        Err(err) => assert_eq!(
            (err.type_name, err.message.as_str()),
            (type_name, message),
            "the error"
        ),
    }
}

/// The surface program of `tests/test_interp.py` (`SURFACE_ATOMICS`): an atomic add to surface 2,
/// an atomic OR to surface 3 and a store to surface 1.
pub fn surface_atomics() -> Vec<Line> {
    vec![
        s2r(0, "SR_TID.X"),
        Line::new(
            "LOP3.LUT R1, R0, 0x3, RZ, 0xc0, !PT",
            0x812,
            &with(
                &[(16, 1), (24, 0), (32, 3), (64, 255), (72, 0xC0), (81, 7)],
                &PT_NOT,
            ),
        ),
        mov_imm(2, 1),
        Line::new(
            "SUATOM.D.1D.ADD.STRONG.GPU.IGN R3, [R1], R2, 0x0, 0x2",
            0x593,
            &[(16, 3), (24, 1), (32, 2), (40, 2), (76, 0xE), (87, 0)],
        ),
        Line::new(
            "SURED.D.1D.OR.STRONG.GPU.IGN [R1], R0, 0x0, 0x3",
            0x59F,
            &[(24, 1), (32, 0), (40, 3), (76, 0xE), (87, 6)],
        ),
        store(0, 3, 1),
        exit(),
        bra_self(7),
    ]
}
