//! What the tests share: the test assembler, checked against binutils where binutils is installed.

#![allow(dead_code)]

use std::process::Command;
use std::sync::OnceLock;

use siicl_host::testkit::TempDir;

/// The architecture the Python tests assemble for (tests/builders.py), so that binutils accepts
/// every instruction the tests use.
const MARCH: &str = concat!(
    "armv9.5-a+sve2+sme+memtag+rng+ls64+mops+cssc+sm4+sha3+lse128+rcpc3+the+gcs+fp16fml+i8mm+bf16",
    "+crypto+flagm+predres+sb+ssbs+wfxt+hbc+fp16+dotprod+rcpc+lor+rdma+lse+crc+pauth+rcpc2+flagm2",
    "+frintts+jscvt+fcma"
);

fn have_binutils() -> bool {
    static HAVE: OnceLock<bool> = OnceLock::new();
    *HAVE.get_or_init(|| {
        ["aarch64-linux-gnu-as", "aarch64-linux-gnu-objcopy"]
            .iter()
            .all(|tool| {
                Command::new(tool)
                    .arg("--version")
                    .output()
                    .is_ok_and(|out| out.status.success())
            })
    })
}

/// The .text section that binutils assembles from \`source\`, or None where binutils isn't
/// installed (pacman package aarch64-linux-gnu-binutils).
pub fn binutils(source: &str) -> Option<Vec<u8>> {
    if !have_binutils() {
        return None;
    }
    let dir = TempDir::new();
    let (src, obj, out) = (
        dir.path().join("t.s"),
        dir.path().join("t.o"),
        dir.path().join("t.bin"),
    );
    std::fs::write(&src, format!(".text\n{source}\n")).expect("write the test program");
    let done = Command::new("aarch64-linux-gnu-as")
        .arg(format!("-march={MARCH}"))
        .arg("-o")
        .arg(&obj)
        .arg(&src)
        .output()
        .expect("run aarch64-linux-gnu-as");
    assert!(
        done.status.success(),
        "binutils refused the test program:\n{}",
        String::from_utf8_lossy(&done.stderr)
    );
    let done = Command::new("aarch64-linux-gnu-objcopy")
        .args(["-O", "binary", "-j", ".text"])
        .arg(&obj)
        .arg(&out)
        .output()
        .expect("run aarch64-linux-gnu-objcopy");
    assert!(
        done.status.success(),
        "objcopy failed:\n{}",
        String::from_utf8_lossy(&done.stderr)
    );
    Some(std::fs::read(&out).expect("read the assembled program"))
}

fn words(bytes: &[u8]) -> Vec<String> {
    bytes
        .chunks(4)
        .map(|w| format!("{:08x}", u32::from_le_bytes(w.try_into().unwrap_or([0; 4]))))
        .collect()
}

/// Assemble \`source\` with the test assembler, and check its words against binutils' where
/// binutils is installed.
pub fn assemble(source: &str) -> Vec<u8> {
    let ours = siicl_cpu::testkit::assemble(source);
    if let Some(theirs) = binutils(source) {
        assert_eq!(
            words(&ours),
            words(&theirs),
            "the test assembler and binutils differ on:\n{source}"
        );
    }
    ours
}
