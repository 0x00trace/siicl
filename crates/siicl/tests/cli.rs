//! The command line, on synthetic containers. Ported from the `info` tests of tests/test_cli.py.

use std::path::Path;

use siicl_dump::testkit::{NupSpec, get_u64, put_u32, put_u64, rehash_toc};
use siicl_host::testkit::TempDir;

/// Run siicl with `args`: its exit status, standard output and standard error.
fn run(args: &[&str]) -> (i32, String, String) {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = siicl::cli::main(
        std::iter::once("siicl").chain(args.iter().copied()),
        &mut out,
        &mut err,
    );
    (
        code,
        String::from_utf8(out).unwrap(),
        String::from_utf8(err).unwrap(),
    )
}

fn info_verify(path: &Path) -> (i32, String, String) {
    run(&["info", path.to_str().unwrap(), "--verify"])
}

#[test]
fn test_info_lists_files() {
    let dir = TempDir::new();
    let src = dir.path().join("game.nup");
    let data = b"x".repeat(10);
    let raw = NupSpec {
        metadata: &[(3, b"\xff\xd8\xff")],
        ..NupSpec::new(&[("exefs/main", &data, true)])
    }
    .build();
    std::fs::write(&src, raw).unwrap();
    let (code, out, _) = info_verify(&src);
    assert_eq!(code, 0);
    assert!(out.contains("exefs/main"));
    assert!(out.contains("kind 3 (JPEG image): 3 bytes"));
    assert!(out.contains("exefs/main: hash matches"));
}

#[test]
fn test_info_verifies_every_content() {
    let dir = TempDir::new();
    let base: &[(&str, &[u8], bool)] = &[
        ("exefs/main", b"old", true),
        ("romfs/removed.bin", b"only in the game as released", false),
    ];
    let update: &[(&str, &[u8], bool)] = &[("exefs/main", b"new", true)];
    let updates = [(0x0400_0000_0000_1800, 0x20000, update, &[][..])];
    let mut raw = NupSpec {
        version: 0,
        kind: 0,
        updates: &updates,
        ..NupSpec::new(base)
    }
    .build();
    let src = dir.path().join("game.nup");
    std::fs::write(&src, &raw).unwrap();
    let (code, out, _) = info_verify(&src);
    assert_eq!(code, 0);
    assert!(
        out.contains("version 0x0: romfs/removed.bin: hash matches"),
        "{out}"
    );
    assert!(
        out.contains("version 0x20000: exefs/main: hash matches"),
        "{out}"
    );

    let at = raw
        .windows(16)
        .position(|w| w == b"only in the game")
        .unwrap();
    raw[at] ^= 0xFF;
    std::fs::write(&src, &raw).unwrap();
    let (code, _, err) = info_verify(&src);
    assert_eq!(code, 1);
    assert!(
        err.contains("version 0x0: romfs/removed.bin does not match its SHA-256 hash"),
        "{err}"
    );
}

#[test]
fn test_info_verifies_entries_that_share_data_but_decode_it_differently() {
    let dir = TempDir::new();
    let mut raw = NupSpec::new(&[("romfs/a", b"same", false), ("romfs/b", b"same", false)]).build();
    let files_off = 0x80 + 0x70 + 2 * 0x18; // after the content record, the root and romfs
    let first = get_u64(&raw, files_off + 0x10);
    put_u64(&mut raw, files_off + 0x50 + 0x10, first); // b's entry points at a's data
    put_u32(&mut raw, files_off + 0x50 + 0x40, 1); // and calls it zstd
    rehash_toc(&mut raw);
    let src = dir.path().join("game.nup");
    std::fs::write(&src, &raw).unwrap();
    let (code, _, err) = info_verify(&src);
    assert_eq!(code, 1);
    assert!(err.contains("romfs/b: zstd data is damaged"), "{err}");
}

#[test]
fn info_prints_what_the_python_command_printed() {
    // The output of the Python reference's `siicl info --verify --verify-limit 20` on this container.
    let dir = TempDir::new();
    let big = b"0123456789".repeat(150);
    let raw = NupSpec {
        metadata: &[(1, b"META"), (8, b"Name"), (9, b"?")],
        ..NupSpec::new(&[
            ("exefs/main", b"code", true),
            ("romfs/big.bin", &big, false),
            ("top", b"t", false),
        ])
    }
    .build();
    let src = dir.path().join("game.nup");
    std::fs::write(&src, &raw).unwrap();
    let (code, out, err) = run(&[
        "info",
        src.to_str().unwrap(),
        "--verify",
        "--verify-limit",
        "20",
    ]);
    assert_eq!((code, err.as_str()), (0, ""));
    assert_eq!(raw.len(), 2177);
    assert_eq!(out, EXPECTED);
}

const EXPECTED: &str = "\
NUP version 1, title ID 0400000000001000
File size 2,177 bytes; table of contents hash checked
Unknown fields: header_0x06=0x1, header_0x48=0x1

Contents:
  program 0400000000001000, version 0x20000, kind 0x101, 3 files, runs

Files of the content that runs:
Path                                           Size           Stored Compression
top                                               1                1 none
exefs/main                                        4               13 zstd
romfs/big.bin                                 1,500            1,500 none

Metadata records of the content that runs:
  kind 1 (NPDM copy): 4 bytes
  kind 8 (text): 4 bytes
  kind 9 (unknown): 1 bytes

  top: hash matches
  exefs/main: hash matches
  skipped romfs/big.bin (1,500 bytes, over --verify-limit)
";

#[test]
fn a_repeated_option_takes_its_last_value_as_python_did() {
    let dir = TempDir::new();
    let src = dir.path().join("game.nup");
    std::fs::write(&src, NupSpec::new(&[("top", b"tt", false)]).build()).unwrap();
    let path = src.to_str().unwrap();
    let (code, out, err) = run(&[
        "info",
        path,
        "--verify",
        "--verify",
        "--verify-limit",
        "1",
        "--verify-limit",
        "2",
    ]);
    assert_eq!((code, err.as_str()), (0, ""));
    assert!(out.ends_with("\n  top: hash matches\n"), "{out}");
}

#[test]
fn a_limit_reads_as_python_reads_an_integer() {
    let dir = TempDir::new();
    let src = dir.path().join("game.nup");
    std::fs::write(&src, NupSpec::new(&[("top", &[b'x'; 1500], false)]).build()).unwrap();
    let path = src.to_str().unwrap();
    for (limit, verified) in [
        ("1_500", true),
        (" +1499 ", false),
        ("-1", false),
        ("-1_500", false),
        ("0_1500", true),
        ("9223372036854775808", true),
    ] {
        let (code, out, err) = run(&["info", path, "--verify", "--verify-limit", limit]);
        assert_eq!((code, err.as_str()), (0, ""), "{limit}");
        assert_eq!(
            out.ends_with("  top: hash matches\n"),
            verified,
            "{limit}: {out}"
        );
    }
    for limit in ["1__500", "_1", "1_", "1.5", ""] {
        assert_eq!(
            run(&["info", path, "--verify-limit", limit]).0,
            2,
            "{limit}"
        );
    }
}

#[test]
fn an_option_may_be_abbreviated_as_with_argparse() {
    let dir = TempDir::new();
    let src = dir.path().join("game.nup");
    std::fs::write(&src, NupSpec::new(&[("top", b"tt", false)]).build()).unwrap();
    let (code, out, err) = run(&["info", src.to_str().unwrap(), "--verify", "--verify-l=1"]);
    assert_eq!((code, err.as_str()), (0, ""));
    assert!(
        out.ends_with("  skipped top (2 bytes, over --verify-limit)\n"),
        "{out}"
    );
    assert_eq!(run(&["info", src.to_str().unwrap(), "--ver"]).0, 2); // --verify or --verify-limit
}

#[test]
fn a_bad_command_line_exits_with_status_2() {
    let (code, out, err) = run(&["info"]);
    assert_eq!((code, out.as_str()), (2, ""));
    assert!(err.contains("FILE"), "{err}");
}
