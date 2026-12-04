//! The NSO reader, on synthetic executables. Ported from tests/test_nso.py.

use siicl_dump::nso::{self, NsoError};
use siicl_dump::testkit::NsoSpec;

fn text() -> Vec<u8> {
    (0..=255u8).collect::<Vec<_>>().repeat(64)
}

#[test]
fn test_reads_segments() {
    let text = text();
    for compress in [true, false] {
        let raw = NsoSpec {
            rodata: b"rodata!",
            data: b"data!!",
            compress,
            ..NsoSpec::new(&text)
        }
        .build();
        let exe = nso::parse(&raw).unwrap();
        assert_eq!(exe.segment_data("text").unwrap(), text);
        assert_eq!(exe.segment_data("rodata").unwrap(), b"rodata!");
        assert_eq!(exe.segment_data("data").unwrap(), b"data!!");
        assert_eq!(exe.segment("text").compressed, compress);
        assert_eq!(exe.segment("rodata").memory_offset, 0x4000);
        assert_eq!(exe.module_id, [0x11; 32]);
    }
}

#[test]
fn test_reads_zbic_segments() {
    let text = text();
    let rodata: Vec<u8> = (0..200_000u32)
        .step_by(3)
        .flat_map(u32::to_le_bytes)
        .collect();
    let data = b"data!!".repeat(100);
    let raw = NsoSpec {
        rodata: &rodata,
        data: &data,
        zbic: true,
        ..NsoSpec::new(&text)
    }
    .build();
    let exe = nso::parse(&raw).unwrap();
    let at = exe.segment("text").file_offset as usize;
    assert_eq!(&exe.raw[at..at + 4], b"ZBIC");
    assert_eq!(exe.segment_data("text").unwrap(), text);
    assert_eq!(exe.segment_data("rodata").unwrap(), rodata);
    assert_eq!(exe.segment_data("data").unwrap(), data);
}

#[test]
fn test_rejects_damaged_zbic_segment() {
    let text = text();
    let mut raw = NsoSpec {
        zbic: true,
        ..NsoSpec::new(&text)
    }
    .build();
    raw[0x100 + 20] ^= 0xFF;
    let err = nso::parse(&raw).unwrap().segment_data("text").unwrap_err();
    assert!(err.to_string().contains("text"), "{err}");
}

#[test]
fn test_rejects_zbic_segment_larger_than_its_header_says() {
    let text = vec![0u8; 1 << 20];
    let mut raw = NsoSpec {
        zbic: true,
        ..NsoSpec::new(&text)
    }
    .build();
    raw[0x18..0x1C].copy_from_slice(&0x1000u32.to_le_bytes()); // the text segment's size
    let err = nso::parse(&raw).unwrap().segment_data("text").unwrap_err();
    assert_eq!(
        err.to_string(),
        "text segment: ZBIC data decodes to more than 4096 bytes"
    );
}

#[test]
fn test_rejects_segment_whose_hash_does_not_match() {
    let text = text();
    let mut raw = NsoSpec {
        compress: false,
        ..NsoSpec::new(&text)
    }
    .build();
    raw[0x100] ^= 0xFF;
    let err = nso::parse(&raw).unwrap().segment_data("text").unwrap_err();
    assert_eq!(
        err.to_string(),
        "text segment does not match its SHA-256 hash"
    );
}

#[test]
fn test_rejects_other_files() {
    let mut raw = b"NRO0".to_vec();
    raw.resize(0x104, 0);
    let err = nso::parse(&raw).unwrap_err();
    assert_eq!(
        err,
        NsoError::Format("not an NSO executable (magic is not 'NSO0')".into())
    );
}

#[test]
fn a_segment_that_runs_past_the_file_or_decodes_short_is_refused() {
    let text = text();
    let raw = NsoSpec::new(&text).build();
    let short = &raw[..raw.len() - 1];
    let err = nso::parse(short).unwrap().segment_data("data").unwrap_err();
    assert_eq!(
        err.to_string(),
        "data segment runs past the end of the file"
    );
    // An LZ4 segment keeps the LZ4 reader's message.
    let mut raw = raw;
    raw[0x38..0x3C].copy_from_slice(&5u32.to_le_bytes()); // the data segment's size
    let err = nso::parse(&raw).unwrap().segment_data("data").unwrap_err();
    assert!(matches!(err, NsoError::Lz4(_)), "{err:?}");
}
