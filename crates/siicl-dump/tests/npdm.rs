//! The NPDM reader, on synthetic descriptors. Ported from tests/test_npdm.py.

use std::collections::BTreeSet;

use siicl_dump::npdm::{self, NpdmError};
use siicl_dump::testkit::NpdmSpec;

#[test]
fn test_parses_header_and_kernel_capabilities() {
    let raw = NpdmSpec {
        svcs: &[0x01, 0x21, 0x2F, 0x80, 0x88],
        ..NpdmSpec::default()
    }
    .build();
    let n = npdm::parse(&raw).unwrap();
    assert_eq!(n.name, "Application");
    assert!(n.is_64bit());
    assert_eq!(n.address_space(), "64-bit, 39-bit address space");
    assert_eq!(n.main_thread_priority, 44);
    assert_eq!(n.main_thread_stack_size, 0x10_0000);
    assert_eq!(n.program_id, 0x0400_0000_0000_1000);
    let c = &n.caps;
    assert_eq!(c.svcs, BTreeSet::from([0x01, 0x21, 0x2F, 0x80, 0x88]));
    assert_eq!(
        (
            c.highest_priority,
            c.lowest_priority,
            c.min_core,
            c.max_core
        ),
        (Some(24), Some(59), Some(0), Some(3))
    );
    assert_eq!(c.kernel_version, Some((20, 5)));
    assert_eq!(c.handle_table_size, Some(1023));
    assert_eq!(c.program_type, Some(6));
    assert_eq!(c.misc_flags, Some(1));
    assert_eq!(n.fs_permissions, Some(0x8000_0000_0000_0001));
    let counts: Vec<(&str, u32)> = c
        .descriptor_counts
        .iter()
        .map(|(l, n)| (l.as_str(), *n))
        .collect();
    assert_eq!(
        counts,
        [
            ("ThreadInfo", 1),
            ("EnableSystemCalls", 3),
            ("MiscParams", 1),
            ("KernelVersion", 1),
            ("HandleTableSize", 1),
            ("MiscFlags", 1)
        ]
    );
}

#[test]
fn test_parses_service_access() {
    let raw = NpdmSpec {
        services: &[("fsp-srv", false), ("vi:m", false), ("my:srv", true)],
        ..NpdmSpec::default()
    }
    .build();
    let n = npdm::parse(&raw).unwrap();
    let got: Vec<(&str, bool)> = n
        .services
        .iter()
        .map(|s| (s.name.as_str(), s.server))
        .collect();
    assert_eq!(got, [("fsp-srv", false), ("vi:m", false), ("my:srv", true)]);
}

#[test]
fn test_parses_acid_capabilities_separately() {
    let raw = NpdmSpec {
        svcs: &[0x01],
        acid_svcs: Some(&[0x01, 0x7F]),
        ..NpdmSpec::default()
    }
    .build();
    let n = npdm::parse(&raw).unwrap();
    assert_eq!(n.caps.svcs, BTreeSet::from([0x01]));
    assert_eq!(n.acid_caps.unwrap().svcs, BTreeSet::from([0x01, 0x7F]));
}

#[test]
fn test_trailing_ones() {
    for (value, kind) in [
        (0b0111, 3),
        (0b01111, 4),
        (0xFFFF, 16),
        (0, 0),
        (0xFFFF_FFFF, 32),
    ] {
        assert_eq!(npdm::trailing_ones(value), kind, "{value:#x}");
    }
}

#[test]
fn test_rejects_other_files() {
    let mut raw = b"NSO0".to_vec();
    raw.resize(0x104, 0);
    assert_eq!(
        npdm::parse(&raw).unwrap_err(),
        NpdmError("not an NPDM (magic is not 'META')".into())
    );
}

#[test]
fn a_truncated_npdm_is_refused_as_python_struct_words_it() {
    assert_eq!(
        npdm::parse(b"META").unwrap_err().to_string(),
        "truncated NPDM: unpack_from requires a buffer of at least 128 bytes for unpacking 16 \
         bytes at offset 112 (actual buffer size is 4)"
    );
    // An ACI0 section too short for its program ID.
    let mut raw = NpdmSpec::default().build();
    raw[0x74..0x78].copy_from_slice(&12u32.to_le_bytes());
    assert_eq!(
        npdm::parse(&raw).unwrap_err().to_string(),
        "truncated NPDM: unpack_from requires a buffer of at least 24 bytes for unpacking 8 bytes \
         at offset 16 (actual buffer size is 12)"
    );
    raw[0x74..0x78].copy_from_slice(&0x10_0000u32.to_le_bytes());
    assert_eq!(
        npdm::parse(&raw).unwrap_err().to_string(),
        "ACI0 runs past the end of the NPDM"
    );
}

#[test]
fn names_and_services_decode_as_python_replaces_bad_bytes() {
    let mut raw = NpdmSpec {
        services: &[("ab", false)],
        ..NpdmSpec::default()
    }
    .build();
    raw[0x20..0x24].copy_from_slice(b"A\xffB\0");
    let sac = 0x80 + 0x40 + 28 + 1; // the service name, after its control byte
    raw[sac] = 0xC3;
    let n = npdm::parse(&raw).unwrap();
    assert_eq!(n.name, "A\u{FFFD}B");
    assert_eq!(n.services[0].name, "\u{FFFD}b");
}
