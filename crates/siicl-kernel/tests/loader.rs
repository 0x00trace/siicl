//! Tests for the guest address space and the module loader, on synthetic NSO files (a port of
//! tests/test_loader.py).

use std::collections::BTreeMap;

use siicl_cpu::{EXECUTE, READ, WRITE};
use siicl_dump::testkit::{NsoSpec, put_u32};
use siicl_kernel::addrspace::{AddressSpace, LAYOUT_39BIT, MemoryState, Range, Update};
use siicl_kernel::loader;

const BASE: u64 = LAYOUT_39BIT.code.start;

fn new_space() -> AddressSpace {
    AddressSpace::new(LAYOUT_39BIT).unwrap()
}

fn nso(text: &[u8], rodata: &[u8], data: &[u8], bss: u32) -> Vec<u8> {
    NsoSpec {
        rodata,
        data,
        bss,
        ..NsoSpec::new(text)
    }
    .build()
}

fn modules(list: Vec<(&str, Vec<u8>)>) -> BTreeMap<String, Vec<u8>> {
    list.into_iter()
        .map(|(name, raw)| (name.to_string(), raw))
        .collect()
}

fn load_error(mods: Vec<(&str, Vec<u8>)>) -> String {
    loader::load(&mut new_space(), &modules(mods), None)
        .unwrap_err()
        .to_string()
}

#[test]
fn test_places_modules_one_after_another_in_load_order() {
    let mods = modules(vec![
        ("sdk", nso(&[1; 0x10], b"r", b"d", 0x2000)),
        (
            "main",
            nso(&[2; 0x1800], &[b'r'; 0x1001], b"main data", 0x10),
        ),
        ("rtld", nso(&[3; 4], b"ro", b"data", 0)),
    ]);
    let mut space = new_space();
    let loaded = loader::load(&mut space, &mods, None).unwrap();
    let placed: Vec<(&str, u64, u64)> = loaded
        .iter()
        .map(|m| (m.name.as_str(), m.base - BASE, m.size))
        .collect();
    assert_eq!(
        placed,
        [
            ("rtld", 0, 0x3000),
            ("main", 0x3000, 0x5000),
            ("sdk", 0x8000, 0x5000)
        ]
    );
    let main = &loaded[1];
    assert_eq!(
        (
            main.text.start,
            main.rodata.start,
            main.data.start,
            main.data.size
        ),
        (BASE + 0x3000, BASE + 0x5000, BASE + 0x7000, 0x1000)
    );
    let blocks: Vec<(u64, u64, u32, MemoryState, &str)> = space.blocks()[3..6]
        .iter()
        .map(|b| (b.start - BASE, b.size, b.perm, b.state, b.name.as_str()))
        .collect();
    assert_eq!(
        blocks,
        [
            (
                0x3000,
                0x2000,
                READ | EXECUTE,
                MemoryState::Code,
                "main .text"
            ),
            (0x5000, 0x2000, READ, MemoryState::Code, "main .rodata"),
            (
                0x7000,
                0x1000,
                READ | WRITE,
                MemoryState::CodeData,
                "main .data"
            ),
        ]
    );
    assert_eq!(space.read(main.text.start, 0x1800).unwrap(), [2; 0x1800]);
    let mut data = b"main data".to_vec();
    data.resize(0x1000, 0);
    assert_eq!(space.read(main.data.start, 0x1000).unwrap(), data);
    let sdk = &loaded[2];
    let mut data = b"d".to_vec();
    data.resize(0x3000, 0);
    assert_eq!(
        space.read(sdk.data.start, sdk.data.size as usize).unwrap(),
        data
    );
}

#[test]
fn test_rejects_names_that_are_not_exefs_modules() {
    let err = load_error(vec![
        ("main", nso(&[0; 4], b"ro", b"data", 0x1000)),
        ("extra", nso(&[0; 4], b"ro", b"data", 0x1000)),
    ]);
    assert_eq!(err, "not an exefs module name: extra");
    let err = load_error(vec![("sdk", nso(&[0; 4], b"ro", b"data", 0x1000))]);
    assert_eq!(err, "no rtld or main module to start");
}

#[test]
fn test_rejects_a_segment_that_does_not_start_on_a_page() {
    let mut raw = NsoSpec {
        compress: false,
        ..NsoSpec::new(&[0; 4])
    }
    .build();
    put_u32(&mut raw, 0x24, 0x1010); // .rodata memory offset
    let err = load_error(vec![("main", raw)]);
    assert_eq!(err, "main: rodata starts at 0x1010, not on a page boundary");
}

#[test]
fn test_address_space_finds_free_ranges_and_refuses_overlaps() {
    let mut space = new_space();
    let region = Range::new(BASE, 0x10000);
    let a = space
        .map_free(region, 0x2000, READ, MemoryState::Normal, "a")
        .unwrap();
    space
        .map(BASE + 0x3000, 0x1000, READ, MemoryState::Normal, "b")
        .unwrap();
    assert_eq!(a.start, BASE);
    assert_eq!(space.find_free(region, 0x1000).unwrap(), BASE + 0x2000);
    assert_eq!(space.find_free(region, 0x2000).unwrap(), BASE + 0x4000);
    let err = space
        .map(BASE + 0x1000, 0x1000, READ, MemoryState::Normal, "")
        .unwrap_err();
    assert_eq!(
        err.0,
        "0x8001000+0x1000 overlaps memory that is already mapped"
    );
    let err = space
        .map(0x1000, 0x1000, READ, MemoryState::Normal, "")
        .unwrap_err();
    assert_eq!(err.0, "0x1000+0x1000 is outside the address space");
    let err = space.find_free(region, 0x20000).unwrap_err();
    assert_eq!(err.0, "no 0x20000 bytes free in 0x8000000+0x10000");
}

#[test]
fn test_query_returns_the_block_or_the_free_gap_around_an_address() {
    let mut space = new_space();
    space
        .map(BASE, 0x1000, READ, MemoryState::Normal, "a")
        .unwrap();
    space
        .map(BASE + 0x3000, 0x1000, READ | WRITE, MemoryState::Stack, "b")
        .unwrap();
    assert_eq!(space.query(BASE + 0x10).name, "a");
    let gap = space.query(BASE + 0x2000);
    assert_eq!(
        (gap.start, gap.size, gap.state, gap.perm),
        (BASE + 0x1000, 0x2000, MemoryState::Free, 0)
    );
    assert_eq!((space.query(0).start, space.query(0).end()), (0, BASE));
    let space_end = LAYOUT_39BIT.space.end();
    assert_eq!(space.query(BASE + 0x5000).end(), space_end);
    let beyond = space.query(space_end + 0x1000);
    assert_eq!(
        (
            beyond.start,
            u128::from(beyond.start) + u128::from(beyond.size),
            beyond.state
        ),
        (space_end, 1 << 64, MemoryState::Inaccessible)
    );
}

#[test]
fn test_query_merges_neighbours_that_look_the_same() {
    let mut space = new_space();
    space
        .map(BASE, 0x1000, READ | WRITE, MemoryState::Normal, "heap")
        .unwrap();
    space
        .map(
            BASE + 0x1000,
            0x2000,
            READ | WRITE,
            MemoryState::Normal,
            "heap",
        )
        .unwrap();
    space
        .map(BASE + 0x3000, 0x1000, READ, MemoryState::Normal, "heap")
        .unwrap();
    let merged = space.query(BASE + 0x1800);
    assert_eq!((merged.start, merged.size), (BASE, 0x3000));
}

#[test]
fn test_update_and_unmap_split_blocks_and_keep_their_memory() {
    let mut space = new_space();
    space
        .map(BASE, 0x4000, READ | WRITE, MemoryState::Normal, "heap")
        .unwrap();
    space.write(BASE + 0x3000, b"kept").unwrap();
    let read_only = Update {
        perm: Some(READ),
        ..Update::default()
    };
    space.update(BASE + 0x1000, 0x1000, read_only).unwrap();
    let blocks: Vec<(u64, u64, u32)> = space
        .blocks()
        .iter()
        .map(|b| (b.start - BASE, b.size, b.perm))
        .collect();
    assert_eq!(
        blocks,
        [
            (0, 0x1000, READ | WRITE),
            (0x1000, 0x1000, READ),
            (0x2000, 0x2000, READ | WRITE)
        ]
    );
    space.unmap(BASE + 0x2000, 0x1000).unwrap();
    assert_eq!(space.read(BASE + 0x3000, 4).unwrap(), b"kept");
    assert_eq!(
        space.free_ranges(BASE, 0x4000),
        [Range::new(BASE + 0x2000, 0x1000)]
    );
    let err = space.range(BASE, 0x4000).unwrap_err();
    assert_eq!(err.0, "0x8000000+0x4000 is not mapped all the way through");
}

#[test]
fn test_two_ranges_can_share_memory() {
    let mut space = new_space();
    let heap = space
        .map(BASE, 0x2000, READ | WRITE, MemoryState::Normal, "heap")
        .unwrap();
    let memory = heap.memory.clone().unwrap();
    space
        .map_memory(
            BASE + 0x10000,
            0x1000,
            READ | WRITE,
            MemoryState::Stack,
            "alias",
            (memory, 0x1000),
        )
        .unwrap();
    space.write(BASE + 0x1008, b"shared").unwrap();
    assert_eq!(space.read(BASE + 0x10008, 6).unwrap(), b"shared");
}

#[test]
fn ranges_the_game_names_past_the_last_address_are_refused_without_overflow() {
    let mut space = new_space();
    space
        .map(BASE, 0x2000, READ | WRITE, MemoryState::Normal, "heap")
        .unwrap();
    let top = u64::MAX - 0xFFF; // the last page
    assert!(space.range(top, 0x2000).is_err());
    assert!(space.is_free(top, 0x2000));
    assert_eq!(space.free_ranges(top, 0x2000), [Range::new(top, 0x2000)]);
    assert!(
        space
            .map(top, 0x2000, READ, MemoryState::Normal, "")
            .is_err()
    );
    assert!(
        space
            .update(BASE, u64::MAX - 0xFFF, Update::default())
            .is_err()
    );
    assert_eq!(space.blocks().len(), 1, "nothing split or mapped");
}

#[test]
fn a_base_near_the_last_address_is_refused_as_the_reference_refuses_it() {
    let mods = modules(vec![("rtld", nso(&[0; 4], b"ro", b"data", 0))]);
    let err = loader::load(&mut new_space(), &mods, Some(u64::MAX - 0xFFF)).unwrap_err();
    assert_eq!(
        err.to_string(),
        "0xfffffffffffff000+0x1000 is outside the address space"
    );
    // An empty .text, and a .rodata that the header places past 2**64.
    let mut raw = NsoSpec {
        compress: false,
        bss: 0,
        ..NsoSpec::new(&[])
    }
    .build();
    put_u32(&mut raw, 0x24, 0x1000); // .rodata memory offset
    put_u32(&mut raw, 0x34, 0x2000); // .data memory offset
    let err = loader::load(
        &mut new_space(),
        &modules(vec![("rtld", raw)]),
        Some(u64::MAX - 0xFFF),
    )
    .unwrap_err();
    assert_eq!(
        err.to_string(),
        "0x10000000000000000+0x1000 is outside the address space"
    );
}

#[test]
fn an_empty_segment_past_the_last_address_is_skipped_as_the_reference_skips_it() {
    // Empty .text and .rodata, the latter past 2**64, and a .data after it.
    let mut raw = NsoSpec {
        rodata: b"",
        data: b"data",
        compress: false,
        bss: 0,
        ..NsoSpec::new(&[])
    }
    .build();
    put_u32(&mut raw, 0x24, 0x1000); // .rodata memory offset
    put_u32(&mut raw, 0x34, 0x2000); // .data memory offset
    let mods = modules(vec![("rtld", raw)]);
    let err = loader::load(&mut new_space(), &mods, Some(u64::MAX - 0xFFF)).unwrap_err();
    assert_eq!(
        err.to_string(),
        "0x10000000000001000+0x1000 is outside the address space"
    );
}

#[test]
fn a_mapping_cannot_reach_past_the_end_of_its_memory() {
    let mut space = new_space();
    let heap = space
        .map(BASE, 0x2000, READ | WRITE, MemoryState::Normal, "heap")
        .unwrap();
    let memory = heap.memory.unwrap();
    let err = space
        .map_memory(
            BASE + 0x10000,
            0x2000,
            READ,
            MemoryState::Stack,
            "alias",
            (memory, 0x1000),
        )
        .unwrap_err();
    assert_eq!(
        err.0,
        "0x8010000+0x2000 runs past the end of its memory (0x1000 of 0x2000 bytes)"
    );
    assert!(space.is_free(BASE + 0x10000, 0x2000));
}

#[test]
fn query_of_a_merged_block_counts_its_host_address_from_the_block_asked_about() {
    // UnmapMemory compares host addresses this way to check that an alias still maps its source.
    let mut space = new_space();
    let a = space
        .map(BASE, 0x1000, READ | WRITE, MemoryState::Normal, "a")
        .unwrap();
    let b = space
        .map(
            BASE + 0x1000,
            0x1000,
            READ | WRITE,
            MemoryState::Normal,
            "b",
        )
        .unwrap();
    let merged = space.query(BASE + 0x1800);
    assert_eq!(
        (merged.start, merged.size, merged.name.as_str()),
        (BASE, 0x2000, "b")
    );
    assert_eq!(merged.host_address().wrapping_add(0x1000), b.host_address());
    assert_ne!(
        merged.host_address(),
        a.host_address(),
        "a different allocation"
    );
}
