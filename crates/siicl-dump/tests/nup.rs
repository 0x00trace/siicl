//! The NUP reader, on synthetic containers. Ported from tests/test_nup.py.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::{Path, PathBuf};

use siicl_dump::nup::{self, NupError, NupReader};
use siicl_dump::testkit::{
    FileSpec, NupSpec, TITLE_ID, get_u32, get_u64, put_u32, put_u64, rehash_toc,
};
use siicl_host::testkit::TempDir;

/// The global allocator, counting the peak of bytes the tracing thread allocates, as Python's
/// tracemalloc does. Other tests, which run on other threads at the same time, aren't counted.
struct Tracing;

thread_local! {
    static TRACING: Cell<bool> = const { Cell::new(false) };
    static CURRENT: Cell<usize> = const { Cell::new(0) };
    static PEAK: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Tracing {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACING.with(Cell::get) {
            let now = CURRENT.with(|c| c.get()) + layout.size();
            CURRENT.with(|c| c.set(now));
            PEAK.with(|p| p.set(p.get().max(now)));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if TRACING.with(Cell::get) {
            CURRENT.with(|c| c.set(c.get().saturating_sub(layout.size())));
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Tracing = Tracing;

/// The peak of bytes this thread allocates while `f` runs.
fn peak_of<T>(f: impl FnOnce() -> T) -> (T, usize) {
    CURRENT.with(|c| c.set(0));
    PEAK.with(|p| p.set(0));
    TRACING.with(|t| t.set(true));
    let out = f();
    TRACING.with(|t| t.set(false));
    (out, PEAK.with(Cell::get))
}

const FILES: &[FileSpec] = &[
    ("exefs/main", &[], true), // filled in by files()
    ("exefs/main.npdm", b"META....", true),
    ("romfs/data.bin", &[], false),
];

fn main_code() -> Vec<u8> {
    b"main code ".repeat(100)
}

fn data_bin() -> Vec<u8> {
    b"\x00\x01\x02".repeat(50)
}

/// FILES with their data.
fn with_files<T>(f: impl FnOnce(&[FileSpec]) -> T) -> T {
    let (main, data) = (main_code(), data_bin());
    f(&[
        ("exefs/main", &main, true),
        FILES[1],
        ("romfs/data.bin", &data, false),
    ])
}

fn write(dir: &TempDir, name: &str, raw: &[u8]) -> PathBuf {
    let path = dir.path().join(name);
    std::fs::write(&path, raw).unwrap();
    path
}

fn sample(dir: &TempDir) -> PathBuf {
    let raw = with_files(|files| {
        NupSpec {
            metadata: &[(1, b"META"), (5, b"Name")],
            ..NupSpec::new(files)
        }
        .build()
    });
    write(dir, "sample.nup", &raw)
}

fn open_err(path: &Path) -> String {
    match NupReader::open(path) {
        Ok(_) => panic!("{} opened", path.display()),
        Err(err) => err.to_string(),
    }
}

fn paths(files: &[nup::NupFile]) -> Vec<&str> {
    files.iter().map(|f| f.path.as_str()).collect()
}

#[test]
fn test_lists_files_with_directory_paths() {
    let dir = TempDir::new();
    let r = NupReader::open(sample(&dir)).unwrap();
    assert_eq!(
        paths(r.files()),
        ["exefs/main", "exefs/main.npdm", "romfs/data.bin"]
    );
    assert_eq!(r.info.title_id, TITLE_ID);
    assert_eq!(r.info.version, 1);
    assert_eq!(
        r.find("romfs/data.bin").unwrap().compression,
        nup::COMPRESSION_NONE
    );
}

#[test]
fn test_reads_and_verifies_each_file() {
    let dir = TempDir::new();
    let mut r = NupReader::open(sample(&dir)).unwrap();
    with_files(|files| {
        for &(path, data, _) in files {
            let entry = r.find(path).unwrap().clone();
            assert_eq!(r.read(&entry, nup::DEFAULT_MAX_READ).unwrap(), data);
            r.verify(&entry, nup::DEFAULT_MAX_READ).unwrap();
        }
    });
}

#[test]
fn test_reads_metadata_records() {
    let dir = TempDir::new();
    let mut r = NupReader::open(sample(&dir)).unwrap();
    let records: Vec<(u32, Vec<u8>)> = r
        .metadata()
        .unwrap()
        .into_iter()
        .map(|m| (m.kind, m.data))
        .collect();
    assert_eq!(records, [(1, b"META".to_vec()), (5, b"Name".to_vec())]);
}

#[test]
fn test_rejects_damaged_table_of_contents() {
    let dir = TempDir::new();
    let mut raw = with_files(|files| NupSpec::new(files).build());
    raw[0x80 + 0x30] ^= 0xFF; // title ID byte; the TOC hash no longer matches
    assert!(open_err(&write(&dir, "bad.nup", &raw)).contains("SHA-256"));
}

#[test]
fn test_rejects_file_whose_hash_does_not_match() {
    let dir = TempDir::new();
    let mut raw = with_files(|files| NupSpec::new(files).build());
    let offset = NupReader::open(write(&dir, "bad.nup", &raw))
        .unwrap()
        .find("romfs/data.bin")
        .unwrap()
        .offset;
    raw[offset as usize] ^= 0xFF;
    let mut r = NupReader::open(write(&dir, "bad.nup", &raw)).unwrap();
    let entry = r.find("romfs/data.bin").unwrap().clone();
    assert!(
        r.read(&entry, nup::DEFAULT_MAX_READ)
            .unwrap_err()
            .to_string()
            .contains("SHA-256")
    );
    assert!(
        r.verify(&entry, nup::DEFAULT_MAX_READ)
            .unwrap_err()
            .to_string()
            .contains("SHA-256")
    );
}

#[test]
fn test_refuses_reads_over_the_limit() {
    let dir = TempDir::new();
    let mut r = NupReader::open(sample(&dir)).unwrap();
    let entry = r.find("exefs/main").unwrap().clone();
    assert!(
        r.read(&entry, 10)
            .unwrap_err()
            .to_string()
            .contains("read limit")
    );
}

#[test]
fn test_rejects_other_files() {
    let dir = TempDir::new();
    let mut raw = b"PFS0".to_vec();
    raw.extend([0; 200]);
    assert!(open_err(&write(&dir, "x.nup", &raw)).contains("not a NUP"));
}

const BASE: &[FileSpec] = &[
    ("stray", b"left by the dumping host", false),
    ("exefs/main", &[], true), // "old code " * 50
    ("exefs/main.npdm", b"META old", true),
    ("romfs/data.bin", b"old data", false),
    ("romfs/removed.bin", b"only in the game as released", false),
];
const UPDATE: &[FileSpec] = &[
    ("exefs/main", &[], true), // "new code " * 60
    ("exefs/main.npdm", b"META new", true),
    ("romfs/data.bin", b"new data", false),
    ("romfs/sub/added.bin", b"only in the update", false),
];

/// BASE and UPDATE with their code filled in.
fn with_contents<T>(f: impl FnOnce(&[FileSpec], &[FileSpec]) -> T) -> T {
    let (old, new) = (b"old code ".repeat(50), b"new code ".repeat(60));
    let mut base = BASE.to_vec();
    base[1].1 = &old;
    let mut update = UPDATE.to_vec();
    update[0].1 = &new;
    f(&base, &update)
}

#[test]
fn test_a_container_with_an_update_runs_the_update() {
    let dir = TempDir::new();
    with_contents(|base, update| {
        let updates = [(
            0x0400_0000_0000_1800,
            0x20000,
            update,
            &[(1, &b"META new"[..]), (8, &b"Name"[..])][..],
        )];
        let raw = NupSpec {
            version: 0,
            kind: 0,
            metadata: &[(1, b"META old")],
            updates: &updates,
            ..NupSpec::new(base)
        }
        .build();
        let mut r = NupReader::open(write(&dir, "updated.nup", &raw)).unwrap();
        let [first, second] = &r.info.contents[..] else {
            panic!("two contents")
        };
        assert_eq!(
            (first.program_id, first.version, first.kind),
            (TITLE_ID, 0, 0)
        );
        assert_eq!(
            (second.program_id, second.version, second.kind),
            (0x0400_0000_0000_1800, 0x20000, 1)
        );
        assert_eq!(
            paths(&first.files),
            base.iter().map(|f| f.0).collect::<Vec<_>>()
        );
        assert_eq!(r.info.current_index(), 1);
        assert_eq!(r.info.title_id, TITLE_ID);
        assert_eq!(
            paths(r.files()),
            update.iter().map(|f| f.0).collect::<Vec<_>>()
        );
        for &(path, data, _) in update {
            let entry = r.find(path).unwrap().clone();
            assert_eq!(r.read(&entry, nup::DEFAULT_MAX_READ).unwrap(), data);
        }
        let records: Vec<(u32, Vec<u8>)> = r
            .metadata()
            .unwrap()
            .into_iter()
            .map(|m| (m.kind, m.data))
            .collect();
        assert_eq!(records, [(1, b"META new".to_vec()), (8, b"Name".to_vec())]);
    });
}

#[test]
fn test_the_newest_content_runs_whatever_its_place() {
    let dir = TempDir::new();
    with_contents(|base, update| {
        let updates = [(TITLE_ID, 0x10000, base, &[][..])];
        let raw = NupSpec {
            version: 0x20000,
            updates: &updates,
            ..NupSpec::new(update)
        }
        .build();
        let mut r = NupReader::open(write(&dir, "updated.nup", &raw)).unwrap();
        assert_eq!(r.info.current_index(), 0);
        let entry = r.find("exefs/main").unwrap().clone();
        assert_eq!(
            r.read(&entry, nup::DEFAULT_MAX_READ).unwrap(),
            b"new code ".repeat(60)
        );
    });
}

/// BASE with UPDATE after it, the game at `version`.
fn two_contents(version: u32) -> Vec<u8> {
    with_contents(|base, update| {
        let updates = [(0x0400_0000_0000_1800, 0x20000, update, &[][..])];
        NupSpec {
            version,
            updates: &updates,
            ..NupSpec::new(base)
        }
        .build()
    })
}

#[test]
fn test_rejects_a_content_whose_root_does_not_exist() {
    let dir = TempDir::new();
    let mut raw = two_contents(0x20000);
    put_u32(&mut raw, 0x80 + 0x70 + 0x08, 999); // the second content's root directory
    rehash_toc(&mut raw);
    assert!(open_err(&write(&dir, "bad.nup", &raw)).contains("directory that does not exist"));
}

#[test]
fn test_rejects_contents_whose_roots_are_swapped() {
    let dir = TempDir::new();
    let mut raw = two_contents(0);
    let (first, second) = (get_u32(&raw, 0x80 + 0x38), get_u32(&raw, 0x80 + 0x78));
    put_u32(&mut raw, 0x80 + 0x38, second); // the game's record names the update's tree
    put_u32(&mut raw, 0x80 + 0x78, first); // and the update's the game's
    rehash_toc(&mut raw);
    assert!(open_err(&write(&dir, "bad.nup", &raw)).contains("not in its tree"));
}

#[test]
fn test_rejects_a_directory_in_two_contents() {
    let dir = TempDir::new();
    let mut raw = two_contents(0x20000);
    put_u32(&mut raw, 0x80 + 0x70 + 0x08, 0); // the second content's root is the first's
    rehash_toc(&mut raw);
    assert!(open_err(&write(&dir, "bad.nup", &raw)).contains("two contents"));
}

#[test]
fn test_rejects_a_file_entry_that_no_directory_holds() {
    let dir = TempDir::new();
    let mut raw = with_files(|files| NupSpec::new(files).build());
    put_u32(&mut raw, 0x80 + 0x70 + 2 * 0x18 + 0x0C, 0); // the romfs directory loses its file
    rehash_toc(&mut raw);
    assert!(open_err(&write(&dir, "bad.nup", &raw)).contains("no content's tree"));
}

#[test]
fn test_rejects_a_file_entry_in_two_places() {
    let dir = TempDir::new();
    let mut raw = with_files(|files| NupSpec::new(files).build());
    let nodes_off = 0x80 + 0x70 + 3 * 0x18 + FILES.len() * 0x50;
    put_u32(&mut raw, nodes_off + 4 * 4, 4); // romfs holds main.npdm again, and not data.bin
    rehash_toc(&mut raw);
    assert!(open_err(&write(&dir, "bad.nup", &raw)).contains("two places"));
}

#[test]
fn test_reads_an_empty_directory_whatever_its_first_child() {
    let dir = TempDir::new();
    let mut raw = with_files(|files| NupSpec::new(files).build());
    let (exefs, romfs) = (0x80 + 0x70 + 0x18, 0x80 + 0x70 + 2 * 0x18);
    put_u32(&mut raw, exefs + 0x0C, 3); // exefs takes romfs's file as its third child
    put_u32(&mut raw, romfs + 0x08, 0xFFFF_FFFF); // romfs is empty, its first child unused
    put_u32(&mut raw, romfs + 0x0C, 0);
    rehash_toc(&mut raw);
    let r = NupReader::open(write(&dir, "empty.nup", &raw)).unwrap();
    assert_eq!(
        paths(r.files()),
        ["exefs/main", "exefs/main.npdm", "exefs/data.bin"]
    );
}

#[test]
fn test_rejects_a_gap_after_the_child_list() {
    let dir = TempDir::new();
    let raw = widen_child_list(&with_files(|files| NupSpec::new(files).build()), 4);
    assert!(open_err(&write(&dir, "gap.nup", &raw)).contains("child list does not end"));
}

#[test]
fn test_refuses_a_repeated_directory_before_building_its_paths() {
    let dir = TempDir::new();
    let names: Vec<String> = (0..400).map(|i| format!("romfs/{i}")).collect();
    let long = format!("{}/f", "d".repeat(100_000));
    let mut files: Vec<FileSpec> = names
        .iter()
        .map(|n| (n.as_str(), &b""[..], false))
        .collect();
    files.push((&long, b"", false));
    let mut raw = NupSpec::new(&files).build();
    let nodes_off = 0x80 + 0x30 + 0x40 + 3 * 0x18 + 401 * 0x50;
    for i in 0..400 {
        // every child of romfs is the directory with the long name, record 2
        put_u32(&mut raw, nodes_off + 4 * (2 + i), 2);
    }
    rehash_toc(&mut raw);
    let path = write(&dir, "bad.nup", &raw);
    let (err, peak) = peak_of(|| open_err(&path));
    assert!(err.contains("directory"), "{err}");
    assert!(peak < 8 << 20, "{peak}");
}

#[test]
fn test_builds_a_directory_path_only_when_it_visits_the_directory() {
    let dir = TempDir::new();
    let long = "d".repeat(100_000);
    let names: Vec<String> = (0..400).map(|i| format!("{long}/c{i}/f")).collect();
    let files: Vec<FileSpec> = names
        .iter()
        .map(|n| (n.as_str(), &b""[..], false))
        .collect();
    let mut raw = NupSpec::new(&files).build();
    for i in 0..400 {
        // records 2 to 401 are the long directory's children: empty them
        put_u32(&mut raw, 0x80 + 0x70 + (2 + i) * 0x18 + 0x0C, 0);
    }
    rehash_toc(&mut raw);
    let path = write(&dir, "bad.nup", &raw);
    let (err, peak) = peak_of(|| open_err(&path));
    assert!(err.contains("no content's tree"), "{err}");
    assert!(peak < 8 << 20, "{peak}");
}

#[test]
fn test_declares_its_own_size() {
    let dir = TempDir::new();
    let raw = NupSpec::new(&[("romfs/one", b"1", false)]).build();
    let path = write(&dir, "small.nup", &raw);
    let r = NupReader::open(&path).unwrap();
    assert_eq!(r.info.file_size, std::fs::metadata(&path).unwrap().len());
}

#[test]
fn a_range_past_the_end_of_the_address_space_is_refused() {
    let dir = TempDir::new();
    let raw = with_files(|files| NupSpec::new(files).build());
    let mut r = NupReader::open(write(&dir, "x.nup", &raw)).unwrap();
    let mut entry = r.find("romfs/data.bin").unwrap().clone();
    entry.offset = u64::MAX - 1;
    assert!(r.read_range(&entry, 2, 3).is_err());
}

#[test]
fn verifying_a_file_does_not_hold_it_in_memory() {
    let dir = TempDir::new();
    let big = vec![7u8; 24 << 20];
    let raw = NupSpec::new(&[("romfs/big.bin", &big, false)]).build();
    let mut r = NupReader::open(write(&dir, "big.nup", &raw)).unwrap();
    let entry = r.find("romfs/big.bin").unwrap().clone();
    let (result, peak) = peak_of(|| r.verify(&entry, nup::DEFAULT_MAX_READ));
    result.unwrap();
    assert!(peak < 8 << 20, "{peak}");
}

#[test]
fn a_range_stops_at_the_end_of_what_the_file_stores() {
    let dir = TempDir::new();
    let mut raw = NupSpec::new(&[
        ("romfs/a", &[b'a'; 16], false),
        ("romfs/b", &[b'b'; 16], false),
    ])
    .build();
    let files_off = 0x80 + 0x70 + 2 * 0x18;
    put_u64(&mut raw, files_off + 0x08, 32); // a says it holds 32 bytes, but stores 16
    rehash_toc(&mut raw);
    let mut r = NupReader::open(write(&dir, "x.nup", &raw)).unwrap();
    let entry = r.find("romfs/a").unwrap().clone();
    assert_eq!(r.read_range(&entry, 8, 16).unwrap(), [b'a'; 8]);
    assert_eq!(r.read_range(&entry, 16, 16).unwrap(), b"");
}

#[test]
fn a_damaged_zstd_file_says_so() {
    let dir = TempDir::new();
    let mut raw = with_files(|files| NupSpec::new(files).build());
    let entry = NupReader::open(write(&dir, "bad.nup", &raw))
        .unwrap()
        .find("exefs/main")
        .unwrap()
        .clone();
    raw[entry.offset as usize..(entry.offset + entry.stored_size) as usize].fill(0xAA);
    let mut r = NupReader::open(write(&dir, "bad.nup", &raw)).unwrap();
    let err = r.verify(&entry, nup::DEFAULT_MAX_READ).unwrap_err();
    assert!(matches!(err, NupError::Format(_)));
    assert!(
        err.to_string()
            .starts_with("exefs/main: zstd data is damaged"),
        "{err}"
    );
}

/// The container with `extra` zero bytes between the child list and the string table.
fn widen_child_list(raw: &[u8], extra: usize) -> Vec<u8> {
    let toc_size = get_u64(raw, 0x10) as usize;
    let mut toc = raw[0x80..0x80 + toc_size].to_vec();
    let (contents, dirs) = (get_u32(&toc, 0x04) as usize, get_u32(&toc, 0x08) as usize);
    let files = get_u64(&toc, 0x10) as usize;
    let str_off = get_u64(&toc, 0x18) as usize;
    toc.splice(str_off..str_off, std::iter::repeat_n(0, extra));
    toc.resize(toc.len().next_multiple_of(16), 0);
    let delta = (toc.len() - toc_size) as u64;
    put_u64(&mut toc, 0x18, (str_off + extra) as u64);
    for i in 0..contents {
        let o = 0x30 + i * 0x40 + 0x20;
        let meta = get_u64(&toc, o);
        if meta != 0 {
            put_u64(&mut toc, o, meta + delta);
        }
    }
    let files_off = 0x30 + contents * 0x40 + dirs * 0x18;
    for i in 0..files {
        let o = files_off + i * 0x50 + 0x10;
        let value = get_u64(&toc, o);
        put_u64(&mut toc, o, value + delta);
    }
    let mut out = raw[..0x80].to_vec();
    put_u64(&mut out, 0x10, toc.len() as u64);
    let (data_off, total) = (get_u64(&out, 0x38), get_u64(&out, 0x40));
    put_u64(&mut out, 0x38, data_off + delta);
    put_u64(&mut out, 0x40, total + delta);
    out.extend_from_slice(&toc);
    out.extend_from_slice(&raw[0x80 + toc_size..]);
    rehash_toc(&mut out);
    out
}
