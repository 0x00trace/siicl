//! Reading names from a module's dynamic symbol table, on a synthetic module. Ported from
//! tests/test_symbols.py.

use siicl_dump::symbols::{self, Symbol, SymbolTable};

fn put(image: &mut [u8], off: usize, bytes: &[u8]) {
    image[off..off + bytes.len()].copy_from_slice(bytes);
}

fn sym(name: u32, info: u8, shndx: u16, value: u64, size: u64) -> Vec<u8> {
    let mut b = name.to_le_bytes().to_vec();
    b.extend([info, 0]);
    b.extend(shndx.to_le_bytes());
    b.extend(value.to_le_bytes());
    b.extend(size.to_le_bytes());
    b
}

/// A module image with MOD0 at 0x100, .dynamic at 0x200, then DT_HASH, the symbols and the strings.
fn module() -> Vec<u8> {
    let mut image = vec![0u8; 0x1000];
    put(&mut image, 0, &0x1400_0000u32.to_le_bytes()); // b .
    put(&mut image, 4, &0x100u32.to_le_bytes()); // MOD0 offset
    put(&mut image, 0x100, b"MOD0");
    put(&mut image, 0x104, &0x100i32.to_le_bytes()); // .dynamic is 0x100 after MOD0
    for (i, (tag, value)) in [(4i64, 0x300u64), (6, 0x400), (5, 0x500), (10, 0x40), (0, 0)]
        .into_iter()
        .enumerate()
    {
        put(&mut image, 0x200 + 16 * i, &tag.to_le_bytes());
        put(&mut image, 0x208 + 16 * i, &value.to_le_bytes());
    }
    put(&mut image, 0x300, &1u32.to_le_bytes()); // one bucket,
    put(&mut image, 0x304, &3u32.to_le_bytes()); // three symbols
    put(&mut image, 0x500, b"\0_Z3fooi\0bar\0");
    put(&mut image, 0x418, &sym(1, 0x12, 1, 0x800, 0x20)); // _Z3fooi, a function
    put(&mut image, 0x430, &sym(9, 0x11, 0, 0x900, 0x8)); // bar, undefined: skipped
    image
}

#[test]
fn test_reads_defined_symbols_and_finds_the_one_holding_an_address() {
    let image = module();
    let base = 0x800_0000u64;
    let read = |a: u64, n: usize| {
        let at = usize::try_from(a.checked_sub(base)?).ok()?;
        image.get(at..at + n).map(<[u8]>::to_vec)
    };
    let found = symbols::module_symbols(read, base, &image[..8]).unwrap();
    let want = Symbol {
        address: base + 0x800,
        size: 0x20,
        name: "_Z3fooi".into(),
    };
    assert_eq!(found, std::slice::from_ref(&want));
    let table = SymbolTable::new(found);
    assert_eq!(table.lookup(base + 0x810), Some((&want, 0x10)));
    assert_eq!(table.lookup(base + 0x820), None);
    assert_eq!(table.lookup(base + 0x7FF), None);
}

#[test]
fn test_demangles_names_when_cxxfilt_is_installed() {
    let out = symbols::demangle(&["_Z3fooi".to_string()]);
    let want = if symbols::cxxfilt().is_some() {
        "foo(int)"
    } else {
        "_Z3fooi"
    };
    assert_eq!(out, [want]);
}

#[test]
fn a_module_whose_memory_cannot_be_read_is_skipped() {
    let image = module();
    let base = 0x800_0000u64;
    // The symbol table is cut off.
    let read = |a: u64, n: usize| {
        let at = usize::try_from(a.checked_sub(base)?).ok()?;
        image.get(at..(at + n).min(0x420)).map(<[u8]>::to_vec)
    };
    assert_eq!(symbols::module_symbols(read, base, &image[..8]), None);
    // A module with no MOD0 has no symbols.
    let mut other = image.clone();
    other[0x100] = b'X';
    let read = |a: u64, n: usize| {
        let at = usize::try_from(a.checked_sub(base)?).ok()?;
        other.get(at..at + n).map(<[u8]>::to_vec)
    };
    assert_eq!(
        symbols::module_symbols(read, base, &other[..8]),
        Some(vec![])
    );
}

#[test]
fn a_name_with_no_terminator_loses_its_last_byte_as_in_python() {
    let mut image = module();
    put(&mut image, 0x500, b"\0_Z3fooi\0bar\0");
    put(&mut image, 0x238, &8u64.to_le_bytes()); // DT_STRSZ: the strings up to "_Z3fooi"
    let base = 0x800_0000u64;
    let read = |a: u64, n: usize| {
        let at = usize::try_from(a.checked_sub(base)?).ok()?;
        image.get(at..at + n).map(<[u8]>::to_vec)
    };
    let found = symbols::module_symbols(read, base, &image[..8]).unwrap();
    assert_eq!(found[0].name, "_Z3foo");
}

#[test]
fn symbols_past_2_64_take_no_address_as_in_python() {
    let mut image = module();
    let base = 0x800_0000u64;
    // bar defined, at a value that passes 2**64 from the module's base.
    put(
        &mut image,
        0x430,
        &sym(9, 0x11, 1, 0xFFFF_FFFF_FF00_0000, 0x8),
    );
    let read = |a: u64, n: usize| {
        let at = usize::try_from(a.checked_sub(base)?).ok()?;
        image.get(at..at + n).map(<[u8]>::to_vec)
    };
    let found = symbols::module_symbols(read, base, &image[..8]).unwrap();
    let names: Vec<&str> = found.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["_Z3fooi"]);
    // A symbol whose end passes 2**64 holds every address after its start.
    let table = SymbolTable::new(vec![Symbol {
        address: u64::MAX - 0x10,
        size: 0x20,
        name: "end".into(),
    }]);
    assert_eq!(
        table.lookup(u64::MAX).map(|(s, o)| (s.name.as_str(), o)),
        Some(("end", 0x10))
    );
}
