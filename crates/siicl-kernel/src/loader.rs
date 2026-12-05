//! Place a game's executable modules in the guest address space, as the system's loader does.
//!
//! The modules are NSO files from the exefs. They go one after another, page-aligned, from the start
//! of the code region, in this order: rtld, main, subsdk0 to subsdk9, sdk. In each module, .text is
//! mapped read and execute, .rodata read-only, and .data with .bss after it read and write. The
//! first module's first instruction is the process's entry point. rtld runs there first and
//! relocates the other modules itself. A port of the reference's `siicl.loader`.

use std::collections::BTreeMap;
use std::fmt;

use siicl_cpu::{EXECUTE, PAGE, READ, WRITE};
use siicl_dump::nso::{self, NsoError};

use crate::addrspace::{AddressSpace, AddressSpaceError, MemoryState, Range};

pub const MODULE_ORDER: [&str; 13] = [
    "rtld", "main", "subsdk0", "subsdk1", "subsdk2", "subsdk3", "subsdk4", "subsdk5", "subsdk6",
    "subsdk7", "subsdk8", "subsdk9", "sdk",
];

/// Why the modules could not be loaded, with the reference's message.
#[derive(Debug)]
pub enum LoaderError {
    /// The modules are not what the loader takes.
    Refused(String),
    /// A module is not a good NSO file.
    Nso(NsoError),
    /// The address space refused a module's range.
    Space(AddressSpaceError),
    /// A module's bytes could not be written.
    Memory(siicl_cpu::Error),
}

impl fmt::Display for LoaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoaderError::Refused(message) => f.write_str(message),
            LoaderError::Nso(err) => err.fmt(f),
            LoaderError::Space(err) => err.fmt(f),
            LoaderError::Memory(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for LoaderError {}

impl From<NsoError> for LoaderError {
    fn from(err: NsoError) -> Self {
        LoaderError::Nso(err)
    }
}

impl From<AddressSpaceError> for LoaderError {
    fn from(err: AddressSpaceError) -> Self {
        LoaderError::Space(err)
    }
}

impl From<siicl_cpu::Error> for LoaderError {
    fn from(err: siicl_cpu::Error) -> Self {
        LoaderError::Memory(err)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Module {
    pub name: String,
    pub base: u64,
    pub size: u64,
    pub text: Range,
    pub rodata: Range,
    /// .data and .bss.
    pub data: Range,
    pub module_id: [u8; 32],
}

impl Module {
    pub fn end(&self) -> u64 {
        self.base + self.size
    }

    pub fn contains(&self, address: u64) -> bool {
        self.base <= address && address < self.end()
    }
}

fn page_up(n: u64) -> u64 {
    n.div_ceil(PAGE) * PAGE
}

/// Map and write the modules, from base or else the start of the code region, and return them in
/// load order. Names outside MODULE_ORDER are an error.
pub fn load(
    space: &mut AddressSpace,
    modules: &BTreeMap<String, Vec<u8>>,
    base: Option<u64>,
) -> Result<Vec<Module>, LoaderError> {
    let unknown: Vec<&str> = modules
        .keys()
        .map(String::as_str)
        .filter(|name| !MODULE_ORDER.contains(name))
        .collect();
    if !unknown.is_empty() {
        return Err(LoaderError::Refused(format!(
            "not an exefs module name: {}",
            unknown.join(", ")
        )));
    }
    if !modules.contains_key("rtld") && !modules.contains_key("main") {
        return Err(LoaderError::Refused(
            "no rtld or main module to start".into(),
        ));
    }
    let mut address = base.unwrap_or(space.layout.code.start);
    let mut loaded = Vec::new();
    for name in MODULE_ORDER {
        let Some(raw) = modules.get(name) else {
            continue;
        };
        let exe = nso::parse(raw)?;
        let module = load_one(space, name, &exe, address)?;
        address = module.end();
        loaded.push(module);
    }
    Ok(loaded)
}

fn load_one(
    space: &mut AddressSpace,
    name: &str,
    exe: &nso::Nso,
    base: u64,
) -> Result<Module, LoaderError> {
    for seg in &exe.segments {
        if !u64::from(seg.memory_offset).is_multiple_of(PAGE) {
            return Err(LoaderError::Refused(format!(
                "{name}: {} starts at {:#x}, not on a page boundary",
                seg.name, seg.memory_offset
            )));
        }
    }
    // The starts as the reference's integers have them: past 2**64 for a base near the top.
    let range = |seg: &str, extra: u32| {
        let s = exe.segment(seg);
        let start = u128::from(base) + u128::from(s.memory_offset);
        (start, page_up(u64::from(s.size) + u64::from(extra)))
    };
    let (text, rodata, data) = (
        range("text", 0),
        range("rodata", 0),
        range("data", exe.bss_size),
    );
    let end = |(start, size): (u128, u64)| start + u128::from(size);
    if text.0 != u128::from(base) || end(text) > rodata.0 || end(rodata) > data.0 {
        return Err(LoaderError::Refused(format!(
            "{name}: segments are not in the order .text, .rodata, .data"
        )));
    }
    for ((start, size), perm, state, label) in [
        (text, READ | EXECUTE, MemoryState::Code, ".text"),
        (rodata, READ, MemoryState::Code, ".rodata"),
        (data, READ | WRITE, MemoryState::CodeData, ".data"),
    ] {
        if size == 0 {
            continue; // nothing to map, wherever it is
        }
        // Past 2**64 the reference's address space refuses a range as it refuses one past its end.
        let Ok(start) = u64::try_from(start) else {
            let reason = if start % u128::from(PAGE) != 0 || !size.is_multiple_of(PAGE) {
                "is not a whole number of pages"
            } else {
                "is outside the address space"
            };
            return Err(AddressSpaceError(format!("{start:#x}+{size:#x} {reason}")).into());
        };
        space.map(start, size, perm, state, &format!("{name} {label}"))?;
    }
    // Every segment that mapped is in the address space. The reference also loads a module whose
    // segments are all empty with one of them past 2**64, which a Range can't hold.
    let fit = |(start, size): (u128, u64)| u64::try_from(start).ok().map(|s| Range::new(s, size));
    let (Some(text), Some(rodata), Some(data)) = (fit(text), fit(rodata), fit(data)) else {
        return Err(LoaderError::Refused(format!(
            "{name}: its empty segments start past the last address"
        )));
    };
    for (seg, rng) in [("text", text), ("rodata", rodata), ("data", data)] {
        space.write(rng.start, &exe.segment_data(seg)?)?;
    }
    Ok(Module {
        name: name.to_string(),
        base,
        size: data.end() - base,
        text,
        rodata,
        data,
        module_id: exe.module_id,
    })
}
