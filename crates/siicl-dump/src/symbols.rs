//! Names for code addresses, from the modules' dynamic symbol tables.
//!
//! Each module's MOD0 header (its offset is the word after the module's first instruction) points
//! to its .dynamic section, whose DT_SYMTAB, DT_STRTAB and DT_HASH or DT_GNU_HASH entries give the
//! symbol table. Values in a module's .dynamic are offsets from the module's base. Only defined
//! function and object symbols are kept.

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

pub const MOD0: &[u8; 4] = b"MOD0";
pub const DT_NULL: i64 = 0;
pub const DT_HASH: i64 = 4;
pub const DT_STRTAB: i64 = 5;
pub const DT_SYMTAB: i64 = 6;
pub const DT_STRSZ: i64 = 10;
pub const DT_GNU_HASH: i64 = 0x6FFF_FEF5;
pub const STT_OBJECT: u8 = 1;
pub const STT_FUNC: u8 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Symbol {
    pub address: u64,
    pub size: u64,
    pub name: String,
}

fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

/// Guest memory as the reader sees it: exactly `size` bytes at an address, or None.
struct Memory<F> {
    read: F,
}

impl<F: FnMut(u64, usize) -> Option<Vec<u8>>> Memory<F> {
    fn read(&mut self, address: u64, size: usize) -> Option<Vec<u8>> {
        (self.read)(address, size).filter(|b| b.len() == size)
    }

    fn u32(&mut self, address: u64) -> Option<u32> {
        self.read(address, 4).map(|b| u32_at(&b, 0))
    }
}

fn symbol_count<F: FnMut(u64, usize) -> Option<Vec<u8>>>(
    mem: &mut Memory<F>,
    base: u64,
    tags: &HashMap<i64, u64>,
) -> Option<u64> {
    if let Some(&hash) = tags.get(&DT_HASH) {
        return mem
            .u32(base.checked_add(hash)?.checked_add(4)?)
            .map(u64::from);
    }
    let Some(&gnu) = tags.get(&DT_GNU_HASH) else {
        return Some(0);
    };
    let at = base.checked_add(gnu)?;
    let head = mem.read(at, 16)?;
    let (nbuckets, symoffset, bloom_size) = (
        u64::from(u32_at(&head, 0)),
        u64::from(u32_at(&head, 4)),
        u64::from(u32_at(&head, 8)),
    );
    let buckets_at = at.checked_add(16 + 8 * bloom_size)?;
    let buckets = mem.read(buckets_at, usize::try_from(4 * nbuckets).ok()?)?;
    let mut last = buckets
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u64::from(u32::from_le_bytes(*b)))
        .max()
        .unwrap_or(0);
    if last < symoffset {
        return Some(symoffset);
    }
    let chain_at = buckets_at.checked_add(4 * nbuckets)?;
    while mem.u32(chain_at.checked_add(4 * (last - symoffset))?)? & 1 == 0 {
        last += 1;
    }
    Some(last + 1)
}

/// Bytes as Python decodes them as ASCII with errors replaced: each byte over 0x7F becomes U+FFFD.
fn ascii_replace(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|&b| {
            if b.is_ascii() {
                char::from(b)
            } else {
                '\u{FFFD}'
            }
        })
        .collect()
}

/// The symbols of the module at `base`, sorted by address. `read(address, size)` reads guest
/// memory, and `text` starts the module. None when a read fails: the module is then skipped.
pub fn module_symbols(
    read: impl FnMut(u64, usize) -> Option<Vec<u8>>,
    base: u64,
    text: &[u8],
) -> Option<Vec<Symbol>> {
    let mut mem = Memory { read };
    let mod0 = base.checked_add(u64::from(u32_at(text.get(..8)?, 4)))?;
    if mem.read(mod0, 4)? != MOD0 {
        return Some(Vec::new());
    }
    let dynamic = mod0.checked_add_signed(i64::from(mem.u32(mod0.checked_add(4)?)? as i32))?;
    let mut tags = HashMap::new();
    for i in 0..512u64 {
        let entry = mem.read(dynamic.checked_add(16 * i)?, 16)?;
        let tag = u64_at(&entry, 0) as i64;
        if tag == DT_NULL {
            break;
        }
        tags.entry(tag).or_insert(u64_at(&entry, 8));
    }
    let (Some(&symtab), Some(&strtab)) = (tags.get(&DT_SYMTAB), tags.get(&DT_STRTAB)) else {
        return Some(Vec::new());
    };
    let count = symbol_count(&mut mem, base, &tags)?;
    let strsz = usize::try_from(tags.get(&DT_STRSZ).copied().unwrap_or(0)).ok()?;
    let strtab = mem.read(base.checked_add(strtab)?, strsz)?;
    let table = mem.read(
        base.checked_add(symtab)?,
        usize::try_from(count.checked_mul(24)?).ok()?,
    )?;
    let mut out = Vec::new();
    for entry in table.as_chunks::<24>().0 {
        let name_off = u32_at(entry, 0) as usize;
        let info = entry[4];
        let shndx = u16::from_le_bytes([entry[6], entry[7]]);
        let (value, size) = (u64_at(entry, 8), u64_at(entry, 16));
        // A symbol past 2**64 is kept by the Python reference, but no address reaches it.
        let Some(address) = base.checked_add(value) else {
            continue;
        };
        if value != 0 && shndx != 0 && matches!(info & 0xF, STT_FUNC | STT_OBJECT) {
            out.push(Symbol {
                address,
                size,
                name: ascii_replace(name_bytes(&strtab, name_off)),
            });
        }
    }
    out.sort_by_key(|s| s.address);
    Some(out)
}

/// The name at `off` in a string table, as Python slices it: up to the next NUL, or with no NUL
/// after it, up to the table's last byte (which it leaves out).
fn name_bytes(strtab: &[u8], off: usize) -> &[u8] {
    let end = match strtab
        .get(off..)
        .and_then(|t| t.iter().position(|&c| c == 0))
    {
        Some(n) => off + n,
        None => strtab.len().saturating_sub(1),
    };
    strtab.get(off..end).unwrap_or(&[])
}

/// The first of these programs on PATH, as Python's shutil.which finds it.
fn which(names: &[&str]) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let exts: Vec<String> = if cfg!(windows) {
        let pathext = std::env::var("PATHEXT").unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".into());
        pathext
            .split(';')
            .filter(|e| !e.is_empty())
            .map(str::to_string)
            .collect()
    } else {
        vec![String::new()]
    };
    names.iter().find_map(|name| {
        std::env::split_paths(&path).find_map(|dir| {
            exts.iter()
                .map(|ext| dir.join(format!("{name}{ext}")))
                .find(|p| is_executable(p))
        })
    })
}

#[cfg(unix)]
fn is_executable(p: &std::path::Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    p.metadata()
        .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn is_executable(p: &std::path::Path) -> bool {
    p.is_file()
}

/// The demangler: aarch64-linux-gnu-c++filt, or c++filt, or None when neither is installed.
pub fn cxxfilt() -> Option<&'static PathBuf> {
    static CXXFILT: OnceLock<Option<PathBuf>> = OnceLock::new();
    CXXFILT
        .get_or_init(|| which(&["aarch64-linux-gnu-c++filt", "c++filt"]))
        .as_ref()
}

/// Lines as Python's str.splitlines splits them.
fn splitlines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        let end = match c {
            '\r' => match chars.peek() {
                Some(&(j, '\n')) => {
                    chars.next();
                    j + 1
                }
                _ => i + 1,
            },
            '\n' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{85}' | '\u{2028}'
            | '\u{2029}' => i + c.len_utf8(),
            _ => continue,
        };
        lines.push(&text[start..i]);
        start = end;
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

/// Demangled names, through c++filt; the names as they are when it isn't installed or fails.
pub fn demangle(names: &[String]) -> Vec<String> {
    let Some(cxxfilt) = cxxfilt() else {
        return names.to_vec();
    };
    if names.is_empty() {
        return Vec::new();
    }
    let run = || -> Option<String> {
        let mut child = Command::new(cxxfilt)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let input = names.join("\n");
        let mut stdin = child.stdin.take()?;
        let writer = std::thread::spawn(move || stdin.write_all(input.as_bytes()));
        let output = child.wait_with_output().ok()?;
        writer.join().ok()?.ok()?;
        Some(String::from_utf8_lossy(&output.stdout).into_owned())
    };
    let Some(stdout) = run() else {
        return names.to_vec();
    };
    let lines = splitlines(&stdout);
    if lines.len() == names.len() {
        lines.into_iter().map(str::to_string).collect()
    } else {
        names.to_vec()
    }
}

/// Symbols sorted by address, to find the one that holds an address.
#[derive(Debug, Clone, Default)]
pub struct SymbolTable {
    pub symbols: Vec<Symbol>,
}

impl SymbolTable {
    pub fn new(mut symbols: Vec<Symbol>) -> Self {
        symbols.sort_by_key(|s| s.address);
        Self { symbols }
    }

    /// The symbol that holds `address`, and the offset into it.
    pub fn lookup(&self, address: u64) -> Option<(&Symbol, u64)> {
        let i = self
            .symbols
            .partition_point(|s| s.address <= address)
            .checked_sub(1)?;
        let s = &self.symbols[i];
        if s.size != 0
            && s.address
                .checked_add(s.size)
                .is_some_and(|end| address >= end)
        {
            return None;
        }
        Some((s, address - s.address))
    }
}
