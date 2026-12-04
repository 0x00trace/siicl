//! Reader for NPDM process descriptors (magic `META`).
//!
//! The layout follows https://switchbrew.org/wiki/NPDM. The kernel capability descriptors say
//! which SVCs, cores and priorities the process may use.

use std::collections::BTreeSet;
use std::fmt;

pub const MAGIC: &[u8; 4] = b"META";

pub const KAC_THREAD_INFO: u32 = 3;
pub const KAC_ENABLE_SYSTEM_CALLS: u32 = 4;
pub const KAC_MEMORY_MAP: u32 = 6;
pub const KAC_IO_MEMORY_MAP: u32 = 7;
pub const KAC_MEMORY_REGION_MAP: u32 = 10;
pub const KAC_ENABLE_INTERRUPTS: u32 = 11;
pub const KAC_MISC_PARAMS: u32 = 13;
pub const KAC_KERNEL_VERSION: u32 = 14;
pub const KAC_HANDLE_TABLE_SIZE: u32 = 15;
pub const KAC_MISC_FLAGS: u32 = 16;

/// The name of a kernel capability descriptor type, as reports print it.
pub fn kac_name(kind: u32) -> String {
    match kind {
        KAC_THREAD_INFO => "ThreadInfo",
        KAC_ENABLE_SYSTEM_CALLS => "EnableSystemCalls",
        KAC_MEMORY_MAP => "MemoryMap",
        KAC_IO_MEMORY_MAP => "IoMemoryMap",
        KAC_MEMORY_REGION_MAP => "MemoryRegionMap",
        KAC_ENABLE_INTERRUPTS => "EnableInterrupts",
        KAC_MISC_PARAMS => "MiscParams",
        KAC_KERNEL_VERSION => "KernelVersion",
        KAC_HANDLE_TABLE_SIZE => "HandleTableSize",
        KAC_MISC_FLAGS => "MiscFlags",
        _ => return format!("type {kind}"),
    }
    .to_string()
}

/// The name of an address space type.
pub fn address_space_name(kind: u8) -> String {
    match kind {
        0 => "32-bit".to_string(),
        1 => "64-bit, 36-bit address space".to_string(),
        2 => "32-bit, no reserved region".to_string(),
        3 => "64-bit, 39-bit address space".to_string(),
        _ => format!("unknown ({kind})"),
    }
}

/// The data is not an NPDM, or it is damaged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NpdmError(pub String);

impl fmt::Display for NpdmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NpdmError {}

type Result<T> = std::result::Result<T, NpdmError>;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KernelCaps {
    pub svcs: BTreeSet<u32>,
    pub lowest_priority: Option<u32>,
    pub highest_priority: Option<u32>,
    pub min_core: Option<u32>,
    pub max_core: Option<u32>,
    pub kernel_version: Option<(u32, u32)>,
    pub handle_table_size: Option<u32>,
    pub program_type: Option<u32>,
    pub misc_flags: Option<u32>,
    /// How many descriptors of each type, in the order the types first appear.
    pub descriptor_counts: Vec<(String, u32)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceAccess {
    pub name: String,
    pub server: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Npdm {
    pub flags: u8,
    pub main_thread_priority: u8,
    pub main_thread_core: u8,
    pub system_resource_size: u32,
    pub version: u32,
    pub main_thread_stack_size: u32,
    pub name: String,
    pub product_code: String,
    pub program_id: u64,
    pub fs_permissions: Option<u64>,
    pub services: Vec<ServiceAccess>,
    pub caps: KernelCaps,
    pub acid_program_id_min: Option<u64>,
    pub acid_program_id_max: Option<u64>,
    pub acid_flags: Option<u32>,
    pub acid_caps: Option<KernelCaps>,
}

impl Npdm {
    pub fn is_64bit(&self) -> bool {
        self.flags & 1 != 0
    }

    pub fn address_space_type(&self) -> u8 {
        (self.flags >> 1) & 7
    }

    pub fn address_space(&self) -> String {
        address_space_name(self.address_space_type())
    }
}

pub fn trailing_ones(value: u32) -> u32 {
    value.trailing_ones()
}

pub fn parse_kernel_caps(data: &[u8]) -> KernelCaps {
    let mut caps = KernelCaps::default();
    for word in data.as_chunks::<4>().0 {
        let desc = u32::from_le_bytes(*word);
        let kind = trailing_ones(desc);
        if kind == 32 {
            continue; // 0xFFFFFFFF is padding
        }
        let label = kac_name(kind);
        match caps.descriptor_counts.iter_mut().find(|(l, _)| *l == label) {
            Some((_, n)) => *n += 1,
            None => caps.descriptor_counts.push((label, 1)),
        }
        match kind {
            KAC_THREAD_INFO => {
                caps.lowest_priority = Some((desc >> 4) & 0x3F);
                caps.highest_priority = Some((desc >> 10) & 0x3F);
                caps.min_core = Some((desc >> 16) & 0xFF);
                caps.max_core = Some((desc >> 24) & 0xFF);
            }
            KAC_ENABLE_SYSTEM_CALLS => {
                let (mask, index) = ((desc >> 5) & 0xFF_FFFF, (desc >> 29) & 7);
                caps.svcs.extend(
                    (0..24)
                        .filter(|bit| mask & (1 << bit) != 0)
                        .map(|bit| index * 24 + bit),
                );
            }
            KAC_MISC_PARAMS => caps.program_type = Some((desc >> 14) & 7),
            KAC_KERNEL_VERSION => {
                caps.kernel_version = Some(((desc >> 19) & 0x1FFF, (desc >> 15) & 0xF));
            }
            KAC_HANDLE_TABLE_SIZE => caps.handle_table_size = Some((desc >> 16) & 0x3FF),
            KAC_MISC_FLAGS => caps.misc_flags = Some(desc >> 17),
            _ => {}
        }
    }
    caps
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

pub fn parse_services(data: &[u8]) -> Vec<ServiceAccess> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < data.len() {
        let ctrl = data[i];
        i += 1;
        if ctrl == 0 {
            break;
        }
        let length = usize::from(ctrl & 7) + 1;
        out.push(ServiceAccess {
            name: ascii_replace(&data[i..(i + length).min(data.len())]),
            server: ctrl & 0x80 != 0,
        });
        i += length;
    }
    out
}

fn section<'a>(raw: &'a [u8], off: u32, size: u32, what: &str) -> Result<&'a [u8]> {
    let (off, size) = (off as usize, size as usize);
    if off + size > raw.len() {
        return Err(NpdmError(format!("{what} runs past the end of the NPDM")));
    }
    Ok(&raw[off..off + size])
}

fn cstr(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

/// `N` bytes at `off`, or the error Python's struct.unpack_from gives for a buffer too short.
fn unpack<const N: usize>(buf: &[u8], off: usize) -> Result<[u8; N]> {
    match buf.get(off..off + N) {
        Some(bytes) => Ok(bytes.try_into().unwrap()),
        None => Err(NpdmError(format!(
            "truncated NPDM: unpack_from requires a buffer of at least {} bytes for unpacking {N} \
             bytes at offset {off} (actual buffer size is {})",
            off + N,
            buf.len()
        ))),
    }
}

/// The little-endian words of bytes that [`unpack`] checked are there.
fn u32s<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32_at(bytes, 4 * i))
}

fn u32_at(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn u64_at(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

pub fn parse(raw: &[u8]) -> Result<Npdm> {
    if raw.get(..4) != Some(MAGIC.as_slice()) {
        return Err(NpdmError("not an NPDM (magic is not 'META')".into()));
    }
    let head = unpack::<16>(raw, 0x70)?;
    let [aci_off, aci_size, acid_off, acid_size] = u32s::<4>(&head);

    let aci = section(raw, aci_off, aci_size, "ACI0")?;
    if aci.get(..4) != Some(b"ACI0".as_slice()) {
        return Err(NpdmError("ACI0 magic not found".into()));
    }
    let program_id = u64::from_le_bytes(unpack::<8>(aci, 0x10)?);
    let [fac_off, fac_size, sac_off, sac_size, kac_off, kac_size] =
        u32s::<6>(&unpack::<24>(aci, 0x20)?);
    let fac = section(aci, fac_off, fac_size, "ACI0 FS access")?;
    let services = parse_services(section(aci, sac_off, sac_size, "ACI0 service access")?);
    let caps = parse_kernel_caps(section(aci, kac_off, kac_size, "ACI0 kernel capabilities")?);

    let mut npdm = Npdm {
        flags: raw[0x0C],
        main_thread_priority: raw[0x0E],
        main_thread_core: raw[0x0F],
        system_resource_size: u32_at(raw, 0x14),
        version: u32_at(raw, 0x18),
        main_thread_stack_size: u32_at(raw, 0x1C),
        name: cstr(&raw[0x20..0x30]),
        product_code: cstr(&raw[0x30..0x40]),
        program_id,
        fs_permissions: (fac.len() >= 12).then(|| u64_at(fac, 4)),
        services,
        caps,
        acid_program_id_min: None,
        acid_program_id_max: None,
        acid_flags: None,
        acid_caps: None,
    };

    if acid_size >= 0x240 {
        let acid = section(raw, acid_off, acid_size, "ACID")?;
        if &acid[0x200..0x204] == b"ACID" {
            npdm.acid_flags = Some(u32_at(acid, 0x20C));
            npdm.acid_program_id_min = Some(u64_at(acid, 0x210));
            npdm.acid_program_id_max = Some(u64_at(acid, 0x218));
            let (k_off, k_size) = (u32_at(acid, 0x230), u32_at(acid, 0x234));
            npdm.acid_caps = Some(parse_kernel_caps(section(
                acid,
                k_off,
                k_size,
                "ACID kernel capabilities",
            )?));
        }
    }
    Ok(npdm)
}
