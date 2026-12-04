//! Reader for NSO executables (magic `NSO0`), the format of exefs modules.

use std::fmt;

use sha2::{Digest, Sha256};

use crate::lz4::{self, Lz4Error};
use crate::zbic;

pub const MAGIC: &[u8; 4] = b"NSO0";
pub const HEADER_SIZE: usize = 0x100;
pub const SEGMENT_NAMES: [&str; 3] = ["text", "rodata", "data"];
/// Compressed segments are ZBIC frames, not LZ4 blocks.
pub const FLAG_ZBIC: u32 = 1 << 7;

/// The data is not an NSO executable, or it is damaged. An LZ4 segment that doesn't decode keeps
/// the LZ4 reader's own message, as the Python reader lets its error through.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NsoError {
    Format(String),
    Lz4(Lz4Error),
}

impl fmt::Display for NsoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(message) => f.write_str(message),
            Self::Lz4(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for NsoError {}

impl From<Lz4Error> for NsoError {
    fn from(err: Lz4Error) -> Self {
        Self::Lz4(err)
    }
}

fn err<T>(message: impl Into<String>) -> Result<T, NsoError> {
    Err(NsoError::Format(message.into()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub name: &'static str,
    pub file_offset: u32,
    pub memory_offset: u32,
    pub size: u32,
    pub stored_size: u32,
    pub compressed: bool,
    pub hashed: bool,
    pub sha256: [u8; 32],
}

#[derive(Debug, Clone)]
pub struct Nso<'a> {
    pub flags: u32,
    pub module_id: [u8; 32],
    pub bss_size: u32,
    /// text, rodata and data, in that order.
    pub segments: [Segment; 3],
    pub raw: &'a [u8],
}

fn u32_at(raw: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(raw[off..off + 4].try_into().unwrap())
}

impl Nso<'_> {
    /// The segment named `name`: text, rodata or data.
    pub fn segment(&self, name: &str) -> &Segment {
        self.segments
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("an NSO has no segment named {name:?}"))
    }

    /// A segment's bytes, decompressed and checked against its hash.
    pub fn segment_data(&self, name: &str) -> Result<Vec<u8>, NsoError> {
        let seg = self.segment(name);
        let start = seg.file_offset as usize;
        let end = start + seg.stored_size as usize;
        if end > self.raw.len() {
            return err(format!("{name} segment runs past the end of the file"));
        }
        let stored = &self.raw[start..end];
        let size = seg.size as usize;
        let data = if !seg.compressed {
            stored.to_vec()
        } else if self.flags & FLAG_ZBIC != 0 {
            zbic::decompress(stored, Some(size))
                .map_err(|e| NsoError::Format(format!("{name} segment: {e}")))?
        } else {
            lz4::decompress_block(stored, size)?
        };
        if data.len() != size {
            return err(format!(
                "{name} segment is {} bytes, expected {size}",
                data.len()
            ));
        }
        if seg.hashed && Sha256::digest(&data)[..] != seg.sha256 {
            return err(format!("{name} segment does not match its SHA-256 hash"));
        }
        Ok(data)
    }
}

pub fn parse(raw: &[u8]) -> Result<Nso<'_>, NsoError> {
    if raw.len() < HEADER_SIZE || &raw[..4] != MAGIC {
        return err("not an NSO executable (magic is not 'NSO0')");
    }
    let flags = u32_at(raw, 0x0C);
    let segments = std::array::from_fn(|i| {
        let at = 0x10 + i * 0x10;
        let compressed = flags & (1 << i) != 0;
        let size = u32_at(raw, at + 8);
        Segment {
            name: SEGMENT_NAMES[i],
            file_offset: u32_at(raw, at),
            memory_offset: u32_at(raw, at + 4),
            size,
            stored_size: if compressed {
                u32_at(raw, 0x60 + i * 4)
            } else {
                size
            },
            compressed,
            hashed: flags & (1 << (i + 3)) != 0,
            sha256: raw[0xA0 + i * 0x20..0xC0 + i * 0x20].try_into().unwrap(),
        }
    });
    Ok(Nso {
        flags,
        module_id: raw[0x40..0x60].try_into().unwrap(),
        bss_size: u32_at(raw, 0x3C),
        segments,
        raw,
    })
}
