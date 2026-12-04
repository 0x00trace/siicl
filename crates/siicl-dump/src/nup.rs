//! Reader for NUP dump containers.
//!
//! The layout was worked out from three samples and is described in docs/nup-format.md. Values this
//! module does not understand are kept in [`Nup::unknown`] so they can be compared across samples.

use std::fmt;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use sha2::{Digest, Sha256};

pub const MAGIC: &[u8; 3] = b"NUP";
pub const TOC_MAGIC: &[u8; 3] = b"TOC";
pub const HEADER_SIZE: usize = 0x80;
pub const CONTENTS_OFFSET: u64 = 0x30;
pub const CONTENT_RECORD_SIZE: u64 = 0x40;
pub const DIR_RECORD_SIZE: u64 = 0x18;
pub const FILE_ENTRY_SIZE: u64 = 0x50;

pub const COMPRESSION_NONE: u32 = 0;
pub const COMPRESSION_ZSTD: u32 = 1;

pub const DEFAULT_MAX_READ: u64 = 2 << 30;

/// The name of a compression method, or its number for one siicl doesn't know.
pub fn compression_name(compression: u32) -> String {
    match compression {
        COMPRESSION_NONE => "none".into(),
        COMPRESSION_ZSTD => "zstd".into(),
        other => other.to_string(),
    }
}

/// The file is not a NUP container, or it is damaged.
#[derive(Debug)]
pub enum NupError {
    Format(String),
    Io(io::Error),
}

impl NupError {
    fn new(message: impl Into<String>) -> Self {
        Self::Format(message.into())
    }

    /// The same error with `prefix` before its message.
    pub fn prefixed(self, prefix: &str) -> Self {
        match self {
            Self::Format(message) => Self::Format(format!("{prefix}{message}")),
            Self::Io(err) => Self::Io(io::Error::new(err.kind(), format!("{prefix}{err}"))),
        }
    }
}

impl fmt::Display for NupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(message) => f.write_str(message),
            Self::Io(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for NupError {}

impl From<io::Error> for NupError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

pub type Result<T> = std::result::Result<T, NupError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NupFile {
    pub path: String,
    pub size: u64,
    pub offset: u64,
    pub stored_size: u64,
    pub sha256: [u8; 32],
    pub compression: u32,
}

impl NupFile {
    pub fn name(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or(&self.path)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetadataRecord {
    pub kind: u32,
    pub data: Vec<u8>,
}

impl MetadataRecord {
    pub fn description(&self) -> &'static str {
        match self.kind {
            1 => "NPDM copy",
            3 => "JPEG image",
            5 | 8 => "text",
            _ => "unknown",
        }
    }
}

/// One tree of files in the container: the game as released, or an update to it.
///
/// Each content holds the whole game at its version (its own exefs and its whole romfs), so the
/// newest one is the game the console runs. Contents share stored data that they have in common.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NupContent {
    pub program_id: u64,
    pub version: u32,
    pub metadata_offset: u64,
    pub metadata_size: u64,
    pub files: Vec<NupFile>,
    /// Unknown: 0 for a first content, 1 for an update, 0x101 in a one-content sample.
    pub kind: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Nup {
    pub version: u8,
    pub title_id: u64,
    pub toc_sha256: [u8; 32],
    pub data_offset: u64,
    pub file_size: u64,
    pub contents: Vec<NupContent>,
    /// Fields whose meaning is unknown, by name, in the order `siicl info` lists them.
    pub unknown: Vec<(&'static str, u64)>,
}

impl Nup {
    /// The index of the content the game runs from: the newest version, and the last of equal ones.
    pub fn current_index(&self) -> usize {
        let mut best = 0;
        for (i, content) in self.contents.iter().enumerate() {
            if content.version >= self.contents[best].version {
                best = i;
            }
        }
        best
    }

    pub fn current(&self) -> &NupContent {
        &self.contents[self.current_index()]
    }

    pub fn files(&self) -> &[NupFile] {
        &self.current().files
    }
}

fn truncated() -> NupError {
    NupError::new("truncated NUP structure")
}

fn bytes<const N: usize>(buf: &[u8], off: u64) -> Result<[u8; N]> {
    let start = usize::try_from(off).map_err(|_| truncated())?;
    let end = start.checked_add(N).ok_or_else(truncated)?;
    Ok(buf
        .get(start..end)
        .ok_or_else(truncated)?
        .try_into()
        .unwrap())
}

fn u16_at(buf: &[u8], off: u64) -> Result<u16> {
    Ok(u16::from_le_bytes(bytes(buf, off)?))
}

fn u32_at(buf: &[u8], off: u64) -> Result<u32> {
    Ok(u32::from_le_bytes(bytes(buf, off)?))
}

fn u64_at(buf: &[u8], off: u64) -> Result<u64> {
    Ok(u64::from_le_bytes(bytes(buf, off)?))
}

const UNCLAIMED: usize = usize::MAX;

/// Parse the header and the table of contents.
pub fn parse(header: &[u8], toc: &[u8]) -> Result<Nup> {
    if header.len() < HEADER_SIZE || &header[..3] != MAGIC {
        return Err(NupError::new("not a NUP container (magic is not 'NUP')"));
    }
    let toc_sha: [u8; 32] = header[0x18..0x38].try_into().unwrap();
    if Sha256::digest(toc)[..] != toc_sha {
        return Err(NupError::new(
            "table of contents does not match its SHA-256 hash",
        ));
    }
    if toc.get(..3) != Some(&TOC_MAGIC[..]) {
        return Err(NupError::new("table of contents magic is not 'TOC'"));
    }

    let content_count = u64::from(u32_at(toc, 0x04)?);
    let dir_count = u64::from(u32_at(toc, 0x08)?);
    let file_count = u64_at(toc, 0x10)?;
    let (str_off, str_size) = (u64_at(toc, 0x18)?, u64_at(toc, 0x20)?);
    let dirs_off = CONTENTS_OFFSET + content_count * CONTENT_RECORD_SIZE;
    // Offsets are added up in u128, where the counts of a damaged table can't overflow them.
    let toc_len = toc.len() as u128;
    if content_count < 1
        || dir_count < content_count
        || u128::from(str_off) + u128::from(str_size) > toc_len
    {
        return Err(NupError::new("table of contents has bad counts or offsets"));
    }
    let files_off = dirs_off + dir_count * DIR_RECORD_SIZE;
    let nodes_off = u128::from(files_off) + u128::from(file_count) * u128::from(FILE_ENTRY_SIZE);
    if nodes_off > u128::from(str_off) {
        return Err(NupError::new("file entries overlap the string table"));
    }
    // The children of every directory, in one list: each directory's run of it starts at its
    // first-child index. An item is a node number: below the number of directory records it is a
    // directory record, and from there on a file entry.
    let node_count = dir_count + file_count - content_count; // every directory and file but the roots
    if nodes_off + 4 * u128::from(node_count) != u128::from(str_off) {
        return Err(NupError::new(
            "the child list does not end where the string table starts",
        ));
    }
    // From here every record lies before str_off, inside the table.
    let nodes_off = nodes_off as usize;
    let node_count = node_count as usize;
    let (dir_count, file_count) = (dir_count as usize, file_count as usize);
    let nodes: Vec<u32> = toc[nodes_off..nodes_off + 4 * node_count]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let strings = &toc[str_off as usize..(str_off + str_size) as usize];

    let name_at = |off: u32, len: u32| -> Result<String> {
        let (off, len) = (off as usize, len as usize);
        if off + len > strings.len() {
            return Err(NupError::new("name is outside the string table"));
        }
        Ok(String::from_utf8_lossy(&strings[off..off + len]).into_owned())
    };

    let mut dirs: Vec<(String, u32, u32)> = Vec::with_capacity(dir_count);
    for i in 0..dir_count as u64 {
        let o = dirs_off + i * DIR_RECORD_SIZE;
        let (noff, nlen) = (u32_at(toc, o)?, u32_at(toc, o + 4)?);
        dirs.push((
            name_at(noff, nlen)?,
            u32_at(toc, o + 8)?,
            u32_at(toc, o + 12)?,
        ));
    }

    let mut raw_files: Vec<NupFile> = Vec::with_capacity(file_count);
    for i in 0..file_count as u64 {
        let o = files_off + i * FILE_ENTRY_SIZE;
        raw_files.push(NupFile {
            path: name_at(u32_at(toc, o)?, u32_at(toc, o + 4)?)?,
            size: u64_at(toc, o + 8)?,
            offset: u64_at(toc, o + 0x10)?,
            stored_size: u64_at(toc, o + 0x18)?,
            sha256: bytes(toc, o + 0x20)?,
            compression: u32_at(toc, o + 0x40)?,
        });
    }

    let mut owner = vec![UNCLAIMED; dir_count]; // directory record -> the content whose tree holds it
    let mut placed = vec![false; file_count]; // file entries found in a tree
    let mut placed_count = 0;

    // Mark a directory as found, before its path is built: each is in one place.
    let claim = |owner: &mut [usize], dir: usize, content: usize| -> Result<()> {
        match owner[dir] {
            UNCLAIMED => {
                owner[dir] = content;
                Ok(())
            }
            o if o == content => Err(NupError::new(
                "a directory is in two places in a content's tree",
            )),
            _ => Err(NupError::new("a directory is in the trees of two contents")),
        }
    };

    let mut contents = Vec::with_capacity(content_count as usize);
    for i in 0..content_count as usize {
        let o = CONTENTS_OFFSET + i as u64 * CONTENT_RECORD_SIZE;
        let program_id = u64_at(toc, o)?;
        let root = u32_at(toc, o + 8)? as usize;
        let (exefs, romfs) = (u32_at(toc, o + 12)?, u32_at(toc, o + 16)?);
        let (version, kind) = (u32_at(toc, o + 20)?, u32_at(toc, o + 24)?);
        let (meta_off, meta_size) = (u64_at(toc, o + 0x20)?, u64_at(toc, o + 0x28)?);

        // The files under the content's root directory, with paths from that root.
        if root >= dir_count {
            return Err(NupError::new(
                "content refers to a directory that does not exist",
            ));
        }
        let mut found: Vec<(u32, NupFile)> = Vec::new();
        claim(&mut owner, root, i)?;
        // A directory, and its parent's path: siblings share it until each is visited.
        let mut todo: Vec<(usize, Option<Rc<str>>)> = vec![(root, None)];
        while let Some((dir, parent)) = todo.pop() {
            let (ref name, first, count) = dirs[dir];
            let prefix: Rc<str> = match parent {
                None => Rc::from(""),
                Some(parent) => Rc::from(format!("{parent}{name}/")),
            };
            let (first, count) = (first as usize, count as usize);
            if count != 0 && first + count > node_count {
                // an empty directory's first child is unused
                return Err(NupError::new(
                    "directory refers to a node that does not exist",
                ));
            }
            for &node in &nodes[first.min(node_count)..(first + count).min(node_count)] {
                let index = node as usize;
                if index < dir_count {
                    claim(&mut owner, index, i)?;
                    todo.push((index, Some(prefix.clone())));
                } else if index - dir_count < file_count {
                    let entry = index - dir_count;
                    if placed[entry] {
                        return Err(NupError::new("a file entry is in two places"));
                    }
                    placed[entry] = true;
                    placed_count += 1;
                    let raw = &raw_files[entry];
                    found.push((
                        node,
                        NupFile {
                            path: format!("{prefix}{}", raw.path),
                            ..raw.clone()
                        },
                    ));
                } else {
                    return Err(NupError::new(
                        "directory refers to a node that does not exist",
                    ));
                }
            }
        }
        found.sort_by_key(|(node, _)| *node); // in the order of the file entries
        contents.push(NupContent {
            program_id,
            version,
            metadata_offset: meta_off,
            metadata_size: meta_size,
            files: found.into_iter().map(|(_, f)| f).collect(),
            kind,
        });
        if [exefs, romfs]
            .iter()
            .any(|&d| d > 0 && (d as usize) < dir_count && owner[d as usize] != i)
        {
            return Err(NupError::new(
                "a content's exefs or romfs directory is not in its tree",
            ));
        }
    }
    if placed_count < file_count {
        return Err(NupError::new("a file entry is in no content's tree"));
    }

    Ok(Nup {
        version: header[3],
        title_id: contents[0].program_id,
        toc_sha256: toc_sha,
        data_offset: u64_at(header, 0x38)?,
        file_size: u64_at(header, 0x40)?,
        contents,
        unknown: vec![
            ("header_0x06", u64::from(u16_at(header, 0x06)?)),
            ("header_0x48", u64::from(u32_at(header, 0x48)?)),
        ],
    })
}

pub fn parse_metadata(block: &[u8]) -> Result<Vec<MetadataRecord>> {
    let mut records = Vec::new();
    let mut off = 0usize;
    while off + 8 <= block.len() {
        let kind = u32::from_le_bytes(block[off..off + 4].try_into().unwrap());
        let size = u32::from_le_bytes(block[off + 4..off + 8].try_into().unwrap()) as usize;
        if off + 8 + size > block.len() {
            return Err(NupError::new(
                "metadata record runs past the end of the block",
            ));
        }
        records.push(MetadataRecord {
            kind,
            data: block[off + 8..off + 8 + size].to_vec(),
        });
        off += 8 + size;
    }
    Ok(records)
}

/// Read up to `n` bytes from `f`, fewer only at the end of the file.
fn read_up_to(f: &mut File, n: u64) -> io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    f.take(n).read_to_end(&mut buf)?;
    Ok(buf)
}

/// A writer that counts and hashes what passes through it, and keeps it in `keep` while it is no
/// longer than `limit`.
struct Checked<'a> {
    hash: Sha256,
    count: u64,
    limit: u64,
    keep: Option<&'a mut Vec<u8>>,
}

impl Write for Checked<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.hash.update(buf);
        self.count += buf.len() as u64;
        if let Some(keep) = self.keep.as_deref_mut()
            && self.count <= self.limit
        {
            keep.extend_from_slice(buf);
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Open a NUP container and read its files.
pub struct NupReader {
    pub path: PathBuf,
    file: File,
    pub info: Nup,
}

impl NupReader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path)?;
        let header = read_up_to(&mut file, HEADER_SIZE as u64)?;
        if header.len() < HEADER_SIZE || &header[..3] != MAGIC {
            return Err(NupError::new(format!(
                "{} is not a NUP container",
                path.display()
            )));
        }
        let (toc_off, toc_size) = (u64_at(&header, 0x08)?, u64_at(&header, 0x10)?);
        if toc_size > 64 << 20 {
            return Err(NupError::new("table of contents is implausibly large"));
        }
        file.seek(SeekFrom::Start(toc_off))?;
        let toc = read_up_to(&mut file, toc_size)?;
        let info = parse(&header, &toc)?;
        Ok(Self { path, file, info })
    }

    pub fn files(&self) -> &[NupFile] {
        self.info.files()
    }

    pub fn find(&self, path: &str) -> Option<&NupFile> {
        self.files().iter().find(|e| e.path == path)
    }

    /// The file's data, decompressed and checked against its hash.
    pub fn read(&mut self, entry: &NupFile, max_size: u64) -> Result<Vec<u8>> {
        let mut data = Vec::new();
        self.stream(entry, max_size, Some(&mut data))?;
        Ok(data)
    }

    /// Check the file against its hash, as [`read`](Self::read) does, without keeping its data.
    pub fn verify(&mut self, entry: &NupFile, max_size: u64) -> Result<()> {
        self.stream(entry, max_size, None)
    }

    fn stream(&mut self, entry: &NupFile, max_size: u64, keep: Option<&mut Vec<u8>>) -> Result<()> {
        if entry.size > max_size || entry.stored_size > max_size {
            return Err(NupError::new(format!(
                "{} is {} bytes, over the {max_size}-byte read limit",
                entry.path, entry.size
            )));
        }
        // The stored bytes stream through the decoder and the hash: none of the file is held but
        // what a read keeps.
        let end = entry.offset.checked_add(entry.stored_size);
        if end.is_none_or(|end| end > self.file.metadata().map_or(0, |m| m.len())) {
            return Err(NupError::new(format!(
                "{} runs past the end of the container",
                entry.path
            )));
        }
        self.file.seek(SeekFrom::Start(entry.offset))?;
        let mut raw =
            io::BufReader::with_capacity(1 << 20, (&mut self.file).take(entry.stored_size));
        let mut sink = Checked {
            hash: Sha256::new(),
            count: 0,
            limit: entry.size,
            keep,
        };
        match entry.compression {
            COMPRESSION_ZSTD => {
                zstd::stream::copy_decode(raw, &mut sink).map_err(|err| {
                    NupError::new(format!("{}: zstd data is damaged: {err}", entry.path))
                })?;
            }
            COMPRESSION_NONE => {
                io::copy(&mut raw, &mut sink)?;
            }
            other => {
                return Err(NupError::new(format!(
                    "{} uses unknown compression {other}",
                    entry.path
                )));
            }
        }
        if sink.count != entry.size {
            return Err(NupError::new(format!(
                "{} decompressed to {} bytes, expected {}",
                entry.path, sink.count, entry.size
            )));
        }
        if sink.hash.finalize()[..] != entry.sha256 {
            return Err(NupError::new(format!(
                "{} does not match its SHA-256 hash",
                entry.path
            )));
        }
        Ok(())
    }

    /// Part of a file that is stored without compression, without checking its hash.
    pub fn read_range(&mut self, entry: &NupFile, offset: u64, size: u64) -> Result<Vec<u8>> {
        if entry.compression != COMPRESSION_NONE {
            return Err(NupError::new(format!(
                "{} is compressed, so it can only be read whole",
                entry.path
            )));
        }
        // Within what the entry holds, and what it stores, so a damaged entry can't reach the next.
        let size = size.min(entry.size.min(entry.stored_size).saturating_sub(offset));
        let start = entry.offset.checked_add(offset).ok_or_else(|| {
            NupError::new(format!("{} runs past the end of the container", entry.path))
        })?;
        self.file.seek(SeekFrom::Start(start))?;
        Ok(read_up_to(&mut self.file, size)?)
    }

    /// The first `n` stored bytes of an entry, without decompressing or checking it.
    pub fn peek(&mut self, entry: &NupFile, n: u64) -> Result<Vec<u8>> {
        self.file.seek(SeekFrom::Start(entry.offset))?;
        Ok(read_up_to(&mut self.file, n.min(entry.stored_size))?)
    }

    /// The metadata records of the content that runs.
    pub fn metadata(&mut self) -> Result<Vec<MetadataRecord>> {
        let current = self.info.current();
        let (offset, size) = (current.metadata_offset, current.metadata_size);
        if size == 0 {
            return Ok(Vec::new());
        }
        self.file.seek(SeekFrom::Start(offset))?;
        parse_metadata(&read_up_to(&mut self.file, size)?)
    }
}
