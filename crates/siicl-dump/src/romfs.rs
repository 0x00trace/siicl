//! Build a RomFS image from a list of files, in the layout the game's file system library reads.
//!
//! A NUP container stores the romfs as separate files, but a game reads its romfs as one image
//! (from OpenDataStorageByCurrentProcess) and finds files in it itself. siicl builds the image's
//! header and tables in memory and reads file data from the container only when the game asks for
//! it, since a romfs file can be many gigabytes.
//!
//! The layout, as switchbrew's RomFS page describes it:
//!
//! - a 0x50-byte header: its own size, then the offset and size of the directory hash table, the
//!   directory entries, the file hash table and the file entries, then the offset of the file data
//! - directory entries: parent, next sibling, first child directory, first file, next entry in the
//!   same hash bucket, name length, name (padded to 4 bytes); offsets are into the entry table, and
//!   0xFFFFFFFF means none. The root directory is the entry at offset 0 and has no name.
//! - file entries: parent, next sibling, data offset (from the start of the file data), size, next
//!   entry in the same hash bucket, name length, name
//! - hash tables: one entry offset per bucket, for the first entry in it

use std::collections::{BTreeMap, VecDeque};
use std::fmt;

pub const HEADER_SIZE: u64 = 0x50;
pub const NONE: u32 = 0xFFFF_FFFF;
pub const DATA_ALIGN: u64 = 0x10;

/// A file's data would start past 2**64 bytes into the image's data. The message is the one
/// Python's struct gives when the reference writes that start into the file table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RomFsError;

impl fmt::Display for RomFsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("'Q' format requires 0 <= number <= 18446744073709551615")
    }
}

impl std::error::Error for RomFsError {}

/// A file of the image: its path relative to the romfs root ("dir/name"), its size, and what the
/// reader given to [`RomFsImage::read`] needs to read its data.
#[derive(Debug, Clone)]
pub struct RomFile<T> {
    pub path: String,
    pub size: u64,
    pub source: T,
}

pub fn path_hash(parent: u32, name: &[u8]) -> u32 {
    let mut h = parent ^ 123_456_789;
    for &c in name {
        h = h.rotate_right(5);
        h ^= u32::from(c);
    }
    h
}

pub fn bucket_count(n: usize) -> usize {
    if n < 3 {
        return 3;
    }
    if n < 19 {
        return n | 1;
    }
    let mut n = n;
    while [2, 3, 5, 7, 11, 13, 17]
        .iter()
        .any(|p| n.is_multiple_of(*p))
    {
        n += 1;
    }
    n
}

struct Dir {
    name: Vec<u8>,
    parent: Option<usize>,
    /// Subdirectories by name, so in the order of their names.
    dirs: BTreeMap<Vec<u8>, usize>,
    /// (name, index into the files) in the order the files were given.
    files: Vec<(Vec<u8>, usize)>,
    offset: u32,
}

fn pad4(b: &[u8]) -> Vec<u8> {
    let mut out = b.to_vec();
    out.resize(b.len().next_multiple_of(4), 0);
    out
}

fn le32(out: &mut Vec<u8>, values: &[u32]) {
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// A RomFS image of files: its header and tables in memory, its file data read when asked for.
#[derive(Debug, Clone)]
pub struct RomFsImage<T> {
    meta: Vec<u8>,
    /// Each file and where its data starts, from the start of the file data, in order.
    extents: Vec<(u64, RomFile<T>)>,
    pub data_offset: u64,
    pub size: u64,
}

impl<T> RomFsImage<T> {
    pub fn new(files: Vec<RomFile<T>>) -> Result<Self, RomFsError> {
        let mut dirs = vec![Dir {
            name: Vec::new(),
            parent: None,
            dirs: BTreeMap::new(),
            files: Vec::new(),
            offset: 0,
        }];
        for (index, f) in files.iter().enumerate() {
            let parts: Vec<&[u8]> = f
                .path
                .trim_matches('/')
                .split('/')
                .map(str::as_bytes)
                .collect();
            let (name, parents) = parts.split_last().unwrap();
            let mut d = 0;
            for &part in parents {
                d = match dirs[d].dirs.get(part) {
                    Some(&sub) => sub,
                    None => {
                        dirs.push(Dir {
                            name: part.to_vec(),
                            parent: Some(d),
                            dirs: BTreeMap::new(),
                            files: Vec::new(),
                            offset: 0,
                        });
                        let sub = dirs.len() - 1;
                        dirs[d].dirs.insert(part.to_vec(), sub);
                        sub
                    }
                };
            }
            dirs[d].files.push((name.to_vec(), index));
        }
        // Breadth first, children sorted by name.
        let mut order = Vec::with_capacity(dirs.len());
        let mut todo = VecDeque::from([0]);
        while let Some(d) = todo.pop_front() {
            order.push(d);
            todo.extend(dirs[d].dirs.values());
        }
        let mut offset = 0u32;
        for &d in &order {
            dirs[d].offset = offset;
            offset += 0x18 + pad4(&dirs[d].name).len() as u32;
        }
        // (directory, name, file), the files of each directory sorted by name.
        let mut entries: Vec<(usize, &[u8], usize)> = Vec::with_capacity(files.len());
        for &d in &order {
            let mut own: Vec<&(Vec<u8>, usize)> = dirs[d].files.iter().collect();
            own.sort_by(|a, b| a.0.cmp(&b.0));
            entries.extend(own.into_iter().map(|(name, f)| (d, name.as_slice(), *f)));
        }
        let mut file_offsets = Vec::with_capacity(entries.len());
        let mut starts = Vec::with_capacity(entries.len());
        // The end of the data so far, past 2**64 bytes when a damaged size says so.
        let (mut offset, mut data_offset) = (0u32, 0u128);
        for &(_, name, f) in &entries {
            file_offsets.push(offset);
            offset += 0x20 + pad4(name).len() as u32;
            starts.push(u64::try_from(data_offset).map_err(|_| RomFsError)?);
            data_offset =
                (data_offset + u128::from(files[f].size)).next_multiple_of(DATA_ALIGN.into());
        }

        let parent_offset = |d: usize| dirs[d].parent.map_or(0, |p| dirs[p].offset);
        let mut dir_buckets = vec![NONE; bucket_count(order.len())];
        let mut dir_next = vec![NONE; dirs.len()];
        for &d in &order {
            let b = path_hash(parent_offset(d), &dirs[d].name) as usize % dir_buckets.len();
            dir_next[d] = dir_buckets[b];
            dir_buckets[b] = dirs[d].offset;
        }
        let mut file_buckets = vec![NONE; bucket_count(entries.len())];
        let mut file_next = vec![NONE; entries.len()];
        for (i, &(d, name, _)) in entries.iter().enumerate() {
            let b = path_hash(dirs[d].offset, name) as usize % file_buckets.len();
            file_next[i] = file_buckets[b];
            file_buckets[b] = file_offsets[i];
        }

        let mut first_file = vec![NONE; dirs.len()];
        for (i, &(d, _, _)) in entries.iter().enumerate().rev() {
            first_file[d] = file_offsets[i];
        }
        let mut dir_table = Vec::new();
        for &d in &order {
            let dir = &dirs[d];
            let sibling = dir.parent.map_or(NONE, |p| {
                dirs[p]
                    .dirs
                    .range::<[u8], _>((
                        std::ops::Bound::Excluded(dir.name.as_slice()),
                        std::ops::Bound::Unbounded,
                    ))
                    .next()
                    .map_or(NONE, |(_, &s)| dirs[s].offset)
            });
            let child = dir.dirs.values().next().map_or(NONE, |&c| dirs[c].offset);
            le32(
                &mut dir_table,
                &[
                    parent_offset(d),
                    sibling,
                    child,
                    first_file[d],
                    dir_next[d],
                    dir.name.len() as u32,
                ],
            );
            dir_table.extend_from_slice(&pad4(&dir.name));
        }
        let mut file_table = Vec::new();
        for (i, &(d, name, f)) in entries.iter().enumerate() {
            let sibling = match entries.get(i + 1) {
                Some(&(next, _, _)) if next == d => file_offsets[i + 1],
                _ => NONE,
            };
            le32(&mut file_table, &[dirs[d].offset, sibling]);
            file_table.extend_from_slice(&starts[i].to_le_bytes());
            file_table.extend_from_slice(&files[f].size.to_le_bytes());
            le32(&mut file_table, &[file_next[i], name.len() as u32]);
            file_table.extend_from_slice(&pad4(name));
        }

        let mut tables = Vec::new();
        for t in [&dir_buckets, &file_buckets] {
            let mut bytes = Vec::new();
            le32(&mut bytes, t);
            tables.push(bytes);
        }
        let tables = [&tables[0], &dir_table, &tables[1], &file_table];
        let mut pos = HEADER_SIZE;
        let mut header = HEADER_SIZE.to_le_bytes().to_vec();
        for t in tables {
            header.extend_from_slice(&pos.to_le_bytes());
            header.extend_from_slice(&(t.len() as u64).to_le_bytes());
            pos += t.len() as u64;
        }
        let meta_size = pos.next_multiple_of(0x200);
        header.extend_from_slice(&meta_size.to_le_bytes());
        let mut meta = header;
        for t in tables {
            meta.extend_from_slice(t);
        }
        meta.resize(meta_size as usize, 0);

        let mut slots: Vec<Option<RomFile<T>>> = files.into_iter().map(Some).collect();
        let extents = entries
            .iter()
            .zip(starts)
            .map(|(&(_, _, f), start)| (start, slots[f].take().unwrap()))
            .collect();
        Ok(Self {
            meta,
            extents,
            data_offset: meta_size,
            // Past 2**64 bytes, the size the reference gives can't be held, nor any read reach it.
            size: u64::try_from(u128::from(meta_size) + data_offset).unwrap_or(u64::MAX),
        })
    }

    /// The files of the image, each with where its data starts from the start of the file data.
    pub fn extents(&self) -> &[(u64, RomFile<T>)] {
        &self.extents
    }

    /// `size` bytes from `offset`; past the end of the image, zeros. `read_file(file, offset, size)`
    /// reads from a file's data.
    pub fn read<E>(
        &self,
        offset: u64,
        size: u64,
        mut read_file: impl FnMut(&RomFile<T>, u64, u64) -> Result<Vec<u8>, E>,
    ) -> Result<Vec<u8>, E> {
        // Offsets in 128 bits, as a read may end past 2**64 bytes.
        let mut out = Vec::new();
        let mut offset = u128::from(offset);
        let end = offset + u128::from(size);
        let data_offset = u128::from(self.data_offset);
        if offset < data_offset {
            let stop = end.min(data_offset);
            out.extend_from_slice(&self.meta[offset as usize..stop as usize]);
            offset = stop;
        }
        while offset < end {
            let rel = offset - data_offset;
            // The last file that starts at or before rel; a file of no bytes holds none.
            let after = self
                .extents
                .partition_point(|(start, _)| u128::from(*start) <= rel);
            let holder = after
                .checked_sub(1)
                .map(|i| &self.extents[i])
                .filter(|(start, f)| rel < u128::from(*start) + u128::from(f.size));
            let Some((start, f)) = holder else {
                let gap = match self.extents.get(after) {
                    Some((next, _)) => (end - offset).min(u128::from(*next) - rel),
                    None => end - offset,
                };
                out.resize(out.len() + gap as usize, 0);
                offset += gap;
                continue;
            };
            let within = rel - u128::from(*start);
            let n = (end - offset).min(u128::from(f.size) - within);
            // Both fit in 64 bits: within is below the file's size, and n no more than the read's.
            out.extend_from_slice(&read_file(f, within as u64, n as u64)?);
            offset += n;
        }
        Ok(out)
    }
}
