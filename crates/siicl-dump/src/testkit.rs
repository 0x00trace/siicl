//! Synthetic dumps for tests, built as tests/builders.py builds them. Tests never use real game
//! data (see CLAUDE.md); everything here is made up.

use sha2::{Digest, Sha256};

/// A file of a content: its path ('dir/name', or 'name' at the root), its data, and whether it is
/// stored compressed with zstd.
pub type FileSpec<'a> = (&'a str, &'a [u8], bool);

/// A content after the first: program ID, version, files and metadata records.
pub type UpdateSpec<'a> = (u64, u32, &'a [FileSpec<'a>], &'a [(u32, &'a [u8])]);

/// A content as the builder lays it out: program ID, version, kind, files and metadata records.
type Content<'a> = (u64, u32, u32, &'a [FileSpec<'a>], &'a [(u32, &'a [u8])]);

pub const TITLE_ID: u64 = 0x0400_0000_0000_1000;

/// What [`build_nup`] builds: the first content's files, title ID, metadata, version and kind, and
/// the contents after it, as in a container that holds a game and an update to it.
pub struct NupSpec<'a> {
    pub files: &'a [FileSpec<'a>],
    pub title_id: u64,
    pub metadata: &'a [(u32, &'a [u8])],
    pub version: u32,
    pub kind: u32,
    pub updates: &'a [UpdateSpec<'a>],
}

impl<'a> NupSpec<'a> {
    pub fn new(files: &'a [FileSpec<'a>]) -> Self {
        Self {
            files,
            title_id: TITLE_ID,
            metadata: &[],
            version: 0x20000,
            kind: 0x101,
            updates: &[],
        }
    }

    pub fn build(&self) -> Vec<u8> {
        build_nup(self)
    }
}

#[derive(Default)]
struct Tree<'a> {
    files: Vec<(&'a str, &'a [u8], bool)>,
    dirs: Vec<(&'a str, Tree<'a>)>,
}

enum Child {
    Dir(usize),
    File(usize),
}

struct Builder<'a> {
    strings: Vec<u8>,
    dirs: Vec<((u32, u32), Vec<Child>)>,
    files: Vec<((u32, u32), &'a [u8], bool)>,
}

impl<'a> Builder<'a> {
    fn add(&mut self, name: &str) -> (u32, u32) {
        let off = self.strings.len() as u32;
        self.strings.extend_from_slice(name.as_bytes());
        (off, name.len() as u32)
    }

    /// A directory record and, depth first, those under it: its files before its subdirectories.
    fn emit(&mut self, tree: &Tree<'a>, name: (u32, u32)) -> usize {
        let index = self.dirs.len();
        self.dirs.push((name, Vec::new()));
        for &(file_name, data, compress) in &tree.files {
            let file = self.files.len();
            self.dirs[index].1.push(Child::File(file));
            let name = self.add(file_name);
            self.files.push((name, data, compress));
        }
        for (sub, sub_tree) in &tree.dirs {
            let name = self.add(sub);
            let child = self.emit(sub_tree, name);
            self.dirs[index].1.push(Child::Dir(child));
        }
        index
    }
}

fn align16(n: usize) -> usize {
    (n + 15) & !15
}

fn put<const N: usize>(buf: &mut [u8], off: usize, value: [u8; N]) {
    buf[off..off + N].copy_from_slice(&value);
}

/// A NUP container with the contents `spec` describes, laid out as tests/builders.py lays it out.
pub fn build_nup(spec: &NupSpec) -> Vec<u8> {
    let mut contents: Vec<Content> = vec![(
        spec.title_id,
        spec.version,
        spec.kind,
        spec.files,
        spec.metadata,
    )];
    contents.extend(
        spec.updates
            .iter()
            .map(|&(pid, ver, files, meta)| (pid, ver, 1, files, meta)),
    );

    let mut b = Builder {
        strings: Vec::new(),
        dirs: Vec::new(),
        files: Vec::new(),
    };
    let mut roots = Vec::new();
    for &(_, _, _, files, _) in &contents {
        let mut tree = Tree::default();
        for &(path, data, compress) in files {
            let mut parts: Vec<&str> = path.split('/').collect();
            let name = parts.pop().unwrap();
            let mut node = &mut tree;
            for part in parts {
                let at = match node.dirs.iter().position(|(n, _)| *n == part) {
                    Some(at) => at,
                    None => {
                        node.dirs.push((part, Tree::default()));
                        node.dirs.len() - 1
                    }
                };
                node = &mut node.dirs[at].1;
            }
            node.files.push((name, data, compress));
        }
        roots.push(b.emit(&tree, (0, 0)));
    }
    let n_dirs = b.dirs.len();
    let mut child_list: Vec<u32> = Vec::new();
    let mut firsts = Vec::new();
    for (_, children) in &b.dirs {
        firsts.push(child_list.len() as u32);
        child_list.extend(children.iter().map(|c| match *c {
            Child::Dir(i) => i as u32,
            Child::File(i) => (n_dirs + i) as u32,
        }));
    }

    let dirs_off = 0x30 + contents.len() * 0x40;
    let files_off = dirs_off + n_dirs * 0x18;
    let nodes_off = files_off + b.files.len() * 0x50;
    let str_off = nodes_off + 4 * child_list.len();
    let toc_size = align16(str_off + b.strings.len());
    let data_off = 0x80 + toc_size;

    let mut pos = data_off;
    let mut stored_list = Vec::new();
    for &(_, data, compress) in &b.files {
        let stored = if compress {
            zstd::bulk::compress(data, 3).unwrap()
        } else {
            data.to_vec()
        };
        let len = stored.len();
        stored_list.push((pos, stored));
        pos = align16(pos + len);
    }
    let mut metas = Vec::new();
    for &(_, _, _, _, meta) in &contents {
        let mut block = Vec::new();
        for &(kind, data) in meta {
            block.extend_from_slice(&kind.to_le_bytes());
            block.extend_from_slice(&(data.len() as u32).to_le_bytes());
            block.extend_from_slice(data);
        }
        let at = if block.is_empty() { 0 } else { pos };
        pos += block.len();
        metas.push((at, block));
    }
    let total = pos;

    let mut toc = vec![0u8; toc_size];
    toc[0..4].copy_from_slice(b"TOC\x01");
    put(&mut toc, 4, (contents.len() as u32).to_le_bytes());
    put(&mut toc, 8, (n_dirs as u32).to_le_bytes());
    put(&mut toc, 0x10, (b.files.len() as u64).to_le_bytes());
    put(&mut toc, 0x18, (str_off as u64).to_le_bytes());
    put(&mut toc, 0x20, (b.strings.len() as u64).to_le_bytes());
    for (i, (&(pid, ver, kind, _, _), (&root, (meta_off, block)))) in
        contents.iter().zip(roots.iter().zip(&metas)).enumerate()
    {
        let named = |want: &str| {
            b.dirs[root].1.iter().find_map(|c| match *c {
                Child::Dir(j) => {
                    let (off, len) = b.dirs[j].0;
                    (&b.strings[off as usize..(off + len) as usize] == want.as_bytes())
                        .then_some(j as u32)
                }
                Child::File(_) => None,
            })
        };
        let o = 0x30 + i * 0x40;
        put(&mut toc, o, pid.to_le_bytes());
        put(&mut toc, o + 8, (root as u32).to_le_bytes());
        put(&mut toc, o + 12, named("exefs").unwrap_or(0).to_le_bytes());
        put(&mut toc, o + 16, named("romfs").unwrap_or(0).to_le_bytes());
        put(&mut toc, o + 20, ver.to_le_bytes());
        put(&mut toc, o + 24, kind.to_le_bytes());
        put(&mut toc, o + 0x20, (*meta_off as u64).to_le_bytes());
        put(&mut toc, o + 0x28, (block.len() as u64).to_le_bytes());
    }
    for (i, ((name, children), first)) in b.dirs.iter().zip(&firsts).enumerate() {
        let o = dirs_off + i * 0x18;
        put(&mut toc, o, name.0.to_le_bytes());
        put(&mut toc, o + 4, name.1.to_le_bytes());
        put(&mut toc, o + 8, first.to_le_bytes());
        put(&mut toc, o + 12, (children.len() as u32).to_le_bytes());
    }
    for (i, (&(name, data, compress), (off, stored))) in
        b.files.iter().zip(&stored_list).enumerate()
    {
        let o = files_off + i * 0x50;
        put(&mut toc, o, name.0.to_le_bytes());
        put(&mut toc, o + 4, name.1.to_le_bytes());
        put(&mut toc, o + 8, (data.len() as u64).to_le_bytes());
        put(&mut toc, o + 0x10, (*off as u64).to_le_bytes());
        put(&mut toc, o + 0x18, (stored.len() as u64).to_le_bytes());
        toc[o + 0x20..o + 0x40].copy_from_slice(&Sha256::digest(data));
        put(&mut toc, o + 0x40, u32::from(compress).to_le_bytes());
    }
    for (i, node) in child_list.iter().enumerate() {
        put(&mut toc, nodes_off + 4 * i, node.to_le_bytes());
    }
    toc[str_off..str_off + b.strings.len()].copy_from_slice(&b.strings);

    let mut out = vec![0u8; 0x80];
    out[0..4].copy_from_slice(b"NUP\x01");
    put(&mut out, 4, 0x80u16.to_le_bytes());
    put(&mut out, 6, 1u16.to_le_bytes());
    put(&mut out, 8, 0x80u64.to_le_bytes());
    put(&mut out, 0x10, (toc_size as u64).to_le_bytes());
    out[0x18..0x38].copy_from_slice(&Sha256::digest(&toc));
    put(&mut out, 0x38, (data_off as u64).to_le_bytes());
    put(&mut out, 0x40, (total as u64).to_le_bytes());
    put(&mut out, 0x48, (contents.len() as u32).to_le_bytes());
    out.extend_from_slice(&toc);
    for (off, stored) in &stored_list {
        out.resize(*off, 0);
        out.extend_from_slice(stored);
    }
    for (meta_off, block) in &metas {
        if !block.is_empty() {
            out.resize(*meta_off, 0);
            out.extend_from_slice(block);
        }
    }
    out.resize(total, 0);
    out
}

/// Put the SHA-256 of a container's table of contents back in its header, after a test changed the
/// table.
pub fn rehash_toc(raw: &mut [u8]) {
    let toc_size = u64::from_le_bytes(raw[0x10..0x18].try_into().unwrap()) as usize;
    let digest = Sha256::digest(&raw[0x80..0x80 + toc_size]);
    raw[0x18..0x38].copy_from_slice(&digest);
}

/// Write a little-endian u32 at `off`.
pub fn put_u32(raw: &mut [u8], off: usize, value: u32) {
    put(raw, off, value.to_le_bytes());
}

pub fn get_u32(raw: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(raw[off..off + 4].try_into().unwrap())
}

pub fn get_u64(raw: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(raw[off..off + 8].try_into().unwrap())
}

pub fn put_u64(raw: &mut [u8], off: usize, value: u64) {
    put(raw, off, value.to_le_bytes());
}
