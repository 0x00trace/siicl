//! Synthetic dumps, NSO executables, ZBIC frames and NPDMs for tests, built as tests/builders.py builds
//! them. Tests never use real game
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

/// What [`build_nso`] builds: three segments, compressed with LZ4 or ZBIC or stored as they are.
pub struct NsoSpec<'a> {
    pub text: &'a [u8],
    pub rodata: &'a [u8],
    pub data: &'a [u8],
    pub compress: bool,
    pub zbic: bool,
    pub hashed: bool,
    pub bss: u32,
    pub module_id: [u8; 32],
}

impl<'a> NsoSpec<'a> {
    pub fn new(text: &'a [u8]) -> Self {
        Self {
            text,
            rodata: b"ro",
            data: b"data",
            compress: true,
            zbic: false,
            hashed: true,
            bss: 0x1000,
            module_id: [0x11; 32],
        }
    }

    pub fn build(&self) -> Vec<u8> {
        build_nso(self)
    }
}

/// An NSO executable, laid out as tests/builders.py lays it out.
pub fn build_nso(spec: &NsoSpec) -> Vec<u8> {
    let segs = [spec.text, spec.rodata, spec.data];
    let stored: Vec<Vec<u8>> = segs
        .iter()
        .map(|s| match (spec.compress, spec.zbic) {
            (false, _) => s.to_vec(),
            (true, true) => zbic_compress(s, 3, &mut ZbicStats::default()),
            (true, false) => crate::lz4::compress_block(s),
        })
        .collect();
    let mut header = vec![0u8; 0x100];
    header[0..4].copy_from_slice(b"NSO0");
    let flags = if spec.compress { 0b111 } else { 0 }
        | if spec.hashed { 0b111000 } else { 0 }
        | if spec.zbic { 0x80 } else { 0 };
    put_u32(&mut header, 0x0C, flags);
    let (mut file_off, mut mem_off) = (0x100usize, 0usize);
    for (i, s) in segs.iter().enumerate() {
        put_u32(&mut header, 0x10 + i * 0x10, file_off as u32);
        put_u32(&mut header, 0x14 + i * 0x10, mem_off as u32);
        put_u32(&mut header, 0x18 + i * 0x10, s.len() as u32);
        file_off += stored[i].len();
        mem_off += (s.len() + 0xFFF) & !0xFFF;
    }
    put_u32(&mut header, 0x3C, spec.bss);
    header[0x40..0x60].copy_from_slice(&spec.module_id);
    for (i, s) in stored.iter().enumerate() {
        put_u32(&mut header, 0x60 + i * 4, s.len() as u32);
    }
    for (i, s) in segs.iter().enumerate() {
        header[0xA0 + i * 0x20..0xC0 + i * 0x20].copy_from_slice(&Sha256::digest(s));
    }
    for s in stored {
        header.extend_from_slice(&s);
    }
    header
}

// ZBIC (NSO flag bit 7) is Zstandard whose FSE table descriptions use binary interpolative coding.
// The tests build ZBIC frames by compressing with standard Zstandard and recoding each table
// description, with code kept apart from siicl_dump::zbic so that a misreading of the format there
// can't cancel out here.

/// Bits read from the lowest up; past the end of the data, zeros.
struct Bits<'a> {
    data: &'a [u8],
    start: usize,
    bit: usize,
}

impl Bits<'_> {
    fn peek(&self, n: u32) -> u64 {
        (0..n as usize).fold(0, |acc, k| {
            let at = self.start * 8 + self.bit + k;
            let b = self
                .data
                .get(at / 8)
                .map_or(0, |byte| (byte >> (at % 8)) & 1);
            acc | (u64::from(b) << k)
        })
    }

    fn take(&mut self, n: u32) -> u64 {
        let v = self.peek(n);
        self.bit += n as usize;
        v
    }

    fn end(&self) -> usize {
        self.start + self.bit.div_ceil(8)
    }
}

/// A standard FSE table description read back: (counts, table log, end position).
pub fn read_zstd_counts(data: &[u8], pos: usize) -> (Vec<i64>, u32, usize) {
    let mut bits = Bits {
        data,
        start: pos,
        bit: 0,
    };
    let table_log = bits.take(4) as u32 + 5;
    let mut remaining = (1i64 << table_log) + 1;
    let mut threshold = 1i64 << table_log;
    let mut nbits = table_log + 1;
    let mut counts = Vec::new();
    let mut previous_zero = false;
    while remaining > 1 {
        if previous_zero {
            loop {
                let repeat = bits.take(2);
                counts.extend(std::iter::repeat_n(0, repeat as usize));
                if repeat != 3 {
                    break;
                }
            }
        }
        let most = 2 * threshold - 1 - remaining;
        let mut count = if (bits.peek(nbits - 1) as i64) < most {
            bits.take(nbits - 1) as i64
        } else {
            let c = bits.take(nbits) as i64;
            if c >= threshold { c - most } else { c }
        };
        count -= 1;
        remaining -= count.abs();
        counts.push(count);
        previous_zero = count == 0;
        while remaining < threshold {
            nbits -= 1;
            threshold >>= 1;
        }
    }
    (counts, table_log, bits.end())
}

fn bic_traversal(lo: usize, hi: usize, out: &mut Vec<(usize, usize, usize)>) {
    if hi - lo < 2 {
        return;
    }
    let mid = (lo + hi) / 2;
    out.push((mid, lo, hi));
    bic_traversal(mid, hi, out);
    bic_traversal(lo, mid, out);
}

/// Normalized counts coded as a ZBIC table description.
pub fn bic_counts(counts: &[i64], table_log: u32, low_prob: bool) -> Vec<u8> {
    let max_symbol = counts.len() as u64 - 1;
    assert!((1..=52).contains(&max_symbol));
    assert_eq!(counts.iter().map(|c| c.abs()).sum::<i64>(), 1 << table_log);
    let lp = i64::from(low_prob);
    let mut cum = vec![0i64];
    for c in counts {
        cum.push(cum.last().unwrap() + c + lp);
    }
    let size = 1usize << (64 - max_symbol.leading_zeros());
    let last = *cum.last().unwrap();
    cum.resize(size + 1, last);
    let total = cum[size] - if low_prob { max_symbol as i64 + 1 } else { 0 };
    // Digits in the order the decoder takes them, each with its radix.
    let mut digits: Vec<(u128, u128)> = vec![
        (u128::from(max_symbol - 1), 52),
        (u128::from(table_log - 5), 8),
        ((total - 1) as u128, 1 << table_log),
    ];
    let mut order = Vec::new();
    bic_traversal(0, size, &mut order);
    order.push((0, 0, 1));
    for (mid, lo, hi) in order {
        if cum[lo] != cum[hi] {
            digits.push((
                (cum[mid] - cum[lo]) as u128,
                (cum[hi] - cum[lo] + 1) as u128,
            ));
        }
    }
    // Encoders write the digits backward, spilling a byte whenever the state would pass
    // 2**48 + 2**32, as the encoder in Atmosphere's zstd does. That rule loses a few tables (the
    // decoder refills differently), so check each result and try again from another final state,
    // which the decoder ignores.
    let radices: Vec<u128> = digits.iter().map(|&(_, r)| r).collect();
    let want: Vec<u128> = digits.iter().map(|&(d, _)| d).collect();
    for fin in std::iter::once(0).chain((1u128 << 40)..(1 << 40) + 64) {
        let mut out = Vec::new();
        let mut state = fin;
        for &(digit, radix) in digits.iter().rev() {
            while (digit + radix * state) >> 32 > 0x10000 {
                out.push(state as u8);
                state >>= 8;
            }
            state = digit + radix * state;
        }
        while state != 0 {
            out.push(state as u8);
            state >>= 8;
        }
        if out.len() < 128 && read_digits(&out, &radices).as_deref() == Some(&want[..]) {
            let mut desc = vec![(u8::from(low_prob) << 7) | out.len() as u8];
            desc.extend_from_slice(&out);
            return desc;
        }
    }
    panic!("cannot code the counts {counts:?} at table log {table_log}");
}

/// The digits a ZBIC decoder takes from a description's bytes, or None if bytes are left over.
fn read_digits(body: &[u8], radices: &[u128]) -> Option<Vec<u128>> {
    let mut left = body.len();
    let mut refill = |mut value: u128| {
        while left > 0 && value < 1 << 40 {
            left -= 1;
            value = (value << 8) | u128::from(body[left]);
        }
        value
    };
    let mut value = refill(0);
    let mut digits = Vec::new();
    for &radix in radices {
        digits.push(value % radix);
        value = refill(value / radix);
    }
    (left == 0).then_some(digits)
}

/// How many table descriptions of each kind [`zbic_compress`] recoded.
#[derive(Debug, Default, Clone)]
pub struct ZbicStats {
    pub blocks: usize,
    pub huffman: usize,
    pub sequence: usize,
    pub low_prob: usize,
    pub zero_runs: usize,
}

fn recode(data: &[u8], pos: usize, low_prob: bool, stats: &mut ZbicStats) -> (Vec<u8>, usize) {
    let (counts, table_log, end) = read_zstd_counts(data, pos);
    let low_prob = low_prob || counts.iter().any(|&c| c < 0);
    stats.low_prob += usize::from(low_prob);
    stats.zero_runs += usize::from(counts.contains(&0));
    (bic_counts(&counts, table_log, low_prob), end)
}

fn le_int(b: &[u8]) -> u64 {
    b.iter().rev().fold(0, |acc, &x| (acc << 8) | u64::from(x))
}

const LIT_FORMATS: [(usize, u32); 4] = [(3, 10), (3, 10), (4, 14), (5, 18)];

fn recode_block(b: &[u8], stats: &mut ZbicStats) -> Vec<u8> {
    let mut out = Vec::new();
    let (kind, mut fmt) = (b[0] & 3, usize::from((b[0] >> 2) & 3));
    let mut pos;
    if kind < 2 {
        let head = [1, 2, 1, 3][fmt];
        let regen = le_int(&b[..head]) >> if fmt == 0 || fmt == 2 { 3 } else { 4 };
        pos = head + if kind == 0 { regen as usize } else { 1 };
        out.extend_from_slice(&b[..pos]);
    } else {
        let (head, width) = LIT_FORMATS[fmt];
        let fields = le_int(&b[..head]) >> 4;
        let (regen, comp) = (fields & ((1 << width) - 1), (fields >> width) as usize);
        let mut lits = b[head..head + comp].to_vec();
        pos = head + comp;
        if kind == 2 && lits[0] < 128 {
            let (table, end) = recode(&lits, 1, false, stats);
            stats.huffman += 1;
            let mut weights = table;
            weights.extend_from_slice(&lits[end..1 + usize::from(lits[0])]);
            assert!(weights.len() < 128);
            let mut new = vec![weights.len() as u8];
            new.extend_from_slice(&weights);
            new.extend_from_slice(&lits[1 + usize::from(lits[0])..]);
            lits = new;
        }
        while fmt != 0 && regen.max(lits.len() as u64) >= 1 << LIT_FORMATS[fmt].1 {
            fmt += 1;
        }
        let (head, width) = LIT_FORMATS[fmt];
        let fields =
            u64::from(kind) | (fmt as u64) << 2 | regen << 4 | (lits.len() as u64) << (4 + width);
        out.extend_from_slice(&fields.to_le_bytes()[..head]);
        out.extend_from_slice(&lits);
    }
    let mut nseq = usize::from(b[pos]);
    if nseq == 0 {
        out.extend_from_slice(&b[pos..]);
        return out;
    }
    let head = if nseq < 128 {
        1
    } else if nseq < 255 {
        nseq = ((nseq - 128) << 8) + usize::from(b[pos + 1]);
        2
    } else {
        nseq = usize::from(b[pos + 1]) + (usize::from(b[pos + 2]) << 8) + 0x7F00;
        3
    };
    let modes = b[pos + head];
    out.extend_from_slice(&b[pos..=pos + head]);
    pos += head + 1;
    for shift in [6, 4, 2] {
        match (modes >> shift) & 3 {
            1 => {
                out.push(b[pos]);
                pos += 1;
            }
            2 => {
                let (table, end) = recode(b, pos, nseq >= 2048, stats);
                stats.sequence += 1;
                out.extend_from_slice(&table);
                pos = end;
            }
            _ => {}
        }
    }
    out.extend_from_slice(&b[pos..]);
    out
}

/// Data compressed as one ZBIC frame at a Zstandard level; `stats` counts the table descriptions
/// recoded.
pub fn zbic_compress(data: &[u8], level: i32, stats: &mut ZbicStats) -> Vec<u8> {
    let src = zstd::bulk::compress(data, level).unwrap();
    let fhd = src[4];
    let single = fhd & 0x20 != 0;
    let mut pos = 5
        + usize::from(!single)
        + [0, 1, 2, 4][usize::from(fhd & 3)]
        + [usize::from(single), 2, 4, 8][usize::from(fhd >> 6)];
    let mut out = b"ZBIC".to_vec();
    out.extend_from_slice(&src[4..pos]);
    loop {
        let word = le_int(&src[pos..pos + 3]);
        let (last, kind, size) = (word & 1, (word >> 1) & 3, (word >> 3) as usize);
        let len = if kind == 1 { 1 } else { size };
        let body = &src[pos + 3..pos + 3 + len];
        if kind == 2 {
            let body = recode_block(body, stats);
            stats.blocks += 1;
            let word = last | kind << 1 | (body.len() as u64) << 3;
            out.extend_from_slice(&word.to_le_bytes()[..3]);
            out.extend_from_slice(&body);
        } else {
            // raw or RLE: an RLE block's size is the size it regenerates
            out.extend_from_slice(&src[pos..pos + 3 + len]);
        }
        pos += 3 + len;
        if last != 0 {
            break;
        }
    }
    out.extend_from_slice(&src[pos..]);
    out
}

/// EnableSystemCalls descriptors that allow `svcs`.
pub fn kac_svcs(svcs: &[u32]) -> Vec<u32> {
    let mut groups = std::collections::BTreeMap::new();
    for s in svcs {
        *groups.entry(s / 24).or_insert(0u32) |= 1 << (s % 24);
    }
    groups
        .into_iter()
        .map(|(index, mask)| (index << 29) | (mask << 5) | 0b1111)
        .collect()
}

/// What [`build_npdm`] builds.
pub struct NpdmSpec<'a> {
    pub svcs: &'a [u32],
    pub services: &'a [(&'a str, bool)],
    pub program_id: u64,
    pub name: &'a str,
    pub acid_svcs: Option<&'a [u32]>,
}

impl Default for NpdmSpec<'_> {
    fn default() -> Self {
        Self {
            svcs: &[0x01, 0x21, 0x80],
            services: &[("fsp-srv", false), ("my:srv", true)],
            program_id: TITLE_ID,
            name: "Application",
            acid_svcs: None,
        }
    }
}

impl NpdmSpec<'_> {
    pub fn build(&self) -> Vec<u8> {
        build_npdm(self)
    }
}

fn words(list: &[u32]) -> Vec<u8> {
    list.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// An NPDM, laid out as tests/builders.py lays it out.
pub fn build_npdm(spec: &NpdmSpec) -> Vec<u8> {
    let mut kac = vec![(3 << 24) | (24 << 10) | (59 << 4) | 0b0111]; // ThreadInfo
    kac.extend(kac_svcs(spec.svcs));
    kac.extend([
        (6 << 14) | 0x1FFF,              // MiscParams: program type 6
        (20 << 19) | (5 << 15) | 0x3FFF, // KernelVersion 20.5
        (1023 << 16) | 0x7FFF,           // HandleTableSize
        (1 << 17) | 0xFFFF,              // MiscFlags
        0xFFFF_FFFF,                     // padding
    ]);
    let kac_raw = words(&kac);
    let mut sac = Vec::new();
    for &(name, server) in spec.services {
        sac.push((name.len() as u8 - 1) | if server { 0x80 } else { 0 });
        sac.extend_from_slice(name.as_bytes());
    }
    let mut fac = vec![1, 0, 0, 0];
    fac.extend_from_slice(&0x8000_0000_0000_0001u64.to_le_bytes());
    fac.extend(words(&[0x1C, 0, 0x1C, 0]));

    let mut aci = vec![0u8; 0x40];
    aci[0..4].copy_from_slice(b"ACI0");
    put_u64(&mut aci, 0x10, spec.program_id);
    let fac_off = 0x40;
    let sac_off = fac_off + fac.len();
    let kac_off = align16(sac_off + sac.len());
    for (i, v) in [
        fac_off,
        fac.len(),
        sac_off,
        sac.len(),
        kac_off,
        kac_raw.len(),
    ]
    .into_iter()
    .enumerate()
    {
        put_u32(&mut aci, 0x20 + 4 * i, v as u32);
    }
    aci.extend_from_slice(&fac);
    aci.extend_from_slice(&sac);
    aci.resize(kac_off, 0);
    aci.extend_from_slice(&kac_raw);

    let acid_list = match spec.acid_svcs {
        None => kac.clone(),
        Some(svcs) => {
            let mut list = vec![kac[0]];
            list.extend(kac_svcs(svcs));
            list
        }
    };
    let acid_kac = words(&acid_list);
    let mut acid = vec![0u8; 0x240];
    acid[0x200..0x204].copy_from_slice(b"ACID");
    put_u64(&mut acid, 0x210, spec.program_id);
    put_u64(&mut acid, 0x218, spec.program_id);
    for (i, v) in [0x240, 0, 0x240, 0, 0x240, acid_kac.len() as u32]
        .into_iter()
        .enumerate()
    {
        put_u32(&mut acid, 0x220 + 4 * i, v);
    }
    acid.extend_from_slice(&acid_kac);

    let mut meta = vec![0u8; 0x80];
    meta[0..4].copy_from_slice(b"META");
    meta[0x0C] = 0x37;
    meta[0x0E] = 44;
    put_u32(&mut meta, 0x18, 1);
    put_u32(&mut meta, 0x1C, 0x10_0000);
    meta[0x20..0x20 + spec.name.len()].copy_from_slice(spec.name.as_bytes());
    let aci_off = 0x80;
    let acid_off = align16(aci_off + aci.len());
    for (i, v) in [aci_off, aci.len(), acid_off, acid.len()]
        .into_iter()
        .enumerate()
    {
        put_u32(&mut meta, 0x70 + 4 * i, v as u32);
    }
    meta.extend_from_slice(&aci);
    meta.resize(acid_off, 0);
    meta.extend_from_slice(&acid);
    meta
}
