//! ZBIC, the compression of some NSO segments (NSO flag bit 7).
//!
//! ZBIC is Zstandard with one change: each FSE table description, the normalized counts in front
//! of a Huffman weight stream or a sequence code table, is coded with binary interpolative coding
//! (BIC) instead of Zstandard's own count coding. Frames start with the magic `ZBIC` in place of
//! Zstandard's. Everything else, the frame and block headers, literals, Huffman streams and the
//! sequence bitstream, is standard. docs/zbic-format.md describes the BIC table description.
//!
//! [`decompress`] rewrites each BIC table description into Zstandard's coding of the same counts, so
//! the frame becomes a standard Zstandard frame, and decodes that with libzstd.

use std::fmt;
use std::sync::OnceLock;

use zstd::zstd_safe;

pub const MAGIC: &[u8; 4] = b"ZBIC";
pub const ZSTD_MAGIC: &[u8; 4] = b"\x28\xb5\x2f\xfd";

// Largest symbol of each table: Huffman weights, literal lengths, offsets, match lengths.
const MAX_WEIGHT_SYMBOL: u64 = 255;
const MAX_LL: u64 = 35;
const MAX_OF: u64 = 31;
const MAX_ML: u64 = 52;
const MIN_TABLE_LOG: u32 = 5;
/// The largest block content Zstandard allows.
const BLOCK_MAX: usize = 128 << 10;
/// libzstd's streaming decoder refuses windows over 2**27 bytes unless told otherwise. A frame may
/// declare a window larger than its content, and the decoder only fills as much of it as it
/// writes, so allow any window and cap the output instead.
const WINDOW_LOG_MAX: u32 = if cfg!(target_pointer_width = "64") {
    31
} else {
    30
};
/// The decoder keeps at least 40 bits of the BIC number while bytes remain.
const REFILL_BELOW: u64 = 1 << 40;
const CHAR_NUM_RADIX: u64 = 0x34;
/// Output is decoded this many bytes at a time, so a limit is kept without a buffer of its size.
/// libzstd suggests this size (ZSTD_DStreamOutSize) for a streaming decoder's output.
const CHUNK: usize = 128 << 10;

/// The data is not ZBIC, or it is damaged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZbicError(pub String);

impl fmt::Display for ZbicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ZbicError {}

type Result<T> = std::result::Result<T, ZbicError>;

fn err<T>(message: impl Into<String>) -> Result<T> {
    Err(ZbicError(message.into()))
}

/// (middle, first, last) cumulative-count indices in the order BIC codes them.
///
/// The order for 2**n counts is the last 2**n entries: the middle of [0, 2**n], then the upper
/// half before the lower, recursively, and a final (0, 0, 1).
fn bic_order() -> &'static [(usize, usize, usize)] {
    static ORDER: OnceLock<Vec<(usize, usize, usize)>> = OnceLock::new();
    ORDER.get_or_init(|| {
        fn visit(lo: usize, hi: usize, order: &mut Vec<(usize, usize, usize)>) {
            if hi - lo < 2 {
                return;
            }
            let mid = (lo + hi) / 2;
            order.push((mid, lo, hi));
            visit(mid, hi, order);
            visit(lo, mid, order);
        }
        let mut order = Vec::with_capacity(256);
        visit(0, 256, &mut order);
        order.push((0, 0, 1));
        order
    })
}

/// A BIC table description read back: its normalized counts (a count of -1 marks a
/// low-probability symbol), its table log and its length in bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BicTable {
    pub counts: Vec<i64>,
    pub table_log: u32,
    pub length: usize,
}

/// Read a BIC table description at `buf[pos..end]`.
pub fn read_bic_counts(buf: &[u8], pos: usize, end: usize, max_symbol: u64) -> Result<BicTable> {
    if pos >= end {
        return err("table description is empty");
    }
    let head = buf[pos];
    let mut left = usize::from(head & 0x7F); // bytes of the BIC number after the head byte
    let low_prob = i64::from(head >> 7);
    if left + 1 >= end - pos {
        return err("table description runs past its section");
    }

    // The number is read from its last byte toward its first, refilled a byte at a time whenever
    // it falls below 2**40.
    let refill = |mut value: u64, left: &mut usize| {
        while *left > 0 && value < REFILL_BELOW {
            value = (value << 8) | u64::from(buf[pos + *left]);
            *left -= 1;
        }
        value
    };

    let mut value = refill(0, &mut left);
    let char_num = value % CHAR_NUM_RADIX + 1;
    value = refill(value / CHAR_NUM_RADIX, &mut left);
    if char_num > max_symbol {
        return err(format!(
            "table description has {} symbols, more than {}",
            char_num + 1,
            max_symbol + 1
        ));
    }
    let table_log = (value & 7) as u32 + MIN_TABLE_LOG;
    value = refill(value >> 3, &mut left);
    let total = 1u64 << table_log;
    let mut last = value % total + 1;
    if low_prob != 0 {
        last += char_num + 1;
    }
    value = refill(value / total, &mut left);

    // Cumulative counts, decoded at the middles of ever smaller intervals.
    let size = 1usize << (64 - char_num.leading_zeros()); // the power of two above char_num
    let mut cum = vec![0u64; size + 1];
    cum[size] = last;
    for &(mid, first, final_) in &bic_order()[256 - size..] {
        let (lo, hi) = (cum[first], cum[final_]);
        if lo == hi {
            cum[first + 1..final_].fill(lo);
        } else if lo > hi {
            return err("table description is damaged");
        } else {
            let span = hi - lo + 1;
            cum[mid] = value % span + lo;
            value = refill(value / span, &mut left);
        }
    }

    let mut counts = Vec::with_capacity(char_num as usize + 1);
    let mut previous = 0i64;
    let mut remaining = total as i64;
    for &c in &cum[1..char_num as usize + 2] {
        let count = c as i64 - previous - low_prob;
        previous = c as i64;
        counts.push(count);
        remaining -= count.abs();
    }
    if remaining != 0 || left != 0 {
        return err("table description is damaged");
    }
    Ok(BicTable {
        counts,
        table_log,
        length: usize::from(head & 0x7F) + 1,
    })
}

/// Bits written from the lowest up, as Zstandard's forward bitstreams are.
#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    nbits: usize,
}

impl BitWriter {
    fn put(&mut self, value: u64, nbits: u32) {
        // As Python's integers do, a value wider than nbits spills into the bits after it.
        let mut value = u128::from(value) << (self.nbits % 8);
        let mut at = self.nbits / 8;
        while value != 0 {
            if at >= self.bytes.len() {
                self.bytes.resize(at + 1, 0);
            }
            self.bytes[at] |= value as u8;
            value >>= 8;
            at += 1;
        }
        self.nbits += nbits as usize;
    }

    fn finish(mut self) -> Vec<u8> {
        self.bytes.resize(self.nbits.div_ceil(8), 0);
        self.bytes
    }
}

/// Code normalized counts as a Zstandard FSE table description (RFC 8878 4.1.1).
pub fn write_zstd_counts(counts: &[i64], table_log: u32) -> Result<Vec<u8>> {
    let mut out = BitWriter::default();
    let size = 1i64 << table_log;
    let mut remaining = size + 1;
    let mut threshold = size;
    let mut nbits = table_log + 1;
    out.put(u64::from(table_log - MIN_TABLE_LOG), 4);
    let mut symbol = 0;
    let mut previous_zero = false;
    while symbol < counts.len() && remaining > 1 {
        if previous_zero {
            let mut start = symbol;
            while symbol < counts.len() && counts[symbol] == 0 {
                symbol += 1;
            }
            if symbol == counts.len() {
                return err("counts do not fill the table");
            }
            while symbol >= start + 24 {
                start += 24;
                out.put(0xFFFF, 16);
            }
            while symbol >= start + 3 {
                start += 3;
                out.put(3, 2);
            }
            out.put((symbol - start) as u64, 2);
        }
        let mut count = counts[symbol];
        symbol += 1;
        let most = 2 * threshold - 1 - remaining;
        remaining -= count.abs();
        count += 1;
        if count >= threshold {
            count += most;
        }
        out.put(count as u64, nbits - u32::from(count < most));
        previous_zero = count == 1;
        if remaining < 1 {
            return err("counts overfill the table");
        }
        while remaining < threshold {
            nbits -= 1;
            threshold >>= 1;
        }
    }
    if remaining != 1 {
        return err("counts do not fill the table");
    }
    Ok(out.finish())
}

fn convert_table(buf: &[u8], pos: usize, end: usize, max_symbol: u64) -> Result<(Vec<u8>, usize)> {
    let table = read_bic_counts(buf, pos, end, max_symbol)?;
    Ok((
        write_zstd_counts(&table.counts, table.table_log)?,
        pos + table.length,
    ))
}

// Bits of each size field and header bytes of a compressed literals section, by Size_Format.
const LIT_FIELD_BITS: [u32; 4] = [10, 10, 14, 18];
const LIT_HEADER_BYTES: [usize; 4] = [3, 3, 4, 5];

fn le(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .rev()
        .fold(0, |acc, &b| (acc << 8) | u64::from(b))
}

/// Copy the literals section at pos to out, rewriting a Huffman table's counts, and return where
/// the section ends.
pub fn literals(buf: &[u8], pos: usize, end: usize, out: &mut Vec<u8>) -> Result<usize> {
    if pos >= end {
        return err("block has no literals section");
    }
    let kind = buf[pos] & 3;
    let mut size_format = usize::from((buf[pos] >> 2) & 3);
    if kind < 2 {
        // raw or RLE: no table
        let header = [1, 2, 1, 3][size_format];
        if pos + header > end {
            return err("literals section runs past its block");
        }
        let regen = le(&buf[pos..pos + header]) >> if header == 1 { 3 } else { 4 };
        let stop = (pos + header) as u64 + if kind == 0 { regen } else { 1 };
        if stop > end as u64 {
            return err("literals section runs past its block");
        }
        let stop = stop as usize;
        out.extend_from_slice(&buf[pos..stop]);
        return Ok(stop);
    }
    let header = LIT_HEADER_BYTES[size_format];
    let bits = LIT_FIELD_BITS[size_format];
    if pos + header > end {
        return err("literals section runs past its block");
    }
    let fields = le(&buf[pos..pos + header]) >> 4;
    let regen = fields & ((1 << bits) - 1);
    let comp = (fields >> bits) as usize;
    let body = pos + header;
    let stop = body + comp;
    if stop > end {
        return err("literals section runs past its block");
    }
    if kind == 2 && comp == 0 {
        return err("compressed literals section has no Huffman table");
    }
    if kind == 3 || buf[body] >= 128 {
        // treeless, or weights stored directly: no counts
        out.extend_from_slice(&buf[pos..stop]);
        return Ok(stop);
    }
    let weights_size = usize::from(buf[body]);
    let weights_end = body + 1 + weights_size;
    if weights_end > stop {
        return err("Huffman table runs past its literals section");
    }
    let (mut table, rest) = convert_table(buf, body + 1, weights_end, MAX_WEIGHT_SYMBOL)?;
    table.extend_from_slice(&buf[rest..weights_end]);
    if table.len() >= 128 {
        return err("Huffman table is too long for a Zstandard header");
    }
    let new_comp = (comp - weights_size + table.len()) as u64;
    if size_format == 0 {
        if new_comp >= 1 << 10 {
            return err("single-stream literals section is too long for a Zstandard header");
        }
    } else {
        while regen.max(new_comp) >= 1 << LIT_FIELD_BITS[size_format] {
            size_format += 1;
            if size_format > 3 {
                return err("literals section is too long for a Zstandard header");
            }
        }
    }
    let bits = LIT_FIELD_BITS[size_format];
    let fields = u64::from(kind) | (size_format as u64) << 2 | regen << 4 | new_comp << (4 + bits);
    out.extend_from_slice(&fields.to_le_bytes()[..LIT_HEADER_BYTES[size_format]]);
    out.push(table.len() as u8);
    out.extend_from_slice(&table);
    out.extend_from_slice(&buf[weights_end..stop]);
    Ok(stop)
}

/// Rewrite one compressed block's table descriptions in Zstandard's coding.
fn block(buf: &[u8], pos: usize, end: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(end - pos + 64);
    let mut pos = literals(buf, pos, end, &mut out)?;
    if pos >= end {
        return err("block has no sequences section");
    }
    let first = buf[pos];
    if first == 0 {
        out.extend_from_slice(&buf[pos..end]);
        return Ok(out);
    }
    let header = if first < 128 {
        1
    } else if first < 255 {
        2
    } else {
        3
    };
    if pos + header >= end {
        return err("sequences section runs past its block");
    }
    let modes = buf[pos + header];
    out.extend_from_slice(&buf[pos..=pos + header]);
    pos += header + 1;
    for (shift, max_symbol) in [(6, MAX_LL), (4, MAX_OF), (2, MAX_ML)] {
        match (modes >> shift) & 3 {
            1 => {
                // RLE: one byte
                if pos >= end {
                    return err("sequences section runs past its block");
                }
                out.push(buf[pos]);
                pos += 1;
            }
            2 => {
                // FSE table
                let (counts, next) = convert_table(buf, pos, end, max_symbol)?;
                out.extend_from_slice(&counts);
                pos = next;
            }
            _ => {}
        }
    }
    out.extend_from_slice(&buf[pos..end]);
    Ok(out)
}

/// Rewrite ZBIC frames as standard Zstandard frames of the same content.
pub fn to_zstd(data: &[u8]) -> Result<Vec<u8>> {
    let mut frames = Frames::new(data)?;
    let mut out = Vec::new();
    while let Some(frame) = frames.next_frame()? {
        out.extend_from_slice(&frame);
    }
    Ok(out)
}

/// The ZBIC frames of some data, each rewritten as a standard Zstandard frame when it is reached.
struct Frames<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Frames<'a> {
    fn new(data: &'a [u8]) -> Result<Self> {
        if data.is_empty() {
            return err("no ZBIC frame");
        }
        Ok(Self { data, pos: 0 })
    }

    fn next_frame(&mut self) -> Result<Option<Vec<u8>>> {
        let data = self.data;
        let mut pos = self.pos;
        if pos >= data.len() {
            return Ok(None);
        }
        if data.get(pos..pos + 4) != Some(MAGIC.as_slice()) {
            return err("not ZBIC data (magic is not 'ZBIC')");
        }
        if pos + 5 > data.len() {
            return err("frame header is cut off");
        }
        let descriptor = data[pos + 4];
        if descriptor & 0x08 != 0 {
            return err("frame header has its reserved bit set");
        }
        let single_segment = descriptor & 0x20 != 0;
        let content_size_bytes =
            [usize::from(single_segment), 2, 4, 8][usize::from(descriptor >> 6)];
        let header = 5
            + usize::from(!single_segment)
            + [0, 1, 2, 4][usize::from(descriptor & 3)]
            + content_size_bytes;
        if pos + header > data.len() {
            return err("frame header is cut off");
        }
        let mut out = Vec::new();
        out.extend_from_slice(ZSTD_MAGIC);
        out.extend_from_slice(&data[pos + 4..pos + header]);
        pos += header;
        loop {
            if pos + 3 > data.len() {
                return err("block header is cut off");
            }
            let word = le(&data[pos..pos + 3]);
            let (last, kind, size) = (word & 1, (word >> 1) & 3, (word >> 3) as usize);
            let body = pos + 3;
            let stop = body + if kind == 1 { 1 } else { size };
            if kind == 3 {
                return err("block has the reserved type");
            }
            if size > BLOCK_MAX {
                return err(format!("block is larger than {BLOCK_MAX} bytes"));
            }
            if stop > data.len() {
                return err("block runs past the end of the data");
            }
            if kind == 2 {
                let rewritten = block(data, body, stop)?;
                if rewritten.len() > BLOCK_MAX {
                    // Zstandard encoders leave a block uncompressed unless it saves at least 1/256
                    // of its size, so this needs a frame made by hand.
                    return err(format!(
                        "block grows past {BLOCK_MAX} bytes when its tables are recoded"
                    ));
                }
                let word = last | (kind << 1) | ((rewritten.len() as u64) << 3);
                out.extend_from_slice(&word.to_le_bytes()[..3]);
                out.extend_from_slice(&rewritten);
            } else {
                out.extend_from_slice(&data[pos..stop]);
            }
            pos = stop;
            if last != 0 {
                break;
            }
        }
        if descriptor & 0x04 != 0 {
            // content checksum
            if pos + 4 > data.len() {
                return err("frame checksum is cut off");
            }
            out.extend_from_slice(&data[pos..pos + 4]);
            pos += 4;
        }
        self.pos = pos;
        Ok(Some(out))
    }
}

fn damaged(code: usize) -> ZbicError {
    ZbicError(format!(
        "ZBIC data is damaged: Unable to decompress Zstandard data: {}",
        zstd_safe::get_error_name(code)
    ))
}

/// Decompress ZBIC data, refusing to produce more than `max_size` bytes.
pub fn decompress(data: &[u8], max_size: Option<usize>) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut frames = Frames::new(data)?;
    let mut chunk = Vec::new();
    while let Some(frame) = frames.next_frame()? {
        let mut decoder = zstd_safe::DCtx::create();
        decoder
            .set_parameter(zstd_safe::DParameter::WindowLogMax(WINDOW_LOG_MAX))
            .map_err(damaged)?;
        // One byte past the limit, so that output over it shows.
        let limit = max_size.map(|max| (max - out.len()).saturating_add(1));
        let mut input = zstd_safe::InBuffer::around(&frame);
        let mut produced = 0;
        let mut eof = false;
        loop {
            let want = limit.map_or(CHUNK, |limit| (limit - produced).min(CHUNK));
            if want == 0 {
                break;
            }
            if chunk.len() < want {
                chunk.resize(want, 0);
            }
            let mut output = zstd_safe::OutBuffer::around(&mut chunk[..want]);
            let done = decoder.decompress_stream(&mut output, &mut input);
            let got = output.pos();
            out.extend_from_slice(&chunk[..got]);
            produced += got;
            if done.map_err(damaged)? == 0 {
                eof = true;
                break;
            }
            if got < want && input.pos() == frame.len() {
                break;
            }
        }
        if let Some(max) = max_size
            && out.len() > max
        {
            return err(format!("ZBIC data decodes to more than {max} bytes"));
        }
        if !eof {
            return err("ZBIC data is cut off");
        }
    }
    Ok(out)
}
