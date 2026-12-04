//! LZ4 blocks: the raw blocks of NSO segments, and the linked blocks of the game archive.
//!
//! These are raw LZ4 blocks, not LZ4 frames, so the `lz4` command cannot read them.

use std::fmt;

/// LZ4 matches reach back at most 64 KiB.
pub const WINDOW: usize = 0x10000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lz4Error(pub String);

impl fmt::Display for Lz4Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Lz4Error {}

/// The largest size liblz4 takes, an int: the Python reference refuses anything larger.
const INT_MAX: usize = 0x7FFF_FFFF;

/// Decompress one raw LZ4 block that must decode to exactly `size` bytes.
pub fn decompress_block(src: &[u8], size: usize) -> Result<Vec<u8>, Lz4Error> {
    if size > INT_MAX || src.len() > INT_MAX {
        return Err(Lz4Error("LZ4 block is larger than liblz4 supports".into()));
    }
    let mut out = vec![0; size];
    let n = lz4_flex::block::decompress_into(src, &mut out)
        .map_err(|err| Lz4Error(format!("LZ4 block is damaged: {err}")))?;
    if n != size {
        return Err(Lz4Error(format!(
            "LZ4 block decoded to {n} bytes, expected {size}"
        )));
    }
    Ok(out)
}

/// Compress `src` into one raw LZ4 block.
pub fn compress_block(src: &[u8]) -> Vec<u8> {
    lz4_flex::block::compress(src)
}

/// Decompress LZ4 blocks written in linked mode into one buffer of `size` bytes.
///
/// Each block decodes to at most `block_size` bytes and may copy from up to 64 KiB of the output
/// before it, so the blocks must be decoded in order.
pub fn decompress_linked<'a>(
    blocks: impl IntoIterator<Item = &'a [u8]>,
    size: usize,
    block_size: usize,
) -> Result<Vec<u8>, Lz4Error> {
    if size > INT_MAX {
        return Err(Lz4Error("output is larger than liblz4 supports".into()));
    }
    let mut out = vec![0; size];
    let mut pos = 0;
    for block in blocks {
        if pos >= size {
            return Err(Lz4Error(
                "more LZ4 blocks than the output size allows".into(),
            ));
        }
        let (history, rest) = out.split_at_mut(pos);
        let window = pos.min(WINDOW);
        let dst = &mut rest[..block_size.min(size - pos)];
        let got = match lz4_flex::block::decompress_into_with_dict(
            block,
            dst,
            &history[pos - window..],
        ) {
            Ok(got) if got > 0 => got,
            _ => {
                return Err(Lz4Error(format!(
                    "LZ4 block at output offset {pos} is damaged"
                )));
            }
        };
        pos += got;
    }
    if pos != size {
        return Err(Lz4Error(format!(
            "LZ4 blocks decoded to {pos} bytes, expected {size}"
        )));
    }
    Ok(out)
}

/// Compress `data` into LZ4 blocks in linked mode (the inverse of [`decompress_linked`]).
pub fn compress_linked(data: &[u8], block_size: usize) -> Vec<Vec<u8>> {
    assert!(block_size > 0, "LZ4 blocks need a block size above 0");
    (0..data.len())
        .step_by(block_size)
        .map(|pos| {
            let end = (pos + block_size).min(data.len());
            lz4_flex::block::compress_with_dict(&data[pos..end], &data[pos - pos.min(WINDOW)..pos])
        })
        .collect()
}

/// Decode only the first `n` bytes of an LZ4 block, as liblz4's `LZ4_decompress_safe_partial` does:
/// fewer if the block holds fewer, and what the block's first bytes hold if it is cut short. The
/// block's matches may not reach before its start.
pub fn decompress_head(block: &[u8], n: usize) -> Result<Vec<u8>, Lz4Error> {
    let damaged = || Lz4Error("LZ4 block is damaged".into());
    if n == 0 {
        return Ok(Vec::new());
    }
    if block.is_empty() {
        return Err(damaged());
    }
    // liblz4's limits, which can lie before the start of a short block or output, so signed.
    let iend = block.len() as isize;
    let oend = n as isize;
    let byte = |pos: usize| block.get(pos).copied().ok_or_else(damaged);
    // A length's extra bytes, added up to the first that is not 255, read no further than `limit`.
    let extra = |pos: &mut usize, limit: isize, first_check: bool| -> Result<usize, Lz4Error> {
        if first_check && *pos as isize >= limit {
            return Err(damaged());
        }
        let mut len = 0;
        loop {
            let s = byte(*pos)?;
            *pos += 1;
            len += usize::from(s);
            if *pos as isize > limit {
                return Err(damaged());
            }
            if s != 255 {
                return Ok(len);
            }
        }
    };
    let mut out: Vec<u8> = Vec::with_capacity(n);
    let mut pos = 0usize;
    loop {
        let token = byte(pos)?;
        pos += 1;
        let mut literals = usize::from(token >> 4);
        if literals == 15 {
            literals += extra(&mut pos, iend - 15, true)?;
        }
        let op = out.len();
        if (op + literals) as isize > oend - 12 || (pos + literals) as isize > iend - 8 {
            // Near the end of the block or of the output: the literals stop at either.
            let literals = literals.min(block.len() - pos).min(n - op);
            out.extend_from_slice(&block[pos..pos + literals]);
            pos += literals;
            if out.len() == n || pos as isize >= iend - 2 {
                break;
            }
        } else {
            out.extend_from_slice(&block[pos..pos + literals]);
            pos += literals;
        }
        let offset = usize::from(u16::from_le_bytes([byte(pos)?, byte(pos + 1)?]));
        pos += 2;
        let mut matched = usize::from(token & 15);
        if matched == 15 {
            // liblz4 1.11 stops a match length 6 bytes before the end of the block.
            matched += extra(&mut pos, iend - 6, false)?;
        }
        matched += 4;
        if offset == 0 || offset > out.len() {
            return Err(damaged());
        }
        let take = matched.min(n - out.len());
        for _ in 0..take {
            out.push(out[out.len() - offset]);
        }
        if out.len() == n {
            break;
        }
    }
    Ok(out)
}
