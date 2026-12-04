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

/// Decompress one raw LZ4 block that must decode to exactly `size` bytes.
pub fn decompress_block(src: &[u8], size: usize) -> Result<Vec<u8>, Lz4Error> {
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

/// Decode only the first `n` bytes of an LZ4 block (fewer if the block holds fewer), as liblz4's
/// `LZ4_decompress_safe_partial` does. The block's matches may not reach before its start.
pub fn decompress_head(block: &[u8], n: usize) -> Result<Vec<u8>, Lz4Error> {
    let damaged = || Lz4Error("LZ4 block is damaged".into());
    let mut out = Vec::with_capacity(n);
    let mut pos = 0;
    // A length: the 4 bits of the token, and while those are 15, the bytes that follow, added up
    // to the first that is not 255.
    let length = |nibble: usize, pos: &mut usize| -> Result<usize, Lz4Error> {
        let mut len = nibble;
        if nibble == 15 {
            loop {
                let byte = *block.get(*pos).ok_or_else(damaged)?;
                *pos += 1;
                len += usize::from(byte);
                if byte != 255 {
                    break;
                }
            }
        }
        Ok(len)
    };
    while out.len() < n {
        let token = *block.get(pos).ok_or_else(damaged)?;
        pos += 1;
        let literals = length(usize::from(token >> 4), &mut pos)?;
        let take = literals.min(n - out.len());
        out.extend_from_slice(block.get(pos..pos + take).ok_or_else(damaged)?);
        pos += literals;
        if out.len() >= n || pos == block.len() {
            break; // the last sequence has only literals
        }
        let offset = usize::from(u16::from_le_bytes(
            block
                .get(pos..pos + 2)
                .ok_or_else(damaged)?
                .try_into()
                .unwrap(),
        ));
        pos += 2;
        if offset == 0 || offset > out.len() {
            return Err(damaged());
        }
        let matched = length(usize::from(token & 15), &mut pos)? + 4;
        for _ in 0..matched.min(n - out.len()) {
            out.push(out[out.len() - offset]);
        }
    }
    Ok(out)
}
