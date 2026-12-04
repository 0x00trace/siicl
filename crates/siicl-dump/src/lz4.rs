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
    let n = decode_safe(src, &mut out, 0, size, 0);
    if n != size as isize {
        return Err(Lz4Error(format!(
            "LZ4 block decoded to {n} bytes, expected {size}"
        )));
    }
    Ok(out)
}

/// Room liblz4's decoder keeps before the end of the output for its fast loop.
const FASTLOOP_SAFE_DISTANCE: isize = 64;
const MIN_MATCH: usize = 4;
const LAST_LITERALS: isize = 5;
const MF_LIMIT: isize = 12;
/// liblz4's error codes: a damaged block, an output too small for it, an offset before the output.
const MALFORMED: isize = -1;
const DST_TOO_SMALL: isize = -2;
const OFFSET_ERROR: isize = -3;

/// Decode one LZ4 block into `buf[start..start + out_size]` as LZ4_decompress_safe of liblz4 1.11.1,
/// the library the Python reference loads on Linux, does, with matches reaching back to
/// `low_prefix`: its fast loop, its shortcuts and its checks, so that the blocks it refuses are
/// refused here, and the result is the number it returns: the bytes written, or its error code.
fn decode_safe(
    src: &[u8],
    buf: &mut [u8],
    start: usize,
    out_size: usize,
    low_prefix: usize,
) -> isize {
    if out_size == 0 {
        return match src {
            [0] => 0,
            _ if src.len() > 1 => DST_TOO_SMALL,
            _ => MALFORMED,
        };
    }
    if src.is_empty() {
        return MALFORMED;
    }
    // Positions as liblz4's pointers, which can lie before the start of a short block or output.
    let iend = src.len() as isize;
    let oend = (start + out_size) as isize;
    let low_prefix = low_prefix as isize;
    let short_iend = iend - 14 - 2;
    let short_oend = oend - 14 - 18;
    let mut ip: isize = 0;
    let mut op = start as isize;

    // A length's extra bytes, added up to the first that is not 255, each read before limit.
    let extra = |ip: &mut isize, limit: isize| -> Option<usize> {
        let mut len = 0;
        loop {
            if *ip >= limit {
                return None;
            }
            let s = src[*ip as usize];
            *ip += 1;
            len += usize::from(s);
            if s != 255 {
                return Some(len);
            }
        }
    };
    let le16 = |ip: isize| usize::from(src[ip as usize]) | usize::from(src[ip as usize + 1]) << 8;
    let literals = |buf: &mut [u8], op: isize, ip: isize, len: usize| {
        let (o, i) = (op as usize, ip as usize);
        buf[o..o + len].copy_from_slice(&src[i..i + len]);
    };
    // A match, as a forward copy from offset bytes back; an offset of 0 writes zeros, as liblz4's
    // copies do.
    let copy_match = |buf: &mut [u8], op: isize, offset: usize, len: usize| {
        let op = op as usize;
        if offset == 0 {
            buf[op..op + len].fill(0);
        } else {
            for i in op..op + len {
                buf[i] = buf[i - offset];
            }
        }
    };

    // A match the fast loop decoded in full and hands over to the safe loop's checks: its length
    // (MIN_MATCH included) and offset.
    let mut handed_over: Option<(usize, usize)> = None;
    if oend - op >= FASTLOOP_SAFE_DISTANCE {
        loop {
            let token_pos = ip;
            let token = src[ip as usize];
            ip += 1;
            let mut ll = usize::from(token >> 4);
            if ip > iend - 17 {
                // Too close to the input's end: the safe loop restarts this sequence.
                ip = token_pos;
                break;
            }
            if ll == 15 {
                let Some(add) = extra(&mut ip, iend - 15) else {
                    return MALFORMED;
                };
                ll += add;
                if op + ll as isize > oend - 64 || ip + ll as isize > iend - 64 {
                    ip = token_pos;
                    break;
                }
            }
            literals(buf, op, ip, ll);
            ip += ll as isize;
            op += ll as isize;

            let offset = le16(ip);
            ip += 2;
            let mut ml = usize::from(token & 15);
            if ml == 15 {
                let Some(add) = extra(&mut ip, iend - (1 + LAST_LITERALS)) else {
                    return MALFORMED;
                };
                ml += add;
            }
            ml += MIN_MATCH;
            if op + ml as isize >= oend - FASTLOOP_SAFE_DISTANCE {
                handed_over = Some((ml, offset));
                break;
            }
            if op - (offset as isize) < low_prefix {
                return OFFSET_ERROR;
            }
            copy_match(buf, op, offset, ml);
            op += ml as isize;
        }
    }

    loop {
        let (ml, offset) = if let Some(decoded) = handed_over.take() {
            decoded
        } else {
            let token = src[ip as usize];
            ip += 1;
            let mut ll = usize::from(token >> 4);
            let offset;
            if ll != 15 && ip < short_iend && op <= short_oend {
                // The shortcut: literals, then a short match, without the end checks.
                literals(buf, op, ip, ll);
                op += ll as isize;
                ip += ll as isize;
                offset = le16(ip);
                ip += 2;
                let ml = usize::from(token & 15);
                if ml != 15 && offset >= 8 && op - offset as isize >= low_prefix {
                    copy_match(buf, op, offset, ml + MIN_MATCH);
                    op += (ml + MIN_MATCH) as isize;
                    continue;
                }
            } else {
                if ll == 15 {
                    let Some(add) = extra(&mut ip, iend - 15) else {
                        return MALFORMED;
                    };
                    ll += add;
                }
                let cpy = op + ll as isize;
                if cpy > oend - MF_LIMIT || ip + ll as isize > iend - (2 + 1 + LAST_LITERALS) {
                    // The last literals: they must end the block, within the output.
                    if ip + ll as isize != iend || cpy > oend {
                        return if ip + ll as isize <= iend && cpy > oend - MF_LIMIT {
                            DST_TOO_SMALL
                        } else {
                            MALFORMED
                        };
                    }
                    literals(buf, op, ip, ll);
                    op = cpy;
                    break;
                }
                literals(buf, op, ip, ll);
                ip += ll as isize;
                op = cpy;
                offset = le16(ip);
                ip += 2;
            }
            let mut ml = usize::from(token & 15);
            if ml == 15 {
                let Some(add) = extra(&mut ip, iend - (1 + LAST_LITERALS)) else {
                    return MALFORMED;
                };
                ml += add;
            }
            (ml + MIN_MATCH, offset)
        };
        if op - (offset as isize) < low_prefix {
            return OFFSET_ERROR;
        }
        // The last LAST_LITERALS bytes must be literals.
        if op + ml as isize > oend - LAST_LITERALS {
            return DST_TOO_SMALL;
        }
        copy_match(buf, op, offset, ml);
        op += ml as isize;
    }
    op - start as isize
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
        let window = pos.min(WINDOW);
        let got = decode_safe(
            block,
            &mut out,
            pos,
            block_size.min(size - pos),
            pos - window,
        );
        if got <= 0 {
            return Err(Lz4Error(format!(
                "LZ4 block at output offset {pos} is damaged"
            )));
        }
        pos += got as usize;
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
