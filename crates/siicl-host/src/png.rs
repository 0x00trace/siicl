//! PNG writer for frames read back from the GPU.
//!
//! One IHDR, one zlib-compressed IDAT whose rows all use filter 0, and IEND. Eight bits per channel:
//! RGBA (colour type 6) or RGB (colour type 2). sRGB surfaces are written as stored.

use std::fmt;
use std::io;
use std::path::Path;

use crate::paths;

pub const SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PngError(pub String);

impl fmt::Display for PngError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PngError {}

impl From<PngError> for io::Error {
    fn from(err: PngError) -> Self {
        io::Error::new(io::ErrorKind::InvalidInput, err)
    }
}

/// One PNG chunk: length, type, data and the CRC-32 of type and data.
pub fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut crc = crc32fast::Hasher::new();
    crc.update(kind);
    crc.update(data);
    let mut out = Vec::with_capacity(12 + data.len());
    out.extend_from_slice(
        &u32::try_from(data.len())
            .expect("PNG chunk under 4 GiB")
            .to_be_bytes(),
    );
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc.finalize().to_be_bytes());
    out
}

/// Encode `height` rows of `width` pixels of `channels` bytes (4 RGBA, 3 RGB), top row first, with
/// zlib at `level` (0 to 9; Python's writer uses 6).
pub fn encode_level(
    width: u32,
    height: u32,
    pixels: &[u8],
    channels: u8,
    level: u8,
) -> Result<Vec<u8>, PngError> {
    let colour_type = match channels {
        3 => 2,
        4 => 6,
        _ => {
            return Err(PngError(format!(
                "PNG writer takes 3 or 4 channels, not {channels}"
            )));
        }
    };
    if width == 0 || height == 0 {
        return Err(PngError(format!(
            "PNG size must be positive, not {width}x{height}"
        )));
    }
    let too_large = || PngError(format!("PNG size {width}x{height}x{channels} is too large"));
    let stride = (width as usize)
        .checked_mul(channels as usize)
        .ok_or_else(too_large)?;
    let needed = stride.checked_mul(height as usize).ok_or_else(too_large)?;
    if pixels.len() < needed {
        return Err(PngError(format!(
            "{} bytes for {width}x{height}x{channels} needs {needed}",
            pixels.len()
        )));
    }
    let mut raw = Vec::with_capacity((stride + 1) * height as usize);
    for row in pixels[..needed].chunks_exact(stride) {
        raw.push(0); // each row starts with its filter type byte, 0 (none)
        raw.extend_from_slice(row);
    }
    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    header.extend_from_slice(&[8, colour_type, 0, 0, 0]);
    let mut out = SIGNATURE.to_vec();
    out.extend(chunk(b"IHDR", &header));
    out.extend(chunk(
        b"IDAT",
        &miniz_oxide::deflate::compress_to_vec_zlib(&raw, level),
    ));
    out.extend(chunk(b"IEND", b""));
    Ok(out)
}

/// [`encode_level`] at level 6, as Python's writer.
pub fn encode(width: u32, height: u32, pixels: &[u8], channels: u8) -> Result<Vec<u8>, PngError> {
    encode_level(width, height, pixels, channels, 6)
}

/// Write the image to `path`, creating its folder. A link at `path` is replaced by the image, not
/// followed ([`paths::write_file`]).
pub fn write(path: &Path, width: u32, height: u32, pixels: &[u8], channels: u8) -> io::Result<()> {
    let data = encode(width, height, pixels, channels)?;
    if let Some(folder) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(folder)?;
    }
    paths::write_file(path, &data)
}
