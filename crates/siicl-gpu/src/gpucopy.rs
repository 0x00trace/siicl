//! The GPU's memory writers: inline-to-memory uploads and the copy engine.
//!
//! The inline-to-memory methods (in the 3D and compute classes and in the inline-to-memory class)
//! take a line length, a line count, a destination and a pitch, then LAUNCH_DMA, then the data as
//! words of LOAD_INLINE_DATA; the bytes reach memory when the last word arrives. The copy engine
//! copies lines of bytes from one GPU address to another on LAUNCH_DMA, with the remap unit
//! optionally rearranging or filling components. Both write guest memory through the engine's
//! executor.
//!
//! Either side of a copy, and the destination of an inline upload, can be a block-linear surface: a
//! GPU address, a width in elements (bytes, or remapped elements of the copy), a height, a depth,
//! the block height and depth in GOBs (log2), a layer (the depth slice copied) and an origin (the
//! element column and row where the rectangle starts). The rectangle's rows go through the rows of
//! blocks they touch: read, untiled, changed, tiled and written back ([`surfaces::untile`] and
//! [`surfaces::tile`]). A surface with a block depth above one GOB is taken for a 3D texture and uses
//! the older GOB order ([`surfaces::legacy_gob`]); a 3D texture one GOB deep would need it too, but
//! the copy's registers do not tell it from a 2D surface. Blocks wider than one GOB are counted and
//! skipped.
//!
//! This is the Python reference's `gpucopy.py`. Method numbers come from NVIDIA's open class headers
//! (cla140.h, clc797.h, clc7c0.h, clc5b5.h; MIT).

use crate::engines::{Ctx, Error, Regs};
use crate::gpfifo::{self, Release};
use crate::surfaces::{self, GOB_HEIGHT, GOB_SIZE, GOB_WIDTH};

/// The inline-to-memory class.
pub const INLINE: u16 = 0xA140;
/// The copy class.
pub const COPY: u16 = gpfifo::DMA;

// Inline-to-memory methods, at the same numbers in the 3D, compute and inline-to-memory classes.
pub const LINE_LENGTH_IN: u32 = 0x180;
pub const LINE_COUNT: u32 = 0x184;
pub const OFFSET_OUT_UPPER: u32 = 0x188;
pub const OFFSET_OUT: u32 = 0x18C;
pub const PITCH_OUT: u32 = 0x190;
/// Then the width (0x198) up to the layer (0x1A4).
pub const DST_BLOCK_SIZE: u32 = 0x194;
pub const DST_ORIGIN_BYTES_X: u32 = 0x1A8;
pub const DST_ORIGIN_SAMPLES_Y: u32 = 0x1AC;
pub const LAUNCH_DMA: u32 = 0x1B0;
pub const LOAD_INLINE_DATA: u32 = 0x1B4;
pub const SET_I2M_SEMAPHORE_A: u32 = 0x1DC;
pub const SET_I2M_SEMAPHORE_B: u32 = 0x1E0;
pub const SET_I2M_SEMAPHORE_C: u32 = 0x1E4;
/// Byte ranges, end excluded.
pub const INLINE_METHODS: [(u32, u32); 2] = [(0x180, 0x1B8), (0x1DC, 0x1E8)];
/// LAUNCH_DMA's completion type, bits 5:4.
pub const RELEASE_SEMAPHORE: u32 = 2;

// Copy methods.
/// The method whose semaphore part gpfifo::Semaphores releases.
pub const COPY_LAUNCH_DMA: u32 = gpfifo::DMA_LAUNCH;
pub const OFFSET_IN_UPPER: u32 = 0x400;
pub const OFFSET_IN_LOWER: u32 = 0x404;
pub const COPY_OFFSET_OUT_UPPER: u32 = 0x408;
pub const COPY_OFFSET_OUT_LOWER: u32 = 0x40C;
pub const PITCH_IN: u32 = 0x410;
pub const COPY_PITCH_OUT: u32 = 0x414;
pub const COPY_LINE_LENGTH_IN: u32 = 0x418;
pub const COPY_LINE_COUNT: u32 = 0x41C;
pub const SET_REMAP_CONST_A: u32 = 0x700;
pub const SET_REMAP_CONST_B: u32 = 0x704;
pub const SET_REMAP_COMPONENTS: u32 = 0x708;
/// Component selects: 0 to 3 pick a source component.
pub const REMAP_CONST_A: u32 = 4;
pub const REMAP_CONST_B: u32 = 5;
pub const REMAP_NO_WRITE: u32 = 6;
/// Then the width, height, depth, layer and origin (16-bit x, y).
pub const SET_DST_BLOCK_SIZE: u32 = 0x70C;
pub const SET_SRC_BLOCK_SIZE: u32 = 0x728;
/// 32-bit origins, x then y; used when not zero.
pub const SRC_ORIGIN_X: u32 = 0x744;
pub const DST_ORIGIN_X: u32 = 0x74C;
/// The methods of the inline-to-memory class.
pub const KNOWN_INLINE: &[(u32, u32)] = &[
    (0x100, 0x104),
    (0x110, 0x114),
    INLINE_METHODS[0],
    INLINE_METHODS[1],
];
/// The methods of the copy class.
pub const KNOWN_COPY: &[(u32, u32)] = &[
    (0x100, 0x104), // no operation
    (0x240, 0x24C), // semaphore address and payload (released by gpfifo::Semaphores)
    (0x260, 0x268), // source and destination physical modes (only virtual addresses are used)
    (0x300, 0x304), // launch
    (0x400, 0x420), // offsets, pitches, line length and count
    (0x700, 0x754), // remap, and the block-linear surfaces
];

/// The inline-to-memory uploads of one engine: LAUNCH_DMA starts one, LOAD_INLINE_DATA feeds it.
#[derive(Debug, Default)]
pub(crate) struct InlineUpload {
    /// The LAUNCH_DMA word of the upload that waits for data.
    pending: Option<u32>,
    size: u64,
    data: Vec<u8>,
}

impl InlineUpload {
    /// Runs LAUNCH_DMA and LOAD_INLINE_DATA: false for any other method.
    pub(crate) fn act(&mut self, regs: &Regs, ctx: &mut Ctx<'_>, method: u32, value: u32) -> bool {
        match method {
            LAUNCH_DMA => self.launch_dma(regs, ctx, value),
            LOAD_INLINE_DATA => self.load(regs, ctx, value),
            _ => return false,
        }
        true
    }

    fn launch_dma(&mut self, regs: &Regs, ctx: &mut Ctx<'_>, value: u32) {
        if self.pending.is_some() {
            ctx.count("inline upload cut short");
        }
        self.pending = Some(value);
        // A new buffer, as the reference's: one large upload doesn't keep its memory for the next.
        self.data = Vec::new();
        self.size = u64::from(regs.get(LINE_LENGTH_IN)) * u64::from(regs.get(LINE_COUNT));
        if self.size == 0 {
            self.finish(regs, ctx);
        }
    }

    fn load(&mut self, regs: &Regs, ctx: &mut Ctx<'_>, value: u32) {
        if self.pending.is_none() {
            ctx.count("inline data without launch");
            return;
        }
        self.data.extend_from_slice(&value.to_le_bytes());
        if self.data.len() as u64 >= self.size {
            self.finish(regs, ctx);
        }
    }

    fn finish(&mut self, regs: &Regs, ctx: &mut Ctx<'_>) {
        let Some(launch) = self.pending.take() else {
            return;
        };
        if self.size != 0 {
            let data = py_slice(&self.data, 0, self.size);
            let address = address_of(regs, OFFSET_OUT_UPPER);
            let (length, lines) = (regs.get(LINE_LENGTH_IN), regs.get(LINE_COUNT));
            if launch & 1 != 0 {
                // pitch
                ctx.count("inline upload");
                let pitch = regs.get(PITCH_OUT);
                write_lines(
                    ctx,
                    address,
                    pitch,
                    data,
                    length.into(),
                    lines,
                    "inline upload",
                );
            } else {
                let (x, y) = (regs.get(DST_ORIGIN_BYTES_X), regs.get(DST_ORIGIN_SAMPLES_Y));
                let target = BlockLinear::from_regs(regs, DST_BLOCK_SIZE, address, x, y, 1);
                let what = "inline upload block-linear";
                match target.write(ctx, data, length.into(), lines.into(), what) {
                    Ok(true) => ctx.count(what),
                    Ok(false) => {}
                    Err(error) => return ctx.fail(error),
                }
            }
        }
        if launch >> 4 & 3 == RELEASE_SEMAPHORE {
            let address = u64::from(regs.get(SET_I2M_SEMAPHORE_A) & 0xFF) << 32
                | u64::from(regs.get(SET_I2M_SEMAPHORE_B) & !3);
            let payload = regs.get(SET_I2M_SEMAPHORE_C);
            let release = if launch >> 12 & 1 != 0 {
                // one word
                Release::new(address, &payload.to_le_bytes(), "I2M")
            } else {
                Release::new(address, &ctx.four_words(payload), "I2M")
            };
            ctx.releases.push(release);
        }
    }
}

/// The GPU address in the register pair at `upper` (bits 48:32) and `upper + 4` (31:0).
fn address_of(regs: &Regs, upper: u32) -> u64 {
    u64::from(regs.get(upper) & 0x1FFFF) << 32 | u64::from(regs.get(upper + 4))
}

/// `data[start..end]` as a Python slice takes it: cut at the end of the data, and empty when it
/// starts past the end.
fn py_slice(data: &[u8], start: u64, end: u64) -> &[u8] {
    let len = data.len() as u64;
    let start = start.min(len);
    &data[start as usize..end.clamp(start, len) as usize]
}

/// A block-linear side of a copy, in bytes: `width` and `x` are element counts times the bytes per
/// element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BlockLinear {
    address: u64,
    width: u64,
    height: u64,
    depth: u64,
    layer: u64,
    block_width_log2: u32,
    block_height_log2: u32,
    block_depth_log2: u32,
    x: u64,
    y: u64,
}

/// The rows of blocks of a span, read and untiled: the GPU address they were read from, the image,
/// where the rectangle starts in it and its pitch.
struct Untiled {
    address: u64,
    image: Vec<u8>,
    start: usize,
    pitch: usize,
}

/// The rows of blocks a rectangle touches: where they start, how many, the rectangle's first row
/// in their untiled image, and the GOBs per row.
struct Span {
    address: u128,
    blocks: u64,
    row: u64,
    gobs_x: u64,
}

impl BlockLinear {
    /// The surface whose block size register is at `block_size`; the width, height, depth and layer
    /// follow it.
    fn from_regs(regs: &Regs, block_size: u32, address: u64, x: u32, y: u32, bpp: u64) -> Self {
        let [size, width, height, depth, layer] =
            [0, 1, 2, 3, 4].map(|i| regs.get(block_size + 4 * i));
        BlockLinear {
            address,
            width: u64::from(width) * bpp,
            height: height.into(),
            depth: depth.into(),
            layer: layer.into(),
            block_width_log2: size & 15,
            block_height_log2: size >> 4 & 15,
            block_depth_log2: size >> 8 & 15,
            x: u64::from(x) * bpp,
            y: y.into(),
        }
    }

    /// The rows of blocks the rectangle of `lines` rows of `length` bytes touches, or None (counted)
    /// when the copy can't be made.
    fn span(&self, ctx: &mut Ctx<'_>, length: u64, lines: u64, what: &str) -> Option<Span> {
        if self.block_width_log2 != 0 {
            ctx.count(&format!("{what} with blocks wider than a GOB (skipped)"));
            return None;
        }
        let gobs_x = self.width.div_ceil(GOB_WIDTH as u64);
        if self.x + length > gobs_x * GOB_WIDTH as u64 {
            ctx.count(&format!("{what} wider than the surface (skipped)"));
            return None;
        }
        let (bh, bd) = (self.block_height_log2, self.block_depth_log2);
        let block_rows = (GOB_HEIGHT as u64) << bh;
        let blocks_y = self.height.max(1).div_ceil(block_rows);
        let row_bytes = u128::from(gobs_x) * ((GOB_SIZE as u128) << (bh + bd));
        // The rows of blocks from the first row to the last; none for no rows at the top.
        let (first, end) = (self.y / block_rows, self.y + lines);
        let blocks = if end == 0 {
            0
        } else {
            (end - 1) / block_rows + 1 - first
        };
        let rows_before = u128::from(self.layer >> bd) * u128::from(blocks_y) + u128::from(first);
        Some(Span {
            address: u128::from(self.address).saturating_add(rows_before.saturating_mul(row_bytes)),
            blocks,
            row: self.y - first * block_rows,
            gobs_x,
        })
    }

    /// The rows of blocks of a span, read and untiled. None (counted) when they are not mapped.
    fn untiled(
        &self,
        ctx: &mut Ctx<'_>,
        span: &Span,
        what: &str,
    ) -> Result<Option<Untiled>, Error> {
        let (bh, bd) = (self.block_height_log2, self.block_depth_log2);
        let size = u128::from(span.blocks)
            .saturating_mul(u128::from(span.gobs_x))
            .saturating_mul((GOB_SIZE as u128) << (bh + bd));
        let read = match (u64::try_from(span.address), u64::try_from(size)) {
            (Ok(address), Ok(size)) => ctx.read(address, size).map(|tiled| (address, tiled)),
            _ => None,
        };
        let Some((address, tiled)) = read else {
            ctx.count(&format!("{what} not mapped"));
            let at = span.address;
            ctx.once(&format!("{what} not mapped"), || {
                format!("{what} of {size} bytes at {at:#x} not mapped")
            });
            return Ok(None);
        };
        let (gobs_x, blocks) = (span.gobs_x as usize, span.blocks as usize);
        let image =
            surfaces::untile(&tiled, gobs_x, blocks, bh, bd, bd > 0).map_err(Error::Copy)?;
        let pitch = gobs_x * GOB_WIDTH;
        let rows = (blocks * GOB_HEIGHT) << bh;
        let slice = (self.layer as usize & ((1 << bd) - 1)) * rows * pitch;
        let start = slice + span.row as usize * pitch + self.x as usize;
        Ok(Some(Untiled {
            address,
            image,
            start,
            pitch,
        }))
    }

    /// The rectangle of `lines` rows of `length` bytes at the origin, packed.
    fn read(
        &self,
        ctx: &mut Ctx<'_>,
        length: u64,
        lines: u64,
        what: &str,
    ) -> Result<Option<Vec<u8>>, Error> {
        let Some(span) = self.span(ctx, length, lines, what) else {
            return Ok(None);
        };
        let Some(Untiled {
            image,
            start,
            pitch,
            ..
        }) = self.untiled(ctx, &span, what)?
        else {
            return Ok(None);
        };
        let (length, lines) = (length as usize, lines as usize);
        let mut out = vec![0; length * lines];
        let source = image.get(start..).unwrap_or_default();
        surfaces::copy_rows(source, pitch, &mut out, length, length, lines).map_err(Error::Copy)?;
        Ok(Some(out))
    }

    /// Stores `lines` packed rows of `length` bytes from `data` at the origin.
    fn write(
        &self,
        ctx: &mut Ctx<'_>,
        data: &[u8],
        length: u64,
        lines: u64,
        what: &str,
    ) -> Result<bool, Error> {
        let Some(span) = self.span(ctx, length, lines, what) else {
            return Ok(false);
        };
        let Some(Untiled {
            address,
            mut image,
            start,
            pitch,
        }) = self.untiled(ctx, &span, what)?
        else {
            return Ok(false);
        };
        let (length, lines) = (length as usize, lines as usize);
        let target = image.get_mut(start..).unwrap_or_default();
        surfaces::copy_rows(data, length, target, pitch, length, lines).map_err(Error::Copy)?;
        let (bh, bd) = (self.block_height_log2, self.block_depth_log2);
        let (gobs_x, blocks) = (span.gobs_x as usize, span.blocks as usize);
        let tiled = surfaces::tile(&image, gobs_x, blocks, bh, bd, bd > 0).map_err(Error::Copy)?;
        if !ctx.write(address, &tiled) {
            ctx.count(&format!("{what} not mapped"));
            return Ok(false);
        }
        Ok(true)
    }
}

/// Writes `lines` lines of `length` bytes from `data` (packed) to lines `pitch` bytes apart.
fn write_lines(
    ctx: &mut Ctx<'_>,
    address: u64,
    pitch: u32,
    data: &[u8],
    length: u64,
    lines: u32,
    what: &str,
) -> bool {
    let written = if lines <= 1 || u64::from(pitch) == length {
        ctx.write(address, data)
    } else {
        (0..u64::from(lines)).all(|i| {
            let target = u128::from(address) + u128::from(i) * u128::from(pitch);
            let piece = py_slice(data, i * length, (i + 1) * length);
            u64::try_from(target).is_ok_and(|target| ctx.write(target, piece))
        })
    };
    if !written {
        ctx.count(&format!("{what} not mapped"));
        let size = data.len();
        ctx.once(&format!("{what} not mapped"), || {
            format!("{what} of {size} bytes at {address:#x} not mapped")
        });
    }
    written
}

/// The copy engine's LAUNCH_DMA: copies or fills when its data transfer type is not NONE.
pub(crate) fn copy(regs: &Regs, ctx: &mut Ctx<'_>, launch: u32) {
    if launch & 3 == 0 {
        return;
    }
    let (source, target) = (
        address_of(regs, OFFSET_IN_UPPER),
        address_of(regs, COPY_OFFSET_OUT_UPPER),
    );
    let count = regs.get(COPY_LINE_LENGTH_IN);
    let lines = if launch >> 9 & 1 != 0 {
        regs.get(COPY_LINE_COUNT)
    } else {
        1
    };
    ctx.copy_launched(source, target, count, lines, launch);
    let (pitch_in, pitch_out) = (regs.get(PITCH_IN), regs.get(COPY_PITCH_OUT));
    let remap = (launch >> 10 & 1 != 0).then(|| regs.get(SET_REMAP_COMPONENTS));
    let (size, sources, selects, bpp_in, bpp_out) = match remap {
        None => (1, 1, Vec::new(), 1, 1),
        Some(remap) => {
            let size = (remap >> 16 & 3) + 1;
            let sources = (remap >> 20 & 3) + 1;
            let targets = (remap >> 24 & 3) + 1;
            let selects: Vec<u32> = (0..targets).map(|i| remap >> (4 * i) & 7).collect();
            if selects.contains(&REMAP_NO_WRITE) {
                ctx.count("copy remap with unwritten components (skipped)");
                return;
            }
            (size, sources, selects, sources * size, targets * size)
        }
    };
    let (in_line, out_line) = (
        u64::from(count) * u64::from(bpp_in),
        u64::from(count) * u64::from(bpp_out),
    );
    if count == 0 || lines == 0 {
        return;
    }
    let mut data = Vec::new();
    if remap.is_none() || selects.iter().any(|&s| s < REMAP_CONST_A) {
        let read = if launch >> 7 & 1 != 0 {
            Ok(read_lines(ctx, source, pitch_in, in_line, lines))
        } else {
            let surface = copy_surface(
                regs,
                SET_SRC_BLOCK_SIZE,
                SRC_ORIGIN_X,
                source,
                bpp_in.into(),
            );
            surface.read(ctx, in_line, lines.into(), "copy block-linear source")
        };
        match read {
            Ok(Some(read)) => data = read,
            Ok(None) => return,
            Err(error) => return ctx.fail(error),
        }
    }
    if remap.is_some() {
        let constants = [SET_REMAP_CONST_A, SET_REMAP_CONST_B]
            .map(|method| regs.get(method).to_le_bytes()[..size as usize].to_vec());
        let elements = u64::from(count) * u64::from(lines);
        match remap_components(&data, elements, size, sources, &selects, &constants) {
            Ok(remapped) => data = remapped,
            Err(error) => return ctx.fail(error),
        }
    }
    let done = if launch >> 8 & 1 != 0 {
        write_lines(ctx, target, pitch_out, &data, out_line, lines, "copy")
    } else {
        let surface = copy_surface(
            regs,
            SET_DST_BLOCK_SIZE,
            DST_ORIGIN_X,
            target,
            bpp_out.into(),
        );
        match surface.write(
            ctx,
            &data,
            out_line,
            lines.into(),
            "copy block-linear destination",
        ) {
            Ok(done) => done,
            Err(error) => return ctx.fail(error),
        }
    };
    if done {
        ctx.count("copy");
        for (bit, side) in [(7, "source"), (8, "destination")] {
            if launch >> bit & 1 == 0 {
                ctx.count(&format!("copy block-linear {side}"));
            }
        }
    }
}

/// A block-linear side of the copy: the 32-bit origin registers when set, else the 16-bit ones.
fn copy_surface(regs: &Regs, block_size: u32, origin: u32, address: u64, bpp: u64) -> BlockLinear {
    let packed = regs.get(block_size + 20);
    let (mut x, mut y) = (regs.get(origin), regs.get(origin + 4));
    if x == 0 && y == 0 {
        (x, y) = (packed & 0xFFFF, packed >> 16);
    }
    BlockLinear::from_regs(regs, block_size, address, x, y, bpp)
}

fn read_lines(
    ctx: &mut Ctx<'_>,
    address: u64,
    pitch: u32,
    length: u64,
    lines: u32,
) -> Option<Vec<u8>> {
    let total = u128::from(length) * u128::from(lines);
    let data = if lines <= 1 || u64::from(pitch) == length {
        u64::try_from(total)
            .ok()
            .and_then(|total| ctx.read(address, total))
    } else {
        let mut data = Vec::new();
        let whole = (0..u64::from(lines)).all(|i| {
            let at = u128::from(address) + u128::from(i) * u128::from(pitch);
            match u64::try_from(at).ok().and_then(|at| ctx.read(at, length)) {
                Some(part) => {
                    data.extend_from_slice(&part);
                    true
                }
                None => false,
            }
        });
        whole.then_some(data)
    };
    if data.is_none() {
        ctx.count("copy source not mapped");
        ctx.once("copy source not mapped", || {
            format!("copy of {total} bytes from {address:#x} not mapped")
        });
    }
    data
}

/// The remap unit: each output element takes the selected source components or constants. A select
/// past the constants is the IndexError the reference raises.
fn remap_components(
    data: &[u8],
    elements: u64,
    size: u32,
    sources: u32,
    selects: &[u32],
    constants: &[Vec<u8>; 2],
) -> Result<Vec<u8>, Error> {
    let constant = |s: u32| {
        constants
            .get((s - REMAP_CONST_A) as usize)
            .ok_or_else(|| Error::Copy("list index out of range".to_owned()))
    };
    let unit: u64 = selects.iter().map(|_| u64::from(size)).sum();
    let mut out = Vec::new();
    let reserved = unit
        .checked_mul(elements)
        .and_then(|n| usize::try_from(n).ok())
        .is_some_and(|n| out.try_reserve_exact(n).is_ok());
    if selects.iter().all(|&s| s >= REMAP_CONST_A) {
        // a fill
        let mut element = Vec::new();
        for &s in selects {
            element.extend_from_slice(constant(s)?);
        }
        if !reserved {
            return Err(Error::Copy(format!(
                "cannot allocate a fill of {elements} elements"
            )));
        }
        for _ in 0..elements {
            out.extend_from_slice(&element);
        }
        return Ok(out);
    }
    for &s in selects.iter().filter(|&&s| s >= REMAP_CONST_A) {
        constant(s)?;
    }
    let (size, step) = (u64::from(size), u64::from(sources * size));
    for e in 0..elements {
        for &s in selects {
            if s < REMAP_CONST_A {
                let at = e * step + u64::from(s) * size;
                out.extend_from_slice(py_slice(data, at, at + size));
            } else {
                out.extend_from_slice(constant(s)?);
            }
        }
    }
    Ok(out)
}
