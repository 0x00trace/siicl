//! Inline-to-memory uploads and the copy engine on synthetic pushbuffers and a synthetic memory. The
//! tests of the Python reference's `tests/test_gpu_copy.py`, under the same names.

use siicl_gpu::engines::{
    self as gpu, Backend, Cbufs, Clear, Dispatch, Draw, Executor, NullBackend, Regs,
};
use siicl_gpu::gpfifo::{INCREASING, NON_INCREASING, Release, header};
use siicl_gpu::gpucopy;
use siicl_gpu::memory::Flat;
use siicl_gpu::surfaces::{self, Format, SurfaceDesc};

/// The subchannels the tests bind.
const THREE_D: u32 = 0;
const COMPUTE: u32 = 1;
const INLINE: u32 = 2;
const COPY: u32 = 3;
/// The synthetic memory's GPU address and size.
const BASE: u64 = 0x1_0000_0000;
const SIZE: u64 = 0x10000;

fn at(memory: &Flat, offset: u64, size: usize) -> &[u8] {
    &memory.bytes[offset as usize..offset as usize + size]
}

fn write(subchannel: u32, method: u32, values: &[u32]) -> Vec<u32> {
    let mut words = vec![header(INCREASING, subchannel, method, values.len() as u32)];
    words.extend_from_slice(values);
    words
}

fn run_with<B: Backend>(backend: B, parts: &[Vec<u32>]) -> (Executor<B>, Flat, Vec<Release>) {
    let mut memory = Flat::new(BASE, SIZE as usize);
    let mut executor = Executor::new(backend);
    let mut words = Vec::new();
    let classes = [gpu::THREE_D, gpu::COMPUTE, gpucopy::INLINE, gpucopy::COPY];
    for (subchannel, klass) in classes.into_iter().enumerate() {
        words.extend(write(subchannel as u32, 0, &[klass.into()]));
    }
    words.extend(parts.concat());
    let releases = executor.run(&mut memory, &words).unwrap();
    (executor, memory, releases)
}

fn run(parts: &[Vec<u32>]) -> (Executor, Flat, Vec<Release>) {
    run_with(NullBackend::new(), parts)
}

fn count<B: Backend>(executor: &Executor<B>, key: &str) -> u64 {
    executor.counts.get(key).copied().unwrap_or(0)
}

/// An inline upload of `data` (lines of equal length) to BASE + offset.
fn inline_upload(
    subchannel: u32,
    offset: u64,
    data: &[u8],
    lines: u32,
    pitch: u32,
    launch: u32,
) -> Vec<u32> {
    let length = data.len() as u32 / lines;
    let mut padded = data.to_vec();
    padded.resize(data.len().div_ceil(4) * 4, 0);
    let words: Vec<u32> = padded
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    let target = [
        length,
        lines,
        (BASE >> 32) as u32,
        (BASE + offset) as u32,
        pitch,
    ];
    let mut out = write(subchannel, gpucopy::LINE_LENGTH_IN, &target);
    out.extend(write(subchannel, gpucopy::LAUNCH_DMA, &[launch]));
    out.push(header(
        NON_INCREASING,
        subchannel,
        gpucopy::LOAD_INLINE_DATA,
        words.len() as u32,
    ));
    out.extend(words);
    out
}

fn inline(subchannel: u32, offset: u64, data: &[u8]) -> Vec<u32> {
    inline_upload(subchannel, offset, data, 1, 0, 1)
}

#[allow(clippy::too_many_arguments)]
fn copy_lines(
    source: u64,
    target: u64,
    length: u32,
    launch: u32,
    lines: u32,
    pitch_in: u32,
    pitch_out: u32,
) -> Vec<u32> {
    [
        write(
            COPY,
            gpucopy::OFFSET_IN_UPPER,
            &[(BASE >> 32) as u32, (BASE + source) as u32],
        ),
        write(
            COPY,
            gpucopy::COPY_OFFSET_OUT_UPPER,
            &[(BASE >> 32) as u32, (BASE + target) as u32],
        ),
        write(
            COPY,
            gpucopy::PITCH_IN,
            &[pitch_in, pitch_out, length, lines],
        ),
        write(COPY, gpucopy::COPY_LAUNCH_DMA, &[launch]),
    ]
    .concat()
}

fn copy(source: u64, target: u64, length: u32, launch: u32) -> Vec<u32> {
    copy_lines(source, target, length, launch, 1, 0, 0)
}

/// Pipelined transfer, pitch source and destination.
const PITCH_COPY: u32 = 1 | 1 << 7 | 1 << 8;

#[test]
fn test_inline_uploads_reach_memory_from_each_class() {
    let data: Vec<u8> = (1..11).collect(); // not a whole number of words
    let (mut executor, memory, _) = run(&[
        inline(THREE_D, 0x10, &data),
        inline(COMPUTE, 0x40, &data),
        inline(INLINE, 0x80, &data),
    ]);
    for offset in [0x10, 0x40, 0x80] {
        // the padding of the last word is not written
        assert_eq!(at(&memory, offset, 12), [&data[..], &[0, 0]].concat());
    }
    assert_eq!(count(&executor, "inline upload"), 3);
    assert!(!executor.stats().contains("unknown"));
}

#[test]
fn test_an_inline_upload_writes_lines_at_its_pitch() {
    let data: Vec<u8> = (1..17).collect();
    let (_, memory, _) = run(&[inline_upload(INLINE, 0x100, &data, 2, 0x20, 1)]);
    assert_eq!(at(&memory, 0x100, 8), &data[..8]);
    assert_eq!(at(&memory, 0x120, 8), &data[8..]);
    assert_eq!(at(&memory, 0x108, 0x18), [0; 0x18]);
}

#[test]
fn test_an_inline_upload_waits_for_its_data_across_runs() {
    let data: Vec<u8> = (1..9).collect();
    let first = u32::from_le_bytes(data[..4].try_into().unwrap());
    let second = u32::from_le_bytes(data[4..].try_into().unwrap());
    let upload = inline(THREE_D, 0, &data);
    let (mut executor, mut memory, _) = run(&[
        upload[..upload.len() - 3].to_vec(),
        write(THREE_D, gpucopy::LOAD_INLINE_DATA, &[first]),
    ]);
    assert_eq!(at(&memory, 0, 8), [0; 8]);
    executor
        .run(
            &mut memory,
            &write(THREE_D, gpucopy::LOAD_INLINE_DATA, &[second]),
        )
        .unwrap();
    assert_eq!(at(&memory, 0, 8), &data[..]);
}

#[test]
fn test_an_inline_upload_releases_its_semaphore() {
    let semaphore = write(
        INLINE,
        gpucopy::SET_I2M_SEMAPHORE_A,
        &[(BASE >> 32) as u32, (BASE + 0x200) as u32, 77],
    );
    let launch = 1 | gpucopy::RELEASE_SEMAPHORE << 4 | 1 << 12; // pitch, release one word
    let (_, _, releases) = run(&[semaphore, inline_upload(INLINE, 0, b"abcd", 1, 0, launch)]);
    assert_eq!(
        releases,
        [Release::new(BASE + 0x200, &77u32.to_le_bytes(), "I2M")]
    );
}

/// One-byte elements for the reference layouts.
const BYTE: Format = Format::new("R8", 9, 1);
/// Where the tests put block-linear surfaces.
const SURFACE: u64 = 0x8000;

/// Bytes 1..255 (never 0, so untouched memory stays distinguishable).
fn noise(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = (x * 1103515245 + 12345) & 0x7FFF_FFFF;
            (1 + (x >> 16) % 255) as u8
        })
        .collect()
}

/// The GOB formula: byte offset of byte column `x` of row `y` in a block-linear surface `width`
/// bytes wide whose blocks are one GOB wide, `1 << bh` GOBs high and one deep.
fn bl_offset(width: usize, bh: u32, x: usize, y: usize) -> usize {
    let (gobs_x, block_rows) = (width.div_ceil(64), 8 << bh);
    let block = (y / block_rows) * gobs_x + x / 64;
    block * (512 << bh) + (y % block_rows / 8) * 512 + surfaces::gob_offset(x % 64, y % 8, false)
}

/// The block size, width, height, depth, layer and origin registers of a block-linear side.
#[allow(clippy::too_many_arguments)]
fn block_regs_of(
    subchannel: u32,
    method: u32,
    bh: u32,
    width: u32,
    height: u32,
    depth: u32,
    layer: u32,
    origin: u32,
    bd: u32,
) -> Vec<u32> {
    write(
        subchannel,
        method,
        &[
            1 << 12 | bd << 8 | bh << 4,
            width,
            height,
            depth,
            layer,
            origin,
        ],
    )
}

fn block_regs(method: u32, bh: u32, width: u32, height: u32) -> Vec<u32> {
    block_regs_of(COPY, method, bh, width, height, 1, 0, 0, 0)
}

/// Multi-line, one side block-linear.
const BL_TO_PITCH: u32 = 1 | 1 << 8 | 1 << 9;
const PITCH_TO_BL: u32 = 1 | 1 << 7 | 1 << 9;

fn surface_desc(width: usize, height: usize, bh: u32) -> SurfaceDesc {
    SurfaceDesc {
        block_height_log2: bh,
        ..SurfaceDesc::new(BASE + SURFACE, width, height, BYTE)
    }
}

#[test]
fn test_a_pitch_copy_into_a_block_linear_surface_matches_swizzle() {
    let (width, height, bh) = (128, 32, 1); // two GOBs wide, blocks two GOBs high
    let data = noise(width * height, 7);
    let desc = surface_desc(width, height, bh);
    let (executor, memory, _) = run(&[
        inline(INLINE, 0, &data),
        block_regs(gpucopy::SET_DST_BLOCK_SIZE, bh, width as u32, height as u32),
        copy_lines(
            0,
            SURFACE,
            width as u32,
            PITCH_TO_BL,
            height as u32,
            width as u32,
            0,
        ),
    ]);
    let size = surfaces::surface_size(&desc);
    assert_eq!(
        at(&memory, SURFACE, size),
        surfaces::swizzle(&data, &desc, 0).unwrap()
    );
    assert_eq!(count(&executor, "copy block-linear destination"), 1);
    assert_eq!(count(&executor, "copy"), 1);
}

#[test]
fn test_a_block_linear_surface_copies_out_to_pitch_rows() {
    let (width, height, bh) = (64, 64, 2); // blocks four GOBs high
    let data = noise(width * height, 3);
    let desc = surface_desc(width, height, bh);
    let (executor, memory, _) = run(&[
        inline(
            INLINE,
            SURFACE,
            &surfaces::swizzle(&data, &desc, 0).unwrap(),
        ),
        block_regs(gpucopy::SET_SRC_BLOCK_SIZE, bh, width as u32, height as u32),
        copy_lines(
            SURFACE,
            0x100,
            width as u32,
            BL_TO_PITCH,
            height as u32,
            0,
            width as u32,
        ),
    ]);
    assert_eq!(at(&memory, 0x100, data.len()), &data[..]);
    assert_eq!(count(&executor, "copy block-linear source"), 1);
}

#[test]
fn test_a_sub_rectangle_lands_at_its_origin() {
    let (width, height, bh) = (128, 32, 1);
    // 20 bytes by 5 rows at (50, 13): across GOBs and rows of blocks
    let rect = noise(20 * 5, 5);
    let packed = block_regs_of(
        COPY,
        gpucopy::SET_DST_BLOCK_SIZE,
        bh,
        128,
        32,
        1,
        0,
        13 << 16 | 50,
        0,
    );
    let wide = [
        block_regs(gpucopy::SET_DST_BLOCK_SIZE, bh, 128, 32),
        write(COPY, gpucopy::DST_ORIGIN_X, &[50, 13]),
    ]
    .concat();
    for origin in [packed, wide] {
        let (_, memory, _) = run(&[
            inline(INLINE, 0, &rect),
            origin,
            copy_lines(0, SURFACE, 20, PITCH_TO_BL, 5, 20, 0),
        ]);
        let mut expected = vec![0; width * height];
        for j in 0..5 {
            for i in 0..20 {
                expected[bl_offset(width, bh, 50 + i, 13 + j)] = rect[j * 20 + i];
            }
        }
        assert_eq!(at(&memory, SURFACE, expected.len()), &expected[..]);
    }
}

#[test]
fn test_a_sub_rectangle_reads_from_its_origin() {
    let (width, height, bh) = (128, 48, 1);
    let surface = noise(width * height, 9);
    let (_, memory, _) = run(&[
        inline(INLINE, SURFACE, &surface),
        block_regs_of(
            COPY,
            gpucopy::SET_SRC_BLOCK_SIZE,
            bh,
            128,
            48,
            1,
            0,
            30 << 16 | 60,
            0,
        ),
        copy_lines(SURFACE, 0x100, 8, BL_TO_PITCH, 4, 0, 8),
    ]);
    let expected: Vec<u8> = (0..4)
        .flat_map(|j| (0..8).map(move |i| (i, j)))
        .map(|(i, j)| surface[bl_offset(width, bh, 60 + i, 30 + j)])
        .collect();
    assert_eq!(at(&memory, 0x100, 32), &expected[..]);
}

#[test]
fn test_layers_select_depth_slices_of_a_3d_surface() {
    // blocks two GOBs high and two slices deep
    let (width, height, depth, bh, bd) = (64, 16, 2, 1, 1);
    let data = noise(width * height * depth, 11);
    let desc = SurfaceDesc {
        depth,
        block_height_log2: bh,
        block_depth_log2: bd,
        ..SurfaceDesc::new(BASE + SURFACE, width, height, BYTE)
    };
    let slice_bytes = (width * height) as u64;
    let mut parts = vec![inline(INLINE, 0, &data)];
    for z in 0..depth as u64 {
        let (w, h) = (width as u32, height as u32);
        parts.push(block_regs_of(
            COPY,
            gpucopy::SET_DST_BLOCK_SIZE,
            bh,
            w,
            h,
            depth as u32,
            z as u32,
            0,
            bd,
        ));
        parts.push(copy_lines(
            z * slice_bytes,
            SURFACE,
            w,
            PITCH_TO_BL,
            h,
            w,
            0,
        ));
    }
    let (_, memory, _) = run(&parts);
    let size = surfaces::surface_size(&desc);
    assert_eq!(
        at(&memory, SURFACE, size),
        surfaces::swizzle(&data, &desc, 0).unwrap()
    );
}

#[test]
fn test_a_remapped_copy_counts_the_surface_in_elements() {
    // x <- x, four-byte components, one source and one destination component
    let remap = 3 << 16;
    let elements = noise(8 * 4, 13); // eight four-byte elements written at element (3, 9)
    let (_, memory, _) = run(&[
        inline(INLINE, 0, &elements),
        write(COPY, gpucopy::SET_REMAP_COMPONENTS, &[remap]),
        // 32 elements wide
        block_regs_of(
            COPY,
            gpucopy::SET_DST_BLOCK_SIZE,
            0,
            32,
            16,
            1,
            0,
            9 << 16 | 3,
            0,
        ),
        copy(0, SURFACE, 8, 1 | 1 << 7 | 1 << 10),
    ]);
    let mut expected = vec![0; 128 * 16];
    for (i, &byte) in elements.iter().enumerate() {
        expected[bl_offset(128, 0, 12 + i, 9)] = byte;
    }
    assert_eq!(at(&memory, SURFACE, expected.len()), &expected[..]);
}

#[test]
fn test_an_inline_upload_into_a_block_linear_surface() {
    let (width, height, bh) = (64, 16, 1);
    let data = noise(16 * 3, 17); // 16 bytes by 3 rows at (40, 6)
    let regs = write(
        INLINE,
        gpucopy::DST_BLOCK_SIZE,
        &[bh << 4, 64, 16, 1, 0, 40, 6],
    );
    let (executor, memory, _) = run(&[regs, inline_upload(INLINE, SURFACE, &data, 3, 0, 0)]);
    let mut expected = vec![0; width * height];
    for j in 0..3 {
        for i in 0..16 {
            expected[bl_offset(width, bh, 40 + i, 6 + j)] = data[j * 16 + i];
        }
    }
    assert_eq!(at(&memory, SURFACE, expected.len()), &expected[..]);
    assert_eq!(count(&executor, "inline upload block-linear"), 1);
}

#[test]
fn test_the_copy_engine_copies_a_buffer() {
    let data: Vec<u8> = (0..100).collect();
    let (executor, memory, _) = run(&[inline(INLINE, 0, &data), copy(0, 0x1000, 100, PITCH_COPY)]);
    assert_eq!(at(&memory, 0x1000, 100), &data[..]);
    assert_eq!(at(&memory, 0x1064, 4), [0; 4]);
    assert_eq!(count(&executor, "copy"), 1);
}

/// A backend that keeps the copies the copy engine launches, as the Vulkan one traces them.
#[derive(Default)]
struct CopyWatcher {
    copies: Vec<(u64, u64, u32, u32, u32)>,
}

impl Backend for CopyWatcher {
    fn clear(&mut self, _event: &Clear) {}

    fn draw(&mut self, _event: &Draw, _regs: &Regs, _cbufs: &Cbufs) {}

    fn dispatch(&mut self, _event: &Dispatch, _regs: &Regs) {}

    fn copy_launched(&mut self, source: u64, target: u64, count: u32, lines: u32, launch: u32) {
        self.copies.push((source, target, count, lines, launch));
    }
}

#[test]
fn test_a_backend_that_traces_copies_is_told_of_each_copy_launched() {
    let multi_line = PITCH_COPY | 1 << 9;
    let (executor, _, _) = run_with(
        CopyWatcher::default(),
        &[
            copy(0, 0x1000, 100, PITCH_COPY),
            copy_lines(0, 0x2000, 8, multi_line, 4, 16, 8),
            copy(0, 0x3000, 4, 0), // no data transfer: not a copy
        ],
    );
    assert_eq!(
        executor.backend.copies,
        [
            (BASE, BASE + 0x1000, 100, 1, PITCH_COPY),
            (BASE, BASE + 0x2000, 8, 4, multi_line),
        ]
    );
}

#[test]
fn test_the_copy_engine_copies_lines_between_pitches() {
    let data: Vec<u8> = (0..64).collect();
    let multi_line = PITCH_COPY | 1 << 9;
    let (_, memory, _) = run(&[
        inline(INLINE, 0, &data),
        copy_lines(0, 0x1000, 8, multi_line, 4, 16, 8),
    ]);
    let expected: Vec<u8> = (0..4)
        .flat_map(|i| data[16 * i..16 * i + 8].to_vec())
        .collect();
    assert_eq!(at(&memory, 0x1000, 32), &expected[..]);
    assert_eq!(at(&memory, 0x1020, 8), [0; 8]);
}

#[test]
fn test_the_copy_engine_fills_with_a_remap_constant() {
    // x from constant A, four-byte components, one of each
    let remap = gpucopy::REMAP_CONST_A | 3 << 16;
    let parts = write(COPY, gpucopy::SET_REMAP_CONST_A, &[0xDEADBEEF, 0, remap]);
    let (_, memory, _) = run(&[parts, copy(0, 0x800, 4, PITCH_COPY | 1 << 10)]); // four elements
    let expected = [0xDEADBEEFu32.to_le_bytes().repeat(4), vec![0; 4]].concat();
    assert_eq!(at(&memory, 0x800, 20), &expected[..]);
}

#[test]
fn test_the_copy_engine_swaps_components_with_the_remap() {
    let data: Vec<u8> = (0..8).collect(); // two elements of two two-byte components
    let remap = 1 | 1 << 16 | 1 << 20 | 1 << 24; // x <- y, y <- x
    let parts = write(COPY, gpucopy::SET_REMAP_COMPONENTS, &[remap]);
    let (_, memory, _) = run(&[
        inline(INLINE, 0, &data),
        parts,
        copy(0, 0x100, 2, PITCH_COPY | 1 << 10),
    ]);
    assert_eq!(at(&memory, 0x100, 8), [2, 3, 0, 1, 6, 7, 4, 5]);
}

#[test]
fn test_the_copy_engine_counts_what_it_skips() {
    let (mut executor, memory, _) = run(&[
        write(COPY, gpucopy::SET_SRC_BLOCK_SIZE, &[1, 64, 8, 1]),
        copy(0, 0x100, 16, 1 | 1 << 8), // block-linear source with blocks two GOBs wide
        write(COPY, gpucopy::SET_SRC_BLOCK_SIZE, &[0, 64, 8, 1, 0, 64]),
        copy(0, 0x100, 16, 1 | 1 << 8), // wider than the 64-byte surface at origin x 64
        copy(SIZE, 0x100, 16, PITCH_COPY), // unmapped source
        write(
            COPY,
            gpucopy::SET_REMAP_CONST_A + 0x8,
            &[gpucopy::REMAP_NO_WRITE],
        ),
        copy(0, 0x100, 16, PITCH_COPY | 1 << 10),
        write(COPY, 0x600, &[1]), // a method the copy engine does not know
    ]);
    assert_eq!(at(&memory, 0x100, 16), [0; 16]);
    for (key, n) in [
        (
            "copy block-linear source with blocks wider than a GOB (skipped)",
            1,
        ),
        (
            "copy block-linear source wider than the surface (skipped)",
            1,
        ),
        ("copy source not mapped", 1),
        ("copy remap with unwritten components (skipped)", 1),
        ("copy", 0),
    ] {
        assert_eq!(count(&executor, key), n, "{key}");
    }
    let stats = executor.stats();
    assert!(
        stats.contains(&format!("unknown methods {:#x}:0x600", gpucopy::COPY)),
        "{stats}"
    );
    assert!(stats.contains("not mapped"), "{stats}");
}

#[test]
fn a_copy_source_larger_than_64_bits_of_bytes_is_not_mapped() {
    // 2**31 lines of 2**31 four-byte elements: 2**64 bytes
    let (mut executor, _, _) = run(&[
        write(COPY, gpucopy::SET_REMAP_COMPONENTS, &[3 << 16]),
        copy_lines(
            0,
            0x100,
            1 << 31,
            PITCH_COPY | 1 << 9 | 1 << 10,
            1 << 31,
            8,
            8,
        ),
    ]);
    assert_eq!(count(&executor, "copy source not mapped"), 1);
    let stats = executor.stats();
    assert!(
        stats.contains("copy of 18446744073709551616 bytes from 0x100000000 not mapped"),
        "{stats}"
    );
}

#[test]
fn an_inline_upload_whose_line_count_drops_to_zero_writes_no_rows() {
    // The size is taken at the launch, the line count when the data is in, as the reference does.
    let (executor, memory, _) = run(&[
        write(INLINE, gpucopy::DST_BLOCK_SIZE, &[0, 64, 8, 1, 0, 0, 0]),
        write(
            INLINE,
            gpucopy::LINE_LENGTH_IN,
            &[4, 1, (BASE >> 32) as u32, (BASE + SURFACE) as u32, 0],
        ),
        write(INLINE, gpucopy::LAUNCH_DMA, &[0]),
        write(INLINE, gpucopy::LINE_COUNT, &[0]),
        write(INLINE, gpucopy::LOAD_INLINE_DATA, &[0x1122_3344]),
    ]);
    assert_eq!(count(&executor, "inline upload block-linear"), 1);
    assert_eq!(count(&executor, "inline upload block-linear not mapped"), 0);
    assert_eq!(at(&memory, SURFACE, 512), [0; 512]);
}

#[test]
fn test_the_copy_engine_semaphore_is_still_released_once() {
    let semaphore = write(
        COPY,
        0x240,
        &[(BASE >> 32) as u32, (BASE + 0x300) as u32, 5],
    );
    // release one word
    let (_, _, releases) = run(&[semaphore, copy(0, 0x100, 4, PITCH_COPY | 1 << 3)]);
    let released: Vec<(u64, Vec<u8>)> = releases
        .iter()
        .map(|r| (r.address, r.data().to_vec()))
        .collect();
    assert_eq!(released, [(BASE + 0x300, 5u32.to_le_bytes().to_vec())]);
}
