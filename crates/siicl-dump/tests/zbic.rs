//! ZBIC frames, built by recoding standard Zstandard frames. Ported from tests/test_zbic.py.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use siicl_dump::testkit::{ZbicStats, bic_counts, read_zstd_counts, zbic_compress};
use siicl_dump::zbic::{self, ZSTD_MAGIC};

/// The global allocator, counting the peak of bytes the tracing thread allocates, as Python's
/// tracemalloc does. libzstd's own allocations aren't counted, as tracemalloc doesn't count them.
struct Tracing;

thread_local! {
    static TRACING: Cell<bool> = const { Cell::new(false) };
    static CURRENT: Cell<usize> = const { Cell::new(0) };
    static PEAK: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Tracing {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACING.with(Cell::get) {
            let now = CURRENT.with(|c| c.get()) + layout.size();
            CURRENT.with(|c| c.set(now));
            PEAK.with(|p| p.set(p.get().max(now)));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if TRACING.with(Cell::get) {
            CURRENT.with(|c| c.set(c.get().saturating_sub(layout.size())));
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Tracing = Tracing;

/// The peak of bytes this thread allocates while `f` runs.
fn peak_of<T>(f: impl FnOnce() -> T) -> (T, usize) {
    CURRENT.with(|c| c.set(0));
    PEAK.with(|p| p.set(0));
    TRACING.with(|t| t.set(true));
    let out = f();
    TRACING.with(|t| t.set(false));
    (out, PEAK.with(Cell::get))
}

/// A small random number generator with a fixed seed (splitmix64).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number in [lo, hi].
    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn random(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn choice<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

fn words(rng: &mut Rng, vocabulary: &[Vec<u8>], n: usize) -> Vec<u8> {
    let picked: Vec<&[u8]> = (0..n / 4)
        .map(|_| rng.choice(vocabulary).as_slice())
        .collect();
    let mut out = picked.join(&b' ');
    out.truncate(n);
    out
}

/// Little-endian records with small fields, like code and tables.
fn records(rng: &mut Rng, n: usize) -> Vec<u8> {
    let mut out = Vec::new();
    while out.len() < n {
        let v = match rng.below(3) {
            0 => rng.next() as u32,
            1 => rng.int(0, 40) as u32,
            _ => 0x1000 * rng.int(0, 9) as u32,
        };
        out.extend(v.to_le_bytes());
    }
    out.truncate(n);
    out
}

fn samples() -> Vec<(&'static str, Vec<u8>)> {
    let mut rng = Rng(7);
    let vocabulary: Vec<Vec<u8>> = (0..400)
        .map(|_| {
            let len = rng.int(1, 8) as usize;
            (0..len).map(|_| *rng.choice(b"etaoinshrdlucmfw")).collect()
        })
        .collect();
    let words = words(&mut rng, &vocabulary, 300_000);
    let records = records(&mut rng, 200_000);
    let noise = rng.bytes(5000);
    let skewed = (0..50_000)
        .map(|_| (-(1.0 - rng.random()).ln() / 0.08).min(255.0) as u8)
        .collect();
    vec![
        ("empty", Vec::new()),
        ("short", b"hello, ZBIC".to_vec()),
        ("words", words),
        ("records", records),
        ("noise", noise),
        ("skewed", skewed),
        ("run", vec![b'a'; 300_000]), // later blocks are RLE blocks
    ]
}

fn compress(data: &[u8]) -> Vec<u8> {
    zbic_compress(data, 3, &mut ZbicStats::default())
}

#[test]
fn test_decompresses_frames() {
    for (name, data) in samples() {
        for level in [1, 3, 19] {
            let frame = zbic_compress(&data, level, &mut ZbicStats::default());
            assert_eq!(&frame[..4], b"ZBIC");
            assert_eq!(
                zbic::decompress(&frame, None).unwrap(),
                data,
                "{name} at {level}"
            );
        }
    }
}

#[test]
fn test_samples_use_every_kind_of_table_description() {
    let mut stats = ZbicStats::default();
    for (_, data) in samples() {
        zbic_compress(&data, 19, &mut stats);
    }
    assert!(
        stats.huffman > 0 && stats.sequence > 0 && stats.low_prob > 0 && stats.zero_runs > 0,
        "{stats:?}"
    );
}

#[test]
fn test_standard_decoder_refuses_zbic_tables() {
    let words = samples().swap_remove(2).1;
    let frame = compress(&words);
    let mut standard = ZSTD_MAGIC.to_vec();
    standard.extend_from_slice(&frame[4..]);
    assert!(zstd::bulk::decompress(&standard, words.len()).is_err());
    // Rewritten, it decodes with the standard decoder.
    let rewritten = zbic::to_zstd(&frame).unwrap();
    assert_eq!(
        zstd::bulk::decompress(&rewritten, words.len()).unwrap(),
        words
    );
}

#[test]
fn test_reads_bic_table_descriptions() {
    for seed in 0..40 {
        let mut rng = Rng(seed);
        let table_log = rng.int(5, 9) as u32;
        let nsym = rng.int(2, 53) as usize;
        let low_prob = rng.random() < 0.5;
        let mut counts = vec![0i64; nsym];
        let mut left = 1i64 << table_log;
        // A random sample of min(nsym, left) symbols.
        let mut symbols: Vec<usize> = (0..nsym).collect();
        for i in 0..nsym.min(left as usize) {
            let j = i + rng.below(nsym - i);
            symbols.swap(i, j);
            // The first symbol keeps a count, so that the rest of the table can go to it.
            if low_prob && i > 0 && rng.random() < 0.3 {
                counts[symbols[i]] = -1;
                left -= 1;
            }
        }
        while left > 0 {
            let i = rng.below(nsym);
            if counts[i] >= 0 && (rng.random() < 0.7 || counts.iter().all(|&c| c == 0)) {
                let take = rng.int(1, left);
                counts[i] += take;
                left -= take;
            }
        }
        while counts.last() == Some(&0) {
            counts.pop();
        }
        counts.push(0); // a trailing zero still belongs to the alphabet
        counts.truncate(53);
        let desc = bic_counts(&counts, table_log, low_prob);
        let mut padded = desc.clone();
        padded.push(0); // a description is always followed by more of its section
        let got = zbic::read_bic_counts(&padded, 0, padded.len(), 52).unwrap();
        assert_eq!(
            (&got.counts, got.table_log, got.length),
            (&counts, table_log, desc.len()),
            "seed {seed}"
        );
        // The standard coding of the same counts reads back to them.
        let mut std = zbic::write_zstd_counts(&got.counts, got.table_log).unwrap();
        std.extend([0; 8]);
        let (back, back_log, _) = read_zstd_counts(&std, 0);
        assert_eq!(back_log, table_log);
        assert_eq!(back, counts[..back.len()]);
        assert!(counts[back.len()..].iter().all(|&c| c == 0));
    }
}

#[test]
fn test_codes_tables_that_the_plain_spill_rule_loses() {
    let cases: [(&[i64], u32); 2] = [
        (&[40, 41, 35, 38, 49, 50, 38, 53, 31, 42, 49, 46], 9),
        (
            &[
                4, 2, 3, 5, 2, 4, 3, 4, 2, 3, 4, 4, 1, 3, 2, 3, 3, 8, 2, 3, 8, 4, 0, 4, 6, 1, 4, 5,
                7, 3, 5, 3, 5, 4, 4,
            ],
            7,
        ),
    ];
    for (counts, table_log) in cases {
        let mut desc = bic_counts(counts, table_log, false);
        desc.push(0);
        let got = zbic::read_bic_counts(&desc, 0, desc.len(), 52).unwrap();
        assert_eq!((got.counts.as_slice(), got.table_log), (counts, table_log));
    }
}

/// A frame header: single segment, content size 0.
const HEAD: &[u8] = b"ZBIC\x20\x00";

fn block(body: &[u8], kind: u32, size: Option<usize>) -> Vec<u8> {
    let size = size.unwrap_or(body.len()) as u32;
    let mut out = (1 | kind << 1 | size << 3).to_le_bytes()[..3].to_vec();
    out.extend_from_slice(body);
    out
}

fn frame(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

#[test]
fn test_rejects_damaged_blocks() {
    let huffman_no_table = (2u32 | 5 << 4).to_le_bytes();
    let frames = [
        frame(&[HEAD, &block(b"", 2, None)]), // compressed block with no literals section
        frame(&[HEAD, &block(&[0b0100], 2, None)]), // raw literals with a cut-off 2-byte header
        frame(&[HEAD, &block(&[0b1100, 0], 2, None)]), // raw literals with a cut-off 3-byte header
        frame(&[HEAD, &block(&huffman_no_table[..3], 2, None)]), // Huffman literals with no table
        frame(&[HEAD, &block(&[0], 2, None)]), // empty raw literals and no sequences section
        frame(&[HEAD, &block(b"", 2, Some(9))]), // block runs past the data
        frame(&[HEAD, &[0, 0]]),              // cut-off block header
    ];
    for f in frames {
        assert!(zbic::decompress(&f, None).is_err(), "{f:?}");
    }
}

#[test]
fn test_stops_at_the_size_limit() {
    let data = vec![0u8; 64 << 20];
    let frame = compress(&data);
    let (result, peak) = peak_of(|| zbic::decompress(&frame, Some(4096)));
    assert_eq!(
        result.unwrap_err().to_string(),
        "ZBIC data decodes to more than 4096 bytes"
    );
    assert!(peak < 4 << 20, "{peak}");
    assert_eq!(zbic::decompress(&frame, Some(64 << 20)).unwrap(), data);
}

#[test]
fn test_decodes_windows_over_128_mib() {
    let size = (128usize << 20) + (128 << 10);
    let blocks = size / (128 << 10);
    let mut frame = b"ZBIC\xA0".to_vec(); // single segment, 4-byte size
    frame.extend((size as u32).to_le_bytes());
    for i in 0..blocks {
        // RLE blocks of 128 KiB of zeros
        let last = u32::from(i == blocks - 1);
        frame.extend(&(last | 1 << 1 | (128 << 10) << 3).to_le_bytes()[..3]);
        frame.push(0);
    }
    let out = zbic::decompress(&frame, Some(size)).unwrap();
    assert_eq!(out.len(), size);
    assert!(out.iter().step_by(1 << 20).all(|&b| b == 0));
}

#[test]
fn test_decodes_small_frames_with_large_windows() {
    let mut frame = b"ZBIC\x00".to_vec();
    frame.push(18 << 3); // a window of 2**(10 + 18) bytes: 256 MiB
    frame.extend(&(1u32 | 25 << 3).to_le_bytes()[..3]); // one raw block
    frame.extend([b'x'; 25]);
    assert_eq!(zbic::decompress(&frame, Some(25)).unwrap(), [b'x'; 25]);
}

#[test]
fn test_stops_at_the_first_frame_over_the_limit() {
    let frame = compress(&Rng(14).bytes(1 << 20));
    let stream = frame.repeat(16);
    let (result, peak) = peak_of(|| zbic::decompress(&stream, Some(4096)));
    assert_eq!(
        result.unwrap_err().to_string(),
        "ZBIC data decodes to more than 4096 bytes"
    );
    assert!(peak < 4 << 20, "{peak}");
}

#[test]
fn test_decodes_concatenated_frames_in_linear_time() {
    let frame = compress(&b"abc".repeat(10));
    let seconds = |n: usize| {
        let stream = frame.repeat(n);
        let want = b"abc".repeat(10 * n);
        (0..2)
            .map(|_| {
                let start = Instant::now();
                assert_eq!(zbic::decompress(&stream, Some(30 * n)).unwrap(), want);
                start.elapsed().as_secs_f64()
            })
            .fold(f64::INFINITY, f64::min)
    };
    assert!(seconds(80_000) < 8.0 * seconds(20_000));
}

/// A block of raw literals and one sequence whose literal-length table is FSE-coded.
fn sequences_block(literals: usize, filler: usize) -> Vec<u8> {
    let counts = [0, 1, 0, 4, 0, 1, 0, 1, 0, 1, 56]; // its standard coding is 3 bytes longer
    let mut out = ((3 << 2) | (literals as u32) << 4).to_le_bytes()[..3].to_vec();
    out.resize(3 + literals, 0);
    out.extend([1, 0x80]);
    out.extend(bic_counts(&counts, 6, false));
    out.resize(out.len() + filler, 0);
    out
}

#[test]
fn test_rejects_blocks_over_128_kib() {
    let mut body = sequences_block((1 << 20) - 1, 0);
    body.resize((1 << 21) - 1, 0);
    let err = zbic::decompress(&frame(&[HEAD, &block(&body, 2, None)]), None).unwrap_err();
    assert!(err.to_string().contains("larger than"), "{err}");
}

#[test]
fn test_rejects_blocks_that_outgrow_128_kib_when_recoded() {
    let mut body = sequences_block((128 << 10) - 30, 0);
    body.resize(128 << 10, 0);
    let err = zbic::decompress(&frame(&[HEAD, &block(&body, 2, None)]), None).unwrap_err();
    assert!(err.to_string().contains("grows past"), "{err}");
}

#[test]
fn test_rejects_empty_data() {
    assert_eq!(
        zbic::decompress(b"", Some(0)).unwrap_err().to_string(),
        "no ZBIC frame"
    );
}

#[test]
fn test_rejects_too_many_symbols() {
    let mut counts = vec![1i64; 40];
    counts.push(24);
    let mut desc = bic_counts(&counts, 6, false);
    desc.push(0);
    let err = zbic::read_bic_counts(&desc, 0, desc.len(), 35).unwrap_err();
    assert!(err.to_string().contains("symbols"), "{err}");
}

#[test]
fn test_widens_literals_header_when_the_standard_table_is_longer() {
    // Huffman weight counts whose standard coding is longer than their BIC coding.
    let counts = [0, 1, 0, 4, 0, 1, 0, 1, 0, 1, 56];
    let bic = bic_counts(&counts, 6, false);
    let std = zbic::write_zstd_counts(&counts, 6).unwrap();
    assert!(std.len() > bic.len());
    let streams = vec![0u8; 1023 - 1 - bic.len() - 10];
    let mut weights = bic.clone();
    weights.extend([0; 10]);
    let comp = 1 + weights.len() + streams.len();
    assert_eq!(comp, 1023);
    let header = 2u32 | 1 << 2 | 1000 << 4 | (comp as u32) << 14;
    let mut section = header.to_le_bytes()[..3].to_vec();
    section.push(weights.len() as u8);
    section.extend(&weights);
    section.extend(&streams);
    let mut new = Vec::new();
    assert_eq!(
        zbic::literals(&section, 0, section.len(), &mut new).unwrap(),
        section.len()
    );
    let fields = u32::from_le_bytes(new[..4].try_into().unwrap());
    assert_eq!(fields & 0xF, 2 | 2 << 2); // four streams, 14-bit sizes
    assert_eq!((fields >> 4) & 0x3FFF, 1000);
    assert_eq!((fields >> 18) as usize, new.len() - 4);
    let mut want = vec![(std.len() + 10) as u8];
    want.extend(&std);
    want.extend([0; 10]);
    want.extend(&streams);
    assert_eq!(new[4..], want);
}

#[test]
fn test_rejects_other_data() {
    let standard = zstd::bulk::compress(b"standard zstd", 3).unwrap();
    let err = zbic::decompress(&standard, None).unwrap_err();
    assert!(err.to_string().contains("ZBIC"), "{err}");
    let words = samples().swap_remove(2).1;
    let frame = compress(&words);
    assert!(zbic::decompress(&frame[..frame.len() / 2], None).is_err());
}

#[test]
fn a_damaged_frame_keeps_libzstd_message_as_python_words_it() {
    // A compressed block whose sequences don't decode.
    let mut f = HEAD.to_vec();
    f.extend(block(&[0, 1, 0, 0xFF, 0xFF, 0xFF], 2, None));
    let err = zbic::decompress(&f, None).unwrap_err().to_string();
    assert!(
        err.starts_with("ZBIC data is damaged: Unable to decompress Zstandard data: "),
        "{err}"
    );
}

#[test]
fn the_largest_limit_holds_any_output() {
    let frame = compress(b"abc");
    assert_eq!(zbic::decompress(&frame, Some(usize::MAX)).unwrap(), b"abc");
}
