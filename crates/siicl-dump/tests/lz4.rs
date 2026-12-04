//! LZ4 blocks, raw and linked. Ported from the LZ4 parts of tests/test_vzip.py.

use siicl_dump::lz4;

/// Bytes that don't compress, from a fixed seed.
fn noise(n: usize, mut state: u64) -> Vec<u8> {
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        })
        .collect()
}

#[test]
fn test_lz4_linked_round_trip() {
    let data = noise(5000, 0x5eed).repeat(40);
    let blocks = lz4::compress_linked(&data, 0x10000);
    assert_eq!(blocks.len(), 4);
    let decoded =
        lz4::decompress_linked(blocks.iter().map(Vec::as_slice), data.len(), 0x10000).unwrap();
    assert_eq!(decoded, data);
    assert_eq!(lz4::decompress_head(&blocks[0], 10).unwrap(), &data[..10]);
    // The second block copies from the first, so it can't be decoded alone.
    assert!(lz4::decompress_block(&blocks[1], 0x10000).is_err());
}

#[test]
fn a_raw_block_round_trips_and_must_decode_to_its_size() {
    let data = b"abcabcabcabcabcabcabcabc and some literals at the end".repeat(30);
    let block = lz4::compress_block(&data);
    assert!(block.len() < data.len());
    assert_eq!(lz4::decompress_block(&block, data.len()).unwrap(), data);
    let short = lz4::decompress_block(&block, data.len() + 1).unwrap_err();
    assert_eq!(
        short.to_string(),
        format!(
            "LZ4 block decoded to {} bytes, expected {}",
            data.len(),
            data.len() + 1
        )
    );
    assert!(lz4::decompress_block(&block, data.len() - 1).is_err());
}

#[test]
fn the_head_of_a_block_stops_inside_a_match() {
    let data = b"0123456789".repeat(100);
    let block = lz4::compress_block(&data);
    for n in [0, 1, 10, 11, 25, 999, 1000] {
        assert_eq!(lz4::decompress_head(&block, n).unwrap(), &data[..n], "{n}");
    }
    assert_eq!(lz4::decompress_head(&block, 5000).unwrap(), data); // a block holds no more than it has
}

#[test]
#[should_panic(expected = "block size")]
fn linked_blocks_need_a_block_size() {
    lz4::compress_linked(b"data", 0);
}

#[test]
fn linked_blocks_must_fill_the_output_exactly() {
    let data = noise(0x18000, 7);
    let blocks = lz4::compress_linked(&data, 0x10000);
    let err = lz4::decompress_linked(blocks.iter().map(Vec::as_slice), data.len() + 1, 0x10000)
        .unwrap_err();
    assert_eq!(
        err.to_string(),
        format!(
            "LZ4 blocks decoded to {} bytes, expected {}",
            data.len(),
            data.len() + 1
        )
    );
    let err =
        lz4::decompress_linked(blocks.iter().map(Vec::as_slice), 0x10000, 0x10000).unwrap_err();
    assert_eq!(
        err.to_string(),
        "more LZ4 blocks than the output size allows"
    );
    let err = lz4::decompress_linked([&b"\xf0"[..]], 16, 0x10000).unwrap_err();
    assert_eq!(err.to_string(), "LZ4 block at output offset 0 is damaged");
}
