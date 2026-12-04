//! The PNG writer, checked by decoding its output with zlib. Ported from tests/test_png.py.

use std::fs;

use siicl_host::png;
use siicl_host::testkit::{TempDir, symlink};

/// Width, height, colour type and pixel bytes of a PNG with filter-0 rows.
fn decode(data: &[u8]) -> (u32, u32, u8, Vec<u8>) {
    assert_eq!(&data[..8], png::SIGNATURE);
    let mut pos = 8;
    let mut chunks: Vec<([u8; 4], &[u8])> = Vec::new();
    while pos < data.len() {
        let length = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = data[pos + 4..pos + 8].try_into().unwrap();
        let body = &data[pos + 8..pos + 8 + length];
        let crc = u32::from_be_bytes(
            data[pos + 8 + length..pos + 12 + length]
                .try_into()
                .unwrap(),
        );
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(&kind);
        hasher.update(body);
        assert_eq!(crc, hasher.finalize(), "{kind:?}");
        chunks.push((kind, body));
        pos += 12 + length;
    }
    assert_eq!(&chunks[0].0, b"IHDR");
    assert_eq!(chunks.last().unwrap(), &(*b"IEND", &b""[..]));
    let h = chunks[0].1;
    let width = u32::from_be_bytes(h[0..4].try_into().unwrap());
    let height = u32::from_be_bytes(h[4..8].try_into().unwrap());
    assert_eq!((h[8], h[10], h[11], h[12]), (8, 0, 0, 0));
    let ctype = h[9];
    let idat: Vec<u8> = chunks
        .iter()
        .filter(|(k, _)| k == b"IDAT")
        .flat_map(|(_, b)| b.iter().copied())
        .collect();
    let raw = miniz_oxide::inflate::decompress_to_vec_zlib(&idat).unwrap();
    let stride = width as usize * if ctype == 2 { 3 } else { 4 };
    let mut pixels = Vec::new();
    for row in raw.chunks(stride + 1).take(height as usize) {
        assert_eq!(row[0], 0);
        pixels.extend_from_slice(&row[1..]);
    }
    (width, height, ctype, pixels)
}

#[test]
fn test_round_trip() {
    for (channels, ctype) in [(4u8, 6u8), (3, 2)] {
        let (width, height) = (13u32, 7u32);
        let mut pixels = Vec::new();
        for y in 0..height {
            for x in 0..width {
                for c in 0..u32::from(channels) {
                    pixels.push(((x * 31 + y * 17 + c * 5) & 0xFF) as u8);
                }
            }
        }
        let png = png::encode(width, height, &pixels, channels).unwrap();
        assert_eq!(decode(&png), (width, height, ctype, pixels));
    }
}

#[test]
fn test_write_creates_folder() {
    let tmp = TempDir::new();
    let path = tmp.path().join("a").join("b.png");
    png::write(&path, 2, 1, &(0..8).collect::<Vec<u8>>(), 4).unwrap();
    assert_eq!(
        decode(&fs::read(&path).unwrap()).3,
        (0..8).collect::<Vec<u8>>()
    );
}

#[test]
fn test_write_replaces_a_link_rather_than_following_it() {
    let tmp = TempDir::new();
    let elsewhere = tmp.path().join("elsewhere.png");
    fs::write(&elsewhere, b"not the writer's").unwrap();
    let frames = tmp.path().join("frames");
    fs::create_dir(&frames).unwrap();
    let link = frames.join("frame-0001.png");
    if !symlink(&link, &elsewhere) {
        return;
    }
    let pixels: Vec<u8> = (0..8).collect();
    png::write(&link, 2, 1, &pixels, 4).unwrap();
    assert_eq!(fs::read(&elsewhere).unwrap(), b"not the writer's");
    assert!(
        !fs::symlink_metadata(&link)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(decode(&fs::read(&link).unwrap()).3, pixels);
    let names = |dir: &std::path::Path| {
        let mut names: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    };
    assert_eq!(names(&frames), ["frame-0001.png"]); // nothing left beside it

    fs::create_dir(frames.join("frame-0002.png")).unwrap(); // a folder is not replaced
    assert!(png::write(&frames.join("frame-0002.png"), 2, 1, &pixels, 4).is_err());
    assert_eq!(names(&frames), ["frame-0001.png", "frame-0002.png"]);
}

#[test]
fn test_rejects_bad_input() {
    assert!(png::encode(1 << 31, 1 << 31, &[], 4).is_err());
    assert!(png::encode(u32::MAX, u32::MAX, &[], 4).is_err());
    assert!(png::encode(2, 2, &[0; 15], 4).is_err());
    assert!(png::encode(1, 1, &[0; 2], 2).is_err());
    assert!(png::encode(0, 1, b"", 4).is_err());
}
